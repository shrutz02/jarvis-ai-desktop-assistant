"""Phase 9 integration, threading, and subsystem fault-isolation tests."""

from __future__ import annotations

import os
from pathlib import Path
from threading import Thread
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from config.settings import AIConfig, load_settings
from intelligence.ai_engine import AIEngine
from intelligence.command_router import CommandRouter
from interface.main_window import CalibrationDialog, JarvisMainWindow
from safety.emergency_stop import EmergencyStop
from storage.database import DatabaseManager
from vision.cursor_controller import ActiveRegion, CursorConfig, CursorController
from vision.gesture_recognition import GestureConfig, GestureRecognizer
from vision.hand_tracker import LandmarkPoint, TrackingResult
from voice.microphone import MicrophoneError, MicrophoneManager


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class _MockMouse:
    def __init__(self) -> None:
        self.moves: list[tuple[int, int]] = []
        self.clicks: list[str] = []

    def size(self) -> tuple[int, int]:
        return 1920, 1080

    def move_to(self, x: int, y: int) -> None:
        self.moves.append((x, y))

    def click(self, button: str = "left") -> None:
        self.clicks.append(button)

    def scroll(self, clicks: int) -> None:
        pass


class _FailingAIProvider:
    name = "failing"
    model = "none"

    def generate(self, **kwargs) -> str:
        raise ConnectionError("offline")


class _BrokenAudio:
    def query_devices(self):
        raise OSError("mic unplugged")

    def record(self, **kwargs):
        raise OSError("mic unplugged")

    def stop(self) -> None:
        pass


def _closed_fist() -> tuple[LandmarkPoint, ...]:
    coords = [
        (0.50, 0.80),
        (0.45, 0.74), (0.43, 0.68), (0.46, 0.65), (0.49, 0.63),
        (0.44, 0.62), (0.44, 0.56), (0.45, 0.61), (0.46, 0.65),
        (0.50, 0.60), (0.50, 0.54), (0.50, 0.60), (0.50, 0.65),
        (0.56, 0.62), (0.56, 0.56), (0.55, 0.62), (0.54, 0.66),
        (0.61, 0.65), (0.61, 0.60), (0.59, 0.64), (0.58, 0.68),
    ]
    return tuple(LandmarkPoint(x, y, 0.0) for x, y in coords)


def _index_point(dx: float = 0.0) -> tuple[LandmarkPoint, ...]:
    pts = list(_closed_fist())
    pts[6] = LandmarkPoint(0.44 + dx, 0.49, 0.0)
    pts[7] = LandmarkPoint(0.44 + dx, 0.40, 0.0)
    pts[8] = LandmarkPoint(0.44 + dx, 0.32, 0.0)
    return tuple(pts)


def test_ai_and_mic_failures_do_not_break_vision_cursor_pipeline() -> None:
    stop = EmergencyStop()
    mouse = _MockMouse()
    recognizer = GestureRecognizer(GestureConfig(stability_frames=2, fist_stability_frames=2))
    cursor = CursorController(
        config=CursorConfig(smoothing_alpha=1.0, jitter_deadzone_px=0.0),
        emergency_stop=stop,
        backend=mouse,
        enabled=True,
    )

    # AI is offline
    ai = AIEngine(
        AIConfig(provider="gemini", model="gemini-2.5-flash", api_key_present=False),
        provider=_FailingAIProvider(),
    )
    router = CommandRouter(ai_engine=ai, emergency_stop=stop)
    assert router.handle("Explain quantum computing").status == "ai_error"

    # Mic is unplugged
    mic = MicrophoneManager(enabled=True, backend=_BrokenAudio())
    try:
        mic.record_clip(0.5)
    except MicrophoneError:
        pass

    # Local vision -> gesture -> cursor pipeline still works completely independently!
    for i in range(2):
        res = TrackingResult(status="tracking", timestamp_ms=i * 40, landmarks=_index_point(0.05 * i))
        ev = recognizer.update(res)
        cursor.apply_gesture(ev)
    assert len(mouse.moves) == 1

    # Closed fist engages emergency stop end-to-end
    for i in range(2, 4):
        res = TrackingResult(status="tracking", timestamp_ms=i * 40, landmarks=_closed_fist())
        ev = recognizer.update(res)
        cursor.apply_gesture(ev)
    assert stop.is_stopped is True


def test_cross_thread_emergency_stop_and_voice_error_sync_ui(tmp_path: Path) -> None:
    app = _get_app()
    settings = load_settings(env_path=tmp_path / "missing.env")
    stop = EmergencyStop()
    with DatabaseManager(tmp_path / "int.db") as db:
        win = JarvisMainWindow(settings=settings, emergency_stop=stop, db_manager=db)
        win.camera_panel.cursor_btn.setChecked(True)
        assert win.cursor_controller.enabled is True

        # Trigger emergency stop from a separate background worker thread
        worker = Thread(target=lambda: stop.trigger("Worker thread stop"))
        worker.start()
        worker.join(timeout=2.0)

        for _ in range(10):
            app.processEvents()
            if win.emergency_btn.isChecked():
                break
            time.sleep(0.01)

        assert win.emergency_btn.isChecked() is True
        assert win.camera_panel.cursor_btn.isChecked() is False
        assert win.cursor_controller.enabled is False

        # Voice error resets mic toggle cleanly when no voice worker is running
        win.assistant_panel.mic_btn.blockSignals(True)
        win.assistant_panel.mic_btn.setChecked(True)
        win.assistant_panel.mic_btn.blockSignals(False)
        win._on_voice_error("Microphone disconnected")
        assert win.assistant_panel.mic_btn.isChecked() is False
        assert "ERROR" in win.mic_badge.text()

        # Pending confirmation events unblock cleanly during closeEvent
        win._on_vision_error("Camera disconnected")
        assert win.camera_panel.camera_btn.isChecked() is False

        win.close()
        app.processEvents()


def test_calibration_dialog_validates_bounds() -> None:
    _get_app()
    dlg = CalibrationDialog(ActiveRegion(0.15, 0.15, 0.85, 0.85))
    assert dlg.build_region() == ActiveRegion(0.15, 0.15, 0.85, 0.85)
    dlg.left_spin.setValue(0.8)
    dlg.right_spin.setValue(0.2)
    try:
        dlg.build_region()
        raised = False
    except ValueError:
        raised = True
    assert raised is True
    dlg.close()
