"""Tests for air-gesture shortcuts, fingertip trail, screen-aware AI, routines, and HUD widgets."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication

from automation.routines import RoutineRunner, build_briefing_message, load_routines
from automation.screen_capture import ScreenCaptureService
from config.settings import AIConfig
from intelligence.ai_engine import AIEngine
from intelligence.command_router import ActionOutcome, CommandIntent, recognize_intent
from interface.hud_widgets import ArcReactorWidget, FloatingMiniPill
from safety.action_confirmation import CallbackConfirmer, DenyByDefaultConfirmer
from safety.permissions import PermissionPolicy
from vision.cursor_controller import CursorController
from vision.gesture_recognition import (
    GESTURE_THUMB_UP,
    GestureConfig,
    GestureEvent,
    GestureRecognizer,
)
from vision.hand_tracker import LandmarkPoint, TrackingResult, draw_hand_overlay


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _open_hand_at(wrist_x: float) -> tuple[LandmarkPoint, ...]:
    dx = wrist_x - 0.50
    coords = [
        (0.50, 0.80),
        (0.44, 0.74), (0.39, 0.67), (0.35, 0.61), (0.31, 0.56),
        (0.44, 0.60), (0.43, 0.49), (0.43, 0.41), (0.43, 0.34),
        (0.50, 0.58), (0.50, 0.46), (0.50, 0.38), (0.50, 0.30),
        (0.56, 0.60), (0.57, 0.49), (0.57, 0.41), (0.57, 0.34),
        (0.62, 0.64), (0.64, 0.55), (0.65, 0.48), (0.66, 0.42),
    ]
    return tuple(LandmarkPoint(x + dx, y, 0.0) for x, y in coords)


def _thumb_up_hand() -> tuple[LandmarkPoint, ...]:
    coords = [
        (0.50, 0.80),
        (0.43, 0.72), (0.38, 0.64), (0.35, 0.55), (0.34, 0.46),  # thumb raised straight UP
        (0.44, 0.62), (0.44, 0.56), (0.45, 0.61), (0.46, 0.65),
        (0.50, 0.60), (0.50, 0.54), (0.50, 0.60), (0.50, 0.65),
        (0.56, 0.62), (0.56, 0.56), (0.55, 0.62), (0.54, 0.66),
        (0.61, 0.65), (0.61, 0.60), (0.59, 0.64), (0.58, 0.68),
    ]
    return tuple(LandmarkPoint(x, y, 0.0) for x, y in coords)


class _MediaMockBackend:
    def __init__(self) -> None:
        self.hotkeys: list[tuple[str, ...]] = []
        self.keys: list[str] = []

    def size(self) -> tuple[int, int]:
        return 1920, 1080

    def move_to(self, x: int, y: int) -> None:
        pass

    def click(self, button: str = "left") -> None:
        pass

    def scroll(self, clicks: int) -> None:
        pass

    def hotkey(self, *keys: str) -> None:
        self.hotkeys.append(keys)

    def press_key(self, key: str) -> None:
        self.keys.append(key)


class _VisionMockProvider:
    name = "mock-vision"
    model = "mock-v1"

    def generate(self, **kwargs) -> str:
        return "text reply"

    def generate_with_image(self, *, prompt: str, image_bytes: bytes, mime_type: str, **kwargs) -> str:
        assert mime_type == "image/png"
        assert len(image_bytes) > 0
        return f"I see your screen for: {prompt}"


def test_thumb_up_and_air_swipe_shortcuts() -> None:
    rec = GestureRecognizer(GestureConfig(stability_frames=2, debounce_ms=200))
    e1 = rec.update(TrackingResult(status="tracking", timestamp_ms=0, landmarks=_thumb_up_hand()))
    assert e1.action is None
    e2 = rec.update(TrackingResult(status="tracking", timestamp_ms=40, landmarks=_thumb_up_hand()))
    assert e2.stable_gesture == GESTURE_THUMB_UP
    assert e2.action == "media_play_pause"

    # Air swipe right across open hand triggers next_tab
    rec.reset()
    xs = [0.30, 0.36, 0.44, 0.56, 0.64]
    actions = []
    for i, wx in enumerate(xs):
        ev = rec.update(TrackingResult(status="tracking", timestamp_ms=1000 + i * 50, landmarks=_open_hand_at(wx)))
        actions.append(ev.action)
    assert "next_tab" in actions

    # Dispatch through CursorController
    backend = _MediaMockBackend()
    ctrl = CursorController(backend=backend, enabled=True)
    assert ctrl.apply_gesture(GestureEvent("thumb_up", "thumb_up", "media_play_pause", True, 1)).executed
    assert ctrl.apply_gesture(GestureEvent("swipe_right", "swipe_right", "next_tab", True, 2)).executed
    assert ctrl.apply_gesture(GestureEvent("swipe_left", "swipe_left", "prev_tab", True, 3)).executed
    assert backend.keys == ["playpause"]
    assert backend.hotkeys == [("ctrl", "tab"), ("ctrl", "shift", "tab")]


def test_fingertip_trail_renders_without_mutating_frame() -> None:
    frame = np.zeros((180, 240, 3), dtype=np.uint8)
    original = frame.copy()
    result = TrackingResult(status="no_hand", timestamp_ms=1)
    trail = [(0.2, 0.2), (0.3, 0.35), (0.45, 0.5)]
    out = draw_hand_overlay(frame, result, trail_points=trail)
    assert np.array_equal(frame, original)
    assert not np.array_equal(out, frame)


def test_screen_aware_ai_requires_confirmation_and_analyzes_png(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test_key_vision")
    intent = recognize_intent("Explain what's on my screen")
    assert intent.name == "explain_screen"

    # Denied by default (never silently uploads screenshots)
    deny = PermissionPolicy(confirmer=DenyByDefaultConfirmer())
    assert deny.check(intent).allowed is False

    # Allowed when user explicitly confirms
    allow = PermissionPolicy(confirmer=CallbackConfirmer(lambda _req: True))
    assert allow.check(intent).allowed is True

    capture = ScreenCaptureService(capturer=lambda: b"\x89PNG\r\n\x1a\nfake")
    ai = AIEngine(
        AIConfig(provider="gemini", model="gemini-2.5-flash", api_key_present=True),
        provider=_VisionMockProvider(),
    )
    resp = ai.ask_with_image("What error is shown?", capture.capture_png())
    assert resp.ok is True
    assert "What error is shown?" in resp.text


def test_routines_and_briefing() -> None:
    routines = load_routines()
    assert "study mode" in routines
    assert "coding mode" in routines
    assert recognize_intent("study mode").name == "run_routine"
    assert recognize_intent("give me a briefing").name == "briefing"

    executed: list[tuple[str, str | None]] = []
    runner = RoutineRunner(routines)
    outcome = runner.run(
        "coding mode",
        lambda step: (executed.append((step.name, step.target)) or ActionOutcome(True, f"ok {step.target}")),
    )
    assert outcome.success is True
    assert executed == [("open_app", "vs code"), ("open_website", "github")]
    assert "CPU load" in build_briefing_message()


def test_arc_reactor_and_floating_mini_pill() -> None:
    _get_app()
    reactor = ArcReactorWidget(size=40)
    reactor.set_state("idle")
    assert reactor._timer.isActive() is False
    reactor.set_state("listening")
    assert reactor._timer.isActive() is True
    reactor.set_state("listening", emergency=True)
    assert reactor._timer.isActive() is False
    reactor.close()

    pill = FloatingMiniPill()
    pill.update_state("speaking")
    assert "SPEAKING" in pill.state_label.text()
    pill.update_state("idle", emergency=True)
    assert "STOPPED" in pill.state_label.text()
    pill.reactor.stop_animation()
    pill.close()
