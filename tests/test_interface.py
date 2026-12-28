"""Phase 8 headless PySide6 GUI tests (`QT_QPA_PLATFORM=offscreen`)."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from config.settings import load_settings
from interface.main_window import JarvisMainWindow
from safety.emergency_stop import EmergencyStop
from storage.database import DatabaseManager


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_dashboard_starts_with_privacy_defaults_off(tmp_path: Path) -> None:
    app = _get_app()
    settings = load_settings(env_path=tmp_path / "missing.env")
    stop = EmergencyStop()
    with DatabaseManager(tmp_path / "gui.db") as db:
        win = JarvisMainWindow(settings=settings, emergency_stop=stop, db_manager=db)
        assert win.camera_panel.camera_btn.isChecked() is False
        assert win.camera_panel.cursor_btn.isChecked() is False
        assert win.assistant_panel.mic_btn.isChecked() is False
        assert win.cursor_controller.enabled is False
        assert win.microphone.enabled is False
        assert win.emergency_stop.is_stopped is False
        win.close()
        app.processEvents()


def test_emergency_stop_button_overrides_cursor_and_resets(tmp_path: Path) -> None:
    app = _get_app()
    settings = load_settings(env_path=tmp_path / "missing.env")
    stop = EmergencyStop()
    with DatabaseManager(tmp_path / "gui.db") as db:
        win = JarvisMainWindow(settings=settings, emergency_stop=stop, db_manager=db)
        win.camera_panel.cursor_btn.setChecked(True)
        assert win.cursor_controller.enabled is True

        # Trigger emergency stop via button
        win.emergency_btn.click()
        app.processEvents()
        assert stop.is_stopped is True
        assert win.cursor_controller.enabled is False
        assert win.camera_panel.cursor_btn.isChecked() is False

        # Trying to re-enable cursor while stopped is blocked
        win.toggle_cursor(True)
        assert win.cursor_controller.enabled is False

        # Reset emergency stop
        win.emergency_btn.click()
        app.processEvents()
        assert stop.is_stopped is False
        win.close()
        app.processEvents()


def test_settings_apply_updates_live_subsystems(tmp_path: Path) -> None:
    app = _get_app()
    settings = load_settings(env_path=tmp_path / "missing.env")
    with DatabaseManager(tmp_path / "gui.db") as db:
        win = JarvisMainWindow(settings=settings, db_manager=db)
        win.settings_panel.wake_word_input.setText("Computer")
        win.settings_panel.voice_rate_spin.setValue(200)
        win.settings_panel.voice_vol_slider.setValue(60)
        win.settings_panel.cursor_sens_spin.setValue(1.8)
        win.settings_panel.pinch_spin.setValue(0.28)
        win.settings_panel.stability_spin.setValue(5)
        win.settings_panel.apply_btn.click()
        app.processEvents()

        assert win.wake_word.wake_word == "computer"
        assert win.tts.rate == 200
        assert abs(win.tts.volume - 0.6) < 0.01
        assert abs(win.cursor_controller.config.sensitivity - 1.8) < 0.01
        assert abs(win.gesture_recognizer.config.pinch_threshold - 0.28) < 0.01
        assert win.gesture_recognizer.config.stability_frames == 5
        win.close()
        app.processEvents()


def test_text_command_runs_on_worker_and_updates_transcript(tmp_path: Path) -> None:
    app = _get_app()
    settings = load_settings(env_path=tmp_path / "missing.env")
    with DatabaseManager(tmp_path / "gui.db") as db:
        win = JarvisMainWindow(settings=settings, db_manager=db)
        win.assistant_panel.speak_checkbox.setChecked(False)
        win.assistant_panel.input_field.setText("What time is it?")
        win.assistant_panel.send_btn.click()

        # Wait briefly for CommandWorker thread to finish cleanly
        for worker in list(win._active_command_workers):
            worker.wait(3000)
        app.processEvents()

        transcript_text = win.assistant_panel.transcript.toPlainText()
        assert "What time is it?" in transcript_text
        assert "current time is" in transcript_text.lower()
        win.close()
        app.processEvents()
