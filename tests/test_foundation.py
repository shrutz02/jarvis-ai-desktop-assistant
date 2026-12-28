"""Phase 1 foundation tests: config, module imports, privacy defaults, emergency stop."""

from __future__ import annotations

import importlib
from pathlib import Path

from config.settings import load_gesture_config, load_settings, save_api_key
from main import get_system_snapshot, main
from safety.emergency_stop import EmergencyStop


MODULES_TO_IMPORT = [
    "config.settings",
    "vision.camera",
    "vision.hand_tracker",
    "vision.gesture_recognition",
    "vision.cursor_controller",
    "vision.smoothing",
    "voice.microphone",
    "voice.speech_recognition",
    "voice.wake_word",
    "voice.text_to_speech",
    "intelligence.ai_engine",
    "intelligence.conversation",
    "intelligence.command_router",
    "automation.app_launcher",
    "automation.browser_actions",
    "automation.system_actions",
    "interface.main_window",
    "interface.dashboard",
    "interface.camera_panel",
    "interface.assistant_panel",
    "interface.styles",
    "safety.permissions",
    "safety.emergency_stop",
    "safety.action_confirmation",
    "storage.database",
    "storage.history",
]


def test_all_modules_import_cleanly() -> None:
    for module_name in MODULES_TO_IMPORT:
        module = importlib.import_module(module_name)
        assert module is not None


def test_privacy_defaults_off_by_default(monkeypatch, tmp_path: Path) -> None:
    for key in (
        "JARVIS_AUTO_ENABLE_CAMERA",
        "JARVIS_AUTO_ENABLE_MICROPHONE",
        "JARVIS_AUTO_ENABLE_CURSOR",
        "GEMINI_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)

    settings = load_settings(env_path=tmp_path / "missing.env")
    assert settings.privacy.auto_enable_camera is False
    assert settings.privacy.auto_enable_microphone is False
    assert settings.privacy.auto_enable_cursor is False
    assert settings.ai.api_key_present is False
    assert settings.ai.get_api_key() is None


def test_placeholder_api_key_is_ignored(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    settings = load_settings(env_path=tmp_path / "missing.env")
    assert settings.ai.api_key_present is False
    assert settings.ai.get_api_key() is None


def test_api_key_is_excluded_from_repr(monkeypatch, tmp_path: Path) -> None:
    secret = "test_secret_value_not_real_12345"
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    settings = load_settings(env_path=tmp_path / "missing.env")
    assert settings.ai.api_key_present is True
    assert settings.ai.get_api_key() == secret
    assert secret not in repr(settings)


def test_gesture_config_contains_required_mappings() -> None:
    config = load_gesture_config()
    mappings = config["mappings"]
    expected = {
        "move_index",
        "pinch_thumb_index",
        "pinch_thumb_middle",
        "two_finger_vertical",
        "open_palm",
        "closed_fist",
    }
    assert expected.issubset(mappings.keys())
    assert config["stability_frames"] >= 1
    assert config["debounce_ms"] >= 0


def test_emergency_stop_latch_and_listeners() -> None:
    events: list[tuple[bool, str | None]] = []

    def listener(stopped: bool, reason: str | None) -> None:
        events.append((stopped, reason))

    stop = EmergencyStop()
    assert stop.is_stopped is False
    stop.subscribe(listener)

    stop.trigger("Closed fist detected")
    assert stop.is_stopped is True
    assert stop.reason == "Closed fist detected"

    stop.reset()
    assert stop.is_stopped is False
    assert stop.reason is None

    stop.unsubscribe(listener)
    stop.trigger("Manual stop")
    assert events == [(True, "Closed fist detected"), (False, None)]


def test_main_startup_and_snapshot() -> None:
    snapshot = get_system_snapshot()
    assert "os" in snapshot
    assert "python" in snapshot
    assert main(["--check"]) == 0


def test_save_api_key_updates_env_file_safely(monkeypatch, tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("JARVIS_AI_PROVIDER=gemini\nGEMINI_API_KEY=your_gemini_api_key_here\n", encoding="utf-8")
    save_api_key("test_saved_key_999", env_path=env_file)
    content = env_file.read_text(encoding="utf-8")
    assert "GEMINI_API_KEY=test_saved_key_999" in content
    assert "your_gemini_api_key_here" not in content
    settings = load_settings(env_path=env_file)
    assert settings.ai.api_key_present is True
    assert "test_saved_key_999" not in repr(settings)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
