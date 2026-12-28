"""Centralized configuration loader for the JARVIS AI Desktop Assistant.

Loads defaults, reads environment variables from `.env` (via python-dotenv when
installed), and exposes immutable typed configuration dataclasses so every
subsystem shares consistent settings without hardcoding secrets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - fallback before venv install
    load_dotenv = None


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
GESTURES_CONFIG_PATH = CONFIG_DIR / "gestures.json"
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int) -> int:
    if value is None or not value.strip():
        return default
    try:
        return int(value.strip())
    except ValueError:
        return default


def _parse_optional_int(value: str | None) -> int | None:
    if value is None or not value.strip():
        return None
    try:
        return int(value.strip())
    except ValueError:
        return None


def _parse_float(value: str | None, default: float) -> float:
    if value is None or not value.strip():
        return default
    try:
        return float(value.strip())
    except ValueError:
        return default


@dataclass(frozen=True)
class VisionConfig:
    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480
    cursor_sensitivity: float = 1.0


@dataclass(frozen=True)
class VoiceConfig:
    wake_word: str = "hey jarvis"
    microphone_index: int | None = None
    voice_rate: int = 175
    voice_volume: float = 0.9


@dataclass(frozen=True)
class AIConfig:
    provider: str = "gemini"
    model: str = "gemini-2.5-flash"
    api_key_present: bool = False
    # API key is deliberately read on demand via get_api_key() and excluded from repr
    _api_key_env: str = field(default="GEMINI_API_KEY", repr=False)

    def get_api_key(self) -> str | None:
        """Return the configured API key without storing it in logs or reprs."""
        key = os.getenv(self._api_key_env, "").strip().strip('"').strip("'").strip()
        if not key or key.startswith("your_"):
            return None
        return key


@dataclass(frozen=True)
class PrivacyConfig:
    auto_enable_camera: bool = False
    auto_enable_microphone: bool = False
    auto_enable_cursor: bool = False


@dataclass(frozen=True)
class AppSettings:
    vision: VisionConfig
    voice: VoiceConfig
    ai: AIConfig
    privacy: PrivacyConfig
    db_path: Path
    log_level: str = "INFO"


def load_settings(env_path: Path | None = None) -> AppSettings:
    """Load application settings from environment variables and optional `.env`."""
    target_env = env_path if env_path is not None else DEFAULT_ENV_PATH
    if load_dotenv is not None and target_env.exists():
        # override=False ensures real environment variables take precedence
        load_dotenv(dotenv_path=target_env, override=False)

    provider = os.getenv("JARVIS_AI_PROVIDER", "gemini").strip().lower() or "gemini"
    api_key_env = "GEMINI_API_KEY" if provider == "gemini" else "JARVIS_AI_API_KEY"
    raw_key = os.getenv(api_key_env, "").strip().strip('"').strip("'").strip()
    api_key_present = bool(raw_key) and not raw_key.startswith("your_")

    raw_db_path = os.getenv("JARVIS_DB_PATH", "data/jarvis.db").strip() or "data/jarvis.db"
    db_path = Path(raw_db_path)
    if not db_path.is_absolute():
        db_path = PROJECT_ROOT / db_path

    return AppSettings(
        vision=VisionConfig(
            camera_index=_parse_int(os.getenv("JARVIS_CAMERA_INDEX"), 0),
            camera_width=_parse_int(os.getenv("JARVIS_CAMERA_WIDTH"), 640),
            camera_height=_parse_int(os.getenv("JARVIS_CAMERA_HEIGHT"), 480),
            cursor_sensitivity=_parse_float(os.getenv("JARVIS_CURSOR_SENSITIVITY"), 1.0),
        ),
        voice=VoiceConfig(
            wake_word=os.getenv("JARVIS_WAKE_WORD", "hey jarvis").strip().lower() or "hey jarvis",
            microphone_index=_parse_optional_int(os.getenv("JARVIS_MIC_INDEX")),
            voice_rate=_parse_int(os.getenv("JARVIS_VOICE_RATE"), 175),
            voice_volume=_parse_float(os.getenv("JARVIS_VOICE_VOLUME"), 0.9),
        ),
        ai=AIConfig(
            provider=provider,
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
            api_key_present=api_key_present,
            _api_key_env=api_key_env,
        ),
        privacy=PrivacyConfig(
            auto_enable_camera=_parse_bool(os.getenv("JARVIS_AUTO_ENABLE_CAMERA"), False),
            auto_enable_microphone=_parse_bool(os.getenv("JARVIS_AUTO_ENABLE_MICROPHONE"), False),
            auto_enable_cursor=_parse_bool(os.getenv("JARVIS_AUTO_ENABLE_CURSOR"), False),
        ),
        db_path=db_path,
        log_level=os.getenv("JARVIS_LOG_LEVEL", "INFO").strip().upper() or "INFO",
    )


def load_gesture_config(path: Path | None = None) -> dict[str, Any]:
    """Load gesture thresholds and mappings from `config/gestures.json`."""
    target = path if path is not None else GESTURES_CONFIG_PATH
    with target.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {target}")
    return data


def save_api_key(
    api_key: str,
    *,
    env_var: str = "GEMINI_API_KEY",
    env_path: Path | None = None,
) -> None:
    """Write or update an API key locally in `.env` and `os.environ` without logging it."""
    cleaned = (api_key or "").strip().strip('"').strip("'").strip()
    if not cleaned or cleaned.startswith("your_"):
        raise ValueError("Please enter a valid API key.")
    if any(ch in cleaned for ch in ("\r", "\n", "\x00")):
        raise ValueError("API key contains invalid newline characters.")

    target = env_path if env_path is not None else DEFAULT_ENV_PATH
    lines: list[str] = []
    if target.exists():
        lines = target.read_text(encoding="utf-8").splitlines()

    prefix = f"{env_var}="
    updated = False
    new_lines: list[str] = []
    for line in lines:
        if line.strip().startswith(prefix):
            new_lines.append(f"{env_var}={cleaned}")
            updated = True
        else:
            new_lines.append(line)
    if not updated:
        new_lines.append(f"{env_var}={cleaned}")

    target.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    os.environ[env_var] = cleaned
