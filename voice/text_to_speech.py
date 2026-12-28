"""Thread-safe text-to-speech wrapper around `pyttsx3` (local offline TTS)."""

from __future__ import annotations

from collections.abc import Callable
import sys
from threading import Lock, get_ident
from typing import Any


def _default_engine_factory() -> Any:
    import pyttsx3

    return pyttsx3.init()


def _init_com_if_needed() -> None:
    """Initialize Windows COM apartment on background worker threads."""
    if sys.platform == "win32":
        try:
            import pythoncom

            pythoncom.CoInitialize()
        except Exception:
            pass


class TextToSpeechService:
    """Offline TTS service safe for repeated calls across background threads."""

    def __init__(
        self,
        *,
        rate: int = 175,
        volume: float = 0.9,
        enabled: bool = True,
        engine_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._lock = Lock()
        self._rate = max(80, min(350, int(rate)))
        self._volume = max(0.0, min(1.0, float(volume)))
        self._enabled = bool(enabled)
        self._engine_factory = engine_factory or _default_engine_factory
        self._owns_default_factory = engine_factory is None
        self._engine: Any | None = None
        self._engine_thread_id: int | None = None
        self._is_speaking = False
        self.last_error: str | None = None

    @property
    def rate(self) -> int:
        return self._rate

    @property
    def volume(self) -> float:
        return self._volume

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._is_speaking

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        if not self._enabled:
            self.stop()

    def set_rate(self, rate: int) -> None:
        self._rate = max(80, min(350, int(rate)))
        with self._lock:
            if self._engine is not None:
                self._engine.setProperty("rate", self._rate)

    def set_volume(self, volume: float) -> None:
        self._volume = max(0.0, min(1.0, float(volume)))
        with self._lock:
            if self._engine is not None:
                self._engine.setProperty("volume", self._volume)

    def _ensure_engine(self) -> Any:
        current_tid = get_ident()
        # On Windows SAPI5, a COM engine created on one QThread can fail on another;
        # recreate cleanly when speaking from a different worker thread.
        if (
            self._owns_default_factory
            and self._engine is not None
            and self._engine_thread_id != current_tid
        ):
            try:
                self._engine.stop()
            except Exception:
                pass
            self._engine = None

        if self._engine is None:
            if self._owns_default_factory:
                _init_com_if_needed()
            engine = self._engine_factory()
            engine.setProperty("rate", self._rate)
            engine.setProperty("volume", self._volume)
            self._engine = engine
            self._engine_thread_id = current_tid
        return self._engine

    def speak(self, text: str) -> bool:
        """Speak `text` aloud. Returns True only if TTS completed without error."""
        cleaned = (text or "").strip()
        if not self._enabled or not cleaned:
            return False

        with self._lock:
            self._is_speaking = True
            self.last_error = None
            try:
                engine = self._ensure_engine()
                engine.say(cleaned)
                engine.runAndWait()
                return True
            except Exception as exc:
                self.last_error = str(exc)
                return False
            finally:
                self._is_speaking = False

    def stop(self) -> None:
        with self._lock:
            if self._engine is not None:
                try:
                    self._engine.stop()
                except Exception:
                    pass
            self._is_speaking = False

    def close(self) -> None:
        self.stop()
        with self._lock:
            self._engine = None
            self._engine_thread_id = None
