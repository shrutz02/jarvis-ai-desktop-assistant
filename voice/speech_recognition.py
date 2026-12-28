"""Speech-to-text service wrapping `SpeechRecognition` with robust error handling.

Keeps STT cleanly separated from microphone capture so empty audio, background
noise, timeouts, and network failures produce structured `SpeechResult` values
instead of crashing other subsystems.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from voice.microphone import AudioClip


@dataclass(frozen=True)
class SpeechResult:
    """Structured speech recognition outcome."""

    status: str  # "ok" | "empty" | "noise" | "unintelligible" | "timeout" | "service_error" | "error"
    text: str = ""
    error_message: str | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok" and bool(self.text)


class STTBackend(Protocol):
    def recognize(self, clip: AudioClip, *, language: str, timeout_sec: float) -> str:
        ...


class GoogleSTTBackend:
    """Lazy `speech_recognition` backend using Google Web Speech API."""

    def recognize(self, clip: AudioClip, *, language: str, timeout_sec: float) -> str:
        import speech_recognition as sr

        recognizer = sr.Recognizer()
        recognizer.operation_timeout = timeout_sec
        audio_data = sr.AudioData(clip.pcm_bytes, clip.sample_rate, clip.sample_width)
        return str(recognizer.recognize_google(audio_data, language=language))


class SpeechRecognizerService:
    """Converts in-memory `AudioClip` buffers into validated text."""

    def __init__(
        self,
        *,
        language: str = "en-IN",
        timeout_sec: float = 8.0,
        noise_floor_rms: float = 0.008,
        backend: STTBackend | None = None,
    ) -> None:
        self.language = language
        self.timeout_sec = max(1.0, float(timeout_sec))
        self.noise_floor_rms = max(0.0, float(noise_floor_rms))
        self._backend: STTBackend = backend if backend is not None else GoogleSTTBackend()

    def transcribe(
        self,
        clip: AudioClip | None,
        *,
        noise_floor_override: float | None = None,
    ) -> SpeechResult:
        """Transcribe an `AudioClip` safely without leaking raw exceptions."""
        if clip is None or not clip.pcm_bytes:
            return SpeechResult(status="empty", error_message="No audio captured.")

        threshold = (
            self.noise_floor_rms
            if noise_floor_override is None
            else max(0.0, float(noise_floor_override))
        )
        if clip.rms_level < threshold:
            return SpeechResult(
                status="noise",
                error_message="Audio below ambient noise threshold.",
            )

        try:
            raw_text = self._backend.recognize(
                clip, language=self.language, timeout_sec=self.timeout_sec
            )
        except TimeoutError as exc:
            return SpeechResult(status="timeout", error_message=f"STT timed out: {exc}")
        except Exception as exc:
            exc_name = type(exc).__name__
            if exc_name == "UnknownValueError":
                return SpeechResult(
                    status="unintelligible",
                    error_message="Could not understand speech.",
                )
            if exc_name == "RequestError":
                msg = str(exc)
                if "timeout" in msg.lower() or "timed out" in msg.lower():
                    return SpeechResult(status="timeout", error_message=msg)
                return SpeechResult(status="service_error", error_message=msg)
            if "timeout" in str(exc).lower() or "timed out" in str(exc).lower():
                return SpeechResult(status="timeout", error_message=str(exc))
            return SpeechResult(status="error", error_message=str(exc))

        cleaned = str(raw_text).strip()
        if not cleaned:
            return SpeechResult(status="empty", error_message="Recognized empty text.")
        return SpeechResult(status="ok", text=cleaned)
