"""Microphone input management built on `sounddevice` (no PyAudio required).

Safety invariants:
- Disabled by default (`enabled=False`); never records audio automatically.
- Uses an injectable `audio_backend` so tests run without a real microphone.
- Computes simple RMS energy to detect silence/noise before calling STT APIs.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Protocol

import numpy as np


class VoiceState(str, Enum):
    """Explicit voice assistant lifecycle states required by the specification."""

    SLEEPING = "sleeping"
    LISTENING = "listening"
    PROCESSING = "processing"
    SPEAKING = "speaking"
    IDLE = "idle"
    ERROR = "error"


class MicrophoneError(RuntimeError):
    """Raised when a microphone is unavailable, disabled, or fails to record."""


@dataclass(frozen=True)
class MicrophoneDevice:
    index: int
    name: str
    max_input_channels: int
    default_samplerate: float


@dataclass(frozen=True)
class AudioClip:
    """In-memory mono 16-bit PCM audio sample."""

    pcm_bytes: bytes
    sample_rate: int
    sample_width: int = 2
    duration_sec: float = 0.0
    rms_level: float = 0.0


class AudioBackend(Protocol):
    def query_devices(self) -> Any:
        ...

    def record(self, *, duration_sec: float, sample_rate: int, device: int | None) -> np.ndarray:
        ...

    def stop(self) -> None:
        ...


class SoundDeviceBackend:
    """Lazy `sounddevice` adapter for local Windows microphone capture."""

    def _sd(self) -> Any:
        import sounddevice as sd

        return sd

    def query_devices(self) -> Any:
        return self._sd().query_devices()

    def record(self, *, duration_sec: float, sample_rate: int, device: int | None) -> np.ndarray:
        sd = self._sd()
        frames = max(1, int(round(duration_sec * sample_rate)))
        recording = sd.rec(
            frames,
            samplerate=sample_rate,
            channels=1,
            dtype="int16",
            device=device,
        )
        sd.wait()
        return recording

    def stop(self) -> None:
        try:
            self._sd().stop()
        except Exception:
            pass


def compute_rms_level(samples: np.ndarray) -> float:
    """Return normalized RMS energy in [0.0, 1.0] for int16 or float audio."""
    if samples is None or samples.size == 0:
        return 0.0
    arr = np.asarray(samples, dtype=np.float64)
    if np.issubdtype(np.asarray(samples).dtype, np.integer):
        arr = arr / 32768.0
    mean_sq = float(np.mean(np.square(arr)))
    if not math.isfinite(mean_sq) or mean_sq <= 0.0:
        return 0.0
    return round(min(1.0, math.sqrt(mean_sq)), 5)


class MicrophoneManager:
    """Controlled, fault-tolerant microphone input manager."""

    def __init__(
        self,
        *,
        device_index: int | None = None,
        sample_rate: int = 16000,
        noise_floor_rms: float = 0.008,
        enabled: bool = False,
        backend: AudioBackend | None = None,
    ) -> None:
        self.device_index = device_index
        self.sample_rate = max(8000, int(sample_rate))
        self.noise_floor_rms = max(0.0, float(noise_floor_rms))
        self._enabled = bool(enabled)
        self._backend: AudioBackend = backend if backend is not None else SoundDeviceBackend()

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        """Explicit ON/OFF control; disabling stops any active capture."""
        self._enabled = bool(enabled)
        if not self._enabled:
            self.stop()

    def set_device(self, device_index: int | None) -> None:
        self.device_index = device_index

    def list_input_devices(self) -> list[MicrophoneDevice]:
        """List available microphone input devices without starting capture."""
        try:
            raw_devices = self._backend.query_devices()
        except Exception as exc:
            raise MicrophoneError(f"Unable to query audio devices: {exc}") from exc

        devices: list[MicrophoneDevice] = []
        for idx, info in enumerate(raw_devices):
            max_in = int(info.get("max_input_channels", 0))
            if max_in > 0:
                devices.append(
                    MicrophoneDevice(
                        index=idx,
                        name=str(info.get("name", f"Input {idx}")),
                        max_input_channels=max_in,
                        default_samplerate=float(info.get("default_samplerate", self.sample_rate)),
                    )
                )
        return devices

    def record_clip(self, duration_sec: float = 4.0) -> AudioClip:
        """Record a short mono 16-bit PCM clip in memory."""
        if not self._enabled:
            raise MicrophoneError("Microphone is disabled.")

        duration = max(0.2, min(30.0, float(duration_sec)))
        try:
            samples = self._backend.record(
                duration_sec=duration,
                sample_rate=self.sample_rate,
                device=self.device_index,
            )
        except Exception as exc:
            raise MicrophoneError(f"Microphone capture failed: {exc}") from exc

        if samples is None or getattr(samples, "size", 0) == 0:
            raise MicrophoneError("Microphone returned empty audio data.")

        arr = np.asarray(samples)
        if arr.dtype != np.int16:
            clipped = np.clip(arr, -1.0, 1.0)
            arr = (clipped * 32767.0).astype(np.int16)

        rms = compute_rms_level(arr)
        return AudioClip(
            pcm_bytes=arr.tobytes(),
            sample_rate=self.sample_rate,
            sample_width=2,
            duration_sec=round(arr.size / float(self.sample_rate), 3),
            rms_level=rms,
        )

    def calibrate_noise_floor(self, duration_sec: float = 0.8) -> float:
        """Sample brief ambient room noise and set RMS threshold above it."""
        clip = self.record_clip(duration_sec=duration_sec)
        self.noise_floor_rms = round(max(0.005, clip.rms_level * 1.8), 5)
        return self.noise_floor_rms

    def stop(self) -> None:
        self._backend.stop()

    def close(self) -> None:
        self._enabled = False
        self.stop()
