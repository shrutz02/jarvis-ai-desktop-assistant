"""Phase 5 voice subsystem tests (mocked audio/STT/TTS, no microphone needed)."""

from __future__ import annotations

import numpy as np
import pytest

from voice.microphone import AudioClip, MicrophoneError, MicrophoneManager, VoiceState, compute_rms_level
from voice.speech_recognition import SpeechRecognizerService
from voice.text_to_speech import TextToSpeechService
from voice.wake_word import WakeWordDetector


class MockAudioBackend:
    def __init__(self, samples: np.ndarray | None = None, error: Exception | None = None) -> None:
        self.samples = samples
        self.error = error
        self.stopped = False

    def query_devices(self):
        if self.error is not None:
            raise self.error
        return [
            {"name": "Speakers", "max_input_channels": 0, "default_samplerate": 48000.0},
            {"name": "Microphone (Realtek)", "max_input_channels": 2, "default_samplerate": 44100.0},
        ]

    def record(self, *, duration_sec: float, sample_rate: int, device: int | None) -> np.ndarray:
        if self.error is not None:
            raise self.error
        assert self.samples is not None
        return self.samples

    def stop(self) -> None:
        self.stopped = True


class UnknownValueError(Exception):
    pass


class RequestError(Exception):
    pass


class MockSTTBackend:
    def __init__(self, response: str = "", error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.calls = 0

    def recognize(self, clip: AudioClip, *, language: str, timeout_sec: float) -> str:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.response


class MockTTSEngine:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.props: dict[str, object] = {}
        self.spoken: list[str] = []
        self.stopped = False

    def setProperty(self, name: str, value: object) -> None:
        self.props[name] = value

    def say(self, text: str) -> None:
        if self.fail:
            raise RuntimeError("audio driver busy")
        self.spoken.append(text)

    def runAndWait(self) -> None:
        pass

    def stop(self) -> None:
        self.stopped = True


def _clip(rms: float = 0.08, pcm: bytes = b"\x01\x00" * 1600) -> AudioClip:
    return AudioClip(pcm_bytes=pcm, sample_rate=16000, duration_sec=0.1, rms_level=rms)


def test_microphone_disabled_and_unavailable() -> None:
    disabled_mic = MicrophoneManager(enabled=False, backend=MockAudioBackend())
    with pytest.raises(MicrophoneError, match="disabled"):
        disabled_mic.record_clip(1.0)

    broken_mic = MicrophoneManager(enabled=True, backend=MockAudioBackend(error=OSError("no device")))
    with pytest.raises(MicrophoneError, match="capture failed"):
        broken_mic.record_clip(1.0)
    with pytest.raises(MicrophoneError, match="query audio devices"):
        broken_mic.list_input_devices()


def test_microphone_lists_inputs_and_records_audio() -> None:
    loud = np.full((1600, 1), 2000, dtype=np.int16)
    mic = MicrophoneManager(enabled=True, backend=MockAudioBackend(samples=loud))

    devices = mic.list_input_devices()
    assert len(devices) == 1
    assert devices[0].name == "Microphone (Realtek)"

    clip = mic.record_clip(0.1)
    assert clip.rms_level == pytest.approx(compute_rms_level(loud))
    assert clip.rms_level > 0.05
    assert len(clip.pcm_bytes) == 3200


def test_stt_handles_empty_noise_unintelligible_timeout_and_success() -> None:
    # Empty audio
    empty_res = SpeechRecognizerService(backend=MockSTTBackend()).transcribe(None)
    assert empty_res.status == "empty" and empty_res.ok is False

    # Background noise below threshold skips STT backend completely
    noise_backend = MockSTTBackend(response="should not run")
    noise_res = SpeechRecognizerService(noise_floor_rms=0.02, backend=noise_backend).transcribe(_clip(rms=0.004))
    assert noise_res.status == "noise"
    assert noise_backend.calls == 0

    # Unintelligible speech
    unk_res = SpeechRecognizerService(backend=MockSTTBackend(error=UnknownValueError())).transcribe(_clip())
    assert unk_res.status == "unintelligible"

    # API timeout
    to_res = SpeechRecognizerService(backend=MockSTTBackend(error=RequestError("request timed out"))).transcribe(_clip())
    assert to_res.status == "timeout"

    # Non-timeout service error
    svc_res = SpeechRecognizerService(backend=MockSTTBackend(error=RequestError("503 unavailable"))).transcribe(_clip())
    assert svc_res.status == "service_error"

    # Empty text returned
    blank_res = SpeechRecognizerService(backend=MockSTTBackend(response="   ")).transcribe(_clip())
    assert blank_res.status == "empty"

    # Success
    ok_res = SpeechRecognizerService(backend=MockSTTBackend(response=" Hey Jarvis, what time is it? ")).transcribe(_clip())
    assert ok_res.ok is True
    assert ok_res.text == "Hey Jarvis, what time is it?"


def test_wake_word_detection_and_configuration() -> None:
    detector = WakeWordDetector("Hey Jarvis")

    m1 = detector.detect("Hey Jarvis, what time is it?")
    assert m1.detected is True
    assert m1.command == "what time is it"

    m2 = detector.detect("hey jarvis")
    assert m2.detected is True
    assert m2.command == ""

    m3 = detector.detect("open my browser please")
    assert m3.detected is False

    detector.set_wake_word("Computer")
    assert detector.detect("Computer, explain firewalls").command == "explain firewalls"
    with pytest.raises(ValueError):
        detector.set_wake_word("   ")


def test_tts_controls_error_handling_and_voice_states() -> None:
    engine = MockTTSEngine()
    tts = TextToSpeechService(rate=180, volume=0.75, engine_factory=lambda: engine)

    assert tts.speak("Systems online.") is True
    assert engine.props["rate"] == 180
    assert engine.props["volume"] == 0.75
    assert engine.spoken == ["Systems online."]

    tts.set_rate(210)
    tts.set_volume(0.5)
    assert engine.props["rate"] == 210
    assert engine.props["volume"] == 0.5

    tts.set_enabled(False)
    assert tts.speak("Should not speak") is False
    assert engine.stopped is True

    failing = TextToSpeechService(engine_factory=lambda: MockTTSEngine(fail=True))
    assert failing.speak("Hello") is False
    assert "audio driver busy" in (failing.last_error or "")

    # Confirm all required lifecycle states exist
    assert {s.value for s in VoiceState} == {
        "sleeping",
        "listening",
        "processing",
        "speaking",
        "idle",
        "error",
    }
