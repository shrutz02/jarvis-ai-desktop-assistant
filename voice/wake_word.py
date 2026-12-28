"""Configurable wake-word detection and command extraction."""

from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class WakeWordMatch:
    detected: bool
    command: str
    matched_phrase: str | None = None


_PUNCT_RE = re.compile(r"[^\w\s']")
_WS_RE = re.compile(r"\s+")


def _normalize(text: str) -> str:
    stripped = _PUNCT_RE.sub(" ", text.lower())
    return _WS_RE.sub(" ", stripped).strip()


class WakeWordDetector:
    """Matches a configurable wake phrase (e.g. 'hey jarvis') cleanly."""

    def __init__(self, wake_word: str = "hey jarvis") -> None:
        self._wake_word = ""
        self.set_wake_word(wake_word)

    @property
    def wake_word(self) -> str:
        return self._wake_word

    def set_wake_word(self, wake_word: str) -> None:
        normalized = _normalize(wake_word)
        if not normalized:
            raise ValueError("Wake word cannot be empty.")
        self._wake_word = normalized

    def detect(self, transcript: str) -> WakeWordMatch:
        """Check whether `transcript` contains the wake word and return trailing command."""
        if not transcript or not transcript.strip():
            return WakeWordMatch(detected=False, command="")

        norm_text = _normalize(transcript)
        pattern = r"\b" + re.escape(self._wake_word) + r"\b"
        match = re.search(pattern, norm_text)
        if not match:
            return WakeWordMatch(detected=False, command="")

        trailing = norm_text[match.end() :].strip()
        return WakeWordMatch(
            detected=True,
            command=trailing,
            matched_phrase=self._wake_word,
        )
