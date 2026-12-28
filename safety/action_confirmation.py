"""Sensitive-action confirmation contracts and fail-safe defaults."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ConfirmationRequest:
    """Details shown to the user before executing a sensitive action."""

    intent_name: str
    target: str | None
    message: str
    risk_level: str = "medium"  # "low" | "medium" | "high"


class ActionConfirmer(Protocol):
    """Confirms whether a sensitive action may proceed."""

    def confirm(self, request: ConfirmationRequest) -> bool:
        ...


class DenyByDefaultConfirmer:
    """Fail-safe confirmer used when no interactive UI dialog is attached."""

    def confirm(self, request: ConfirmationRequest) -> bool:
        return False


class CallbackConfirmer:
    """Adapter wrapping a simple UI/test callback `(ConfirmationRequest) -> bool`."""

    def __init__(self, callback: Callable[[ConfirmationRequest], bool]) -> None:
        self._callback = callback

    def confirm(self, request: ConfirmationRequest) -> bool:
        return bool(self._callback(request))
