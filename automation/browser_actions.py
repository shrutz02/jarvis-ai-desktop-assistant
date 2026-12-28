"""Approved website navigation actions."""

from __future__ import annotations

from collections.abc import Callable
import webbrowser

from intelligence.command_router import ActionOutcome
from safety.permissions import validate_safe_url


class BrowserActions:
    """Opens validated HTTP(S) websites via the user's default browser."""

    def __init__(self, *, opener: Callable[[str], bool] = webbrowser.open) -> None:
        self._opener = opener

    def open_website(self, target: str) -> ActionOutcome:
        url = validate_safe_url(target)
        if url is None:
            return ActionOutcome(
                success=False,
                message=f"Blocked unsafe or invalid URL: '{target}'.",
            )
        try:
            opened = bool(self._opener(url))
        except Exception as exc:
            return ActionOutcome(success=False, message=f"Could not open website: {exc}")
        if not opened:
            return ActionOutcome(success=False, message=f"Browser declined to open {url}.")
        return ActionOutcome(success=True, message=f"Opening {url}.")
