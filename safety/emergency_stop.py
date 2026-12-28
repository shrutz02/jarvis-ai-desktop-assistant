"""Thread-safe global emergency stop controller.

When engaged, all automated cursor movement, gesture-triggered clicks, and
desktop automation must halt immediately until manually reset by the user.
"""

from __future__ import annotations

from collections.abc import Callable
from threading import Lock


class EmergencyStop:
    """Shared emergency-stop latch safe for access from background workers."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._stopped = False
        self._reason: str | None = None
        self._listeners: list[Callable[[bool, str | None], None]] = []

    @property
    def is_stopped(self) -> bool:
        with self._lock:
            return self._stopped

    @property
    def reason(self) -> str | None:
        with self._lock:
            return self._reason

    def trigger(self, reason: str = "Manual emergency stop") -> None:
        """Engage emergency stop and notify registered listeners."""
        with self._lock:
            if self._stopped and self._reason == reason:
                return
            self._stopped = True
            self._reason = reason
            listeners = list(self._listeners)
        for callback in listeners:
            callback(True, reason)

    def reset(self) -> None:
        """Manually disengage emergency stop and notify registered listeners."""
        with self._lock:
            if not self._stopped:
                return
            self._stopped = False
            self._reason = None
            listeners = list(self._listeners)
        for callback in listeners:
            callback(False, None)

    def subscribe(self, callback: Callable[[bool, str | None], None]) -> None:
        """Register a listener invoked as `callback(is_stopped, reason)`."""
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def unsubscribe(self, callback: Callable[[bool, str | None], None]) -> None:
        """Remove a previously registered listener if present."""
        with self._lock:
            if callback in self._listeners:
                self._listeners.remove(callback)
