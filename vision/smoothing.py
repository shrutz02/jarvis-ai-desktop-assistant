"""Cursor movement smoothing and jitter-reduction filters."""

from __future__ import annotations

import math


class ExponentialCursorSmoother:
    """EMA position filter with a pixel deadzone to eliminate micro-jitter.

    When the pointer moves less than `jitter_deadzone_px` from the last emitted
    position, the output holds steady. Larger moves blend smoothly toward the
    target according to `alpha` (0 < alpha <= 1; higher = snappier).
    """

    def __init__(
        self,
        *,
        alpha: float = 0.35,
        jitter_deadzone_px: float = 2.5,
    ) -> None:
        self.alpha = max(0.01, min(1.0, float(alpha)))
        self.jitter_deadzone_px = max(0.0, float(jitter_deadzone_px))
        self._last_x: float | None = None
        self._last_y: float | None = None

    @property
    def has_state(self) -> bool:
        return self._last_x is not None and self._last_y is not None

    def set_alpha(self, alpha: float) -> None:
        """Update smoothing factor safely within [0.01, 1.0]."""
        self.alpha = max(0.01, min(1.0, float(alpha)))

    def set_deadzone(self, deadzone_px: float) -> None:
        """Update pixel jitter deadzone safely (>= 0)."""
        self.jitter_deadzone_px = max(0.0, float(deadzone_px))

    def reset(self) -> None:
        """Clear filter memory so resuming does not drag from an old corner."""
        self._last_x = None
        self._last_y = None

    def smooth(self, target_x: float, target_y: float) -> tuple[int, int]:
        """Return smoothed integer screen coordinates for `(target_x, target_y)`."""
        if self._last_x is None or self._last_y is None:
            self._last_x = float(target_x)
            self._last_y = float(target_y)
            return int(round(self._last_x)), int(round(self._last_y))

        dx = float(target_x) - self._last_x
        dy = float(target_y) - self._last_y
        if math.hypot(dx, dy) < self.jitter_deadzone_px:
            return int(round(self._last_x)), int(round(self._last_y))

        self._last_x = self._last_x + self.alpha * dx
        self._last_y = self._last_y + self.alpha * dy
        return int(round(self._last_x)), int(round(self._last_y))
