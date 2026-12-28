"""Safe, calibrated cursor controller bridging gestures to mouse actions.

Safety invariants:
- Disabled by default (`enabled=False`); never moves the OS cursor until enabled.
- Respects `EmergencyStop`; when engaged, movement, clicks, and scrolls halt
  immediately and `emergency_pause` gestures latch the shared stop controller.
- Uses an injectable `MouseBackend` protocol so tests never touch the real mouse.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Protocol

from config.settings import GESTURES_CONFIG_PATH, load_gesture_config
from safety.emergency_stop import EmergencyStop
from vision.gesture_recognition import GestureEvent
from vision.smoothing import ExponentialCursorSmoother


class MouseBackend(Protocol):
    """Minimal mouse/media backend interface (implemented by PyAutoGUI or test mocks)."""

    def size(self) -> tuple[int, int]:
        ...

    def move_to(self, x: int, y: int) -> None:
        ...

    def click(self, button: str = "left") -> None:
        ...

    def scroll(self, clicks: int) -> None:
        ...

    def hotkey(self, *keys: str) -> None:
        ...

    def press_key(self, key: str) -> None:
        ...


class PyAutoGUIBackend:
    """Lazy PyAutoGUI adapter keeping PyAutoGUI's corner fail-safe active."""

    def __init__(self) -> None:
        self._pyautogui: Any | None = None

    def _lib(self) -> Any:
        if self._pyautogui is None:
            import pyautogui

            # Preserve OS corner fail-safe as an extra physical safety escape hatch
            pyautogui.FAILSAFE = True
            pyautogui.PAUSE = 0.0
            self._pyautogui = pyautogui
        return self._pyautogui

    def size(self) -> tuple[int, int]:
        w, h = self._lib().size()
        return int(w), int(h)

    def move_to(self, x: int, y: int) -> None:
        self._lib().moveTo(int(x), int(y), _pause=False)

    def click(self, button: str = "left") -> None:
        self._lib().click(button=button, _pause=False)

    def scroll(self, clicks: int) -> None:
        self._lib().scroll(int(clicks), _pause=False)

    def hotkey(self, *keys: str) -> None:
        self._lib().hotkey(*keys, _pause=False)

    def press_key(self, key: str) -> None:
        self._lib().press(key, _pause=False)


@dataclass(frozen=True)
class ActiveRegion:
    """Normalized webcam tracking box mapped to the full desktop screen."""

    left: float = 0.15
    top: float = 0.15
    right: float = 0.85
    bottom: float = 0.85

    def __post_init__(self) -> None:
        if not (0.0 <= self.left < self.right <= 1.0):
            raise ValueError(f"Invalid horizontal active region: ({self.left}, {self.right})")
        if not (0.0 <= self.top < self.bottom <= 1.0):
            raise ValueError(f"Invalid vertical active region: ({self.top}, {self.bottom})")
        if (self.right - self.left) < 0.05 or (self.bottom - self.top) < 0.05:
            raise ValueError("Active region must be at least 5% wide and tall.")

    def to_dict(self) -> dict[str, float]:
        return {
            "left": round(self.left, 4),
            "top": round(self.top, 4),
            "right": round(self.right, 4),
            "bottom": round(self.bottom, 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ActiveRegion:
        return cls(
            left=float(data.get("left", 0.15)),
            top=float(data.get("top", 0.15)),
            right=float(data.get("right", 0.85)),
            bottom=float(data.get("bottom", 0.85)),
        )


@dataclass(frozen=True)
class CursorConfig:
    """Validated cursor mapping and smoothing configuration."""

    sensitivity: float = 1.0
    smoothing_alpha: float = 0.35
    jitter_deadzone_px: float = 2.5
    mirror_x: bool = True
    active_region: ActiveRegion = ActiveRegion()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CursorConfig:
        region_raw = data.get("active_region")
        region = ActiveRegion.from_dict(region_raw) if isinstance(region_raw, dict) else ActiveRegion()
        return cls(
            sensitivity=max(0.2, min(3.0, float(data.get("sensitivity", 1.0)))),
            smoothing_alpha=max(0.01, min(1.0, float(data.get("smoothing_alpha", 0.35)))),
            jitter_deadzone_px=max(0.0, float(data.get("jitter_deadzone_px", 2.5))),
            mirror_x=bool(data.get("mirror_x", True)),
            active_region=region,
        )

    @classmethod
    def from_file(cls, path: Path | None = None) -> CursorConfig:
        raw = load_gesture_config(path)
        cursor_data = raw.get("cursor", {})
        return cls.from_dict(cursor_data if isinstance(cursor_data, dict) else {})


@dataclass(frozen=True)
class CursorActionResult:
    """Outcome summary emitted after applying one `GestureEvent`."""

    executed: bool
    action: str | None
    position: tuple[int, int] | None = None
    scroll_clicks: int = 0
    reason: str | None = None


class CalibrationSession:
    """Two-corner interactive calibration helper for defining `ActiveRegion`."""

    def __init__(self) -> None:
        self._corner_a: tuple[float, float] | None = None
        self._corner_b: tuple[float, float] | None = None

    @property
    def is_complete(self) -> bool:
        return self._corner_a is not None and self._corner_b is not None

    def reset(self) -> None:
        self._corner_a = None
        self._corner_b = None

    def set_top_left(self, norm_x: float, norm_y: float) -> None:
        self._corner_a = (max(0.0, min(1.0, float(norm_x))), max(0.0, min(1.0, float(norm_y))))

    def set_bottom_right(self, norm_x: float, norm_y: float) -> None:
        self._corner_b = (max(0.0, min(1.0, float(norm_x))), max(0.0, min(1.0, float(norm_y))))

    def build_region(self) -> ActiveRegion:
        if self._corner_a is None or self._corner_b is None:
            raise ValueError("Both calibration corners must be recorded first.")
        left = min(self._corner_a[0], self._corner_b[0])
        right = max(self._corner_a[0], self._corner_b[0])
        top = min(self._corner_a[1], self._corner_b[1])
        bottom = max(self._corner_a[1], self._corner_b[1])
        return ActiveRegion(left=left, top=top, right=right, bottom=bottom)


def save_active_region(region: ActiveRegion, path: Path | None = None) -> None:
    """Persist calibrated `ActiveRegion` cleanly into `config/gestures.json`."""
    target = path if path is not None else GESTURES_CONFIG_PATH
    with target.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    cursor_section = data.setdefault("cursor", {})
    cursor_section["active_region"] = region.to_dict()
    with target.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


class CursorController:
    """Coordinates gesture events, smoothing, calibration, and safety overrides."""

    def __init__(
        self,
        *,
        config: CursorConfig | None = None,
        emergency_stop: EmergencyStop | None = None,
        backend: MouseBackend | None = None,
        enabled: bool = False,
        frame_already_mirrored: bool = True,
    ) -> None:
        self.config = config if config is not None else CursorConfig.from_file()
        self.emergency_stop = emergency_stop if emergency_stop is not None else EmergencyStop()
        self._backend: MouseBackend = backend if backend is not None else PyAutoGUIBackend()
        self._smoother = ExponentialCursorSmoother(
            alpha=self.config.smoothing_alpha,
            jitter_deadzone_px=self.config.jitter_deadzone_px,
        )

        # Safety default: OFF until explicitly toggled on by the user
        self._enabled = bool(enabled)
        self._paused = False
        # When CameraManager flips frames horizontally, avoid double-mirroring
        self.frame_already_mirrored = bool(frame_already_mirrored)
        self._last_position: tuple[int, int] | None = None

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def last_position(self) -> tuple[int, int] | None:
        return self._last_position

    def set_enabled(self, enabled: bool) -> None:
        """Explicit ON/OFF toggle for cursor control."""
        self._enabled = bool(enabled)
        if not self._enabled:
            self._smoother.reset()

    def set_sensitivity(self, sensitivity: float) -> None:
        """Adjust cursor sensitivity safely within [0.2, 3.0]."""
        clamped = max(0.2, min(3.0, float(sensitivity)))
        self.config = CursorConfig(
            sensitivity=clamped,
            smoothing_alpha=self.config.smoothing_alpha,
            jitter_deadzone_px=self.config.jitter_deadzone_px,
            mirror_x=self.config.mirror_x,
            active_region=self.config.active_region,
        )

    def set_smoothing(self, alpha: float) -> None:
        self._smoother.set_alpha(alpha)
        self.config = CursorConfig(
            sensitivity=self.config.sensitivity,
            smoothing_alpha=self._smoother.alpha,
            jitter_deadzone_px=self.config.jitter_deadzone_px,
            mirror_x=self.config.mirror_x,
            active_region=self.config.active_region,
        )

    def set_active_region(self, region: ActiveRegion) -> None:
        self.config = CursorConfig(
            sensitivity=self.config.sensitivity,
            smoothing_alpha=self.config.smoothing_alpha,
            jitter_deadzone_px=self.config.jitter_deadzone_px,
            mirror_x=self.config.mirror_x,
            active_region=region,
        )
        self._smoother.reset()

    def map_to_screen(self, norm_x: float, norm_y: float) -> tuple[float, float]:
        """Map normalized webcam coordinates into clamped screen pixel coordinates."""
        x = float(norm_x)
        y = float(norm_y)

        if self.config.mirror_x and not self.frame_already_mirrored:
            x = 1.0 - x

        region = self.config.active_region
        nx = (x - region.left) / (region.right - region.left)
        ny = (y - region.top) / (region.bottom - region.top)

        # Apply sensitivity centered around screen midpoint
        nx = 0.5 + (nx - 0.5) * self.config.sensitivity
        ny = 0.5 + (ny - 0.5) * self.config.sensitivity

        nx = max(0.0, min(1.0, nx))
        ny = max(0.0, min(1.0, ny))

        screen_w, screen_h = self._backend.size()
        max_x = max(0, screen_w - 1)
        max_y = max(0, screen_h - 1)
        return nx * max_x, ny * max_y

    def apply_gesture(self, event: GestureEvent) -> CursorActionResult:
        """Execute a `GestureEvent` safely, honoring pause, toggle, and emergency stop."""
        # Closed fist always engages global emergency stop even if cursor is paused
        if event.action == "emergency_pause":
            self.emergency_stop.trigger("Closed fist gesture detected")
            self._smoother.reset()
            return CursorActionResult(
                executed=False,
                action="emergency_pause",
                reason="emergency_stop_engaged",
            )

        if self.emergency_stop.is_stopped:
            self._smoother.reset()
            return CursorActionResult(
                executed=False,
                action=event.action,
                reason="emergency_stop_active",
            )

        if not self._enabled:
            return CursorActionResult(
                executed=False,
                action=event.action,
                reason="cursor_disabled",
            )

        if event.action == "pause_cursor":
            if not self._paused:
                self._paused = True
                self._smoother.reset()
            return CursorActionResult(
                executed=False,
                action="pause_cursor",
                reason="cursor_paused",
            )

        # Any active non-pause gesture releases open-palm pause
        if self._paused and event.action is not None:
            self._paused = False

        if event.action == "cursor_move" and event.cursor_point is not None:
            raw_x, raw_y = self.map_to_screen(*event.cursor_point)
            smooth_x, smooth_y = self._smoother.smooth(raw_x, raw_y)
            screen_w, screen_h = self._backend.size()
            smooth_x = max(0, min(max(0, screen_w - 1), smooth_x))
            smooth_y = max(0, min(max(0, screen_h - 1), smooth_y))
            try:
                self._backend.move_to(smooth_x, smooth_y)
            except Exception as exc:
                return CursorActionResult(
                    executed=False,
                    action="cursor_move",
                    reason=f"backend_error: {exc}",
                )
            self._last_position = (smooth_x, smooth_y)
            return CursorActionResult(
                executed=True,
                action="cursor_move",
                position=(smooth_x, smooth_y),
            )

        if event.action == "left_click":
            try:
                self._backend.click(button="left")
            except Exception as exc:
                return CursorActionResult(
                    executed=False, action="left_click", reason=f"backend_error: {exc}"
                )
            return CursorActionResult(executed=True, action="left_click", position=self._last_position)

        if event.action == "right_click":
            try:
                self._backend.click(button="right")
            except Exception as exc:
                return CursorActionResult(
                    executed=False, action="right_click", reason=f"backend_error: {exc}"
                )
            return CursorActionResult(executed=True, action="right_click", position=self._last_position)

        if event.action == "scroll" and event.scroll_delta != 0.0:
            clicks = int(round(event.scroll_delta * 100))
            if clicks == 0:
                clicks = 1 if event.scroll_delta > 0 else -1
            try:
                self._backend.scroll(clicks)
            except Exception as exc:
                return CursorActionResult(
                    executed=False, action="scroll", reason=f"backend_error: {exc}"
                )
            return CursorActionResult(executed=True, action="scroll", scroll_clicks=clicks)

        if event.action == "next_tab":
            try:
                self._backend.hotkey("ctrl", "tab")
            except Exception as exc:
                return CursorActionResult(executed=False, action="next_tab", reason=f"backend_error: {exc}")
            return CursorActionResult(executed=True, action="next_tab")

        if event.action == "prev_tab":
            try:
                self._backend.hotkey("ctrl", "shift", "tab")
            except Exception as exc:
                return CursorActionResult(executed=False, action="prev_tab", reason=f"backend_error: {exc}")
            return CursorActionResult(executed=True, action="prev_tab")

        if event.action == "media_play_pause":
            try:
                self._backend.press_key("playpause")
            except Exception as exc:
                return CursorActionResult(
                    executed=False, action="media_play_pause", reason=f"backend_error: {exc}"
                )
            return CursorActionResult(executed=True, action="media_play_pause")

        if event.action is None:
            self._smoother.reset()
        return CursorActionResult(executed=False, action=event.action, reason="no_action")
