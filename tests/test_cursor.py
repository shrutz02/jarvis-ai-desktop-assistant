"""Phase 4 cursor controller, smoothing, calibration, and safety tests (mocked)."""

from __future__ import annotations

from pathlib import Path
import json

import pytest

from safety.emergency_stop import EmergencyStop
from vision.cursor_controller import (
    ActiveRegion,
    CalibrationSession,
    CursorConfig,
    CursorController,
    save_active_region,
)
from vision.gesture_recognition import (
    GESTURE_CLOSED_FIST,
    GESTURE_MOVE_INDEX,
    GESTURE_OPEN_PALM,
    GESTURE_PINCH_INDEX,
    GESTURE_PINCH_MIDDLE,
    GESTURE_TWO_FINGER_SCROLL,
    GestureEvent,
)
from vision.smoothing import ExponentialCursorSmoother


class MockMouseBackend:
    def __init__(self, width: int = 1920, height: int = 1080) -> None:
        self.width = width
        self.height = height
        self.moves: list[tuple[int, int]] = []
        self.clicks: list[str] = []
        self.scrolls: list[int] = []

    def size(self) -> tuple[int, int]:
        return self.width, self.height

    def move_to(self, x: int, y: int) -> None:
        self.moves.append((x, y))

    def click(self, button: str = "left") -> None:
        self.clicks.append(button)

    def scroll(self, clicks: int) -> None:
        self.scrolls.append(clicks)


def _event(
    gesture: str,
    action: str | None,
    *,
    point: tuple[float, float] | None = None,
    scroll_delta: float = 0.0,
    ts: int = 100,
) -> GestureEvent:
    return GestureEvent(
        raw_gesture=gesture,
        stable_gesture=gesture,
        action=action,
        is_stable=True,
        timestamp_ms=ts,
        cursor_point=point,
        scroll_delta=scroll_delta,
    )


def test_coordinate_mapping_and_screen_boundaries() -> None:
    backend = MockMouseBackend(1000, 500)
    cfg = CursorConfig(
        sensitivity=1.0,
        smoothing_alpha=1.0,
        jitter_deadzone_px=0.0,
        mirror_x=True,
        active_region=ActiveRegion(0.2, 0.2, 0.8, 0.8),
    )
    ctrl = CursorController(
        config=cfg, backend=backend, enabled=True, frame_already_mirrored=True
    )

    assert ctrl.map_to_screen(0.5, 0.5) == pytest.approx((499.5, 249.5))
    assert ctrl.map_to_screen(0.2, 0.2) == (0.0, 0.0)
    assert ctrl.map_to_screen(0.8, 0.8) == (999.0, 499.0)
    # Out-of-bounds clamped cleanly
    assert ctrl.map_to_screen(-0.5, 2.0) == (0.0, 499.0)


def test_mirror_x_applies_only_when_frame_not_already_mirrored() -> None:
    backend = MockMouseBackend(1000, 500)
    cfg = CursorConfig(
        mirror_x=True,
        active_region=ActiveRegion(0.0, 0.0, 1.0, 1.0),
    )
    unmirrored = CursorController(
        config=cfg, backend=backend, enabled=True, frame_already_mirrored=False
    )
    x, _ = unmirrored.map_to_screen(0.2, 0.5)
    assert x == pytest.approx(0.8 * 999.0)


def test_smoothing_and_jitter_deadzone() -> None:
    smoother = ExponentialCursorSmoother(alpha=0.5, jitter_deadzone_px=4.0)
    assert smoother.smooth(100, 100) == (100, 100)
    # Tiny jitter below deadzone stays locked
    assert smoother.smooth(102, 101) == (100, 100)
    # Larger step blends halfway
    assert smoother.smooth(120, 100) == (110, 100)
    # Reset clears memory so next move jumps cleanly without dragging
    smoother.reset()
    assert smoother.has_state is False
    assert smoother.smooth(500, 300) == (500, 300)


def test_cursor_disabled_means_no_mouse_movement_or_clicks() -> None:
    backend = MockMouseBackend()
    ctrl = CursorController(backend=backend, enabled=False)

    r1 = ctrl.apply_gesture(_event(GESTURE_MOVE_INDEX, "cursor_move", point=(0.5, 0.5)))
    r2 = ctrl.apply_gesture(_event(GESTURE_PINCH_INDEX, "left_click"))
    r3 = ctrl.apply_gesture(_event(GESTURE_TWO_FINGER_SCROLL, "scroll", scroll_delta=0.4))

    assert r1.executed is False and r1.reason == "cursor_disabled"
    assert r2.executed is False
    assert r3.executed is False
    assert backend.moves == []
    assert backend.clicks == []
    assert backend.scrolls == []


def test_cursor_pause_and_resume() -> None:
    backend = MockMouseBackend(1000, 1000)
    cfg = CursorConfig(smoothing_alpha=1.0, jitter_deadzone_px=0.0, active_region=ActiveRegion(0.0, 0.0, 1.0, 1.0))
    ctrl = CursorController(config=cfg, backend=backend, enabled=True)

    paused = ctrl.apply_gesture(_event(GESTURE_OPEN_PALM, "pause_cursor"))
    assert paused.executed is False
    assert ctrl.paused is True

    # Moving while paused resumes smoothly on the new gesture
    resumed = ctrl.apply_gesture(_event(GESTURE_MOVE_INDEX, "cursor_move", point=(0.5, 0.5)))
    assert resumed.executed is True
    assert ctrl.paused is False
    assert len(backend.moves) == 1


def test_emergency_stop_overrides_all_actions_and_fist_engages_stop() -> None:
    backend = MockMouseBackend()
    stop = EmergencyStop()
    ctrl = CursorController(emergency_stop=stop, backend=backend, enabled=True)

    fist = ctrl.apply_gesture(_event(GESTURE_CLOSED_FIST, "emergency_pause"))
    assert fist.executed is False
    assert stop.is_stopped is True

    # Even while enabled, all subsequent actions are blocked
    assert ctrl.apply_gesture(_event(GESTURE_MOVE_INDEX, "cursor_move", point=(0.5, 0.5))).reason == "emergency_stop_active"
    assert ctrl.apply_gesture(_event(GESTURE_PINCH_INDEX, "left_click")).reason == "emergency_stop_active"
    assert ctrl.apply_gesture(_event(GESTURE_PINCH_MIDDLE, "right_click")).reason == "emergency_stop_active"
    assert ctrl.apply_gesture(_event(GESTURE_TWO_FINGER_SCROLL, "scroll", scroll_delta=0.5)).reason == "emergency_stop_active"
    assert backend.moves == []
    assert backend.clicks == []
    assert backend.scrolls == []

    # Manual reset restores operation
    stop.reset()
    assert ctrl.apply_gesture(_event(GESTURE_PINCH_INDEX, "left_click")).executed is True
    assert backend.clicks == ["left"]


def test_clicks_and_scroll_dispatch() -> None:
    backend = MockMouseBackend()
    ctrl = CursorController(backend=backend, enabled=True)

    ctrl.apply_gesture(_event(GESTURE_PINCH_INDEX, "left_click"))
    ctrl.apply_gesture(_event(GESTURE_PINCH_MIDDLE, "right_click"))
    s = ctrl.apply_gesture(_event(GESTURE_TWO_FINGER_SCROLL, "scroll", scroll_delta=0.25))

    assert backend.clicks == ["left", "right"]
    assert s.executed is True
    assert backend.scrolls == [25]


def test_calibration_validation_and_persistence(tmp_path: Path) -> None:
    session = CalibrationSession()
    assert session.is_complete is False

    session.set_top_left(0.2, 0.25)
    session.set_bottom_right(0.8, 0.75)
    assert session.is_complete is True
    region = session.build_region()
    assert region == ActiveRegion(0.2, 0.25, 0.8, 0.75)

    with pytest.raises(ValueError):
        ActiveRegion(0.5, 0.5, 0.51, 0.8)  # too narrow (< 5%)

    cfg_path = tmp_path / "gestures.json"
    cfg_path.write_text(json.dumps({"cursor": {"sensitivity": 1.0}}), encoding="utf-8")
    save_active_region(region, path=cfg_path)
    saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert saved["cursor"]["active_region"]["left"] == 0.2
    assert saved["cursor"]["active_region"]["bottom"] == 0.75
