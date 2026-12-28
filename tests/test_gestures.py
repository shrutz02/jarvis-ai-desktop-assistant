"""Phase 3 gesture recognition tests (no webcam or OS mouse actions needed)."""

from __future__ import annotations

import math

from vision.gesture_recognition import (
    GESTURE_CLOSED_FIST,
    GESTURE_MOVE_INDEX,
    GESTURE_NONE,
    GESTURE_OPEN_PALM,
    GESTURE_PINCH_INDEX,
    GESTURE_PINCH_MIDDLE,
    GESTURE_TWO_FINGER_SCROLL,
    GestureConfig,
    GestureRecognizer,
)
from vision.hand_tracker import LandmarkPoint, TrackingResult


def _make_tracking_result(
    coords: list[tuple[float, float]],
    *,
    timestamp_ms: int = 1000,
    status: str = "tracking",
) -> TrackingResult:
    landmarks = tuple(LandmarkPoint(x=x, y=y, z=0.0) for x, y in coords)
    return TrackingResult(status=status, timestamp_ms=timestamp_ms, landmarks=landmarks)


def _open_palm(scale: float = 1.0, dy: float = 0.0) -> list[tuple[float, float]]:
    base = [
        (0.50, 0.80),  # 0 wrist
        (0.44, 0.74), (0.39, 0.67), (0.35, 0.61), (0.31, 0.56),  # thumb 1-4
        (0.44, 0.60), (0.43, 0.49), (0.43, 0.41), (0.43, 0.34),  # index 5-8
        (0.50, 0.58), (0.50, 0.46), (0.50, 0.38), (0.50, 0.30),  # middle 9-12
        (0.56, 0.60), (0.57, 0.49), (0.57, 0.41), (0.57, 0.34),  # ring 13-16
        (0.62, 0.64), (0.64, 0.55), (0.65, 0.48), (0.66, 0.42),  # pinky 17-20
    ]
    cx, cy = 0.50, 0.60
    return [(cx + (x - cx) * scale, cy + (y - cy) * scale + dy) for x, y in base]


def _closed_fist() -> list[tuple[float, float]]:
    return [
        (0.50, 0.80),  # 0 wrist
        (0.45, 0.74), (0.43, 0.68), (0.46, 0.65), (0.49, 0.63),  # thumb curled across palm
        (0.44, 0.62), (0.44, 0.56), (0.45, 0.61), (0.46, 0.65),  # index curled
        (0.50, 0.60), (0.50, 0.54), (0.50, 0.60), (0.50, 0.65),  # middle curled
        (0.56, 0.62), (0.56, 0.56), (0.55, 0.62), (0.54, 0.66),  # ring curled
        (0.61, 0.65), (0.61, 0.60), (0.59, 0.64), (0.58, 0.68),  # pinky curled
    ]


def _index_point() -> list[tuple[float, float]]:
    coords = _closed_fist()
    coords[6] = (0.44, 0.49)
    coords[7] = (0.44, 0.40)
    coords[8] = (0.44, 0.32)  # index extended
    return coords


def _two_fingers(dy: float = 0.0) -> list[tuple[float, float]]:
    coords = _index_point()
    coords[10] = (0.50, 0.47 + dy)
    coords[11] = (0.50, 0.39 + dy)
    coords[12] = (0.50, 0.31 + dy)  # middle extended too
    coords[6] = (0.44, 0.49 + dy)
    coords[7] = (0.44, 0.40 + dy)
    coords[8] = (0.44, 0.32 + dy)
    return coords


def _pinch_index(gap: float = 0.02, scale: float = 1.0) -> list[tuple[float, float]]:
    coords = _open_palm(scale=1.0)
    # Place thumb tip and index tip separated by `gap` (relative to palm scale ~0.22)
    coords[4] = (0.45, 0.48)
    coords[8] = (0.45 + gap, 0.48)
    cx, cy = 0.50, 0.60
    return [(cx + (x - cx) * scale, cy + (y - cy) * scale) for x, y in coords]


def _pinch_middle(gap: float = 0.02) -> list[tuple[float, float]]:
    coords = _open_palm()
    coords[4] = (0.50, 0.46)
    coords[12] = (0.50 + gap, 0.46)
    return coords


def _feed(recognizer: GestureRecognizer, coords: list[tuple[float, float]], frames: int, start_ms: int = 0, step_ms: int = 40):
    event = None
    for i in range(frames):
        event = recognizer.update(_make_tracking_result(coords, timestamp_ms=start_ms + i * step_ms))
    assert event is not None
    return event


def test_open_palm_pauses_cursor_after_stability() -> None:
    rec = GestureRecognizer(GestureConfig(stability_frames=3, debounce_ms=200))
    # First frame is not stable yet
    e1 = rec.update(_make_tracking_result(_open_palm(), timestamp_ms=0))
    assert e1.raw_gesture == GESTURE_OPEN_PALM
    assert e1.is_stable is False
    assert e1.action is None

    e3 = _feed(rec, _open_palm(), frames=2, start_ms=40)
    assert e3.stable_gesture == GESTURE_OPEN_PALM
    assert e3.is_stable is True
    assert e3.action == "pause_cursor"


def test_closed_fist_triggers_emergency_pause_once() -> None:
    rec = GestureRecognizer(GestureConfig(stability_frames=2, fist_stability_frames=5, debounce_ms=300))
    # Brief accidental fist (< 5 frames) does NOT trigger emergency stop
    brief = _feed(rec, _closed_fist(), frames=4, start_ms=0)
    assert brief.action is None

    # Deliberate hold (5th frame) triggers emergency_pause once
    triggered = rec.update(_make_tracking_result(_closed_fist(), timestamp_ms=160))
    assert triggered.stable_gesture == GESTURE_CLOSED_FIST
    assert triggered.action == "emergency_pause"

    # Holding fist does NOT spam emergency_pause every frame
    held = rec.update(_make_tracking_result(_closed_fist(), timestamp_ms=200))
    assert held.stable_gesture == GESTURE_CLOSED_FIST
    assert held.action is None


def test_index_finger_movement_returns_cursor_point() -> None:
    rec = GestureRecognizer(GestureConfig(stability_frames=2))
    event = _feed(rec, _index_point(), frames=2, start_ms=0)
    assert event.stable_gesture == GESTURE_MOVE_INDEX
    assert event.action == "cursor_move"
    assert event.cursor_point == (0.44, 0.32)


def test_pinch_left_and_right_click_are_one_shot_and_depth_invariant() -> None:
    rec = GestureRecognizer(GestureConfig(stability_frames=2, debounce_ms=200))
    # Left click works even when hand is scaled down (farther from camera)
    first = _feed(rec, _pinch_index(gap=0.02, scale=0.6), frames=2, start_ms=0)
    assert first.stable_gesture == GESTURE_PINCH_INDEX
    assert first.action == "left_click"

    # Sustained pinch does NOT trigger repeated clicks
    held = rec.update(_make_tracking_result(_pinch_index(gap=0.02, scale=0.6), timestamp_ms=300))
    assert held.stable_gesture == GESTURE_PINCH_INDEX
    assert held.action is None

    # Hysteresis band: relaxing slightly above engage (0.32) but below release (0.45) stays latched
    mid = rec.update(_make_tracking_result(_pinch_index(gap=0.085, scale=1.0), timestamp_ms=400))
    assert mid.raw_gesture == GESTURE_PINCH_INDEX
    assert mid.action is None

    # Fully releasing and returning to right-click pinch triggers right_click
    _feed(rec, _open_palm(), frames=2, start_ms=500)
    right = _feed(rec, _pinch_middle(gap=0.02), frames=2, start_ms=700)
    assert right.stable_gesture == GESTURE_PINCH_MIDDLE
    assert right.action == "right_click"


def test_false_pinch_prevention_single_noisy_frame() -> None:
    rec = GestureRecognizer(GestureConfig(stability_frames=3, debounce_ms=200))
    _feed(rec, _open_palm(), frames=3, start_ms=0)

    # One stray pinch frame should NOT fire a click (stays on previous safe state)
    noisy = rec.update(_make_tracking_result(_pinch_index(gap=0.01), timestamp_ms=120))
    assert noisy.action != "left_click"
    assert noisy.stable_gesture == GESTURE_OPEN_PALM

    # Next frame back to open palm clears candidate without clicking
    back = rec.update(_make_tracking_result(_open_palm(), timestamp_ms=160))
    assert back.action != "left_click"
    assert back.stable_gesture == GESTURE_OPEN_PALM


def test_pinch_debounce_blocks_rapid_retrigger() -> None:
    rec = GestureRecognizer(GestureConfig(stability_frames=2, debounce_ms=500))
    e1 = _feed(rec, _pinch_index(gap=0.02), frames=2, start_ms=100)
    assert e1.action == "left_click"

    # Quick release and re-pinch within 500ms debounce window
    _feed(rec, _open_palm(), frames=2, start_ms=200)
    e2 = _feed(rec, _pinch_index(gap=0.02), frames=2, start_ms=320)
    assert e2.stable_gesture == GESTURE_PINCH_INDEX
    assert e2.action is None

    # After debounce expires and re-pinched -> fires again
    _feed(rec, _open_palm(), frames=2, start_ms=500)
    e3 = _feed(rec, _pinch_index(gap=0.02), frames=2, start_ms=750)
    assert e3.action == "left_click"


def test_two_finger_vertical_scroll_and_deadzone() -> None:
    rec = GestureRecognizer(GestureConfig(stability_frames=2, scroll_deadzone=0.02, scroll_multiplier=10.0))
    start = _feed(rec, _two_fingers(dy=0.0), frames=2, start_ms=0)
    assert start.stable_gesture == GESTURE_TWO_FINGER_SCROLL
    assert start.scroll_delta == 0.0

    # Tiny jitter below deadzone -> suppressed
    jitter = rec.update(_make_tracking_result(_two_fingers(dy=-0.005), timestamp_ms=80))
    assert jitter.scroll_delta == 0.0
    assert jitter.action is None

    # Clear upward movement (negative y) -> positive scroll delta
    up = rec.update(_make_tracking_result(_two_fingers(dy=-0.05), timestamp_ms=120))
    assert up.action == "scroll"
    assert math.isclose(up.scroll_delta, 0.5, abs_tol=1e-3)

    # Clear downward movement -> negative scroll delta
    down = rec.update(_make_tracking_result(_two_fingers(dy=0.03), timestamp_ms=160))
    assert down.action == "scroll"
    assert down.scroll_delta < 0.0


def test_tracking_loss_resets_state_and_sensitivity_scales_thresholds() -> None:
    rec = GestureRecognizer(GestureConfig(stability_frames=2, pinch_threshold=0.30, pinch_release_threshold=0.45))
    _feed(rec, _pinch_index(gap=0.02), frames=2, start_ms=0)

    lost = rec.update(TrackingResult(status="tracking_lost", timestamp_ms=100))
    assert lost.stable_gesture == GESTURE_NONE
    assert lost.action is None

    # Moderate gap (~0.39 palm ratio): misses at sensitivity 0.8, triggers at sensitivity 1.5
    borderline = _pinch_index(gap=0.085)
    rec.set_sensitivity(0.8)
    e_low = _feed(rec, borderline, frames=2, start_ms=200)
    assert e_low.raw_gesture != GESTURE_PINCH_INDEX

    rec.set_sensitivity(1.5)
    e_high = _feed(rec, borderline, frames=2, start_ms=300)
    assert e_high.raw_gesture == GESTURE_PINCH_INDEX
