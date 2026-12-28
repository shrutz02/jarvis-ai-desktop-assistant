"""Phase 2 hand tracking & camera tests (hardware-mocked, no webcam required)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pytest

from vision.camera import CameraError, CameraManager, assess_lighting, enhance_low_light_frame
from vision.hand_tracker import (
    DEFAULT_MODEL_PATH,
    HAND_CONNECTIONS,
    HandTracker,
    draw_hand_overlay,
    validate_landmarks,
)


@dataclass
class FakeLandmark:
    x: float
    y: float
    z: float = 0.0


@dataclass
class FakeCategory:
    category_name: str
    score: float


@dataclass
class FakeDetection:
    hand_landmarks: list[list[FakeLandmark]]
    handedness: list[list[FakeCategory]]


def make_open_hand_landmarks(dx: float = 0.0, dy: float = 0.0) -> list[FakeLandmark]:
    """Synthetic upright right-hand palm facing the camera (21 valid landmarks)."""
    coords = [
        (0.50, 0.80),  # 0 wrist
        (0.44, 0.74), (0.39, 0.67), (0.35, 0.61), (0.31, 0.56),  # thumb 1-4
        (0.44, 0.60), (0.43, 0.49), (0.43, 0.41), (0.43, 0.34),  # index 5-8
        (0.50, 0.58), (0.50, 0.46), (0.50, 0.38), (0.50, 0.30),  # middle 9-12
        (0.56, 0.60), (0.57, 0.49), (0.57, 0.41), (0.57, 0.34),  # ring 13-16
        (0.62, 0.64), (0.64, 0.55), (0.65, 0.48), (0.66, 0.42),  # pinky 17-20
    ]
    return [FakeLandmark(x + dx, y + dy, 0.0) for x, y in coords]


class FakeLandmarker:
    def __init__(self, responses: list[FakeDetection] | None = None, error: Exception | None = None) -> None:
        self.responses = list(responses or [])
        self.error = error
        self.calls: list[int] = []
        self.closed = False

    def detect_for_video(self, image: Any, timestamp_ms: int) -> FakeDetection:
        self.calls.append(timestamp_ms)
        if self.error is not None:
            raise self.error
        if not self.responses:
            return FakeDetection(hand_landmarks=[], handedness=[])
        return self.responses.pop(0)

    def close(self) -> None:
        self.closed = True


class FakeVideoCapture:
    def __init__(self, *, opened: bool = True, frames: list[tuple[bool, np.ndarray | None]] | None = None) -> None:
        self._opened = opened
        self._frames = list(frames or [])
        self.released = False
        self.props: dict[int, float] = {}

    def isOpened(self) -> bool:
        return self._opened

    def set(self, prop: int, value: float) -> bool:
        self.props[prop] = value
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._frames:
            return False, None
        return self._frames.pop(0)

    def release(self) -> None:
        self.released = True
        self._opened = False


def make_frame(value: int = 120, width: int = 160, height: int = 120) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)


def test_camera_disabled_means_no_tracking() -> None:
    fake = FakeLandmarker(
        responses=[FakeDetection([make_open_hand_landmarks()], [[FakeCategory("Right", 0.99)]])]
    )
    tracker = HandTracker(enabled=False, landmarker=fake)
    result = tracker.process_frame(make_frame(), timestamp_ms=100)
    assert result.status == "disabled"
    assert result.landmarks is None
    assert fake.calls == []


def test_no_hand_detected() -> None:
    fake = FakeLandmarker(responses=[FakeDetection([], [])])
    tracker = HandTracker(enabled=True, landmarker=fake)
    result = tracker.process_frame(make_frame(), timestamp_ms=100)
    assert result.status == "no_hand"
    assert result.landmarks is None
    assert result.hands_detected_in_frame == 0


def test_hand_detected_positions_orientation_and_movement() -> None:
    det1 = FakeDetection([make_open_hand_landmarks(0.0, 0.0)], [[FakeCategory("Right", 0.96)]])
    det2 = FakeDetection([make_open_hand_landmarks(0.05, -0.02)], [[FakeCategory("Right", 0.97)]])
    fake = FakeLandmarker(responses=[det1, det2])
    tracker = HandTracker(enabled=True, landmarker=fake)

    r1 = tracker.process_frame(make_frame(), timestamp_ms=1000)
    assert r1.status == "tracking"
    assert r1.landmarks is not None and len(r1.landmarks) == 21
    assert r1.fingers is not None
    assert all(r1.fingers.extended.values())
    assert r1.orientation is not None
    assert r1.orientation.handedness == "Right"
    assert r1.orientation.pose == "upright"
    assert r1.movement is not None and r1.movement.index_speed_per_sec == 0.0

    r2 = tracker.process_frame(make_frame(), timestamp_ms=1100)
    assert r2.status == "tracking"
    assert r2.movement is not None
    assert math.isclose(r2.movement.index_dx, 0.05, abs_tol=1e-4)
    assert math.isclose(r2.movement.index_dy, -0.02, abs_tol=1e-4)
    assert r2.movement.index_speed_per_sec > 0.0


def test_temporary_tracking_loss_then_no_hand() -> None:
    det_hand = FakeDetection([make_open_hand_landmarks()], [[FakeCategory("Right", 0.95)]])
    empty = FakeDetection([], [])
    fake = FakeLandmarker(responses=[det_hand, empty, empty, empty])
    tracker = HandTracker(enabled=True, max_lost_frames=2, landmarker=fake)

    assert tracker.process_frame(make_frame(), timestamp_ms=10).status == "tracking"

    loss1 = tracker.process_frame(make_frame(), timestamp_ms=20)
    assert loss1.status == "tracking_lost"
    assert loss1.lost_frame_count == 1
    assert loss1.landmarks is None

    loss2 = tracker.process_frame(make_frame(), timestamp_ms=30)
    assert loss2.status == "tracking_lost"
    assert loss2.lost_frame_count == 2

    gone = tracker.process_frame(make_frame(), timestamp_ms=40)
    assert gone.status == "no_hand"
    assert gone.lost_frame_count == 0


def test_multiple_hands_selects_highest_confidence() -> None:
    left_hand = make_open_hand_landmarks(dx=-0.2)
    right_hand = make_open_hand_landmarks(dx=0.1)
    det = FakeDetection(
        hand_landmarks=[left_hand, right_hand],
        handedness=[[FakeCategory("Left", 0.60)], [FakeCategory("Right", 0.94)]],
    )
    fake = FakeLandmarker(responses=[det])
    tracker = HandTracker(enabled=True, max_num_hands=1, landmarker=fake)

    result = tracker.process_frame(make_frame(), timestamp_ms=50)
    assert result.status == "tracking"
    assert result.hands_detected_in_frame == 2
    assert result.orientation is not None
    assert result.orientation.handedness == "Right"


def test_invalid_landmarks_rejected_gracefully() -> None:
    assert validate_landmarks(None) is None
    assert validate_landmarks([FakeLandmark(0.1, 0.2)] * 5) is None

    nan_hand = make_open_hand_landmarks()
    nan_hand[8] = FakeLandmark(float("nan"), 0.3, 0.0)
    assert validate_landmarks(nan_hand) is None

    oob_hand = make_open_hand_landmarks()
    oob_hand[0] = FakeLandmark(9.5, 0.3, 0.0)
    assert validate_landmarks(oob_hand) is None

    fake = FakeLandmarker(
        responses=[FakeDetection([nan_hand], [[FakeCategory("Right", 0.9)]])]
    )
    tracker = HandTracker(enabled=True, landmarker=fake)
    result = tracker.process_frame(make_frame(), timestamp_ms=100)
    assert result.status == "no_hand"
    assert result.landmarks is None


def test_tracker_handles_detector_exception_and_empty_frame() -> None:
    fake = FakeLandmarker(error=RuntimeError("model glitch"))
    tracker = HandTracker(enabled=True, landmarker=fake)

    bad_frame = tracker.process_frame(None, timestamp_ms=1)
    assert bad_frame.status == "error"

    err = tracker.process_frame(make_frame(), timestamp_ms=2)
    assert err.status == "error"
    assert "model glitch" in (err.error_message or "")


def test_camera_manager_lifecycle_throttling_and_mirroring() -> None:
    now = [10.0]

    def clock() -> float:
        return now[0]

    frame = np.zeros((60, 80, 3), dtype=np.uint8)
    frame[:, :40] = 200  # bright left half; mirror flips it to right half
    cap = FakeVideoCapture(opened=True, frames=[(True, frame), (True, frame)])

    with CameraManager(
        camera_index=0,
        target_fps=10.0,
        mirror_x=True,
        auto_enhance_lighting=False,
        capture_factory=lambda idx: cap,
        clock=clock,
    ) as cam:
        assert cam.is_open is True
        first, lighting = cam.read_frame(respect_fps=True)
        assert first is not None and lighting is not None
        assert first[0, 70, 0] == 200  # mirrored to the right side

        # Too soon (0.02s < 0.1s interval) -> throttled
        now[0] = 10.02
        throttled, _ = cam.read_frame(respect_fps=True)
        assert throttled is None

        # After interval -> read succeeds
        now[0] = 10.15
        second, _ = cam.read_frame(respect_fps=True)
        assert second is not None

    assert cap.released is True
    assert cam.is_open is False


def test_camera_open_failure_raises_camera_error() -> None:
    cap = FakeVideoCapture(opened=False)
    cam = CameraManager(capture_factory=lambda idx: cap)
    with pytest.raises(CameraError):
        cam.open()
    assert cap.released is True
    assert cam.is_open is False


def test_lighting_assessment_and_enhancement() -> None:
    dark = make_frame(value=20)
    bright = make_frame(value=240)
    normal = make_frame(value=120)

    assert assess_lighting(dark).condition == "low_light"
    assert assess_lighting(bright).condition == "overexposed"
    assert assess_lighting(normal).condition == "normal"

    enhanced = enhance_low_light_frame(dark)
    assert enhanced.shape == dark.shape


def test_draw_hand_overlay_preserves_input_and_renders() -> None:
    det = FakeDetection([make_open_hand_landmarks()], [[FakeCategory("Right", 0.98)]])
    fake = FakeLandmarker(responses=[det])
    tracker = HandTracker(enabled=True, landmarker=fake)
    frame = make_frame(value=30, width=320, height=240)
    original = frame.copy()

    result = tracker.process_frame(frame, timestamp_ms=10)
    annotated = draw_hand_overlay(frame, result)

    assert len(HAND_CONNECTIONS) == 21
    assert annotated.shape == frame.shape
    assert np.array_equal(frame, original)
    assert not np.array_equal(annotated, frame)


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.exists(), reason="Model file not downloaded")
def test_real_mediapipe_hand_landmarker_loads_and_runs_locally() -> None:
    """Smoke test real MediaPipe Tasks model on a blank synthetic frame (no webcam)."""
    with HandTracker(enabled=True, model_path=DEFAULT_MODEL_PATH) as tracker:
        result = tracker.process_frame(make_frame(value=120, width=320, height=240), timestamp_ms=100)
    assert result.status == "no_hand"
    assert result.error_message is None
