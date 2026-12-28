"""Real-time single-hand landmark tracker using MediaPipe Tasks API.

Note: MediaPipe 1.5.0 removed legacy `mp.solutions.hands`. This module uses
`mediapipe.tasks.python.vision.HandLandmarker` with a local model file
(`models/hand_landmarker.task`) so all frame processing stays strictly local.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from vision.camera import LightingStatus, assess_lighting


NUM_HAND_LANDMARKS = 21

# Canonical MediaPipe 21-landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGERTIP_INDICES = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky & palm
)

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"
)


@dataclass(frozen=True)
class LandmarkPoint:
    """Single normalized 3D hand landmark."""

    x: float
    y: float
    z: float


@dataclass(frozen=True)
class FingerPositions:
    """Key fingertip coordinates and simple extension states."""

    wrist: LandmarkPoint
    thumb_tip: LandmarkPoint
    index_tip: LandmarkPoint
    middle_tip: LandmarkPoint
    ring_tip: LandmarkPoint
    pinky_tip: LandmarkPoint
    extended: dict[str, bool]


@dataclass(frozen=True)
class HandOrientation:
    """Handedness, facing side (palm/back), and wrist-to-knuckle tilt angle."""

    handedness: str  # "Left" | "Right" | "Unknown"
    facing: str      # "palm" | "back" | "side" | "unknown"
    tilt_degrees: float
    pose: str        # "upright" | "tilted" | "sideways" | "inverted"


@dataclass(frozen=True)
class HandMovement:
    """Normalized frame-to-frame motion metrics for pointer and hand."""

    index_dx: float
    index_dy: float
    wrist_dx: float
    wrist_dy: float
    index_speed_per_sec: float


@dataclass(frozen=True)
class TrackingResult:
    """Structured output from processing a single camera frame."""

    status: str  # "disabled" | "no_hand" | "tracking" | "tracking_lost" | "error"
    timestamp_ms: int
    landmarks: tuple[LandmarkPoint, ...] | None = None
    fingers: FingerPositions | None = None
    orientation: HandOrientation | None = None
    movement: HandMovement | None = None
    hands_detected_in_frame: int = 0
    lost_frame_count: int = 0
    lighting: LightingStatus | None = None
    error_message: str | None = None


def _distance_2d(a: LandmarkPoint, b: LandmarkPoint) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def validate_landmarks(raw_landmarks: Any) -> tuple[LandmarkPoint, ...] | None:
    """Validate that raw MediaPipe landmarks form 21 finite normalized points."""
    if raw_landmarks is None:
        return None
    try:
        items = list(raw_landmarks)
    except TypeError:
        return None

    if len(items) != NUM_HAND_LANDMARKS:
        return None

    validated: list[LandmarkPoint] = []
    for lm in items:
        try:
            x = float(lm.x)
            y = float(lm.y)
            z = float(getattr(lm, "z", 0.0))
        except (AttributeError, TypeError, ValueError):
            return None
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            return None
        # Allow slight overshoot near frame edges, reject absurd corrupt values
        if not (-0.5 <= x <= 1.5 and -0.5 <= y <= 1.5):
            return None
        validated.append(LandmarkPoint(x=x, y=y, z=z))

    return tuple(validated)


def extract_finger_positions(landmarks: tuple[LandmarkPoint, ...]) -> FingerPositions:
    """Compute named fingertip positions and rough wrist-distance extension flags."""
    wrist = landmarks[WRIST]
    # Thumb uses distance from pinky MCP vs thumb IP so sideways tilt still works
    thumb_extended = _distance_2d(landmarks[THUMB_TIP], landmarks[PINKY_MCP]) > (
        _distance_2d(landmarks[THUMB_IP], landmarks[PINKY_MCP]) * 1.12
    )
    extended = {
        "thumb": thumb_extended,
        "index": _distance_2d(landmarks[INDEX_TIP], wrist)
        > _distance_2d(landmarks[INDEX_PIP], wrist) * 1.05,
        "middle": _distance_2d(landmarks[MIDDLE_TIP], wrist)
        > _distance_2d(landmarks[MIDDLE_PIP], wrist) * 1.05,
        "ring": _distance_2d(landmarks[RING_TIP], wrist)
        > _distance_2d(landmarks[RING_PIP], wrist) * 1.05,
        "pinky": _distance_2d(landmarks[PINKY_TIP], wrist)
        > _distance_2d(landmarks[PINKY_PIP], wrist) * 1.05,
    }
    return FingerPositions(
        wrist=wrist,
        thumb_tip=landmarks[THUMB_TIP],
        index_tip=landmarks[INDEX_TIP],
        middle_tip=landmarks[MIDDLE_TIP],
        ring_tip=landmarks[RING_TIP],
        pinky_tip=landmarks[PINKY_TIP],
        extended=extended,
    )


def estimate_hand_orientation(
    landmarks: tuple[LandmarkPoint, ...], handedness: str = "Unknown"
) -> HandOrientation:
    """Estimate tilt angle, pose category, and approximate palm/back facing."""
    wrist = landmarks[WRIST]
    middle_mcp = landmarks[MIDDLE_MCP]
    index_mcp = landmarks[INDEX_MCP]
    pinky_mcp = landmarks[PINKY_MCP]

    # Image coordinates: +x right, +y down. Straight up is (0, -1).
    vx = middle_mcp.x - wrist.x
    vy = middle_mcp.y - wrist.y
    tilt_degrees = round(math.degrees(math.atan2(vx, -vy)), 1)
    abs_tilt = abs(tilt_degrees)
    if abs_tilt <= 30.0:
        pose = "upright"
    elif abs_tilt <= 65.0:
        pose = "tilted"
    elif abs_tilt <= 120.0:
        pose = "sideways"
    else:
        pose = "inverted"

    # Cross product z-component of (wrist->index_mcp) x (wrist->pinky_mcp)
    ax, ay = index_mcp.x - wrist.x, index_mcp.y - wrist.y
    bx, by = pinky_mcp.x - wrist.x, pinky_mcp.y - wrist.y
    cross_z = ax * by - ay * bx
    palm_span = max(math.hypot(ax, ay) * math.hypot(bx, by), 1e-6)
    normalized_cross = cross_z / palm_span

    if abs(normalized_cross) < 0.08:
        facing = "side"
    elif handedness == "Right":
        facing = "palm" if normalized_cross > 0 else "back"
    elif handedness == "Left":
        facing = "palm" if normalized_cross < 0 else "back"
    else:
        facing = "unknown"

    return HandOrientation(
        handedness=handedness,
        facing=facing,
        tilt_degrees=tilt_degrees,
        pose=pose,
    )


def _extract_handedness_label(detection_result: Any, hand_index: int) -> str:
    handedness_list = getattr(detection_result, "handedness", None)
    if not handedness_list or hand_index >= len(handedness_list):
        return "Unknown"
    categories = handedness_list[hand_index]
    if not categories:
        return "Unknown"
    label = getattr(categories[0], "category_name", None) or getattr(
        categories[0], "display_name", None
    )
    if label in {"Left", "Right"}:
        return str(label)
    return "Unknown"


def _select_best_hand_index(detection_result: Any) -> int:
    """When multiple hands appear, pick the highest-confidence hand."""
    hand_landmarks = getattr(detection_result, "hand_landmarks", None) or []
    handedness_list = getattr(detection_result, "handedness", None) or []
    if len(hand_landmarks) <= 1 or len(handedness_list) < len(hand_landmarks):
        return 0
    best_idx = 0
    best_score = -1.0
    for idx in range(len(hand_landmarks)):
        cats = handedness_list[idx]
        score = float(getattr(cats[0], "score", 0.0)) if cats else 0.0
        if score > best_score:
            best_score = score
            best_idx = idx
    return best_idx


class HandTracker:
    """Single-hand tracker managing MediaPipe lifecycle and tracking-loss state."""

    def __init__(
        self,
        *,
        model_path: Path | None = None,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        max_lost_frames: int = 10,
        enabled: bool = False,
        landmarker: Any | None = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
        self.max_num_hands = max(1, int(max_num_hands))
        self.min_detection_confidence = float(min_detection_confidence)
        self.min_presence_confidence = float(min_presence_confidence)
        self.min_tracking_confidence = float(min_tracking_confidence)
        self.max_lost_frames = max(1, int(max_lost_frames))

        # Safety default: disabled until explicitly turned on
        self._enabled = bool(enabled)
        self._landmarker = landmarker
        self._owns_landmarker = landmarker is None
        self._last_timestamp_ms = -1
        self._prev_landmarks: tuple[LandmarkPoint, ...] | None = None
        self._prev_timestamp_ms: int | None = None
        self._had_tracking = False
        self._lost_frame_count = 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable tracking explicitly without affecting other modules."""
        self._enabled = bool(enabled)
        if not self._enabled:
            self._reset_motion_state()

    def _reset_motion_state(self) -> None:
        self._prev_landmarks = None
        self._prev_timestamp_ms = None
        self._had_tracking = False
        self._lost_frame_count = 0

    def _ensure_landmarker(self) -> Any:
        if self._landmarker is not None:
            return self._landmarker

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe hand landmarker model not found at {self.model_path}. "
                "See README.md for setup instructions."
            )

        from mediapipe.tasks.python.core.base_options import BaseOptions
        from mediapipe.tasks.python.vision import (
            HandLandmarker,
            HandLandmarkerOptions,
            RunningMode,
        )

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=RunningMode.VIDEO,
            num_hands=self.max_num_hands,
            min_hand_detection_confidence=self.min_detection_confidence,
            min_hand_presence_confidence=self.min_presence_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )
        self._landmarker = HandLandmarker.create_from_options(options)
        self._owns_landmarker = True
        return self._landmarker

    def _next_timestamp_ms(self, timestamp_ms: int | None) -> int:
        candidate = (
            int(time.monotonic() * 1000) if timestamp_ms is None else int(timestamp_ms)
        )
        if candidate <= self._last_timestamp_ms:
            candidate = self._last_timestamp_ms + 1
        self._last_timestamp_ms = candidate
        return candidate

    def _compute_movement(
        self, landmarks: tuple[LandmarkPoint, ...], timestamp_ms: int
    ) -> HandMovement:
        if self._prev_landmarks is None or self._prev_timestamp_ms is None:
            return HandMovement(0.0, 0.0, 0.0, 0.0, 0.0)

        index_dx = landmarks[INDEX_TIP].x - self._prev_landmarks[INDEX_TIP].x
        index_dy = landmarks[INDEX_TIP].y - self._prev_landmarks[INDEX_TIP].y
        wrist_dx = landmarks[WRIST].x - self._prev_landmarks[WRIST].x
        wrist_dy = landmarks[WRIST].y - self._prev_landmarks[WRIST].y
        dt_sec = max((timestamp_ms - self._prev_timestamp_ms) / 1000.0, 1e-3)
        speed = math.hypot(index_dx, index_dy) / dt_sec
        return HandMovement(
            index_dx=round(index_dx, 5),
            index_dy=round(index_dy, 5),
            wrist_dx=round(wrist_dx, 5),
            wrist_dy=round(wrist_dy, 5),
            index_speed_per_sec=round(speed, 4),
        )

    def _handle_missing_hand(
        self, timestamp_ms: int, hands_detected: int, lighting: LightingStatus | None
    ) -> TrackingResult:
        self._prev_landmarks = None
        self._prev_timestamp_ms = None
        if self._had_tracking and self._lost_frame_count < self.max_lost_frames:
            self._lost_frame_count += 1
            return TrackingResult(
                status="tracking_lost",
                timestamp_ms=timestamp_ms,
                hands_detected_in_frame=hands_detected,
                lost_frame_count=self._lost_frame_count,
                lighting=lighting,
            )
        self._had_tracking = False
        self._lost_frame_count = 0
        return TrackingResult(
            status="no_hand",
            timestamp_ms=timestamp_ms,
            hands_detected_in_frame=hands_detected,
            lost_frame_count=0,
            lighting=lighting,
        )

    def _make_mp_image(self, rgb_frame: np.ndarray) -> Any:
        import mediapipe as mp

        return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    def process_frame(
        self,
        bgr_frame: np.ndarray | None,
        *,
        timestamp_ms: int | None = None,
        lighting: LightingStatus | None = None,
    ) -> TrackingResult:
        """Analyze one BGR frame locally and return structured tracking data."""
        ts = self._next_timestamp_ms(timestamp_ms)

        if not self._enabled:
            return TrackingResult(status="disabled", timestamp_ms=ts)

        if bgr_frame is None or getattr(bgr_frame, "size", 0) == 0:
            return TrackingResult(
                status="error",
                timestamp_ms=ts,
                error_message="Empty or invalid camera frame.",
            )

        frame_lighting = lighting if lighting is not None else assess_lighting(bgr_frame)

        try:
            landmarker = self._ensure_landmarker()
            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            mp_image = self._make_mp_image(rgb_frame)
            detection = landmarker.detect_for_video(mp_image, ts)
        except Exception as exc:
            self._prev_landmarks = None
            self._prev_timestamp_ms = None
            return TrackingResult(
                status="error",
                timestamp_ms=ts,
                lighting=frame_lighting,
                error_message=str(exc),
            )

        all_hands = getattr(detection, "hand_landmarks", None) or []
        hands_count = len(all_hands)
        if hands_count == 0:
            return self._handle_missing_hand(ts, 0, frame_lighting)

        selected_idx = _select_best_hand_index(detection)
        landmarks = validate_landmarks(all_hands[selected_idx])
        if landmarks is None:
            return self._handle_missing_hand(ts, hands_count, frame_lighting)

        handedness = _extract_handedness_label(detection, selected_idx)
        fingers = extract_finger_positions(landmarks)
        orientation = estimate_hand_orientation(landmarks, handedness)
        movement = self._compute_movement(landmarks, ts)

        self._prev_landmarks = landmarks
        self._prev_timestamp_ms = ts
        self._had_tracking = True
        self._lost_frame_count = 0

        return TrackingResult(
            status="tracking",
            timestamp_ms=ts,
            landmarks=landmarks,
            fingers=fingers,
            orientation=orientation,
            movement=movement,
            hands_detected_in_frame=hands_count,
            lost_frame_count=0,
            lighting=frame_lighting,
        )

    def close(self) -> None:
        """Release MediaPipe resources cleanly."""
        if self._owns_landmarker and self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None
        self._reset_motion_state()

    def __enter__(self) -> HandTracker:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def draw_hand_overlay(
    bgr_frame: np.ndarray,
    result: TrackingResult,
    *,
    recognized_gesture: str = "None",
    trail_points: list[tuple[float, float]] | None = None,
) -> np.ndarray:
    """Return a copy of `bgr_frame` annotated with HUD landmarks, trail, and status."""
    canvas = bgr_frame.copy()
    height, width = canvas.shape[:2]

    # Subtle glowing fingertip trail (purely in-memory, low CPU)
    if trail_points and len(trail_points) >= 2:
        total = len(trail_points) - 1
        for i in range(total):
            ratio = (i + 1) / float(total)
            p1 = (int(trail_points[i][0] * width), int(trail_points[i][1] * height))
            p2 = (int(trail_points[i + 1][0] * width), int(trail_points[i + 1][1] * height))
            color = (int(255 * ratio), int(230 * ratio), int(40 * ratio))
            thickness = max(1, int(1 + 3 * ratio))
            cv2.line(canvas, p1, p2, color, thickness, cv2.LINE_AA)

    if result.landmarks is not None:
        points_px = [
            (int(lm.x * width), int(lm.y * height)) for lm in result.landmarks
        ]
        # Futuristic cyan connections
        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(
                canvas,
                points_px[start_idx],
                points_px[end_idx],
                (255, 210, 0),
                2,
                cv2.LINE_AA,
            )
        # Joint nodes and highlighted fingertips
        for idx, pt in enumerate(points_px):
            is_tip = idx in FINGERTIP_INDICES
            radius = 6 if is_tip else 3
            color = (255, 255, 80) if is_tip else (220, 140, 0)
            cv2.circle(canvas, pt, radius, color, -1, cv2.LINE_AA)

    # Compact semi-transparent top status bar
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (width, 52), (18, 12, 8), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

    status_color = {
        "tracking": (255, 230, 0),
        "tracking_lost": (0, 200, 255),
        "no_hand": (180, 180, 180),
        "disabled": (120, 120, 120),
        "error": (80, 80, 255),
    }.get(result.status, (200, 200, 200))

    line1 = f"STATUS: {result.status.upper()} | GESTURE: {recognized_gesture}"
    if result.orientation is not None:
        line1 += (
            f" | {result.orientation.handedness}/{result.orientation.facing}"
            f" ({result.orientation.tilt_degrees:+.0f} deg)"
        )
    cv2.putText(
        canvas,
        line1,
        (10, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        status_color,
        1,
        cv2.LINE_AA,
    )

    lighting_text = "n/a"
    if result.lighting is not None:
        lighting_text = f"{result.lighting.condition} ({result.lighting.mean_luminance:.0f})"
        if result.lighting.enhanced:
            lighting_text += " [CLAHE]"

    line2 = f"LIGHT: {lighting_text} | HANDS: {result.hands_detected_in_frame}"
    if result.status == "tracking_lost":
        line2 += f" | LOST: {result.lost_frame_count}"
    if result.error_message:
        line2 += f" | ERR: {result.error_message[:40]}"
    cv2.putText(
        canvas,
        line2,
        (10, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (210, 220, 230),
        1,
        cv2.LINE_AA,
    )

    return canvas


def run_preview() -> int:
    """Interactive local preview (never started automatically). Press Q to quit."""
    from vision.camera import CameraManager
    from vision.gesture_recognition import GestureRecognizer

    recognizer = GestureRecognizer()
    with CameraManager(camera_index=0, width=640, height=480, target_fps=24.0) as cam:
        with HandTracker(enabled=True) as tracker:
            while True:
                frame, lighting = cam.read_frame(respect_fps=True)
                if frame is None:
                    if cv2.waitKey(10) & 0xFF in (ord("q"), 27):
                        break
                    continue
                result = tracker.process_frame(frame, lighting=lighting)
                event = recognizer.update(result)
                label = event.stable_gesture
                if event.action:
                    label = f"{label} -> {event.action}"
                annotated = draw_hand_overlay(frame, result, recognized_gesture=label)
                cv2.imshow("JARVIS Hand Tracking Preview (Press Q to quit)", annotated)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(run_preview())
