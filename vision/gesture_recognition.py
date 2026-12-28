"""Normalized hand gesture recognizer with stability, hysteresis, and debouncing.

Converts `TrackingResult` landmarks from `vision.hand_tracker` into reliable,
high-level gestures without directly executing OS mouse/keyboard actions.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any

from config.settings import load_gesture_config
from vision.hand_tracker import (
    INDEX_MCP,
    INDEX_PIP,
    INDEX_TIP,
    MIDDLE_MCP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    PINKY_MCP,
    PINKY_PIP,
    PINKY_TIP,
    RING_MCP,
    RING_PIP,
    RING_TIP,
    THUMB_IP,
    THUMB_MCP,
    THUMB_TIP,
    WRIST,
    LandmarkPoint,
    TrackingResult,
)


# Canonical raw/stable gesture identifiers matching config/gestures.json
GESTURE_NONE = "none"
GESTURE_MOVE_INDEX = "move_index"
GESTURE_PINCH_INDEX = "pinch_thumb_index"
GESTURE_PINCH_MIDDLE = "pinch_thumb_middle"
GESTURE_TWO_FINGER_SCROLL = "two_finger_vertical"
GESTURE_OPEN_PALM = "open_palm"
GESTURE_CLOSED_FIST = "closed_fist"
GESTURE_THUMB_UP = "thumb_up"
GESTURE_SWIPE_LEFT = "swipe_left"
GESTURE_SWIPE_RIGHT = "swipe_right"

# One-shot gestures emit `event.action` only once per latch/debounce window
ONE_SHOT_GESTURES = {
    GESTURE_PINCH_INDEX,
    GESTURE_PINCH_MIDDLE,
    GESTURE_CLOSED_FIST,
    GESTURE_THUMB_UP,
    GESTURE_SWIPE_LEFT,
    GESTURE_SWIPE_RIGHT,
}

DEFAULT_MAPPINGS: dict[str, str] = {
    GESTURE_MOVE_INDEX: "cursor_move",
    GESTURE_PINCH_INDEX: "left_click",
    GESTURE_PINCH_MIDDLE: "right_click",
    GESTURE_TWO_FINGER_SCROLL: "scroll",
    GESTURE_OPEN_PALM: "pause_cursor",
    GESTURE_CLOSED_FIST: "emergency_pause",
    GESTURE_THUMB_UP: "media_play_pause",
    GESTURE_SWIPE_LEFT: "prev_tab",
    GESTURE_SWIPE_RIGHT: "next_tab",
}


@dataclass(frozen=True)
class GestureConfig:
    """Validated parameters controlling gesture classification sensitivity."""

    stability_frames: int = 4
    fist_stability_frames: int = 10        # longer deliberate hold prevents accidental stops
    debounce_ms: int = 350
    pinch_threshold: float = 0.32          # normalized to palm size
    pinch_release_threshold: float = 0.45  # hysteresis release threshold
    scroll_deadzone: float = 0.015         # normalized vertical frame delta
    scroll_multiplier: float = 12.0
    sensitivity: float = 1.0               # >1.0 = easier/looser thresholds
    mappings: dict[str, str] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GestureConfig:
        mappings_raw = data.get("mappings")
        mappings = dict(DEFAULT_MAPPINGS)
        if isinstance(mappings_raw, dict):
            mappings.update({str(k): str(v) for k, v in mappings_raw.items()})

        stability = max(1, int(data.get("stability_frames", 4)))
        fist_stability = max(stability, int(data.get("fist_stability_frames", max(stability * 2, 10))))

        pinch = float(data.get("pinch_threshold_norm", 0.32))
        release = float(data.get("pinch_release_threshold_norm", max(pinch + 0.10, 0.45)))
        if release <= pinch:
            release = pinch + 0.10

        return cls(
            stability_frames=stability,
            fist_stability_frames=fist_stability,
            debounce_ms=max(0, int(data.get("debounce_ms", 350))),
            pinch_threshold=max(0.05, pinch),
            pinch_release_threshold=max(pinch + 0.02, release),
            scroll_deadzone=max(0.001, float(data.get("scroll_deadzone_norm", 0.015))),
            scroll_multiplier=max(0.1, float(data.get("scroll_multiplier", 12.0))),
            sensitivity=max(0.4, min(2.0, float(data.get("sensitivity", 1.0)))),
            mappings=mappings,
        )

    @classmethod
    def from_file(cls) -> GestureConfig:
        return cls.from_dict(load_gesture_config())


@dataclass(frozen=True)
class GestureEvent:
    """Output of classifying a single tracking frame."""

    raw_gesture: str
    stable_gesture: str
    action: str | None
    is_stable: bool
    timestamp_ms: int
    hand_scale: float = 0.0
    index_pinch_ratio: float | None = None
    middle_pinch_ratio: float | None = None
    scroll_delta: float = 0.0
    cursor_point: tuple[float, float] | None = None


def _dist2d(a: LandmarkPoint, b: LandmarkPoint) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def compute_hand_scale(landmarks: tuple[LandmarkPoint, ...]) -> float:
    """Return a stable palm reference size so distances are depth-invariant."""
    wrist = landmarks[WRIST]
    middle_mcp = landmarks[MIDDLE_MCP]
    index_mcp = landmarks[INDEX_MCP]
    pinky_mcp = landmarks[PINKY_MCP]
    palm_length = _dist2d(wrist, middle_mcp)
    palm_width = _dist2d(index_mcp, pinky_mcp)
    return max(palm_length, palm_width, 1e-4)


def _finger_extended_states(landmarks: tuple[LandmarkPoint, ...]) -> dict[str, bool]:
    """Determine extension robustly using tip vs PIP distance from wrist."""
    wrist = landmarks[WRIST]
    scale = compute_hand_scale(landmarks)

    def _is_ext(tip_idx: int, pip_idx: int, mcp_idx: int) -> bool:
        tip_dist = _dist2d(landmarks[tip_idx], wrist)
        pip_dist = _dist2d(landmarks[pip_idx], wrist)
        mcp_dist = _dist2d(landmarks[mcp_idx], wrist)
        return tip_dist > pip_dist * 1.06 and tip_dist > mcp_dist + (0.28 * scale)

    # Thumb extension measured relative to pinky MCP to avoid tilt confusion
    thumb_tip_to_pinky = _dist2d(landmarks[THUMB_TIP], landmarks[PINKY_MCP])
    thumb_ip_to_pinky = _dist2d(landmarks[THUMB_IP], landmarks[PINKY_MCP])
    thumb_ext = thumb_tip_to_pinky > thumb_ip_to_pinky * 1.10

    return {
        "thumb": thumb_ext,
        "index": _is_ext(INDEX_TIP, INDEX_PIP, INDEX_MCP),
        "middle": _is_ext(MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP),
        "ring": _is_ext(RING_TIP, RING_PIP, RING_MCP),
        "pinky": _is_ext(PINKY_TIP, PINKY_PIP, PINKY_MCP),
    }


def _finger_curled(landmarks: tuple[LandmarkPoint, ...], tip_idx: int, pip_idx: int) -> bool:
    wrist = landmarks[WRIST]
    # Tight threshold (< 0.98) so relaxed/half-bent fingers do not mimic a closed fist
    return _dist2d(landmarks[tip_idx], wrist) < _dist2d(landmarks[pip_idx], wrist) * 0.98


class GestureRecognizer:
    """Stateful gesture classifier with hysteresis, stability buffer, and debounce."""

    def __init__(self, config: GestureConfig | None = None) -> None:
        self.config = config if config is not None else GestureConfig.from_file()
        self._mappings = dict(self.config.mappings or DEFAULT_MAPPINGS)

        # Temporal stability state
        self._candidate_gesture: str = GESTURE_NONE
        self._candidate_frames: int = 0
        self._stable_gesture: str = GESTURE_NONE

        # Pinch latch (hysteresis prevents flicker & repeated clicks on hold)
        self._index_pinch_latched: bool = False
        self._middle_pinch_latched: bool = False
        self._index_click_emitted: bool = False
        self._middle_click_emitted: bool = False
        self._fist_emitted: bool = False

        # Debounce timestamps (ms) per one-shot gesture
        self._last_action_time_ms: dict[str, int] = {}

        # Previous two-finger midpoint y for vertical scrolling
        self._prev_scroll_y: float | None = None

        # Short rolling wrist X history for deliberate air-swipe tab switching
        self._wrist_history: deque[tuple[int, float]] = deque(maxlen=8)
        self._thumb_up_emitted: bool = False
        self._last_swipe_ms: int = -10_000

    @property
    def stable_gesture(self) -> str:
        return self._stable_gesture

    def set_sensitivity(self, sensitivity: float) -> None:
        """Update gesture sensitivity safely within [0.4, 2.0]."""
        clamped = max(0.4, min(2.0, float(sensitivity)))
        self.config = GestureConfig(
            stability_frames=self.config.stability_frames,
            fist_stability_frames=self.config.fist_stability_frames,
            debounce_ms=self.config.debounce_ms,
            pinch_threshold=self.config.pinch_threshold,
            pinch_release_threshold=self.config.pinch_release_threshold,
            scroll_deadzone=self.config.scroll_deadzone,
            scroll_multiplier=self.config.scroll_multiplier,
            sensitivity=clamped,
            mappings=dict(self._mappings),
        )

    def reset(self) -> None:
        """Clear all temporal, latch, and scroll state (e.g., tracking lost)."""
        self._candidate_gesture = GESTURE_NONE
        self._candidate_frames = 0
        self._stable_gesture = GESTURE_NONE
        self._index_pinch_latched = False
        self._middle_pinch_latched = False
        self._index_click_emitted = False
        self._middle_click_emitted = False
        self._fist_emitted = False
        self._thumb_up_emitted = False
        self._prev_scroll_y = None
        self._wrist_history.clear()

    def _effective_pinch_thresholds(self) -> tuple[float, float]:
        # Higher sensitivity -> slightly larger capture radius (easier to trigger)
        engage = self.config.pinch_threshold * self.config.sensitivity
        release = max(
            engage + 0.08,
            self.config.pinch_release_threshold * self.config.sensitivity,
        )
        return engage, release

    def _effective_scroll_deadzone(self) -> float:
        return max(0.002, self.config.scroll_deadzone / self.config.sensitivity)

    def _classify_raw(
        self, landmarks: tuple[LandmarkPoint, ...]
    ) -> tuple[str, float, float, float]:
        """Classify a single frame into a raw gesture plus normalized metrics."""
        scale = compute_hand_scale(landmarks)
        thumb_tip = landmarks[THUMB_TIP]
        index_ratio = _dist2d(thumb_tip, landmarks[INDEX_TIP]) / scale
        middle_ratio = _dist2d(thumb_tip, landmarks[MIDDLE_TIP]) / scale
        engage, release = self._effective_pinch_thresholds()

        ext = _finger_extended_states(landmarks)
        non_thumb_extended = sum(
            1 for name in ("index", "middle", "ring", "pinky") if ext[name]
        )
        all_four_curled = (
            _finger_curled(landmarks, INDEX_TIP, INDEX_PIP)
            and _finger_curled(landmarks, MIDDLE_TIP, MIDDLE_PIP)
            and _finger_curled(landmarks, RING_TIP, RING_PIP)
            and _finger_curled(landmarks, PINKY_TIP, PINKY_PIP)
        )

        # 1. Thumb-up (media play/pause): thumb clearly raised above MCP while 4 fingers curled
        thumb_raised_up = (
            landmarks[THUMB_TIP].y < landmarks[THUMB_MCP].y - (0.35 * scale)
            and ext["thumb"]
        )
        if all_four_curled and thumb_raised_up:
            self._index_pinch_latched = False
            self._middle_pinch_latched = False
            self._index_click_emitted = False
            self._middle_click_emitted = False
            return GESTURE_THUMB_UP, scale, index_ratio, middle_ratio

        # 2. Closed fist takes highest safety priority (never misread as pinch!)
        if all_four_curled:
            self._index_pinch_latched = False
            self._middle_pinch_latched = False
            self._index_click_emitted = False
            self._middle_click_emitted = False
            return GESTURE_CLOSED_FIST, scale, index_ratio, middle_ratio

        # Anatomical guard: a pinch must happen away from the palm base, never
        # when a curled finger merely rests next to a tucked thumb (e.g. pointing).
        index_tip_raised = _dist2d(landmarks[INDEX_TIP], landmarks[WRIST]) > scale * 0.85
        middle_tip_raised = _dist2d(landmarks[MIDDLE_TIP], landmarks[WRIST]) > scale * 0.85
        only_index_pointing = (
            ext["index"] and not ext["middle"] and not ext["ring"] and not ext["pinky"]
        )

        # 2. Update hysteresis latches for thumb-index & thumb-middle pinches
        if self._index_pinch_latched:
            if index_ratio > release or not index_tip_raised:
                self._index_pinch_latched = False
                self._index_click_emitted = False
        elif index_tip_raised and index_ratio < engage and index_ratio <= middle_ratio:
            self._index_pinch_latched = True

        if self._middle_pinch_latched:
            if middle_ratio > release or not middle_tip_raised or only_index_pointing:
                self._middle_pinch_latched = False
                self._middle_click_emitted = False
        elif (
            middle_tip_raised
            and not only_index_pointing
            and middle_ratio < engage
            and middle_ratio < index_ratio
        ):
            self._middle_pinch_latched = True

        # Avoid accidental simultaneous pinch conflicts: prefer closer pair
        if self._index_pinch_latched and self._middle_pinch_latched:
            if index_ratio <= middle_ratio:
                return GESTURE_PINCH_INDEX, scale, index_ratio, middle_ratio
            return GESTURE_PINCH_MIDDLE, scale, index_ratio, middle_ratio
        if self._index_pinch_latched:
            return GESTURE_PINCH_INDEX, scale, index_ratio, middle_ratio
        if self._middle_pinch_latched:
            return GESTURE_PINCH_MIDDLE, scale, index_ratio, middle_ratio

        # 3. Open palm (all four main fingers + thumb extended) -> pause cursor
        if non_thumb_extended == 4 and ext["thumb"]:
            return GESTURE_OPEN_PALM, scale, index_ratio, middle_ratio

        # 4. Two fingers (index + middle extended, ring + pinky curled) -> scroll
        if ext["index"] and ext["middle"] and not ext["ring"] and not ext["pinky"]:
            return GESTURE_TWO_FINGER_SCROLL, scale, index_ratio, middle_ratio

        # 5. Index finger extended (pointing) -> move cursor
        if ext["index"] and not ext["middle"] and not ext["ring"] and not ext["pinky"]:
            return GESTURE_MOVE_INDEX, scale, index_ratio, middle_ratio

        return GESTURE_NONE, scale, index_ratio, middle_ratio

    def _update_stability(self, raw_gesture: str) -> tuple[str, bool]:
        if raw_gesture == self._candidate_gesture:
            self._candidate_frames += 1
        else:
            self._candidate_gesture = raw_gesture
            self._candidate_frames = 1

        required_frames = (
            self.config.fist_stability_frames
            if raw_gesture == GESTURE_CLOSED_FIST
            else self.config.stability_frames
        )
        if self._candidate_frames >= required_frames:
            if self._stable_gesture != raw_gesture:
                # Leaving closed fist resets its one-shot latch
                if self._stable_gesture == GESTURE_CLOSED_FIST:
                    self._fist_emitted = False
                if self._stable_gesture == GESTURE_THUMB_UP:
                    self._thumb_up_emitted = False
                # Leaving scroll resets vertical midpoint tracking
                if self._stable_gesture == GESTURE_TWO_FINGER_SCROLL:
                    self._prev_scroll_y = None
            self._stable_gesture = raw_gesture
            return self._stable_gesture, True

        return self._stable_gesture, False

    def _can_fire_debounced(self, gesture: str, timestamp_ms: int) -> bool:
        last_ms = self._last_action_time_ms.get(gesture)
        if last_ms is not None and (timestamp_ms - last_ms) < self.config.debounce_ms:
            return False
        self._last_action_time_ms[gesture] = timestamp_ms
        return True

    def _compute_scroll_delta(self, landmarks: tuple[LandmarkPoint, ...]) -> float:
        mid_y = (landmarks[INDEX_TIP].y + landmarks[MIDDLE_TIP].y) * 0.5
        if self._prev_scroll_y is None:
            self._prev_scroll_y = mid_y
            return 0.0
        dy = mid_y - self._prev_scroll_y
        deadzone = self._effective_scroll_deadzone()
        if abs(dy) < deadzone:
            return 0.0
        self._prev_scroll_y = mid_y
        # Moving fingers UP (negative dy) produces positive scroll-up delta
        return round(-dy * self.config.scroll_multiplier, 3)

    def _detect_air_swipe(self, landmarks: tuple[LandmarkPoint, ...], timestamp_ms: int) -> str | None:
        """Detect a deliberate fast horizontal swipe across the frame (open hand)."""
        wrist_x = landmarks[WRIST].x
        self._wrist_history.append((timestamp_ms, wrist_x))
        if len(self._wrist_history) < 4:
            return None
        if (timestamp_ms - self._last_swipe_ms) < max(700, self.config.debounce_ms * 2):
            return None
        start_t, start_x = self._wrist_history[0]
        dt_ms = timestamp_ms - start_t
        if dt_ms <= 0 or dt_ms > 550:
            return None
        dx = wrist_x - start_x
        if abs(dx) >= 0.22:
            self._last_swipe_ms = timestamp_ms
            self._wrist_history.clear()
            return GESTURE_SWIPE_RIGHT if dx > 0 else GESTURE_SWIPE_LEFT
        return None

    def update(self, result: TrackingResult) -> GestureEvent:
        """Process one `TrackingResult` frame and emit a stabilized `GestureEvent`."""
        ts = result.timestamp_ms

        if result.status != "tracking" or result.landmarks is None:
            self.reset()
            return GestureEvent(
                raw_gesture=GESTURE_NONE,
                stable_gesture=GESTURE_NONE,
                action=None,
                is_stable=False,
                timestamp_ms=ts,
            )

        landmarks = result.landmarks
        raw_gesture, scale, index_ratio, middle_ratio = self._classify_raw(landmarks)
        stable_gesture, is_stable = self._update_stability(raw_gesture)

        # Prevent pinch actions from firing before temporal stability confirms them
        action: str | None = None
        scroll_delta = 0.0
        cursor_point: tuple[float, float] | None = None

        if stable_gesture == GESTURE_PINCH_INDEX and is_stable:
            if not self._index_click_emitted:
                self._index_click_emitted = True
                if self._can_fire_debounced(GESTURE_PINCH_INDEX, ts):
                    action = self._mappings.get(GESTURE_PINCH_INDEX, "left_click")
        elif stable_gesture == GESTURE_PINCH_MIDDLE and is_stable:
            if not self._middle_click_emitted:
                self._middle_click_emitted = True
                if self._can_fire_debounced(GESTURE_PINCH_MIDDLE, ts):
                    action = self._mappings.get(GESTURE_PINCH_MIDDLE, "right_click")
        elif stable_gesture == GESTURE_CLOSED_FIST and is_stable:
            if not self._fist_emitted:
                self._fist_emitted = True
                if self._can_fire_debounced(GESTURE_CLOSED_FIST, ts):
                    action = self._mappings.get(GESTURE_CLOSED_FIST, "emergency_pause")
        elif stable_gesture == GESTURE_THUMB_UP and is_stable:
            if not self._thumb_up_emitted:
                self._thumb_up_emitted = True
                if self._can_fire_debounced(GESTURE_THUMB_UP, ts):
                    action = self._mappings.get(GESTURE_THUMB_UP, "media_play_pause")
        elif stable_gesture == GESTURE_OPEN_PALM:
            swipe = self._detect_air_swipe(landmarks, ts)
            if swipe == GESTURE_SWIPE_RIGHT:
                action = self._mappings.get(GESTURE_SWIPE_RIGHT, "next_tab")
            elif swipe == GESTURE_SWIPE_LEFT:
                action = self._mappings.get(GESTURE_SWIPE_LEFT, "prev_tab")
            else:
                action = self._mappings.get(GESTURE_OPEN_PALM, "pause_cursor")
        elif stable_gesture == GESTURE_TWO_FINGER_SCROLL:
            scroll_delta = self._compute_scroll_delta(landmarks)
            if scroll_delta != 0.0:
                action = self._mappings.get(GESTURE_TWO_FINGER_SCROLL, "scroll")
        elif stable_gesture == GESTURE_MOVE_INDEX:
            cursor_point = (landmarks[INDEX_TIP].x, landmarks[INDEX_TIP].y)
            action = self._mappings.get(GESTURE_MOVE_INDEX, "cursor_move")

        return GestureEvent(
            raw_gesture=raw_gesture,
            stable_gesture=stable_gesture,
            action=action,
            is_stable=is_stable,
            timestamp_ms=ts,
            hand_scale=round(scale, 4),
            index_pinch_ratio=round(index_ratio, 3),
            middle_pinch_ratio=round(middle_ratio, 3),
            scroll_delta=scroll_delta,
            cursor_point=cursor_point,
        )
