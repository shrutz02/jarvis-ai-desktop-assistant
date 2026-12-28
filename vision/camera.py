"""Local webcam capture module built on OpenCV.

All frames are processed strictly in memory. This module never saves video to
disk, never uploads frames, and never opens the webcam automatically on import
or construction.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import sys
import time
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class LightingStatus:
    """Lightweight frame brightness summary used to warn about poor lighting."""

    mean_luminance: float
    condition: str  # "normal" | "low_light" | "overexposed"
    enhanced: bool = False


def assess_lighting(
    frame: np.ndarray,
    *,
    low_threshold: float = 55.0,
    high_threshold: float = 215.0,
) -> LightingStatus:
    """Estimate frame brightness cheaply using the green channel or grayscale."""
    if frame is None or frame.size == 0:
        return LightingStatus(mean_luminance=0.0, condition="low_light")
    sample = frame[::4, ::4]
    if sample.ndim == 3 and sample.shape[2] >= 3:
        # Fast luminance approximation without full color conversion
        luminance = float(
            np.mean(
                0.114 * sample[:, :, 0]
                + 0.587 * sample[:, :, 1]
                + 0.299 * sample[:, :, 2]
            )
        )
    else:
        luminance = float(np.mean(sample))

    if luminance < low_threshold:
        condition = "low_light"
    elif luminance > high_threshold:
        condition = "overexposed"
    else:
        condition = "normal"
    return LightingStatus(mean_luminance=round(luminance, 1), condition=condition)


def enhance_low_light_frame(frame: np.ndarray) -> np.ndarray:
    """Apply fast local contrast enhancement (CLAHE) to the luminance channel."""
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    y_channel, cr_channel, cb_channel = cv2.split(ycrcb)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_y = clahe.apply(y_channel)
    merged = cv2.merge((enhanced_y, cr_channel, cb_channel))
    return cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)


def _default_capture_factory(index: int) -> Any:
    """Open a webcam using DirectShow on Windows for faster reliable init."""
    if sys.platform == "win32" and hasattr(cv2, "CAP_DSHOW"):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap is not None and cap.isOpened():
            return cap
        if cap is not None:
            cap.release()
    return cv2.VideoCapture(index)


class CameraError(RuntimeError):
    """Raised when the webcam cannot be opened or configured."""


class CameraManager:
    """Managed, privacy-first webcam capture controller."""

    def __init__(
        self,
        *,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
        target_fps: float = 24.0,
        mirror_x: bool = True,
        auto_enhance_lighting: bool = True,
        capture_factory: Callable[[int], Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.target_fps = max(1.0, float(target_fps))
        self.mirror_x = mirror_x
        self.auto_enhance_lighting = auto_enhance_lighting
        self._capture_factory = capture_factory or _default_capture_factory
        self._clock = clock

        self._cap: Any | None = None
        self._is_open = False
        self._last_frame_time: float | None = None
        self._consecutive_read_failures = 0

    @property
    def is_open(self) -> bool:
        return self._is_open and self._cap is not None

    @property
    def consecutive_read_failures(self) -> int:
        return self._consecutive_read_failures

    def open(self) -> None:
        """Explicitly open and configure the webcam."""
        if self.is_open:
            return
        cap = self._capture_factory(self.camera_index)
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            raise CameraError(
                f"Unable to open webcam at index {self.camera_index}."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        # Keep buffer small so we process fresh frames and reduce RAM/latency
        if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._cap = cap
        self._is_open = True
        self._last_frame_time = None
        self._consecutive_read_failures = 0

    def close(self) -> None:
        """Release webcam resources safely."""
        cap = self._cap
        self._cap = None
        self._is_open = False
        self._last_frame_time = None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def should_read_frame(self) -> bool:
        """Return False when throttling to keep CPU usage bounded."""
        if self._last_frame_time is None:
            return True
        min_interval = 1.0 / self.target_fps
        return (self._clock() - self._last_frame_time) >= min_interval

    def read_frame(
        self, *, respect_fps: bool = True
    ) -> tuple[np.ndarray | None, LightingStatus | None]:
        """Read one BGR frame in memory, respecting FPS throttling and mirroring.

        Returns `(None, None)` when disabled, throttled, or a read fails.
        """
        if not self.is_open or self._cap is None:
            return None, None

        if respect_fps and not self.should_read_frame():
            return None, None

        ok, frame = self._cap.read()
        self._last_frame_time = self._clock()

        if not ok or frame is None or getattr(frame, "size", 0) == 0:
            self._consecutive_read_failures += 1
            return None, None

        self._consecutive_read_failures = 0

        if self.mirror_x:
            frame = cv2.flip(frame, 1)

        lighting = assess_lighting(frame)
        if self.auto_enhance_lighting and lighting.condition == "low_light":
            frame = enhance_low_light_frame(frame)
            lighting = LightingStatus(
                mean_luminance=lighting.mean_luminance,
                condition=lighting.condition,
                enhanced=True,
            )

        return frame, lighting

    def __enter__(self) -> CameraManager:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
