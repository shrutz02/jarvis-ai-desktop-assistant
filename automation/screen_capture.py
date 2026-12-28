"""On-demand single-frame screen capture for screen-aware AI queries.

Privacy invariants:
- Never captures continuously or records video.
- Never writes screenshots to disk.
- Only invoked when the user explicitly asks JARVIS to inspect their screen and
  after passing PermissionPolicy confirmation.
"""

from __future__ import annotations

from collections.abc import Callable
from io import BytesIO
from typing import Any


def _default_capture_png() -> bytes:
    from PIL import ImageGrab

    img = ImageGrab.grab()
    # Cap resolution to keep upload fast and RAM/token usage low
    max_width = 1280
    if img.width > max_width:
        ratio = max_width / float(img.width)
        new_size = (max_width, max(1, int(img.height * ratio)))
        img = img.resize(new_size)
    buf = BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


class ScreenCaptureService:
    """Injectable single-screenshot capture helper."""

    def __init__(self, *, capturer: Callable[[], bytes] = _default_capture_png) -> None:
        self._capturer = capturer

    def capture_png(self) -> bytes:
        data = self._capturer()
        if not data:
            raise RuntimeError("Screen capture returned empty image data.")
        return bytes(data)
