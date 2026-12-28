"""Holographic HUD widgets: Arc Reactor status ring and Floating Mini Pill.

Both widgets are intentionally lightweight:
- The Arc Reactor only runs its QTimer while actively Listening / Processing /
  Speaking, dropping to 0% idle animation CPU when resting.
- The Floating Mini Pill lets you collapse JARVIS to a sleek always-on-top
  bubble while working in VS Code, Chrome, or other apps.
"""

from __future__ import annotations

import math

from PySide6.QtCore import QPoint, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QWidget


class ArcReactorWidget(QWidget):
    """Animated cyan/red concentric arc-reactor status indicator."""

    def __init__(self, size: int = 44, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(size, size)
        self._state = "idle"
        self._emergency = False
        self._angle = 0.0
        self._pulse = 0.0

        self._timer = QTimer(self)
        self._timer.setInterval(50)  # 20 FPS only when active
        self._timer.timeout.connect(self._tick)

    def set_state(self, state: str, *, emergency: bool = False) -> None:
        self._state = (state or "idle").lower()
        self._emergency = bool(emergency)
        should_animate = self._state in {"listening", "processing", "speaking"} and not self._emergency
        if should_animate and not self._timer.isActive():
            self._timer.start()
        elif not should_animate and self._timer.isActive():
            self._timer.stop()
        self.update()

    def _tick(self) -> None:
        speed = 7.0 if self._state == "processing" else 4.0
        self._angle = (self._angle + speed) % 360.0
        self._pulse = (self._pulse + 0.18) % (2.0 * math.pi)
        self.update()

    def stop_animation(self) -> None:
        self._timer.stop()

    def paintEvent(self, event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = self.width(), self.height()
        cx, cy = w / 2.0, h / 2.0
        radius = min(w, h) / 2.0 - 4.0

        if self._emergency:
            primary = QColor(255, 59, 92)
            glow = QColor(255, 59, 92, 95)
        elif self._state == "error":
            primary = QColor(255, 160, 60)
            glow = QColor(255, 160, 60, 80)
        elif self._state in {"listening", "processing", "speaking"}:
            primary = QColor(0, 238, 255)
            glow = QColor(0, 229, 255, 110)
        else:
            primary = QColor(42, 138, 190)
            glow = QColor(42, 138, 190, 55)

        # Outer segmented arc
        outer_rect = QRectF(cx - radius, cy - radius, radius * 2.0, radius * 2.0)
        pen_outer = QPen(primary, 2.2)
        painter.setPen(pen_outer)
        start_deg = int(self._angle * 16)
        for seg in range(3):
            painter.drawArc(outer_rect, start_deg + seg * 120 * 16, 75 * 16)

        # Middle soft ring
        inner_r = radius * 0.66
        inner_rect = QRectF(cx - inner_r, cy - inner_r, inner_r * 2.0, inner_r * 2.0)
        painter.setPen(QPen(glow, 2.0))
        painter.drawEllipse(inner_rect)

        # Glowing core
        pulse_scale = 1.0 + (0.14 * math.sin(self._pulse) if self._timer.isActive() else 0.0)
        core_r = radius * 0.30 * pulse_scale
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(primary)
        painter.drawEllipse(QRectF(cx - core_r, cy - core_r, core_r * 2.0, core_r * 2.0))
        painter.end()


class FloatingMiniPill(QWidget):
    """Draggable always-on-top mini status pill to keep JARVIS accessible anywhere."""

    restore_requested = Signal()
    ptt_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, False)
        self.setStyleSheet(
            "QWidget { background-color: #071224; border: 1.5px solid #00d4ff; "
            "border-radius: 18px; color: #dff4ff; font-family: 'Segoe UI'; font-size: 12px; }"
            "QPushButton { background-color: #0e2d4f; border: 1px solid #00e5ff; "
            "border-radius: 10px; padding: 3px 8px; color: #00f0ff; font-weight: 700; }"
            "QPushButton:hover { background-color: #164475; }"
        )
        self._drag_offset: QPoint | None = None

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(8)

        self.reactor = ArcReactorWidget(size=28)
        self.state_label = QLabel("JARVIS: IDLE")
        self.ptt_btn = QPushButton("Talk")
        self.ptt_btn.clicked.connect(self.ptt_requested.emit)
        self.open_btn = QPushButton("Open")
        self.open_btn.clicked.connect(self.restore_requested.emit)

        layout.addWidget(self.reactor)
        layout.addWidget(self.state_label)
        layout.addWidget(self.ptt_btn)
        layout.addWidget(self.open_btn)
        self.adjustSize()

    def update_state(self, state: str, *, emergency: bool = False) -> None:
        self.reactor.set_state(state, emergency=emergency)
        text = "STOPPED" if emergency else state.upper()
        self.state_label.setText(f"JARVIS: {text}")

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_offset = None
        event.accept()
