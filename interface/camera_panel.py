"""Camera preview and hand-tracking control panel."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
)


class CameraPanel(QFrame):
    """Displays live local webcam feed, tracking status, and cursor controls."""

    camera_toggled = Signal(bool)
    cursor_toggled = Signal(bool)
    sensitivity_changed = Signal(float)
    calibrate_clicked = Signal()

    def __init__(self, initial_sensitivity: float = 1.0) -> None:
        super().__init__()
        self.setObjectName("Card")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel("VISION & CURSOR CONTROL")
        title.setObjectName("SectionTitle")
        self.tracking_badge = QLabel("CAMERA: OFF")
        self.tracking_badge.setObjectName("StatusBadge")
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(self.tracking_badge)
        layout.addLayout(header)

        self.preview_label = QLabel("Camera is OFF (local-only processing).\nToggle 'Enable Camera' to start hand tracking.")
        self.preview_label.setObjectName("CameraView")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(420, 270)
        self.preview_label.setWordWrap(True)
        layout.addWidget(self.preview_label, stretch=1)

        # Telemetry row
        meta = QHBoxLayout()
        self.gesture_label = QLabel("Gesture: None")
        self.lighting_label = QLabel("Light: n/a")
        self.hand_label = QLabel("Hand: None")
        for lbl in (self.gesture_label, self.lighting_label, self.hand_label):
            lbl.setObjectName("StatusBadge")
            meta.addWidget(lbl)
        meta.addStretch(1)
        layout.addLayout(meta)

        # Controls row
        btn_row = QHBoxLayout()
        self.camera_btn = QPushButton("Enable Camera")
        self.camera_btn.setCheckable(True)
        self.camera_btn.toggled.connect(self._on_camera_toggled)

        self.cursor_btn = QPushButton("Cursor Control: OFF")
        self.cursor_btn.setCheckable(True)
        self.cursor_btn.toggled.connect(self._on_cursor_toggled)

        self.calibrate_btn = QPushButton("Calibrate Region")
        self.calibrate_btn.clicked.connect(self.calibrate_clicked.emit)

        btn_row.addWidget(self.camera_btn)
        btn_row.addWidget(self.cursor_btn)
        btn_row.addWidget(self.calibrate_btn)
        layout.addLayout(btn_row)

        # Sensitivity slider
        sens_row = QHBoxLayout()
        sens_title = QLabel("Cursor Sensitivity:")
        self.sens_value = QLabel(f"{initial_sensitivity:.1f}x")
        self.sens_slider = QSlider(Qt.Orientation.Horizontal)
        self.sens_slider.setRange(4, 25)  # 0.4x to 2.5x
        self.sens_slider.setValue(int(round(initial_sensitivity * 10)))
        self.sens_slider.valueChanged.connect(self._on_sensitivity_changed)
        sens_row.addWidget(sens_title)
        sens_row.addWidget(self.sens_slider, stretch=1)
        sens_row.addWidget(self.sens_value)
        layout.addLayout(sens_row)

    def _on_camera_toggled(self, checked: bool) -> None:
        self.camera_btn.setText("Disable Camera" if checked else "Enable Camera")
        if not checked:
            self.set_camera_inactive("Camera is OFF (local-only processing).")
        self.camera_toggled.emit(checked)

    def _on_cursor_toggled(self, checked: bool) -> None:
        self.cursor_btn.setText("Cursor Control: ON" if checked else "Cursor Control: OFF")
        self.cursor_toggled.emit(checked)

    def _on_sensitivity_changed(self, raw_val: int) -> None:
        sens = raw_val / 10.0
        self.sens_value.setText(f"{sens:.1f}x")
        self.sensitivity_changed.emit(sens)

    def update_frame(self, image: QImage) -> None:
        pixmap = QPixmap.fromImage(image).scaled(
            self.preview_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        self.preview_label.setPixmap(pixmap)

    def set_camera_inactive(self, message: str) -> None:
        self.preview_label.clear()
        self.preview_label.setText(message)
        self.tracking_badge.setText("CAMERA: OFF")
        self.tracking_badge.setObjectName("StatusBadge")
        self._refresh_style(self.tracking_badge)
        self.gesture_label.setText("Gesture: None")
        self.hand_label.setText("Hand: None")
        self.lighting_label.setText("Light: n/a")

    def update_tracking_status(
        self,
        *,
        status: str,
        gesture: str,
        hand_info: str,
        lighting: str,
    ) -> None:
        self.tracking_badge.setText(f"TRACKING: {status.upper()}")
        if status == "tracking":
            self.tracking_badge.setObjectName("StatusBadgeActive")
        elif status == "error":
            self.tracking_badge.setObjectName("StatusBadgeAlert")
        else:
            self.tracking_badge.setObjectName("StatusBadge")
        self._refresh_style(self.tracking_badge)
        self.gesture_label.setText(f"Gesture: {gesture}")
        self.hand_label.setText(f"Hand: {hand_info}")
        self.lighting_label.setText(f"Light: {lighting}")

    def set_sensitivity_value(self, sensitivity: float) -> None:
        self.sens_slider.blockSignals(True)
        self.sens_slider.setValue(max(4, min(25, int(round(sensitivity * 10)))))
        self.sens_value.setText(f"{sensitivity:.1f}x")
        self.sens_slider.blockSignals(False)

    @staticmethod
    def _refresh_style(widget: QLabel) -> None:
        widget.style().unpolish(widget)
        widget.style().polish(widget)
