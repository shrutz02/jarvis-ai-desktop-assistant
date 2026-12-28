"""System monitoring panel and functional Settings tab widgets."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
)


class SystemMonitorPanel(QFrame):
    """Displays live CPU, RAM, FPS, battery, device status, and click-to-test diagnostics."""

    diagnostic_requested = Signal(str)  # "tts" | "camera" | "mic" | "briefing"

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("Card")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        title = QLabel("SYSTEM TELEMETRY & DIAGNOSTICS")
        title.setObjectName("SectionTitle")
        layout.addWidget(title)

        bars = QHBoxLayout()
        cpu_col = QVBoxLayout()
        cpu_col.addWidget(QLabel("CPU Usage"))
        self.cpu_bar = QProgressBar()
        self.cpu_bar.setRange(0, 100)
        cpu_col.addWidget(self.cpu_bar)

        ram_col = QVBoxLayout()
        ram_col.addWidget(QLabel("RAM Usage"))
        self.ram_bar = QProgressBar()
        self.ram_bar.setRange(0, 100)
        ram_col.addWidget(self.ram_bar)

        bars.addLayout(cpu_col)
        bars.addLayout(ram_col)
        layout.addLayout(bars)

        badges = QHBoxLayout()
        self.cam_status = QLabel("Cam: OFF")
        self.mic_status = QLabel("Mic: OFF")
        self.ai_status = QLabel("AI: Checking")
        self.fps_status = QLabel("FPS: --")
        self.battery_status = QLabel("Battery: n/a")
        for b in (self.cam_status, self.mic_status, self.ai_status, self.fps_status, self.battery_status):
            b.setObjectName("StatusBadge")
            badges.addWidget(b)
        badges.addStretch(1)

        # Real click-to-test diagnostics buttons
        for label, key in (("Test Voice", "tts"), ("Test Mic", "mic"), ("Briefing", "briefing")):
            btn = QPushButton(label)
            btn.clicked.connect(lambda _checked=False, k=key: self.diagnostic_requested.emit(k))
            badges.addWidget(btn)

        layout.addLayout(badges)

    def update_metrics(
        self,
        *,
        cpu_percent: float,
        ram_percent: float,
        camera_on: bool,
        mic_on: bool,
        ai_text: str,
        ai_ok: bool,
        fps: float = 0.0,
        battery_text: str = "n/a",
    ) -> None:
        self.cpu_bar.setValue(int(round(max(0.0, min(100.0, cpu_percent)))))
        self.ram_bar.setValue(int(round(max(0.0, min(100.0, ram_percent)))))

        self.cam_status.setText("Cam: ACTIVE" if camera_on else "Cam: OFF")
        self.cam_status.setObjectName("StatusBadgeActive" if camera_on else "StatusBadge")
        self._refresh(self.cam_status)

        self.mic_status.setText("Mic: ACTIVE" if mic_on else "Mic: OFF")
        self.mic_status.setObjectName("StatusBadgeActive" if mic_on else "StatusBadge")
        self._refresh(self.mic_status)

        self.ai_status.setText(f"AI: {ai_text}")
        self.ai_status.setObjectName("StatusBadgeActive" if ai_ok else "StatusBadge")
        self._refresh(self.ai_status)

        self.fps_status.setText(f"FPS: {fps:.1f}" if camera_on and fps > 0 else "FPS: --")
        self.battery_status.setText(f"Battery: {battery_text}")

    @staticmethod
    def _refresh(widget: QLabel) -> None:
        widget.style().unpolish(widget)
        widget.style().polish(widget)


class SettingsPanel(QFrame):
    """Functional configuration panel applied live to JARVIS subsystems."""

    settings_applied = Signal(dict)
    api_key_submitted = Signal(str)

    def __init__(
        self,
        *,
        camera_index: int = 0,
        mic_devices: list[tuple[int | None, str]] | None = None,
        wake_word: str = "hey jarvis",
        voice_rate: int = 175,
        voice_volume: float = 0.9,
        cursor_sensitivity: float = 1.0,
        pinch_threshold: float = 0.32,
        stability_frames: int = 4,
        fist_stability_frames: int = 10,
        ai_provider: str = "gemini",
        ai_model: str = "gemini-2.5-flash",
        api_key_configured: bool = False,
    ) -> None:
        super().__init__()
        self.setObjectName("Card")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        title = QLabel("SUBSYSTEM SETTINGS & PRIVACY")
        title.setObjectName("SectionTitle")
        layout.addWidget(title)

        form = QFormLayout()
        form.setSpacing(10)

        self.camera_index_spin = QSpinBox()
        self.camera_index_spin.setRange(0, 10)
        self.camera_index_spin.setValue(camera_index)
        form.addRow("Camera Index:", self.camera_index_spin)

        self.mic_combo = QComboBox()
        self.mic_combo.addItem("System Default", None)
        for dev_idx, dev_name in mic_devices or []:
            if dev_idx is not None:
                self.mic_combo.addItem(f"[{dev_idx}] {dev_name}", dev_idx)
        form.addRow("Microphone Device:", self.mic_combo)

        self.wake_word_input = QLineEdit(wake_word)
        form.addRow("Wake Word:", self.wake_word_input)

        self.voice_rate_spin = QSpinBox()
        self.voice_rate_spin.setRange(80, 350)
        self.voice_rate_spin.setValue(voice_rate)
        form.addRow("Voice Speed (WPM):", self.voice_rate_spin)

        self.voice_vol_slider = QSlider()
        self.voice_vol_slider.setOrientation(self.voice_vol_slider.orientation().Horizontal)
        self.voice_vol_slider.setRange(0, 100)
        self.voice_vol_slider.setValue(int(round(voice_volume * 100)))
        form.addRow("Voice Volume (%):", self.voice_vol_slider)

        self.cursor_sens_spin = QDoubleSpinBox()
        self.cursor_sens_spin.setRange(0.4, 2.5)
        self.cursor_sens_spin.setSingleStep(0.1)
        self.cursor_sens_spin.setValue(cursor_sensitivity)
        form.addRow("Cursor Sensitivity:", self.cursor_sens_spin)

        self.pinch_spin = QDoubleSpinBox()
        self.pinch_spin.setRange(0.12, 0.70)
        self.pinch_spin.setSingleStep(0.02)
        self.pinch_spin.setValue(pinch_threshold)
        form.addRow("Pinch Threshold Ratio:", self.pinch_spin)

        self.stability_spin = QSpinBox()
        self.stability_spin.setRange(1, 12)
        self.stability_spin.setValue(stability_frames)
        form.addRow("Gesture Stability Frames:", self.stability_spin)

        self.fist_stability_spin = QSpinBox()
        self.fist_stability_spin.setRange(4, 30)
        self.fist_stability_spin.setValue(fist_stability_frames)
        form.addRow("Closed-Fist Hold Frames:", self.fist_stability_spin)

        ai_label = QLabel(f"{ai_provider} / {ai_model}")
        form.addRow("AI Provider:", ai_label)

        key_row = QHBoxLayout()
        self.api_key_input = QLineEdit()
        self.api_key_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_input.setPlaceholderText(
            "Configured (enter new key to replace)" if api_key_configured else "Paste GEMINI_API_KEY here"
        )
        self.save_key_btn = QPushButton("Save Key")
        self.save_key_btn.clicked.connect(self._emit_api_key)
        key_row.addWidget(self.api_key_input, stretch=1)
        key_row.addWidget(self.save_key_btn)
        form.addRow("Gemini API Key (.env):", key_row)

        self.local_only_check = QCheckBox("Keep camera frames strictly local (mandatory privacy lock)")
        self.local_only_check.setChecked(True)
        self.local_only_check.setEnabled(False)
        form.addRow("Privacy:", self.local_only_check)

        layout.addLayout(form)

        self.apply_btn = QPushButton("Apply Settings")
        self.apply_btn.clicked.connect(self._emit_settings)
        layout.addWidget(self.apply_btn)
        layout.addStretch(1)

    def _emit_api_key(self) -> None:
        key = self.api_key_input.text().strip()
        if not key:
            return
        self.api_key_input.clear()
        self.api_key_submitted.emit(key)

    def _emit_settings(self) -> None:
        self.settings_applied.emit(
            {
                "camera_index": self.camera_index_spin.value(),
                "microphone_index": self.mic_combo.currentData(),
                "wake_word": self.wake_word_input.text().strip() or "hey jarvis",
                "voice_rate": self.voice_rate_spin.value(),
                "voice_volume": self.voice_vol_slider.value() / 100.0,
                "cursor_sensitivity": self.cursor_sens_spin.value(),
                "pinch_threshold": self.pinch_spin.value(),
                "stability_frames": self.stability_spin.value(),
                "fist_stability_frames": self.fist_stability_spin.value(),
            }
        )
