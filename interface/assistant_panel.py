"""Conversation, voice input status, and text command panel."""

from __future__ import annotations

from html import escape

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
)


class AssistantPanel(QFrame):
    """Displays chat transcript, recognized speech, and command entry controls."""

    message_submitted = Signal(str)
    mic_toggled = Signal(bool)
    ptt_clicked = Signal()
    speak_replies_toggled = Signal(bool)
    clear_history_clicked = Signal()

    def __init__(self, *, speak_replies: bool = True) -> None:
        super().__init__()
        self.setObjectName("Card")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel("CONVERSATION & VOICE")
        title.setObjectName("SectionTitle")
        self.ptt_btn = QPushButton("Push to Talk")
        self.ptt_btn.setToolTip("Listen once for a single voice command (Ctrl+Space)")
        self.ptt_btn.clicked.connect(self.ptt_clicked.emit)
        self.mic_btn = QPushButton("Enable Mic")
        self.mic_btn.setCheckable(True)
        self.mic_btn.toggled.connect(self._on_mic_toggled)
        self.clear_btn = QPushButton("Clear")
        self.clear_btn.clicked.connect(self.clear_history_clicked.emit)
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(self.ptt_btn)
        header.addWidget(self.mic_btn)
        header.addWidget(self.clear_btn)
        layout.addLayout(header)

        self.transcript = QTextEdit()
        self.transcript.setReadOnly(True)
        self.transcript.setMinimumHeight(230)
        self.transcript.setPlaceholderText("Ask JARVIS a question or issue an approved command...")
        layout.addWidget(self.transcript, stretch=1)

        options = QHBoxLayout()
        self.speak_checkbox = QCheckBox("Speak assistant responses (local TTS)")
        self.speak_checkbox.setChecked(speak_replies)
        self.speak_checkbox.toggled.connect(self.speak_replies_toggled.emit)
        options.addWidget(self.speak_checkbox)
        options.addStretch(1)
        layout.addLayout(options)

        input_row = QHBoxLayout()
        self.input_field = QLineEdit()
        self.input_field.setPlaceholderText("Type a message or command (e.g., 'What time is it?', 'Open VS Code')")
        self.input_field.returnPressed.connect(self._submit)
        self.send_btn = QPushButton("Send")
        self.send_btn.clicked.connect(self._submit)
        input_row.addWidget(self.input_field, stretch=1)
        input_row.addWidget(self.send_btn)
        layout.addLayout(input_row)

    def _on_mic_toggled(self, checked: bool) -> None:
        self.mic_btn.setText("Disable Mic" if checked else "Enable Mic")
        self.mic_toggled.emit(checked)

    def _submit(self) -> None:
        text = self.input_field.text().strip()
        if not text:
            return
        self.input_field.clear()
        self.message_submitted.emit(text)

    def append_message(self, speaker: str, text: str) -> None:
        color = {
            "You": "#7ce8ff",
            "Voice": "#ffd56b",
            "JARVIS": "#d8f0ff",
            "System": "#ff99aa",
        }.get(speaker, "#cce6ff")
        safe_text = escape(text).replace("\n", "<br>")
        html = f'<p style="margin:4px 0;"><b style="color:{color};">{escape(speaker)}:</b> {safe_text}</p>'
        self.transcript.append(html)

    def clear_transcript(self) -> None:
        self.transcript.clear()
