"""Futuristic dark navy/cyan HUD stylesheet for the JARVIS PySide6 dashboard."""

from __future__ import annotations

HUD_STYLESHEET = """
QMainWindow, QWidget#CentralRoot, QDialog {
    background-color: #050a14;
    color: #dbeeff;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
}

QFrame#Card {
    background-color: #0b1426;
    border: 1px solid #163a5c;
    border-radius: 10px;
}

QFrame#HeaderBar {
    background-color: #081122;
    border: 1px solid #194b75;
    border-radius: 10px;
}

QLabel#BrandTitle {
    color: #00e5ff;
    font-size: 22px;
    font-weight: 700;
    letter-spacing: 3px;
}

QLabel#BrandSubtitle {
    color: #6ea8d9;
    font-size: 11px;
    letter-spacing: 1px;
}

QLabel#SectionTitle {
    color: #38d9ff;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}

QLabel#StatusBadge {
    background-color: #0e223d;
    border: 1px solid #1d5d8c;
    border-radius: 6px;
    color: #bfe6ff;
    padding: 4px 10px;
    font-size: 11px;
    font-weight: 600;
}

QLabel#StatusBadgeActive {
    background-color: #083044;
    border: 1px solid #00e5ff;
    border-radius: 6px;
    color: #00f0ff;
    padding: 4px 10px;
    font-size: 11px;
    font-weight: 700;
}

QLabel#StatusBadgeAlert {
    background-color: #3b0d17;
    border: 1px solid #ff3b5c;
    border-radius: 6px;
    color: #ff99aa;
    padding: 4px 10px;
    font-size: 11px;
    font-weight: 700;
}

QLabel#CameraView {
    background-color: #030710;
    border: 1px solid #16446b;
    border-radius: 8px;
    color: #6ea8d9;
}

QPushButton {
    background-color: #102542;
    border: 1px solid #1e5c8e;
    border-radius: 7px;
    color: #d8f2ff;
    padding: 7px 14px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #16345c;
    border-color: #00d4ff;
}

QPushButton:pressed {
    background-color: #0c1f38;
}

QPushButton:checked {
    background-color: #073f59;
    border: 1px solid #00e5ff;
    color: #00f5ff;
}

QPushButton#EmergencyButton {
    background-color: #610f1f;
    border: 2px solid #ff3b5c;
    border-radius: 8px;
    color: #ffffff;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 1px;
    padding: 9px 16px;
}

QPushButton#EmergencyButton:hover {
    background-color: #841429;
}

QPushButton#EmergencyButton:checked {
    background-color: #ff264a;
    border-color: #ffd0d8;
    color: #ffffff;
}

QLineEdit, QTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #071020;
    border: 1px solid #1a476e;
    border-radius: 6px;
    color: #e4f4ff;
    padding: 6px 8px;
}

QLineEdit:focus, QTextEdit:focus, QComboBox:focus {
    border-color: #00e5ff;
}

QSlider::groove:horizontal {
    height: 5px;
    background: #142c49;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    background: #00e5ff;
    width: 14px;
    margin: -5px 0;
    border-radius: 7px;
}

QProgressBar {
    background-color: #081326;
    border: 1px solid #1a456b;
    border-radius: 5px;
    height: 14px;
    text-align: center;
    color: #d9f1ff;
    font-size: 10px;
}

QProgressBar::chunk {
    background-color: #00b8e6;
    border-radius: 4px;
}

QTabWidget::pane {
    border: 1px solid #163a5c;
    border-radius: 8px;
    background-color: #081122;
}

QTabBar::tab {
    background-color: #0b162a;
    border: 1px solid #163a5c;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 6px 14px;
    color: #82b4dc;
    font-weight: 600;
}

QTabBar::tab:selected {
    background-color: #0e2542;
    border-color: #00e5ff;
    color: #00f0ff;
}

QCheckBox {
    color: #cde8ff;
    spacing: 8px;
}
"""
