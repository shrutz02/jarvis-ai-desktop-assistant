"""JARVIS Main Window integrating all independent subsystems on background workers.

Threading & safety rules:
- Vision, Voice, and AI/TTS run on dedicated QThreads so the GUI stays fluid.
- Camera, Microphone, and Cursor Control all default to OFF at launch.
- Confirmation dialogs for sensitive actions are marshaled safely to the GUI
  thread via a Qt signal + `threading.Event`.
- Closing the window stops all workers and releases hardware cleanly.
"""

from __future__ import annotations

from collections import deque
from threading import Event
import time
from typing import Any

import cv2
import psutil
from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtGui import QImage, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from automation.routines import RoutineRunner, build_briefing_message, build_time_greeting
from automation.screen_capture import ScreenCaptureService
from automation.system_actions import build_default_handlers
from config.settings import AppSettings, load_gesture_config, load_settings, save_api_key
from intelligence.ai_engine import AIEngine
from intelligence.command_router import ActionOutcome, CommandIntent, CommandRouter, RouteResult
from intelligence.conversation import ConversationManager
from interface.assistant_panel import AssistantPanel
from interface.camera_panel import CameraPanel
from interface.dashboard import SettingsPanel, SystemMonitorPanel
from interface.hud_widgets import ArcReactorWidget, FloatingMiniPill
from interface.styles import HUD_STYLESHEET
from safety.action_confirmation import CallbackConfirmer, ConfirmationRequest
from safety.emergency_stop import EmergencyStop
from safety.permissions import PermissionPolicy
from storage.database import DatabaseManager
from storage.history import HistoryRepository
from vision.camera import CameraError, CameraManager
from vision.cursor_controller import ActiveRegion, CursorConfig, CursorController, save_active_region
from vision.gesture_recognition import GestureConfig, GestureRecognizer
from vision.hand_tracker import HandTracker, draw_hand_overlay
from voice.microphone import MicrophoneError, MicrophoneManager, VoiceState
from voice.speech_recognition import SpeechRecognizerService
from voice.text_to_speech import TextToSpeechService
from voice.wake_word import WakeWordDetector


def _bgr_to_qimage(bgr_frame: Any) -> QImage:
    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    return QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()


class VisionWorker(QThread):
    """Background worker driving local camera capture, MediaPipe, gestures, trail, and cursor."""

    frame_ready = Signal(QImage)
    status_ready = Signal(str, str, str, str, float)  # status, gesture, hand_info, lighting, fps
    error_occurred = Signal(str)

    def __init__(
        self,
        *,
        camera_index: int,
        width: int,
        height: int,
        gesture_recognizer: GestureRecognizer,
        cursor_controller: CursorController,
    ) -> None:
        super().__init__()
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.gesture_recognizer = gesture_recognizer
        self.cursor_controller = cursor_controller
        self._running = False
        self._trail: deque[tuple[float, float]] = deque(maxlen=12)

    def stop(self) -> None:
        self._running = False

    def run(self) -> None:
        self._running = True
        cam = CameraManager(
            camera_index=self.camera_index,
            width=self.width,
            height=self.height,
            target_fps=20.0,
            mirror_x=True,
        )
        tracker = HandTracker(enabled=True)
        try:
            cam.open()
        except CameraError as exc:
            self.error_occurred.emit(str(exc))
            self.status_ready.emit("error", "None", "None", "n/a", 0.0)
            self._running = False
            return

        last_fps_time = time.monotonic()
        frames_in_window = 0
        current_fps = 0.0

        try:
            while self._running:
                frame, lighting = cam.read_frame(respect_fps=True)
                if frame is None:
                    self.msleep(15)
                    continue
                result = tracker.process_frame(frame, lighting=lighting)
                event = self.gesture_recognizer.update(result)
                self.cursor_controller.apply_gesture(event)

                if result.status == "tracking" and result.fingers is not None:
                    self._trail.append((result.fingers.index_tip.x, result.fingers.index_tip.y))
                else:
                    self._trail.clear()

                frames_in_window += 1
                now = time.monotonic()
                elapsed = now - last_fps_time
                if elapsed >= 0.6:
                    current_fps = frames_in_window / elapsed
                    frames_in_window = 0
                    last_fps_time = now

                gesture_text = event.stable_gesture
                if event.action:
                    gesture_text = f"{gesture_text} ({event.action})"

                hand_info = "None"
                if result.orientation is not None:
                    hand_info = f"{result.orientation.handedness}/{result.orientation.facing}"

                light_text = "n/a"
                if result.lighting is not None:
                    light_text = f"{result.lighting.condition}"
                    if result.lighting.enhanced:
                        light_text += " [CLAHE]"

                annotated = draw_hand_overlay(
                    frame,
                    result,
                    recognized_gesture=gesture_text,
                    trail_points=list(self._trail),
                )
                self.frame_ready.emit(_bgr_to_qimage(annotated))
                self.status_ready.emit(result.status, gesture_text, hand_info, light_text, current_fps)
                self.msleep(5)
        except Exception as exc:
            self.error_occurred.emit(f"Vision worker error: {exc}")
        finally:
            self._trail.clear()
            tracker.close()
            cam.close()


class PushToTalkWorker(QThread):
    """Captures one single 4-second voice command on demand (Ctrl+Space or Talk button)."""

    state_changed = Signal(str)
    command_heard = Signal(str)
    error_occurred = Signal(str)

    def __init__(self, *, microphone: MicrophoneManager, stt: SpeechRecognizerService) -> None:
        super().__init__()
        self.microphone = microphone
        self.stt = stt

    def run(self) -> None:
        was_enabled = self.microphone.enabled
        try:
            self.microphone.set_enabled(True)
            self.state_changed.emit(VoiceState.LISTENING.value)
            clip = self.microphone.record_clip(duration_sec=4.0)
            self.state_changed.emit(VoiceState.PROCESSING.value)
            res = self.stt.transcribe(clip)
            if res.ok:
                self.command_heard.emit(res.text)
            else:
                self.error_occurred.emit(res.error_message or f"Speech status: {res.status}")
                self.state_changed.emit(VoiceState.IDLE.value)
        except MicrophoneError as exc:
            self.state_changed.emit(VoiceState.ERROR.value)
            self.error_occurred.emit(str(exc))
        finally:
            if not was_enabled:
                self.microphone.set_enabled(False)


class VoiceWorker(QThread):
    """Background wake-word listener running only when the user enables the microphone."""

    state_changed = Signal(str)
    command_heard = Signal(str)
    error_occurred = Signal(str)

    def __init__(
        self,
        *,
        microphone: MicrophoneManager,
        stt: SpeechRecognizerService,
        wake_word: WakeWordDetector,
    ) -> None:
        super().__init__()
        self.microphone = microphone
        self.stt = stt
        self.wake_word = wake_word
        self._running = False
        self._awaiting_command = False

    def stop(self) -> None:
        self._running = False
        self.microphone.stop()

    def run(self) -> None:
        self._running = True
        self.microphone.set_enabled(True)
        self.state_changed.emit(VoiceState.SLEEPING.value)

        try:
            while self._running:
                try:
                    self.state_changed.emit(
                        VoiceState.LISTENING.value if self._awaiting_command else VoiceState.SLEEPING.value
                    )
                    clip = self.microphone.record_clip(duration_sec=3.5)
                except MicrophoneError as exc:
                    if not self._running:
                        break
                    self.state_changed.emit(VoiceState.ERROR.value)
                    self.error_occurred.emit(str(exc))
                    break

                if not self._running:
                    break

                res = self.stt.transcribe(clip)
                if not res.ok:
                    if res.status in {"timeout", "service_error"}:
                        self.state_changed.emit(VoiceState.ERROR.value)
                        self.error_occurred.emit(res.error_message or res.status)
                        self.msleep(600)
                    continue

                if self._awaiting_command:
                    self._awaiting_command = False
                    self.state_changed.emit(VoiceState.PROCESSING.value)
                    self.command_heard.emit(res.text)
                else:
                    match = self.wake_word.detect(res.text)
                    if match.detected:
                        if match.command:
                            self.state_changed.emit(VoiceState.PROCESSING.value)
                            self.command_heard.emit(match.command)
                        else:
                            self._awaiting_command = True
                            self.state_changed.emit(VoiceState.LISTENING.value)
        finally:
            self.microphone.set_enabled(False)
            self._running = False


class CommandWorker(QThread):
    """Executes `CommandRouter.handle()` and optional TTS outside the GUI thread."""

    finished_result = Signal(object)  # RouteResult
    state_changed = Signal(str)

    def __init__(
        self,
        *,
        router: CommandRouter,
        tts: TextToSpeechService,
        user_text: str,
        speak_reply: bool,
    ) -> None:
        super().__init__()
        self.router = router
        self.tts = tts
        self.user_text = user_text
        self.speak_reply = speak_reply

    def run(self) -> None:
        self.state_changed.emit(VoiceState.PROCESSING.value)
        result = self.router.handle(self.user_text)
        self.finished_result.emit(result)
        if self.speak_reply and result.response_text:
            self.state_changed.emit(VoiceState.SPEAKING.value)
            self.tts.speak(result.response_text)
        self.state_changed.emit(VoiceState.IDLE.value)


class CalibrationDialog(QDialog):
    """Dialog to configure and persist cursor active tracking boundaries."""

    def __init__(self, current_region: ActiveRegion, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Calibrate Cursor Active Region")
        self.setModal(True)

        layout = QVBoxLayout(self)
        info = QLabel(
            "Define the normalized webcam region mapped to your full desktop screen.\n"
            "Smaller margins reduce how far you need to move your hand."
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        form = QFormLayout()
        self.left_spin = self._spin(current_region.left)
        self.top_spin = self._spin(current_region.top)
        self.right_spin = self._spin(current_region.right)
        self.bottom_spin = self._spin(current_region.bottom)
        form.addRow("Left Margin (0.0–0.9):", self.left_spin)
        form.addRow("Top Margin (0.0–0.9):", self.top_spin)
        form.addRow("Right Boundary (0.1–1.0):", self.right_spin)
        form.addRow("Bottom Boundary (0.1–1.0):", self.bottom_spin)
        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @staticmethod
    def _spin(val: float) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(0.0, 1.0)
        s.setSingleStep(0.05)
        s.setDecimals(2)
        s.setValue(val)
        return s

    def build_region(self) -> ActiveRegion:
        return ActiveRegion(
            left=self.left_spin.value(),
            top=self.top_spin.value(),
            right=self.right_spin.value(),
            bottom=self.bottom_spin.value(),
        )

    def accept(self) -> None:
        try:
            self.build_region()
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Calibration", str(exc))
            return
        super().accept()


class JarvisMainWindow(QMainWindow):
    """Unified PySide6 HUD window coordinating independent JARVIS subsystems."""

    _confirm_request_signal = Signal(object, object, object)  # req, event, result_box
    _emergency_signal = Signal(bool, object)  # stopped, reason
    _device_toggle_signal = Signal(str, bool)  # device_name, enabled

    def __init__(
        self,
        *,
        settings: AppSettings | None = None,
        emergency_stop: EmergencyStop | None = None,
        db_manager: DatabaseManager | None = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle("JARVIS — AI Desktop Assistant")
        self.resize(1160, 740)
        self.setStyleSheet(HUD_STYLESHEET)

        self.settings = settings or load_settings()
        self.emergency_stop = emergency_stop or EmergencyStop()
        self.emergency_stop.subscribe(self._on_emergency_stop_changed)

        # Storage & context
        self._owns_db = db_manager is None
        self.db = db_manager or DatabaseManager(self.settings.db_path)
        self.history_repo = HistoryRepository(self.db)
        self.conversation = ConversationManager(session_id="desktop_main", history_repo=self.history_repo)

        # Subsystems (all hardware starts OFF per privacy defaults)
        gesture_data = load_gesture_config()
        self.gesture_recognizer = GestureRecognizer(GestureConfig.from_dict(gesture_data))
        self.cursor_controller = CursorController(
            config=CursorConfig.from_dict(gesture_data.get("cursor", {})),
            emergency_stop=self.emergency_stop,
            enabled=False,
            frame_already_mirrored=True,
        )
        self.microphone = MicrophoneManager(
            device_index=self.settings.voice.microphone_index,
            enabled=False,
        )
        self.stt = SpeechRecognizerService()
        self.wake_word = WakeWordDetector(self.settings.voice.wake_word)
        self.tts = TextToSpeechService(
            rate=self.settings.voice.voice_rate,
            volume=self.settings.voice.voice_volume,
            enabled=True,
        )
        self.screen_capture = ScreenCaptureService()
        self.routine_runner = RoutineRunner()
        self.ai_engine = AIEngine(self.settings.ai)

        # Permission & command routing
        self._pending_confirm_events: list[Event] = []
        self._confirm_request_signal.connect(self._handle_confirm_on_gui_thread)
        self._emergency_signal.connect(self._sync_emergency_ui)
        self._device_toggle_signal.connect(self._apply_device_toggle_on_gui_thread)
        self.permission_policy = PermissionPolicy(
            emergency_stop=self.emergency_stop,
            confirmer=CallbackConfirmer(self._request_confirmation_threadsafe),
        )
        handlers = build_default_handlers()
        handlers.update(
            {
                "pause_cursor": lambda _i: self._set_cursor_from_cmd(False, "Cursor control paused."),
                "enable_cursor": lambda _i: self._set_cursor_from_cmd(True, "Cursor control enabled."),
                "disable_cursor": lambda _i: self._set_cursor_from_cmd(False, "Cursor control disabled."),
                "enable_camera": lambda _i: self._set_camera_from_cmd(True, "Enabling hand tracking camera."),
                "disable_camera": lambda _i: self._set_camera_from_cmd(False, "Hand tracking camera disabled."),
                "stop_listening": lambda _i: self._set_mic_from_cmd(False, "Microphone listening stopped."),
                "briefing": lambda _i: ActionOutcome(success=True, message=build_briefing_message()),
                "run_routine": self._handle_run_routine,
                "explain_screen": self._handle_explain_screen,
            }
        )
        self.router = CommandRouter(
            ai_engine=self.ai_engine,
            conversation=self.conversation,
            emergency_stop=self.emergency_stop,
            permission_checker=self.permission_policy.check,
            action_handlers=handlers,
            history_repo=self.history_repo,
        )

        # Background worker handles
        self._vision_worker: VisionWorker | None = None
        self._voice_worker: VoiceWorker | None = None
        self._ptt_worker: PushToTalkWorker | None = None
        self._active_command_workers: list[CommandWorker] = []
        self._speak_replies = True
        self._voice_state = VoiceState.IDLE.value
        self._last_fps = 0.0
        self.mini_pill = FloatingMiniPill()
        self.mini_pill.restore_requested.connect(self._restore_from_mini_mode)
        self.mini_pill.ptt_requested.connect(self.trigger_push_to_talk)

        # Build UI
        self._build_ui()
        self._refresh_system_metrics()

        # Lightweight resource monitor timer
        self._monitor_timer = QTimer(self)
        self._monitor_timer.setInterval(1500)
        self._monitor_timer.timeout.connect(self._refresh_system_metrics)
        self._monitor_timer.start()

        # Initial greeting
        self.assistant_panel.append_message(
            "System",
            f"{build_time_greeting()}. JARVIS online — camera, microphone, and cursor control start OFF for privacy.",
        )

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("CentralRoot")
        self.setCentralWidget(root)

        outer = QVBoxLayout(root)
        outer.setContentsMargins(14, 14, 14, 14)
        outer.setSpacing(12)

        # Top header bar
        header = QFrame()
        header.setObjectName("HeaderBar")
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(16, 10, 16, 10)

        self.arc_reactor = ArcReactorWidget(size=44)
        h_layout.addWidget(self.arc_reactor)
        brand_col = QVBoxLayout()
        brand = QLabel("J.A.R.V.I.S.")
        brand.setObjectName("BrandTitle")
        sub = QLabel("LOCAL-FIRST AI DESKTOP ASSISTANT")
        sub.setObjectName("BrandSubtitle")
        brand_col.addWidget(brand)
        brand_col.addWidget(sub)
        h_layout.addLayout(brand_col)
        h_layout.addStretch(1)

        self.state_badge = QLabel("STATE: IDLE")
        self.state_badge.setObjectName("StatusBadge")
        self.wake_badge = QLabel(f"WAKE: '{self.wake_word.wake_word}'")
        self.wake_badge.setObjectName("StatusBadge")
        self.ai_badge = QLabel("AI: READY" if self.ai_engine.is_configured else "AI: NO KEY")
        self.ai_badge.setObjectName("StatusBadgeActive" if self.ai_engine.is_configured else "StatusBadge")
        self.mic_badge = QLabel("MIC: OFF")
        self.mic_badge.setObjectName("StatusBadge")

        for b in (self.state_badge, self.wake_badge, self.ai_badge, self.mic_badge):
            h_layout.addWidget(b)

        self.mini_mode_btn = QPushButton("Mini Mode")
        self.mini_mode_btn.setToolTip("Collapse into an always-on-top floating pill")
        self.mini_mode_btn.clicked.connect(self._enter_mini_mode)
        h_layout.addWidget(self.mini_mode_btn)
        outer.addWidget(header)

        # Tabs: Dashboard & Settings
        tabs = QTabWidget()
        dash_page = QWidget()
        dash_layout = QVBoxLayout(dash_page)
        dash_layout.setContentsMargins(10, 10, 10, 10)
        dash_layout.setSpacing(12)

        main_row = QHBoxLayout()
        main_row.setSpacing(12)

        self.camera_panel = CameraPanel(initial_sensitivity=self.cursor_controller.config.sensitivity)
        self.camera_panel.camera_toggled.connect(self.toggle_camera)
        self.camera_panel.cursor_toggled.connect(self.toggle_cursor)
        self.camera_panel.sensitivity_changed.connect(self.cursor_controller.set_sensitivity)
        self.camera_panel.calibrate_clicked.connect(self._open_calibration_dialog)

        self.assistant_panel = AssistantPanel(speak_replies=self._speak_replies)
        self.assistant_panel.message_submitted.connect(lambda text: self.submit_user_input(text, source="You"))
        self.assistant_panel.mic_toggled.connect(self.toggle_microphone)
        self.assistant_panel.ptt_clicked.connect(self.trigger_push_to_talk)
        self.assistant_panel.speak_replies_toggled.connect(self._set_speak_replies)
        self.assistant_panel.clear_history_clicked.connect(self._clear_conversation)

        main_row.addWidget(self.camera_panel, stretch=5)
        main_row.addWidget(self.assistant_panel, stretch=5)
        dash_layout.addLayout(main_row, stretch=1)

        self.monitor_panel = SystemMonitorPanel()
        self.monitor_panel.diagnostic_requested.connect(self._run_diagnostic)
        dash_layout.addWidget(self.monitor_panel)
        tabs.addTab(dash_page, "Dashboard")

        # Settings tab
        mic_choices: list[tuple[int | None, str]] = []
        try:
            for dev in self.microphone.list_input_devices():
                mic_choices.append((dev.index, dev.name))
        except MicrophoneError:
            mic_choices = []

        self.settings_panel = SettingsPanel(
            camera_index=self.settings.vision.camera_index,
            mic_devices=mic_choices,
            wake_word=self.wake_word.wake_word,
            voice_rate=self.tts.rate,
            voice_volume=self.tts.volume,
            cursor_sensitivity=self.cursor_controller.config.sensitivity,
            pinch_threshold=self.gesture_recognizer.config.pinch_threshold,
            stability_frames=self.gesture_recognizer.config.stability_frames,
            fist_stability_frames=self.gesture_recognizer.config.fist_stability_frames,
            ai_provider=self.ai_engine.provider_name,
            ai_model=self.ai_engine.model_name,
            api_key_configured=self.ai_engine.is_configured,
        )
        self.settings_panel.settings_applied.connect(self._apply_settings)
        self.settings_panel.api_key_submitted.connect(self._save_gemini_api_key)
        tabs.addTab(self.settings_panel, "Settings")
        outer.addWidget(tabs, stretch=1)

        # Dedicated bottom safety bar (placed away from top-right window/header controls
        # to prevent accidental clicks during cursor control)
        safety_bar = QFrame()
        safety_bar.setObjectName("HeaderBar")
        s_layout = QHBoxLayout(safety_bar)
        s_layout.setContentsMargins(14, 8, 14, 8)
        s_layout.setSpacing(14)

        self.emergency_btn = QPushButton("EMERGENCY STOP")
        self.emergency_btn.setObjectName("EmergencyButton")
        self.emergency_btn.setCheckable(True)
        self.emergency_btn.setToolTip("Immediately halt cursor movement and automated actions (Ctrl+Shift+Esc)")
        self.emergency_btn.clicked.connect(self._on_emergency_button_clicked)
        s_layout.addWidget(self.emergency_btn)

        safety_hint = QLabel("Shortcut: Ctrl+Shift+Esc  •  Gesture: hold closed fist to engage emergency stop")
        safety_hint.setObjectName("BrandSubtitle")
        s_layout.addWidget(safety_hint)
        s_layout.addStretch(1)
        outer.addWidget(safety_bar)

        self._emergency_shortcut = QShortcut(QKeySequence("Ctrl+Shift+Esc"), self)
        self._emergency_shortcut.activated.connect(
            lambda: self.emergency_stop.trigger("Keyboard shortcut (Ctrl+Shift+Esc)")
        )
        self._ptt_shortcut = QShortcut(QKeySequence("Ctrl+Space"), self)
        self._ptt_shortcut.activated.connect(self.trigger_push_to_talk)

    # --- Thread-safe confirmation bridge ---
    def _request_confirmation_threadsafe(self, request: ConfirmationRequest) -> bool:
        if QThread.currentThread() is self.thread():
            ans = QMessageBox.question(self, "Confirm Sensitive Action", request.message)
            return ans == QMessageBox.StandardButton.Yes
        event = Event()
        result_box: list[bool] = [False]
        self._pending_confirm_events.append(event)
        try:
            self._confirm_request_signal.emit(request, event, result_box)
            event.wait(timeout=60.0)
            return result_box[0]
        finally:
            if event in self._pending_confirm_events:
                self._pending_confirm_events.remove(event)

    def _handle_confirm_on_gui_thread(
        self, request: ConfirmationRequest, event: Event, result_box: list[bool]
    ) -> None:
        if event.is_set():
            return
        ans = QMessageBox.question(
            self,
            "Confirm Sensitive Action",
            request.message,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        result_box[0] = ans == QMessageBox.StandardButton.Yes
        event.set()

    # --- Subsystem control methods (all marshaled safely via Qt signals) ---
    def _apply_device_toggle_on_gui_thread(self, device: str, enabled: bool) -> None:
        if device == "cursor":
            self.camera_panel.cursor_btn.setChecked(enabled)
        elif device == "camera":
            self.camera_panel.camera_btn.setChecked(enabled)
        elif device == "mic":
            self.assistant_panel.mic_btn.setChecked(enabled)

    def _set_cursor_from_cmd(self, enabled: bool, message: str) -> ActionOutcome:
        self._device_toggle_signal.emit("cursor", enabled)
        return ActionOutcome(success=True, message=message)

    def _set_camera_from_cmd(self, enabled: bool, message: str) -> ActionOutcome:
        self._device_toggle_signal.emit("camera", enabled)
        return ActionOutcome(success=True, message=message)

    def _set_mic_from_cmd(self, enabled: bool, message: str) -> ActionOutcome:
        self._device_toggle_signal.emit("mic", enabled)
        return ActionOutcome(success=True, message=message)

    def toggle_camera(self, enabled: bool) -> None:
        if enabled:
            if self._vision_worker is not None and self._vision_worker.isRunning():
                return
            self._vision_worker = VisionWorker(
                camera_index=self.settings_panel.camera_index_spin.value(),
                width=self.settings.vision.camera_width,
                height=self.settings.vision.camera_height,
                gesture_recognizer=self.gesture_recognizer,
                cursor_controller=self.cursor_controller,
            )
            self._vision_worker.frame_ready.connect(self.camera_panel.update_frame)
            self._vision_worker.status_ready.connect(self._on_vision_status)
            self._vision_worker.error_occurred.connect(self._on_vision_error)
            self._vision_worker.start()
        else:
            self._stop_vision_worker()

    def _stop_vision_worker(self) -> None:
        worker = self._vision_worker
        self._vision_worker = None
        if worker is not None:
            worker.stop()
            worker.wait(2500)

    def toggle_cursor(self, enabled: bool) -> None:
        if enabled and self.emergency_stop.is_stopped:
            self.assistant_panel.append_message(
                "System",
                "Cannot enable cursor while Emergency Stop is active. Reset it first.",
            )
            self.camera_panel.cursor_btn.blockSignals(True)
            self.camera_panel.cursor_btn.setChecked(False)
            self.camera_panel.cursor_btn.setText("Cursor Control: OFF")
            self.camera_panel.cursor_btn.blockSignals(False)
            return
        self.cursor_controller.set_enabled(enabled)

    def toggle_microphone(self, enabled: bool) -> None:
        if enabled:
            if self._voice_worker is not None and self._voice_worker.isRunning():
                return
            self._voice_worker = VoiceWorker(
                microphone=self.microphone,
                stt=self.stt,
                wake_word=self.wake_word,
            )
            self._voice_worker.state_changed.connect(self._set_voice_state)
            self._voice_worker.command_heard.connect(
                lambda txt: self.submit_user_input(txt, source="Voice")
            )
            self._voice_worker.error_occurred.connect(self._on_voice_error)
            self._voice_worker.start()
            self.mic_badge.setText("MIC: ACTIVE")
            self.mic_badge.setObjectName("StatusBadgeActive")
            self._refresh_style(self.mic_badge)
        else:
            self._stop_voice_worker()
            self.mic_badge.setText("MIC: OFF")
            self.mic_badge.setObjectName("StatusBadge")
            self._refresh_style(self.mic_badge)
            self._set_voice_state(VoiceState.IDLE.value)

    def _stop_voice_worker(self) -> None:
        worker = self._voice_worker
        self._voice_worker = None
        if worker is not None:
            worker.stop()
            worker.wait(2500)

    def _on_emergency_button_clicked(self, checked: bool) -> None:
        if checked:
            self.emergency_stop.trigger("Emergency stop button pressed")
        else:
            self.emergency_stop.reset()

    def _on_emergency_stop_changed(self, stopped: bool, reason: str | None) -> None:
        # Queued Qt signal safely marshals updates from VisionWorker / CommandWorker
        self._emergency_signal.emit(stopped, reason)

    def _sync_emergency_ui(self, stopped: bool, reason: str | None) -> None:
        self.emergency_btn.blockSignals(True)
        self.emergency_btn.setChecked(stopped)
        self.emergency_btn.setText("RESET EMERGENCY STOP" if stopped else "EMERGENCY STOP")
        self.emergency_btn.blockSignals(False)
        if stopped:
            self.camera_panel.cursor_btn.blockSignals(True)
            self.camera_panel.cursor_btn.setChecked(False)
            self.camera_panel.cursor_btn.setText("Cursor Control: OFF")
            self.camera_panel.cursor_btn.blockSignals(False)
            self.cursor_controller.set_enabled(False)
            self.arc_reactor.set_state(self._voice_state, emergency=True)
            self.mini_pill.update_state(self._voice_state, emergency=True)
            self.assistant_panel.append_message(
                "System", f"EMERGENCY STOP ACTIVE: {reason or 'halted'}."
            )
        else:
            self.arc_reactor.set_state(self._voice_state, emergency=False)
            self.mini_pill.update_state(self._voice_state, emergency=False)
            self.assistant_panel.append_message("System", "Emergency stop reset. Manual control ready.")

    def submit_user_input(self, text: str, *, source: str = "You") -> None:
        self.assistant_panel.append_message(source, text)
        worker = CommandWorker(
            router=self.router,
            tts=self.tts,
            user_text=text,
            speak_reply=self._speak_replies,
        )
        self._active_command_workers.append(worker)
        worker.state_changed.connect(self._set_voice_state)
        worker.finished_result.connect(self._on_command_result)
        worker.finished.connect(lambda w=worker: self._cleanup_command_worker(w))
        worker.start()

    def _on_command_result(self, result: RouteResult) -> None:
        speaker = "System" if result.status in {"blocked", "emergency_stopped", "ai_error"} else "JARVIS"
        self.assistant_panel.append_message(speaker, result.response_text)

    def _cleanup_command_worker(self, worker: CommandWorker) -> None:
        if worker in self._active_command_workers:
            self._active_command_workers.remove(worker)
        worker.deleteLater()

    def _handle_run_routine(self, intent: CommandIntent) -> ActionOutcome:
        def _exec_step(step_intent: CommandIntent) -> ActionOutcome:
            decision = self.permission_policy.check(step_intent)
            if not decision.allowed:
                return ActionOutcome(success=False, message=decision.reason or "Step blocked.")
            handler = self.router._handlers.get(step_intent.name)
            if handler is None:
                return ActionOutcome(success=False, message=f"No handler for '{step_intent.name}'.")
            return handler(step_intent)

        return self.routine_runner.run(intent.target or "", _exec_step)

    def _handle_explain_screen(self, intent: CommandIntent) -> ActionOutcome:
        try:
            png_bytes = self.screen_capture.capture_png()
        except Exception as exc:
            return ActionOutcome(success=False, message=f"Screen capture failed: {exc}")
        prompt = intent.target or "Explain what is visible on my screen concisely."
        ai_resp = self.ai_engine.ask_with_image(prompt, png_bytes, mime_type="image/png")
        if ai_resp.ok:
            return ActionOutcome(success=True, message=ai_resp.text)
        return ActionOutcome(success=False, message=ai_resp.error_message or "Screen analysis failed.")

    def _enter_mini_mode(self) -> None:
        self.hide()
        self.mini_pill.update_state(self._voice_state, emergency=self.emergency_stop.is_stopped)
        self.mini_pill.show()

    def _restore_from_mini_mode(self) -> None:
        self.mini_pill.hide()
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def trigger_push_to_talk(self) -> None:
        if self._ptt_worker is not None and self._ptt_worker.isRunning():
            return
        if self._voice_worker is not None and self._voice_worker.isRunning():
            self.assistant_panel.append_message("System", "Continuous mic is already listening.")
            return
        self._ptt_worker = PushToTalkWorker(microphone=self.microphone, stt=self.stt)
        self._ptt_worker.state_changed.connect(self._set_voice_state)
        self._ptt_worker.command_heard.connect(lambda txt: self.submit_user_input(txt, source="Voice"))
        self._ptt_worker.error_occurred.connect(self._on_voice_error)
        self._ptt_worker.start()

    def _run_diagnostic(self, kind: str) -> None:
        if kind == "tts":
            self.submit_user_input("What time is it?", source="System")
        elif kind == "briefing":
            self.submit_user_input("Give me a briefing", source="You")
        elif kind == "mic":
            try:
                devices = self.microphone.list_input_devices()
                names = ", ".join(d.name for d in devices[:3]) or "none"
                self.assistant_panel.append_message("System", f"Detected microphones: {names}.")
            except MicrophoneError as exc:
                self.assistant_panel.append_message("System", f"Mic diagnostic failed: {exc}")

    def _on_vision_status(self, status: str, gesture: str, hand_info: str, lighting: str, fps: float) -> None:
        self._last_fps = fps
        self.camera_panel.update_tracking_status(
            status=status, gesture=gesture, hand_info=hand_info, lighting=lighting
        )

    def _on_vision_error(self, message: str) -> None:
        self.assistant_panel.append_message("System", f"Camera error: {message}")
        self.camera_panel.camera_btn.blockSignals(True)
        self.camera_panel.camera_btn.setChecked(False)
        self.camera_panel.camera_btn.setText("Enable Camera")
        self.camera_panel.camera_btn.blockSignals(False)
        self.camera_panel.set_camera_inactive(f"Camera error: {message}")

    def _on_voice_error(self, message: str) -> None:
        self.assistant_panel.append_message("System", f"Voice error: {message}")
        if self._voice_worker is None or not self._voice_worker.isRunning():
            self.assistant_panel.mic_btn.blockSignals(True)
            self.assistant_panel.mic_btn.setChecked(False)
            self.assistant_panel.mic_btn.setText("Enable Mic")
            self.assistant_panel.mic_btn.blockSignals(False)
            self.mic_badge.setText("MIC: ERROR")
            self.mic_badge.setObjectName("StatusBadgeAlert")
            self._refresh_style(self.mic_badge)

    def _set_voice_state(self, state: str) -> None:
        self._voice_state = state
        self.state_badge.setText(f"STATE: {state.upper()}")
        if state in {VoiceState.LISTENING.value, VoiceState.SPEAKING.value, VoiceState.PROCESSING.value}:
            self.state_badge.setObjectName("StatusBadgeActive")
        elif state == VoiceState.ERROR.value:
            self.state_badge.setObjectName("StatusBadgeAlert")
        else:
            self.state_badge.setObjectName("StatusBadge")
        self._refresh_style(self.state_badge)
        self.arc_reactor.set_state(state, emergency=self.emergency_stop.is_stopped)
        self.mini_pill.update_state(state, emergency=self.emergency_stop.is_stopped)

    def _set_speak_replies(self, enabled: bool) -> None:
        self._speak_replies = bool(enabled)
        self.tts.set_enabled(self._speak_replies)

    def _clear_conversation(self) -> None:
        self.conversation.clear()
        self.assistant_panel.clear_transcript()
        self.assistant_panel.append_message("System", "Session conversation cleared.")

    def _open_calibration_dialog(self) -> None:
        dlg = CalibrationDialog(self.cursor_controller.config.active_region, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            try:
                region = dlg.build_region()
                self.cursor_controller.set_active_region(region)
                save_active_region(region)
                self.assistant_panel.append_message(
                    "System",
                    f"Cursor active region saved: ({region.left:.2f}, {region.top:.2f}) to ({region.right:.2f}, {region.bottom:.2f}).",
                )
            except ValueError as exc:
                QMessageBox.warning(self, "Invalid Calibration", str(exc))

    def _apply_settings(self, cfg: dict[str, Any]) -> None:
        self.microphone.set_device(cfg["microphone_index"])
        try:
            self.wake_word.set_wake_word(cfg["wake_word"])
            self.wake_badge.setText(f"WAKE: '{self.wake_word.wake_word}'")
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Wake Word", str(exc))
        self.tts.set_rate(cfg["voice_rate"])
        self.tts.set_volume(cfg["voice_volume"])
        self.cursor_controller.set_sensitivity(cfg["cursor_sensitivity"])
        self.camera_panel.set_sensitivity_value(cfg["cursor_sensitivity"])
        self.gesture_recognizer.config = GestureConfig(
            stability_frames=int(cfg["stability_frames"]),
            fist_stability_frames=int(
                cfg.get("fist_stability_frames", self.gesture_recognizer.config.fist_stability_frames)
            ),
            debounce_ms=self.gesture_recognizer.config.debounce_ms,
            pinch_threshold=float(cfg["pinch_threshold"]),
            pinch_release_threshold=max(float(cfg["pinch_threshold"]) + 0.12, 0.45),
            scroll_deadzone=self.gesture_recognizer.config.scroll_deadzone,
            scroll_multiplier=self.gesture_recognizer.config.scroll_multiplier,
            sensitivity=self.gesture_recognizer.config.sensitivity,
            mappings=self.gesture_recognizer.config.mappings,
        )
        self.assistant_panel.append_message("System", "Settings applied.")

    def _save_gemini_api_key(self, api_key: str) -> None:
        try:
            save_api_key(api_key, env_var="GEMINI_API_KEY")
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid API Key", str(exc))
            return
        self.settings = load_settings()
        self.ai_engine = AIEngine(self.settings.ai)
        self.router.ai_engine = self.ai_engine
        self.settings_panel.api_key_input.setPlaceholderText("Configured (enter new key to replace)")
        self._refresh_system_metrics()
        self.assistant_panel.append_message(
            "System",
            "Gemini API key saved locally to .env and activated. (Key is never logged.)",
        )

    def _refresh_system_metrics(self) -> None:
        cpu = psutil.cpu_percent(interval=None)
        ram = psutil.virtual_memory().percent
        cam_on = self._vision_worker is not None and self._vision_worker.isRunning()
        mic_on = self._voice_worker is not None and self._voice_worker.isRunning()
        ai_ok = self.ai_engine.is_configured
        if not ai_ok:
            ai_text = "No API Key"
        elif self.ai_engine.last_connected:
            ai_text = "Connected"
        else:
            ai_text = "Configured"
        self.ai_badge.setText(f"AI: {ai_text.upper()}")
        self.ai_badge.setObjectName("StatusBadgeActive" if ai_ok else "StatusBadge")
        self._refresh_style(self.ai_badge)
        battery_text = "n/a"
        battery = getattr(psutil, "sensors_battery", lambda: None)()
        if battery is not None:
            plug = "+" if battery.power_plugged else ""
            battery_text = f"{battery.percent:.0f}%{plug}"
        self.monitor_panel.update_metrics(
            cpu_percent=cpu,
            ram_percent=ram,
            camera_on=cam_on,
            mic_on=mic_on,
            ai_text=ai_text,
            ai_ok=ai_ok,
            fps=self._last_fps,
            battery_text=battery_text,
        )

    @staticmethod
    def _refresh_style(widget: QLabel) -> None:
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    def closeEvent(self, event: Any) -> None:
        self._monitor_timer.stop()
        self.arc_reactor.stop_animation()
        self.mini_pill.reactor.stop_animation()
        self.mini_pill.close()
        # Release any worker threads waiting on modal confirmation dialogs
        for pending in list(self._pending_confirm_events):
            pending.set()
        self._stop_vision_worker()
        self._stop_voice_worker()
        if self._ptt_worker is not None and self._ptt_worker.isRunning():
            self.microphone.stop()
            self._ptt_worker.wait(2000)
        for worker in list(self._active_command_workers):
            worker.wait(2000)
        self.emergency_stop.unsubscribe(self._on_emergency_stop_changed)
        self.tts.close()
        self.microphone.close()
        if self._owns_db:
            self.db.close()
        super().closeEvent(event)
