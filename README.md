# JARVIS AI Desktop Assistant

A modular, local-first Windows desktop AI assistant combining real-time hand tracking, gesture-based cursor control, wake-word voice interaction, conversational AI, controlled desktop automation, and a futuristic PySide6 HUD dashboard.

> **Project Status:** All 10 development phases complete (`56/56` automated tests passing). See **Known Limitations** below for hardware checks to run manually on your machine.

---

## 1. Project Overview

JARVIS runs as one unified, fault-isolated Python desktop application. Each subsystem (camera/hand tracking, cursor control, microphone/STT/wake word, TTS, AI conversation, desktop automation, and GUI) runs independently so one failure does not crash the rest of the application.

All camera processing happens strictly locally in memory—no webcam footage is recorded or uploaded.

## 2. Features

- **Local hand tracking:** Single-hand 21-landmark detection with OpenCV & MediaPipe Tasks API (`hand_landmarker.task`), tracking-loss handling, lighting assessment, and automatic low-light CLAHE contrast enhancement.
- **Air-gesture shortcuts & fingertip trail:** Palm-scale-normalized gestures including index cursor move, pinch left/right clicks, two-finger scroll, open-palm pause, deliberate closed-fist emergency stop, **thumb-up media play/pause**, **left/right air swipe tab switching**, and a glowing cyan fingertip trail.
- **Holographic HUD visuals:** Custom `ArcReactorWidget` (animates only when Listening/Processing/Speaking — 0% animation CPU when idle), **`FloatingMiniPill`** always-on-top mini mode, live FPS & battery telemetry, and click-to-test diagnostics.
- **Screen-aware AI:** Say *"explain my screen"* to capture a single in-memory screenshot (only after confirmation dialog approval!) and analyze it via Gemini Vision.
- **Push-to-talk & smart routines:** Global **`Ctrl+Space`** one-shot voice command button, time-of-day greetings, system **briefing**, and safe multi-step routines (`study mode`, `coding mode`, `break mode`, `focus mode` via `config/routines.json`).
- **Cursor control:** Calibrated `ActiveRegion`, mirroring guard, exponential smoothing + jitter deadzone, explicit ON/OFF toggle (starts OFF), open-palm pause, and closed-fist emergency stop.
- **Voice assistant:** `sounddevice`-based mic capture (no PyAudio needed), configurable wake word (`"Hey Jarvis"`), ambient noise floor check, Google Web Speech STT wrapper, offline `pyttsx3` TTS, and explicit voice state machine (`Sleeping / Listening / Processing / Speaking / Idle / Error`).
- **AI intelligence:** Modular provider architecture (`AIProvider` protocol, lazy `google-genai` Gemini adapter), bounded contextual history persisted in SQLite with automatic secret redaction.
- **Controlled desktop automation:** Allowlisted apps (`VS Code`, `Notepad`, `Calculator`, `Paint`, `File Explorer`, `Browser`, `Chrome`, `Edge`), HTTP(S)-only URL validation, read-only time/date/system info, and confirmation-gated text typing (credential hints refused).
- **Safety & privacy:** Camera/mic/cursor start OFF, separate visible toggles, global `EmergencyStop` overriding all actions, no arbitrary shell execution, and clean hardware release on exit.
- **Futuristic dashboard:** Lightweight `PySide6_Essentials` dark navy/cyan HUD with live CPU/RAM bars, camera preview, calibration dialog, conversation panel, and live Settings tab.

## 3. Architecture

```text
jarvis/
    main.py                  # Launches PySide6 dashboard (pass --check for CLI check)
    run_jarvis.bat           # Double-click Windows launcher
    requirements.txt         # Pinned compatible dependencies (Python 3.15)
    .env.example             # Environment variable template (no real keys)
    models/
        hand_landmarker.task # Local MediaPipe Tasks model (gitignored)
    config/
        settings.py          # Typed env/settings loader (excludes secrets from repr)
        gestures.json        # Configurable palm-normalized thresholds & calibration
    vision/
        camera.py            # Local OpenCV capture, FPS throttle, lighting/CLAHE
        hand_tracker.py      # MediaPipe 1.5 Tasks API HandLandmarker + HUD overlay
        gesture_recognition.py # Hysteresis, stability, debounce, scroll deadzone
        cursor_controller.py # ActiveRegion mapping, calibration, PyAutoGUI adapter
        smoothing.py         # Exponential smoothing + jitter deadzone
    voice/
        microphone.py        # sounddevice capture, RMS energy, VoiceState enum
        speech_recognition.py # Structured STT wrapper (noise/timeout/error safe)
        wake_word.py         # Configurable wake phrase & trailing command extraction
        text_to_speech.py    # Thread-safe offline pyttsx3 wrapper
    intelligence/
        ai_engine.py         # Swappable AIProvider + GeminiProvider
        conversation.py      # Bounded session history manager
        command_router.py    # Intent -> Router -> Permission -> Handler -> Response
    automation/
        app_launcher.py      # Allowlisted launcher (shell=False always)
        browser_actions.py   # Safe HTTP(S) browser navigation
        system_actions.py    # Time/date/system info + controlled typing
    interface/
        main_window.py       # Background QThreads, queued signals, calibration dialog
        camera_panel.py      # Preview, gesture/light badges, toggles, slider
        assistant_panel.py   # Transcript, mic toggle, TTS toggle, text input
        dashboard.py         # SystemMonitorPanel + functional SettingsPanel
        styles.py            # Dark navy/cyan HUD QSS stylesheet
    safety/
        emergency_stop.py    # Thread-safe global stop latch
        permissions.py       # Allowlists, URL validator, secret typing block
        action_confirmation.py # Confirmation contracts & fail-safe default
    storage/
        database.py          # Thread-safe SQLite manager + secret redaction
        history.py           # Conversation & sanitized action-log repository
    tests/                   # 56 automated tests (no webcam/mic/API key required)
```

## 4. Python Installation

Verified on:
- **OS:** Microsoft Windows 11 Home Single Language (Build `26300`, 64-bit)
- **Python:** `3.15.2` (`C:\Users\Shruti\AppData\Local\Python\bin\python.exe`)

## 5. Virtual Environment Setup

```powershell
cd jarvis
& 'C:\Users\Shruti\AppData\Local\Python\bin\python.exe' -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## 6. Dependency Installation

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Installed verified versions: `python-dotenv==1.2.5`, `psutil==7.2.2`, `pytest==9.2.0`, `numpy==2.5.5`, `opencv-contrib-python==5.1.0.95`, `mediapipe==1.5.0`, `PyAutoGUI==0.9.54`, `sounddevice==0.5.6`, `SpeechRecognition==3.19.0`, `pyttsx3==2.99`, `google-genai==3.12.0`, `PySide6_Essentials==6.12.1`.

## 7. API Configuration

To enable conversational AI responses:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set `GEMINI_API_KEY` to your real key. Never commit `.env`.

## 8. Environment Variables

See [`.env.example`](.env.example): `JARVIS_AI_PROVIDER`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `JARVIS_WAKE_WORD`, `JARVIS_MIC_INDEX`, `JARVIS_VOICE_RATE`, `JARVIS_VOICE_VOLUME`, `JARVIS_CAMERA_INDEX`, `JARVIS_CAMERA_WIDTH`, `JARVIS_CAMERA_HEIGHT`, `JARVIS_CURSOR_SENSITIVITY`, `JARVIS_AUTO_ENABLE_CAMERA`, `JARVIS_AUTO_ENABLE_MICROPHONE`, `JARVIS_AUTO_ENABLE_CURSOR`, `JARVIS_DB_PATH`, `JARVIS_LOG_LEVEL`.

## 9. Running the Application

Double-click **`run_jarvis.bat`**, or run:

```powershell
.\.venv\Scripts\python.exe main.py
```

For headless startup diagnostics (without opening the GUI or hardware):

```powershell
.\.venv\Scripts\python.exe main.py --check
```

## 10. Camera and Microphone Setup

- Camera detected: `Camera AI Effect Opt-in` (`OK`, Windows privacy consent: `Allow`)
- Microphone detected: `Microphone (Realtek(R) Audio)` (`OK`, Windows privacy consent: `Allow`)
- MediaPipe Tasks model: `models/hand_landmarker.task` (~7.8 MB float16 model, already downloaded locally). If missing, re-download from `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`.

Standalone live webcam test (press `Q` or `Esc` to quit):

```powershell
.\.venv\Scripts\python.exe -m vision.hand_tracker
```

## 11. Gesture Controls

| Gesture | Action |
|---|---|
| Move index finger | Move cursor |
| Pinch thumb and index finger | Left click *(one-shot, debounced)* |
| Pinch thumb and middle finger | Right click *(one-shot, debounced)* |
| Two fingers moving vertically | Scroll *(deadzone filtered)* |
| Open palm | Pause cursor |
| Closed fist | Emergency stop |

## 12. Cursor Calibration

Click **Calibrate Region** on the Dashboard tab to adjust the normalized active tracking box (`left`, `top`, `right`, `bottom`) and persist it directly to `config/gestures.json`. Smaller boxes reduce how far you need to move your hand to reach all screen corners.

## 13. Troubleshooting

- **Bare `python` fails with WindowsApps error:** Always invoke `.\.venv\Scripts\python.exe` or `run_jarvis.bat`.
- **Camera won't open:** Verify no other app (Teams/Zoom/Camera app) is holding the webcam, and check *Windows Settings → Privacy & security → Camera*.
- **No microphone input:** Check *Settings → Microphone Device* dropdown inside JARVIS and Windows Privacy permissions.
- **Cursor hits corner fail-safe:** PyAutoGUI's `FAILSAFE = True` stops movement if pushed to `(0, 0)` as an extra hardware escape hatch.
- **AI shows `NO API KEY`:** Copy `.env.example` to `.env` and set `GEMINI_API_KEY`.

## 14. Running Tests

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
.\.venv\Scripts\python.exe -m pytest -v
```

All **56 automated tests** run offline with mocked hardware and require no webcam, microphone, or API key.

## 15. License

Licensed under the [MIT License](LICENSE).

## 16. Known Limitations & Manual Verification Checklist

Automated tests verified all software logic, mocked hardware failures, cross-thread Qt signals, the real local MediaPipe model load, real `sounddevice` device enumeration, and real `PyAutoGUI` display resolution. Please verify these live hardware steps on your laptop:

- [ ] Launch `run_jarvis.bat` and confirm the dark HUD window renders cleanly on your display.
- [ ] Toggle **Enable Camera** and verify smooth landmark tracking and gesture labels under your room lighting.
- [ ] Toggle **Cursor Control: ON** and test index pointing, left/right pinch clicks, two-finger scroll, open palm pause, and closed-fist emergency stop.
- [ ] Toggle **Enable Mic**, say `"Hey Jarvis, what time is it?"`, and verify wake-word detection + speaker TTS output.
- [ ] Add `GEMINI_API_KEY` to `.env` and verify live AI Q&A and contextual follow-ups.
- [ ] Standalone PyInstaller `.exe` packaging was intentionally omitted in favor of `run_jarvis.bat` because bundling Python 3.15 + MediaPipe + PySide6 produces a large, harder-to-debug binary.
