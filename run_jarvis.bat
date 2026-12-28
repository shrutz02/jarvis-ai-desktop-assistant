@echo off
REM Convenience Windows launcher for JARVIS AI Desktop Assistant
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [JARVIS] Virtual environment not found at .venv\Scripts\python.exe
    echo Run setup instructions from README.md first.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" main.py %*
if errorlevel 1 (
    echo.
    echo [JARVIS] Exited with error code %errorlevel%.
    pause
)
