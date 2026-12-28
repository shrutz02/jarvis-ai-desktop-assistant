"""Allowlisted desktop application launcher (never uses `shell=True`)."""

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
import shutil
import subprocess
import webbrowser

from intelligence.command_router import ActionOutcome
from safety.permissions import DEFAULT_ALLOWED_APPS


# Canonical app IDs mapped to human-readable names and candidate executables
APP_REGISTRY: dict[str, tuple[str, tuple[str, ...]]] = {
    "vscode": ("Visual Studio Code", ("code", "code.cmd", "Code.exe")),
    "notepad": ("Notepad", ("notepad.exe", "notepad")),
    "calculator": ("Calculator", ("calc.exe", "calc")),
    "paint": ("Paint", ("mspaint.exe", "mspaint")),
    "explorer": ("File Explorer", ("explorer.exe", "explorer")),
    "chrome": ("Google Chrome", ("chrome.exe", "chrome")),
    "edge": ("Microsoft Edge", ("msedge.exe", "msedge")),
}


def _find_vscode_fallback() -> str | None:
    local_app = os.getenv("LOCALAPPDATA", "")
    candidates = [
        Path(local_app) / "Programs" / "Microsoft VS Code" / "Code.exe" if local_app else None,
        Path(r"C:\Program Files\Microsoft VS Code\Code.exe"),
    ]
    for candidate in candidates:
        if candidate is not None and candidate.exists():
            return str(candidate)
    return None


def _find_windows_browser_fallback(app_id: str) -> str | None:
    local_app = os.getenv("LOCALAPPDATA", "")
    if app_id == "edge":
        paths = [
            Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
            Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        ]
    elif app_id == "chrome":
        paths = [
            Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
            Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        ]
        if local_app:
            paths.append(Path(local_app) / "Google" / "Chrome" / "Application" / "chrome.exe")
    else:
        return None
    for path in paths:
        if path.exists():
            return str(path)
    return None


def _default_resolver(app_id: str) -> str | None:
    entry = APP_REGISTRY.get(app_id)
    if entry is None:
        return None
    # Prefer VS Code GUI exe over code.CMD to avoid flashing a console window
    if app_id == "vscode":
        gui_exe = _find_vscode_fallback()
        if gui_exe:
            return gui_exe
    _, candidates = entry
    for cmd in candidates:
        found = shutil.which(cmd)
        if found:
            return found
    return _find_windows_browser_fallback(app_id)


def _default_launcher(executable_path: str) -> None:
    # Always pass list args with shell=False so injection is impossible
    subprocess.Popen([executable_path], shell=False)


class AppLauncher:
    """Safely launches only explicitly allowlisted Windows applications."""

    def __init__(
        self,
        *,
        allowlist: dict[str, str] | None = None,
        resolver: Callable[[str], str | None] = _default_resolver,
        launcher: Callable[[str], None] = _default_launcher,
        browser_opener: Callable[[str], bool] = webbrowser.open,
    ) -> None:
        self._allowlist = dict(allowlist or DEFAULT_ALLOWED_APPS)
        self._resolver = resolver
        self._launcher = launcher
        self._browser_opener = browser_opener

    def launch(self, requested_name: str) -> ActionOutcome:
        key = (requested_name or "").strip().lower()
        app_id = self._allowlist.get(key)
        if app_id is None:
            return ActionOutcome(
                success=False,
                message=f"'{requested_name}' is not in the approved applications list.",
            )

        if app_id == "browser":
            try:
                opened = bool(self._browser_opener("https://www.google.com"))
            except Exception as exc:
                return ActionOutcome(success=False, message=f"Failed to open browser: {exc}")
            if not opened:
                return ActionOutcome(success=False, message="System browser could not be opened.")
            return ActionOutcome(success=True, message="Opening your default browser.")

        display_name = APP_REGISTRY.get(app_id, (app_id, ()))[0]
        exe_path = self._resolver(app_id)
        if not exe_path:
            return ActionOutcome(
                success=False,
                message=f"{display_name} was not found on this computer.",
            )

        try:
            self._launcher(exe_path)
        except Exception as exc:
            return ActionOutcome(
                success=False,
                message=f"Failed to launch {display_name}: {exc}",
            )
        return ActionOutcome(success=True, message=f"Opening {display_name}.")
