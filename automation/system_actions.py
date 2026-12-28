"""Safe local system info actions and controlled active-window typing."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
import platform

import psutil

from automation.app_launcher import AppLauncher
from automation.browser_actions import BrowserActions
from intelligence.command_router import ActionHandler, ActionOutcome, CommandIntent


def _default_typer(text: str) -> None:
    import pyautogui

    pyautogui.FAILSAFE = True
    pyautogui.write(text, interval=0.01)


class SystemActions:
    """Read-only system queries and user-confirmed typing helper."""

    def __init__(self, *, typer: Callable[[str], None] = _default_typer) -> None:
        self._typer = typer

    def get_time(self) -> ActionOutcome:
        now = datetime.now().strftime("%I:%M %p").lstrip("0")
        return ActionOutcome(success=True, message=f"The current time is {now}.")

    def get_date(self) -> ActionOutcome:
        today = datetime.now().strftime("%A, %B %d, %Y")
        return ActionOutcome(success=True, message=f"Today is {today}.")

    def get_system_info(self) -> ActionOutcome:
        try:
            cpu_pct = psutil.cpu_percent(interval=None)
            vm = psutil.virtual_memory()
            ram_total_gb = vm.total / (1024 ** 3)
            msg = (
                f"{platform.system()} {platform.release()} | "
                f"CPU: {cpu_pct:.1f}% ({psutil.cpu_count(logical=True)} threads) | "
                f"RAM: {vm.percent:.1f}% of {ram_total_gb:.1f} GB used."
            )
            return ActionOutcome(success=True, message=msg)
        except Exception as exc:
            return ActionOutcome(success=False, message=f"Unable to read system info: {exc}")

    def type_text(self, text: str) -> ActionOutcome:
        cleaned = (text or "").strip()
        if not cleaned:
            return ActionOutcome(success=False, message="No text to type.")
        try:
            self._typer(cleaned)
        except Exception as exc:
            return ActionOutcome(success=False, message=f"Failed to type text: {exc}")
        return ActionOutcome(success=True, message="Typed your approved text.")


def build_default_handlers(
    *,
    app_launcher: AppLauncher | None = None,
    browser_actions: BrowserActions | None = None,
    system_actions: SystemActions | None = None,
) -> dict[str, ActionHandler]:
    """Wire approved automation modules into `CommandRouter` handlers."""
    apps = app_launcher or AppLauncher()
    browser = browser_actions or BrowserActions()
    system = system_actions or SystemActions()

    return {
        "get_time": lambda _intent: system.get_time(),
        "get_date": lambda _intent: system.get_date(),
        "system_info": lambda _intent: system.get_system_info(),
        "open_app": lambda intent: apps.launch(intent.target or ""),
        "open_website": lambda intent: browser.open_website(intent.target or ""),
        "type_text": lambda intent: system.type_text(intent.target or ""),
    }
