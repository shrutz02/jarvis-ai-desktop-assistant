"""Safe, allowlisted multi-step JARVIS routines & system briefings."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Any

import psutil

from config.settings import CONFIG_DIR
from intelligence.command_router import ActionOutcome, CommandIntent


DEFAULT_ROUTINES_PATH = CONFIG_DIR / "routines.json"


@dataclass(frozen=True)
class RoutineDefinition:
    name: str
    label: str
    greeting: str
    steps: tuple[tuple[str, str | None], ...]


def load_routines(path: Path | None = None) -> dict[str, RoutineDefinition]:
    target = path if path is not None else DEFAULT_ROUTINES_PATH
    if not target.exists():
        return {}
    with target.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = json.load(handle)
    entries = raw.get("routines", {})
    result: dict[str, RoutineDefinition] = {}
    if not isinstance(entries, dict):
        return result
    for key, cfg in entries.items():
        if not isinstance(cfg, dict):
            continue
        raw_steps = cfg.get("steps", [])
        steps: list[tuple[str, str | None]] = []
        for s in raw_steps:
            if isinstance(s, dict) and s.get("intent"):
                steps.append((str(s["intent"]), s.get("target")))
        result[key.strip().lower()] = RoutineDefinition(
            name=key.strip().lower(),
            label=str(cfg.get("label", key.title())),
            greeting=str(cfg.get("greeting", f"Running {key}.")),
            steps=tuple(steps),
        )
    return result


def build_time_greeting(now: datetime | None = None) -> str:
    current = now or datetime.now()
    hour = current.hour
    if 5 <= hour < 12:
        return "Good morning"
    if 12 <= hour < 17:
        return "Good afternoon"
    if 17 <= hour < 22:
        return "Good evening"
    return "Hello"


def build_briefing_message(now: datetime | None = None) -> str:
    current = now or datetime.now()
    greeting = build_time_greeting(current)
    time_str = current.strftime("%I:%M %p").lstrip("0")
    date_str = current.strftime("%A, %B %d")
    cpu = psutil.cpu_percent(interval=None)
    ram = psutil.virtual_memory().percent
    parts = [
        f"{greeting}. It is {time_str} on {date_str}.",
        f"CPU load is {cpu:.0f}% and RAM usage is {ram:.0f}%.",
    ]
    battery = getattr(psutil, "sensors_battery", lambda: None)()
    if battery is not None:
        state = "charging" if battery.power_plugged else "on battery"
        parts.append(f"Battery is at {battery.percent:.0f}% ({state}).")
    return " ".join(parts)


class RoutineRunner:
    """Executes safe multi-step routines through the caller's permission-checked dispatcher."""

    def __init__(self, routines: dict[str, RoutineDefinition] | None = None) -> None:
        self.routines = routines if routines is not None else load_routines()

    def list_routine_names(self) -> list[str]:
        return sorted(self.routines.keys())

    def run(
        self,
        routine_name: str,
        step_executor: Callable[[CommandIntent], ActionOutcome],
    ) -> ActionOutcome:
        key = (routine_name or "").strip().lower()
        routine = self.routines.get(key)
        if routine is None:
            return ActionOutcome(
                success=False,
                message=f"Unknown routine '{routine_name}'.",
            )
        results: list[str] = [routine.greeting]
        any_failed = False
        for intent_name, target in routine.steps:
            outcome = step_executor(
                CommandIntent(
                    name=intent_name,
                    target=target,
                    raw_text=f"{intent_name} {target or ''}".strip(),
                    requires_action=True,
                )
            )
            results.append(outcome.message)
            if not outcome.success:
                any_failed = True
        return ActionOutcome(success=not any_failed, message=" ".join(results))
