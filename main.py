"""JARVIS AI Desktop Assistant — Main Entry Point.

Runs the futuristic PySide6 dashboard by default. Pass `--check` to run the
headless Phase 1 environment and configuration check instead.
"""

from __future__ import annotations

import logging
import platform
import sys

from config.settings import load_gesture_config, load_settings
from safety.emergency_stop import EmergencyStop


def configure_logging(level: str) -> None:
    """Configure concise structured logging without printing secrets."""
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )


def get_system_snapshot() -> dict[str, object]:
    """Collect lightweight OS/Python/resource info using stdlib and psutil."""
    snapshot: dict[str, object] = {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": sys.version.split()[0],
    }
    try:
        import psutil

        vm = psutil.virtual_memory()
        snapshot["cpu_cores_logical"] = psutil.cpu_count(logical=True)
        snapshot["ram_total_gb"] = round(vm.total / (1024 ** 3), 2)
        snapshot["ram_used_percent"] = vm.percent
    except ImportError:
        snapshot["psutil"] = "not installed"
    return snapshot


def run_startup_check() -> int:
    """Run headless startup verification without activating hardware."""
    settings = load_settings()
    configure_logging(settings.log_level)
    logger = logging.getLogger("jarvis.main")

    gestures = load_gesture_config()
    stop_latch = EmergencyStop()
    snapshot = get_system_snapshot()

    logger.info("JARVIS Startup Check")
    logger.info("System: %s", snapshot)
    logger.info(
        "Privacy defaults -> camera=%s, microphone=%s, cursor=%s",
        settings.privacy.auto_enable_camera,
        settings.privacy.auto_enable_microphone,
        settings.privacy.auto_enable_cursor,
    )
    logger.info(
        "AI config -> provider=%s, model=%s, api_key_configured=%s",
        settings.ai.provider,
        settings.ai.model,
        settings.ai.api_key_present,
    )
    logger.info(
        "Gesture mappings loaded: %d (emergency_stop=%s)",
        len(gestures.get("mappings", {})),
        stop_latch.is_stopped,
    )
    return 0


def launch_gui() -> int:
    """Launch the PySide6 JARVIS desktop dashboard."""
    from PySide6.QtWidgets import QApplication

    from interface.main_window import JarvisMainWindow

    settings = load_settings()
    configure_logging(settings.log_level)
    app = QApplication(sys.argv)
    window = JarvisMainWindow(settings=settings)
    window.show()
    return app.exec()


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--check" in args:
        return run_startup_check()
    return launch_gui()


if __name__ == "__main__":
    raise SystemExit(main())
