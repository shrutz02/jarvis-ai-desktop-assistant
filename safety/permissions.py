"""Explicit allowlists and permission gating for JARVIS desktop automation."""

from __future__ import annotations

from dataclasses import dataclass, field
from urllib.parse import urlparse

from intelligence.command_router import CommandIntent, PermissionDecision
from safety.action_confirmation import (
    ActionConfirmer,
    ConfirmationRequest,
    DenyByDefaultConfirmer,
)
from safety.emergency_stop import EmergencyStop


DEFAULT_ALLOWED_APPS: dict[str, str] = {
    "vs code": "vscode",
    "vscode": "vscode",
    "visual studio code": "vscode",
    "code": "vscode",
    "notepad": "notepad",
    "calculator": "calculator",
    "calc": "calculator",
    "paint": "paint",
    "file explorer": "explorer",
    "explorer": "explorer",
    "browser": "browser",
    "my browser": "browser",
    "default browser": "browser",
    "chrome": "chrome",
    "google chrome": "chrome",
    "edge": "edge",
    "microsoft edge": "edge",
}

DEFAULT_APPROVED_WEBSITES: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "google": "https://www.google.com",
    "github": "https://github.com",
    "wikipedia": "https://www.wikipedia.org",
    "gmail": "https://mail.google.com",
    "stackoverflow": "https://stackoverflow.com",
}

ALWAYS_ALLOWED_INTENTS = frozenset(
    {
        "get_time",
        "get_date",
        "system_info",
        "briefing",
        "run_routine",
        "pause_cursor",
        "enable_cursor",
        "disable_cursor",
        "enable_camera",
        "disable_camera",
        "stop_listening",
        "emergency_stop",
    }
)

SAFE_URL_SCHEMES = frozenset({"http", "https"})

# Reject suspicious credential-like prompts for automated typing
_SENSITIVE_TEXT_HINTS = ("password", "passcode", "cvv", "otp", "api_key", "secret_key")


def validate_safe_url(raw_target: str) -> str | None:
    """Return normalized HTTP(S) URL if safe, or None for disallowed schemes."""
    target = (raw_target or "").strip()
    if not target:
        return None
    lower = target.lower()
    if lower in DEFAULT_APPROVED_WEBSITES:
        return DEFAULT_APPROVED_WEBSITES[lower]
    if lower.startswith("www."):
        target = "https://" + target
    elif "://" not in lower and "." in lower and " " not in lower:
        target = "https://" + target

    parsed = urlparse(target)
    if parsed.scheme.lower() not in SAFE_URL_SCHEMES or not parsed.netloc:
        return None
    if any(ch in target for ch in ("\r", "\n", "\x00")):
        return None
    return target


@dataclass
class PermissionPolicy:
    """Centralized allowlist + confirmation gate checked before every desktop action."""

    emergency_stop: EmergencyStop = field(default_factory=EmergencyStop)
    confirmer: ActionConfirmer = field(default_factory=DenyByDefaultConfirmer)
    allowed_apps: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_ALLOWED_APPS))
    approved_websites: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_APPROVED_WEBSITES))
    safe_during_stop: frozenset[str] = frozenset(
        {"get_time", "get_date", "system_info", "briefing", "disable_cursor", "disable_camera", "stop_listening"}
    )

    def resolve_app_id(self, name: str | None) -> str | None:
        if not name:
            return None
        return self.allowed_apps.get(name.strip().lower())

    def check(self, intent: CommandIntent) -> PermissionDecision:
        """Evaluate whether `intent` is permitted to run."""
        if intent.name == "forbidden_shell":
            return PermissionDecision(
                allowed=False,
                reason="Arbitrary shell/terminal commands are strictly prohibited.",
            )

        if self.emergency_stop.is_stopped and intent.name not in self.safe_during_stop:
            return PermissionDecision(
                allowed=False,
                reason="Blocked because emergency stop is active.",
            )

        if intent.name in ALWAYS_ALLOWED_INTENTS:
            return PermissionDecision(allowed=True)

        if intent.name == "open_app":
            if self.resolve_app_id(intent.target) is None:
                return PermissionDecision(
                    allowed=False,
                    reason=f"Application '{intent.target}' is not in the approved allowlist.",
                )
            return PermissionDecision(allowed=True)

        if intent.name == "open_website":
            url = validate_safe_url(intent.target or "")
            if url is None:
                return PermissionDecision(
                    allowed=False,
                    reason=f"Website '{intent.target}' is invalid or uses a blocked URL scheme.",
                )
            # Known approved shortcuts open directly; arbitrary external domains ask confirmation
            target_lower = (intent.target or "").strip().lower()
            if target_lower in self.approved_websites:
                return PermissionDecision(allowed=True)
            approved = self.confirmer.confirm(
                ConfirmationRequest(
                    intent_name="open_website",
                    target=url,
                    message=f"Open external website?\n{url}",
                    risk_level="medium",
                )
            )
            if not approved:
                return PermissionDecision(
                    allowed=False,
                    reason=f"Opening external site '{url}' was cancelled or requires confirmation.",
                )
            return PermissionDecision(allowed=True)

        if intent.name == "explain_screen":
            approved = self.confirmer.confirm(
                ConfirmationRequest(
                    intent_name="explain_screen",
                    target="screen",
                    message="Capture one screenshot in memory and send it to your AI provider for explanation?",
                    risk_level="medium",
                )
            )
            if not approved:
                return PermissionDecision(
                    allowed=False,
                    reason="Screen analysis was cancelled or requires confirmation.",
                )
            return PermissionDecision(allowed=True)

        if intent.name == "type_text":
            text = (intent.target or "").strip()
            if not text:
                return PermissionDecision(allowed=False, reason="No text provided to type.")
            lower_text = text.lower()
            if any(hint in lower_text for hint in _SENSITIVE_TEXT_HINTS):
                return PermissionDecision(
                    allowed=False,
                    reason="Refused to auto-type text that looks like a password or secret.",
                )
            approved = self.confirmer.confirm(
                ConfirmationRequest(
                    intent_name="type_text",
                    target=text,
                    message=f"Type the following text into the active window?\n\"{text[:120]}\"",
                    risk_level="medium",
                )
            )
            if not approved:
                return PermissionDecision(
                    allowed=False,
                    reason="Typing text was cancelled or requires confirmation.",
                )
            return PermissionDecision(allowed=True)

        return PermissionDecision(
            allowed=False,
            reason=f"Action '{intent.name}' is not in the approved action allowlist.",
        )
