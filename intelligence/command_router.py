"""Controlled command router enforcing JARVIS's mandatory safety pipeline:

    User Input
        -> Input Processing
        -> Intent Recognition
        -> Command Router
        -> Permission Check
        -> Approved Action
        -> Execution Result
        -> Assistant Response

AI-generated text is NEVER converted into executable terminal commands.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import re

from intelligence.ai_engine import AIEngine
from intelligence.conversation import ConversationManager
from safety.emergency_stop import EmergencyStop
from storage.history import HistoryRepository


@dataclass(frozen=True)
class CommandIntent:
    """Structured intent extracted deterministically from user input."""

    name: str
    target: str | None = None
    raw_text: str = ""
    requires_action: bool = False


@dataclass(frozen=True)
class PermissionDecision:
    allowed: bool
    reason: str | None = None


@dataclass(frozen=True)
class ActionOutcome:
    success: bool
    message: str


@dataclass(frozen=True)
class RouteResult:
    """Final response object returned to voice/GUI callers."""

    intent: str
    status: str  # "ok" | "blocked" | "emergency_stopped" | "error" | "ai_reply" | "ai_error"
    response_text: str
    executed_action: bool = False
    target: str | None = None


PermissionChecker = Callable[[CommandIntent], PermissionDecision]
ActionHandler = Callable[[CommandIntent], ActionOutcome]


_OPEN_RE = re.compile(r"^(?:open|launch|start)\s+(.+)$", re.IGNORECASE)
_TYPE_RE = re.compile(r"^type\s+(.+)$", re.IGNORECASE)
_WEBSITE_KEYWORDS = {
    "youtube",
    "google",
    "github",
    "wikipedia",
    "reddit",
    "gmail",
    "stackoverflow",
}

# Known dangerous shell-like phrases explicitly denied from execution
_SHELL_PATTERNS = re.compile(
    r"^(?:run\s+(?:cmd|powershell|bash|shell|terminal|command)|exec\b|rm\s+-rf|del\s+/|format\s+[a-z]:)",
    re.IGNORECASE,
)


def recognize_intent(raw_text: str) -> CommandIntent:
    """Classify normalized user text into a safe, explicit `CommandIntent`."""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        return CommandIntent(name="invalid", raw_text="", requires_action=False)

    lower = re.sub(r"[?.!,]+$", "", cleaned.lower()).strip()

    # Explicitly reject raw shell/terminal execution requests
    if _SHELL_PATTERNS.search(lower):
        return CommandIntent(name="forbidden_shell", target=cleaned, raw_text=cleaned, requires_action=True)

    # Emergency / subsystem control commands
    if lower in {"emergency stop", "emergency pause", "abort", "halt"}:
        return CommandIntent(name="emergency_stop", raw_text=cleaned, requires_action=True)
    if lower in {"pause cursor", "pause mouse"}:
        return CommandIntent(name="pause_cursor", raw_text=cleaned, requires_action=True)
    if lower in {"resume cursor", "resume mouse", "enable cursor"}:
        return CommandIntent(name="enable_cursor", raw_text=cleaned, requires_action=True)
    if lower in {"disable cursor", "turn off cursor", "cursor off"}:
        return CommandIntent(name="disable_cursor", raw_text=cleaned, requires_action=True)
    if lower in {"disable hand tracking", "stop hand tracking", "turn off camera", "camera off"}:
        return CommandIntent(name="disable_camera", raw_text=cleaned, requires_action=True)
    if lower in {"enable hand tracking", "turn on camera", "camera on"}:
        return CommandIntent(name="enable_camera", raw_text=cleaned, requires_action=True)
    if lower in {"stop listening", "disable microphone", "mic off", "mute microphone"}:
        return CommandIntent(name="stop_listening", raw_text=cleaned, requires_action=True)

    # Safe local queries & briefings
    if any(phrase in lower for phrase in ("morning briefing", "evening briefing", "status briefing", "daily briefing", "give me a briefing")):
        return CommandIntent(name="briefing", raw_text=cleaned, requires_action=True)
    if any(phrase in lower for phrase in ("what's on my screen", "what is on my screen", "explain my screen", "look at my screen", "summarize my screen", "read my screen", "explain this screen")):
        return CommandIntent(name="explain_screen", target=cleaned, raw_text=cleaned, requires_action=True)
    if lower in {"study mode", "coding mode", "break mode", "focus mode"} or lower.startswith(("start ", "activate ")) and any(
        r in lower for r in ("study mode", "coding mode", "break mode", "focus mode")
    ):
        for r_name in ("study mode", "coding mode", "break mode", "focus mode"):
            if r_name in lower:
                return CommandIntent(name="run_routine", target=r_name, raw_text=cleaned, requires_action=True)
    if any(phrase in lower for phrase in ("what time", "current time", "tell me the time")):
        return CommandIntent(name="get_time", raw_text=cleaned, requires_action=True)
    if any(phrase in lower for phrase in ("what date", "today's date", "what day is it", "current date")):
        return CommandIntent(name="get_date", raw_text=cleaned, requires_action=True)
    if any(phrase in lower for phrase in ("system info", "system status", "cpu usage", "ram usage", "memory usage")):
        return CommandIntent(name="system_info", raw_text=cleaned, requires_action=True)

    # Controlled typing (requires confirmation in Phase 7)
    type_match = _TYPE_RE.match(cleaned)
    if type_match:
        return CommandIntent(
            name="type_text",
            target=type_match.group(1).strip(),
            raw_text=cleaned,
            requires_action=True,
        )

    # Open approved website or application
    open_match = _OPEN_RE.match(cleaned)
    if open_match:
        target = open_match.group(1).strip().rstrip(".")
        target_lower = target.lower()
        if (
            target_lower.startswith(("http://", "https://", "www."))
            or "." in target_lower and " " not in target_lower
            or target_lower in _WEBSITE_KEYWORDS
        ):
            return CommandIntent(name="open_website", target=target, raw_text=cleaned, requires_action=True)
        return CommandIntent(name="open_app", target=target, raw_text=cleaned, requires_action=True)

    # Default: general question, technical explanation, coding help, summarization
    return CommandIntent(name="ai_query", raw_text=cleaned, requires_action=False)


class CommandRouter:
    """Routes intents through permission checks, emergency stop, and allowlisted handlers."""

    def __init__(
        self,
        *,
        ai_engine: AIEngine | None = None,
        conversation: ConversationManager | None = None,
        emergency_stop: EmergencyStop | None = None,
        permission_checker: PermissionChecker | None = None,
        action_handlers: dict[str, ActionHandler] | None = None,
        history_repo: HistoryRepository | None = None,
    ) -> None:
        self.ai_engine = ai_engine
        self.conversation = conversation or ConversationManager(history_repo=history_repo)
        self.emergency_stop = emergency_stop or EmergencyStop()
        self._permission_checker = permission_checker
        self._handlers: dict[str, ActionHandler] = dict(action_handlers or {})
        self._history_repo = history_repo

    def register_handler(self, intent_name: str, handler: ActionHandler) -> None:
        self._handlers[intent_name] = handler

    def set_permission_checker(self, checker: PermissionChecker) -> None:
        self._permission_checker = checker

    def _log(self, intent: CommandIntent, status: str, detail: str) -> None:
        if self._history_repo is not None:
            self._history_repo.log_action(
                intent=intent.name,
                target=intent.target,
                status=status,
                detail=detail,
            )

    def handle(self, user_input: str) -> RouteResult:
        """Process one user command/message through the complete safety pipeline."""
        intent = recognize_intent(user_input)
        if intent.name == "invalid":
            return RouteResult(
                intent="invalid",
                status="error",
                response_text="I didn't receive a valid command.",
                executed_action=False,
            )

        # Record user turn cleanly
        self.conversation.add_user_message(intent.raw_text)

        # Hard refusal of arbitrary shell commands
        if intent.name == "forbidden_shell":
            msg = "For safety, I cannot execute arbitrary terminal or shell commands."
            self.conversation.add_assistant_message(msg)
            self._log(intent, "blocked", msg)
            return RouteResult(intent=intent.name, status="blocked", response_text=msg, target=intent.target)

        # Emergency stop command itself always runs immediately
        if intent.name == "emergency_stop":
            self.emergency_stop.trigger("Voice/text emergency stop command")
            msg = "Emergency stop engaged. Cursor control and automated actions are halted."
            self.conversation.add_assistant_message(msg)
            self._log(intent, "ok", msg)
            return RouteResult(
                intent=intent.name,
                status="emergency_stopped",
                response_text=msg,
                executed_action=True,
            )

        # Non-action conversational AI query
        if not intent.requires_action:
            if self.ai_engine is None:
                msg = "AI engine is not configured right now, so I can only handle local commands."
                self.conversation.add_assistant_message(msg)
                return RouteResult(intent=intent.name, status="ai_error", response_text=msg)

            ai_resp = self.ai_engine.ask(
                intent.raw_text,
                context=self.conversation.get_context(),
            )
            if ai_resp.ok:
                self.conversation.add_assistant_message(ai_resp.text)
                return RouteResult(intent=intent.name, status="ai_reply", response_text=ai_resp.text)

            msg = ai_resp.error_message or "AI service is currently unavailable."
            self.conversation.add_assistant_message(msg)
            return RouteResult(intent=intent.name, status="ai_error", response_text=msg)

        # Block all desktop actions while emergency stop is active
        # (allow read-only time/date/system_info and disabling devices!)
        safe_during_stop = {"get_time", "get_date", "system_info", "briefing", "disable_cursor", "disable_camera", "stop_listening"}
        if self.emergency_stop.is_stopped and intent.name not in safe_during_stop:
            msg = "Action blocked because emergency stop is active. Reset emergency stop first."
            self.conversation.add_assistant_message(msg)
            self._log(intent, "emergency_stopped", msg)
            return RouteResult(
                intent=intent.name,
                status="emergency_stopped",
                response_text=msg,
                target=intent.target,
            )

        # Mandatory permission check before any action
        if self._permission_checker is not None:
            decision = self._permission_checker(intent)
            if not decision.allowed:
                msg = decision.reason or f"Action '{intent.name}' is not permitted."
                self.conversation.add_assistant_message(msg)
                self._log(intent, "blocked", msg)
                return RouteResult(
                    intent=intent.name,
                    status="blocked",
                    response_text=msg,
                    target=intent.target,
                )

        # Dispatch strictly to registered Python handler
        handler = self._handlers.get(intent.name)
        if handler is None:
            msg = f"No handler is enabled for '{intent.name}' yet."
            self.conversation.add_assistant_message(msg)
            self._log(intent, "error", msg)
            return RouteResult(
                intent=intent.name,
                status="error",
                response_text=msg,
                target=intent.target,
            )

        try:
            outcome = handler(intent)
        except Exception as exc:
            msg = f"Action failed: {exc}"
            self.conversation.add_assistant_message(msg)
            self._log(intent, "error", msg)
            return RouteResult(
                intent=intent.name,
                status="error",
                response_text=msg,
                target=intent.target,
            )

        status = "ok" if outcome.success else "error"
        self.conversation.add_assistant_message(outcome.message)
        self._log(intent, status, outcome.message)
        return RouteResult(
            intent=intent.name,
            status=status,
            response_text=outcome.message,
            executed_action=outcome.success,
            target=intent.target,
        )
