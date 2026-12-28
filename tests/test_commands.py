"""Phase 6 AI engine, conversation context, SQLite storage, and command router tests."""

from __future__ import annotations

from pathlib import Path

from config.settings import AIConfig
from intelligence.ai_engine import AIEngine
from intelligence.command_router import (
    ActionOutcome,
    CommandIntent,
    CommandRouter,
    PermissionDecision,
    recognize_intent,
)
from intelligence.conversation import ChatMessage, ConversationManager
from safety.emergency_stop import EmergencyStop
from storage.database import DatabaseManager, redact_secrets
from storage.history import HistoryRepository


class MockAIProvider:
    def __init__(self, response: str = "", error: Exception | None = None) -> None:
        self.name = "mock"
        self.model = "mock-1"
        self.response = response
        self.error = error
        self.seen_messages: list[list[ChatMessage]] = []

    def generate(
        self,
        *,
        messages: list[ChatMessage],
        system_prompt: str,
        api_key: str,
        timeout_sec: float,
    ) -> str:
        self.seen_messages.append(list(messages))
        if self.error is not None:
            raise self.error
        return self.response


def _cfg(monkeypatch, key: str | None = "valid_test_key") -> AIConfig:
    if key is None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        return AIConfig(provider="gemini", model="gemini-2.5-flash", api_key_present=False)
    monkeypatch.setenv("GEMINI_API_KEY", key)
    return AIConfig(provider="gemini", model="gemini-2.5-flash", api_key_present=True)


def test_ai_engine_success_and_error_modes(monkeypatch) -> None:
    # Missing API key
    missing = AIEngine(_cfg(monkeypatch, None), provider=MockAIProvider("nope")).ask("Hello")
    assert missing.status == "missing_key" and missing.ok is False

    # Successful response
    ok_provider = MockAIProvider("A firewall filters network traffic.")
    ok = AIEngine(_cfg(monkeypatch), provider=ok_provider).ask("What is a firewall?")
    assert ok.ok is True
    assert "firewall" in ok.text.lower()

    # Invalid API key / auth failure
    auth = AIEngine(_cfg(monkeypatch), provider=MockAIProvider(error=RuntimeError("401 invalid API key"))).ask("Hi")
    assert auth.status == "auth_error"

    # Network failure
    net = AIEngine(_cfg(monkeypatch), provider=MockAIProvider(error=ConnectionError("network unreachable"))).ask("Hi")
    assert net.status == "network_error"

    # Timeout
    to = AIEngine(_cfg(monkeypatch), provider=MockAIProvider(error=TimeoutError("request timed out"))).ask("Hi")
    assert to.status == "timeout"

    # Empty response
    empty = AIEngine(_cfg(monkeypatch), provider=MockAIProvider("   ")).ask("Hi")
    assert empty.status == "empty_response"


def test_intent_recognition_and_shell_command_rejection(monkeypatch) -> None:
    assert recognize_intent("Hey, what time is it?").name == "get_time"
    assert recognize_intent("Open VS Code").name == "open_app"
    assert recognize_intent("Open YouTube").name == "open_website"
    assert recognize_intent("Pause cursor").name == "pause_cursor"
    assert recognize_intent("Stop listening").name == "stop_listening"
    assert recognize_intent("Explain TCP vs UDP").name == "ai_query"
    assert recognize_intent("run powershell Remove-Item foo").name == "forbidden_shell"

    # AI text containing shell commands is strictly returned as text, never executed
    provider = MockAIProvider("rm -rf / # just text")
    router = CommandRouter(ai_engine=AIEngine(_cfg(monkeypatch), provider=provider))
    ai_res = router.handle("How do I clean files?")
    assert ai_res.status == "ai_reply"
    assert ai_res.executed_action is False

    shell_res = router.handle("run cmd whoami")
    assert shell_res.status == "blocked"
    assert shell_res.executed_action is False

    invalid_res = router.handle("   ")
    assert invalid_res.status == "error"


def test_command_router_permission_check_and_emergency_stop(monkeypatch, tmp_path: Path) -> None:
    called: list[str] = []

    def open_app_handler(intent: CommandIntent) -> ActionOutcome:
        called.append(intent.target or "")
        return ActionOutcome(success=True, message=f"Opening {intent.target}.")

    def deny_all(intent: CommandIntent) -> PermissionDecision:
        if intent.target == "blocked_app":
            return PermissionDecision(allowed=False, reason="App is not allowlisted.")
        return PermissionDecision(allowed=True)

    stop = EmergencyStop()
    with DatabaseManager(tmp_path / "jarvis.db") as db:
        repo = HistoryRepository(db)
        router = CommandRouter(
            emergency_stop=stop,
            permission_checker=deny_all,
            action_handlers={"open_app": open_app_handler},
            history_repo=repo,
        )

        # Denied action never calls handler
        denied = router.handle("Open blocked_app")
        assert denied.status == "blocked"
        assert called == []

        # Approved action executes
        allowed = router.handle("Open VS Code")
        assert allowed.status == "ok"
        assert allowed.executed_action is True
        assert called == ["VS Code"]

        # Emergency stop blocks subsequent actions
        es = router.handle("Emergency stop")
        assert es.status == "emergency_stopped"
        assert stop.is_stopped is True
        blocked_after = router.handle("Open VS Code")
        assert blocked_after.status == "emergency_stopped"
        assert called == ["VS Code"]

        logs = repo.get_recent_actions(limit=10)
        assert len(logs) == 4


def test_conversation_persistence_and_secret_redaction(monkeypatch, tmp_path: Path) -> None:
    assert "AIza" not in redact_secrets("key=AIzaSyDummySecretValue1234567890")
    assert "my_pw" not in redact_secrets("password=my_pw")

    provider = MockAIProvider("TCP is reliable; UDP is faster.")
    with DatabaseManager(tmp_path / "jarvis.db") as db:
        repo = HistoryRepository(db)
        convo = ConversationManager(session_id="sess1", history_repo=repo)
        router = CommandRouter(
            ai_engine=AIEngine(_cfg(monkeypatch), provider=provider),
            conversation=convo,
            history_repo=repo,
        )
        router.handle("Explain networking")
        router.handle("Compare TCP and UDP")

        # Follow-up call receives prior conversation context
        assert len(provider.seen_messages[-1]) >= 3

        # Reloading from SQLite restores persisted history
        reloaded = ConversationManager(session_id="sess1", history_repo=repo)
        assert len(reloaded.get_context()) == 4
