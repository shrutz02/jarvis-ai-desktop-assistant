"""Phase 7 safety, permission allowlist, confirmation, and desktop automation tests."""

from __future__ import annotations

from automation.app_launcher import AppLauncher
from automation.browser_actions import BrowserActions
from automation.system_actions import SystemActions, build_default_handlers
from intelligence.command_router import CommandIntent, CommandRouter
from safety.action_confirmation import CallbackConfirmer, ConfirmationRequest, DenyByDefaultConfirmer
from safety.emergency_stop import EmergencyStop
from safety.permissions import PermissionPolicy, validate_safe_url


def test_validate_safe_url_blocks_dangerous_schemes() -> None:
    assert validate_safe_url("youtube") == "https://www.youtube.com"
    assert validate_safe_url("https://example.com") == "https://example.com"
    assert validate_safe_url("www.python.org") == "https://www.python.org"
    assert validate_safe_url("file:///C:/Windows/System32/cmd.exe") is None
    assert validate_safe_url("javascript:alert(1)") is None
    assert validate_safe_url("https://bad.com\nX-Inject: 1") is None


def test_unapproved_app_cannot_launch() -> None:
    launched: list[str] = []
    apps = AppLauncher(
        resolver=lambda app_id: f"C:/fake/{app_id}.exe",
        launcher=lambda path: launched.append(path),
    )
    denied = apps.launch("powershell")
    assert denied.success is False
    assert launched == []

    missing = AppLauncher(resolver=lambda _id: None, launcher=lambda p: launched.append(p)).launch("notepad")
    assert missing.success is False
    assert "not found" in missing.message.lower()

    ok = apps.launch("VS Code")
    assert ok.success is True
    assert launched == ["C:/fake/vscode.exe"]


def test_browser_actions_respect_url_safety() -> None:
    opened: list[str] = []
    browser = BrowserActions(opener=lambda url: (opened.append(url) or True))

    blocked = browser.open_website("file:///etc/passwd")
    assert blocked.success is False
    assert opened == []

    ok = browser.open_website("github")
    assert ok.success is True
    assert opened == ["https://github.com"]


def test_sensitive_actions_require_confirmation_and_block_secrets() -> None:
    stop = EmergencyStop()
    default_policy = PermissionPolicy(emergency_stop=stop, confirmer=DenyByDefaultConfirmer())

    # Without user confirmation, typing and external websites are denied
    assert default_policy.check(CommandIntent("type_text", "hello world", requires_action=True)).allowed is False
    assert default_policy.check(CommandIntent("open_website", "https://example.org", requires_action=True)).allowed is False

    # Password-like typing is ALWAYS denied even with approval callback
    prompts: list[ConfirmationRequest] = []
    yes_policy = PermissionPolicy(
        emergency_stop=stop,
        confirmer=CallbackConfirmer(lambda req: (prompts.append(req) or True)),
    )
    assert yes_policy.check(CommandIntent("type_text", "my password is 123", requires_action=True)).allowed is False
    assert prompts == []

    # Normal text typing succeeds when explicitly confirmed
    assert yes_policy.check(CommandIntent("type_text", "hello Jarvis", requires_action=True)).allowed is True
    assert len(prompts) == 1
    assert prompts[0].intent_name == "type_text"


def test_end_to_end_router_permissions_and_emergency_stop() -> None:
    launched: list[str] = []
    opened: list[str] = []
    typed: list[str] = []

    stop = EmergencyStop()
    policy = PermissionPolicy(
        emergency_stop=stop,
        confirmer=CallbackConfirmer(lambda _req: True),
    )
    handlers = build_default_handlers(
        app_launcher=AppLauncher(
            resolver=lambda app_id: f"C:/bin/{app_id}.exe",
            launcher=lambda path: launched.append(path),
            browser_opener=lambda url: (opened.append(url) or True),
        ),
        browser_actions=BrowserActions(opener=lambda url: (opened.append(url) or True)),
        system_actions=SystemActions(typer=lambda text: typed.append(text)),
    )
    router = CommandRouter(
        emergency_stop=stop,
        permission_checker=policy.check,
        action_handlers=handlers,
    )

    assert router.handle("What time is it?").executed_action is True
    assert router.handle("What date is it?").executed_action is True
    assert router.handle("System info").executed_action is True
    assert router.handle("Open VS Code").executed_action is True
    assert launched == ["C:/bin/vscode.exe"]
    assert router.handle("Open YouTube").executed_action is True
    assert opened == ["https://www.youtube.com"]
    assert router.handle("Open unknown_malware_app").status == "blocked"
    assert router.handle("Type Good morning").executed_action is True
    assert typed == ["Good morning"]

    # Emergency stop overrides actions, but read-only queries still work
    router.handle("Emergency stop")
    assert router.handle("Open Notepad").status == "emergency_stopped"
    assert router.handle("Type should not run").status == "emergency_stopped"
    assert router.handle("What time is it?").executed_action is True
    assert launched == ["C:/bin/vscode.exe"]
    assert typed == ["Good morning"]
