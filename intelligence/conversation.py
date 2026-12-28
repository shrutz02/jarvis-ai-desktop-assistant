"""Session conversation context manager with optional SQLite persistence."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

from storage.history import HistoryRepository


@dataclass(frozen=True)
class ChatMessage:
    role: str     # "user" | "assistant" | "system"
    content: str


class ConversationManager:
    """Tracks bounded chat context for follow-up questions."""

    def __init__(
        self,
        *,
        session_id: str | None = None,
        max_messages: int = 16,
        history_repo: HistoryRepository | None = None,
    ) -> None:
        self.session_id = session_id or uuid4().hex[:12]
        self.max_messages = max(2, int(max_messages))
        self._history_repo = history_repo
        self._messages: list[ChatMessage] = []

        if self._history_repo is not None:
            stored = self._history_repo.get_session_messages(
                self.session_id, limit=self.max_messages
            )
            self._messages = [ChatMessage(role=m.role, content=m.content) for m in stored]

    def add_user_message(self, content: str) -> None:
        self._append("user", content)

    def add_assistant_message(self, content: str) -> None:
        self._append("assistant", content)

    def _append(self, role: str, content: str) -> None:
        cleaned = (content or "").strip()
        if not cleaned:
            return
        self._messages.append(ChatMessage(role=role, content=cleaned))
        if len(self._messages) > self.max_messages:
            self._messages = self._messages[-self.max_messages :]
        if self._history_repo is not None:
            self._history_repo.add_message(self.session_id, role, cleaned)

    def get_context(self) -> list[ChatMessage]:
        return list(self._messages)

    def clear(self) -> None:
        self._messages.clear()
        if self._history_repo is not None:
            self._history_repo.clear_session(self.session_id)
