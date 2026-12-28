"""Conversation and action-audit persistence repository."""

from __future__ import annotations

from dataclasses import dataclass

from storage.database import DatabaseManager, redact_secrets


@dataclass(frozen=True)
class StoredMessage:
    role: str
    content: str
    created_at: str


@dataclass(frozen=True)
class StoredActionLog:
    intent: str
    target: str | None
    status: str
    detail: str | None
    created_at: str


class HistoryRepository:
    """Stores conversation messages and sanitized action logs in SQLite."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def add_message(self, session_id: str, role: str, content: str) -> None:
        safe_content = redact_secrets(content)
        self._db.execute(
            "INSERT INTO conversations (session_id, role, content) VALUES (?, ?, ?)",
            (session_id, role, safe_content),
        )

    def get_session_messages(self, session_id: str, limit: int = 20) -> list[StoredMessage]:
        rows = self._db.fetch_all(
            """
            SELECT role, content, created_at
            FROM (
                SELECT id, role, content, created_at
                FROM conversations
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
            )
            ORDER BY id ASC
            """,
            (session_id, max(1, int(limit))),
        )
        return [
            StoredMessage(
                role=str(row["role"]),
                content=str(row["content"]),
                created_at=str(row["created_at"]),
            )
            for row in rows
        ]

    def clear_session(self, session_id: str) -> None:
        self._db.execute("DELETE FROM conversations WHERE session_id = ?", (session_id,))

    def log_action(
        self,
        *,
        intent: str,
        target: str | None,
        status: str,
        detail: str | None = None,
    ) -> None:
        self._db.execute(
            "INSERT INTO action_logs (intent, target, status, detail) VALUES (?, ?, ?, ?)",
            (
                redact_secrets(intent),
                redact_secrets(target) if target is not None else None,
                redact_secrets(status),
                redact_secrets(detail) if detail is not None else None,
            ),
        )

    def get_recent_actions(self, limit: int = 25) -> list[StoredActionLog]:
        rows = self._db.fetch_all(
            "SELECT intent, target, status, detail, created_at FROM action_logs ORDER BY id DESC LIMIT ?",
            (max(1, int(limit)),),
        )
        return [
            StoredActionLog(
                intent=str(row["intent"]),
                target=row["target"],
                status=str(row["status"]),
                detail=row["detail"],
                created_at=str(row["created_at"]),
            )
            for row in rows
        ]
