from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any

from app.config import SQLITE_PATH


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ChatMemory:
    """SQLite-backed multi-session chat history store."""

    def __init__(self, db_path: str = SQLITE_PATH) -> None:
        self.db_path = db_path
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_tables()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_tables(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT,
                    created_at TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    role TEXT,
                    content TEXT,
                    timestamp TIMESTAMP
                )
                """
            )

    def create_session(self, session_id: str, title: str = "New Chat") -> None:
        """Create a session if it does not already exist."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO sessions (session_id, title, created_at)
                VALUES (?, ?, ?)
                """,
                (session_id, title, _utc_now()),
            )

    def update_session_title(self, session_id: str, title: str) -> None:
        """Update the title of an existing session."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET title = ? WHERE session_id = ?",
                (title, session_id),
            )

    def list_sessions(self) -> list[dict[str, Any]]:
        """Return all sessions ordered newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT session_id, title, created_at
                FROM sessions
                ORDER BY created_at DESC, rowid DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_session(self, session_id: str) -> None:
        """Delete a session and all of its messages."""
        with self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))

    def add_message(self, session_id: str, role: str, content: str) -> None:
        """Append a message, auto-creating the session and titling on first user message."""
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO sessions (session_id, title, created_at)
                VALUES (?, ?, ?)
                """,
                (session_id, "New Chat", now),
            )
            if role == "user":
                existing_user_msg = conn.execute(
                    """
                    SELECT 1 FROM messages
                    WHERE session_id = ? AND role = 'user'
                    LIMIT 1
                    """,
                    (session_id,),
                ).fetchone()
                if existing_user_msg is None:
                    title = content.strip()[:35] or "New Chat"
                    conn.execute(
                        "UPDATE sessions SET title = ? WHERE session_id = ?",
                        (title, session_id),
                    )

            conn.execute(
                """
                INSERT INTO messages (session_id, role, content, timestamp)
                VALUES (?, ?, ?, ?)
                """,
                (session_id, role, content, now),
            )

    def get_full_history(self, session_id: str) -> list[dict[str, Any]]:
        """Return all messages for a session in chronological order."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, session_id, role, content, timestamp
                FROM messages
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_recent_history(self, session_id: str, limit: int = 6) -> list[dict[str, Any]]:
        """Return the last `limit` messages for a session in chronological order."""
        if limit <= 0:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, session_id, role, content, timestamp
                FROM messages
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
        return [dict(row) for row in reversed(rows)]
