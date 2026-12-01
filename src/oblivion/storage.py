"""SQLite-backed conversation persistence."""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from oblivion.config import data_directory


class ConversationStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or data_directory() / "conversations.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK(role IN ('system','user','assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_messages_conversation
                    ON messages(conversation_id, id);
            """)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=15)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=15000")
        return db

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def create_conversation(self, title: str = "New conversation") -> str:
        conversation_id = str(uuid.uuid4())
        now = self._now()
        with self._connect() as db:
            db.execute(
                "INSERT INTO conversations(id,title,created_at,updated_at) VALUES(?,?,?,?)",
                (conversation_id, title, now, now),
            )
        return conversation_id

    def list_conversations(self) -> list[tuple[str, str]]:
        with self._connect() as db:
            return db.execute(
                "SELECT id,title FROM conversations ORDER BY updated_at DESC"
            ).fetchall()

    def add_message(self, conversation_id: str, role: str, content: str) -> None:
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"Unsupported message role: {role}")
        now = self._now()
        with self._connect() as db:
            db.execute(
                "INSERT INTO messages(conversation_id,role,content,created_at) VALUES(?,?,?,?)",
                (conversation_id, role, content, now),
            )
            db.execute(
                "UPDATE conversations SET updated_at=? WHERE id=?",
                (now, conversation_id),
            )

    def messages(self, conversation_id: str) -> list[dict[str, str]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT role,content,created_at FROM messages WHERE conversation_id=? ORDER BY id",
                (conversation_id,),
            ).fetchall()
        return [
            {"role": role, "content": content, "created_at": created_at}
            for role, content, created_at in rows
        ]

    def rename_conversation(self, conversation_id: str, title: str) -> None:
        with self._connect() as db:
            db.execute(
                "UPDATE conversations SET title=?,updated_at=? WHERE id=?",
                (title[:120], self._now(), conversation_id),
            )

    def search_messages(
        self, query: str, exclude_conversation_id: str | None = None, limit: int = 5
    ) -> list[dict[str, str]]:
        """Find relevant messages from older conversations using local lexical search."""
        import re

        terms = list(dict.fromkeys(
            token.lower() for token in re.findall(r"[\\w']{3,}", query)
            if token.lower() not in {
                "the", "and", "for", "that", "this", "with", "you", "your",
                "are", "was", "were", "have", "has", "had", "but", "not",
                "what", "when", "where", "which", "who", "how", "why",
                "can", "could", "would", "should", "will", "from", "about",
                "into", "then", "than", "them", "they", "their", "there",
                "just", "also", "does", "did", "its", "it's",
            }
        ))
        if not terms:
            return []

        clauses = " OR ".join("m.content LIKE ?" for _ in terms)
        params: list[object] = [f"%{term}%" for term in terms]
        exclusion = ""
        if exclude_conversation_id:
            exclusion = " AND m.conversation_id != ?"
            params.append(exclude_conversation_id)
        params.append(max(1, min(int(limit) * 12, 100)))

        with self._connect() as db:
            rows = db.execute(
                f"""
                SELECT m.conversation_id, c.title, m.role, m.content, m.created_at
                FROM messages AS m
                JOIN conversations AS c ON c.id = m.conversation_id
                WHERE m.role IN ('user', 'assistant')
                  AND ({clauses}) {exclusion}
                ORDER BY m.id DESC
                LIMIT ?
                """,
                params,
            ).fetchall()

        results = []
        for conversation_id, title, role, content, created_at in rows:
            lowered = content.lower()
            score = sum(1 for term in terms if term in lowered)
            if score:
                results.append({
                    "conversation_id": conversation_id,
                    "title": title,
                    "role": role,
                    "content": content,
                    "created_at": created_at,
                    "score": str(score),
                })
        results.sort(key=lambda item: (int(item["score"]), item["created_at"]), reverse=True)
        return results[:max(1, min(int(limit), 10))]

    def delete_conversation(self, conversation_id: str) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM conversations WHERE id=?", (conversation_id,))
