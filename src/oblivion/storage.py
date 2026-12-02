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
                CREATE TABLE IF NOT EXISTS message_attachments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
                    path TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(message_id, path)
                );
                CREATE INDEX IF NOT EXISTS idx_attachments_message
                    ON message_attachments(message_id, id);
            """)
            try:
                db.executescript("""
                    CREATE VIRTUAL TABLE IF NOT EXISTS message_search USING fts5(
                        conversation_id UNINDEXED, title, role UNINDEXED,
                        content, created_at UNINDEXED,
                        tokenize='unicode61 remove_diacritics 2'
                    );
                    CREATE TRIGGER IF NOT EXISTS messages_search_insert
                    AFTER INSERT ON messages BEGIN
                        INSERT INTO message_search(
                            rowid, conversation_id, title, role, content, created_at
                        )
                        SELECT NEW.id, NEW.conversation_id, c.title, NEW.role,
                               NEW.content, NEW.created_at
                        FROM conversations AS c WHERE c.id=NEW.conversation_id;
                    END;
                    CREATE TRIGGER IF NOT EXISTS messages_search_delete
                    AFTER DELETE ON messages BEGIN
                        DELETE FROM message_search WHERE rowid=OLD.id;
                    END;
                    CREATE TRIGGER IF NOT EXISTS messages_search_update
                    AFTER UPDATE ON messages BEGIN
                        DELETE FROM message_search WHERE rowid=OLD.id;
                        INSERT INTO message_search(
                            rowid, conversation_id, title, role, content, created_at
                        )
                        SELECT NEW.id, NEW.conversation_id, c.title, NEW.role,
                               NEW.content, NEW.created_at
                        FROM conversations AS c WHERE c.id=NEW.conversation_id;
                    END;
                    CREATE TRIGGER IF NOT EXISTS conversations_search_title
                    AFTER UPDATE OF title ON conversations BEGIN
                        UPDATE message_search SET title=NEW.title
                        WHERE conversation_id=NEW.id;
                    END;
                    INSERT INTO message_search(
                        rowid, conversation_id, title, role, content, created_at
                    )
                    SELECT m.id, m.conversation_id, c.title, m.role, m.content, m.created_at
                    FROM messages AS m
                    JOIN conversations AS c ON c.id=m.conversation_id
                    WHERE NOT EXISTS (
                        SELECT 1 FROM message_search AS f WHERE f.rowid=m.id
                    );
                """)
            except sqlite3.OperationalError:
                # LIKE-based retrieval remains available if this SQLite lacks FTS5.
                pass

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=15)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=15000")
        return db

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def get_or_create_continuous_conversation(self) -> str:
        """Return the sole chat and fold legacy conversations into it without losing messages."""
        import uuid

        now = self._now()
        with self._connect() as db:
            rows = db.execute(
                "SELECT id FROM conversations ORDER BY created_at, id"
            ).fetchall()
            if not rows:
                conversation_id = str(uuid.uuid4())
                db.execute(
                    "INSERT INTO conversations(id,title,created_at,updated_at) VALUES(?,?,?,?)",
                    (conversation_id, "Conversation", now, now),
                )
                return conversation_id

            # Keep the oldest conversation ID so existing memory references remain valid.
            conversation_id = str(rows[0][0])
            db.execute(
                "UPDATE messages SET conversation_id=? WHERE conversation_id<>?",
                (conversation_id, conversation_id),
            )
            db.execute(
                "DELETE FROM conversations WHERE id<>?",
                (conversation_id,),
            )
            latest = db.execute(
                "SELECT MAX(created_at) FROM messages WHERE conversation_id=?",
                (conversation_id,),
            ).fetchone()[0]
            db.execute(
                "UPDATE conversations SET title='Conversation', updated_at=? WHERE id=?",
                (latest or now, conversation_id),
            )
        return conversation_id

    def create_conversation(self, title: str = "New conversation") -> str:
        conversation_id = str(uuid.uuid4())
        now = self._now()
        with self._connect() as db:
            db.execute(
                "INSERT INTO conversations(id,title,created_at,updated_at) VALUES(?,?,?,?)",
                (conversation_id, title, now, now),
            )
        return conversation_id

    def list_conversations(self) -> list[tuple[str, str, str]]:
        """Return conversations newest-first with the timestamp of their last message."""
        with self._connect() as db:
            return db.execute(
                """
                SELECT c.id,c.title,
                       COALESCE(
                           (SELECT MAX(m.created_at) FROM messages AS m
                            WHERE m.conversation_id=c.id),
                           c.created_at
                       ) AS last_message_at
                FROM conversations AS c
                ORDER BY last_message_at DESC
                """
            ).fetchall()

    def conversation_title(self, conversation_id: str) -> str | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT title FROM conversations WHERE id=?", (conversation_id,)
            ).fetchone()
        return row[0] if row else None

    def add_message(self, conversation_id: str, role: str, content: str) -> int:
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
            message_id = int(db.execute("SELECT last_insert_rowid()").fetchone()[0])
        return message_id

    def append_message_content(self, message_id: int, fragment: str) -> None:
        """Durably append streamed output so interrupted replies are never lost."""
        if not fragment:
            return
        now = self._now()
        with self._connect() as db:
            row = db.execute(
                "SELECT conversation_id FROM messages WHERE id=? AND role='assistant'",
                (int(message_id),),
            ).fetchone()
            if row is None:
                return
            db.execute(
                "UPDATE messages SET content=content || ?, "
                "created_at=CASE WHEN content='' THEN ? ELSE created_at END "
                "WHERE id=?",
                (fragment, now, int(message_id)),
            )
            db.execute(
                "UPDATE conversations SET updated_at=? WHERE id=?",
                (now, row[0]),
            )

    def save_message_attachments(self, message_id: int, paths: list[str]) -> list[dict[str, str]]:
        """Copy uploaded images into Oblivion's data directory and bind them to a message."""
        import shutil

        with self._connect() as db:
            existing = db.execute(
                "SELECT path, filename FROM message_attachments WHERE message_id=? ORDER BY id",
                (int(message_id),),
            ).fetchall()
        if existing:
            return [{"path": row[0], "filename": row[1]} for row in existing]

        attachment_dir = self.path.parent / "attachments"
        attachment_dir.mkdir(parents=True, exist_ok=True)
        saved: list[dict[str, str]] = []
        created_files: list[Path] = []
        try:
            for source_value in paths:
                source = Path(source_value).expanduser()
                if not source.is_file() or source.stat().st_size > 20 * 1024 * 1024:
                    raise ValueError(f"Image is missing or exceeds the 20 MB limit: {source.name}")
                target = attachment_dir / f"{uuid.uuid4().hex}{source.suffix.lower()}"
                shutil.copy2(source, target)
                created_files.append(target)
                saved.append({"path": str(target), "filename": source.name})
            now = self._now()
            with self._connect() as db:
                if db.execute(
                    "SELECT 1 FROM messages WHERE id=? AND role='user'",
                    (int(message_id),),
                ).fetchone() is None:
                    raise ValueError("The message for these attachments no longer exists.")
                db.executemany(
                    "INSERT INTO message_attachments(message_id,path,filename,created_at) VALUES(?,?,?,?)",
                    [(int(message_id), item["path"], item["filename"], now) for item in saved],
                )
        except Exception:
            for path in created_files:
                path.unlink(missing_ok=True)
            raise
        return saved

    def attachments_for_message(self, message_id: int) -> list[dict[str, str]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT path, filename FROM message_attachments WHERE message_id=? ORDER BY id",
                (int(message_id),),
            ).fetchall()
        return [{"path": row[0], "filename": row[1]} for row in rows]

    def replace_message_content(self, message_id: int, content: str) -> None:
        """Persist processed attachment context on its original user message."""
        now = self._now()
        with self._connect() as db:
            row = db.execute(
                "SELECT conversation_id FROM messages WHERE id=? AND role='user'",
                (int(message_id),),
            ).fetchone()
            if row is None:
                return
            db.execute(
                "UPDATE messages SET content=? WHERE id=?",
                (str(content), int(message_id)),
            )
            db.execute(
                "UPDATE conversations SET updated_at=? WHERE id=?",
                (now, row[0]),
            )


    def edit_user_message_and_truncate(self, message_id: int, content: str) -> list[str]:
        """Edit a user message and remove all later turns; return deleted attachment paths."""
        now = self._now()
        with self._connect() as db:
            row = db.execute(
                "SELECT conversation_id FROM messages WHERE id=? AND role='user'",
                (int(message_id),),
            ).fetchone()
            if row is None:
                raise ValueError("Only an existing user message can be edited.")
            conversation_id = str(row[0])
            paths = [str(item[0]) for item in db.execute(
                """
                SELECT a.path FROM message_attachments AS a
                JOIN messages AS m ON m.id=a.message_id
                WHERE m.conversation_id=? AND m.id>?
                """, (conversation_id, int(message_id))
            ).fetchall()]
            db.execute(
                "DELETE FROM messages WHERE conversation_id=? AND id>?",
                (conversation_id, int(message_id)),
            )
            db.execute(
                "UPDATE messages SET content=?,created_at=? WHERE id=?",
                (str(content), now, int(message_id)),
            )
            db.execute(
                "UPDATE conversations SET updated_at=? WHERE id=?",
                (now, conversation_id),
            )
        return paths

    def delete_empty_message(self, message_id: int) -> None:
        """Remove an unused empty streaming placeholder."""
        with self._connect() as db:
            db.execute(
                "DELETE FROM messages WHERE id=? AND role='assistant' AND content=''",
                (int(message_id),),
            )

    def message_by_id(self, message_id: int) -> dict[str, str] | None:
        with self._connect() as db:
            row = db.execute(
                """
                SELECT conversation_id,role,content,created_at
                FROM messages WHERE id=?
                """,
                (int(message_id),),
            ).fetchone()
        if row is None:
            return None
        return {
            "conversation_id": row[0], "role": row[1],
            "content": row[2], "created_at": row[3],
        }

    def messages_with_ids(self, conversation_id: str) -> list[dict[str, str | int]]:
        with self._connect() as db:
            rows = db.execute(
                """
                SELECT id,role,content,created_at FROM messages
                WHERE conversation_id=? ORDER BY id
                """,
                (conversation_id,),
            ).fetchall()
        return [
            {"id": message_id, "role": role, "content": content, "created_at": created_at}
            for message_id, role, content, created_at in rows
        ]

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
        clean_title = " ".join(title.split())[:120]
        if not clean_title:
            raise ValueError("Conversation name cannot be empty.")
        # Renaming must not change updated_at: it represents the last message time.
        with self._connect() as db:
            db.execute(
                "UPDATE conversations SET title=? WHERE id=?",
                (clean_title, conversation_id),
            )

    def search_messages(
        self, query: str, exclude_conversation_id: str | None = None, limit: int = 5
    ) -> list[dict[str, str]]:
        """Rank historical messages with local SQLite full-text search."""
        import re

        stop_words = {
            "the", "and", "for", "that", "this", "with", "you", "your",
            "are", "was", "were", "have", "has", "had", "but", "not",
            "what", "when", "where", "which", "who", "how", "why",
            "can", "could", "would", "should", "will", "from", "about",
            "into", "then", "than", "them", "they", "their", "there",
            "just", "also", "does", "did", "its", "it's",
        }
        terms = list(dict.fromkeys(
            token.lower() for token in re.findall(r"[\w']{3,}", query)
            if token.lower() not in stop_words
        ))
        if not terms:
            return []

        safe_query = " OR ".join('"{}"'.format(term.replace('"', '""')) for term in terms)
        exclusion = " AND conversation_id != ?" if exclude_conversation_id else ""
        params: list[object] = [safe_query]
        if exclude_conversation_id:
            params.append(exclude_conversation_id)
        params.append(max(20, min(int(limit) * 20, 200)))

        with self._connect() as db:
            try:
                rows = db.execute(
                    f"""
                    SELECT rowid, conversation_id, title, role, content, created_at,
                           bm25(message_search, 0.0, 2.0, 0.0, 1.0, 0.0) AS rank
                    FROM message_search
                    WHERE message_search MATCH ? {exclusion}
                    ORDER BY rank
                    LIMIT ?
                    """,
                    params,
                ).fetchall()
                use_fts = True
            except sqlite3.OperationalError:
                # Some custom SQLite builds omit FTS5. Keep memory functional there.
                use_fts = False
                clauses = " OR ".join("m.content LIKE ?" for _ in terms)
                fallback_params: list[object] = [f"%{term}%" for term in terms]
                fallback_exclusion = ""
                if exclude_conversation_id:
                    fallback_exclusion = " AND m.conversation_id != ?"
                    fallback_params.append(exclude_conversation_id)
                fallback_params.append(max(20, min(int(limit) * 20, 200)))
                rows = db.execute(
                    f"""
                    SELECT m.id, m.conversation_id, c.title, m.role, m.content,
                           m.created_at, 0.0
                    FROM messages AS m
                    JOIN conversations AS c ON c.id = m.conversation_id
                    WHERE m.role IN ('user','assistant')
                      AND ({clauses}) {fallback_exclusion}
                    ORDER BY m.id DESC LIMIT ?
                    """,
                    fallback_params,
                ).fetchall()

        results = []
        for message_id, conversation_id, title, role, text, created_at, rank in rows:
            if role not in {"user", "assistant"}:
                continue
            lowered = text.casefold()
            title_lowered = title.casefold()
            content_terms = set(re.findall(r"[\w']{3,}", lowered))
            title_terms = set(re.findall(r"[\w']{3,}", title_lowered))
            matched = sum(1 for term in terms if term in content_terms)
            title_matches = sum(1 for term in terms if term in title_terms)
            phrase_bonus = 2 if len(terms) > 1 and " ".join(terms) in lowered else 0
            coverage = (matched + title_matches * 1.5) / len(terms)
            # FTS5 BM25 is negative for good matches; coverage makes ranking
            # stable and interpretable across message lengths.
            score = coverage + phrase_bonus + (max(0.0, -float(rank)) * 0.05)
            if score <= 0:
                continue
            results.append({
                "conversation_id": conversation_id,
                "title": title,
                "role": role,
                "content": text,
                "created_at": created_at,
                "score": f"{score:.4f}",
            })

        results.sort(
            key=lambda item: (float(item["score"]), item["created_at"]), reverse=True
        )
        return results[:max(1, min(int(limit), 10))]

    def delete_conversation(self, conversation_id: str) -> None:
        with self._connect() as db:
            paths = [
                row[0] for row in db.execute(
                    """
                    SELECT a.path FROM message_attachments AS a
                    JOIN messages AS m ON m.id=a.message_id
                    WHERE m.conversation_id=?
                    """,
                    (conversation_id,),
                ).fetchall()
            ]
            db.execute("DELETE FROM conversations WHERE id=?", (conversation_id,))
        for value in paths:
            try:
                Path(value).unlink(missing_ok=True)
            except OSError:
                pass
