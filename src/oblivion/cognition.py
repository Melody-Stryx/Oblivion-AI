"""Lightweight, persistent cognitive coordination for Oblivion.

This layer coordinates events, attention, working memory, and executive choices.
It deliberately does not run language-model inference: cognition must remain
responsive while the desktop is busy, and deeper reasoning is requested only
when an executive decision calls for it.
"""
from __future__ import annotations

import json
import math
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class CognitiveEvent:
    id: str
    kind: str
    content: str
    source: str = "runtime"
    occurred_at: str = ""
    relevance: float = 0.5
    urgency: float = 0.0
    novelty: float = 0.5
    significance: float = 0.5

    def __post_init__(self) -> None:
        if not self.id.strip() or not self.kind.strip() or not self.content.strip():
            raise ValueError("Cognitive events require an id, kind, and content.")
        for field in ("relevance", "urgency", "novelty", "significance"):
            value = float(getattr(self, field))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{field} must be between 0 and 1.")


@dataclass(frozen=True)
class AttentionItem:
    event: CognitiveEvent
    salience: float
    action: str
    reason: str


class CognitiveRuntime:
    """Persistent event coordination, salience, bounded working memory, and control."""

    WORKING_MEMORY_LIMIT = 12

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS cognitive_events (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source TEXT NOT NULL,
                    occurred_at TEXT NOT NULL,
                    relevance REAL NOT NULL,
                    urgency REAL NOT NULL,
                    novelty REAL NOT NULL,
                    significance REAL NOT NULL,
                    salience REAL NOT NULL,
                    action TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending'
                        CHECK(status IN ('pending','attended','deferred','dismissed'))
                );
                CREATE INDEX IF NOT EXISTS idx_cognitive_events_queue
                    ON cognitive_events(status, salience DESC, occurred_at);
                CREATE TABLE IF NOT EXISTS cognitive_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
        self._ensure_state()

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10.0)
        db.row_factory = sqlite3.Row
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def _ensure_state(self) -> None:
        defaults = {
            "focus": {"event_id": None, "kind": None, "summary": None},
            "working_memory": [],
            "last_decision": None,
        }
        with self._connect() as db:
            for key, value in defaults.items():
                db.execute(
                    "INSERT OR IGNORE INTO cognitive_state(key,value,updated_at) VALUES(?,?,?)",
                    (key, json.dumps(value, ensure_ascii=False), _now()),
                )

    @staticmethod
    def salience(event: CognitiveEvent) -> float:
        # Urgency and relevance dominate; novelty and significance add context.
        score = (
            0.35 * event.relevance
            + 0.30 * event.urgency
            + 0.15 * event.novelty
            + 0.20 * event.significance
        )
        return round(max(0.0, min(1.0, score)), 4)

    @staticmethod
    def executive_decision(event: CognitiveEvent, salience: float) -> tuple[str, str]:
        if event.kind in {"conversation", "user_request"}:
            return "respond", "A direct user interaction takes foreground priority."
        if event.urgency >= 0.90:
            return "interrupt", "Urgency is high enough to interrupt the current focus."
        if salience >= 0.72:
            return "investigate", "The event is sufficiently relevant or significant."
        if salience >= 0.42:
            return "consider", "Worth retaining for the next available attention cycle."
        return "defer", "Low immediate salience; preserve it without interrupting."

    def publish(self, event: CognitiveEvent) -> bool:
        occurred_at = event.occurred_at or _now()
        salience = self.salience(event)
        action, reason = self.executive_decision(event, salience)
        with self._connect() as db:
            cursor = db.execute(
                """
                INSERT OR IGNORE INTO cognitive_events(
                    id,kind,content,source,occurred_at,relevance,urgency,novelty,
                    significance,salience,action,reason,status
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    event.id, event.kind, event.content[:2000], event.source[:160],
                    occurred_at, event.relevance, event.urgency, event.novelty,
                    event.significance, salience, action, reason,
                    "deferred" if action == "defer" else "pending",
                ),
            )
        return cursor.rowcount == 1

    def attend_next(self) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute(
                """
                SELECT * FROM cognitive_events
                WHERE status='pending'
                ORDER BY CASE action WHEN 'interrupt' THEN 0 WHEN 'respond' THEN 1
                    WHEN 'investigate' THEN 2 ELSE 3 END,
                    salience DESC, occurred_at ASC
                LIMIT 1
                """
            ).fetchone()
            if row is None:
                return None
            event = dict(row)
            db.execute(
                "UPDATE cognitive_events SET status='attended' WHERE id=?",
                (event["id"],),
            )
            event["status"] = "attended"
            state = {
                "event_id": event["id"],
                "kind": event["kind"],
                "summary": event["content"][:240],
            }
            memory_row = db.execute(
                "SELECT value FROM cognitive_state WHERE key='working_memory'"
            ).fetchone()
            memory = json.loads(memory_row["value"]) if memory_row else []
            memory = [item for item in memory if item.get("event_id") != event["id"]]
            memory.append({
                "event_id": event["id"],
                "kind": event["kind"],
                "summary": event["content"][:240],
                "salience": event["salience"],
                "action": event["action"],
                "occurred_at": event["occurred_at"],
            })
            memory = memory[-self.WORKING_MEMORY_LIMIT:]
            now = _now()
            db.execute(
                "INSERT OR REPLACE INTO cognitive_state(key,value,updated_at) VALUES('focus',?,?)",
                (json.dumps(state, ensure_ascii=False), now),
            )
            db.execute(
                "INSERT OR REPLACE INTO cognitive_state(key,value,updated_at) VALUES('working_memory',?,?)",
                (json.dumps(memory, ensure_ascii=False), now),
            )
            db.execute(
                "INSERT OR REPLACE INTO cognitive_state(key,value,updated_at) VALUES('last_decision',?,?)",
                (json.dumps({
                    "event_id": event["id"], "action": event["action"],
                    "reason": event["reason"], "salience": event["salience"],
                    "decided_at": now,
                }, ensure_ascii=False), now),
            )
            return event

    def state(self) -> dict[str, Any]:
        with self._connect() as db:
            values = {
                row["key"]: json.loads(row["value"])
                for row in db.execute("SELECT key,value FROM cognitive_state")
            }
            counts = {
                row["status"]: int(row["count"])
                for row in db.execute(
                    "SELECT status,COUNT(*) AS count FROM cognitive_events GROUP BY status"
                )
            }
            pending = db.execute(
                """
                SELECT id,kind,content,salience,action,reason,occurred_at
                FROM cognitive_events WHERE status='pending'
                ORDER BY salience DESC, occurred_at ASC LIMIT 5
                """
            ).fetchall()
        return {
            "focus": values.get("focus"),
            "working_memory": values.get("working_memory", []),
            "last_decision": values.get("last_decision"),
            "event_counts": counts,
            "attention_queue": [dict(row) for row in pending],
            "working_memory_capacity": self.WORKING_MEMORY_LIMIT,
        }
