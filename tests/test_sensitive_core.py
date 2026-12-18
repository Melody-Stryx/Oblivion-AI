import sqlite3

from oblivion.core import OblivionCore


def _remember(core, content, evidence, message_id=1):
    return core.remember(
        category="fact",
        content=content,
        evidence=evidence,
        evidence_type="explicit",
        confidence=0.99,
        source_conversation_id="conv-1",
        source_message_id=message_id,
        source_created_at="2026-12-18T00:00:00+00:00",
    )


def test_core_rejects_credential_but_allows_topic(tmp_path):
    core = OblivionCore(tmp_path / "oblivion.db")
    assert _remember(core, "Password is hunter2", "Password is hunter2") is None
    assert core.active_memories() == []
    memory_id = _remember(
        core, "Uses a password manager", "I use a password manager", message_id=2
    )
    assert memory_id
    assert core.active_memories()[0]["content"] == "Uses a password manager"


def test_correct_memory_rejects_credential(tmp_path):
    core = OblivionCore(tmp_path / "oblivion.db")
    memory_id = _remember(core, "Likes tea", "I like tea")
    assert memory_id
    assert core.correct_memory(memory_id, "Password is hunter2") is False
    assert core.active_memories()[0]["content"] == "Likes tea"


def test_startup_purge_redacts_derived_records_not_history(tmp_path):
    path = tmp_path / "oblivion.db"
    core = OblivionCore(path)
    memory_id = _remember(core, "Likes tea", "I like tea")
    assert memory_id
    with sqlite3.connect(path) as db:
        db.execute(
            "UPDATE core_memories SET content=?,evidence=? WHERE id=?",
            ("Password is hunter2", "Password is hunter2", memory_id),
        )
    reopened = OblivionCore(path)
    assert reopened.active_memories() == []
    with sqlite3.connect(path) as db:
        content, evidence, status = db.execute(
            "SELECT content,evidence,status FROM core_memories WHERE id=?",
            (memory_id,),
        ).fetchone()
    assert "hunter2" not in content
    assert "hunter2" not in evidence
    assert status == "superseded"


def test_inner_reflection_rejects_credential(tmp_path):
    core = OblivionCore(tmp_path / "oblivion.db")
    result = core.record_inner_reflection(
        thought="The password is hunter2 and that seems worth retaining here.",
        reasoning="It appeared in the exchange and might matter later on.",
        evidence=[{"speaker": "user", "excerpt": "Password is hunter2"}],
        confidence=0.9,
        source="conversation:test",
    )
    assert result is None
    assert core.inner_life_context() == ""
