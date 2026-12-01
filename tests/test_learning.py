import json

from oblivion.core import OblivionCore
from oblivion.learning import MemoryLearner, _parse_payload
from oblivion.storage import ConversationStore


class FakeExtractor:
    def __init__(self, response):
        self.response = response
        self.messages = None

    def complete(self, messages, **kwargs):
        self.messages = messages
        return self.response


def test_learning_requires_verbatim_source_evidence_and_keeps_provenance(tmp_path):
    path = tmp_path / "oblivion.db"
    store = ConversationStore(path)
    core = OblivionCore(path)
    conversation_id = store.create_conversation("Preferences")
    source_text = "I prefer concise technical answers. Please avoid filler."
    message_id = store.add_message(conversation_id, "user", source_text)
    model = FakeExtractor(json.dumps({
        "memories": [
            {
                "category": "preference",
                "content": "The user prefers concise technical answers.",
                "evidence": "I prefer concise technical answers.",
                "evidence_type": "explicit",
                "confidence": 0.98,
                "is_correction": False,
                "supersedes": [],
            },
            {
                "category": "fact",
                "content": "The user lives in Amsterdam.",
                "evidence": "The user lives in Amsterdam.",
                "evidence_type": "explicit",
                "confidence": 1.0,
                "is_correction": False,
                "supersedes": [],
            },
        ]
    }))

    learned = MemoryLearner().learn_from_message(
        model=model, core=core, store=store,
        conversation_id=conversation_id, message_id=message_id, user_text=source_text,
    )

    memories = core.active_memories()
    assert learned == 1
    assert len(memories) == 1
    assert memories[0]["evidence"] == "I prefer concise technical answers."
    assert memories[0]["source_conversation_id"] == conversation_id
    assert memories[0]["source_conversation_title"] == "Preferences"
    assert memories[0]["source_message_id"] == message_id
    assert memories[0]["evidence_type"] == "explicit"
    assert "concise technical answers" in core.memory_context("How should answers be written?")
    assert "Amsterdam" not in core.memory_context("Where does the user live?")
    assert MemoryLearner().learn_from_message(
        model=model, core=core, store=store,
        conversation_id=conversation_id, message_id=message_id, user_text=source_text,
    ) == 0
    with core._connect() as db:
        assert db.execute("SELECT COUNT(*) FROM core_experiences").fetchone()[0] == 1


def test_explicit_correction_supersedes_but_preserves_old_memory(tmp_path):
    path = tmp_path / "oblivion.db"
    store = ConversationStore(path)
    core = OblivionCore(path)
    conversation_id = store.create_conversation("Correction")
    old_text = "I prefer long, detailed answers."
    old_message_id = store.add_message(conversation_id, "user", old_text)
    old_id = core.remember(
        category="preference", content="The user prefers long, detailed answers.",
        evidence=old_text, evidence_type="explicit", confidence=0.95,
        source_conversation_id=conversation_id, source_message_id=old_message_id,
        source_created_at=store.message_by_id(old_message_id)["created_at"],
    )
    correction_text = "Correction: I prefer concise answers, not long detailed ones."
    correction_message_id = store.add_message(conversation_id, "user", correction_text)
    model = FakeExtractor(json.dumps({
        "memories": [{
            "category": "correction",
            "content": "The user prefers concise answers rather than long, detailed ones.",
            "evidence": "I prefer concise answers, not long detailed ones.",
            "evidence_type": "explicit",
            "confidence": 0.99,
            "is_correction": True,
            "supersedes": [old_id],
        }]
    }))

    assert MemoryLearner().learn_from_message(
        model=model, core=core, store=store,
        conversation_id=conversation_id, message_id=correction_message_id,
        user_text=correction_text,
    ) == 1

    with core._connect() as db:
        old_status = db.execute(
            "SELECT status FROM core_memories WHERE id=?", (old_id,)
        ).fetchone()[0]
    assert old_status == "superseded"
    assert len(core.active_memories()) == 1
    assert "concise answers" in core.active_memories()[0]["content"]
    with core._connect() as db:
        experience_kind = db.execute(
            "SELECT kind FROM core_experiences ORDER BY created_at DESC LIMIT 1"
        ).fetchone()[0]
    assert experience_kind == "user_correction"


def test_invalid_or_malformed_extraction_is_ignored():
    assert _parse_payload("not JSON") == []
    assert _parse_payload('{"memories":"not a list"}') == []
    assert _parse_payload('{"memories":[{"content":"ok"}]}') == [{"content": "ok"}]


def test_inferred_memory_confidence_is_capped(tmp_path):
    core = OblivionCore(tmp_path / "oblivion.db")
    memory_id = core.remember(
        category="other", content="Tentative inference", evidence="A source quote",
        evidence_type="inferred", confidence=0.99,
        source_conversation_id="conversation", source_message_id=1,
        source_created_at=core._now(),
    )
    assert memory_id
    assert core.active_memories()[0]["confidence"] == 0.55
    core.remember(
        category="other", content="Invalid confidence", evidence="A source quote",
        evidence_type="explicit", confidence=float("nan"),
        source_conversation_id="conversation", source_message_id=2,
        source_created_at=core._now(),
    )
    invalid = next(item for item in core.active_memories() if item["content"] == "Invalid confidence")
    assert invalid["confidence"] == 0.0
