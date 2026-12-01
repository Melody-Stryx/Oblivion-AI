import json
from datetime import datetime, timezone

from oblivion.core import OblivionCore
from oblivion.self_improvement import SelfImprovementEngine
from oblivion.storage import ConversationStore


def test_review_waits_for_five_new_user_messages(tmp_path, monkeypatch):
    from oblivion.mod_health import ModHealth
    monkeypatch.setattr(ModHealth, "pending_failures", lambda self: [])
    store = ConversationStore(tmp_path / "chat.db")
    core = OblivionCore(tmp_path / "chat.db")
    conversation = store.create_conversation("Review")
    engine = SelfImprovementEngine(project_root=tmp_path, state_path=tmp_path / "review.json")

    for index in range(4):
        store.add_message(conversation, "user", f"Message {index}")
    assert not engine.should_run(store)

    store.add_message(conversation, "user", "Fifth message")
    assert engine.should_run(store)


def test_review_cooldown_prevents_repeated_runs(tmp_path, monkeypatch):
    from oblivion.mod_health import ModHealth
    monkeypatch.setattr(ModHealth, "pending_failures", lambda self: [])
    store = ConversationStore(tmp_path / "chat.db")
    core = OblivionCore(tmp_path / "chat.db")
    conversation = store.create_conversation("Review")
    for index in range(8):
        store.add_message(conversation, "user", f"Message {index}")
    engine = SelfImprovementEngine(project_root=tmp_path, state_path=tmp_path / "review.json")
    engine._save({
        "last_review_at": datetime.now(timezone.utc).isoformat(),
        "last_review_user_count": 0,
    })
    assert not engine.should_run(store)


def test_candidate_requires_traceable_evidence_and_high_confidence(tmp_path):
    engine = SelfImprovementEngine(project_root=tmp_path, state_path=tmp_path / "review.json")
    files = [{"path": "src/oblivion/app.py", "summary": "Application entry point", "symbols": ["GenerationWorker"]}]
    candidate = {
        "decision": "improve",
        "confidence": 0.95,
        "finding": "A concrete issue",
        "request": "Fix the issue and add a regression test.",
        "verification": "The regression test fails before and passes after.",
        "evidence": [{"source": "src/oblivion/app.py", "observation": "GenerationWorker"}],
    }
    assert engine._validate(candidate, files, [], [])["status"] == "candidate"

    candidate["evidence"][0]["source"] = "invented.py"
    assert engine._validate(candidate, files, [], [])["status"] == "rejected"

    candidate["evidence"][0]["source"] = "src/oblivion/app.py"
    candidate["confidence"] = float("nan")
    assert engine._validate(candidate, files, [], [])["status"] == "rejected"


def test_no_change_is_a_valid_review_result(tmp_path):
    engine = SelfImprovementEngine(project_root=tmp_path, state_path=tmp_path / "review.json")
    assert engine._validate({"decision": "no_change"}, [], [], []) == {"status": "no_change"}
    assert engine._parse('{"decision":"no_change"}') == {"decision": "no_change"}
