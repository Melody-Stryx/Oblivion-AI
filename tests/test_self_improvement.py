import json
from oblivion.core import OblivionCore
from oblivion.self_improvement import SelfImprovementEngine
from oblivion.storage import ConversationStore


def test_review_runs_after_one_new_user_message(tmp_path, monkeypatch):
    from oblivion.mod_health import ModHealth
    monkeypatch.setattr(ModHealth, "pending_failures", lambda self: [])
    store = ConversationStore(tmp_path / "chat.db")
    core = OblivionCore(tmp_path / "chat.db")
    conversation = store.create_conversation("Review")
    engine = SelfImprovementEngine(project_root=tmp_path, state_path=tmp_path / "review.json")

    store.add_message(conversation, "user", "A new message")
    assert engine.should_run(store)

    engine._save({"last_review_user_count": 1})
    assert not engine.should_run(store)

    store.add_message(conversation, "user", "Another new message")
    assert engine.should_run(store)


def test_legacy_time_cooldowns_do_not_block_reviews(tmp_path, monkeypatch):
    from oblivion.mod_health import ModHealth
    monkeypatch.setattr(ModHealth, "pending_failures", lambda self: [])
    store = ConversationStore(tmp_path / "chat.db")
    core = OblivionCore(tmp_path / "chat.db")
    conversation = store.create_conversation("Review")
    store.add_message(conversation, "user", "New evidence")
    engine = SelfImprovementEngine(project_root=tmp_path, state_path=tmp_path / "review.json")
    engine._save({
        "last_review_at": "2099-01-01T00:00:00+00:00",
        "last_change_at": "2099-01-01T00:00:00+00:00",
        "last_review_user_count": 0,
    })
    assert engine.should_run(store)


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

    candidate["confidence"] = 0.70
    assert engine._validate(candidate, files, [], [])["status"] == "candidate"
    candidate["confidence"] = 0.69
    assert engine._validate(candidate, files, [], [])["status"] == "rejected"
    candidate["confidence"] = 0.95
    candidate["evidence"][0]["source"] = "invented.py"
    assert engine._validate(candidate, files, [], [])["status"] == "rejected"

    candidate["evidence"][0]["source"] = "src/oblivion/app.py"
    candidate["confidence"] = float("nan")
    assert engine._validate(candidate, files, [], [])["status"] == "rejected"


def test_no_change_is_a_valid_review_result(tmp_path):
    engine = SelfImprovementEngine(project_root=tmp_path, state_path=tmp_path / "review.json")
    assert engine._validate({"decision": "no_change"}, [], [], []) == {"status": "no_change"}
    assert engine._parse('{"decision":"no_change"}') == {"decision": "no_change"}
