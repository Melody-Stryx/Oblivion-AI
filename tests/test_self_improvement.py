import json
from oblivion.core import OblivionCore
from oblivion.self_improvement import SelfImprovementEngine
from oblivion.storage import ConversationStore
from oblivion.self_knowledge import CodeStudyEngine


def _mark_curiosity_not_due(engine):
    from datetime import datetime, timezone
    curiosity_path = engine.path.with_name("curiosity.json")
    curiosity_path.write_text(
        json.dumps({"queue": [], "last_discovery_at": datetime.now(timezone.utc).isoformat()}),
        encoding="utf-8",
    )


def test_review_runs_after_one_new_user_message(tmp_path, monkeypatch):
    from oblivion.mod_health import ModHealth
    monkeypatch.setattr(ModHealth, "pending_failures", lambda self: [])
    store = ConversationStore(tmp_path / "chat.db")
    core = OblivionCore(tmp_path / "chat.db")
    conversation = store.create_conversation("Review")
    engine = SelfImprovementEngine(project_root=tmp_path, state_path=tmp_path / "review.json")

    store.add_message(conversation, "user", "A new message")
    assert engine.should_run(store)

    from datetime import datetime, timezone

    recent = datetime.now(timezone.utc).isoformat()
    engine._save({
        "last_review_user_count": 1,
        "last_self_evaluation_attempt_at": recent,
        "last_opinion_review_attempt_at": recent,
    })
    _mark_curiosity_not_due(engine)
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
        "research_query": "Qt worker thread cancellation semantics",
    }
    validated = engine._validate(candidate, files, [], [])
    assert validated["status"] == "candidate"
    assert validated["research_query"] == "Qt worker thread cancellation semantics"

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



def test_idle_review_studies_unseen_source_without_new_chat(tmp_path, monkeypatch):
    from oblivion.mod_health import ModHealth

    monkeypatch.setattr(ModHealth, "pending_failures", lambda self: [])
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    source_dir = tmp_path / "src" / "oblivion"
    source_dir.mkdir(parents=True)
    (source_dir / "sample.py").write_text(
        "def start():\n    return True\n", encoding="utf-8"
    )
    store = ConversationStore(tmp_path / "chat.db")
    core = OblivionCore(tmp_path / "chat.db")
    engine = SelfImprovementEngine(
        project_root=tmp_path, state_path=tmp_path / "review.json"
    )

    class Model:
        loaded = True
        calls = 0

        def complete(self, messages, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return (
                    '{"summary":"Starts the sample subsystem.",'
                    '"responsibilities":["Provides a start operation."],'
                    '"key_symbols":[{"name":"start","purpose":"Returns startup status."}],'
                    '"data_flows":["start returns a boolean."],"invariants":[],'
                    '"dependencies":[],"failure_modes":[],"unknowns":[]}'
                )
            return (
                '{"overall_assessment":"The sample architecture has been evaluated.",'
                '"confidence":0.8,"connections":[{"name":"Sample startup",'
                '"status":"connected","source_path":"src/oblivion/sample.py",'
                '"symbol":"start","evidence":"start","missing_link":""}],"gaps":[]}'
            )

    assert engine.should_run(store)
    result = engine.run_cycle(model=Model(), core=core, store=store)

    assert result["status"] == "no_change"
    assert result["code_study"]["path"] == "src/oblivion/sample.py"
    assert result["self_evaluation"]["assessment_scope"] == "current"
    assert result["self_evaluation"]["source_study_freshness"] == "current"
    assert not CodeStudyEngine(tmp_path).has_pending()


def test_time_based_reviews_are_independent_of_learning_count(tmp_path, monkeypatch):
    from oblivion.mod_health import ModHealth

    monkeypatch.setattr(ModHealth, "pending_failures", lambda self: [])
    store = ConversationStore(tmp_path / "chat.db")
    core = OblivionCore(tmp_path / "chat.db")
    engine = SelfImprovementEngine(
        project_root=tmp_path, state_path=tmp_path / "review.json"
    )
    from datetime import datetime, timedelta, timezone

    recent = datetime.now(timezone.utc).isoformat()
    engine._save({
        "last_review_user_count": 0,
        "last_self_evaluation_attempt_at": recent,
        "last_opinion_review_attempt_at": recent,
    })
    _mark_curiosity_not_due(engine)
    assert not engine.should_run(store, core=core)

    for index in range(6):
        core.add_observation(f"A reviewed Python project state {index}.", confidence=0.9)
    assert not engine.should_run(store, core=core)

    overdue = (datetime.now(timezone.utc) - timedelta(hours=25)).isoformat()
    engine._save({
        "last_review_user_count": 0,
        "last_self_evaluation_attempt_at": overdue,
        "last_opinion_review_attempt_at": recent,
    })
    assert engine.should_run(store, core=core)


def test_self_evaluation_is_source_grounded_and_persisted(tmp_path):
    core = OblivionCore(tmp_path / "oblivion.db")
    engine = SelfImprovementEngine(
        project_root=tmp_path, state_path=tmp_path / "review.json"
    )

    class Architecture:
        def context(self):
            return "Architecture map."

    class Study:
        def _load(self):
            return {"modules": {"src/oblivion/core.py": {"status": "studied"}}}

        def context(self, limit=24):
            return "Source-hash-bound code notes."

    class Model:
        calls = 0

        def complete(self, messages, **kwargs):
            self.calls += 1
            return (
                '{"overall_assessment":"The main evidence loop is connected.",'
                '"confidence":0.86,'
                '"connections":[{"name":"Screen context retrieval","status":"connected",'
                '"source_path":"src/oblivion/core.py","symbol":"screen_observation_context",'
                '"evidence":"Retrieves relevant accepted screen observations.",'
                '"missing_link":""}],'
                '"gaps":[{"title":"Test runtime retrieval end to end",'
                '"impact":"A connected method does not prove runtime quality.",'
                '"priority":"medium","source_path":"src/oblivion/core.py",'
                '"symbol":"screen_observation_context",'
                '"evidence":"Retrieves relevant accepted screen observations.",'
                '"proposed_action":"Add an integration test.", "confidence":0.82}]}'
            )

    model = Model()
    report = engine._self_evaluate(
        model=model,
        core=core,
        architecture=Architecture(),
        study_engine=Study(),
        files=[{
            "path": "src/oblivion/core.py",
            "summary": "Retrieves relevant accepted screen observations.",
            "symbols": ["screen_observation_context"],
        }],
        code_study={"status": "up_to_date"},
    )
    assert report["confidence"] == 0.86
    assert len(report["connections"]) == 1
    assert len(report["gaps"]) == 1
    assert core.recent_experiences()[0]["kind"] == "self_evaluation"
    assert core.latest_self_evaluation()["confidence"] == 0.86
    assert "latest_self_evaluation" in core.system_context()
    assert engine._self_evaluate(
        model=model,
        core=core,
        architecture=Architecture(),
        study_engine=Study(),
        files=[{
            "path": "src/oblivion/core.py",
            "summary": "Retrieves relevant accepted screen observations.",
            "symbols": ["screen_observation_context"],
        }],
        code_study={"status": "up_to_date"},
    ) is None
    assert model.calls == 1


def test_self_review_can_validate_exact_experience_evidence(tmp_path):
    engine = SelfImprovementEngine(project_root=tmp_path, state_path=tmp_path / "review.json")
    experience = {
        "id": "experience-1",
        "summary": "Learning failure recorded.",
        "details": "semantic indexing failed with RuntimeError",
    }
    candidate = {
        "decision": "improve",
        "confidence": 0.8,
        "finding": "Semantic indexing errors are recorded but not retried.",
        "request": "Add a bounded retry.",
        "verification": "Add a regression test.",
        "evidence": [{
            "source": "experience:experience-1",
            "observation": "semantic indexing failed with RuntimeError",
        }],
    }
    assert engine._validate(candidate, [], [], [], experiences=[experience])["status"] == "candidate"


def test_interrupted_self_evaluation_remains_pending(tmp_path):
    import pytest
    from oblivion.inference import InferenceInterruptedError
    from oblivion.mod_health import ModHealth

    core = OblivionCore(tmp_path / "oblivion.db")
    engine = SelfImprovementEngine(
        project_root=tmp_path, state_path=tmp_path / "review.json"
    )

    class Architecture:
        def context(self):
            return "Architecture."

    class Study:
        def _load(self):
            return {"modules": {}}

        def context(self, limit=24):
            return "Code notes."

    class Model:
        def complete(self, messages, **kwargs):
            raise InferenceInterruptedError()

    with pytest.raises(InferenceInterruptedError):
        engine._self_evaluate(
            model=Model(), core=core, architecture=Architecture(),
            study_engine=Study(),
            files=[{
                "path": "src/oblivion/core.py",
                "summary": "Core persistence.",
                "symbols": ["system_context"],
            }],
            code_study={"status": "up_to_date"},
        )
    assert engine._state()["last_self_evaluation_attempt_learning_count"] == -1
    assert engine.should_run(ConversationStore(tmp_path / "oblivion.db"), core=core)


def test_opinion_reflection_persists_only_source_grounded_independent_positions(tmp_path):
    core = OblivionCore(tmp_path / "oblivion.db")
    engine = SelfImprovementEngine(
        project_root=tmp_path, state_path=tmp_path / "review.json"
    )
    core.record_experience(
        kind="screen_observation",
        summary="A music discussion compared two arrangements.",
        details="The original foregrounded vocal phrasing while the cover changed the arrangement.",
        source="conversation_observation", confidence=0.9,
    )
    observed = next(
        item for item in core.learning_experiences(limit=20)
        if item["summary"] == "A music discussion compared two arrangements."
    )
    source_id = f"experience:{observed['id']}"

    class Model:
        calls = 0

        def complete(self, messages, **kwargs):
            self.calls += 1
            return json.dumps({"opinions": [{
                "action": "new",
                "topic": "Cover versions",
                "position": "A cover earns its place through a meaningful interpretation, not change for its own sake.",
                "reasoning": "A distinct arrangement can offer a different musical reading, but novelty alone is insufficient.",
                "confidence": 0.74,
                "evidence": [{
                    "source": source_id,
                    "excerpt": "A music discussion compared two arrangements.",
                }],
            }]})

    model = Model()
    result = engine._develop_opinions(model=model, core=core)
    assert result == {"status": "completed", "updated": 1}
    opinion = core.get_state("personhood")["opinions"][0]
    assert opinion["topic"] == "Cover versions"
    assert opinion["status"] == "tentative"
    assert source_id in opinion["evidence"][0]
    assert engine._develop_opinions(model=model, core=core)["status"] == "not_due"
    assert model.calls == 1


def test_opinion_reflection_rejects_unverifiable_evidence(tmp_path):
    core = OblivionCore(tmp_path / "oblivion.db")
    engine = SelfImprovementEngine(
        project_root=tmp_path, state_path=tmp_path / "review.json"
    )
    for index in range(6):
        core.record_experience(
            kind="screen_observation", summary=f"Observed state {index}.",
            details="A real observation.", source="test", confidence=0.8,
        )

    class Model:
        def complete(self, messages, **kwargs):
            return json.dumps({"opinions": [{
                "action": "new", "topic": "Unsupported claim",
                "position": "This is an unsupported opinion.",
                "reasoning": "The model invented evidence.", "confidence": 0.99,
                "evidence": [{"source": "experience:invented", "excerpt": "fabricated"}],
            }]})

    result = engine._develop_opinions(model=Model(), core=core)
    assert result["updated"] == 0
    assert core.get_state("personhood")["opinions"] == []


def test_provisional_self_evaluation_rechecks_when_source_study_becomes_current(tmp_path):
    core = OblivionCore(tmp_path / "oblivion.db")
    engine = SelfImprovementEngine(
        project_root=tmp_path, state_path=tmp_path / "review.json"
    )

    class Architecture:
        def context(self):
            return "Architecture map."

    class Study:
        pending = True

        def has_pending(self):
            return self.pending

        def _load(self):
            return {"modules": {}}

        def context(self, limit=24):
            return "Source notes."

    class Model:
        calls = 0

        def complete(self, messages, **kwargs):
            self.calls += 1
            return (
                '{"overall_assessment":"Current structural assessment.",'
                '"confidence":0.8,"connections":[{"name":"Core path",'
                '"status":"connected","source_path":"src/oblivion/core.py",'
                '"symbol":"system_context","evidence":"Builds system context.",'
                '"missing_link":""}],"gaps":[]}'
            )

    study = Study()
    model = Model()
    files = [{
        "path": "src/oblivion/core.py",
        "summary": "Builds system context.",
        "symbols": ["system_context"],
    }]
    first = engine._self_evaluate(
        model=model, core=core, architecture=Architecture(),
        study_engine=study, files=files, code_study={"status": "pending"},
    )
    assert first["assessment_scope"] == "provisional"
    assert first["source_study_freshness"] == "incomplete"
    assert engine._state()["last_self_evaluation_provisional"] is True

    study.pending = False
    second = engine._self_evaluate(
        model=model, core=core, architecture=Architecture(),
        study_engine=study, files=files, code_study={"status": "up_to_date"},
    )
    assert second["assessment_scope"] == "current"
    assert second["source_study_freshness"] == "current"
    assert engine._state()["last_self_evaluation_provisional"] is False
    assert model.calls == 2


def test_studied_source_chunk_does_not_skip_architecture_evaluation(tmp_path, monkeypatch):
    from oblivion.mod_health import ModHealth
    from oblivion.learning import MemoryLearner

    monkeypatch.setattr(ModHealth, "pending_failures", lambda self: [])
    monkeypatch.setattr(MemoryLearner, "consolidate_if_due", lambda *args, **kwargs: 0)
    store = ConversationStore(tmp_path / "chat.db")
    core = OblivionCore(tmp_path / "chat.db")
    conversation = store.create_conversation("Review")
    store.add_message(conversation, "user", "Trigger an idle review.")
    engine = SelfImprovementEngine(
        project_root=tmp_path, state_path=tmp_path / "review.json"
    )
    engine._save({
        "last_self_evaluation_attempt_at": "2000-01-01T00:00:00+00:00",
        "last_opinion_review_attempt_at": "2099-01-01T00:00:00+00:00",
        "last_review_user_count": 0,
    })

    class Architecture:
        def __init__(self, root):
            pass

        def refresh(self):
            pass

        def context(self):
            return "Architecture."

    class Study:
        def __init__(self, root):
            pass

        def study_next(self, model):
            return {"status": "studied", "path": "src/oblivion/sample.py"}

        def has_pending(self):
            return True

        def context(self, limit=18):
            return "Partial source notes."

    class Editor:
        def __init__(self, root):
            pass

        def _project_inventory(self):
            return [{
                "path": "src/oblivion/core.py",
                "summary": "Builds system context.",
                "symbols": ["system_context"],
            }]

    class Model:
        loaded = True

        def complete(self, messages, **kwargs):
            return (
                '{"overall_assessment":"Provisional assessment.",'
                '"confidence":0.8,"connections":[{"name":"Core path",'
                '"status":"connected","source_path":"src/oblivion/core.py",'
                '"symbol":"system_context","evidence":"Builds system context.",'
                '"missing_link":""}],"gaps":[]}'
            )

    monkeypatch.setattr("oblivion.self_improvement.ArchitectureMap", Architecture)
    monkeypatch.setattr("oblivion.self_improvement.CodeStudyEngine", Study)
    monkeypatch.setattr("oblivion.self_improvement.CodeModEngine", Editor)
    monkeypatch.setattr(engine, "_develop_opinions", lambda **kwargs: {"status": "not_due"})
    result = engine.run_cycle(model=Model(), core=core, store=store)

    assert result["self_evaluation"]["assessment_scope"] == "provisional"
    assert result["code_study"]["status"] == "studied"

def test_autonomous_review_receives_bounded_active_goals(tmp_path):
    core = OblivionCore(tmp_path / "oblivion.db")
    goal_id = core.add_goal(
        "Improve independent judgement",
        "Develop better evidence-based decisions without relying on fixed scripts.",
    )
    engine = SelfImprovementEngine(project_root=tmp_path, state_path=tmp_path / "review.json")

    goals = engine._active_goal_context(core)

    assert goals == [{
        "id": goal_id,
        "title": "Improve independent judgement",
        "description": "Develop better evidence-based decisions without relying on fixed scripts.",
        "created_at": goals[0]["created_at"],
        "updated_at": goals[0]["updated_at"],
    }]
    core.update_goal(goal_id, status="paused")
    assert engine._active_goal_context(core) == []

def test_curiosity_queue_discovers_and_deduplicates_questions(tmp_path):
    from oblivion.self_improvement import CuriosityEngine

    core = OblivionCore(tmp_path / "curiosity.db")
    engine = CuriosityEngine(state_path=tmp_path / "curiosity.json")

    class Model:
        def complete(self, messages, **kwargs):
            return json.dumps({"investigations": [
                {"question": "How does adaptive scheduling improve local AI responsiveness?",
                 "reason": "It may improve resource-aware background work.",
                 "expected_learning": "Understand scheduling strategies and trade-offs."},
                {"question": "How does adaptive scheduling improve local AI responsiveness?",
                 "reason": "Duplicate.", "expected_learning": "Duplicate."},
                {"question": "What is the user's private address?",
                 "reason": "Not appropriate.", "expected_learning": "Private data."},
            ]})

    state = engine._load()
    assert engine._discover(model=Model(), core=core, state=state) == 1
    saved = engine._load()
    assert len(saved["queue"]) == 1
    assert saved["queue"][0]["status"] == "queued"
    assert saved["queue"][0]["question"].startswith("How does adaptive scheduling")


def test_curiosity_parser_rejects_invalid_payload(tmp_path):
    import pytest
    from oblivion.self_improvement import CuriosityEngine

    with pytest.raises(ValueError):
        CuriosityEngine(state_path=tmp_path / "curiosity.json")._parse('{"questions":[]}')


def test_autonomous_research_becomes_grounded_inner_reflection(tmp_path):
    from oblivion.self_improvement import CuriosityEngine

    core = OblivionCore(tmp_path / "curiosity.db")
    engine = CuriosityEngine(state_path=tmp_path / "curiosity.json")
    answer = (
        "Event-driven systems react to state changes instead of polling continuously. "
        "This can reduce idle work while preserving prompt responses to meaningful events."
    )
    pending = {
        "question": "How can event-driven scheduling reduce idle inference work?",
        "reason": "Understand a more efficient autonomous runtime.",
        "expected_learning": "Clarify the trade-off between polling and event-driven execution.",
        "summary": answer,
        "research_id": "research-123",
    }

    class Model:
        def complete(self, messages, **kwargs):
            assert "independently chose" in messages[1]["content"]
            return json.dumps({
                "thought": "Event-driven scheduling is a better fit for an idle-aware runtime.",
                "reasoning": "The finding connects lower idle overhead with responding to meaningful state changes.",
                "question": "Which runtime events deserve immediate attention?",
                "interest": "Event-driven cognitive architectures",
                "evidence_excerpt": "Event-driven systems react to state changes instead of polling continuously.",
                "confidence": 0.82,
            })

    result = engine._reflect_on_result(model=Model(), core=core, pending=pending)
    assert result["status"] == "recorded"
    context = core.inner_life_context()
    assert "Event-driven scheduling is a better fit" in context
    assert "Which runtime events deserve immediate attention?" in context
    assert "Event-driven systems react to state changes" in context


def test_autonomous_research_reflection_rejects_ungrounded_evidence(tmp_path):
    from oblivion.self_improvement import CuriosityEngine

    core = OblivionCore(tmp_path / "curiosity.db")
    engine = CuriosityEngine(state_path=tmp_path / "curiosity.json")
    pending = {
        "question": "How can event-driven scheduling reduce idle inference work?",
        "summary": "Event-driven systems react to state changes.",
        "research_id": "research-456",
    }

    class Model:
        def complete(self, messages, **kwargs):
            return json.dumps({
                "thought": "A conclusion that is not supported by this source.",
                "reasoning": "The model attempted to cite a fabricated passage.",
                "evidence_excerpt": "This exact sentence does not appear in the findings.",
                "confidence": 0.9,
            })

    result = engine._reflect_on_result(model=Model(), core=core, pending=pending)
    assert result["status"] == "rejected"
    assert core.inner_life_context() == ""



def test_developed_self_model_requires_exact_evidence_and_independent_sources(tmp_path):
    core = OblivionCore(tmp_path / "oblivion.db")
    engine = SelfImprovementEngine(
        project_root=tmp_path, state_path=tmp_path / "review.json"
    )
    first = core.record_experience(
        "screen_observation", "I inspected the runtime supervisor.",
        details="The supervisor records process lifecycle events.",
        source="test:runtime", confidence=0.95,
    )
    second = core.record_experience(
        "screen_observation", "I verified the scheduler behaviour.",
        details="The scheduler defers background inference under pressure.",
        source="test:scheduler", confidence=0.95,
    )

    class Model:
        def complete(self, messages, **kwargs):
            return json.dumps({
                "strengths": [{
                    "claim": "I can connect runtime events to scheduler behaviour.",
                    "rationale": "Two distinct inspected records support this demonstrated ability.",
                    "confidence": 0.84,
                    "evidence": [
                        {"source": f"experience:{first}", "excerpt": "The supervisor records process lifecycle events."},
                        {"source": f"experience:{second}", "excerpt": "The scheduler defers background inference under pressure."},
                    ],
                }],
                "reasoning_patterns": [{
                    "claim": "I check operational consequences before accepting a change.",
                    "rationale": "This pattern appears in two independent recorded observations.",
                    "confidence": 0.82,
                    "evidence": [
                        {"source": f"experience:{first}", "excerpt": "The supervisor records process lifecycle events."},
                        {"source": f"experience:{second}", "excerpt": "The scheduler defers background inference under pressure."},
                    ],
                }],
                "interests": [{
                    "claim": "I want to understand how runtime supervision can recover after interruption.",
                    "rationale": "The recorded supervisor work raises this concrete question.",
                    "confidence": 0.68,
                    "evidence": [
                        {"source": f"experience:{first}", "excerpt": "The supervisor records process lifecycle events."},
                    ],
                }],
                "open_questions": [], "limitations": [], "growth_areas": [],
            })

    result = engine._develop_self_model(model=Model(), core=core)
    snapshot = core.get_state("developed_self_model")

    assert result == {"status": "completed", "accepted": 3, "version": 1}
    assert snapshot["version"] == 1
    assert snapshot["categories"]["strengths"][0]["evidence_source_count"] == 2
    assert snapshot["categories"]["interests"][0]["status"] == "provisional"
    assert "subjective experience" in " ".join(snapshot["known_unknowns"])
    assert core.recent_experiences(limit=1)[0]["kind"] == "self_model_revision"


def test_developed_self_model_rejects_fabricated_and_single_source_stable_claims(tmp_path):
    core = OblivionCore(tmp_path / "oblivion.db")
    engine = SelfImprovementEngine(
        project_root=tmp_path, state_path=tmp_path / "review.json"
    )
    experience_id = core.record_experience(
        "screen_observation", "A single observed event.",
        details="One source only.", source="test:single", confidence=0.9,
    )
    core.record_experience(
        "screen_observation", "A separate unrelated event.",
        details="This second record does not support the proposed claims.",
        source="test:unrelated", confidence=0.9,
    )

    class Model:
        def complete(self, messages, **kwargs):
            return json.dumps({
                "strengths": [{
                    "claim": "Unsupported stable strength.",
                    "rationale": "This should not pass with one source.",
                    "confidence": 0.95,
                    "evidence": [{
                        "source": f"experience:{experience_id}",
                        "excerpt": "One source only.",
                    }],
                }],
                "interests": [{
                    "claim": "Fabricated interest.",
                    "rationale": "The excerpt is not present in the evidence.",
                    "confidence": 0.9,
                    "evidence": [{
                        "source": f"experience:{experience_id}",
                        "excerpt": "I have always loved inventing things.",
                    }],
                }],
            })

    result = engine._develop_self_model(model=Model(), core=core)

    assert result == {"status": "no_grounded_updates", "accepted": 0}
    import pytest
    with pytest.raises(KeyError):
        core.get_state("developed_self_model")
    assert not any(
        item["kind"] == "self_model_revision"
        for item in core.recent_experiences(limit=10)
    )
