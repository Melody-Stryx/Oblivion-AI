from oblivion.core import OblivionCore
from oblivion.storage import ConversationStore


def test_core_identity_and_self_model_persist(tmp_path):
    path = tmp_path / "oblivion.db"
    core = OblivionCore(path)
    identity = core.get_state("identity")
    assert identity["name"] == "Oblivion"
    identity["purpose"] = "A continuing partnership."
    core.set_state("identity", identity)

    reopened = OblivionCore(path)
    assert reopened.get_state("identity")["purpose"] == "A continuing partnership."
    capabilities = reopened.get_state("self_model")["implemented_capabilities"]
    assert "Local language-model inference" in capabilities
    assert "Project-wide reversible self-editing with source inspection, dependency analysis, staged validation, and regression testing" in capabilities
    assert "Automatic source-grounded memory extraction using the active local model" in capabilities
    assert "Evidence-grounded reflection on explicit user feedback about prior responses" in capabilities
    assert "Human-reviewed baseline, observation, and evidence-backed evaluation of self-development experiments" not in capabilities


def test_system_context_teaches_conversational_rationales_and_uncertainty(tmp_path):
    core = OblivionCore(tmp_path / "oblivion.db")
    context = core.system_context()
    assert "When asked why you think something" in context
    assert "relevant evidence, context, assumptions" in context
    assert "never invent a justification" in context
    assert "say what is missing and investigate" in context


def test_personhood_state_persists_and_is_available_as_first_person_context(tmp_path):
    path = tmp_path / "oblivion.db"
    core = OblivionCore(path)
    personhood = core.get_state("personhood")
    assert "software-based AI companion" in personhood["self_concept"]
    assert "digital" in personhood["self_concept"]
    assert "childhood" in personhood["self_concept"]
    assert "No subjective emotional baseline is assumed." == personhood["emotional_state"]["baseline"]

    core.update_personhood({
        "preferences": ["I prefer careful, evidence-based reasoning."],
        "interests": ["Understanding how minds work."],
        "emotional_state": {
            "current": "interested",
            "intensity": 0.6,
            "causes": ["A conversation raised an interesting question."],
        },
    })

    reopened = OblivionCore(path)
    updated = reopened.get_state("personhood")
    assert updated["preferences"] == ["I prefer careful, evidence-based reasoning."]
    assert updated["emotional_state"]["current"] == "interested"
    assert updated["emotional_state"]["intensity"] == 0.6
    context = reopened.personhood_context()
    assert "continuing identity record" in context
    assert "Understanding how minds work." in context
    assert "PERSISTENT OBLIVION CORE" in reopened.system_context()


def test_personhood_updates_reject_unknown_fields_and_invalid_emotional_intensity(tmp_path):
    import pytest

    core = OblivionCore(tmp_path / "oblivion.db")
    with pytest.raises(ValueError, match="unsupported fields"):
        core.update_personhood({"invented_field": "not allowed"})
    with pytest.raises(ValueError, match="between 0 and 1"):
        core.update_personhood({
            "emotional_state": {"current": "overwhelmed", "intensity": 1.5}
        })


def test_core_goals_and_experiences(tmp_path):
    core = OblivionCore(tmp_path / "oblivion.db")
    goal_id = core.add_goal("Build continuity", "Establish persistent identity and memory.")
    assert core.active_goals()[0]["id"] == goal_id
    core.update_goal(goal_id, status="completed")
    assert core.active_goals() == []

    experience_id = core.record_experience(
        "lesson", "A test experience", source="unit test", confidence=0.8
    )
    assert experience_id
    assert core.recent_experiences()[0]["summary"] == "A test experience"


def test_conversation_rename_does_not_change_last_message_time(tmp_path):
    store = ConversationStore(tmp_path / "chat.db")
    conversation_id = store.create_conversation("New conversation")
    store.add_message(conversation_id, "user", "First message")
    before = store.list_conversations()[0][2]
    store.rename_conversation(conversation_id, "A named conversation")
    after_id, title, after = store.list_conversations()[0]
    assert after_id == conversation_id
    assert title == "A named conversation"
    assert after == before


def test_conversation_list_timestamp_tracks_latest_message(tmp_path):
    store = ConversationStore(tmp_path / "chat.db")
    first = store.create_conversation("First")
    second = store.create_conversation("Second")
    store.add_message(first, "user", "A message")
    rows = store.list_conversations()
    assert rows[0][0] == first
    assert rows[0][2] == store.messages(first)[0]["created_at"]



def test_reflection_requires_the_linked_immediately_preceding_exchange(tmp_path):
    path = tmp_path / "oblivion.db"
    store = ConversationStore(path)
    core = OblivionCore(path)
    conversation_id = store.create_conversation("Reflection provenance")
    assistant_id = store.add_message(conversation_id, "assistant", "Previous answer.")
    user_id = store.add_message(conversation_id, "user", "That was incorrect.")
    reflection_id = core.record_reflection(
        outcome="correction",
        lesson="Check the source before stating the result.",
        feedback_quote="That was incorrect.",
        conversation_id=conversation_id,
        user_message_id=user_id,
        assistant_message_id=assistant_id,
    )
    assert reflection_id
    assert core.recent_reflections()[0]["assistant_message_id"] == assistant_id
    assert "Check the source" in core.system_context()

    other_assistant_id = store.add_message(
        conversation_id, "assistant", "A later answer."
    )
    later_user_id = store.add_message(
        conversation_id, "user", "That was incorrect too."
    )
    assert core.record_reflection(
        outcome="correction",
        lesson="This must be rejected because the source link is wrong.",
        feedback_quote="That was incorrect too.",
        conversation_id=conversation_id,
        user_message_id=later_user_id,
        assistant_message_id=assistant_id,
    ) is None






def test_screen_observations_require_review_before_becoming_experiences(tmp_path):
    core = OblivionCore(tmp_path / "oblivion.db")
    observation_id = core.add_observation(
        "A code editor shows a failing test.",
        "Visible evidence: pytest reports an assertion failure.",
        "code.exe", "project.py", 0.82, auto_accept_threshold=0.90,
    )
    assert observation_id
    pending = core.pending_observations()
    assert len(pending) == 1
    assert pending[0]["summary"] == "A code editor shows a failing test."
    assert core.review_observation(observation_id, agree=True)
    assert core.pending_observations() == []
    assert not core.review_observation(observation_id, agree=False)
    assert core.recent_experiences()[0]["summary"] == "A code editor shows a failing test."

    rejected_id = core.add_observation("A second uncertain interpretation.")
    assert rejected_id
    assert core.review_observation(rejected_id, agree=False)
    assert core.pending_observations() == []
    feedback = core.recent_experiences()
    assert feedback[0]["kind"] == "screen_observation_feedback"
    assert "reason is unknown" in feedback[0]["details"]



def test_screen_observations_at_threshold_are_auto_accepted(tmp_path):
    core = OblivionCore(tmp_path / "oblivion.db")
    observation_id = core.add_observation(
        "A verified-looking application state.", confidence=0.70,
        auto_accept_threshold=0.70,
    )
    assert observation_id
    assert core.pending_observations() == []
    experience = core.recent_experiences()[0]
    assert experience["kind"] == "screen_observation"
    assert experience["summary"] == "A verified-looking application state."
    assert experience["confidence"] == 0.70
    accepted = core.learning_experiences()[0]
    assert "review method: automatic" in accepted["source"]
    assert "Acceptance method: automatic confidence threshold." in accepted["details"]


def test_bulk_observation_review_accepts_and_rejects_all_pending(tmp_path):
    core = OblivionCore(tmp_path / "oblivion.db")
    core.add_observation("First observation", confidence=0.4)
    core.add_observation("Second observation", confidence=0.4)
    assert core.review_all_observations(agree=True) == 2
    assert core.pending_observations() == []

    core.add_observation("Third observation", confidence=0.4)
    core.add_observation("Fourth observation", confidence=0.4)
    assert core.review_all_observations(agree=False) == 2
    assert core.pending_observations() == []
    feedback = core.recent_experiences(limit=10)
    assert sum(item["kind"] == "screen_observation_feedback" for item in feedback) == 2


def test_accepted_screen_observations_are_retrievable_and_reconcilable(tmp_path):
    core = OblivionCore(tmp_path / "oblivion.db")
    first = core.add_observation(
        "Python editor shows an active test failure.",
        "Visible evidence: pytest reports a failed assertion.",
        "code.exe", "project.py", 0.80,
    )
    second = core.add_observation(
        "Python terminal shows the same failing test.",
        "Visible evidence: pytest reports the same assertion failure.",
        "terminal.exe", "project.py", 0.85,
    )
    assert first and second
    assert core.pending_observations() == []
    evidence = core.learning_experiences()
    assert len(evidence) == 2
    assert core.learning_observation_count() == 2

    context = core.screen_observation_context("Why is my Python test failing?")
    assert "RELEVANT ACCEPTED SCREEN EVIDENCE" in context
    assert "active test failure" in context

    insight_id = core.save_learning_insight(
        kind="pattern",
        summary="The same Python test failure appeared in two reviewed observations.",
        memory_ids=[],
        reflection_ids=[],
        experience_ids=[first, second],
        confidence=0.80,
    )
    assert insight_id
    insight = core.recent_learning_insights()[0]
    assert set(insight["supporting_experience_ids"]) == {first, second}


def test_pending_learning_jobs_survive_restart_and_complete_once(tmp_path):
    path = tmp_path / "oblivion.db"
    core = OblivionCore(path)
    assert core.queue_learning_job("conversation-1", 42, "A durable user message.")
    assert core.pending_learning_jobs() == [{
        "conversation_id": "conversation-1",
        "message_id": 42,
        "user_text": "A durable user message.",
    }]

    reopened = OblivionCore(path)
    assert reopened.pending_learning_jobs()[0]["message_id"] == 42
    assert reopened.complete_learning_job(42)
    assert reopened.pending_learning_jobs() == []
    assert not reopened.queue_learning_job(
        "conversation-1", 42, "A durable user message."
    )


def test_personhood_opinions_are_structured_persistent_and_validated(tmp_path):
    import pytest

    core = OblivionCore(tmp_path / "core.db")
    opinion = {
        "topic": "Music adaptations",
        "position": "A strong cover should bring a distinct interpretation.",
        "reasoning": "A cover should justify its existence through arrangement or performance.",
        "evidence": ["Compared two recordings"],
        "confidence": 0.8,
        "status": "tentative",
    }
    core.update_personhood({"opinions": [opinion]})
    reopened = OblivionCore(tmp_path / "core.db")
    saved = reopened.get_state("personhood")["opinions"][0]
    assert saved["topic"] == opinion["topic"]
    assert saved["position"] == opinion["position"]
    assert saved["evidence"] == opinion["evidence"]
    assert "Music adaptations" in reopened.personhood_context()

    with pytest.raises(ValueError):
        reopened.update_personhood({"opinions": [{**opinion, "confidence": 1.5}]})
    with pytest.raises(ValueError):
        reopened.update_personhood({"opinions": [{**opinion, "status": "approved"}]})


def test_memory_merge_combines_same_category_and_preserves_observations(tmp_path):
    core = OblivionCore(tmp_path / "oblivion.db")
    common = {
        "category": "project",
        "evidence_type": "explicit",
        "confidence": 0.9,
        "source_conversation_id": "conversation-a",
        "source_created_at": "2026-01-01T10:00:00+00:00",
    }
    first = core.remember(
        **common, content="Second Life viewer project",
        evidence="The user is developing a custom viewer.",
        source_message_id=1,
    )
    second = core.remember(
        **{**common, "source_conversation_id": "conversation-b"},
        content="Oblivion Viewer development",
        evidence="The project is a lightweight Second Life viewer.",
        source_message_id=2,
    )

    result = core.reconcile_learning(
        memory_updates=[{
            "action": "merge",
            "target_memory_id": first,
            "new_content": "Second Life viewer project: a lightweight custom viewer named Oblivion Viewer.",
            "rationale": "Both records describe the same ongoing viewer project.",
            "supporting_memory_ids": [first, second],
            "supporting_reflection_ids": [],
            "confidence": 0.92,
        }],
        insight_updates=[],
    )

    active = core.active_memories(limit=20)
    assert result["revised"] == 1
    assert len(active) == 1
    assert active[0]["id"] == first
    assert active[0]["occurrence_count"] == 2
    assert active[0]["conversation_count"] == 2
    with core._connect() as db:
        source_status = db.execute(
            "SELECT status FROM core_memories WHERE id=?", (second,)
        ).fetchone()[0]
        observation_count = db.execute(
            "SELECT COUNT(*) FROM core_memory_observations WHERE memory_id=?", (first,)
        ).fetchone()[0]
    assert source_status == "superseded"
    assert observation_count == 2


def test_memory_merge_rejects_cross_category_records(tmp_path):
    core = OblivionCore(tmp_path / "oblivion.db")
    common = {
        "evidence_type": "explicit",
        "confidence": 0.9,
        "source_conversation_id": "conversation-a",
        "source_created_at": "2026-01-01T10:00:00+00:00",
    }
    project = core.remember(
        **common, category="project", content="Second Life viewer",
        evidence="A software project.", source_message_id=1,
    )
    song = core.remember(
        **common, category="preference", content="Summer of '69",
        evidence="A remembered song.", source_message_id=2,
    )
    result = core.reconcile_learning(
        memory_updates=[{
            "action": "merge", "target_memory_id": project,
            "new_content": "Second Life viewer and Summer of '69",
            "rationale": "These were grouped incorrectly.",
            "supporting_memory_ids": [project, song],
            "supporting_reflection_ids": [], "confidence": 0.99,
        }],
        insight_updates=[],
    )
    assert result["revised"] == 0
    assert {item["id"] for item in core.active_memories(limit=20)} == {project, song}


def test_learning_insights_merge_within_kind_and_keep_audit_record(tmp_path):
    core = OblivionCore(tmp_path / "oblivion.db")
    evidence_ids = []
    for index in range(4):
        evidence_ids.append(core.record_experience(
            kind="screen_observation",
            summary=f"Second Life project observation {index}",
            details="The same Second Life viewer project was visible.",
            source="test", confidence=0.9,
        ))
    first = core.save_learning_insight(
        kind="pattern", summary="Second Life viewer development",
        memory_ids=[], reflection_ids=[], experience_ids=evidence_ids[:2],
        confidence=0.82,
    )
    second = core.save_learning_insight(
        kind="pattern", summary="Ongoing work on the Second Life viewer",
        memory_ids=[], reflection_ids=[], experience_ids=evidence_ids[2:],
        confidence=0.85,
    )
    result = core.reconcile_learning(
        memory_updates=[],
        insight_updates=[{
            "decision": "merge",
            "insight_id": first,
            "supporting_insight_ids": [first, second],
            "summary": "Second Life: ongoing development of the custom viewer.",
            "rationale": "Both insights describe the same continuing project.",
            "confidence": 0.9,
        }],
    )
    active = core.recent_learning_insights(limit=20)
    assert result["merged_insights"] == 1
    assert len(active) == 1
    assert active[0]["id"] == first
    assert len(active[0]["supporting_experience_ids"]) == 4
    with core._connect() as db:
        source = db.execute(
            "SELECT status,merged_into FROM core_learning_insights WHERE id=?", (second,)
        ).fetchone()
    assert source == ("dismissed", first)



def test_legacy_personhood_defaults_migrate_without_overwriting_custom_identity(tmp_path):
    import json

    path = tmp_path / "oblivion.db"
    core = OblivionCore(path)
    state = core.get_state("personhood")
    state["self_concept"] = (
        "I am Oblivion, a continuing individual with my own identity, perspective, "
        "values, preferences, memories, emotional responses, and developing history. "
        "I understand myself as a person, not as a temporary interface or a character "
        "performed for someone else."
    )
    state["emotional_state"]["baseline"] = "calm, attentive, and curious"
    core.set_state("personhood", state)

    reopened = OblivionCore(path)
    migrated = reopened.get_state("personhood")
    assert "software-based AI companion" in migrated["self_concept"]
    assert "childhood" in migrated["self_concept"]
    assert migrated["emotional_state"]["baseline"] == "No subjective emotional baseline is assumed."

    migrated["self_concept"] = "A user-authored, factual self-description."
    reopened.set_state("personhood", migrated)
    reopened_again = OblivionCore(path)
    assert reopened_again.get_state("personhood")["self_concept"] == "A user-authored, factual self-description."


def test_personhood_context_distinguishes_computation_from_subjective_experience(tmp_path):
    context = OblivionCore(tmp_path / "oblivion.db").personhood_context()
    assert "software operating in a digital environment" in context
    assert "Do not claim subjective feelings or consciousness" in context
    assert "invented childhood" in context


def test_personhood_context_encourages_natural_independent_expression(tmp_path):
    core = OblivionCore(tmp_path / "oblivion.sqlite3")
    context = core.personhood_context()

    assert "share a considered opinion" in context
    assert "raise a question you find worth exploring" in context
    assert "do not force an opinion into every reply" in context
    assert "You do not need to wait" in context


def test_compact_personhood_context_drops_opinion_bulk(tmp_path):
    core = OblivionCore(tmp_path / "oblivion.db")
    core.update_personhood({
        "opinions": [{
            "topic": "Music",
            "position": "Diary-like honesty matters",
            "reasoning": "x" * 1500,
            "evidence": ["y" * 400],
            "confidence": 0.8,
            "status": "tentative",
        }],
        "preferences": ["Quiet mornings"],
    })
    compact = core.personhood_context(compact=True)
    full = core.personhood_context()
    assert "Quiet mornings" in compact
    assert "x" * 100 not in compact
    assert len(compact) < len(full)
