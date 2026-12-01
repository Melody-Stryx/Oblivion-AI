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
    assert "Constrained local generation and syntax validation of reversible UI code mods" in capabilities
    assert "Automatic source-grounded memory extraction using the active local model" in capabilities
    assert "Evidence-grounded reflection on explicit user feedback about prior responses" in capabilities
    assert "Human-reviewed baseline, observation, and evidence-backed evaluation of self-development experiments" in capabilities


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



def test_self_development_proposal_requires_real_reflection_and_persists(tmp_path):
    path = tmp_path / "oblivion.db"
    store = ConversationStore(path)
    core = OblivionCore(path)
    conversation_id = store.create_conversation("Development proposal")
    assistant_id = store.add_message(conversation_id, "assistant", "An answer.")
    user_id = store.add_message(conversation_id, "user", "That was incorrect.")
    reflection_id = core.record_reflection(
        outcome="correction",
        lesson="Verify the cited source before making the claim.",
        feedback_quote="That was incorrect.",
        conversation_id=conversation_id,
        user_message_id=user_id,
        assistant_message_id=assistant_id,
    )
    assert reflection_id
    proposal_id = core.record_development_proposal(
        source_reflection_id=reflection_id,
        title="Verify source claims",
        rationale="A user correction exposed an unsupported claim.",
        experiment="For the next five factual answers, require a source check.",
        success_criteria="No unsupported source claims in the reviewed sample.",
    )
    assert proposal_id
    assert core.record_development_proposal(
        source_reflection_id=reflection_id,
        title="Duplicate",
        rationale="Duplicate proposal",
        experiment="Repeat",
        success_criteria="Same",
    ) is None
    reopened = OblivionCore(path)
    proposal = reopened.development_proposals()[0]
    assert proposal["id"] == proposal_id
    assert proposal["status"] == "proposed"
    assert "Verify source claims" in reopened.system_context()
    assert reopened.update_development_proposal(proposal_id, "accepted")
    assert reopened.development_proposals()[0]["status"] == "accepted"
    assert not reopened.update_development_proposal(proposal_id, "self_modified")
    assert not reopened.update_development_proposal(proposal_id, "verified")



def test_development_experiment_requires_implementation_and_records_evidence(tmp_path):
    path = tmp_path / "oblivion.db"
    store = ConversationStore(path)
    core = OblivionCore(path)
    conversation_id = store.create_conversation("Experiment")
    assistant_id = store.add_message(conversation_id, "assistant", "An answer.")
    user_id = store.add_message(conversation_id, "user", "That was incorrect.")
    reflection_id = core.record_reflection(
        outcome="correction", lesson="Verify source claims.",
        feedback_quote="That was incorrect.", conversation_id=conversation_id,
        user_message_id=user_id, assistant_message_id=assistant_id,
    )
    proposal_id = core.record_development_proposal(
        source_reflection_id=reflection_id, title="Verify source claims",
        rationale="A correction exposed an unsupported claim.",
        experiment="Check five factual answers against primary sources.",
        success_criteria="All five claims are supported by the cited sources.",
    )

    assert core.start_development_experiment(proposal_id, "Baseline: no source-check step.") is None
    assert core.update_development_proposal(proposal_id, "accepted")
    assert core.update_development_proposal(proposal_id, "implemented")
    experiment_id = core.start_development_experiment(
        proposal_id, "Baseline: 2 of 5 claims had primary-source support."
    )
    assert experiment_id
    assert core.start_development_experiment(proposal_id, "Duplicate run") is None
    assert core.record_experiment_observation(experiment_id, "Answer 1: source supports claim.")
    assert not core.record_experiment_observation(experiment_id, "   ")
    assert core.evaluate_development_experiment(
        experiment_id, outcome="success",
        evaluation="All five sampled claims were supported.",
        evidence="Reviewed five answer/source pairs; 5/5 matched.",
    )
    assert not core.record_experiment_observation(experiment_id, "Too late.")
    experiment = core.development_experiments(proposal_id)[0]
    assert experiment["status"] == "evaluated"
    assert experiment["outcome"] == "success"
    assert len(experiment["observations"]) == 1
    assert core.development_proposals()[0]["status"] == "verified"
    assert not core.evaluate_development_experiment(
        experiment_id, outcome="success", evaluation="Again", evidence="Again"
    )


def test_failed_development_experiment_marks_proposal_reverted(tmp_path):
    path = tmp_path / "oblivion.db"
    store = ConversationStore(path)
    core = OblivionCore(path)
    conversation_id = store.create_conversation("Failed experiment")
    assistant_id = store.add_message(conversation_id, "assistant", "An answer.")
    user_id = store.add_message(conversation_id, "user", "That was incorrect.")
    reflection_id = core.record_reflection(
        outcome="correction", lesson="Check facts.",
        feedback_quote="That was incorrect.", conversation_id=conversation_id,
        user_message_id=user_id, assistant_message_id=assistant_id,
    )
    proposal_id = core.record_development_proposal(
        source_reflection_id=reflection_id, title="Check facts",
        rationale="A correction exposed a factual error.", experiment="Test it.",
        success_criteria="No errors in sample.",
    )
    core.update_development_proposal(proposal_id, "accepted")
    core.update_development_proposal(proposal_id, "implemented")
    experiment_id = core.start_development_experiment(proposal_id, "Initial error rate: 20%.")
    assert experiment_id
    assert core.evaluate_development_experiment(
        experiment_id, outcome="failure",
        evaluation="The change did not improve accuracy.",
        evidence="The follow-up sample still contained two unsupported claims.",
    )
    assert core.development_proposals()[0]["status"] == "reverted"
