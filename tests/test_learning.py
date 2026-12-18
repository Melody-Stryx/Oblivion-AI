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


def test_invalid_or_malformed_extraction_is_reported():
    import pytest

    with pytest.raises(ValueError, match="no JSON object"):
        _parse_payload("not JSON")
    with pytest.raises(ValueError, match="invalid memories array"):
        _parse_payload('{"memories":"not a list"}')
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



def test_explicit_feedback_records_linked_response_reflection(tmp_path):
    path = tmp_path / "oblivion.db"
    store = ConversationStore(path)
    core = OblivionCore(path)
    conversation_id = store.create_conversation("Build advice")
    assistant_id = store.add_message(
        conversation_id, "assistant", "Use Hero A because its passive extends burns."
    )
    user_text = "That is incorrect. Hero A does not extend burns; Hero B does."
    user_id = store.add_message(conversation_id, "user", user_text)
    model = FakeExtractor(json.dumps({
        "reflection": {
            "outcome": "correction",
            "lesson": "Verify the exact passive effect before recommending a hero.",
            "feedback_quote": "Hero A does not extend burns; Hero B does.",
            "confidence": 0.96,
        }
    }))

    assert MemoryLearner().reflect_on_previous_exchange(
        model=model, core=core, store=store,
        conversation_id=conversation_id, message_id=user_id, user_text=user_text,
    )
    reflection = core.recent_reflections()[0]
    assert reflection["outcome"] == "correction"
    assert reflection["assistant_message_id"] == assistant_id
    assert reflection["user_message_id"] == user_id
    assert reflection["feedback_quote"] == "Hero A does not extend burns; Hero B does."
    assert "Verify the exact passive effect" in reflection["lesson"]
    assert core.recent_experiences()[0]["kind"] == "response_reflection"
    assert not MemoryLearner().reflect_on_previous_exchange(
        model=model, core=core, store=store,
        conversation_id=conversation_id, message_id=user_id, user_text=user_text,
    )


def test_explicit_confirmation_is_recorded_but_ambiguous_thanks_is_not(tmp_path):
    path = tmp_path / "oblivion.db"
    store = ConversationStore(path)
    core = OblivionCore(path)
    conversation_id = store.create_conversation("Confirmation")
    store.add_message(conversation_id, "assistant", "The calculation is 42.")
    confirmed_text = "I checked it independently. 42 is correct."
    confirmed_id = store.add_message(conversation_id, "user", confirmed_text)
    confirmed_model = FakeExtractor(json.dumps({
        "reflection": {
            "outcome": "confirmed",
            "lesson": "The calculation method produced the independently verified result.",
            "feedback_quote": "42 is correct.",
            "confidence": 0.94,
        }
    }))
    assert MemoryLearner().reflect_on_previous_exchange(
        model=confirmed_model, core=core, store=store,
        conversation_id=conversation_id, message_id=confirmed_id,
        user_text=confirmed_text,
    )
    assert core.recent_reflections()[0]["outcome"] == "confirmed"

    store.add_message(conversation_id, "assistant", "Here is the revised explanation.")
    thanks_text = "Thanks."
    thanks_id = store.add_message(conversation_id, "user", thanks_text)
    ambiguous_model = FakeExtractor(json.dumps({
        "reflection": {
            "outcome": "confirmed",
            "lesson": "The answer was useful.",
            "feedback_quote": "Thanks.",
            "confidence": 0.99,
        }
    }))
    assert not MemoryLearner().reflect_on_previous_exchange(
        model=ambiguous_model, core=core, store=store,
        conversation_id=conversation_id, message_id=thanks_id, user_text=thanks_text,
    )
    assert len(core.recent_reflections()) == 1


def test_reflection_rejects_non_verbatim_feedback_and_keeps_old_history(tmp_path):
    path = tmp_path / "oblivion.db"
    store = ConversationStore(path)
    core = OblivionCore(path)
    conversation_id = store.create_conversation("Evidence")
    assistant_id = store.add_message(conversation_id, "assistant", "An answer.")
    user_text = "No, that source says the opposite."
    user_id = store.add_message(conversation_id, "user", user_text)
    model = FakeExtractor(json.dumps({
        "reflection": {
            "outcome": "correction",
            "lesson": "Check the cited source.",
            "feedback_quote": "The source disagrees with that.",
            "confidence": 0.9,
        }
    }))
    assert not MemoryLearner().reflect_on_previous_exchange(
        model=model, core=core, store=store,
        conversation_id=conversation_id, message_id=user_id, user_text=user_text,
    )
    assert core.recent_reflections() == []
    assert store.message_by_id(assistant_id)["content"] == "An answer."



def test_repeated_memory_observations_reinforce_across_conversations(tmp_path):
    core = OblivionCore(tmp_path / "oblivion.db")
    first = core.remember(
        category="preference",
        content="The user prefers concise technical answers.",
        evidence="I prefer concise technical answers.",
        evidence_type="explicit",
        confidence=0.8,
        source_conversation_id="conversation-one",
        source_message_id=1,
        source_created_at="2026-12-01T10:00:00+00:00",
    )
    assert first

    # Reprocessing the same source message must not inflate recurrence.
    assert core.remember(
        category="preference",
        content="The user prefers concise technical answers.",
        evidence="I prefer concise technical answers.",
        evidence_type="explicit",
        confidence=0.8,
        source_conversation_id="conversation-one",
        source_message_id=1,
        source_created_at="2026-12-01T10:00:00+00:00",
    ) is None

    # An independent conversation reinforces the existing knowledge.
    reinforced = core.remember(
        category="preference",
        content="The user prefers concise technical answers.",
        evidence="Keep the answer concise and technical.",
        evidence_type="explicit",
        confidence=0.9,
        source_conversation_id="conversation-two",
        source_message_id=7,
        source_created_at="2026-12-02T10:00:00+00:00",
    )
    assert reinforced == first
    memory = core.active_memories()[0]
    assert memory["occurrence_count"] == 2
    assert memory["conversation_count"] == 2
    assert memory["confidence"] > 0.8
    assert len(core.active_memories()) == 1
    assert "occurrences 2" in core.memory_context("How should answers be written?")


def test_consolidation_persists_only_evidence_linked_insights(tmp_path):
    path = tmp_path / "oblivion.db"
    store = ConversationStore(path)
    core = OblivionCore(path)
    first_id = core.remember(
        category="preference", content="The user prefers concise answers.",
        evidence="I prefer concise answers.", evidence_type="explicit", confidence=0.9,
        source_conversation_id="c1", source_message_id=1,
        source_created_at="2026-12-01T10:00:00+00:00",
    )
    second_id = core.remember(
        category="preference", content="The user asks to avoid filler.",
        evidence="Please avoid filler.", evidence_type="explicit", confidence=0.9,
        source_conversation_id="c2", source_message_id=2,
        source_created_at="2026-12-02T10:00:00+00:00",
    )
    assert first_id and second_id
    assert core.save_learning_insight(
        kind="pattern", summary="The user consistently prefers concise, direct responses.",
        memory_ids=[first_id, second_id], reflection_ids=[], confidence=0.9,
    )
    insight = core.recent_learning_insights()[0]
    assert insight["status"] == "confirmed"
    assert insight["supporting_memory_ids"] == sorted([first_id, second_id])
    assert insight["confidence"] == 0.9
    assert core.save_learning_insight(
        kind="contradiction", summary="Unsupported conflict.",
        memory_ids=[first_id, "not-a-real-memory"], reflection_ids=[], confidence=0.9,
    ) is None


def test_consolidation_runs_only_after_enough_new_observations(tmp_path):
    core = OblivionCore(tmp_path / "oblivion.db")
    assert not core.learning_consolidation_due()
    for index in range(6):
        core.remember(
            category="fact", content=f"Stable fact number {index}.",
            evidence=f"Fact {index}.", evidence_type="explicit", confidence=0.9,
            source_conversation_id=f"c{index}", source_message_id=index + 1,
            source_created_at=f"2026-12-0{index + 1}T10:00:00+00:00",
        )
    assert core.learning_consolidation_due()
    core.finish_learning_consolidation()
    assert not core.learning_consolidation_due()


def test_learning_consolidator_creates_provisional_pattern_from_supported_records(tmp_path):
    path = tmp_path / "oblivion.db"
    store = ConversationStore(path)
    core = OblivionCore(path)
    ids = []
    for index in range(6):
        memory_id = core.remember(
            category="preference",
            content=f"The user prefers concise responses in context {index}.",
            evidence=f"Keep response {index} concise.",
            evidence_type="explicit", confidence=0.9,
            source_conversation_id=f"conversation-{index}",
            source_message_id=index + 1,
            source_created_at=f"2026-12-0{index + 1}T10:00:00+00:00",
        )
        ids.append(memory_id)
    response = json.dumps({
        "insights": [{
            "kind": "pattern",
            "summary": "The user repeatedly prefers concise responses.",
            "supporting_memory_ids": ids[:2],
            "supporting_reflection_ids": [],
            "confidence": 0.96,
        }]
    })
    model = FakeExtractor(response)
    assert MemoryLearner().consolidate_if_due(model=model, core=core) == 1
    insight = core.recent_learning_insights()[0]
    assert insight["kind"] == "pattern"
    assert insight["status"] == "confirmed"
    assert insight["confidence"] == 0.96
    assert "provisional_learning_insights" in core.system_context()
    assert not core.learning_consolidation_due()


def test_learning_consolidator_rejects_unlinked_model_claims(tmp_path):
    path = tmp_path / "oblivion.db"
    core = OblivionCore(path)
    for index in range(6):
        core.remember(
            category="fact", content=f"Independent fact {index}.",
            evidence=f"Fact {index}.", evidence_type="explicit", confidence=0.9,
            source_conversation_id=f"conversation-{index}",
            source_message_id=index + 1,
            source_created_at=f"2026-12-0{index + 1}T10:00:00+00:00",
        )
    model = FakeExtractor(json.dumps({
        "insights": [{
            "kind": "pattern",
            "summary": "Unsupported claim.",
            "supporting_memory_ids": ["invented-id", "also-invented"],
            "supporting_reflection_ids": [],
            "confidence": 0.99,
        }]
    }))
    assert MemoryLearner().consolidate_if_due(model=model, core=core) == 0
    assert core.recent_learning_insights() == []
    assert not core.learning_consolidation_due()



def test_reconciliation_revises_memory_with_audit_trail_at_70_percent(tmp_path):
    path = tmp_path / "oblivion.db"
    core = OblivionCore(path)
    target = core.remember(
        category="preference", content="The user prefers long answers.",
        evidence="I prefer long answers.", evidence_type="explicit", confidence=0.8,
        source_conversation_id="c1", source_message_id=1,
        source_created_at="2026-12-01T10:00:00+00:00",
    )
    support = core.remember(
        category="correction", content="The user prefers concise answers.",
        evidence="I prefer concise answers, not long ones.", evidence_type="explicit",
        confidence=0.95, source_conversation_id="c2", source_message_id=2,
        source_created_at="2026-12-02T10:00:00+00:00",
    )
    result = core.reconcile_learning(
        memory_updates=[{
            "action": "revise", "target_memory_id": target,
            "new_content": "The user prefers concise answers.",
            "rationale": "A later explicit correction directly replaces the earlier preference.",
            "supporting_memory_ids": [target, support],
            "supporting_reflection_ids": [], "confidence": 0.70,
        }],
        insight_updates=[],
    )
    assert result["revised"] == 1
    revised = next(item for item in core.active_memories() if item["id"] == target)
    assert revised["content"] == "The user prefers concise answers."
    history = core.memory_revision_history(target)
    assert len(history) == 1
    assert history[0]["previous_content"] == "The user prefers long answers."
    assert history[0]["confidence"] == 0.70


def test_reconciliation_flags_unresolved_conflicts_and_rejects_low_confidence(tmp_path):
    core = OblivionCore(tmp_path / "oblivion.db")
    first = core.remember(
        category="fact", content="The meeting is on Monday.",
        evidence="The meeting is on Monday.", evidence_type="explicit", confidence=0.8,
        source_conversation_id="c1", source_message_id=1,
        source_created_at="2026-12-01T10:00:00+00:00",
    )
    second = core.remember(
        category="fact", content="The meeting is on Tuesday.",
        evidence="The meeting is on Tuesday.", evidence_type="explicit", confidence=0.8,
        source_conversation_id="c2", source_message_id=2,
        source_created_at="2026-12-02T10:00:00+00:00",
    )
    result = core.reconcile_learning(
        memory_updates=[
            {"action": "needs_review", "target_memory_id": first,
             "supporting_memory_ids": [first, second], "supporting_reflection_ids": [],
             "confidence": 0.70},
            {"action": "revise", "target_memory_id": second,
             "new_content": "The meeting is on Monday.",
             "rationale": "Insufficient confidence must not revise this.",
             "supporting_memory_ids": [first, second], "supporting_reflection_ids": [],
             "confidence": 0.69},
        ],
        insight_updates=[],
    )
    assert result["flagged_for_review"] == 1
    assert result["revised"] == 0
    with core._connect() as db:
        statuses = dict(db.execute(
            "SELECT id,status FROM core_memories WHERE id IN (?,?)", (first, second)
        ).fetchall())
    assert statuses[first] == "needs_review"
    assert statuses[second] == "active"


def test_reconciliation_confirms_prior_insight_at_70_percent(tmp_path):
    core = OblivionCore(tmp_path / "oblivion.db")
    first = core.remember(
        category="preference", content="Prefers direct answers.",
        evidence="Be direct.", evidence_type="explicit", confidence=0.9,
        source_conversation_id="c1", source_message_id=1,
        source_created_at="2026-12-01T10:00:00+00:00",
    )
    second = core.remember(
        category="preference", content="Avoids unnecessary filler.",
        evidence="No unnecessary filler.", evidence_type="explicit", confidence=0.9,
        source_conversation_id="c2", source_message_id=2,
        source_created_at="2026-12-02T10:00:00+00:00",
    )
    insight_id = core.save_learning_insight(
        kind="pattern", summary="Prefers direct, concise answers.",
        memory_ids=[first, second], reflection_ids=[], confidence=0.69,
    )
    assert insight_id
    assert core.recent_learning_insights()[0]["status"] == "provisional"
    result = core.reconcile_learning(
        memory_updates=[],
        insight_updates=[{"decision": "confirm", "insight_id": insight_id, "confidence": 0.70}],
    )
    assert result["confirmed_insights"] == 1
    assert core.recent_learning_insights()[0]["status"] == "confirmed"



def test_learning_consolidator_revises_memory_at_exactly_70_percent(tmp_path):
    path = tmp_path / "oblivion.db"
    core = OblivionCore(path)
    target = core.remember(
        category="preference", content="The user prefers long answers.",
        evidence="I prefer long answers.", evidence_type="explicit", confidence=0.8,
        source_conversation_id="c1", source_message_id=1,
        source_created_at="2026-12-01T10:00:00+00:00",
    )
    support = core.remember(
        category="correction", content="The user prefers concise answers.",
        evidence="I prefer concise answers, not long ones.", evidence_type="explicit",
        confidence=0.95, source_conversation_id="c2", source_message_id=2,
        source_created_at="2026-12-02T10:00:00+00:00",
    )
    for index in range(4):
        core.remember(
            category="fact", content=f"Independent learning fact {index}.",
            evidence=f"Fact {index}.", evidence_type="explicit", confidence=0.9,
            source_conversation_id=f"c{index + 3}", source_message_id=index + 3,
            source_created_at=f"2026-12-0{index + 3}T10:00:00+00:00",
        )
    response = json.dumps({
        "insights": [],
        "memory_updates": [{
            "action": "revise",
            "target_memory_id": target,
            "new_content": "The user prefers concise answers.",
            "rationale": "A later explicit correction directly replaces the earlier preference.",
            "supporting_memory_ids": [target, support],
            "supporting_reflection_ids": [],
            "confidence": 0.70,
        }],
        "insight_updates": [],
    })
    changed = MemoryLearner().consolidate_if_due(
        model=FakeExtractor(response), core=core
    )

    assert changed == 1
    revised = next(item for item in core.active_memories() if item["id"] == target)
    assert revised["content"] == "The user prefers concise answers."
    assert core.memory_revision_history(target)[0]["confidence"] == 0.70


def test_inner_reflection_develops_from_exchange_without_explicit_feedback(tmp_path):
    path = tmp_path / "oblivion.db"
    store = ConversationStore(path)
    core = OblivionCore(path)
    conversation_id = store.create_conversation("Personal development")
    assistant_text = (
        "I treated your request as a wording adjustment, but you are asking for "
        "a persistent inner life that changes through accumulated experience."
    )
    store.add_message(conversation_id, "assistant", assistant_text)
    user_text = "I'm asking for actual thoughts, interests, opinions and experience."
    user_id = store.add_message(conversation_id, "user", user_text)
    model = FakeExtractor(json.dumps({
        "reflection": None,
        "inner_life": {
            "thought": "I confused the expression of a perspective with the development of the perspective itself.",
            "reasoning": "A conversational style changes how thoughts are presented; a developmental record changes what can be remembered, reconsidered and built upon.",
            "question": "How can accumulated experience produce a coherent evolving set of interests and values?",
            "interest": "The relationship between autobiographical memory and stable identity.",
            "confidence": 0.91,
            "evidence": [
                {"speaker": "assistant", "excerpt": "I treated your request as a wording adjustment"},
                {"speaker": "user", "excerpt": "actual thoughts, interests, opinions and experience"},
            ],
        },
    }))

    assert MemoryLearner().reflect_on_previous_exchange(
        model=model, core=core, store=store,
        conversation_id=conversation_id, message_id=user_id, user_text=user_text,
    )
    reflections = [
        item for item in core.recent_experiences(limit=10)
        if item["kind"] == "inner_reflection"
    ]
    assert len(reflections) == 1
    assert "perspective itself" in reflections[0]["summary"]
    context = core.inner_life_context()
    assert "evolving set of interests and values" in context
    assert "autobiographical memory" in context
    assert "assistant:" in context and "user:" in context
    assert core.learning_material()["inner_reflections"][0]["id"] == reflections[0]["id"]


def test_inner_reflection_rejects_ungrounded_or_low_confidence_thoughts(tmp_path):
    path = tmp_path / "oblivion.db"
    store = ConversationStore(path)
    core = OblivionCore(path)
    conversation_id = store.create_conversation("Grounding")
    assistant_text = "I considered two possible explanations."
    store.add_message(conversation_id, "assistant", assistant_text)
    user_text = "Which explanation is better?"
    user_id = store.add_message(conversation_id, "user", user_text)

    ungrounded = FakeExtractor(json.dumps({
        "reflection": None,
        "inner_life": {
            "thought": "I have discovered a permanent preference for every subject discussed.",
            "reasoning": "Unsupported generalisation.",
            "confidence": 0.95,
            "evidence": [{"speaker": "assistant", "excerpt": "I have always believed this."}],
        },
    }))
    assert not MemoryLearner().reflect_on_previous_exchange(
        model=ungrounded, core=core, store=store,
        conversation_id=conversation_id, message_id=user_id, user_text=user_text,
    )
    low_confidence = FakeExtractor(json.dumps({
        "reflection": None,
        "inner_life": {
            "thought": "This may be an interesting direction worth considering.",
            "reasoning": "The evidence is tentative.",
            "confidence": 0.4,
            "evidence": [{"speaker": "user", "excerpt": "Which explanation is better?"}],
        },
    }))
    assert not MemoryLearner().reflect_on_previous_exchange(
        model=low_confidence, core=core, store=store,
        conversation_id=conversation_id, message_id=user_id, user_text=user_text,
    )
    assert core.inner_life_context() == ""
