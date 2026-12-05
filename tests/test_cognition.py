from oblivion.cognition import CognitiveEvent, CognitiveRuntime


def _event(event_id, *, kind="conversation", relevance=0.5, urgency=0.0,
           novelty=0.5, significance=0.5):
    return CognitiveEvent(
        id=event_id,
        kind=kind,
        content=f"Event {event_id}",
        relevance=relevance,
        urgency=urgency,
        novelty=novelty,
        significance=significance,
    )


def test_salience_and_executive_decisions_are_explicit_and_bounded():
    urgent = _event(
        "urgent", kind="system_alert", relevance=0.9, urgency=1.0,
        novelty=0.8, significance=0.9,
    )
    score = CognitiveRuntime.salience(urgent)
    action, reason = CognitiveRuntime.executive_decision(urgent, score)

    assert 0.0 <= score <= 1.0
    assert action == "interrupt"
    assert "Urgency" in reason

    ordinary = _event("ordinary", kind="system_event", relevance=0.1,
                      urgency=0.0, novelty=0.1, significance=0.1)
    action, _ = CognitiveRuntime.executive_decision(
        ordinary, CognitiveRuntime.salience(ordinary)
    )
    assert action == "defer"


def test_user_interaction_always_receives_foreground_response_priority(tmp_path):
    runtime = CognitiveRuntime(tmp_path / "cognition.sqlite3")
    event = _event(
        "hello", kind="conversation", relevance=0.1, urgency=0.0,
        novelty=0.0, significance=0.0,
    )

    assert runtime.publish(event)
    assert not runtime.publish(event)
    attended = runtime.attend_next()

    assert attended is not None
    assert attended["id"] == "hello"
    assert attended["action"] == "respond"
    assert attended["status"] == "pending"  # Returned record reflects its pre-transition state.
    assert runtime.state()["focus"]["event_id"] == "hello"


def test_urgent_events_are_attended_before_low_salience_background_events(tmp_path):
    runtime = CognitiveRuntime(tmp_path / "cognition.sqlite3")
    runtime.publish(_event(
        "background", kind="system_event", relevance=0.8, urgency=0.0,
        novelty=0.5, significance=0.5,
    ))
    runtime.publish(_event(
        "urgent", kind="system_alert", relevance=0.9, urgency=1.0,
        novelty=0.8, significance=0.9,
    ))

    assert runtime.attend_next()["id"] == "urgent"
    assert runtime.attend_next()["id"] == "background"


def test_working_memory_is_bounded_and_survives_restart(tmp_path):
    path = tmp_path / "cognition.sqlite3"
    runtime = CognitiveRuntime(path)
    for index in range(15):
        runtime.publish(_event(f"event-{index}"))
    for _ in range(15):
        assert runtime.attend_next() is not None

    state = CognitiveRuntime(path).state()
    assert len(state["working_memory"]) == CognitiveRuntime.WORKING_MEMORY_LIMIT
    assert state["working_memory"][-1]["event_id"] == "event-14"
    assert state["event_counts"]["attended"] == 15
    assert state["focus"]["event_id"] == "event-14"


def test_low_salience_events_are_retained_without_entering_attention_queue(tmp_path):
    runtime = CognitiveRuntime(tmp_path / "cognition.sqlite3")
    runtime.publish(_event(
        "minor", kind="system_event", relevance=0.05, urgency=0.0,
        novelty=0.05, significance=0.05,
    ))

    state = runtime.state()
    assert state["event_counts"]["deferred"] == 1
    assert state["attention_queue"] == []


def test_invalid_event_values_are_rejected():
    import pytest

    with pytest.raises(ValueError, match="between 0 and 1"):
        _event("bad", urgency=1.5)
    with pytest.raises(ValueError, match="id, kind, and content"):
        CognitiveEvent(id="", kind="system_event", content="missing id")
