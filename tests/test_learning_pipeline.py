from oblivion.core import OblivionCore
from oblivion.learning import MemoryLearner


def test_screen_observations_enter_knowledge_consolidation(tmp_path):
    core = OblivionCore(tmp_path / "oblivion.db")
    first = core.add_observation(
        "A Python test fails in the editor.",
        "Visible evidence: pytest reports an assertion failure.",
        confidence=0.82,
    )
    second = core.add_observation(
        "The terminal repeats the same Python test failure.",
        "Visible evidence: pytest reports the same assertion failure.",
        confidence=0.86,
    )

    class Model:
        def complete(self, messages, **kwargs):
            return (
                '{"insights":[{"kind":"pattern",'
                '"summary":"The same Python test failure is visible in two reviewed contexts.",'
                '"supporting_memory_ids":[],"supporting_reflection_ids":[],'
                f'"supporting_experience_ids":["{first}","{second}"],'
                '"confidence":0.84}],"memory_updates":[],"insight_updates":[]}'
            )

    changed = MemoryLearner().consolidate_if_due(
        model=Model(), core=core, minimum_new_observations=1
    )
    assert changed == 1
    insight = core.recent_learning_insights()[0]
    assert insight["status"] == "confirmed"
    assert set(insight["supporting_experience_ids"]) == {first, second}


def test_rejected_screen_observations_cannot_support_positive_insights(tmp_path):
    core = OblivionCore(tmp_path / "oblivion.db")
    accepted = core.add_observation("A code editor shows a Python project.", confidence=0.9)
    rejected = core.add_observation("A rejected interpretation.", confidence=0.4)
    core.review_observation(rejected, agree=False)

    class Model:
        def complete(self, messages, **kwargs):
            return (
                '{"insights":[{"kind":"pattern","summary":"Unsupported pattern.",'
                '"supporting_memory_ids":[],"supporting_reflection_ids":[],'
                f'"supporting_experience_ids":["{accepted}","{rejected}"],'
                '"confidence":0.9}],"memory_updates":[],"insight_updates":[]}'
            )

    changed = MemoryLearner().consolidate_if_due(
        model=Model(), core=core, minimum_new_observations=1
    )
    assert changed == 0
    assert core.recent_learning_insights() == []


def test_malformed_reconciliation_response_is_not_silently_ignored(tmp_path):
    import pytest

    core = OblivionCore(tmp_path / "oblivion.db")
    core.add_observation("A first accepted screen state.", confidence=0.8)
    core.add_observation("A second accepted screen state.", confidence=0.8)

    class Model:
        def complete(self, messages, **kwargs):
            return "This is not valid JSON."

    with pytest.raises(ValueError, match="no JSON object"):
        MemoryLearner().consolidate_if_due(
            model=Model(), core=core, minimum_new_observations=1
        )
