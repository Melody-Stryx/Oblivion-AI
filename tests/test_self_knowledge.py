import json
from oblivion.self_knowledge import ArchitectureMap, CodeStudyEngine, is_source_inspection_request


def _project(tmp_path):
    package = tmp_path / "src" / "oblivion"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "config.py").write_text(
        '"""Settings and data paths."""\nclass Settings:\n    pass\n',
        encoding="utf-8",
    )
    (package / "inference.py").write_text(
        '"""Local model runtime."""\nfrom oblivion.config import Settings\n'
        'class LocalModel:\n    def load(self):\n        pass\n',
        encoding="utf-8",
    )
    (package / "app.py").write_text(
        '"""Desktop UI."""\nfrom oblivion.inference import LocalModel\n'
        'from oblivion.config import Settings\n'
        'class ChatWindow:\n    def send(self):\n        pass\n',
        encoding="utf-8",
    )
    return tmp_path


def test_architecture_map_extracts_modules_imports_and_symbols(tmp_path):
    root = _project(tmp_path)
    architecture = ArchitectureMap(root)
    snapshot = architecture.refresh()

    assert "app" in snapshot["modules"]
    assert snapshot["modules"]["app"]["imports"] == ["config", "inference"]
    assert any(
        item["name"] == "ChatWindow"
        for item in snapshot["modules"]["app"]["symbols"]
    )
    assert snapshot["modules"]["inference"]["criticality"] == "critical"


def test_impact_analysis_follows_transitive_dependents(tmp_path):
    root = _project(tmp_path)
    architecture = ArchitectureMap(root)
    architecture.refresh()

    impact = architecture.impact(["config"])

    assert impact["dependent_modules"] == ["app", "inference"]
    assert impact["critical_modules_affected"] == ["app", "config", "inference"]
    assert impact["unknown_modules"] == []


def test_capability_context_distinguishes_partial_and_missing_features(tmp_path):
    architecture = ArchitectureMap(_project(tmp_path))
    architecture.refresh()

    context = architecture.context()

    assert "OBLIVION SELF-KNOWLEDGE" in context
    assert "Reversible project-wide self-editing: implemented" in context
    assert "Independent web research: implemented" in context
    assert "Screen observation and evidence-linked visual learning: implemented" in context
    assert "- Voice interaction: not_implemented" in context
    assert "General multi-module self-editing: implemented" in context
    assert "not a prohibition on edits" in context


def test_impact_includes_dependencies_of_the_changed_module(tmp_path):
    architecture = ArchitectureMap(_project(tmp_path))
    architecture.refresh()

    impact = architecture.impact(["app"])

    assert impact["required_modules"] == ["config", "inference"]
    assert impact["critical_modules_affected"] == ["app", "config", "inference"]



class _StudyModel:
    def __init__(self):
        self.calls = 0

    def complete(self, messages, **kwargs):
        self.calls += 1
        return (
            '{"summary":"Coordinates service startup and state changes.",'
            '"responsibilities":["Initialises the service."],'
            '"key_symbols":[{"name":"Service","purpose":"Owns service state."},'
            '{"name":"start","purpose":"Starts the service."}],'
            '"data_flows":["start() changes running from false to true."],'
            '"invariants":["running is true only after start()."],'
            '"dependencies":["Uses the standard library."],'
            '"failure_modes":["Startup may fail if configuration is invalid."],'
            '"unknowns":["The caller is not present in this file."]}'
        )


def test_code_study_reads_source_and_persists_hash_bound_understanding(tmp_path):
    package = tmp_path / "src" / "oblivion"
    package.mkdir(parents=True)
    source = package / "service.py"
    source.write_text(
        'class Service:\n'
        '    def __init__(self):\n'
        '        self.running = False\n'
        '    def start(self):\n'
        '        self.running = True\n',
        encoding="utf-8",
    )
    # Simulate Windows text-file newlines even when the test runs on Linux.
    source.write_bytes(source.read_bytes().replace(b"\\n", b"\\r\\n"))
    model = _StudyModel()
    engine = CodeStudyEngine(tmp_path, tmp_path / "study.json")

    result = engine.study_next(model)

    assert result["status"] == "studied"
    assert result["path"] == "src/oblivion/service.py"
    context = engine.context()
    assert "Coordinates service startup" in context
    assert "running is true only after start()" in context
    saved = json.loads((tmp_path / "study.json").read_text(encoding="utf-8"))
    assert saved["modules"]["src/oblivion/service.py"]["source_sha256"]
    assert model.calls == 1


def test_code_study_revisits_a_module_when_source_changes(tmp_path):
    package = tmp_path / "src" / "oblivion"
    package.mkdir(parents=True)
    source = package / "service.py"
    source.write_text("def start():\n    return True\n", encoding="utf-8")
    model = _StudyModel()
    engine = CodeStudyEngine(tmp_path, tmp_path / "study.json")

    first = engine.study_next(model)
    assert first["status"] == "studied"
    source.write_text("def start():\n    return False\n", encoding="utf-8")
    second = engine.study_next(model)

    assert second["status"] == "studied"
    assert model.calls == 2
    assert engine.study_next(model)["status"] == "up_to_date"



def test_failed_study_does_not_spin_and_retries_after_source_change(tmp_path):
    package = tmp_path / "src" / "oblivion"
    package.mkdir(parents=True)
    source = package / "service.py"
    source.write_text("def start():\n    return True\n", encoding="utf-8")

    class BadModel:
        def complete(self, messages, **kwargs):
            return "not json"

    engine = CodeStudyEngine(tmp_path, tmp_path / "study.json")
    assert engine.has_pending()
    assert engine.study_next(BadModel())["status"] == "study_failed"
    assert not engine.has_pending()

    source.write_text("def start():\n    return False\n", encoding="utf-8")
    assert engine.has_pending()



def test_on_demand_source_inspection_reads_current_architecture_files(tmp_path):
    root = _project(tmp_path)
    engine = CodeStudyEngine(root, tmp_path / "study.json")

    inspected = engine.inspect_sources(
        "Inspect your current architecture and identify one optimization."
    )

    assert "CURRENT SOURCE INSPECTION" in inspected
    assert "src/oblivion/app.py" in inspected
    assert "src/oblivion/inference.py" in inspected
    assert "class LocalModel" in inspected
    assert "No project code was executed" in inspected



def test_source_inspection_selects_complete_definitions_beyond_large_file_prefix(tmp_path):
    package = tmp_path / "src" / "oblivion"
    package.mkdir(parents=True)
    source = package / "inference.py"
    source.write_text(
        "# Large unrelated preamble\n" * 1800
        + "class InferenceEngine:\n"
        + "    def optimize_generation(self):\n"
        + "        first_step = self.measure_latency()\n"
        + "        second_step = self.reduce_redundant_work(first_step)\n"
        + "        return second_step\n",
        encoding="utf-8",
    )
    engine = CodeStudyEngine(tmp_path, tmp_path / "study.json")

    inspected = engine.inspect_sources(
        "Inspect architecture and identify an optimization.",
        max_files=1,
        max_chars=4000,
    )

    assert "InferenceEngine.optimize_generation" in inspected
    assert "first_step = self.measure_latency()" in inspected
    assert "return second_step" in inspected
    assert "File excerpt truncated" not in inspected
    assert "inference.py:" in inspected


def test_source_inspection_reports_definitions_omitted_by_context_budget(tmp_path):
    package = tmp_path / "src" / "oblivion"
    package.mkdir(parents=True)
    source = package / "service.py"
    source.write_text(
        "def first_operation():\n" + "    value = 1\n" * 600
        + "    return value\n\n"
        + "def second_operation():\n"
        + "    return 'second'\n",
        encoding="utf-8",
    )
    engine = CodeStudyEngine(tmp_path, tmp_path / "study.json")

    inspected = engine.inspect_sources(
        "Inspect service architecture.",
        max_files=1,
        max_chars=4000,
    )

    assert "second_operation" in inspected
    assert "[Not included due to context budget: first_operation" in inspected


def test_source_inspection_router_recognises_optimization_noun():
    prompt = "Inspect your current architecture and identify one worthwhile optimization."

    assert is_source_inspection_request(prompt)


def test_source_inspection_router_recognises_british_and_american_spellings():
    assert is_source_inspection_request("Review the architecture for an optimization.")
    assert is_source_inspection_request("Review the architecture for an optimisation.")


def test_source_inspection_router_does_not_capture_unrelated_reviews():
    assert not is_source_inspection_request("Review my Buffy essay.")
    assert not is_source_inspection_request("Can you inspect this screenshot?")
    assert is_source_inspection_request("Run the project tests.")
    assert is_source_inspection_request("Search the source code for GenerationWorker.")



def test_source_snapshot_is_shared_between_engine_instances(tmp_path, monkeypatch):
    from pathlib import Path

    package = tmp_path / "src" / "oblivion"
    package.mkdir(parents=True)
    source = package / "service.py"
    source.write_text("def start():\n    return True\n", encoding="utf-8")
    state_path = tmp_path / "study.json"

    original_read_text = Path.read_text
    source_reads = 0

    def counted_read_text(path, *args, **kwargs):
        nonlocal source_reads
        if path == source:
            source_reads += 1
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counted_read_text)

    first = CodeStudyEngine(tmp_path, state_path)
    second = CodeStudyEngine(tmp_path, state_path)
    assert first.has_pending()
    assert second.has_pending()
    assert source_reads == 1


def test_source_snapshot_rechecks_changed_files_and_forced_inspection(tmp_path):
    import os

    package = tmp_path / "src" / "oblivion"
    package.mkdir(parents=True)
    source = package / "service.py"
    source.write_text("def start():\n    return True\n", encoding="utf-8")
    engine = CodeStudyEngine(tmp_path, tmp_path / "study.json")

    initial = engine._source_snapshot()[0]
    assert "return True" in initial["source"]

    original_stat = source.stat()
    source.write_text("def start():\n    return None\n", encoding="utf-8")
    os.utime(source, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))

    inspected = engine._source_snapshot(force_verify=True)[0]
    assert "return None" in inspected["source"]
    assert inspected["digest"] != initial["digest"]

    source.write_text("def start():\n    return False\n", encoding="utf-8")
    refreshed = engine._source_snapshot()[0]
    assert "return False" in refreshed["source"]
    assert refreshed["digest"] != inspected["digest"]
