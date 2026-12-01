from oblivion.self_knowledge import ArchitectureMap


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
    assert "Independent web research: not_implemented" in context
    assert "General multi-module self-editing: implemented" in context
    assert "not a prohibition on edits" in context


def test_impact_includes_dependencies_of_the_changed_module(tmp_path):
    architecture = ArchitectureMap(_project(tmp_path))
    architecture.refresh()

    impact = architecture.impact(["app"])

    assert impact["required_modules"] == ["config", "inference"]
    assert impact["critical_modules_affected"] == ["app", "config", "inference"]
