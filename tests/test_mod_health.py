from oblivion.config import Settings
from oblivion.mod_health import ModHealth


def test_failed_mod_falls_back_without_deleting_its_source(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    project = tmp_path / "project"
    installed = project / "src" / "oblivion" / "app.py"
    installed.parent.mkdir(parents=True)
    installed.write_text("original = True\n", encoding="utf-8")

    mod = project / "mods" / "src" / "oblivion" / "app.py"
    mod.parent.mkdir(parents=True)
    mod.write_text("broken = (\n", encoding="utf-8")

    base = project / ".oblivion-mod-bases" / "src" / "oblivion" / "app.py"
    base.parent.mkdir(parents=True)
    base.write_text("original = True\n", encoding="utf-8")

    health = ModHealth(project)
    health._fallback("src/oblivion/app.py", "SyntaxError: invalid syntax")

    assert installed.read_text(encoding="utf-8") == "original = True\n"
    assert mod.read_text(encoding="utf-8") == "broken = (\n"
    assert "src/oblivion/app.py" in Settings.load().disabled_mods
    failures = health.pending_failures()
    assert failures[0]["path"] == "src/oblivion/app.py"
    assert "SyntaxError" in failures[0]["reason"]


def test_successful_repair_clears_failure_record(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    project = tmp_path / "project"
    health = ModHealth(project)
    health._record_failure("src/oblivion/app.py", "previous failure")
    health.clear_failures(["src/oblivion/app.py"])
    assert health.pending_failures() == []


def test_failure_identification_uses_traceback_source_path(tmp_path):
    health = ModHealth(tmp_path)
    mod = tmp_path / "mods" / "src" / "oblivion" / "app.py"
    output = 'File "/opt/oblivion/src/oblivion/app.py", line 10, in run'
    assert health._identify_failure(
        output, [("src/oblivion/app.py", mod)]
    ) == "src/oblivion/app.py"

def test_failure_identification_maps_pytest_module_to_matching_source_mod(tmp_path):
    health = ModHealth(tmp_path)
    mod = tmp_path / "mods" / "src" / "oblivion" / "self_knowledge.py"
    output = "FAILED tests/test_self_knowledge.py::test_code_study_reads_source"
    assert health._identify_failure(
        output, [("src/oblivion/self_knowledge.py", mod)]
    ) == "src/oblivion/self_knowledge.py"

