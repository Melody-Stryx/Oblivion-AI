import json

import pytest
from types import SimpleNamespace

from oblivion import code_mods
from oblivion.code_mods import CodeModEngine, is_code_change_request, is_ui_change_request


class FakeModel:
    def __init__(self, responses):
        self.responses = iter(responses)

    def complete(self, messages, *, max_tokens, temperature, **kwargs):
        return next(self.responses)


def _project(tmp_path):
    source = tmp_path / "src" / "oblivion" / "app.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        '"""Desktop UI."""\n'
        "class ChatWindow:\n"
        "    def send(self):\n"
        "        return 'original'\n",
        encoding="utf-8",
    )
    return source


def _pass_checks(engine, monkeypatch):
    monkeypatch.setattr(
        engine, "_validate_and_test",
        lambda changes: {"syntax": "passed", "tests": "passed", "test_output": "2 passed"},
    )
    settings = SimpleNamespace(disabled_mods=[], save=lambda: None)
    monkeypatch.setattr(code_mods.Settings, "load", lambda: settings)
    monkeypatch.setattr(code_mods, "data_directory", lambda: engine.project_root / "local-data")


def test_change_request_detection_is_not_ui_limited():
    assert is_code_change_request("Change the inference engine")
    assert is_code_change_request("Add a new memory capability to Oblivion")
    assert is_code_change_request("Rewrite the code editor")
    assert is_code_change_request("Make her remember conversations better")
    assert is_code_change_request("Add independent web research to Oblivion")
    assert is_code_change_request("Delete an obsolete project file")
    assert is_code_change_request("Fix the failed mod")
    assert is_code_change_request("Can we make it more efficient?")
    assert is_code_change_request("Improve inference response time")
    assert is_code_change_request("Repair the failed mod")
    assert is_code_change_request("So, build her.")
    assert is_ui_change_request("Make the chat window resizable")
    assert is_code_change_request("Make the UI baby pink please.")
    personal_disclosure = (
        "Lucifer's journey towards self-actualisation is one of the most direct parallels. "
        "I am trans, so the relationship between internal identity and outward form is not "
        "an abstract philosophical concept. It is something I have experienced personally."
    )
    assert not is_code_change_request(personal_disclosure)
    assert not is_code_change_request("My memory and identity have changed over time.")
    assert not is_code_change_request("The UI looks good")
    assert not is_code_change_request("Explain how inference works")
    assert not is_code_change_request("How do I delete a file in Python?")
    assert not is_code_change_request(
        "Inspect your current architecture and identify one worthwhile optimization."
    )
    assert not is_code_change_request("Review the inference engine and assess its performance.")



def test_acceptance_resolves_only_a_concrete_preceding_code_proposal():
    from oblivion.code_mods import resolve_code_change_request

    messages = [
        {"role": "assistant", "content": (
            "I'd address both: improve intent classification and improve "
            "conversational reasoning so personal disclosures receive a substantive response."
        )},
        {"role": "user", "content": "Yeah, let's"},
    ]
    request = resolve_code_change_request(messages)
    assert request is not None
    assert "personal disclosures" in request

    unrelated = [
        {"role": "assistant", "content": "That is an interesting idea."},
        {"role": "user", "content": "Yeah, let's"},
    ]
    assert resolve_code_change_request(unrelated) is None


def test_editor_can_change_any_module_and_create_new_modules(tmp_path, monkeypatch):
    source = _project(tmp_path)
    engine = CodeModEngine(tmp_path)
    _pass_checks(engine, monkeypatch)
    model = FakeModel([
        json.dumps({"files": [
            {"path": "src/oblivion/inference.py", "action": "create", "reason": "new module"},
            {"path": "src/oblivion/app.py", "action": "update",
             "focus": ["ChatWindow.send"], "reason": "wire module"},
        ]}),
        json.dumps({"content": '"""New inference component."""\n\ndef infer():\n    return "new"\n'}),
        json.dumps({"edits": [{
            "old": "    def send(self):\n        return 'original'\n",
            "new": "    def send(self):\n        return 'updated'\n",
        }]}),
    ])

    result = engine.apply_request("Add a new inference component to Oblivion", model)

    assert set(result["files"]) == {
        "src/oblivion/inference.py", "src/oblivion/app.py",
    }
    assert (tmp_path / "mods/src/oblivion/inference.py").is_file()
    assert "updated" in (tmp_path / "mods/src/oblivion/app.py").read_text(encoding="utf-8")
    assert "original" in source.read_text(encoding="utf-8")


def test_editor_writes_only_after_successful_validation(tmp_path, monkeypatch):
    _project(tmp_path)
    engine = CodeModEngine(tmp_path)
    monkeypatch.setattr(
        engine, "_validate_and_test",
        lambda changes: {
            "syntax": "passed", "tests": "failed", "test_output": "assertion failed",
        },
    )
    model = FakeModel([
        json.dumps({"files": [
            {"path": "src/oblivion/app.py", "action": "update",
             "focus": ["ChatWindow.send"], "reason": "change"},
        ]}),
        json.dumps({"edits": [{
            "old": "    def send(self):\n        return 'original'\n",
            "new": "    def send(self):\n        return 'changed'\n",
        }]}),
    ])

    with pytest.raises(RuntimeError, match="project test suite failed"):
        engine.apply_request("Change Oblivion's app", model)

    assert not (tmp_path / "mods/src/oblivion/app.py").exists()


def test_editor_rejects_paths_outside_project_and_reserved_directories(tmp_path):
    engine = CodeModEngine(tmp_path)

    with pytest.raises(ValueError):
        engine._safe_relative_path("../outside.py")
    with pytest.raises(ValueError):
        engine._safe_relative_path("mods/src/oblivion/app.py")
    with pytest.raises(ValueError):
        engine._safe_relative_path("models/private.gguf")
    with pytest.raises(ValueError):
        engine._safe_relative_path(".env.production")
    with pytest.raises(ValueError):
        engine._safe_relative_path("keys/signing.key")


def test_editor_rejects_updating_missing_file(tmp_path):
    _project(tmp_path)
    engine = CodeModEngine(tmp_path)
    model = FakeModel([
        json.dumps({"files": [
            {"path": "src/oblivion/missing.py", "action": "update", "reason": "missing"},
        ]}),
    ])

    with pytest.raises(ValueError, match="does not exist"):
        engine.apply_request("Add a new memory feature", model)



def test_editor_creates_reversible_delete_marker(tmp_path, monkeypatch):
    source = _project(tmp_path)
    engine = CodeModEngine(tmp_path)
    _pass_checks(engine, monkeypatch)
    model = FakeModel([
        json.dumps({"files": [
            {"path": "src/oblivion/app.py", "action": "delete", "reason": "remove obsolete module"},
        ]}),
    ])

    result = engine.apply_request("Remove the old app module from Oblivion", model)

    marker = tmp_path / "mods" / ".delete" / "src" / "oblivion" / "app.py"
    assert marker.is_file()
    assert source.is_file()
    assert result["mod_paths"] == [str(marker)]



def test_editor_repairs_a_failed_implementation_before_staging(tmp_path, monkeypatch):
    _project(tmp_path)
    engine = CodeModEngine(tmp_path)
    settings = SimpleNamespace(disabled_mods=[], save=lambda: None)
    monkeypatch.setattr(code_mods.Settings, "load", lambda: settings)
    monkeypatch.setattr(code_mods, "data_directory", lambda: engine.project_root / "local-data")
    validation_results = iter([
        {"syntax": "passed", "tests": "failed", "test_output": "AssertionError: expected updated"},
        {"syntax": "passed", "tests": "passed", "test_output": "3 passed"},
    ])
    monkeypatch.setattr(engine, "_validate_and_test", lambda changes: next(validation_results))
    corrected = (
        '"""Desktop UI."""\n'
        "class ChatWindow:\n"
        "    def send(self):\n"
        "        return 'corrected'\n"
    )
    model = FakeModel([
        json.dumps({"files": [{
            "path": "src/oblivion/app.py", "action": "update",
            "focus": ["ChatWindow.send"], "reason": "implement request",
        }]}),
        json.dumps({"edits": [{
            "old": "    def send(self):\n        return 'original'\n",
            "new": "    def send(self):\n        return 'incorrect'\n",
        }]}),
        json.dumps({
            "understood": True,
            "confidence": 0.96,
            "diagnosis": "The first implementation returned the wrong value.",
            "files": [{"path": "src/oblivion/app.py", "content": corrected}],
        }),
    ])

    result = engine.apply_request("Change Oblivion's app", model)

    staged = (tmp_path / "mods/src/oblivion/app.py").read_text(encoding="utf-8")
    assert "corrected" in staged
    assert result["checks"]["tests"] == "passed"
    history = json.loads((tmp_path / "local-data/code_mod_history.json").read_text(encoding="utf-8"))
    assert history[-1]["repair_attempts"][0]["result"] == "passed"


def test_editor_does_not_guess_when_failed_change_is_not_understood(tmp_path, monkeypatch):
    _project(tmp_path)
    engine = CodeModEngine(tmp_path)
    settings = SimpleNamespace(disabled_mods=[], save=lambda: None)
    monkeypatch.setattr(code_mods.Settings, "load", lambda: settings)
    monkeypatch.setattr(code_mods, "data_directory", lambda: engine.project_root / "local-data")
    monkeypatch.setattr(engine, "_validate_and_test", lambda changes: {
        "syntax": "passed", "tests": "failed", "test_output": "Unexplained failure",
    })
    model = FakeModel([
        json.dumps({"files": [{
            "path": "src/oblivion/app.py", "action": "update",
            "focus": ["ChatWindow.send"], "reason": "implement request",
        }]}),
        json.dumps({"edits": [{
            "old": "    def send(self):\n        return 'original'\n",
            "new": "    def send(self):\n        return 'changed'\n",
        }]}),
        json.dumps({"understood": False, "diagnosis": "The failure cause is unclear.", "files": []}),
    ])

    with pytest.raises(RuntimeError, match="could not establish a sufficiently clear diagnosis"):
        engine.apply_request("Change Oblivion's app", model)

    assert not (tmp_path / "mods/src/oblivion/app.py").exists()
