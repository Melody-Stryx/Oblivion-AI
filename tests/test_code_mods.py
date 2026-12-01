import json

import pytest

from oblivion.code_mods import CodeModEngine, is_ui_change_request


class FakeModel:
    def __init__(self, responses):
        self.responses = iter(responses)

    def complete(self, messages, *, max_tokens, temperature):
        return next(self.responses)


def _project(tmp_path):
    source = tmp_path / "src" / "oblivion" / "app.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "class ChatWindow:\n"
        "    def _build_ui(self) -> None:\n"
        "        self.label = 'original'\n",
        encoding="utf-8",
    )
    return source


def test_ui_request_detection_requires_action_and_ui_target():
    assert is_ui_change_request("Make the chat window resizable")
    assert is_ui_change_request("Add a compact mode to the UI")
    assert not is_ui_change_request("The UI looks good")
    assert not is_ui_change_request("Make a better argument")


def test_code_mod_writes_only_validated_override(tmp_path):
    source = _project(tmp_path)
    generated = (
        "    def _build_ui(self) -> None:\n"
        "        self.label = 'modified'\n"
    )
    model = FakeModel([
        json.dumps({"methods": ["_build_ui"]}),
        json.dumps({"methods": [{"name": "_build_ui", "source": generated}]}),
    ])

    result = CodeModEngine(tmp_path).apply_ui_request(
        "Make the chat window resizable", model
    )

    mod = tmp_path / "mods" / "src" / "oblivion" / "app.py"
    assert result["methods"] == ["_build_ui"]
    assert mod.is_file()
    assert "modified" in mod.read_text(encoding="utf-8")
    assert "original" in source.read_text(encoding="utf-8")
    compile(mod.read_text(encoding="utf-8"), str(mod), "exec")


def test_code_mod_rejects_signature_changes_and_dangerous_calls(tmp_path):
    _project(tmp_path)
    model = FakeModel([
        json.dumps({"methods": ["_build_ui"]}),
        json.dumps({"methods": [{
            "name": "_build_ui",
            "source": "    def _build_ui(self, extra) -> None:\n        self.label = eval('1')\n",
        }]}),
    ])
    with pytest.raises(ValueError):
        CodeModEngine(tmp_path).apply_ui_request(
            "Make the chat window resizable", model
        )
    assert not (tmp_path / "mods" / "src" / "oblivion" / "app.py").exists()


def test_code_mod_rejects_unapproved_method(tmp_path):
    _project(tmp_path)
    model = FakeModel([
        json.dumps({"methods": ["_send"]}),
    ])
    with pytest.raises(ValueError):
        CodeModEngine(tmp_path).apply_ui_request(
            "Change the chat window", model
        )
