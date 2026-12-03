import json

import pytest

from oblivion.execution import ExecutionEnvironment


class FakeModel:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []
        self.call_kwargs = []

    def complete(self, messages, **kwargs):
        import copy
        self.calls.append(copy.deepcopy(messages))
        self.call_kwargs.append(kwargs)
        return next(self.responses)


def _project(tmp_path):
    source = tmp_path / "src" / "oblivion" / "sample.py"
    source.parent.mkdir(parents=True)
    source.write_text("VALUE = 42\n", encoding="utf-8")
    return source


def test_tool_loop_executes_selected_read_and_returns_actual_result(tmp_path):
    source = _project(tmp_path)
    model = FakeModel([
        json.dumps({
            "action": "read_project_file",
            "arguments": {"path": "src/oblivion/sample.py"},
        }),
        json.dumps({"action": "finish"}),
        "The value is 42.",
    ])
    environment = ExecutionEnvironment(tmp_path)

    answer = environment.run_tool_loop(
        [{"role": "user", "content": "Read the sample module."}], model,
    )

    assert answer == "The value is 42."
    assert len(model.calls) == 3
    assert all(call_kwargs.get("structured_json") is True for call_kwargs in model.call_kwargs[:2])
    assert model.call_kwargs[2].get("structured_json") is False
    assert "ACTUAL INITIAL PROJECT INSPECTION RESULT" in model.calls[0][-1]["content"]
    assert "ACTUAL TOOL RESULT" in model.calls[1][-1]["content"]
    assert "VALUE = 42" in model.calls[1][-1]["content"]
    assert source.is_file()


def test_execution_tools_can_search_and_list_project_files(tmp_path):
    _project(tmp_path)
    environment = ExecutionEnvironment(tmp_path)

    listing = environment.execute("list_project_files", {"prefix": "src"}, object())
    search = environment.execute(
        "search_project", {"query": "VALUE", "prefix": "src"}, object(),
    )

    assert listing["count"] == 1
    assert listing["files"][0]["path"] == "src/oblivion/sample.py"
    assert search["matches"][0]["line"] == 1
    assert "VALUE = 42" in search["matches"][0]["text"]


def test_execution_environment_rejects_paths_outside_project(tmp_path):
    environment = ExecutionEnvironment(tmp_path)

    with pytest.raises(ValueError):
        environment.execute(
            "read_project_file", {"path": "../outside.txt"}, object(),
        )


def test_project_change_tool_uses_existing_reversible_code_editor(tmp_path, monkeypatch):
    _project(tmp_path)
    environment = ExecutionEnvironment(tmp_path)
    expected = {"files": ["src/oblivion/sample.py"], "checks": {"tests": "passed"}}
    calls = []

    def apply(request, model, *, background=False):
        calls.append((request, model, background))
        return expected

    monkeypatch.setattr(environment.editor, "apply_request", apply)
    model = object()
    result = environment.execute(
        "apply_project_change",
        {"request": "Improve the sample module."},
        model,
    )

    assert result == expected
    assert calls == [("Improve the sample module.", model, False)]


def test_test_tool_reports_isolated_validation_results(tmp_path, monkeypatch):
    environment = ExecutionEnvironment(tmp_path)
    monkeypatch.setattr(environment.editor, "_validate_and_test", lambda changes: {
        "syntax": "passed", "tests": "passed", "test_output": "12 passed",
    })

    result = environment.execute("run_project_tests", {}, object())

    assert result == {
        "syntax": "passed",
        "tests": "passed",
        "output": "12 passed",
        "execution": "temporary validation workspace",
    }


def test_command_tool_rejects_arbitrary_shell_commands(tmp_path):
    environment = ExecutionEnvironment(tmp_path)

    with pytest.raises(ValueError, match="Unsupported command"):
        environment.execute(
            "run_project_command",
            {"command": "powershell Remove-Item"},
            object(),
        )


def test_cancelled_execution_does_not_start_a_tool(tmp_path):
    from threading import Event
    from oblivion.inference import InferenceInterruptedError

    event = Event()
    event.set()
    model = FakeModel([json.dumps({"action": "finish", "answer": "unused"})])

    with pytest.raises(InferenceInterruptedError):
        ExecutionEnvironment(tmp_path).run_tool_loop(
            [{"role": "user", "content": "Inspect the project."}],
            model,
            cancel=event,
        )
    assert model.calls == []

def test_runtime_tool_reads_only_oblivion_operational_state(tmp_path, monkeypatch):
    from oblivion import execution

    state = tmp_path / "state"
    state.mkdir()
    (state / "runtime_status.json").write_text(
        json.dumps({"state": "running", "pid": 123}), encoding="utf-8",
    )
    (state / "code_mod_history.json").write_text(
        json.dumps([{"request": "Improve source cache", "files": ["src/oblivion/self_knowledge.py"]}]),
        encoding="utf-8",
    )
    monkeypatch.setattr(execution, "data_directory", lambda: state)
    monkeypatch.setattr(execution.ModHealth, "pending_failures", lambda self: [])

    result = ExecutionEnvironment(tmp_path).execute("inspect_runtime", {}, object())

    assert result["runtime"]["state"] == "running"
    assert result["recent_code_changes"][0]["request"] == "Improve source cache"
    assert result["pending_mod_failures"] == []

def test_model_can_choose_to_apply_a_change_and_reason_from_validation(tmp_path, monkeypatch):
    _project(tmp_path)
    environment = ExecutionEnvironment(tmp_path)
    monkeypatch.setattr(environment.editor, "apply_request", lambda request, model, background=False: {
        "files": ["src/oblivion/sample.py"],
        "checks": {"syntax": "passed", "tests": "passed"},
    })
    model = FakeModel([
        json.dumps({"action": "inspect_project", "arguments": {}}),
        json.dumps({
            "action": "apply_project_change",
            "arguments": {"request": "Improve the sample module based on the inspection."},
        }),
        json.dumps({
            "action": "finish",
        json.dumps({"action": "finish"}),
        "The change was staged and both checks passed.",
    ])

    answer = environment.run_tool_loop(
        [{"role": "user", "content": "Inspect and improve the project if justified."}],
        model,
    )

    assert "staged" in answer
    assert len(model.calls) == 4
    assert all(call_kwargs.get("structured_json") is True for call_kwargs in model.call_kwargs[:3])
    assert model.call_kwargs[3].get("structured_json") is False
    assert "ACTUAL INITIAL PROJECT INSPECTION RESULT" in model.calls[0][-1]["content"]
    assert "ACTUAL TOOL RESULT" in model.calls[2][-1]["content"]
    assert '"tests": "passed"' in model.calls[2][-1]["content"]


def test_tool_loop_supplies_initial_inspection_before_model_decides(tmp_path):
    model = FakeModel([
        json.dumps({"action": "finish"}),
        "I reviewed the project evidence.",
    ])

    answer = ExecutionEnvironment(tmp_path).run_tool_loop(
        [{"role": "user", "content": "Inspect the project."}], model,
    )

    assert answer == "I reviewed the project evidence."
    assert len(model.calls) == 2
    assert model.call_kwargs[0].get("structured_json") is True
    assert model.call_kwargs[1].get("structured_json") is False
    assert "ACTUAL INITIAL PROJECT INSPECTION RESULT" in model.calls[0][-1]["content"]


def test_tool_loop_stops_after_repeated_invalid_actions(tmp_path):
    model = FakeModel(["I cannot access files.", "Still unable to use tools."])

    with pytest.raises(RuntimeError, match="failed to produce a valid tool action twice"):
        ExecutionEnvironment(tmp_path).run_tool_loop(
            [{"role": "user", "content": "Inspect the project."}], model,
        )
    assert len(model.calls) == 2

def test_invalid_model_output_is_not_replayed_as_chat_content(tmp_path):
    raw = '<|channel|>analysis\nI should inspect first. <|channel|>final not json'
    model = FakeModel([
        raw,
        json.dumps({"action": "finish"}),
        "The project was inspected.",
    ])

    answer = ExecutionEnvironment(tmp_path).run_tool_loop(
        [{"role": "user", "content": "Inspect the project."}], model,
    )

    assert answer == "The project was inspected."
    assert len(model.calls) == 3
    second_call_content = "\n".join(
        item["content"] for item in model.calls[1]
        if isinstance(item.get("content"), str)
    )
    assert "<|channel|>" not in second_call_content
    assert raw not in second_call_content


def test_tool_loop_requires_constrained_json_for_every_decision(tmp_path):
    model = FakeModel([
        json.dumps({"action": "read_project_file", "arguments": {"path": "src/oblivion/sample.py"}}),
        json.dumps({"action": "finish"}),
        "Read complete.",
    ])
    _project(tmp_path)

    ExecutionEnvironment(tmp_path).run_tool_loop(
        [{"role": "user", "content": "Inspect the sample."}], model,
    )

    assert len(model.call_kwargs) == 3
    assert all(item.get("structured_json") is True for item in model.call_kwargs[:2])
    assert model.call_kwargs[2].get("structured_json") is False
    assert "ACTUAL INITIAL PROJECT INSPECTION RESULT" in model.calls[0][-1]["content"]


def test_read_project_file_rejects_model_generated_line_arrays(tmp_path):
    _project(tmp_path)
    environment = ExecutionEnvironment(tmp_path)

    with pytest.raises(ValueError, match="Unexpected argument.*lines"):
        environment.execute(
            "read_project_file",
            {"path": "src/oblivion/sample.py", "lines": list(range(1, 500))},
            object(),
        )


def test_read_project_file_accepts_only_path_and_returns_bounded_content(tmp_path):
    _project(tmp_path)
    environment = ExecutionEnvironment(tmp_path)

    result = environment.execute(
        "read_project_file", {"path": "src/oblivion/sample.py"}, object(),
    )

    assert result == {"path": "src/oblivion/sample.py", "content": "VALUE = 42\n"}
