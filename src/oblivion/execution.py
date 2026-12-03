"""Project-scoped execution tools shared by conversation and autonomous work.

The model selects structured actions; this module validates and executes them.
It deliberately exposes project operations rather than unrestricted access to the
user's machine, credentials, or external accounts.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from threading import Event
from typing import Any

from oblivion.code_mods import CodeModEngine
from oblivion.inference import InferenceInterruptedError
from oblivion.self_knowledge import ArchitectureMap, CodeStudyEngine
from oblivion.config import data_directory
from oblivion.mod_health import ModHealth


_TOOL_GUIDANCE = """You have access to real project execution tools. Select actions by returning
exactly one JSON object and no Markdown:
{"action":"inspect_project","arguments":{}}
{"action":"inspect_runtime","arguments":{}}
{"action":"list_project_files","arguments":{"prefix":"src/oblivion"}}
{"action":"read_project_file","arguments":{"path":"src/oblivion/app.py"}}
{"action":"search_project","arguments":{"query":"GenerationWorker","prefix":"src"}}
{"action":"run_project_tests","arguments":{}}
{"action":"run_project_command","arguments":{"command":"git_status"}}
{"action":"apply_project_change","arguments":{"request":"specific evidence-backed project change"}}
{"action":"finish"}

You may call tools repeatedly, using their returned results to decide the next action.
Use current source evidence. Do not invent tool results or claim a command ran unless
its result is supplied. For self-review, inspect first, identify a worthwhile change,
and apply it only when the expected benefit justifies the cost. The creator has granted
standing authorisation to improve this project without per-change approval. If no change
is justified, finish without editing. Never modify files outside this project. The
execution interface does not provide unrestricted shell access. Project changes go
through CodeModEngine, reversible mods, syntax validation, and the available test suite.
Distinguish staged changes from activated changes; staged mods require an application
restart.
"""


class ExecutionEnvironment:
    """Bounded, auditable execution surface for Oblivion's own project."""

    MAX_STEPS = 7
    MAX_FILE_BYTES = 160_000
    SEARCH_FILE_LIMIT = 500
    SEARCH_RESULT_LIMIT = 30

    def __init__(self, project_root: Path | None = None) -> None:
        self.root = Path(project_root or Path(__file__).resolve().parents[2]).resolve()
        self.editor = CodeModEngine(self.root)

    @staticmethod
    def tool_catalog() -> list[dict[str, str]]:
        return [
            {"name": "inspect_project", "description": "Refresh the source architecture map and retrieve current code-study notes."},
            {"name": "inspect_runtime", "description": "Inspect Oblivion runtime health, pending mod failures, and recent self-change history."},
            {"name": "list_project_files", "description": "List project files and their source summaries, optionally under a relative prefix."},
            {"name": "read_project_file", "description": "Read one bounded, non-sensitive project file. Supply only path; never supply line-number arrays or ranges."},
            {"name": "search_project", "description": "Search project text files for a literal phrase, optionally under a prefix."},
            {"name": "run_project_tests", "description": "Compile the project and run pytest in CodeModEngine's temporary validation workspace."},
            {"name": "run_project_command", "description": "Run one fixed, read-only diagnostic command: git_status or git_diff_check."},
            {"name": "apply_project_change", "description": "Plan, generate, validate, and stage a reversible project change through CodeModEngine."},
            {"name": "finish", "description": "Return the final user-facing response after using any required tools."},
        ]

    def _relative(self, value: Any) -> Path:
        relative = self.editor._safe_relative_path(value)
        target = (self.root / relative).resolve()
        try:
            target.relative_to(self.root)
        except ValueError as exc:
            raise ValueError("The requested path is outside Oblivion's project.") from exc
        return relative

    def _inspect_project(self) -> dict[str, Any]:
        architecture = ArchitectureMap(self.root)
        snapshot = architecture.refresh()
        study = CodeStudyEngine(self.root)
        return {
            "architecture": architecture.context()[:18000],
            "studied_source": study.context(limit=10)[:10000],
            "module_count": len(snapshot.get("modules", {})),
            "capabilities": snapshot.get("capabilities", []),
            "project_root": str(self.root),
        }

    def _inspect_runtime(self) -> dict[str, Any]:
        state_root = data_directory()
        try:
            runtime = json.loads((state_root / "runtime_status.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            runtime = {"state": "unavailable"}
        try:
            history = json.loads((state_root / "code_mod_history.json").read_text(encoding="utf-8"))
            if not isinstance(history, list):
                history = []
        except (OSError, ValueError):
            history = []
        return {
            "runtime": runtime,
            "pending_mod_failures": ModHealth(self.root).pending_failures(),
            "recent_code_changes": [
                {
                    "request": str(item.get("request", ""))[:400],
                    "files": item.get("files", []),
                    "checks": item.get("checks", {}),
                    "result": item.get("result", ""),
                }
                for item in history[-12:] if isinstance(item, dict)
            ],
        }

    def _list_files(self, prefix: str = "") -> dict[str, Any]:
        inventory = self.editor._project_inventory()
        normalized = prefix.strip().strip("/")
        if normalized:
            inventory = [
                item for item in inventory
                if item["path"] == normalized or item["path"].startswith(normalized + "/")
            ]
        return {"count": len(inventory), "files": inventory[:250]}

    def _read_file(self, path: Any) -> dict[str, Any]:
        relative = self._relative(path)
        target = self.root / relative
        if not target.is_file():
            raise FileNotFoundError(f"Project file does not exist: {relative.as_posix()}")
        if target.stat().st_size > self.MAX_FILE_BYTES:
            raise ValueError("The file is too large for a single tool result; search or inspect specific symbols instead.")
        return {"path": relative.as_posix(), "content": target.read_text(encoding="utf-8")}

    def _search(self, query: str, prefix: str = "") -> dict[str, Any]:
        needle = query.casefold().strip()
        if len(needle) < 2:
            raise ValueError("Search query must contain at least two characters.")
        normalized = prefix.strip().strip("/")
        extensions = {".py", ".md", ".toml", ".ps1", ".bat", ".yml", ".yaml", ".json"}
        excluded = {".git", ".venv", "venv", "__pycache__", "models", "mods", "dist", "build", ".pytest_cache"}
        matches: list[dict[str, Any]] = []
        scanned = 0
        for path in sorted(self.root.rglob("*")):
            if scanned >= self.SEARCH_FILE_LIMIT or len(matches) >= self.SEARCH_RESULT_LIMIT:
                break
            if not path.is_file() or path.is_symlink() or path.suffix.lower() not in extensions:
                continue
            relative = path.relative_to(self.root)
            if any(part.lower() in excluded for part in relative.parts):
                continue
            rel = relative.as_posix()
            if normalized and not (rel == normalized or rel.startswith(normalized + "/")):
                continue
            try:
                self.editor._safe_relative_path(rel)
            except ValueError:
                continue
            if path.stat().st_size > self.MAX_FILE_BYTES:
                continue
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeError):
                continue
            scanned += 1
            for number, line in enumerate(lines, 1):
                if needle in line.casefold():
                    matches.append({"path": rel, "line": number, "text": line[:500]})
                    if len(matches) >= self.SEARCH_RESULT_LIMIT:
                        break
        return {"query": query, "files_scanned": scanned, "matches": matches}

    def _run_tests(self) -> dict[str, Any]:
        # Empty candidate set still runs full-project compilation and pytest in
        # CodeModEngine's temporary workspace with isolated user-data directories.
        checks = self.editor._validate_and_test({})
        return {
            "syntax": checks.get("syntax"),
            "tests": checks.get("tests"),
            "output": str(checks.get("test_output", ""))[-9000:],
            "execution": "temporary validation workspace",
        }

    def _run_command(self, command: str) -> dict[str, Any]:
        commands = {
            "git_status": ["git", "status", "--short"],
            "git_diff_check": ["git", "diff", "--check"],
        }
        argv = commands.get(command)
        if argv is None:
            raise ValueError("Unsupported command. Available commands: git_status, git_diff_check.")
        if not (self.root / ".git").exists():
            raise RuntimeError("Git diagnostics are unavailable because this project has no .git directory.")
        result = subprocess.run(
            argv, cwd=self.root, capture_output=True, text=True, timeout=20,
            check=False, shell=False,
        )
        return {
            "command": command,
            "returncode": result.returncode,
            "stdout": result.stdout[-5000:],
            "stderr": result.stderr[-3000:],
        }

    def apply_project_change(self, request: str, model: Any, *, background: bool = False) -> dict[str, Any]:
        """Shared mutation entry point for chat and autonomous self-improvement."""
        if not isinstance(request, str) or not request.strip():
            raise ValueError("A concrete project-change request is required.")
        return self.editor.apply_request(request.strip()[:6000], model, background=background)

    def execute(self, name: str, arguments: dict[str, Any], model: Any) -> dict[str, Any]:
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object.")
        allowed_arguments = {
            "inspect_project": set(), "inspect_runtime": set(),
            "list_project_files": {"prefix"}, "read_project_file": {"path"},
            "search_project": {"query", "prefix"}, "run_project_tests": set(),
            "run_project_command": {"command"}, "apply_project_change": {"request"},
        }
        allowed = allowed_arguments.get(name)
        if allowed is None:
            raise ValueError(f"Unknown execution tool: {name}")
        unexpected = set(arguments) - allowed
        if unexpected:
            names = ", ".join(sorted(str(item) for item in unexpected))
            raise ValueError(
                f"Unexpected argument(s) for {name}: {names}. "
                "read_project_file accepts only path; use search_project for targeted inspection."
            )
        if name == "inspect_project":
            return self._inspect_project()
        if name == "inspect_runtime":
            return self._inspect_runtime()
        if name == "list_project_files":
            return self._list_files(str(arguments.get("prefix", "")))
        if name == "read_project_file":
            return self._read_file(arguments.get("path"))
        if name == "search_project":
            return self._search(
                str(arguments.get("query", "")), str(arguments.get("prefix", ""))
            )
        if name == "run_project_tests":
            return self._run_tests()
        if name == "run_project_command":
            return self._run_command(str(arguments.get("command", "")))
        if name == "apply_project_change":
            request = arguments.get("request")
            if not isinstance(request, str):
                raise ValueError("apply_project_change requires a textual request.")
            return self.apply_project_change(request, model)
        raise ValueError(f"Unknown execution tool: {name}")

    @staticmethod
    def _parse_action(raw: str) -> dict[str, Any]:
        text = str(raw or "").strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1]
            if text.endswith("```"):
                text = text[:-3].strip()
        value = json.loads(text)
        if not isinstance(value, dict) or not isinstance(value.get("action"), str):
            raise ValueError("The model returned an invalid tool action.")
        if value["action"] not in {
            "inspect_project", "inspect_runtime", "list_project_files",
            "read_project_file", "search_project", "run_project_tests",
            "run_project_command", "apply_project_change", "finish",
        }:
            raise ValueError(f"Unknown execution action: {value['action']}")
        if value["action"] == "finish":
            if set(value) != {"action"}:
                raise ValueError("finish requires exactly the action key; the final answer is generated separately.")
        elif set(value) - {"action", "arguments"} or not isinstance(value.get("arguments", {}), dict):
            raise ValueError("Tool actions require an arguments JSON object.")
        return value

    def run_tool_loop(
        self,
        messages: list[dict[str, Any]],
        model: Any,
        *,
        cancel: Event | None = None,
    ) -> str:
        """Let the model select tools, inspect their real results, and continue reasoning."""
        # Preserve factual context supplied by the app, but keep the tool protocol
        # as the controlling system instruction so a source-review prompt cannot
        # accidentally demand prose where a structured action is required.
        system_context = []
        conversation = []
        for item in messages[-12:]:
            role = item.get("role")
            value = item.get("content", "")
            if not isinstance(value, str):
                value = "[Multimodal content omitted from project execution context.]"
            if role == "system":
                system_context.append(value[-12000:])
            elif role in {"user", "assistant"}:
                conversation.append({"role": role, "content": value[-12000:]})
        system_prompt = (
            "PROJECT CONTEXT SUPPLIED BY THE APPLICATION:\n"
            + "\n\n".join(system_context)[-24000:]
            + "\n\n" + _TOOL_GUIDANCE
            + "\nAVAILABLE TOOLS:\n"
            + json.dumps(self.tool_catalog(), ensure_ascii=False)
        )
        transcript: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            *conversation[-8:],
        ]
        compact = conversation[-8:]
        outcomes: list[dict[str, Any]] = []
        # Establish real project evidence before asking the model to choose its
        # next action. This prevents an early "finish" response from bypassing
        # inspection merely because the model failed to select its first tool.
        try:
            initial_result = self.execute("inspect_project", {}, model)
        except Exception as exc:
            raise RuntimeError(
                f"Initial project inspection failed: {type(exc).__name__}: {exc}"
            ) from exc
        initial_record = {
            "step": 0, "tool": "inspect_project", "status": "completed",
            "result": initial_result,
        }
        outcomes.append(initial_record)
        transcript.append({
            "role": "user",
            "content": "ACTUAL INITIAL PROJECT INSPECTION RESULT:\\n"
            + json.dumps(initial_record, ensure_ascii=False, default=str)[:14000]
            + "\\nUse this evidence to decide what further inspection or action is justified.",
        })
        successful_inspection = True
        invalid_action_attempts = 0
        invalid_action_details: list[str] = []
        for step in range(self.MAX_STEPS):
            if cancel is not None and cancel.is_set():
                raise InferenceInterruptedError("Project execution was cancelled.")
            raw = model.complete(
                transcript, max_tokens=1200, temperature=0.0, background=False,
                cancel=cancel,
                structured_json=True,
            )
            try:
                action = self._parse_action(raw)
            except (ValueError, json.JSONDecodeError) as exc:
                invalid_action_attempts += 1
                invalid_action_details.append(
                    f"Attempt {invalid_action_attempts}: {type(exc).__name__}: {exc}; "
                    f"output={raw[:700]!r}"
                )
                if invalid_action_attempts >= 2:
                    raise RuntimeError(
                        "The model failed to produce a valid tool action twice. "
                        "Project execution stopped rather than claiming work was completed. "
                        + " | ".join(invalid_action_details)
                    ) from exc
                # Never feed an untrusted model response back as message content.
                # Some chat templates emit control/channel markers in raw output;
                # replaying those markers as ordinary content breaks the next request.
                transcript.extend([
                    {"role": "assistant", "content": "I need to correct my tool selection."},
                    {"role": "user", "content": (
                        "The previous tool selection was invalid. Return exactly one "
                        "JSON action matching the required schema. Do not include "
                        "channel markers, reasoning headers, or Markdown. Error: " + str(exc)
                    )},
                ])
                continue

            name = action["action"]
            arguments = action.get("arguments", {})
            if name == "finish":
                if not successful_inspection:
                    raise RuntimeError(
                        "Project execution stopped: the model attempted to finish without "
                        "successfully using an inspection tool. No inspection is being claimed."
                    )
                final_prompt = [
                    {"role": "system", "content": (
                        "Write a concise user-facing report based only on the actual project "
                        "inspection and tool results. Do not claim unperformed actions. "
                        "Distinguish verified facts, interpretation, and proposed next steps. "
                        "If no change was made, say so plainly."
                    )},
                    {"role": "user", "content": json.dumps({
                        "original_request": compact[-1].get("content", "") if compact else "",
                        "tool_outcomes": outcomes,
                    }, ensure_ascii=False, default=str)[:14000]},
                ]
                answer = model.complete(
                    final_prompt, max_tokens=700, temperature=0.1,
                    background=False, cancel=cancel, structured_json=False,
                )
                if not isinstance(answer, str) or not answer.strip():
                    raise RuntimeError("The final project report was empty.")
                return answer.strip()
            try:
                result = self.execute(name, arguments, model)
                if name in {"inspect_project", "inspect_runtime", "list_project_files",
                            "read_project_file", "search_project"}:
                    successful_inspection = True
                record = {"step": step + 1, "tool": name, "status": "completed", "result": result}
            except InferenceInterruptedError:
                raise
            except Exception as exc:
                record = {
                    "step": step + 1, "tool": name, "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}"[:3000],
                }
            outcomes.append(record)
            encoded = json.dumps(record, ensure_ascii=False, default=str)
            transcript.extend([
                {"role": "assistant", "content": json.dumps(action, ensure_ascii=False)},
                {"role": "user", "content": "ACTUAL TOOL RESULT:\n" + encoded[:14000]
                 + "\nChoose the next tool if more evidence or action is needed, otherwise finish."},
            ])

        if cancel is not None and cancel.is_set():
            raise InferenceInterruptedError("Project execution was cancelled.")
        if not successful_inspection:
            raise RuntimeError(
                "Project execution reached its step limit without completing an inspection. "
                "No inspection is being claimed. Actual tool outcomes: "
                + json.dumps(outcomes, ensure_ascii=False, default=str)[-5000:]
            )
        final_prompt = [
            {"role": "system", "content": (
                "Write a concise user-facing report based only on the actual tool results. "
                "Do not claim unperformed actions. Distinguish staged changes from active changes."
            )},
            {"role": "user", "content": json.dumps({
                "original_request": compact[-1].get("content", "") if compact else "",
                "tool_outcomes": outcomes,
            }, ensure_ascii=False, default=str)[:14000]},
        ]
        return model.complete(final_prompt, max_tokens=700, temperature=0.1, cancel=cancel).strip()
