"""Project-wide, reversible code editing for Oblivion.

Generated changes are staged as mods, syntax-checked, and tested in a temporary
project copy before they are committed to the local mods overlay.
"""
from __future__ import annotations

import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path, PurePosixPath
from typing import Any

from oblivion.config import Settings, data_directory
from oblivion.self_knowledge import ArchitectureMap


_RESERVED_DIRS = {
    ".git", ".venv", "venv", "__pycache__", "models", "mods", "dist", "build",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", ".delete", ".oblivion-local-overrides",
    ".oblivion-mod-bases",
}
_MAX_SOURCE_BYTES = 400_000
_PROTECTED_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".sqlite", ".db", ".gguf", ".exe", ".dll"}


def is_code_change_request(text: str) -> bool:
    """Recognise explicit software-change requests, not personal discussion."""
    action = re.search(
        r"\b(change|modify|update|redesign|add|remove|delete|drop|move|resize|make|"
        r"put|place|replace|rework|simplify|implement|build|create|fix|repair|restore|"
        r"rewrite|refactor|extend|improve|integrate|support|enable|expand|"
        r"enhance|upgrade|teach|equip|give|allow|develop|code)\b",
        text, re.IGNORECASE,
    )
    # These are concrete project anchors. Broad concepts such as identity,
    # memory, personality, or relationships are deliberately insufficient.
    project_target = re.search(
        r"\b(oblivion|code|codebase|code editor|self[- ]?edit|project|application|"
        r"app|module|config|configuration|architecture|inference|storage|database|"
        r"settings|launcher|updater|worker|test suite|tests|ui|interface|window|"
        r"button|panel|toolbar|sidebar|transcript|composer|layout|theme|font|"
        r"plugin|mods?|overrides?|efficien(?:t|cy)|performance|latency|"
        r"response time|inference speed|generation speed)\b",
        text, re.IGNORECASE,
    )
    # Retain the established natural-language shorthand for asking Oblivion
    # to improve her own conversational capabilities.
    companion_target = re.search(
        r"\b(her|you|your)\b.{0,80}\b(remember|recall|learn|reason|research|"
        r"browse|speak|listen|see|code|build|develop|equip|improve|extend)\b|"
        r"\b(remember|recall|learn|reason|code|build|develop|equip|improve|extend)\b.{0,80}"
        r"\b(conversations|context|better|more accurately|herself|yourself)\b|"
        r"\b(build|develop|code|equip)\s+(?:her|you)\b",
        text, re.IGNORECASE,
    )
    # Inspection and evaluation verbs are read-only. They must never enter
    # CodeModEngine or its automatic repair path unless an explicit change
    # verb is also present in the request.
    read_only = re.search(
        r"\\b(inspect|review|audit|analyse|analyze|identify|assess|evaluate|"
        r"examine|trace|explain|describe|compare|find)\\b",
        text, re.IGNORECASE,
    )
    if read_only and not action:
        return False
    return bool(action and (project_target or companion_target))


def resolve_code_change_request(messages: list[dict[str, str]]) -> str | None:
    """Resolve explicit requests and clear acceptances of a concrete prior proposal."""
    latest_user = next(
        (str(item.get("content", "")) for item in reversed(messages)
         if item.get("role") == "user"),
        "",
    )
    if is_code_change_request(latest_user):
        return latest_user
    acceptance = re.fullmatch(
        r"\s*(yeah(?:,?\s+let'?s)?|yes|yep|sure|let'?s do (?:it|that)|do it|go ahead|proceed|"
        r"please do|sounds good)\s*[.!]*\s*",
        latest_user, re.IGNORECASE,
    )
    if not acceptance:
        return None
    previous_assistant = next(
        (str(item.get("content", "")) for item in reversed(messages[:-1])
         if item.get("role") == "assistant"),
        "",
    )
    proposal_markers = (
        "intent classification", "conversational reasoning",
        "personal disclosures", "respond to the actual meaning",
    )
    if all(marker in previous_assistant.casefold() for marker in proposal_markers[:2]):
        return (
            "Implement the two changes proposed in the immediately preceding assistant "
            "message: improve code-change intent classification so personal disclosures "
            "do not trigger project edits, and improve conversational response guidance "
            "so Oblivion engages with the specific meaning and details of personal disclosures."
        )
    return None


def is_ui_change_request(text: str) -> bool:
    """Backward-compatible alias for older callers and tests."""
    return is_code_change_request(text)


def _parse_json(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("The model did not return a JSON object.")
    value = json.loads(text[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("The model returned an invalid response.")
    return value


class CodeModEngine:
    """Plan and apply project-wide source changes through reversible mods."""

    def __init__(self, project_root: Path | None = None) -> None:
        self.project_root = Path(project_root or Path(__file__).resolve().parents[2]).resolve()

    def _safe_relative_path(self, value: str) -> Path:
        if not isinstance(value, str) or not value.strip() or "\\" in value:
            raise ValueError("The proposed file path is invalid.")
        pure = PurePosixPath(value)
        if (pure.is_absolute() or not pure.parts
                or any(part in {"", ".", ".."} for part in pure.parts)
                or ":" in pure.parts[0]):
            raise ValueError(f"Refusing unsafe project path: {value!r}")
        if any(part.lower() in _RESERVED_DIRS for part in pure.parts):
            raise ValueError(f"Refusing to edit a protected runtime directory: {value}")
        protected_components = any(
            part.lower().startswith(".oblivion-")
            or part.lower() == ".env"
            or (part.lower().startswith(".env.") and part.lower() != ".env.example")
            or part.lower() in {"secrets", "credentials", "id_rsa", "id_ed25519"}
            for part in pure.parts
        )
        if protected_components or Path(pure.parts[-1]).suffix.lower() in _PROTECTED_SUFFIXES:
            raise ValueError(f"Refusing to edit local runtime or secret material: {value}")
        relative = Path(*pure.parts)
        destination = self.project_root / relative
        mod_destination = self.project_root / "mods" / relative
        checked_paths = (destination, mod_destination)
        for candidate in checked_paths:
            if candidate.is_symlink() or any(
                parent.is_symlink() for parent in candidate.parents
                if parent != self.project_root.parent
            ):
                raise ValueError(f"Refusing to follow a symbolic link: {value}")
        try:
            destination.resolve().relative_to(self.project_root)
        except ValueError as exc:
            raise ValueError(f"Path escapes the project: {value}") from exc
        return relative

    def _project_inventory(self) -> list[dict[str, str]]:
        inventory = []
        for path in sorted(self.project_root.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            relative = path.relative_to(self.project_root)
            if any(part.lower() in _RESERVED_DIRS for part in relative.parts):
                continue
            if relative.parts[0].startswith(".oblivion-"):
                continue
            protected_components = any(
                part.lower() == ".env"
                or (part.lower().startswith(".env.") and part.lower() != ".env.example")
                or part.lower() in {"secrets", "credentials", "id_rsa", "id_ed25519"}
                for part in relative.parts
            )
            if protected_components or path.suffix.lower() in _PROTECTED_SUFFIXES:
                continue
            if path.stat().st_size > _MAX_SOURCE_BYTES:
                continue
            try:
                sample = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                continue
            first_line = next((line.strip() for line in sample.splitlines() if line.strip()), "")
            symbols: list[str] = []
            if path.suffix == ".py":
                try:
                    import ast
                    tree = ast.parse(sample)
                    if any(isinstance(node, (ast.Import, ast.ImportFrom)) for node in tree.body):
                        symbols.append("__imports__")
                    for node in tree.body:
                        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                            symbols.append(node.name)
                            if isinstance(node, ast.ClassDef):
                                symbols.extend(
                                    f"{node.name}.{child.name}"
                                    for child in node.body
                                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                                )
                        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                            symbols.extend(
                                target.id for target in targets if isinstance(target, ast.Name)
                            )
                except SyntaxError:
                    symbols.append("[parse error]")
            inventory.append({
                "path": relative.as_posix(),
                "summary": first_line[:180],
                "symbols": symbols,
                "bytes": str(path.stat().st_size),
            })
        return inventory

    def _effective_content(self, relative: Path) -> str | None:
        upstream = self.project_root / relative
        override = self.project_root / "mods" / relative
        selected = override if override.is_file() else upstream
        if not selected.is_file():
            return None
        if selected.stat().st_size > _MAX_SOURCE_BYTES:
            raise ValueError(f"File is too large to safely edit: {relative.as_posix()}")
        return selected.read_text(encoding="utf-8")

    @staticmethod
    def _node_source(source: str, node: Any) -> str:
        lines = source.splitlines(keepends=True)
        return "".join(lines[node.lineno - 1:node.end_lineno])

    def _source_context(self, relative: Path, source: str, focus: list[str]) -> str:
        if relative.suffix != ".py":
            if len(source) > 24_000:
                raise ValueError(
                    f"{relative.as_posix()} is too large for a single text edit. "
                    "Select a smaller section or split the change into separate files."
                )
            return source
        import ast
        tree = ast.parse(source, filename=str(relative))
        selected: list[str] = []
        docstring = ast.get_docstring(tree)
        if docstring:
            selected.append(f"MODULE DOCSTRING:\n{docstring}")
        imports = [
            self._node_source(source, node)
            for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
        ]
        if imports:
            selected.append("MODULE IMPORTS:\n" + "".join(imports))
        matched: set[str] = set()
        for requested in focus:
            found = requested == "__imports__" and bool(imports)
            if requested == "__imports__" and found:
                matched.add(requested)
            for node in tree.body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    if node.name == requested:
                        selected.append(f"SYMBOL {requested} (line {node.lineno}):\n"
                                        + self._node_source(source, node))
                        matched.add(requested)
                        found = True
                    elif isinstance(node, ast.ClassDef) and requested.startswith(node.name + "."):
                        member_name = requested.split(".", 1)[1]
                        for child in node.body:
                            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name == member_name:
                                selected.append(
                                    f"SYMBOL {requested} (line {child.lineno}):\n"
                                    + self._node_source(source, child)
                                )
                                matched.add(requested)
                                found = True
                elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    if any(isinstance(target, ast.Name) and target.id == requested for target in targets):
                        selected.append(
                            f"SYMBOL {requested} (line {node.lineno}):\n"
                            + self._node_source(source, node)
                        )
                        matched.add(requested)
                        found = True
            if not found:
                raise ValueError(
                    f"The planned symbol {requested!r} was not found in {relative.as_posix()}."
                )
        if not focus:
            raise ValueError(
                f"The plan must identify specific functions, classes, or constants in "
                f"{relative.as_posix()} so large modules can be edited without truncating context."
            )
        return "\n\n".join(selected)

    def _architecture_context(self, paths: list[Path]) -> tuple[str, dict[str, Any]]:
        architecture = ArchitectureMap(self.project_root)
        architecture.refresh()
        modules = []
        for path in paths:
            if path.suffix == ".py" and path.parts[:2] == ("src", "oblivion"):
                module = ".".join(path.with_suffix("").parts[2:])
                if module.endswith(".__init__"):
                    module = module[:-9]
                if module:
                    modules.append(module)
        impact = architecture.impact(modules) if modules else {
            "changed_modules": [], "required_modules": [],
            "dependent_modules": [], "critical_modules_affected": [],
            "unknown_modules": [],
        }
        return architecture.context(), impact

    def _plan(self, request: str, model: Any, inventory: list[dict[str, str]],
              architecture_context: str, *, background: bool = False) -> list[dict[str, Any]]:
        prompt = (
            "Choose every project file that must be created or changed to fulfil the user's "
            "explicit request. You may edit any application module, tests, configuration, "
            "documentation, or launcher file when technically necessary. Do not confine "
            "yourself to UI code. Prefer the smallest coherent set, but do not omit required "
            "cross-module changes or tests. You may add or remove project files when required. "
            "Return JSON only: {\"files\":[{\"path\":\"src/oblivion/example.py\","
            "\"action\":\"update\",\"focus\":[\"Class.method\"],"
            "\"reason\":\"...\"}]}. For Python updates, focus must name the exact "
            "existing class, function, class.method, or module constant to inspect and edit. "
            "Use action update to edit, create to add, and delete to remove files. Paths must be "
            "project-relative, use forward slashes, and must not point into mods/, models/, "
            "virtual environments, caches, or user data. If no code change is actually "
            "required, return an empty files array. Never invent existing files."
        )
        raw = model.complete(
            [
                {"role": "system", "content": prompt},
                {"role": "user", "content": (
                    f"USER REQUEST:\n{request}\n\nARCHITECTURE AND CAPABILITIES:\n"
                    f"{architecture_context}\n\nPROJECT FILE INVENTORY:\n"
                    + json.dumps(inventory, ensure_ascii=False)
                )},
            ],
            max_tokens=1600, temperature=0.0, background=background,
        )
        files = _parse_json(raw).get("files")
        if not isinstance(files, list):
            raise ValueError("The model did not return a valid file plan.")
        plan: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in files:
            if not isinstance(item, dict):
                raise ValueError("The file plan contains an invalid entry.")
            path = self._safe_relative_path(item.get("path"))
            key = path.as_posix()
            action = item.get("action")
            if action not in {"create", "update", "delete"}:
                raise ValueError(f"Unsupported file operation for {key}: {action}")
            target = self.project_root / path
            exists = target.is_file() or (self.project_root / "mods" / path).is_file()
            if action in {"update", "delete"} and not exists:
                raise ValueError(f"Cannot {action} a file that does not exist: {key}")
            if action == "create" and exists:
                raise ValueError(f"Cannot create a file that already exists: {key}")
            if key in seen:
                raise ValueError(f"The file plan contains a duplicate path: {key}")
            seen.add(key)
            focus = item.get("focus", [])
            if not isinstance(focus, list) or any(not isinstance(name, str) for name in focus):
                raise ValueError(f"The file plan has invalid focus symbols for {key}.")
            if action == "update" and path.suffix == ".py" and not focus:
                raise ValueError(f"The file plan must identify symbols to edit in {key}.")
            plan.append({
                "path": key,
                "action": action,
                "focus": focus,
                "reason": str(item.get("reason", ""))[:500],
            })
        if not plan:
            raise ValueError("The model determined that no project files need changing.")
        return plan

    def _generate_file(self, request: str, entry: dict[str, Any], existing: str | None,
                       architecture_context: str, impact: dict[str, Any],
                       plan: list[dict[str, Any]], completed: dict[str, str],
                       model: Any, *, background: bool = False) -> str:
        path = Path(entry["path"])
        if existing is None:
            instruction = (
                "Create one complete new project file for the requested implementation. "
                "Return JSON only: {\"content\":\"complete file contents\"}. "
                "Do not use placeholders or pseudocode. Escape newlines and quotes as valid JSON."
            )
            context = {
                "request": request, "target_file": entry, "full_file_plan": plan,
                "architecture": architecture_context, "dependency_impact": impact,
                "already_generated_files": completed,
            }
            raw = model.complete(
                [
                    {"role": "system", "content": instruction},
                    {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
                ],
                max_tokens=1800, temperature=0.1, background=background,
            )
            content = _parse_json(raw).get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError(f"The model returned no contents for new file {entry['path']}.")
            return content

        relevant_source = self._source_context(path, existing, entry.get("focus", []))
        instruction = (
            "You are Oblivion's software engineer. Make the requested change to this existing "
            "project file without rewriting unrelated code. Return JSON only in this shape: "
            "{\"edits\":[{\"old\":\"exact existing text\","
            "\"new\":\"replacement text\"}]}. Each old value must be copied exactly "
            "from the supplied source excerpts and must occur exactly once in the full file. "
            "Use multiple small, non-overlapping edits when needed, including import changes. "
            "Do not return the whole file. Do not invent context outside the supplied excerpts. "
            "Preserve unrelated behaviour, signatures, and data contracts unless the request "
            "requires changing them. Do not leave TODO placeholders or pseudocode. JSON-escape "
            "newlines and quotes. Never emit Markdown fences."
        )
        context = {
            "request": request,
            "target_file": entry,
            "full_file_plan": plan,
            "architecture": architecture_context,
            "dependency_impact": impact,
            "relevant_existing_source": relevant_source,
            "already_generated_files": completed,
        }
        raw = model.complete(
            [
                {"role": "system", "content": instruction},
                {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
            ],
            max_tokens=1800, temperature=0.1, background=background,
        )
        edits = _parse_json(raw).get("edits")
        if not isinstance(edits, list) or not edits:
            raise ValueError(f"The model returned no source edits for {entry['path']}.")
        updated = existing
        for edit in edits:
            if not isinstance(edit, dict):
                raise ValueError(f"An edit for {entry['path']} is malformed.")
            old, new = edit.get("old"), edit.get("new")
            if not isinstance(old, str) or not old or not isinstance(new, str):
                raise ValueError(f"An edit for {entry['path']} has invalid old/new text.")
            occurrences = updated.count(old)
            if occurrences != 1:
                raise ValueError(
                    f"An edit anchor for {entry['path']} matched {occurrences} times; "
                    "the source was left unchanged."
                )
            updated = updated.replace(old, new, 1)
        return updated

    def _validate_and_test(self, changes: dict[Path, str | None]) -> dict[str, Any]:
        python_files = [
            path for path, content in changes.items()
            if content is not None and path.suffix == ".py"
        ]
        for relative in python_files:
            source = changes[relative]
            compile(source, str(relative), "exec")
        for relative, content in changes.items():
            if content is None:
                continue
            if relative.suffix.lower() == ".json":
                json.loads(content)
            elif relative.suffix.lower() == ".toml":
                tomllib.loads(content)

        powershell_files = [
            path for path, content in changes.items()
            if content is not None and path.suffix.lower() == ".ps1"
        ]
        powershell = shutil.which("pwsh") or shutil.which("powershell")
        if powershell_files and powershell:
            for relative in powershell_files:
                with tempfile.NamedTemporaryFile(
                    mode="w", suffix=".ps1", encoding="utf-8", delete=False
                ) as handle:
                    handle.write(changes[relative])
                    candidate = Path(handle.name)
                try:
                    escaped = str(candidate).replace("'", "''")
                    command = (
                        "$tokens=$null; $errors=$null; "
                        f"[System.Management.Automation.Language.Parser]::ParseFile('{escaped}',"
                        "[ref]$tokens,[ref]$errors) | Out-Null; "
                        "if ($errors.Count -gt 0) { "
                        "$errors | ForEach-Object { Write-Output $_.Message }; exit 1 }"
                    )
                    parsed = subprocess.run(
                        [powershell, "-NoProfile", "-NonInteractive", "-Command", command],
                        capture_output=True, text=True, timeout=30, check=False,
                    )
                    if parsed.returncode != 0:
                        raise SyntaxError(
                            f"PowerShell syntax validation failed for {relative}: "
                            + (parsed.stdout + parsed.stderr)[-4000:]
                        )
                finally:
                    candidate.unlink(missing_ok=True)

        with tempfile.TemporaryDirectory(prefix="oblivion-code-check-") as temporary:
            workspace = Path(temporary) / "project"
            ignored = shutil.ignore_patterns(
                ".git", ".venv", "venv", "__pycache__", "models", "mods",
                "dist", "build", ".pytest_cache", ".oblivion-*", ".env", ".env.*",
                "secrets", "credentials", "*.pem", "*.key", "*.p12", "*.pfx",
                "*.sqlite", "*.db", "*.gguf",
            )
            shutil.copytree(self.project_root, workspace, ignore=ignored)
            for relative, content in changes.items():
                target = workspace / relative
                if content is None:
                    target.unlink(missing_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(content, encoding="utf-8")

            # Compile the complete staged Python project, not only the edited files.
            for candidate in workspace.rglob("*.py"):
                py_compile.compile(str(candidate), doraise=True)

            env = os.environ.copy()
            env["PYTHONPATH"] = str(workspace / "src") + os.pathsep + env.get("PYTHONPATH", "")
            isolated_home = Path(temporary) / "home"
            isolated_temp = Path(temporary) / "temp"
            env["LOCALAPPDATA"] = str(Path(temporary) / "localappdata")
            env["APPDATA"] = str(Path(temporary) / "appdata")
            env["HOME"] = str(isolated_home)
            env["USERPROFILE"] = str(isolated_home)
            env["TEMP"] = str(isolated_temp)
            env["TMP"] = str(isolated_temp)
            env["XDG_DATA_HOME"] = str(Path(temporary) / "xdg-data")
            env["XDG_CONFIG_HOME"] = str(Path(temporary) / "xdg-config")
            env["XDG_CACHE_HOME"] = str(Path(temporary) / "xdg-cache")
            for key in (
                "LOCALAPPDATA", "APPDATA", "HOME", "TEMP", "XDG_DATA_HOME",
                "XDG_CONFIG_HOME", "XDG_CACHE_HOME",
            ):
                Path(env[key]).mkdir(parents=True, exist_ok=True)

            try:
                result = subprocess.run(
                    [sys.executable, "-m", "pytest", "-q"],
                    cwd=workspace, env=env, capture_output=True, text=True,
                    timeout=180, check=False,
                )
            except subprocess.TimeoutExpired:
                return {
                    "syntax": "passed",
                    "tests": "timed_out",
                    "test_output": "The project test suite exceeded 180 seconds.",
                }
            if result.returncode == 0:
                return {
                    "syntax": "passed", "tests": "passed",
                    "test_output": (result.stdout + result.stderr)[-6000:],
                }
            if result.returncode == 5 and "no tests ran" in (result.stdout + result.stderr).lower():
                return {
                    "syntax": "passed", "tests": "no_tests",
                    "test_output": (result.stdout + result.stderr)[-6000:],
                }
            if "No module named pytest" in (result.stdout + result.stderr):
                return {
                    "syntax": "passed", "tests": "unavailable",
                    "test_output": "pytest is not installed in the active environment.",
                }
            return {
                "syntax": "passed", "tests": "failed",
                "test_output": (result.stdout + result.stderr)[-10000:],
            }

    def _repair_failed_changes(
        self, request: str, plan: list[dict[str, Any]],
        changes: dict[Path, str | None], checks: dict[str, Any],
        model: Any, *, background: bool = False,
    ) -> tuple[dict[Path, str | None], str]:
        """Ask Oblivion to diagnose failing validation and repair the same planned files."""
        editable = {
            path.as_posix(): content
            for path, content in changes.items() if content is not None
        }
        if not editable:
            raise RuntimeError("Validation failed and there are no editable source files to repair.")
        prompt = (
            "You are repairing your own proposed implementation after its project validation failed. "
            "Understand the failure before changing code. Read the exact test output, identify the "
            "underlying cause, and make the smallest correction that fulfils the original request. "
            "Return a numeric confidence from 0 to 1. Only claim understood=true when confidence is "
            "at least 0.85 and the diagnosis is supported by the supplied failure evidence. "
            "Do not weaken, delete, skip, or mock tests merely to obtain a pass. Preserve the intended "
            "behaviour and existing contracts. You may only return complete replacement contents for "
            "the exact files supplied. Do not add files, remove files, or change the file set. If the "
            "failure cannot be diagnosed confidently, return {\"understood\":false,\"diagnosis\":"
            "\"...\",\"files\":[]} and do not guess. Otherwise return JSON only in this shape: "
            "{\"understood\":true,\"confidence\":0.95,\"diagnosis\":"
            "\"specific root cause\",\"files\":["
            "{\"path\":\"existing/path.py\",\"content\":\"complete corrected file\"}]}. "
            "Every supplied file must be complete, syntactically valid source. Do not use placeholders."
        )
        context = {
            "original_request": request,
            "planned_files": plan,
            "failed_validation": {
                "syntax": checks.get("syntax"),
                "tests": checks.get("tests"),
                "test_output": str(checks.get("test_output", ""))[-12000:],
            },
            "proposed_source": editable,
        }
        raw = model.complete(
            [
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
            ],
            max_tokens=5000, temperature=0.0, background=background,
        )
        result = _parse_json(raw)
        try:
            confidence = float(result.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        if result.get("understood") is not True or not 0.85 <= confidence <= 1.0:
            raise RuntimeError(
                "Oblivion could not establish a sufficiently clear diagnosis "
                f"(confidence {confidence:.2f}): "
                + str(result.get("diagnosis", "unknown cause"))[:1000]
            )
        returned = result.get("files")
        if not isinstance(returned, list):
            raise ValueError("The repair response did not contain a valid file list.")
        expected = set(editable)
        repaired: dict[Path, str | None] = {
            path: None for path, content in changes.items() if content is None
        }
        for item in returned:
            if not isinstance(item, dict):
                raise ValueError("The repair response contains a malformed file.")
            path = self._safe_relative_path(item.get("path")).as_posix()
            content = item.get("content")
            if path not in expected or path in {key.as_posix() for key in repaired}:
                raise ValueError(f"The repair attempted an unplanned or duplicate file: {path}")
            if not isinstance(content, str) or not content.strip():
                raise ValueError(f"The repair returned no complete source for {path}.")
            repaired[Path(path)] = content
        repaired_sources = {
            path.as_posix() for path, content in repaired.items() if content is not None
        }
        if repaired_sources != expected:
            raise ValueError("The repair did not account for every changed source file.")
        return repaired, str(result.get("diagnosis", "")).strip()[:1200]

    def apply_request(self, request: str, model: Any, *, background: bool = False) -> dict[str, Any]:
        inventory = self._project_inventory()
        architecture_context, _ = self._architecture_context([])
        try:
            from oblivion.mod_health import ModHealth
            pending_failures = ModHealth(self.project_root).pending_failures()
        except Exception:
            pending_failures = []
        if pending_failures:
            architecture_context += (
                "\\n\\nPENDING AUTOMATIC MOD FAILURES:\\n"
                + json.dumps(pending_failures, ensure_ascii=False, indent=2)
                + "\\nFor a normal file override, mods/<path> contains the failed implementation "
                  "and the installed project path contains the restored upstream file. A path "
                  "beginning with .delete/ is a deletion tombstone at mods/.delete/<path>, not "
                  "source code. For a failed deletion, inspect the restored target and its "
                  "dependencies, then implement a safe alternative instead of treating the "
                  "tombstone text as code."
            )
        plan = self._plan(request, model, inventory, architecture_context, background=background)

        paths = [Path(entry["path"]) for entry in plan]
        architecture_context, impact = self._architecture_context(paths)
        generated: dict[str, str | None] = {}
        for entry, relative in zip(plan, paths):
            if entry["action"] == "delete":
                generated[entry["path"]] = None
                continue
            existing = self._effective_content(relative)
            generated[entry["path"]] = self._generate_file(
                request, entry, existing, architecture_context, impact,
                plan, {key: value for key, value in generated.items() if value is not None},
                model, background=background,
            )

        changes = {Path(path): content for path, content in generated.items()}
        def validate_candidate(candidate: dict[Path, str | None]) -> dict[str, Any]:
            try:
                return self._validate_and_test(candidate)
            except Exception as exc:
                return {
                    "syntax": "failed", "tests": "failed",
                    "test_output": f"{type(exc).__name__}: {exc}"[-12000:],
                }

        checks = validate_candidate(changes)
        repair_history: list[dict[str, Any]] = []
        # A failed check is actionable feedback, not an automatic dead end.
        # Allow two evidence-led correction attempts, validating each complete
        # candidate before anything is written to the live mods overlay.
        for attempt in range(1, 3):
            if checks.get("tests") not in {"failed", "timed_out"}:
                break
            failure = {
                "attempt": attempt,
                "tests": checks.get("tests"),
                "diagnosis": "",
            }
            try:
                changes, diagnosis = self._repair_failed_changes(
                    request, plan, changes, checks, model, background=background,
                )
                failure["diagnosis"] = diagnosis or "No diagnosis supplied."
                checks = validate_candidate(changes)
                failure["result"] = checks.get("tests")
            except Exception as repair_error:
                failure["diagnosis"] = f"{type(repair_error).__name__}: {repair_error}"[:1200]
                repair_history.append(failure)
                break
            repair_history.append(failure)
        if checks.get("tests") in {"failed", "timed_out"}:
            reason = "timed out" if checks["tests"] == "timed_out" else "failed"
            attempts = len(repair_history)
            raise RuntimeError(
                f"The proposed changes were not applied because the project test suite {reason} "
                f"after {attempts} evidence-led repair attempt(s). No mods were written. "
                + str(checks.get("test_output", ""))
                + (("\\nRepair diagnosis: " + repair_history[-1]["diagnosis"])
                   if repair_history else "")
            )

        backups: dict[Path, bytes | None] = {}
        temporary_paths: list[Path] = []
        settings = Settings.load()
        previous_disabled = list(settings.disabled_mods)

        def remember(path: Path) -> None:
            if path not in backups:
                backups[path] = path.read_bytes() if path.is_file() else None

        def write_mod(path: Path, content: str) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            remember(path)
            temporary = path.with_name(path.name + ".oblivion-tmp")
            temporary_paths.append(temporary)
            temporary.write_text(content, encoding="utf-8")
            temporary.replace(path)

        changed_paths: set[str] = set()
        try:
            for relative, content in changes.items():
                mod_path = self.project_root / "mods" / relative
                deletion_marker = self.project_root / "mods" / ".delete" / relative
                if content is None:
                    write_mod(deletion_marker, "Delete this project file when the mod is enabled.\\n")
                    changed_paths.add((Path(".delete") / relative).as_posix())
                else:
                    write_mod(mod_path, content)
                    changed_paths.add(relative.as_posix())
                    if deletion_marker.exists():
                        remember(deletion_marker)
                        deletion_marker.unlink()
                        changed_paths.add((Path(".delete") / relative).as_posix())
            settings.disabled_mods = [
                item for item in settings.disabled_mods if item not in changed_paths
            ]
            if settings.disabled_mods != previous_disabled:
                settings.save()
        except Exception:
            for temporary in temporary_paths:
                temporary.unlink(missing_ok=True)
            for path, previous in reversed(list(backups.items())):
                if previous is None:
                    path.unlink(missing_ok=True)
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(previous)
            settings.disabled_mods = previous_disabled
            try:
                settings.save()
            except OSError:
                pass
            raise

        try:
            from oblivion.mod_health import ModHealth
            ModHealth(self.project_root).clear_failures([path.as_posix() for path in changes])
        except Exception:
            pass

        log_path = data_directory() / "code_mod_history.json"
        try:
            history = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
            if not isinstance(history, list):
                history = []
        except (OSError, ValueError):
            history = []
        record = {
            "request": request[:2000],
            "files": [
                {"path": path.as_posix(), "action": next(
                    item["action"] for item in plan if item["path"] == path.as_posix()
                )}
                for path in changes
            ],
            "impact": impact,
            "checks": {key: value for key, value in checks.items() if key != "test_output"},
            "test_output": checks.get("test_output", ""),
            "repair_attempts": repair_history,
            "result": "created",
        }
        history.append(record)
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(
                json.dumps(history[-100:], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            record["history_saved"] = True
        except OSError:
            record["history_saved"] = False

        operations = []
        for path, content in changes.items():
            action = next(item["action"] for item in plan if item["path"] == path.as_posix())
            mod_relative = Path(".delete") / path if content is None else path
            operations.append({
                "path": path.as_posix(),
                "action": action,
                "mod_path": str(self.project_root / "mods" / mod_relative),
            })
        return {
            "files": [path.as_posix() for path in changes],
            "operations": operations,
            "mod_paths": [item["mod_path"] for item in operations],
            "impact": impact,
            "checks": checks,
        }

    def apply_ui_request(self, request: str, model: Any) -> dict[str, Any]:
        """Compatibility wrapper retained for existing callers."""
        return self.apply_request(request, model)
