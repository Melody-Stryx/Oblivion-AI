"""Constrained local code editing for reversible UI mods."""

from __future__ import annotations

import ast
import json
import re
import textwrap
from pathlib import Path
from typing import Any

from oblivion.config import Settings, data_directory
from oblivion.self_knowledge import ArchitectureMap


_TARGET = Path("src/oblivion/app.py")
_ALLOWED_METHODS = {
    "_build_ui", "_edit_settings", "_manage_mods", "_manage_memories",
    "_manage_development", "_render_history", "_refresh_conversations",
    "_format_timestamp", "_set_status",
}


def is_ui_change_request(text: str) -> bool:
    """Conservatively recognise explicit requests to change Oblivion's UI."""
    action = re.search(
        r"\b(change|modify|update|redesign|add|remove|move|resize|make|"
        r"put|place|replace|rework|simplify|compact|widen|narrow|restyle)\b",
        text, re.IGNORECASE,
    )
    target = re.search(
        r"\b(ui|interface|window|chat window|button|panel|toolbar|sidebar|"
        r"transcript|composer|layout|theme|font|spacing|settings dialog|"
        r"conversation list)\b",
        text, re.IGNORECASE,
    )
    return bool(action and target)


def _method_nodes(source: str) -> tuple[ast.Module, ast.ClassDef, dict[str, ast.FunctionDef]]:
    tree = ast.parse(source)
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ChatWindow"]
    if len(classes) != 1:
        raise ValueError("Expected exactly one ChatWindow class.")
    methods = {
        node.name: node for node in classes[0].body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    if any(isinstance(node, ast.AsyncFunctionDef) for node in classes[0].body):
        raise ValueError("Async UI methods are not supported by the mod editor.")
    return tree, classes[0], methods  # type: ignore[return-value]


def _source_segment(source: str, node: ast.AST) -> str:
    lines = source.splitlines(keepends=True)
    return "".join(lines[node.lineno - 1:node.end_lineno])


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
    """Generate validated ChatWindow method overrides under the root mods folder."""

    def __init__(self, project_root: Path | None = None) -> None:
        self.project_root = project_root or Path(__file__).resolve().parents[2]

    def apply_ui_request(self, request: str, model: Any) -> dict[str, Any]:
        architecture = ArchitectureMap(self.project_root)
        architecture.refresh()
        impact = architecture.impact(["app"])
        architecture_context = architecture.context()
        source_path = self.project_root / _TARGET
        mod_path = self.project_root / "mods" / _TARGET
        if not source_path.is_file():
            raise FileNotFoundError("The application source file was not found.")
        if mod_path.is_symlink() or any(parent.is_symlink() for parent in mod_path.parents
                                        if parent != self.project_root.parent):
            raise ValueError("Refusing to write through a symbolic link.")
        settings = Settings.load()
        relative_mod_path = _TARGET.as_posix()
        mod_disabled = relative_mod_path in settings.disabled_mods
        baseline_path = (
            source_path if mod_disabled
            else (mod_path if mod_path.is_file() else source_path)
        )
        source = baseline_path.read_text(encoding="utf-8")
        _, chat_class, methods = _method_nodes(source)

        candidates = {
            name: node for name, node in methods.items() if name in _ALLOWED_METHODS
        }
        if not candidates:
            raise ValueError("No supported UI methods were found.")
        signatures = []
        for name, node in candidates.items():
            args = ast.unparse(node.args)
            signatures.append(f"{name}({args})")
        selection = model.complete(
            [
                {"role": "system", "content": (
                    "Select only existing ChatWindow methods needed for the requested UI change. "
                    "Return JSON only: {\"methods\":[\"_build_ui\"]}. "
                    "Choose one to three names from the supplied allowlist. "
                    "Do not select methods unrelated to the requested change."
                )},
                {"role": "user", "content": (
                    f"REQUEST:\n{request}\n\nSELF-KNOWLEDGE:\n{architecture_context}"
                    f"\n\nDEPENDENCY IMPACT FOR app:\n{json.dumps(impact, ensure_ascii=False)}"
                    f"\n\nAVAILABLE METHODS:\n" + "\n".join(signatures)
                )},
            ],
            max_tokens=250, temperature=0.0,
        )
        selected = _parse_json(selection).get("methods")
        if not isinstance(selected, list):
            raise ValueError("The model did not identify UI methods to edit.")
        names = list(dict.fromkeys(
            name for name in selected
            if isinstance(name, str) and name in candidates
        ))
        if not names or len(names) > 3:
            raise ValueError("The requested change did not map to a safe, supported UI edit.")

        originals = {name: _source_segment(source, candidates[name]) for name in names}
        generation = model.complete(
            [
                {"role": "system", "content": (
                    "You are editing existing Python methods in Oblivion's PySide6 UI. "
                    "Return JSON only in this exact shape: {\"methods\":["
                    "{\"name\":\"_build_ui\",\"source\":\"complete Python method\"}]}. "
                    "The source value must contain a complete method definition with correct "
                    "indentation. Preserve the method name and exact argument signature. "
                    "Do not add imports, classes, functions, decorators, filesystem/network access, "
                    "subprocesses, eval, exec, or changes outside the requested UI. "
                    "Use only names already imported or available in the method/class. "
                    "Keep unrelated behaviour intact. Never emit an em dash."
                )},
                {"role": "user", "content": (
                    f"REQUEST:\n{request}\n\nSELF-KNOWLEDGE:\n{architecture_context}"
                    f"\n\nDEPENDENCY IMPACT FOR app:\n{json.dumps(impact, ensure_ascii=False)}"
                    f"\n\nEXISTING METHODS (JSON):\n"
                    + json.dumps(
                        [{"name": name, "source": originals[name]} for name in names],
                        ensure_ascii=False,
                    )
                )},
            ],
            max_tokens=3600, temperature=0.1,
        )
        replacements = _parse_json(generation).get("methods")
        if not isinstance(replacements, list):
            raise ValueError("The model did not return replacement methods.")
        replacement_map: dict[str, str] = {}
        for item in replacements:
            if not isinstance(item, dict):
                continue
            name, code = item.get("name"), item.get("source")
            if name not in names or not isinstance(code, str) or name in replacement_map:
                continue
            replacement_map[name] = code.strip("\n") + "\n"
        if set(replacement_map) != set(names):
            raise ValueError("The generated edit was incomplete.")

        original_tree, original_class, original_methods = _method_nodes(source)
        changed_source = source
        line_offsets = []
        lines = source.splitlines(keepends=True)
        for name, code in replacement_map.items():
            code = textwrap.indent(textwrap.dedent(code.strip("\n")), "    ") + "\n"
            parsed = ast.parse(textwrap.dedent(code))
            if len(parsed.body) != 1 or not isinstance(parsed.body[0], ast.FunctionDef):
                raise ValueError(f"Replacement for {name} is not one regular method.")
            new_method = parsed.body[0]
            old_method = original_methods[name]
            if new_method.name != name or ast.dump(new_method.args) != ast.dump(old_method.args):
                raise ValueError(f"Replacement for {name} changed its signature.")
            if (
                new_method.decorator_list != old_method.decorator_list
                or (ast.dump(new_method.returns) if new_method.returns else None)
                   != (ast.dump(old_method.returns) if old_method.returns else None)
            ):
                raise ValueError(f"Replacement for {name} changed its declarations.")
            forbidden_attributes = {
                "unlink", "write_text", "write_bytes", "read_text", "read_bytes", "rmdir",
                "mkdir", "rename", "chmod", "chown", "symlink_to",
                "hardlink_to", "open", "system", "popen", "kill", "terminate",
            }
            if any(
                isinstance(node, ast.Attribute) and node.attr in forbidden_attributes
                for node in ast.walk(new_method)
            ):
                raise ValueError(f"Replacement for {name} contains a forbidden operation.")
            if any(
                isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in {"eval", "exec", "compile", "open", "__import__"}
                for node in ast.walk(new_method)
            ):
                raise ValueError(f"Replacement for {name} contains a forbidden call.")
            if any(isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal,
                                     ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                   for node in ast.walk(new_method) if node is not new_method):
                raise ValueError(f"Replacement for {name} contains a forbidden declaration.")
            line_offsets.append((old_method.lineno - 1, old_method.end_lineno, code))

        for start, end, code in sorted(line_offsets, reverse=True):
            lines[start:end] = [code]
        changed_source = "".join(lines)
        compile(changed_source, str(_TARGET), "exec")

        new_tree, new_class, new_methods = _method_nodes(changed_source)
        if [type(node).__name__ for node in original_tree.body] != [
            type(node).__name__ for node in new_tree.body
        ]:
            raise ValueError("The edit changed the module structure.")
        original_nonmethods = [
            ast.dump(node) for node in original_class.body
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        new_nonmethods = [
            ast.dump(node) for node in new_class.body
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        if original_nonmethods != new_nonmethods:
            raise ValueError("The edit changed class-level state.")
        for name, old_node in original_methods.items():
            if name not in names and ast.dump(old_node) != ast.dump(new_methods.get(name)):
                raise ValueError(f"The edit unexpectedly changed {name}.")

        mod_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = mod_path.with_suffix(".py.tmp")
        temporary.write_text(changed_source, encoding="utf-8")
        temporary.replace(mod_path)
        if mod_disabled:
            settings.disabled_mods = [
                item for item in settings.disabled_mods
                if item != relative_mod_path
            ]
            settings.save()

        log_path = data_directory() / "code_mod_history.json"
        try:
            history = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
            if not isinstance(history, list):
                history = []
        except (OSError, ValueError):
            history = []
        history.append({
            "request": request[:1000],
            "file": _TARGET.as_posix(),
            "methods": names,
            "impact": impact,
            "result": "created",
        })
        log_path.write_text(json.dumps(history[-100:], ensure_ascii=False, indent=2), encoding="utf-8")
        return {
            "file": _TARGET.as_posix(), "methods": names, "mod_path": mod_path,
            "impact": impact,
        }
