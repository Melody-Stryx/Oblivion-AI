"""Source-grounded architecture and capability inventory for Oblivion.

This module describes the installed source tree. It does not infer capabilities
from the model's claims or treat planned features as implemented.
"""
from __future__ import annotations

import ast
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any


_MODULE_ROLES = {
    "app": ("Desktop interface, conversation lifecycle, and worker orchestration.", "critical"),
    "inference": ("Local GGUF model loading, prompt completion, and token streaming.", "critical"),
    "storage": ("SQLite conversation and message persistence.", "critical"),
    "config": ("Application settings and local data-directory configuration.", "critical"),
    "core": ("Persistent identity, goals, experiences, reflections, and learned memories.", "critical"),
    "memory": ("Historical conversation retrieval and context assembly.", "high"),
    "semantic_memory": ("Local embedding generation and semantic retrieval.", "high"),
    "learning": ("Source-grounded memory extraction and explicit-feedback reflection.", "high"),
    "code_mods": ("Project-wide code planning, file generation, staged validation, test execution, and reversible local source overrides.", "high"),
    "mod_health": ("Startup validation, automatic fallback, and preserved failure reports for local mods.", "high"),
    "self_improvement": ("Idle-time evidence review and autonomous reversible software improvement.", "high"),
    "text_policy": ("Output-level punctuation enforcement with code exemptions.", "normal"),
    "model_manager": ("Local model discovery, download, and installation.", "medium"),
    "model_library": ("Model library user interface.", "medium"),
}


_CAPABILITIES = [
    {"name": "Desktop chat", "status": "implemented", "components": ["app"]},
    {"name": "Local GGUF inference", "status": "implemented", "components": ["inference"]},
    {"name": "Streaming and cancellation", "status": "implemented", "components": ["app", "inference"]},
    {"name": "Conversation persistence", "status": "implemented", "components": ["storage"]},
    {"name": "Hybrid historical retrieval", "status": "implemented", "components": ["memory", "semantic_memory", "storage"]},
    {"name": "Persistent identity and memory", "status": "implemented", "components": ["core", "learning"]},
    {"name": "Explicit-feedback reflection", "status": "implemented", "components": ["learning", "core"]},
    {"name": "Reversible project-wide self-editing", "status": "implemented", "components": ["code_mods"], "detail": "Can create, update, and reversibly delete project files across application modules, tests, configuration, documentation, and launcher code through mods/. Changes are staged and checked before application."},
    {"name": "Automated project regression testing", "status": "partial", "components": ["code_mods", "mod_health"], "detail": "Runs project tests during code edits and startup mod health checks when pytest is installed. This is not an OS-level security sandbox or a guarantee of runtime correctness."},
    {"name": "Automatic mod fallback and repair support", "status": "implemented", "components": ["mod_health", "code_mods"], "detail": "Identifiable broken mods are disabled and their original files restored. Failed mod sources and diagnostics are retained for repair through the code editor."},
    {"name": "Prose punctuation enforcement", "status": "implemented", "components": ["text_policy", "app"], "detail": "Em dashes are replaced before generated text is displayed or saved, except inside code."},
    {"name": "General multi-module self-editing", "status": "implemented", "components": ["code_mods"]},
    {"name": "Autonomous evidence-gated self-improvement", "status": "implemented", "components": ["self_improvement", "code_mods", "core"], "detail": "Reviews project structure, explicit feedback, outcomes, failed mods, and change history during idle time. It may stage one high-confidence reversible improvement after validation, or choose no change."},
    {"name": "Independent web research", "status": "not_implemented", "components": []},
    {"name": "Voice and screen observation", "status": "not_implemented", "components": []},
    {"name": "Autonomous external task execution", "status": "not_implemented", "components": []},
]


class ArchitectureMap:
    """Inspect Python structure and build a reverse-dependency impact map."""

    def __init__(self, project_root: Path | None = None) -> None:
        self.project_root = project_root or Path(__file__).resolve().parents[2]
        self.source_root = self.project_root / "src" / "oblivion"
        self.modules: dict[str, dict[str, Any]] = {}
        self.dependents: dict[str, list[str]] = {}

    @staticmethod
    def _module_name(path: Path, source_root: Path) -> str:
        relative = path.relative_to(source_root).with_suffix("")
        parts = list(relative.parts)
        if parts[-1] == "__init__":
            parts.pop()
        return ".".join(parts)

    def refresh(self) -> dict[str, Any]:
        modules: dict[str, dict[str, Any]] = {}
        imports: dict[str, set[str]] = {}
        if not self.source_root.is_dir():
            self.modules, self.dependents = {}, {}
            return self.snapshot()

        for path in sorted(self.source_root.rglob("*.py")):
            if path.is_symlink():
                continue
            name = self._module_name(path, self.source_root)
            try:
                source = path.read_text(encoding="utf-8")
                tree = ast.parse(source, filename=str(path))
            except (OSError, UnicodeError, SyntaxError) as exc:
                modules[name] = {
                    "path": path.relative_to(self.project_root).as_posix(),
                    "parse_error": f"{type(exc).__name__}: {exc}",
                    "imports": [],
                    "symbols": [],
                }
                imports[name] = set()
                continue

            internal_imports: set[str] = set()
            symbols = []
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "oblivion" or alias.name.startswith("oblivion."):
                            internal_imports.add(alias.name.removeprefix("oblivion.").split(".")[0])
                elif isinstance(node, ast.ImportFrom):
                    if node.module == "oblivion" or (node.module or "").startswith("oblivion."):
                        internal_imports.add((node.module or "oblivion").removeprefix("oblivion.").split(".")[0])
                    elif node.level:
                        base = name.split(".")[:-node.level]
                        if node.module:
                            base.extend(node.module.split("."))
                        if base:
                            internal_imports.add(base[0])
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    symbols.append({
                        "name": node.name,
                        "kind": "class" if isinstance(node, ast.ClassDef) else "function",
                        "line": node.lineno,
                        "summary": (ast.get_docstring(node) or "").strip().split("\n")[0][:180],
                    })

            internal_imports.discard(name)
            imports[name] = {item for item in internal_imports if item}
            role, criticality = _MODULE_ROLES.get(
                name.split(".")[-1], ("Python module; inspect its symbols and imports for its role.", "normal")
            )
            modules[name] = {
                "path": path.relative_to(self.project_root).as_posix(),
                "role": role,
                "criticality": criticality,
                "imports": sorted(imports[name]),
                "symbols": symbols,
            }

        reverse: dict[str, set[str]] = defaultdict(set)
        for module, dependencies in imports.items():
            for dependency in dependencies:
                reverse[dependency].add(module)
        self.modules = modules
        self.dependents = {key: sorted(value) for key, value in reverse.items()}
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        return {
            "modules": self.modules,
            "dependents": self.dependents,
            "capabilities": _CAPABILITIES,
        }

    def impact(self, changed_modules: list[str]) -> dict[str, Any]:
        """Return transitive dependencies, reverse dependencies, and critical impact."""
        changed = set(changed_modules)
        required: set[str] = set()
        queue = deque(changed)
        while queue:
            current = queue.popleft()
            for dependency in self.modules.get(current, {}).get("imports", []):
                if dependency not in required and dependency not in changed:
                    required.add(dependency)
                    queue.append(dependency)

        affected: set[str] = set()
        queue = deque(changed)
        while queue:
            current = queue.popleft()
            for dependent in self.dependents.get(current, []):
                if dependent not in affected and dependent not in changed:
                    affected.add(dependent)
                    queue.append(dependent)

        touched = changed | required | affected
        critical = sorted(
            name for name in touched
            if self.modules.get(name, {}).get("criticality") == "critical"
        )
        return {
            "changed_modules": sorted(changed),
            "required_modules": sorted(required),
            "dependent_modules": sorted(affected),
            "critical_modules_affected": critical,
            "unknown_modules": sorted(changed - self.modules.keys()),
        }

    def context(self) -> str:
        """Compact, factual self-description for the model's system context."""
        if not self.modules:
            self.refresh()
        module_lines = []
        for name, info in sorted(self.modules.items()):
            if info.get("parse_error"):
                module_lines.append(f"- {name}: SOURCE PARSE ERROR: {info['parse_error']}")
                continue
            imports = ", ".join(info["imports"]) or "none"
            module_lines.append(
                f"- {name} [{info['criticality']}]: {info['role']} "
                f"Imports: {imports}. Symbols: {len(info['symbols'])}."
            )
        capability_lines = [
            f"- {item['name']}: {item['status']}"
            + (f". {item['detail']}" if item.get("detail") else "")
            for item in _CAPABILITIES
        ]
        return (
            "OBLIVION SELF-KNOWLEDGE, GENERATED FROM THE INSTALLED SOURCE TREE\n"
            "This is a structural inventory, not a claim of complete understanding. "
            "Use source inspection before making technical claims. The inventory may be "
            "stale after files change; refresh it before planning an edit.\n\n"
            "SOURCE MODULES\n" + "\n".join(module_lines)
            + "\n\nCAPABILITY STATUS\n" + "\n".join(capability_lines)
            + "\n\nDEVELOPMENT PRINCIPLES\n"
            "Do not confuse implemented, partial, and not-implemented capabilities. "
            "Before proposing or making a code change, inspect the relevant source and "
            "tests, trace imports and callers, and calculate the transitive dependent "
            "modules. Treat criticality as impact information, not a prohibition on edits. "
            "A critical module may be changed when the task warrants it, but its callers, "
            "persistent data contracts, startup path, and recovery plan must be considered. "
            "Prefer reversible mods, preserve the prior working state, run the strongest "
            "relevant checks available, and report checks that were not run. Never claim "
            "syntax validation proves runtime correctness."
        )
