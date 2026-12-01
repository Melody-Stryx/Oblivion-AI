from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from oblivion.self_modification import SelfModificationManager


@dataclass(frozen=True)
class MaintenanceReport:
    started_at: float
    completed_at: float
    files_scanned: int
    stale_items_removed: tuple[str, ...]
    redundant_files_removed: tuple[str, ...]
    orphan_candidates: tuple[str, ...]
    model_reviewed_files: tuple[str, ...]
    model_deleted_files: tuple[str, ...]
    model_retained_files: tuple[str, ...]
    warnings: tuple[str, ...]


class SelfMaintenanceManager:
    """Conservative housekeeping and evidence-based source cleanup for Oblivion."""

    PROTECTED_SOURCE_NAMES = {
        "__init__.py", "__main__.py", "app.py", "bootstrap.py",
        "main.py", "conftest.py", "memory.py", "identity.py", "security.py",
        "privacy.py", "updater.py", "self_modification.py", "maintenance.py",
        "companion.py", "providers.py", "resource_manager.py",
    }
    SOURCE_SUFFIXES = {".py"}
    TEXT_SUFFIXES = {".py", ".toml", ".md", ".json", ".yaml", ".yml", ".ini", ".cfg"}
    STALE_TEMP_PREFIXES = (".oblivion-update-",)
    MIN_TEMP_AGE_SECONDS = 7 * 24 * 60 * 60

    def __init__(self, installation_root: Path, data_root: Path,
                 self_modification: SelfModificationManager | None = None,
                 install_root: Path | None = None) -> None:
        self.root = Path(installation_root).resolve()
        self.install_root = Path(install_root or installation_root).resolve()
        self.data_root = Path(data_root).resolve()
        self.self_modification = self_modification or SelfModificationManager(self.root, self.data_root)
        self.report_dir = self.data_root / "self_maintenance" / "reports"
        self.report_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _module_name(path: Path, source_root: Path) -> str:
        relative = path.relative_to(source_root).with_suffix("")
        parts = list(relative.parts)
        if parts[-1] == "__init__":
            parts.pop()
        return ".".join(parts)

    def _package_dir(self) -> Path:
        source_package = self.root / "src" / "oblivion"
        installed_package = self.root / "oblivion"
        if source_package.is_dir():
            return source_package
        if installed_package.is_dir():
            return installed_package
        return self.root

    def _module_root(self) -> Path:
        package = self._package_dir()
        return package.parent if package.name == "oblivion" else package

    def _source_inventory(self) -> list[Path]:
        package_dir = self._package_dir()
        return sorted(
            path for path in package_dir.rglob("*.py")
            if path.is_file()
            and not any(part in SelfModificationManager.EXCLUDED_PARTS for part in path.parts)
        )

    def _references(self, files: list[Path], source_root: Path) -> tuple[dict[str, set[str]], bool]:
        module_paths = {
            self._module_name(path, source_root): path for path in files
        }
        references: dict[str, set[str]] = defaultdict(set)
        dynamic_imports = False
        for path in files:
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            except (OSError, UnicodeError, SyntaxError):
                dynamic_imports = True
                continue
            current = self._module_name(path, source_root)
            package = current if path.name == "__init__.py" else current.rpartition(".")[0]
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        target = alias.name
                        for module in module_paths:
                            if target == module or target.startswith(module + "."):
                                references[module].add(path.relative_to(self.root).as_posix())
                elif isinstance(node, ast.ImportFrom):
                    if node.level:
                        base_parts = package.split(".") if package else []
                        if node.level > 1:
                            base_parts = base_parts[:-(node.level - 1)]
                        target_base = ".".join(base_parts + ([node.module] if node.module else []))
                    else:
                        target_base = node.module or ""
                    for module in module_paths:
                        if target_base == module or target_base.startswith(module + ".") or module.startswith(target_base + "."):
                            if target_base:
                                references[module].add(path.relative_to(self.root).as_posix())
                elif isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name) and node.func.id in {"__import__", "eval", "exec"}:
                        dynamic_imports = True
                    elif isinstance(node.func, ast.Attribute) and node.func.attr in {"import_module", "exec_module"}:
                        dynamic_imports = True
        # Text/config references are evidence too; do not retire a module named in a manifest or docs.
        text_paths = list(self._package_dir().rglob("*"))
        text_paths.extend(path for path in self.install_root.iterdir() if path.is_file())
        for path in text_paths:
            if not path.is_file() or path.suffix.lower() not in self.TEXT_SUFFIXES:
                continue
            try:
                text = path.read_text(encoding="utf-8").replace("\\", "/")
            except (OSError, UnicodeError):
                continue
            try:
                relative = path.relative_to(self.root).as_posix()
            except ValueError:
                relative = path.relative_to(self.install_root).as_posix()
            for module, source in module_paths.items():
                dotted = module
                file_path = source.relative_to(self.root).as_posix()
                if relative != file_path and (dotted in text or file_path in text):
                    references[module].add(relative)
        return references, dynamic_imports

    def audit_source(self) -> tuple[list[str], list[str], int]:
        files = self._source_inventory()
        source_root = self._module_root()
        references, dynamic_imports = self._references(files, source_root)
        orphaned: list[str] = []
        if not dynamic_imports:
            for path in files:
                if path.name in self.PROTECTED_SOURCE_NAMES:
                    continue
                module = self._module_name(path, source_root)
                if not references.get(module):
                    orphaned.append(path.relative_to(self.root).as_posix())

        # Only exact byte-for-byte duplicates that are also unreferenced are eligible
        # for automatic retirement. Merely being orphaned is not sufficient.
        hashes: dict[str, list[str]] = defaultdict(list)
        for relative in orphaned:
            path = self.root / relative
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            hashes[digest].append(relative)
        redundant = []
        for paths in hashes.values():
            if len(paths) < 2:
                continue
            ordered = sorted(paths)
            redundant.extend(ordered[1:])
        return sorted(set(orphaned)), sorted(redundant), len(files)

    def _remove_stale_temporary_items(self, now: float) -> list[str]:
        removed: list[str] = []
        for path in self.install_root.iterdir():
            if not path.name.startswith(self.STALE_TEMP_PREFIXES):
                continue
            try:
                if now - path.stat().st_mtime < self.MIN_TEMP_AGE_SECONDS:
                    continue
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()
                try:
                    relative = path.relative_to(self.root).as_posix()
                except ValueError:
                    relative = path.relative_to(self.install_root).as_posix()
                removed.append(relative)
            except OSError:
                continue
        return removed

    def run(self, decision_callback=None) -> MaintenanceReport:
        started = time.time()
        warnings: list[str] = []
        stale_removed = self._remove_stale_temporary_items(started)
        orphaned, redundant, scanned = self.audit_source()
        redundant_removed: list[str] = []
        for relative in redundant:
            try:
                inspected = self.self_modification.inspect(relative)
                result = self.self_modification.retire_redundant_file(
                    relative,
                    reason="Exact duplicate source file with no discovered imports or text/config references.",
                    expected_sha256=inspected.sha256,
                )
                if result.applied and result.validated:
                    redundant_removed.append(relative)
                else:
                    warnings.append(f"Kept {relative}: {result.validation_output[:300]}")
            except Exception as exc:
                warnings.append(f"Could not safely retire {relative}: {type(exc).__name__}: {exc}")

        remaining_candidates = [
            item for item in orphaned
            if item not in redundant_removed and (self.root / item).is_file()
        ]
        reviewed: list[str] = []
        model_deleted: list[str] = []
        model_retained: list[str] = []
        if decision_callback and remaining_candidates:
            # Limit model review cost per maintenance cycle; the rest remain queued for the next pass.
            batch = remaining_candidates[:8]
            try:
                decisions = decision_callback(batch)
                by_path = {
                    str(item.get("path", "")): item
                    for item in decisions if isinstance(item, dict)
                } if isinstance(decisions, list) else {}
                for relative in batch:
                    decision = by_path.get(relative)
                    if not decision:
                        continue
                    reviewed.append(relative)
                    action = str(decision.get("action", "retain")).casefold()
                    confidence = float(decision.get("confidence", 0.0))
                    future_use = str(decision.get("future_use", "uncertain")).casefold()
                    reason = str(decision.get("reason", "")).strip()
                    evidence = str(decision.get("evidence", "")).strip()
                    if (action != "delete" or not 0.95 <= confidence <= 1.0 or future_use != "none"
                            or len(reason) < 40 or len(evidence) < 30):
                        model_retained.append(relative)
                        continue
                    try:
                        inspected = self.self_modification.inspect(relative)
                        if str(decision.get("sha256", "")) != inspected.sha256:
                            model_retained.append(relative)
                            warnings.append(f"Model review became stale for {relative}; re-inspection is required.")
                            continue
                        result = self.self_modification.retire_redundant_file(
                            relative,
                            reason=f"Model-reviewed retirement (confidence {confidence:.2f}): {reason} Evidence: {evidence}",
                            expected_sha256=inspected.sha256,
                        )
                        if result.applied and result.validated:
                            model_deleted.append(relative)
                        else:
                            model_retained.append(relative)
                            warnings.append(f"Model-proposed deletion was rolled back for {relative}: {result.validation_output[:300]}")
                    except Exception as exc:
                        model_retained.append(relative)
                        warnings.append(f"Model-proposed deletion was not applied for {relative}: {type(exc).__name__}: {exc}")
            except Exception as exc:
                warnings.append(f"Model review unavailable; no orphan candidates were deleted: {type(exc).__name__}: {exc}")

        report = MaintenanceReport(
            started_at=started,
            completed_at=time.time(),
            files_scanned=scanned,
            stale_items_removed=tuple(stale_removed),
            redundant_files_removed=tuple(redundant_removed),
            orphan_candidates=tuple(
                item for item in remaining_candidates
                if item not in model_deleted
            ),
            model_reviewed_files=tuple(reviewed),
            model_deleted_files=tuple(model_deleted),
            model_retained_files=tuple(model_retained),
            warnings=tuple(warnings),
        )
        self._write_report(report)
        return report

    def _write_report(self, report: MaintenanceReport) -> None:
        destination = self.report_dir / f"maintenance-{int(report.completed_at)}.json"
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
        os.replace(temporary, destination)
        # Keep a rolling 90-day audit trail; never prune source backups here.
        cutoff = time.time() - 90 * 24 * 60 * 60
        for old in self.report_dir.glob("maintenance-*.json"):
            try:
                if old.stat().st_mtime < cutoff:
                    old.unlink()
            except OSError:
                pass
