from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SelfInspection:
    path: str
    size: int
    sha256: str
    content: str


@dataclass(frozen=True)
class SelfChangeResult:
    path: str
    applied: bool
    validated: bool
    rolled_back: bool
    requires_restart: bool
    backup: str | None
    validation_output: str


class SelfModificationManager:
    """Lets Oblivion inspect and revise her own installation with an audit trail and rollback."""

    EXCLUDED_PARTS = {
        ".git", ".venv", "venv", "__pycache__", "node_modules",
        "dist", "build", ".pytest_cache",
    }
    EXCLUDED_NAMES = {
        ".env", ".env.local", ".env.production",
        "memory.sqlite3", "memory.sqlite3-wal", "memory.sqlite3-shm",
    }

    def __init__(self, installation_root: Path, data_root: Path) -> None:
        self.root = installation_root.resolve()
        self.data_root = data_root.resolve()
        self.backup_root = self.data_root / "self_modifications" / "backups"
        self.journal = self.data_root / "self_modifications" / "journal.jsonl"
        self.backup_root.mkdir(parents=True, exist_ok=True)
        self.journal.parent.mkdir(parents=True, exist_ok=True)

    def _owned_path(self, relative_path: str) -> Path:
        candidate = (self.root / relative_path).resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise ValueError("A self-modification path must remain inside Oblivion's installation.")
        if candidate == self.root:
            raise ValueError("The installation root itself is not a file.")
        if any(part in self.EXCLUDED_PARTS for part in candidate.relative_to(self.root).parts):
            raise ValueError("Generated, dependency and version-control directories are not editable.")
        if candidate.name in self.EXCLUDED_NAMES:
            raise ValueError("Secrets and live memory databases are not source-edit targets.")
        return candidate

    def inspect(self, relative_path: str) -> SelfInspection:
        path = self._owned_path(relative_path)
        if not path.is_file():
            raise FileNotFoundError(relative_path)
        raw = path.read_bytes()
        content = raw.decode("utf-8").replace("\r\n", "\n")
        return SelfInspection(
            path=path.relative_to(self.root).as_posix(),
            size=len(raw),
            sha256=hashlib.sha256(raw).hexdigest(),
            content=content,
        )

    def inventory(self, suffixes: tuple[str, ...] = (".py", ".toml", ".md", ".yaml", ".yml", ".json")) -> list[str]:
        files = []
        for path in self.root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in suffixes:
                continue
            try:
                relative = path.relative_to(self.root)
                self._owned_path(relative.as_posix())
            except (ValueError, OSError):
                continue
            files.append(relative.as_posix())
        return sorted(files)

    def _journal(self, event: dict) -> None:
        record = {"timestamp": time.time(), **event}
        with self.journal.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def apply_change(
        self,
        relative_path: str,
        new_content: str,
        *,
        reason: str,
        expected_sha256: str,
        run_tests: bool = True,
        test_timeout: int = 180,
    ) -> SelfChangeResult:
        """Apply a proposed self-change only against the exact inspected version; restore on failed validation."""
        path = self._owned_path(relative_path)
        if not reason.strip():
            raise ValueError("A self-change needs a reason.")
        if not path.is_file():
            raise FileNotFoundError(relative_path)
        old_content = path.read_bytes()
        old_hash = hashlib.sha256(old_content).hexdigest()
        if old_hash != expected_sha256:
            raise RuntimeError("The file changed after inspection. Re-inspect before editing.")
        if not isinstance(new_content, str):
            raise TypeError("New source must be text.")
        if path.suffix.lower() == ".py":
            ast.parse(new_content, filename=relative_path)
            compile(new_content, relative_path, "exec")

        stamp = f"{int(time.time() * 1000)}-{old_hash[:12]}"
        backup = self.backup_root / f"{stamp}-{path.name}.bak"
        shutil.copy2(path, backup)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", newline="", dir=path.parent,
                prefix=f".{path.name}.", suffix=".tmp", delete=False,
            ) as handle:
                handle.write(new_content)
                handle.flush()
                os.fsync(handle.fileno())
                temporary = Path(handle.name)
            os.replace(temporary, path)
            temporary = None

            validation_output = "Syntax validation passed."
            if run_tests and (self.root / "tests").is_dir():
                result = subprocess.run(
                    [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-q"],
                    cwd=self.root,
                    capture_output=True,
                    text=True,
                    timeout=max(10, min(int(test_timeout), 600)),
                    check=False,
                )
                validation_output = (result.stdout + "\n" + result.stderr).strip()[-12000:]
                if result.returncode != 0:
                    raise RuntimeError(validation_output or f"Test suite exited with {result.returncode}.")
            elif run_tests:
                validation_output += " Full unit tests unavailable in this installation; only syntax validation was performed."

            self._journal({
                "event": "self_change_applied",
                "path": path.relative_to(self.root).as_posix(),
                "reason": reason[:2000],
                "before_sha256": old_hash,
                "after_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "backup": str(backup),
                "validated": True,
            })
            return SelfChangeResult(
                path.relative_to(self.root).as_posix(), True, True, False,
                path.suffix.lower() == ".py", str(backup), validation_output,
            )
        except Exception as exc:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
            shutil.copy2(backup, path)
            self._journal({
                "event": "self_change_rolled_back",
                "path": path.relative_to(self.root).as_posix(),
                "reason": reason[:2000],
                "before_sha256": old_hash,
                "attempted_sha256": hashlib.sha256(new_content.encode("utf-8")).hexdigest(),
                "backup": str(backup),
                "error": str(exc)[:4000],
            })
            return SelfChangeResult(
                path.relative_to(self.root).as_posix(), False, False, True,
                path.suffix.lower() == ".py", str(backup), str(exc)[:12000],
            )

    def retire_redundant_file(
        self, relative_path: str, *, reason: str, expected_sha256: str,
        run_tests: bool = True, test_timeout: int = 180,
    ) -> SelfChangeResult:
        """Delete a proven redundant file, retaining a restorable backup and testing the result."""
        path = self._owned_path(relative_path)
        if not reason.strip():
            raise ValueError("A deletion needs an evidence-based reason.")
        if not path.is_file():
            raise FileNotFoundError(relative_path)
        old_content = path.read_bytes()
        old_hash = hashlib.sha256(old_content).hexdigest()
        if old_hash != expected_sha256:
            raise RuntimeError("The file changed after inspection. Re-inspect before deleting.")
        stamp = f"{int(time.time() * 1000)}-{old_hash[:12]}"
        backup = self.backup_root / f"{stamp}-{path.name}.deleted.bak"
        shutil.copy2(path, backup)
        try:
            path.unlink()
            validation_output = "Deletion completed."
            if run_tests and (self.root / "tests").is_dir():
                result = subprocess.run(
                    [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-q"],
                    cwd=self.root, capture_output=True, text=True,
                    timeout=max(10, min(int(test_timeout), 600)), check=False,
                )
                validation_output = (result.stdout + "\\n" + result.stderr).strip()[-12000:]
                if result.returncode != 0:
                    raise RuntimeError(validation_output or f"Test suite exited with {result.returncode}.")
            elif run_tests:
                package = self.root / "src" / "oblivion"
                if not package.is_dir():
                    package = self.root / "oblivion"
                source_root = package if package.is_dir() else self.root
                for source in source_root.rglob("*.py"):
                    if any(part in self.EXCLUDED_PARTS for part in source.parts):
                        continue
                    compile(source.read_text(encoding="utf-8"), str(source), "exec")
                validation_output = "All remaining Oblivion Python sources passed syntax validation; unit tests are not bundled in this installation."
            self._journal({
                "event": "redundant_file_deleted", "path": relative_path,
                "reason": reason[:2000], "before_sha256": old_hash,
                "backup": str(backup), "validated": True,
            })
            return SelfChangeResult(relative_path, True, True, False, True, str(backup), validation_output)
        except Exception as exc:
            shutil.copy2(backup, path)
            self._journal({
                "event": "redundant_file_deletion_rolled_back", "path": relative_path,
                "reason": reason[:2000], "before_sha256": old_hash,
                "backup": str(backup), "error": str(exc)[:4000],
            })
            return SelfChangeResult(relative_path, False, False, True, True, str(backup), str(exc)[:12000])

    def restore(self, relative_path: str, backup_path: str, reason: str) -> SelfChangeResult:
        path = self._owned_path(relative_path)
        backup = Path(backup_path).resolve()
        if self.backup_root not in backup.parents or not backup.is_file():
            raise ValueError("Rollback must use a recorded backup in Oblivion's backup store.")
        content = backup.read_text(encoding="utf-8")
        current_hash = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""
        return self.apply_change(
            relative_path, content, reason=reason or "Restore a previous working version.",
            expected_sha256=current_hash, run_tests=True,
        )
