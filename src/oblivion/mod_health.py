"""Startup health checks and automatic fallback for local source mods."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _data_directory() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    root = Path(base) if base else Path.home() / ".local" / "share"
    path = root / "Oblivion"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _settings_path() -> Path:
    return _data_directory() / "settings.json"


def _disabled_mods() -> list[str]:
    try:
        raw = json.loads(_settings_path().read_text(encoding="utf-8"))
        values = raw.get("disabled_mods", []) if isinstance(raw, dict) else []
        return [str(item).replace("\\", "/").strip("/") for item in values if isinstance(item, str)]
    except (OSError, ValueError):
        return []


def _save_disabled_mods(paths: list[str]) -> None:
    target = _settings_path()
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raw = {}
    except (OSError, ValueError):
        raw = {}
    raw["disabled_mods"] = sorted(set(paths))
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(target)


class ModHealth:
    def __init__(self, project_root: Path | None = None) -> None:
        self.project_root = Path(project_root or Path(__file__).resolve().parents[2]).resolve()
        self.mod_root = self.project_root / "mods"
        self.base_root = self.project_root / ".oblivion-mod-bases"
        self.new_files_root = self.base_root / ".new-files"
        self.report_path = _data_directory() / "mod_failures.json"
        self.state_path = _data_directory() / "mod_health_state.json"

    def _entries(self) -> list[tuple[str, Path]]:
        if not self.mod_root.is_dir():
            return []
        entries: list[tuple[str, Path]] = []
        for path in sorted(self.mod_root.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(self.mod_root).as_posix()
            if relative.startswith(".") and not relative.startswith(".delete/"):
                continue
            entries.append((relative, path))
        return entries

    def _active_entries(self) -> list[tuple[str, Path]]:
        disabled = set(_disabled_mods())
        return [(key, path) for key, path in self._entries() if key not in disabled]

    def _signature(self, entries: list[tuple[str, Path]]) -> str:
        digest = hashlib.sha256()
        version_file = self.project_root / ".oblivion-version"
        if version_file.is_file():
            digest.update(version_file.read_bytes())
        for key, path in entries:
            digest.update(key.encode("utf-8"))
            try:
                digest.update(path.read_bytes())
            except OSError:
                digest.update(b"<unreadable>")
            target = key.removeprefix(".delete/")
            base = self.base_root / target
            if base.is_file():
                digest.update(base.read_bytes())
        return digest.hexdigest()

    def _load_report(self) -> dict[str, Any]:
        try:
            value = json.loads(self.report_path.read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else {"failures": {}}
        except (OSError, ValueError):
            return {"failures": {}}

    def _save_report(self, report: dict[str, Any]) -> None:
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.report_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.report_path)

    def _record_failure(self, key: str, reason: str) -> None:
        report = self._load_report()
        failures = report.setdefault("failures", {})
        failures[key] = {
            "status": "fallback_active",
            "reason": reason[-6000:],
            "recorded_at": datetime.now(timezone.utc).isoformat(),
        }
        self._save_report(report)

    def clear_failures(self, paths: list[str]) -> None:
        report = self._load_report()
        failures = report.get("failures", {})
        changed = False
        for path in paths:
            key = path.replace("\\", "/").strip("/")
            if key in failures:
                del failures[key]
                changed = True
            delete_key = ".delete/" + key
            if delete_key in failures:
                del failures[delete_key]
                changed = True
        if changed:
            self._save_report(report)

    def pending_failures(self) -> list[dict[str, str]]:
        failures = self._load_report().get("failures", {})
        return [
            {"path": path, **details}
            for path, details in failures.items()
            if isinstance(details, dict) and details.get("status") == "fallback_active"
        ]

    def _fallback(self, key: str, reason: str) -> None:
        target_key = key.removeprefix(".delete/")
        destination = self.project_root / target_key
        base = self.base_root / target_key
        new_marker = self.new_files_root / (target_key + ".new")
        if base.is_file():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(base, destination)
        elif new_marker.is_file():
            destination.unlink(missing_ok=True)

        disabled = _disabled_mods()
        if key not in disabled:
            disabled.append(key)
            _save_disabled_mods(disabled)
        self._record_failure(key, reason)

    def _isolated_env(
        self, temporary: str, source_root: Path | None = None
    ) -> dict[str, str]:
        env = os.environ.copy()
        home = Path(temporary) / "home"
        for name, folder in {
            "LOCALAPPDATA": "localappdata",
            "APPDATA": "appdata",
            "HOME": "home",
            "USERPROFILE": "home",
            "TEMP": "temp",
            "TMP": "temp",
            "XDG_DATA_HOME": "xdg-data",
            "XDG_CONFIG_HOME": "xdg-config",
            "XDG_CACHE_HOME": "xdg-cache",
        }.items():
            path = Path(temporary) / folder
            path.mkdir(parents=True, exist_ok=True)
            env[name] = str(path)
        env["PYTHONPATH"] = str(source_root or (self.project_root / "src")) + os.pathsep + env.get("PYTHONPATH", "")
        env["QT_QPA_PLATFORM"] = "offscreen"
        return env

    def _run_smoke_check(self) -> tuple[bool, str]:
        code = (
            "from PySide6.QtWidgets import QApplication; "
            "from oblivion.app import ChatWindow; "
            "app=QApplication([]); window=ChatWindow(); window.close(); app.quit()"
        )
        with tempfile.TemporaryDirectory(prefix="oblivion-mod-smoke-") as temporary:
            try:
                result = subprocess.run(
                    [sys.executable, "-c", code],
                    cwd=self.project_root,
                    env=self._isolated_env(temporary),
                    capture_output=True,
                    text=True,
                    timeout=45,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                return False, "Application startup smoke check timed out: " + str(exc)
        output = (result.stdout + result.stderr)[-10000:]
        return result.returncode == 0, output

    def _run_tests(self) -> tuple[str, str]:
        with tempfile.TemporaryDirectory(prefix="oblivion-mod-tests-") as temporary:
            workspace = Path(temporary) / "project"
            ignored = shutil.ignore_patterns(
                ".git", ".venv", "venv", "__pycache__", "models", "mods",
                "dist", "build", ".pytest_cache", ".oblivion-*", ".env", ".env.*",
                "secrets", "credentials", "*.pem", "*.key", "*.p12", "*.pfx",
                "*.sqlite", "*.db", "*.gguf",
            )
            shutil.copytree(self.project_root, workspace, ignore=ignored)
            try:
                result = subprocess.run(
                    [sys.executable, "-m", "pytest", "-q"],
                    cwd=workspace,
                    env=self._isolated_env(temporary, workspace / "src"),
                    capture_output=True,
                    text=True,
                    timeout=150,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return "timed_out", "Project regression tests exceeded 150 seconds."
        output = (result.stdout + result.stderr)[-12000:]
        if "No module named pytest" in output:
            return "unavailable", output
        if result.returncode == 0:
            return "passed", output
        return "failed", output

    def _identify_failure(
        self, output: str, entries: list[tuple[str, Path]]
    ) -> str | None:
        normalized = output.replace("\\", "/").lower()
        for frame in reversed(re.findall(r'File "([^"]+)"', output)):
            frame = frame.replace("\\", "/").lower()
            matches = []
            for key, _path in entries:
                target = key.removeprefix(".delete/").lower()
                module_path = Path(target)
                module_name = ""
                if module_path.parts[:2] == ("src", "oblivion") and module_path.suffix == ".py":
                    module_name = "oblivion." + ".".join(
                        module_path.with_suffix("").parts[2:]
                    )
                if target in frame or (module_name and module_name in frame):
                    matches.append(key)
            if len(matches) == 1:
                return matches[0]

        scores: list[tuple[int, str]] = []
        for key, _path in entries:
            target = key.removeprefix(".delete/")
            candidates = [target.lower()]
            module_path = Path(target)
            if module_path.parts[:2] == ("src", "oblivion") and module_path.suffix == ".py":
                module = ".".join(module_path.with_suffix("").parts[2:])
                candidates.append("oblivion." + module)
            score = max((normalized.count(candidate) for candidate in candidates if candidate), default=0)
            if score:
                scores.append((score, key))
        # Pytest often reports only the failing test file and assertion, not the
        # application frame that produced the wrong result. When a test is named
        # test_<module>.py and exactly one matching source mod exists, use that
        # conventional pairing as additional attribution evidence.
        test_modules = set(re.findall(r"(?:^|[/\\\\])test_([a-z0-9_]+)\\.py", normalized))
        for module in test_modules:
            expected = f"src/oblivion/{module}.py"
            matches = [
                key for key, _path in entries
                if key.removeprefix(".delete/").replace("\\\\", "/").lower() == expected
            ]
            if len(matches) == 1:
                return matches[0]

        if not scores:
            return None
        scores.sort(reverse=True)
        if len(scores) > 1 and scores[0][0] == scores[1][0]:
            return None
        return scores[0][1]

    def _syntax_failure(self, path: Path) -> str | None:
        try:
            content = path.read_text(encoding="utf-8")
            suffix = path.suffix.lower()
            if suffix == ".py":
                compile(content, str(path), "exec")
            elif suffix == ".json":
                json.loads(content)
            elif suffix == ".toml":
                tomllib.loads(content)
            elif suffix == ".ps1":
                powershell = shutil.which("pwsh") or shutil.which("powershell")
                if not powershell:
                    return None
                with tempfile.NamedTemporaryFile(
                    mode="w", suffix=".ps1", encoding="utf-8", delete=False
                ) as handle:
                    handle.write(content)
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
                    result = subprocess.run(
                        [powershell, "-NoProfile", "-NonInteractive", "-Command", command],
                        capture_output=True, text=True, timeout=30, check=False,
                    )
                    if result.returncode != 0:
                        return (result.stdout + result.stderr)[-4000:]
                finally:
                    candidate.unlink(missing_ok=True)
        except (OSError, UnicodeError, SyntaxError, ValueError, tomllib.TOMLDecodeError) as exc:
            return f"{type(exc).__name__}: {exc}"
        return None

    def run(self) -> dict[str, Any]:
        entries = self._active_entries()
        if not entries:
            return {"status": "no_active_mods", "fallbacks": []}

        signature = self._signature(entries)
        try:
            previous = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            previous = {}
        if previous.get("signature") == signature and previous.get("status") in {
            "passed", "unavailable", "unattributed_failure"
        }:
            return {"status": "cached", "fallbacks": []}

        fallbacks: list[str] = []
        for key, path in list(entries):
            if key.startswith(".delete/"):
                continue
            failure = self._syntax_failure(path)
            if failure:
                self._fallback(key, f"File validation failed: {failure}")
                fallbacks.append(key)

        for _attempt in range(len(entries) + 1):
            entries = self._active_entries()
            if not entries:
                status, output = "all_mods_fell_back", ""
                break
            ok, output = self._run_smoke_check()
            if ok:
                test_status, test_output = self._run_tests()
                output = test_output
                if test_status in {"passed", "unavailable"}:
                    status = test_status
                    break
                culprit = self._identify_failure(output, entries)
                if culprit:
                    self._fallback(culprit, "Project regression tests failed with this mod active.\n" + output)
                    fallbacks.append(culprit)
                    continue
                status = "unattributed_failure" if test_status == "failed" else "test_timeout"
                break

            culprit = self._identify_failure(output, entries)
            if culprit:
                self._fallback(culprit, "Application startup smoke check failed with this mod active.\n" + output)
                fallbacks.append(culprit)
                continue
            status = "unattributed_failure"
            break
        else:
            status = "fallback_limit_reached"

        final_entries = self._active_entries()
        state = {
            "signature": self._signature(final_entries),
            "status": status,
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "fallbacks": fallbacks,
            "output": output[-12000:],
        }
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"status": status, "fallbacks": fallbacks, "output": output[-6000:]}


def main() -> int:
    try:
        result = ModHealth().run()
    except Exception as exc:
        print(f"Mod health check could not complete: {type(exc).__name__}: {exc}")
        return 0
    for path in result.get("fallbacks", []):
        print(f"FELL BACK TO ORIGINAL FILE: {path}")
    if result["status"] in {"passed", "cached"}:
        print("Local mod health checks passed.")
    elif result["status"] not in {"no_active_mods", "unavailable"}:
        print(f"Mod health check: {result['status']}")
        if result.get("output"):
            print(result["output"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
