"""Autonomous diagnostics, bounded recovery, and persistent incident learning."""

from __future__ import annotations

import json
import platform
import sqlite3
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from oblivion.config import data_directory


class SelfMaintenanceEngine:
    """Collect evidence and attempt one validated, reversible repair per incident."""

    def __init__(self, project_root: Path | None = None) -> None:
        self.project_root = Path(project_root or Path(__file__).resolve().parents[2]).resolve()
        self.incident_path = data_directory() / "maintenance_incidents.json"

    def _history(self) -> list[dict[str, Any]]:
        try:
            value = json.loads(self.incident_path.read_text(encoding="utf-8"))
            return value[-50:] if isinstance(value, list) else []
        except (OSError, ValueError):
            return []

    def _save(self, incidents: list[dict[str, Any]]) -> None:
        self.incident_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.incident_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(incidents[-50:], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(self.incident_path)

    def inspect(self, error: BaseException | str) -> dict[str, Any]:
        """Collect bounded, non-secret diagnostic evidence from the local install."""
        logs: list[dict[str, str]] = []
        log_root = data_directory() / "logs"
        if log_root.is_dir():
            for path in sorted(log_root.glob("*.log"))[-8:]:
                try:
                    logs.append({"path": path.name, "tail": path.read_text(
                        encoding="utf-8", errors="replace"
                    )[-6000:]})
                except OSError as exc:
                    logs.append({"path": path.name, "tail": f"Unreadable: {exc}"})

        try:
            from oblivion.mod_health import ModHealth
            pending_mod_failures = ModHealth(self.project_root).pending_failures()
        except Exception as exc:
            pending_mod_failures = [{"diagnostic_error": f"{type(exc).__name__}: {exc}"}]

        data_root = data_directory()
        databases: list[dict[str, str]] = []
        for name in ("conversations.sqlite3", "memory.sqlite3"):
            database = data_root / name
            if not database.is_file():
                databases.append({"path": name, "status": "missing"})
                continue
            try:
                uri = database.resolve().as_uri() + "?mode=ro"
                with sqlite3.connect(uri, uri=True, timeout=3) as connection:
                    check = str(connection.execute("PRAGMA quick_check").fetchone()[0])
                    tables = [row[0] for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
                    )]
                databases.append({
                    "path": name, "status": "ok" if check == "ok" else "corrupt",
                    "quick_check": check, "tables": tables,
                    "size_bytes": str(database.stat().st_size),
                })
            except Exception as exc:
                databases.append({
                    "path": name, "status": "inspection_failed",
                    "error": f"{type(exc).__name__}: {exc}",
                })

        source_root = self.project_root / "src" / "oblivion"
        source_files = (
            sorted(path.relative_to(self.project_root).as_posix()
                   for path in source_root.rglob("*.py") if path.is_file())
            if source_root.is_dir() else []
        )
        settings_path = data_root / "settings.json"
        settings_status = "missing"
        if settings_path.is_file():
            try:
                settings_data = json.loads(settings_path.read_text(encoding="utf-8"))
                settings_status = "valid_json" if isinstance(settings_data, dict) else "invalid_shape"
            except (OSError, ValueError):
                settings_status = "unreadable_or_invalid_json"

        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "error": f"{type(error).__name__}: {error}" if isinstance(error, BaseException) else str(error),
            "traceback": traceback.format_exc()[-12000:] if isinstance(error, BaseException) else "",
            "environment": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "project_root": str(self.project_root),
                "project_exists": self.project_root.is_dir(),
                "source_exists": (self.project_root / "src" / "oblivion").is_dir(),
                "mods_exists": (self.project_root / "mods").is_dir(),
            },
            "pending_mod_failures": pending_mod_failures,
            "databases": databases,
            "settings_status": settings_status,
            "source_inventory": {
                "python_file_count": len(source_files),
                "key_files_present": {
                    name: (self.project_root / name).is_file()
                    for name in ("pyproject.toml", "Launch Oblivion.bat", "launch.ps1")
                },
                "modules": source_files[:250],
            },
            "logs": logs,
            "recent_incidents": [
                {"timestamp": item.get("timestamp"), "request": item.get("request"),
                 "status": item.get("status"), "error": item.get("error")}
                for item in self._history()[-5:]
            ],
        }

    def record_automatic_recovery(
        self, *, category: str, summary: str, details: str,
        repaired_settings: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist a deterministic repair performed without language-model inference."""
        incident = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request": "Automatic runtime self-repair",
            "category": str(category)[:120],
            "error": str(details)[:12000],
            "status": "recovered",
            "summary": str(summary)[:1000],
            "repair": {
                "kind": "deterministic_configuration_recovery",
                "repaired_settings": repaired_settings or {},
            },
        }
        history = self._history()
        history.append(incident)
        self._save(history)
        return incident

    def recover(
        self, *, request: str, error: BaseException, model: Any
    ) -> dict[str, Any]:
        """Record an incident, attempt one reversible repair, and record its outcome."""
        evidence = self.inspect(error)
        incident = {
            "timestamp": evidence["timestamp"],
            "request": request[:2000],
            "error": evidence["error"],
            "diagnostics": evidence,
            "status": "diagnosed",
            "repair": None,
        }
        history = self._history()
        history.append(incident)
        self._save(history)

        # One bounded attempt. CodeModEngine stages changes as reversible mods and
        # validates syntax plus the isolated project test suite before writing them.
        from oblivion.code_mods import CodeModEngine

        repair_request = (
            "AUTONOMOUS FAILURE RECOVERY. The user's original request failed. "
            "Inspect the project and diagnose the actual cause using the supplied "
            "runtime evidence. Implement the smallest safe, complete repair that "
            "addresses the cause and preserves the original user intent. Add or update "
            "tests when appropriate. Do not merely explain the failure. If evidence "
            "does not support a safe repair, make no speculative changes and explain why.\n\n"
            f"ORIGINAL USER REQUEST:\n{request[:2000]}\n\n"
            f"FAILURE AND DIAGNOSTIC EVIDENCE:\n"
            + json.dumps(evidence, ensure_ascii=False, indent=2)[:24000]
        )
        try:
            result = CodeModEngine(self.project_root).apply_request(repair_request, model)
            incident["status"] = "repair_staged" if result.get("operations") else "no_change"
            incident["repair"] = {
                "operations": result.get("operations", []),
                "checks": result.get("checks", {}),
            }
        except Exception as repair_error:
            incident["status"] = "recovery_failed"
            incident["repair"] = {
                "error": f"{type(repair_error).__name__}: {repair_error}"[-12000:],
                "traceback": traceback.format_exc()[-12000:],
            }
        finally:
            incident["completed_at"] = datetime.now(timezone.utc).isoformat()
            self._save(history)
        return incident
