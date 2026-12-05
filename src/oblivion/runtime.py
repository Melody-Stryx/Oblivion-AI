"""Independent lifecycle supervisor and lightweight monitor for Oblivion's runtime.

Cognitive workers will be moved under this supervisor incrementally, avoiding two
independent copies of the inference model competing for the same resources.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil

from oblivion.config import data_directory
from oblivion.runtime_monitor import RuntimeMonitor\nfrom oblivion.cognition import CognitiveEvent, CognitiveRuntime

_LOG = logging.getLogger("oblivion.runtime")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class RuntimeAlreadyRunning(RuntimeError):
    """Raised when another supervisor already owns the runtime lock."""


class RuntimeSupervisor:
    """Long-lived, GUI-independent process that owns Oblivion's runtime lifecycle."""

    def __init__(
        self,
        state_dir: Path | None = None,
        *,
        interval: float = 5.0,
    ) -> None:
        self.state_dir = Path(state_dir or data_directory())
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.status_path = self.state_dir / "runtime_status.json"
        self.lock_path = self.state_dir / "runtime.lock"
        self.stop_path = self.state_dir / "runtime_stop.json"
        self.interval = max(0.25, float(interval))
        self.instance_id = uuid.uuid4().hex
        self.started_at: str | None = None
        self._stop_event = threading.Event()
        self._lock_stream = None
        self._windows_mutex = None
        self._windows_kernel32 = None
        self.monitor: RuntimeMonitor | None = None
        self.monitor_state = "not_started"
        self.monitor_error = ""
        self.cognition: CognitiveRuntime | None = None
        self.cognition_error = ""

    def _acquire_lock(self) -> None:
        if os.name == "nt":
            import ctypes
            import hashlib

            identity = hashlib.sha256(
                str(self.state_dir.resolve()).casefold().encode("utf-8")
            ).hexdigest()[:24]
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.CreateMutexW.argtypes = [
                ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p
            ]
            kernel32.CreateMutexW.restype = ctypes.c_void_p
            ctypes.set_last_error(0)
            handle = kernel32.CreateMutexW(
                None, True, "Local\\OblivionRuntime-" + identity
            )
            if not handle:
                raise ctypes.WinError(ctypes.get_last_error())
            if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
                kernel32.CloseHandle(handle)
                raise RuntimeAlreadyRunning(
                    "Oblivion's runtime supervisor is already running."
                )
            self._windows_mutex = handle
            self._windows_kernel32 = kernel32
            return

        import fcntl

        stream = self.lock_path.open("a+b")
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            stream.close()
            raise RuntimeAlreadyRunning(
                "Oblivion's runtime supervisor is already running."
            ) from exc
        self._lock_stream = stream

    def _release_lock(self) -> None:
        if self._windows_mutex is not None:
            handle, self._windows_mutex = self._windows_mutex, None
            try:
                self._windows_kernel32.ReleaseMutex(handle)
            finally:
                self._windows_kernel32.CloseHandle(handle)
                self._windows_kernel32 = None
            return

        stream, self._lock_stream = self._lock_stream, None
        if stream is not None:
            try:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
            finally:
                stream.close()

    def _write_status(
        self, state: str, *, error: str = "", system: dict[str, Any] | None = None
    ) -> None:
        previous = _read_json(self.status_path)
        payload = {
            "state": state,
            "pid": os.getpid(),
            "instance_id": self.instance_id,
            "started_at": self.started_at,
            "heartbeat_at": _now(),
            "updated_at": _now(),
            "error": error[:2000],
            "supervisor_version": 3,
            "monitor_state": self.monitor_state,
            "monitor_error": self.monitor_error[:2000],
            "system": system if system is not None else previous.get("system"),
        }
        if state == "running":
            payload["last_running_state"] = previous.get("last_running_state", "starting")
        _atomic_json(self.status_path, payload)

    def request_stop(self) -> bool:
        status = _read_json(self.status_path)
        if status.get("state") not in {"starting", "running"}:
            return False
        instance_id = str(status.get("instance_id", ""))
        if not instance_id:
            return False
        _atomic_json(self.stop_path, {
            "instance_id": instance_id,
            "requested_at": _now(),
        })
        return True

    def _stop_requested(self) -> bool:
        request = _read_json(self.stop_path)
        return bool(
            request
            and request.get("instance_id") == self.instance_id
        )

    def run(self, *, max_iterations: int | None = None) -> None:
        """Run until a stop request or OS signal asks for a graceful shutdown.

        Supervisor liveness is independent of telemetry readiness. Publish the
        running state immediately after acquiring the single-instance lock so a
        slow process/GPU probe cannot make the launcher report a false startup
        failure. Telemetry initialisation is reported separately and retried.
        """
        self._acquire_lock()
        self.started_at = _now()
        iterations = 0
        try:
            self.stop_path.unlink(missing_ok=True)
            self.monitor_state = "initializing"
            self.monitor_error = ""
            try:
                self.cognition = CognitiveRuntime(self.state_dir / "conversations.sqlite3")
                self.cognition_error = ""
                _LOG.info("Cognitive coordination layer initialised.")
            except Exception as exc:
                self.cognition = None
                self.cognition_error = f"{type(exc).__name__}: {exc}"[:240]
                _LOG.exception("Cognitive coordination initialisation failed; supervisor remains available.")
            self._write_status(
                "running",
                system={
                    "captured_at": time.time(),
                    "telemetry_state": "initializing",
                    "events": [],
                    "monitor_errors": [],
                },
            )
            _LOG.info("Runtime supervisor started (PID %s).", os.getpid())
            while not self._stop_event.is_set():
                if self._stop_requested():
                    break

                if self.monitor is None:
                    self.monitor_state = "initializing"
                    self.monitor_error = ""
                    self._write_status(
                        "running",
                        system={
                            "captured_at": time.time(),
                            "telemetry_state": "initializing",
                            "events": [],
                            "monitor_errors": [],
                        },
                    )
                    try:
                        self.monitor = RuntimeMonitor()
                        self.monitor_state = "ready"
                        _LOG.info("Runtime telemetry monitor initialised.")
                    except Exception as exc:
                        self.monitor_state = "degraded"
                        self.monitor_error = f"{type(exc).__name__}: {exc}"[:240]
                        _LOG.exception(
                            "Runtime monitor initialisation failed; it will be retried."
                        )

                if self.monitor is None:
                    system = {
                        "captured_at": time.time(),
                        "telemetry_state": "degraded",
                        "events": [],
                        "monitor_errors": [self.monitor_error or "Runtime monitor unavailable."],
                    }
                else:
                    try:
                        system = self.monitor.snapshot()
                        system["telemetry_state"] = "ready"
                        self.monitor_state = "ready"
                        self.monitor_error = ""
                    except Exception as exc:
                        self.monitor_state = "degraded"
                        self.monitor_error = f"{type(exc).__name__}: {exc}"[:240]
                        _LOG.exception("Runtime monitoring sample failed.")
                        system = {
                            "captured_at": time.time(),
                            "telemetry_state": "degraded",
                            "events": [],
                            "monitor_errors": [self.monitor_error],
                        }

                if self.cognition is not None:
                    try:
                        for event in system.get("events", []):
                            event_id = ":".join((
                                str(event.get("type", "event")),
                                str(event.get("state", "unknown")),
                                str(event.get("timestamp", "")),
                            ))
                            active = event.get("state") == "active"
                            severity = event.get("severity", "info")
                            self.cognition.publish(CognitiveEvent(
                                id=event_id,
                                kind="system_alert" if severity == "warning" else "system_event",
                                content=str(event.get("message", "Runtime event")),
                                source="runtime_monitor",
                                relevance=0.8 if active else 0.35,
                                urgency=0.85 if active and severity == "warning" else 0.15,
                                novelty=0.7,
                                significance=0.8 if active and severity == "warning" else 0.35,
                            ))
                        # The supervisor makes lightweight control decisions only.
                        # Model deliberation stays in the foreground application path.
                        attended = self.cognition.attend_next()
                        system["cognition"] = self.cognition.state()
                        if attended is not None:
                            system["cognition"]["last_attended_event"] = attended["id"]
                    except Exception as exc:
                        self.cognition_error = f"{type(exc).__name__}: {exc}"[:240]
                        system["cognition_error"] = self.cognition_error
                        _LOG.exception("Cognitive coordination cycle failed.")
                elif self.cognition_error:
                    system["cognition_state"] = "degraded"
                    system["cognition_error"] = self.cognition_error

                self._write_status("running", system=system)
                iterations += 1
                if max_iterations is not None and iterations >= max_iterations:
                    break
                self._stop_event.wait(self.interval)
        except Exception as exc:
            _LOG.exception("Runtime supervisor failed.")
            self._write_status("failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            if _read_json(self.status_path).get("state") != "failed":
                self._write_status("stopped")
            self.stop_path.unlink(missing_ok=True)
            self._release_lock()
            _LOG.info("Runtime supervisor stopped.")


def _pid_is_alive(pid: object) -> bool:
    try:
        value = int(pid)
        if value <= 0:
            return False
        return psutil.pid_exists(value)
    except (OSError, TypeError, ValueError, OverflowError, psutil.Error):
        return False


def _active_status(state_dir: Path | None = None) -> dict[str, Any]:
    root = Path(state_dir or data_directory())
    status = _read_json(root / "runtime_status.json")
    if status.get("state") in {"starting", "running"} and not _pid_is_alive(status.get("pid")):
        status["state"] = "stale"
    return status


def start_runtime(state_dir: Path | None = None) -> bool:
    """Start the supervisor; return False when one is already active."""
    root = Path(state_dir or data_directory())
    status = _active_status(root)
    if status.get("state") in {"starting", "running"}:
        return False

    log_dir = root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_stream = (log_dir / "runtime.log").open("ab")
    command = [sys.executable, "-m", "oblivion.runtime", "--state-dir", str(root), "run"]
    options: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": log_stream,
        "stderr": subprocess.STDOUT,
        "cwd": str(Path.cwd()),
        "close_fds": True,
    }
    if os.name == "nt":
        # The supervisor is a background process, not a second terminal.
        # CREATE_NO_WINDOW prevents python.exe from opening a blank console.
        options["creationflags"] = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )
    else:
        options["start_new_session"] = True
    try:
        process = subprocess.Popen(command, **options)
    finally:
        log_stream.close()

    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        status = _active_status(root)
        # Another launcher can win the single-instance race after our initial
        # status check. Any live supervisor for this state directory satisfies
        # the runtime requirement; it need not be the process we just spawned.
        if status.get("state") == "running":
            return True
        if process.poll() is not None:
            # A competing launcher may have started the healthy instance while
            # this process exited after encountering the single-instance lock.
            status = _active_status(root)
            if status.get("state") == "running":
                return True
            raise RuntimeError(
                f"Runtime supervisor exited during startup (code {process.returncode}). "
                f"See {log_dir / 'runtime.log'}."
            )
        time.sleep(0.1)
    raise RuntimeError(
        f"Runtime supervisor did not report healthy startup. See {log_dir / 'runtime.log'}."
    )


def stop_runtime(state_dir: Path | None = None, *, timeout: float = 15.0) -> bool:
    root = Path(state_dir or data_directory())
    status = _active_status(root)
    if status.get("state") not in {"starting", "running"}:
        return False
    supervisor = RuntimeSupervisor(root)
    if not supervisor.request_stop():
        return False
    deadline = time.monotonic() + max(0.1, timeout)
    while time.monotonic() < deadline:
        current = _active_status(root)
        if current.get("state") in {"stopped", "failed", "stale"}:
            return current.get("state") == "stopped"
        time.sleep(0.1)
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manage Oblivion's independent runtime supervisor.")
    parser.add_argument("--state-dir", type=Path, default=None)
    parser.add_argument("command", choices=("start", "run", "stop", "status"))
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        if args.command == "start":
            started = start_runtime(args.state_dir)
            print("Oblivion runtime started." if started else "Oblivion runtime is already running.")
            return 0
        if args.command == "stop":
            stopped = stop_runtime(args.state_dir)
            print("Oblivion runtime stopped." if stopped else "No running runtime supervisor was stopped.")
            return 0 if stopped else 1
        if args.command == "status":
            status = _active_status(args.state_dir)
            if not status:
                print("Oblivion runtime has not been started.")
                return 1
            print(json.dumps(status, ensure_ascii=False, indent=2))
            return 0 if status.get("state") == "running" else 1

        supervisor = RuntimeSupervisor(args.state_dir)
        stop_event = supervisor._stop_event

        def request_shutdown(_signum, _frame) -> None:
            stop_event.set()

        previous_handlers = {}
        for signum in (signal.SIGINT, signal.SIGTERM):
            try:
                previous_handlers[signum] = signal.signal(signum, request_shutdown)
            except (ValueError, OSError):
                continue
        try:
            supervisor.run()
        finally:
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)
        return 0
    except RuntimeAlreadyRunning as exc:
        print(str(exc), file=sys.stderr)
        return 0
    except Exception as exc:
        _LOG.exception("Runtime command failed.")
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
