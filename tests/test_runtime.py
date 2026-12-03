import json
import threading
import time

import pytest

from oblivion.runtime import RuntimeAlreadyRunning, RuntimeSupervisor, _active_status


def _wait_for_state(path, expected, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            state = json.loads(path.read_text(encoding="utf-8")).get("state")
        except (OSError, ValueError):
            state = None
        if state == expected:
            return
        time.sleep(0.01)
    raise AssertionError(f"Runtime did not reach state {expected!r}.")


def test_supervisor_runs_independently_and_stops_gracefully(tmp_path):
    supervisor = RuntimeSupervisor(tmp_path, interval=0.01)
    worker = threading.Thread(target=supervisor.run)
    worker.start()
    status_path = tmp_path / "runtime_status.json"
    _wait_for_state(status_path, "running")
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if json.loads(status_path.read_text(encoding="utf-8")).get("system"):
            break
        time.sleep(0.01)

    status = _active_status(tmp_path)
    assert status["pid"] > 0
    assert "system" in status
    assert status["instance_id"]
    assert status["system"]["cpu_percent"] >= 0
    assert "memory" in status["system"]
    assert "gpus" in status["system"]

    assert supervisor.request_stop()
    worker.join(timeout=2.0)

    assert not worker.is_alive()
    assert _active_status(tmp_path)["state"] == "stopped"


def test_supervisor_enforces_single_instance_lock(tmp_path):
    first = RuntimeSupervisor(tmp_path, interval=0.01)
    second = RuntimeSupervisor(tmp_path, interval=0.01)
    first._acquire_lock()
    try:
        with pytest.raises(RuntimeAlreadyRunning):
            second._acquire_lock()
    finally:
        first._release_lock()

    # Releasing the first owner must make the runtime startable again.
    second.run(max_iterations=1)


def test_stale_stop_request_cannot_stop_a_new_runtime_instance(tmp_path):
    supervisor = RuntimeSupervisor(tmp_path, interval=0.01)
    supervisor.stop_path.write_text(
        json.dumps({"instance_id": "an-old-runtime"}),
        encoding="utf-8",
    )
    supervisor.run(max_iterations=2)
    assert _active_status(tmp_path)["state"] == "stopped"


def test_detached_runtime_can_start_report_status_and_stop(tmp_path):
    from oblivion.runtime import start_runtime, stop_runtime

    assert start_runtime(tmp_path)
    assert not start_runtime(tmp_path)
    assert _active_status(tmp_path)["state"] == "running"
    try:
        assert stop_runtime(tmp_path, timeout=15.0)
        assert _active_status(tmp_path)["state"] == "stopped"
    finally:
        stop_runtime(tmp_path, timeout=15.0)


def test_startup_accepts_a_different_live_supervisor_after_launch_race(tmp_path, monkeypatch):
    from oblivion import runtime

    class ExistingHealthySupervisor:
        pid = 54321
        returncode = None

        def poll(self):
            return None

    monkeypatch.setattr(runtime.subprocess, "Popen", lambda *args, **kwargs: ExistingHealthySupervisor())
    statuses = iter((
        {"state": "stale", "pid": 99999},
        {"state": "running", "pid": 12345},
    ))
    monkeypatch.setattr(runtime, "_active_status", lambda _root: next(statuses))

    # The status belongs to the other process that won the single-instance race.
    assert runtime.start_runtime(tmp_path)


def test_dead_starting_process_is_reported_as_stale(tmp_path):
    status_path = tmp_path / "runtime_status.json"
    status_path.write_text(
        json.dumps({"state": "starting", "pid": 99999999}),
        encoding="utf-8",
    )
    assert _active_status(tmp_path)["state"] == "stale"


def test_status_is_written_atomically_and_contains_heartbeat(tmp_path):
    supervisor = RuntimeSupervisor(tmp_path, interval=0.01)
    supervisor.run(max_iterations=1)
    status = json.loads((tmp_path / "runtime_status.json").read_text(encoding="utf-8"))
    assert status["state"] == "stopped"
    assert status["heartbeat_at"]
    assert status["started_at"]
    assert status["pid"] > 0
