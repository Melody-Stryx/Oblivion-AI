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


def test_supervisor_reports_running_before_slow_monitor_initialisation_completes(tmp_path, monkeypatch):
    from oblivion import runtime

    initialising = threading.Event()
    release = threading.Event()

    class SlowMonitor:
        def __init__(self):
            initialising.set()
            assert release.wait(5.0)

        def snapshot(self):
            return {
                "captured_at": time.time(),
                "cpu_percent": 12.0,
                "events": [],
                "monitor_errors": [],
            }

    monkeypatch.setattr(runtime, "RuntimeMonitor", SlowMonitor)
    supervisor = RuntimeSupervisor(tmp_path, interval=0.02)
    worker = threading.Thread(target=supervisor.run)
    worker.start()
    try:
        assert initialising.wait(1.0)
        status = _active_status(tmp_path)
        assert status["state"] == "running"
        assert status["monitor_state"] == "initializing"
    finally:
        release.set()

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        status = _active_status(tmp_path)
        if status.get("monitor_state") == "ready":
            break
        time.sleep(0.01)

    assert status["state"] == "running"
    assert status["monitor_state"] == "ready"
    assert status["system"]["telemetry_state"] == "ready"
    assert supervisor.request_stop()
    worker.join(timeout=2.0)
    assert not worker.is_alive()


def test_monitor_initialisation_failure_is_degraded_and_retried(tmp_path, monkeypatch):
    from oblivion import runtime

    attempts = {"count": 0}

    class FlakyMonitor:
        def __init__(self):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RuntimeError("temporary telemetry initialisation failure")

        def snapshot(self):
            return {
                "captured_at": time.time(),
                "cpu_percent": 8.0,
                "events": [],
                "monitor_errors": [],
            }

    monkeypatch.setattr(runtime, "RuntimeMonitor", FlakyMonitor)
    supervisor = RuntimeSupervisor(tmp_path, interval=0.02)
    worker = threading.Thread(target=supervisor.run)
    worker.start()
    try:
        deadline = time.monotonic() + 2.0
        status = _active_status(tmp_path)
        while time.monotonic() < deadline:
            status = _active_status(tmp_path)
            if status.get("monitor_state") == "ready":
                break
            time.sleep(0.01)

        assert status["state"] == "running"
        assert status["monitor_state"] == "ready"
        assert status["system"]["telemetry_state"] == "ready"
        assert attempts["count"] >= 2
    finally:
        assert supervisor.request_stop()
        worker.join(timeout=2.0)
    assert not worker.is_alive()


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


def test_supervisor_routes_runtime_events_through_persistent_cognitive_attention(tmp_path, monkeypatch):
    from oblivion import runtime
    from oblivion.cognition import CognitiveRuntime

    event_time = "2026-12-05T06:00:00+00:00"

    class EventMonitor:
        def snapshot(self):
            return {
                "captured_at": time.time(),
                "events": [{
                    "timestamp": event_time,
                    "type": "cpu_pressure",
                    "state": "active",
                    "severity": "warning",
                    "message": "CPU utilisation exceeded the pressure threshold.",
                }],
                "monitor_errors": [],
            }

    monkeypatch.setattr(runtime, "RuntimeMonitor", EventMonitor)
    supervisor = RuntimeSupervisor(tmp_path, interval=0.01)
    supervisor.run(max_iterations=1)

    status = _active_status(tmp_path)
    cognition = status["system"]["cognition"]
    assert cognition["event_counts"]["attended"] == 1
    assert cognition["focus"]["kind"] == "system_alert"
    assert cognition["last_decision"]["action"] == "investigate"

    persisted = CognitiveRuntime(tmp_path / "conversations.sqlite3").state()
    assert persisted["focus"]["event_id"] == "cpu_pressure:active:" + event_time
