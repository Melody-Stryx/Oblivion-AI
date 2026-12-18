from types import SimpleNamespace

from oblivion.runtime_monitor import RuntimeMonitor


def test_runtime_monitor_reports_system_and_process_state(monkeypatch):
    monitor = RuntimeMonitor(process_limit=3)
    monkeypatch.setattr("oblivion.runtime_monitor.psutil.cpu_percent", lambda interval=None: 37.5)
    monkeypatch.setattr(
        "oblivion.runtime_monitor.psutil.virtual_memory",
        lambda: SimpleNamespace(total=16 * 1024**3, available=8 * 1024**3, percent=50.0),
    )
    monkeypatch.setattr(
        "oblivion.runtime_monitor.psutil.swap_memory",
        lambda: SimpleNamespace(total=4 * 1024**3, used=1 * 1024**3, percent=25.0),
    )
    monkeypatch.setattr("oblivion.runtime_monitor.psutil.cpu_count", lambda logical=True: 16 if logical else 8)
    monkeypatch.setattr(
        monitor,
        "_read_processes",
        lambda: (
            [{"pid": 42, "name": "python.exe", "cpu_percent": 12.0, "memory_mb": 100.0}],
            {"pid": 42, "name": "python.exe", "cpu_percent": 12.0, "memory_mb": 100.0},
        ),
    )
    monkeypatch.setattr(
        monitor,
        "_read_gpus",
        lambda: [{
            "index": 0,
            "name": "RTX 4090 Laptop GPU",
            "utilization_percent": 22.0,
            "memory_total_gb": 16.0,
            "memory_used_gb": 4.1,
        }],
    )

    sample = monitor.snapshot()

    assert sample["cpu_percent"] == 37.5
    assert sample["memory"]["available_gb"] == 8.0
    assert sample["oblivion_desktop"]["pid"] == 42
    assert sample["gpus"][0]["utilization_percent"] == 22.0
    assert "gpu_monitoring" in sample
    assert sample["monitor_errors"] == []


def test_gpu_probe_failure_does_not_break_runtime_monitor(monkeypatch):
    monitor = RuntimeMonitor()
    monkeypatch.setattr(
        monitor,
        "_read_gpus",
        lambda: (_ for _ in ()).throw(RuntimeError("driver unavailable")),
    )

    sample = monitor.snapshot()

    assert sample["gpus"] == []
    assert any("GPU metrics: RuntimeError" in error for error in sample["monitor_errors"])

def test_runtime_monitor_emits_and_clears_resource_and_app_events(monkeypatch):
    monitor = RuntimeMonitor()
    values = {"cpu": 96.0, "memory": 94.0, "swap": 91.0, "gpu": 93.0}
    monkeypatch.setattr("oblivion.runtime_monitor.psutil.cpu_percent", lambda interval=None: values["cpu"])
    monkeypatch.setattr(
        "oblivion.runtime_monitor.psutil.virtual_memory",
        lambda: SimpleNamespace(total=16 * 1024**3, available=1 * 1024**3, percent=values["memory"]),
    )
    monkeypatch.setattr(
        "oblivion.runtime_monitor.psutil.swap_memory",
        lambda: SimpleNamespace(total=4 * 1024**3, used=3.7 * 1024**3, percent=values["swap"]),
    )
    monkeypatch.setattr("oblivion.runtime_monitor.psutil.cpu_count", lambda logical=True: 16 if logical else 8)
    app = {"pid": 123, "name": "python.exe", "cpu_percent": 2.0, "memory_mb": 100.0}
    monkeypatch.setattr(monitor, "_read_processes", lambda: ([app], app))
    monkeypatch.setattr(
        monitor,
        "_read_gpus",
        lambda: [{
            "index": 0,
            "name": "RTX 4090 Laptop GPU",
            "memory_used_percent": values["gpu"],
        }],
    )

    first = monitor.snapshot()
    started = {event["type"] for event in first["events"] if event["state"] == "active"}
    assert {
        "desktop_process",
        "cpu_pressure",
        "memory_pressure",
        "swap_pressure",
        "gpu_memory_pressure_0",
    } <= started

    values.update(cpu=35.0, memory=55.0, swap=10.0, gpu=40.0)
    monkeypatch.setattr(monitor, "_read_processes", lambda: ([], None))
    second = monitor.snapshot()
    cleared = {
        event["type"] for event in second["events"] if event["state"] == "cleared"
    }
    assert {
        "desktop_process",
        "cpu_pressure",
        "memory_pressure",
        "swap_pressure",
        "gpu_memory_pressure_0",
    } <= cleared
    assert len(second["events"]) >= len(first["events"])
