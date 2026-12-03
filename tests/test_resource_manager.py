from oblivion.resource_manager import ResourceManager, ResourceSnapshot


def snapshot(**overrides):
    values = {
        "cpu_percent": 20.0,
        "ram_percent": 40.0,
        "ram_available_gb": 30.0,
        "gpu_util_percent": 15.0,
        "gpu_memory_percent": 20.0,
        "foreground_process": "explorer.exe",
        "foreground_title": "Desktop",
        "fullscreen": False,
        "game_like": False,
    }
    values.update(overrides)
    return ResourceSnapshot(**values)


def test_idle_machine_observes_at_normal_cadence():
    decision = ResourceManager.decide(snapshot())
    assert decision.mode == "local"
    assert decision.analysis_cooldown >= 3.5


def test_game_keeps_local_observation_but_reduces_frequency():
    decision = ResourceManager.decide(snapshot(game_like=True))
    assert decision.mode == "local"
    assert decision.analysis_cooldown >= 8.0


def test_critical_resource_pressure_pauses_observation():
    decision = ResourceManager.decide(snapshot(cpu_percent=97.0))
    assert decision.mode == "paused"


def test_vram_pressure_defers_observation_without_cloud():
    decision = ResourceManager.decide(snapshot(gpu_memory_percent=94.0))
    assert decision.mode == "defer"



def test_normal_observation_frequency_is_configurable():
    decision = ResourceManager.decide(
        snapshot(), normal_interval=15.0, game_interval=30.0, base_cooldown=15.0
    )
    assert decision.analysis_cooldown == 15.0


def test_game_observation_frequency_is_configurable():
    decision = ResourceManager.decide(
        snapshot(game_like=True),
        normal_interval=5.0,
        game_interval=25.0,
        base_cooldown=5.0,
    )
    assert decision.analysis_cooldown == 25.0

def test_resource_manager_primes_cpu_sampler_before_first_snapshot(monkeypatch):
    calls = []
    monkeypatch.setattr("oblivion.resource_manager.psutil.cpu_percent", lambda interval=None: calls.append(interval) or 0.0)
    monkeypatch.setattr(ResourceManager, "_read_processes", staticmethod(dict))

    manager = ResourceManager()

    assert calls == [None]
    assert manager._process_snapshot == {}
