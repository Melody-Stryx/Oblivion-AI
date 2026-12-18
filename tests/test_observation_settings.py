import json

from oblivion.config import Settings


def test_observation_intervals_have_defaults_and_persist(tmp_path):
    path = tmp_path / "settings.json"
    settings = Settings.load(path)
    assert settings.observation_interval_seconds == 4
    assert settings.game_observation_interval_seconds == 8
    assert settings.observation_auto_accept_threshold == 0.70

    settings.observation_interval_seconds = 12
    settings.game_observation_interval_seconds = 24
    settings.observation_auto_accept_threshold = 0.85
    settings.save(path)

    restored = Settings.load(path)
    assert restored.observation_interval_seconds == 12
    assert restored.game_observation_interval_seconds == 24
    assert restored.observation_auto_accept_threshold == 0.85


def test_observation_intervals_are_bounded_when_loading(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({
        "observation_interval_seconds": 0,
        "game_observation_interval_seconds": 9999,
        "observation_auto_accept_threshold": 1.5,
    }), encoding="utf-8")

    settings = Settings.load(path)
    assert settings.observation_interval_seconds == 1
    assert settings.game_observation_interval_seconds == 300
    assert settings.observation_auto_accept_threshold == 1.0
