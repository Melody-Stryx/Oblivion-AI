from __future__ import annotations

import requests
import pytest

from oblivion.providers import LocalVisionAnalyzer, VisionConfig, VisionServiceUnavailable


class _Response:
    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {"models": [{"name": "qwen2.5vl:7b"}]}


class _Process:
    def poll(self):
        return None


def test_starts_ollama_when_local_api_is_unavailable(monkeypatch):
    analyzer = LocalVisionAnalyzer(VisionConfig("http://127.0.0.1:11434", "qwen2.5vl:7b"))
    calls = {"count": 0}
    started = []

    def get(_url, timeout):
        calls["count"] += 1
        if calls["count"] == 1:
            raise requests.ConnectionError("connection refused")
        return _Response()

    monkeypatch.setattr("oblivion.providers.requests.get", get)
    monkeypatch.setattr(analyzer, "_ollama_executable", lambda: "ollama")
    monkeypatch.setattr(
        "oblivion.providers.subprocess.Popen",
        lambda *args, **kwargs: started.append((args, kwargs)) or _Process(),
    )

    tags = analyzer._ensure_service()

    assert tags["models"][0]["name"] == "qwen2.5vl:7b"
    assert len(started) == 1
    assert started[0][0][0] == ["ollama", "serve"]


def test_reports_missing_ollama_installation_without_crashing(monkeypatch):
    analyzer = LocalVisionAnalyzer(VisionConfig("http://127.0.0.1:11434", "qwen2.5vl:7b"))
    monkeypatch.setattr(
        "oblivion.providers.requests.get",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(requests.ConnectionError("refused")),
    )
    monkeypatch.setattr(analyzer, "_ollama_executable", lambda: None)

    with pytest.raises(VisionServiceUnavailable, match="Ollama is not running"):
        analyzer._ensure_service()


def test_reports_configured_model_missing_from_local_ollama():
    analyzer = LocalVisionAnalyzer(VisionConfig("http://127.0.0.1:11434", "missing:latest"))

    with pytest.raises(RuntimeError, match="ollama pull missing:latest"):
        analyzer._ensure_model({"models": []})
