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


def test_downloads_missing_vision_model_automatically(monkeypatch):
    analyzer = LocalVisionAnalyzer(VisionConfig("http://127.0.0.1:11434", "qwen2.5vl:7b"))
    calls = []

    monkeypatch.setattr(analyzer, "_ollama_executable", lambda: "ollama")
    monkeypatch.setattr(
        "oblivion.providers.subprocess.run",
        lambda args, **kwargs: calls.append(args)
        or __import__("subprocess").CompletedProcess(args, 0, stdout="success", stderr=""),
    )
    monkeypatch.setattr(
        analyzer, "_ensure_service",
        lambda: {"models": [{"name": "qwen2.5vl:7b"}]},
    )

    analyzer._ensure_model({"models": []})

    assert calls == [["ollama", "pull", "qwen2.5vl:7b"]]


def test_model_pull_failure_is_reported_for_retry(monkeypatch):
    analyzer = LocalVisionAnalyzer(VisionConfig("http://127.0.0.1:11434", "qwen2.5vl:7b"))
    monkeypatch.setattr(analyzer, "_ollama_executable", lambda: "ollama")
    monkeypatch.setattr(
        "oblivion.providers.subprocess.run",
        lambda args, **kwargs: __import__("subprocess").CompletedProcess(
            args, 1, stdout="", stderr="registry unavailable"
        ),
    )

    with pytest.raises(VisionServiceUnavailable, match="registry unavailable"):
        analyzer._ensure_model({"models": []})
