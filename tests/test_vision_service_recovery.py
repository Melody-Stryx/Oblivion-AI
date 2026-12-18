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
        if calls["count"] <= 2:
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



def test_close_stops_only_the_managed_ollama_process():
    class ManagedProcess:
        def __init__(self):
            self.terminated = False
            self.waited = []
            self.killed = False

        def poll(self):
            return None

        def terminate(self):
            self.terminated = True

        def wait(self, timeout):
            self.waited.append(timeout)
            return 0

        def kill(self):
            self.killed = True

    analyzer = LocalVisionAnalyzer()
    process = ManagedProcess()
    analyzer._managed_process = process

    analyzer.close()

    assert process.terminated
    assert process.waited == [5]
    assert not process.killed
    assert analyzer._managed_process is None


def test_close_does_not_stop_an_external_ollama_service():
    analyzer = LocalVisionAnalyzer()
    analyzer._managed_process = None

    analyzer.close()

    assert analyzer._managed_process is None


def test_close_kills_managed_ollama_if_termination_times_out():
    class StubbornProcess:
        def __init__(self):
            self.killed = False
            self.wait_calls = 0

        def poll(self):
            return None

        def terminate(self):
            return None

        def wait(self, timeout):
            self.wait_calls += 1
            if self.wait_calls == 1:
                raise __import__("subprocess").TimeoutExpired("ollama", timeout)
            return 0

        def kill(self):
            self.killed = True

    analyzer = LocalVisionAnalyzer()
    process = StubbornProcess()
    analyzer._managed_process = process

    analyzer.close()

    assert process.killed
    assert process.wait_calls == 2
