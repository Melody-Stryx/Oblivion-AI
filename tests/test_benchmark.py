import json
from pathlib import Path

import pytest

from oblivion import benchmark


def test_dataset_load_and_label_matching(tmp_path, monkeypatch):
    image = tmp_path / "sample.png"
    image.write_bytes(b"fake image bytes")
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text(json.dumps({
        "id": "desktop",
        "image": "sample.png",
        "prompt": "Describe the visible interface.",
        "expected_contains": ["toolbar", "settings"],
    }) + "\n", encoding="utf-8")
    cases = benchmark.load_dataset(dataset)
    assert len(cases) == 1
    assert cases[0].case_id == "desktop"
    assert cases[0].expected_contains == ("toolbar", "settings")

    monkeypatch.setattr(benchmark, "_resource_snapshot", lambda: {
        "cpu_percent": 1.0, "ram_percent": 2.0, "ram_used_gb": 3.0,
        "gpu_util_percent": 4.0, "gpu_memory_used_gb": 5.0,
        "gpu_memory_total_gb": 16.0,
    })
    monkeypatch.setattr(benchmark, "_ask_ollama", lambda *args: "A toolbar with Settings.")
    result = benchmark.run_model("vision:test", cases, warmup=False)
    assert result["accuracy"] == 1.0
    assert result["samples"][0]["passed"] is True
    assert result["samples"][0]["missing"] == []



def test_run_model_honors_cancellation_before_warmup(tmp_path, monkeypatch):
    from threading import Event

    image = tmp_path / "sample.png"
    image.write_bytes(b"x")
    case = benchmark.BenchmarkCase(
        image=image, prompt="Describe it", expected_contains=("window",), case_id="cancel",
    )
    cancelled = Event()
    cancelled.set()
    monkeypatch.setattr(
        benchmark, "_ask_ollama",
        lambda *args: pytest.fail("A cancelled benchmark must not call Ollama."),
    )
    with pytest.raises(InterruptedError, match="cancelled"):
        benchmark.run_model("vision:test", [case], cancel_event=cancelled)



def test_dataset_rejects_missing_image_and_bad_labels(tmp_path):
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text(json.dumps({
        "image": "missing.png", "prompt": "Read it", "expected_contains": ["OK"],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="image does not exist"):
        benchmark.load_dataset(dataset)

    image = tmp_path / "image.png"
    image.write_bytes(b"x")
    dataset.write_text(json.dumps({
        "image": "image.png", "prompt": "Read it", "expected_contains": [],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="expected_contains"):
        benchmark.load_dataset(dataset)


@pytest.mark.parametrize("endpoint", [
    "https://example.com", "http://192.168.1.10:11434",
    "http://user:pass@127.0.0.1:11434", "http://127.0.0.1:11434/api",
])
def test_benchmark_rejects_non_loopback_endpoint(endpoint):
    with pytest.raises(ValueError, match="local Ollama URL"):
        benchmark._local_endpoint(endpoint)


def test_model_must_be_installed_and_is_not_downloaded(tmp_path, monkeypatch):
    image = tmp_path / "image.png"
    image.write_bytes(b"x")
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text(json.dumps({
        "image": "image.png", "prompt": "Read it", "expected_contains": ["OK"],
    }), encoding="utf-8")
    monkeypatch.setattr(benchmark, "installed_models", lambda endpoint: ["installed:vision"])
    with pytest.raises(RuntimeError, match="not installed"):
        benchmark.run_benchmark(dataset, ["missing:vision"])



def test_default_selection_only_includes_installed_vision_models(tmp_path, monkeypatch):
    image = tmp_path / "image.png"
    image.write_bytes(b"x")
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text(json.dumps({
        "image": "image.png", "prompt": "Read it", "expected_contains": ["OK"],
    }), encoding="utf-8")
    monkeypatch.setattr(benchmark, "installed_models", lambda endpoint: [
        "qwen2.5vl:7b", "qwen3-vl:8b", "llama3.2:3b", "nomic-embed-text",
    ])
    seen = []
    monkeypatch.setattr(benchmark, "run_model", lambda model, cases, **kwargs: (
        seen.append(model) or {
            "model": model, "accuracy": 1.0, "mean_latency_seconds": 1.0,
            "passed": 1, "cases": 1, "samples": [],
        }
    ))
    benchmark.run_benchmark(dataset)
    assert seen == ["qwen2.5vl:7b", "qwen3-vl:8b"]


def test_default_selection_fails_clearly_without_installed_vision_models(tmp_path, monkeypatch):
    image = tmp_path / "image.png"
    image.write_bytes(b"x")
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text(json.dumps({
        "image": "image.png", "prompt": "Read it", "expected_contains": ["OK"],
    }), encoding="utf-8")
    monkeypatch.setattr(benchmark, "installed_models", lambda endpoint: ["llama3.2:3b"])
    with pytest.raises(RuntimeError, match="No installed vision-capable"):
        benchmark.run_benchmark(dataset)


def test_run_benchmark_writes_ranked_report(tmp_path, monkeypatch):
    image = tmp_path / "image.png"
    image.write_bytes(b"x")
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text(json.dumps({
        "image": "image.png", "prompt": "Read it", "expected_contains": ["OK"],
    }), encoding="utf-8")
    monkeypatch.setattr(benchmark, "installed_models", lambda endpoint: ["slow", "fast"])
    monkeypatch.setattr(benchmark, "run_model", lambda model, cases, **kwargs: {
        "model": model, "accuracy": 1.0 if model == "fast" else 0.0,
        "mean_latency_seconds": 1.0, "passed": 1 if model == "fast" else 0,
        "cases": 1, "samples": [],
    })
    target = tmp_path / "report.json"
    report = benchmark.run_benchmark(dataset, ["slow", "fast"], output=target)
    assert report["models"][0]["model"] == "fast"
    assert json.loads(target.read_text(encoding="utf-8"))["schema_version"] == 1
    assert "No model is automatically selected" in report["selection_note"]
