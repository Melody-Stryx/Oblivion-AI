"""Reproducible, local-only benchmark for Ollama vision models.

Dataset format: one JSON object per line with image, prompt, and expected_contains.
Images are read from disk and sent only to the loopback Ollama API.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import statistics
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from threading import Event


DEFAULT_ENDPOINT = "http://127.0.0.1:11434"


def _local_endpoint(value: str) -> str:
    parsed = urllib.parse.urlsplit((value or DEFAULT_ENDPOINT).strip().rstrip("/"))
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
        or parsed.username or parsed.password or parsed.query or parsed.fragment
        or parsed.path not in {"", "/"}
    ):
        raise ValueError("Benchmark endpoint must be a local Ollama URL (127.0.0.1 or localhost).")
    return f"http://{parsed.hostname}:{parsed.port or 11434}"


@dataclass(frozen=True)
class BenchmarkCase:
    image: Path
    prompt: str
    expected_contains: tuple[str, ...]
    case_id: str


@dataclass
class SampleResult:
    case_id: str
    latency_seconds: float
    passed: bool
    matched: list[str]
    missing: list[str]
    response: str
    error: str | None = None


def load_dataset(path: Path) -> list[BenchmarkCase]:
    path = path.expanduser().resolve()
    cases: list[BenchmarkCase] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        try:
            item = json.loads(raw)
            image_value = item["image"]
            prompt = str(item["prompt"]).strip()
            expected = item["expected_contains"]
            if isinstance(expected, str):
                expected = [expected]
            if not isinstance(expected, list) or not expected:
                raise ValueError("expected_contains must be a non-empty string or list of strings")
            expected_values = tuple(str(value).strip() for value in expected if str(value).strip())
            image_path = (path.parent / str(image_value)).resolve()
            if not image_path.is_file():
                raise ValueError(f"image does not exist: {image_path}")
            if not prompt or not expected_values:
                raise ValueError("prompt and expected_contains must not be empty")
            cases.append(BenchmarkCase(
                image=image_path, prompt=prompt, expected_contains=expected_values,
                case_id=str(item.get("id") or f"line-{line_number}"),
            ))
        except (KeyError, TypeError, json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"Invalid dataset line {line_number}: {exc}") from exc
    if not cases:
        raise ValueError("Dataset contains no benchmark cases.")
    return cases


def installed_models(endpoint: str = DEFAULT_ENDPOINT, timeout: float = 5.0) -> list[str]:
    request = urllib.request.Request(f"{_local_endpoint(endpoint)}/api/tags")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Could not query local Ollama at {endpoint}: {exc}") from exc
    return sorted({
        str(item.get("name", "")).strip()
        for item in payload.get("models", [])
        if isinstance(item, dict) and str(item.get("name", "")).strip()
    })


def _resource_snapshot() -> dict[str, float | None]:
    import psutil

    result: dict[str, float | None] = {
        "cpu_percent": float(psutil.cpu_percent(interval=0.15)),
        "ram_percent": float(psutil.virtual_memory().percent),
        "ram_used_gb": float(psutil.virtual_memory().used / (1024 ** 3)),
        "gpu_util_percent": None,
        "gpu_memory_used_gb": None,
        "gpu_memory_total_gb": None,
    }
    try:
        import pynvml
        pynvml.nvmlInit()
        try:
            count = pynvml.nvmlDeviceGetCount()
            if count:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
                result["gpu_util_percent"] = float(util.gpu)
                result["gpu_memory_used_gb"] = float(memory.used / (1024 ** 3))
                result["gpu_memory_total_gb"] = float(memory.total / (1024 ** 3))
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        pass
    return result


def _ask_ollama(endpoint: str, model: str, case: BenchmarkCase, timeout: float) -> str:
    payload = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": case.prompt,
            "images": [base64.b64encode(case.image.read_bytes()).decode("ascii")],
        }],
        "stream": False,
        "keep_alive": "5m",
        "options": {"temperature": 0, "num_predict": 256, "num_ctx": 4096},
    }
    request = urllib.request.Request(
        f"{_local_endpoint(endpoint)}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.loads(response.read().decode("utf-8"))
    text = str(result.get("message", {}).get("content", "")).strip()
    if not text:
        raise RuntimeError("Ollama returned an empty response.")
    return text


def run_model(
    model: str, cases: list[BenchmarkCase], *, endpoint: str = DEFAULT_ENDPOINT,
    timeout: float = 240.0, warmup: bool = True,
    cancel_event: Event | None = None,
) -> dict[str, Any]:
    endpoint = _local_endpoint(endpoint)
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Benchmark cancelled by the user.")
    before = _resource_snapshot()
    samples: list[SampleResult] = []
    # Warm-up is deliberately excluded from measured sample accuracy and latency.
    if warmup:
        try:
            _ask_ollama(endpoint, model, cases[0], timeout)
        except Exception:
            pass

    for case in cases:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Benchmark cancelled by the user.")
        start = time.perf_counter()
        try:
            response = _ask_ollama(endpoint, model, case, timeout)
            elapsed = time.perf_counter() - start
            folded = response.casefold()
            matched = [term for term in case.expected_contains if term.casefold() in folded]
            missing = [term for term in case.expected_contains if term.casefold() not in folded]
            samples.append(SampleResult(
                case_id=case.case_id, latency_seconds=elapsed,
                passed=not missing, matched=matched, missing=missing, response=response,
            ))
        except Exception as exc:
            samples.append(SampleResult(
                case_id=case.case_id, latency_seconds=time.perf_counter() - start,
                passed=False, matched=[], missing=list(case.expected_contains),
                response="", error=f"{type(exc).__name__}: {exc}",
            ))

    after = _resource_snapshot()
    latencies = [sample.latency_seconds for sample in samples]
    passed = sum(sample.passed for sample in samples)
    return {
        "model": model,
        "cases": len(samples),
        "passed": passed,
        "errors": sum(sample.error is not None for sample in samples),
        "accuracy": passed / len(samples) if samples else 0.0,
        "mean_latency_seconds": statistics.mean(latencies) if latencies else None,
        "median_latency_seconds": statistics.median(latencies) if latencies else None,
        "p95_latency_seconds": sorted(latencies)[min(len(latencies) - 1, math.ceil(len(latencies) * .95) - 1)] if latencies else None,
        "resources_before": before,
        "resources_after": after,
        "samples": [asdict(sample) for sample in samples],
    }


def run_benchmark(
    dataset: Path, models: list[str] | None = None, *,
    endpoint: str = DEFAULT_ENDPOINT, timeout: float = 240.0,
    output: Path | None = None, cancel_event: Event | None = None,
) -> dict[str, Any]:
    cases = load_dataset(dataset)
    available = installed_models(endpoint)
    configured_model = os.getenv("OBLIVION_OLLAMA_MODEL", "").strip()
    if models is not None:
        selected = list(models)
    else:
        vision_markers = (
            "vl", "vision", "llava", "minicpm-v", "moondream", "bakllava",
            "gemma3", "granite3.2-vision", "internvl", "llama3.2-vision",
        )
        selected = [
            name for name in available
            if any(marker in name.casefold() for marker in vision_markers)
        ]
        if configured_model and configured_model in available and configured_model not in selected:
            selected.insert(0, configured_model)
    if not selected:
        raise RuntimeError(
            "No installed vision-capable Ollama model was detected. "
            "Install a vision model or pass its exact tag with --models."
        )
    missing = [name for name in selected if name not in available]
    if missing:
        raise RuntimeError(
            "These models are not installed in local Ollama: " + ", ".join(missing)
            + ". Install them first; this benchmark never downloads models automatically."
        )
    results = []
    for name in selected:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Benchmark cancelled by the user.")
        results.append(run_model(
            name, cases, endpoint=endpoint, timeout=timeout, cancel_event=cancel_event,
        ))
    results.sort(key=lambda item: (
        -item["accuracy"],
        item["mean_latency_seconds"] if item["mean_latency_seconds"] is not None else float("inf"),
    ))
    report = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "endpoint": _local_endpoint(endpoint),
        "dataset": str(Path(dataset).expanduser().resolve()),
        "dataset_cases": len(cases),
        "models": results,
        "selection_note": (
            "Ranking is descriptive only. No model is automatically selected. "
            "Accuracy is exact substring matching against dataset labels, not a human quality judgement."
        ),
    }
    if output:
        target = output.expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark installed local Ollama vision models.")
    parser.add_argument("--dataset", required=True, type=Path, help="JSONL file with labelled image cases.")
    parser.add_argument("--models", nargs="*", help="Exact installed Ollama model tags. Defaults to installed vision-capable models.")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="Loopback Ollama endpoint only.")
    parser.add_argument("--timeout", type=float, default=240.0, help="Per-image request timeout in seconds.")
    parser.add_argument("--output", type=Path, default=Path("benchmark-results/vision-benchmark.json"))
    args = parser.parse_args(argv)
    try:
        report = run_benchmark(
            args.dataset, args.models, endpoint=args.endpoint,
            timeout=max(10.0, args.timeout), output=args.output,
        )
    except Exception as exc:
        parser.exit(2, f"Benchmark failed: {type(exc).__name__}: {exc}\n")
    for result in report["models"]:
        print(
            f"{result['model']}: {result['passed']}/{result['cases']} "
            f"({result['accuracy']:.1%}), mean {result['mean_latency_seconds']:.2f}s"
        )
    print(f"Report: {args.output.resolve()}")
    print("No model was selected automatically.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
