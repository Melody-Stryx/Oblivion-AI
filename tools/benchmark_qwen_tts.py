from __future__ import annotations

import gc
import json
import os
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel


BASE_URL = "http://127.0.0.1:8000"
MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
SAMPLE_TEXT = (
    "I was thinking about what you said earlier. I don't think the obvious "
    "answer is necessarily the right one. Give me a moment to work through it."
)
VOICE_DESCRIPTION = (
    "An adult female voice with a natural mid-range pitch and a warm, slightly "
    "resonant tone. Clear articulation without sounding over-enunciated. Calm "
    "and composed, but not flat: let pitch, rhythm, and emphasis shift subtly "
    "with the meaning. Conversational pacing, natural pauses, and understated "
    "expression. Avoid an announcer delivery, exaggerated emotion, and "
    "artificial cheerfulness. Neutral General American English."
)
DATA_ROOT = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Oblivion"
OUTPUT_DIR = DATA_ROOT / "voice-benchmark"


def http_json(path: str, method: str = "GET") -> dict:
    request = urllib.request.Request(BASE_URL + path, data=b"" if method == "POST" else None, method=method)
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = response.read()
        return json.loads(payload.decode("utf-8")) if payload else {}


def kokoro_sample() -> tuple[float, bytes]:
    request = urllib.request.Request(
        BASE_URL + "/api/speech",
        data=json.dumps({"text": SAMPLE_TEXT}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=900) as response:
        audio = response.read()
    return time.perf_counter() - started, audio


def wait_for_app() -> dict:
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        try:
            status = http_json("/api/status")
            if status.get("ready"):
                return status
        except (OSError, urllib.error.URLError, TimeoutError):
            pass
        time.sleep(2)
    raise RuntimeError(
        "Oblivion's chat model is not ready. Start launch.bat and wait for the chat window."
    )


def wait_for_kokoro() -> dict:
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        status = http_json("/api/speech/status")
        if status.get("state") == "ready":
            return status
        if status.get("state") == "error":
            raise RuntimeError("Kokoro failed to preload: " + str(status.get("error")))
        time.sleep(2)
    raise RuntimeError("Kokoro did not finish preloading within five minutes.")


def write_report(report: list[str]) -> Path:
    path = OUTPUT_DIR / "benchmark_results.txt"
    path.write_text("\\n".join(report) + "\\n", encoding="utf-8")
    return path


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report: list[str] = [
        "Oblivion voice benchmark",
        f"Model: {MODEL_ID}",
        f"Sample: {SAMPLE_TEXT}",
        "",
    ]

    app_status = wait_for_app()
    voice_status = wait_for_kokoro()
    report.append(
        f"Chat model: {app_status.get('model')} (loaded and kept resident during both tests)"
    )
    report.append(f"Kokoro device: {voice_status.get('device')}")

    print("1/3  Measuring Kokoro with Oblivion's chat model loaded...")
    kokoro_times = []
    kokoro_audio = b""
    for index in range(3):
        elapsed, kokoro_audio = kokoro_sample()
        kokoro_times.append(elapsed)
        print(f"     Kokoro run {index + 1}: {elapsed:.2f}s")
    kokoro_path = OUTPUT_DIR / "kokoro_sample.wav"
    kokoro_path.write_bytes(kokoro_audio)
    kokoro_duration = sf.info(str(kokoro_path)).duration
    kokoro_median = statistics.median(kokoro_times)
    report.extend([
        "",
        f"Kokoro median: {kokoro_median:.2f}s",
        f"Kokoro runs: {', '.join(f'{value:.2f}s' for value in kokoro_times)}",
        f"Kokoro audio duration: {kokoro_duration:.2f}s",
        f"Kokoro real-time factor: {kokoro_median / kokoro_duration:.2f}x",
        f"Kokoro WAV: {kokoro_path}",
    ])

    if not torch.cuda.is_available():
        raise RuntimeError("The benchmark environment cannot access the NVIDIA GPU.")

    # Remove Kokoro from GPU before loading Qwen. This tests the intended
    # replacement configuration: chat model + one TTS model, not three models.
    print("2/3  Releasing Kokoro temporarily, then loading Qwen beside the chat model...")
    http_json("/api/speech/release", method="POST")
    torch.cuda.empty_cache()
    free_before, total_memory = torch.cuda.mem_get_info()
    report.extend([
        "",
        f"GPU memory before Qwen: {free_before / 1024**3:.2f} GiB free / {total_memory / 1024**3:.2f} GiB total",
    ])
    print(
        f"     GPU memory available: {free_before / 1024**3:.2f} / "
        f"{total_memory / 1024**3:.2f} GiB"
    )

    qwen = None
    try:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        load_started = time.perf_counter()
        try:
            qwen = Qwen3TTSModel.from_pretrained(
                MODEL_ID,
                device_map="cuda:0",
                dtype=dtype,
                attn_implementation="sdpa",
            )
        except Exception as exc:
            report.extend([
                "",
                "QWEN RESULT: Model could not be loaded alongside Oblivion's chat model.",
                f"Reason: {type(exc).__name__}: {exc}",
                "The active speech engine was not replaced.",
            ])
            report_path = write_report(report)
            print("\\nQwen could not share the GPU with the chat model.")
            print(f"Details saved to: {report_path}")
            return 2

        load_seconds = time.perf_counter() - load_started
        free_after_load, _ = torch.cuda.mem_get_info()
        print(f"     Qwen loaded in {load_seconds:.1f}s")
        print(f"     GPU memory remaining: {free_after_load / 1024**3:.2f} GiB")

        print("3/3  Warming up Qwen, then measuring three complete generations...")
        torch.cuda.synchronize()
        cold_started = time.perf_counter()
        wavs, sample_rate = qwen.generate_voice_design(
            text=SAMPLE_TEXT,
            language="English",
            instruct=VOICE_DESCRIPTION,
        )
        torch.cuda.synchronize()
        cold_seconds = time.perf_counter() - cold_started

        qwen_times = []
        last_wav = wavs[0]
        for index in range(3):
            started = time.perf_counter()
            wavs, sample_rate = qwen.generate_voice_design(
                text=SAMPLE_TEXT,
                language="English",
                instruct=VOICE_DESCRIPTION,
            )
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            qwen_times.append(elapsed)
            last_wav = wavs[0]
            print(f"     Qwen run {index + 1}: {elapsed:.2f}s")

        qwen_path = OUTPUT_DIR / "qwen3_tts_sample.wav"
        sf.write(str(qwen_path), last_wav, sample_rate)
        qwen_duration = sf.info(str(qwen_path)).duration
        qwen_median = statistics.median(qwen_times)
        free_after_test, _ = torch.cuda.mem_get_info()

        report.extend([
            "",
            f"Qwen model load: {load_seconds:.1f}s",
            f"Qwen first generation: {cold_seconds:.2f}s",
            f"Qwen warm median: {qwen_median:.2f}s",
            f"Qwen warm runs: {', '.join(f'{value:.2f}s' for value in qwen_times)}",
            f"Qwen audio duration: {qwen_duration:.2f}s",
            f"Qwen real-time factor: {qwen_median / qwen_duration:.2f}x",
            f"Qwen GPU memory remaining after test: {free_after_test / 1024**3:.2f} GiB",
            f"Qwen WAV: {qwen_path}",
            "",
            f"Warm synthesis comparison: Qwen is {qwen_median / kokoro_median:.2f}x Kokoro's time (lower is faster).",
            "Both tests ran while Oblivion's chat model remained loaded.",
            "The Qwen Python API returns complete WAV output; this test measures full synthesis, not first-packet streaming latency.",
            "The benchmark does not change Oblivion's active speech engine.",
        ])

        report_path = write_report(report)
        print("")
        print(f"Kokoro median: {kokoro_median:.2f}s")
        print(f"Qwen warm median: {qwen_median:.2f}s")
        print(f"Qwen / Kokoro: {qwen_median / kokoro_median:.2f}x")
        print(f"Results: {report_path}")
        print(f"Listen to: {kokoro_path} and {qwen_path}")
        return 0
    finally:
        if qwen is not None:
            del qwen
        gc.collect()
        torch.cuda.empty_cache()
        # Restore the existing voice automatically. The benchmark never leaves
        # Oblivion's current speech engine unloaded.
        try:
            http_json("/api/speech/preload", method="POST")
            wait_for_kokoro()
            print("Kokoro preload restored.")
        except Exception as exc:
            print(f"WARNING: Restart launch.bat to restore Kokoro: {exc}")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"Oblivion returned HTTP {exc.code}: {detail}") from exc
    except Exception as exc:
        raise SystemExit(f"Benchmark failed: {type(exc).__name__}: {exc}") from exc
