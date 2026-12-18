from __future__ import annotations

import logging
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
import uvicorn

MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
DATA_ROOT = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Oblivion"
MODEL_CACHE = DATA_ROOT / "qwen-native-cache"
VOICE_REFERENCE = DATA_ROOT / "voice-benchmark" / "qwen3_tts_sample.wav"
ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger("oblivion.tts_server")

app = FastAPI(title="Oblivion Native Speech")
engine = None
synthesis_lock = threading.Lock()
uvicorn_server = None


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=12000)


def ensure_voice_reference() -> None:
    """Generate the missing reference in a subprocess and unload VoiceDesign."""

    if VOICE_REFERENCE.is_file() and VOICE_REFERENCE.stat().st_size > 1000:
        return
    environment = os.environ.copy()
    environment.setdefault("HF_HOME", str(MODEL_CACHE))
    environment.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    logger.info("Generating Oblivion voice reference with Qwen3 VoiceDesign: %s", VOICE_REFERENCE)
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "create_voice_reference.py"),
            "--output", str(VOICE_REFERENCE),
        ],
        cwd=str(ROOT),
        env=environment,
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )
    if result.stdout.strip():
        logger.info("Voice reference setup: %s", result.stdout.strip())
    if result.returncode != 0 or not VOICE_REFERENCE.is_file():
        detail = (result.stderr or result.stdout or "unknown error").strip()[-2000:]
        raise RuntimeError(
            "Could not generate the Oblivion voice reference with Qwen3 "
            f"VoiceDesign. Run launch.bat to repair the speech environment. {detail}"
        )


@app.on_event("startup")
def load_speech_engine():
    global engine
    MODEL_CACHE.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(MODEL_CACHE))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    ensure_voice_reference()
    from RealtimeTTS.engines.qwen_engine import QwenEngine, QwenVoice

    engine = QwenEngine(
        model_id=MODEL_ID,
        quant=os.environ.get("OBLIVION_TTS_QUANT", "Q8_0"),
        model_cache_dir=str(MODEL_CACHE),
        voice=QwenVoice(
            name="oblivion",
            language="English",
            ref_audio=str(VOICE_REFERENCE),
        ),
        # The Base model derives and caches one speaker embedding from the
        # VoiceDesign reference recording. Every streamed segment reuses it.
        seed=42,
        temperature=0.75,
        top_p=0.9,
        warmup=True,
        warmup_tokens=16,
        startup_buffer_ms=160,
    )
    logger.info(
        "Native Qwen speech ready model=%s quant=%s reference=%s native=%s",
        MODEL_ID,
        os.environ.get("OBLIVION_TTS_QUANT", "Q8_0"),
        VOICE_REFERENCE,
        engine.native_version,
    )


def pcm_stream(text: str):
    if engine is None:
        raise RuntimeError("The native Qwen speech engine is not ready.")
    with synthesis_lock:
        while True:
            try:
                engine.queue.get_nowait()
            except queue.Empty:
                break
        outcome = {}

        def synthesize():
            try:
                outcome["success"] = engine.synthesize(text)
                if not outcome["success"]:
                    outcome["error"] = str(engine.last_error or "Qwen synthesis failed.")
            except Exception as exc:
                outcome["error"] = str(exc)
                logger.exception("Native Qwen synthesis failed")

        worker = threading.Thread(
            target=synthesize,
            name="oblivion-qwen-native-generation",
            daemon=True,
        )
        worker.start()
        try:
            while worker.is_alive() or not engine.queue.empty():
                try:
                    chunk = engine.queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                if chunk:
                    yield chunk
            worker.join()
            if not outcome.get("success"):
                raise RuntimeError(outcome.get("error", "Qwen synthesis failed."))
        finally:
            if worker.is_alive():
                engine.stop()
                worker.join(timeout=3.0)


@app.get("/health")
def health():
    if engine is None:
        return {"state": "loading"}
    return {
        "state": "ready",
        "device": "cuda:0 (native Qwen)",
        "model": MODEL_ID,
        "native_version": engine.native_version,
    }


@app.post("/stream")
def stream(request: SpeechRequest):
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Text cannot be empty.")
    return StreamingResponse(
        pcm_stream(text),
        media_type="audio/pcm",
        headers={
            "Cache-Control": "no-store",
            "X-Audio-Sample-Rate": "24000",
            "X-Audio-Channels": "1",
            "X-Audio-Bits-Per-Sample": "16",
        },
    )


@app.post("/stop")
def stop():
    if engine is not None:
        engine.stop()
    return {"success": True}


@app.post("/shutdown")
def shutdown():
    global uvicorn_server
    if engine is not None:
        engine.shutdown()
    if uvicorn_server is not None:
        uvicorn_server.should_exit = True
    return {"success": True}


if __name__ == "__main__":
    config = uvicorn.Config(
        app, host="127.0.0.1", port=8765, log_level="info", access_log=False
    )
    uvicorn_server = uvicorn.Server(config)
    uvicorn_server.run()
