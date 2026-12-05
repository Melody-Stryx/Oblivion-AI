from __future__ import annotations

import gc
import io
import logging
import os
import threading
from pathlib import Path

import numpy as np
import soundfile as sf


VOICE_NAME = "af_sarah"
SAMPLE_RATE = 24000
logger = logging.getLogger("oblivion.speech")


class SpeechEngine:
    """Lazy local Kokoro speech synthesis for Oblivion's written replies."""

    def __init__(self) -> None:
        self.data_root = Path(
            os.environ.get("LOCALAPPDATA", Path.home())
        ) / "Oblivion"
        self.cache_root = self.data_root / "huggingface"
        self._model = None
        self._pipeline = None
        self._voice_pack = None
        self._device = None
        self._lock = threading.Lock()
        self._preload_thread = None
        self._status = "not_started"
        self._error = None

    @property
    def status(self) -> dict:
        return {"state": self._status, "device": self.device, "error": self._error}

    def start_preload(self) -> None:
        """Initialize Kokoro once in the background without blocking app startup."""
        if self._status in {"loading", "ready"}:
            return
        self._status = "loading"
        self._preload_thread = threading.Thread(
            target=self._preload_worker,
            name="oblivion-voice-preload",
            daemon=True,
        )
        self._preload_thread.start()

    def _preload_worker(self) -> None:
        try:
            with self._lock:
                self._load()
            self._status = "ready"
            self._error = None
        except Exception as exc:
            self._error = str(exc)
            self._status = "error"
            logger.exception("Kokoro preload failed")

    def release(self) -> None:
        """Release speech weights so another local TTS model can be benchmarked."""
        with self._lock:
            self._model = None
            self._pipeline = None
            self._voice_pack = None
            self._device = None
            self._status = "not_started"
            self._error = None
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    @property
    def device(self) -> str:
        return self._device or "not loaded"

    def _load(self) -> None:
        if self._model is not None:
            return

        # Keep model and voice downloads inside Oblivion's data directory.
        os.environ.setdefault("HF_HOME", str(self.cache_root))
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

        try:
            import torch
            from kokoro import KModel, KPipeline
        except ImportError as exc:
            raise RuntimeError(
                "Kokoro is not installed. Restart launch.bat to install speech dependencies."
            ) from exc

        pipeline = KPipeline(lang_code="a", model=False)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            model = KModel().to(device).eval()
            if device == "cuda":
                # Exercise a tiny allocation before committing to CUDA. If the
                # shared GPU is unavailable, keep chat usable with CPU speech.
                torch.empty(1, device="cuda")
        except Exception:
            if device != "cuda":
                raise
            logger.exception("Kokoro CUDA initialization failed; falling back to CPU")
            device = "cpu"
            model = KModel().to(device).eval()

        # Voice tensors must live on the same device as KModel. Kokoro's
        # load_voice returns a CPU tensor unless moved explicitly.
        voice_pack = pipeline.load_voice(VOICE_NAME).to(device)
        self._pipeline = pipeline
        self._voice_pack = voice_pack
        self._model = model
        self._device = device
        logger.info("Kokoro loaded voice=%s device=%s", VOICE_NAME, device)

    def synthesize(self, text: str) -> bytes:
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("There is no text to speak.")

        with self._lock:
            self._load()
            chunks = []
            for _, phonemes, _ in self._pipeline(clean_text, VOICE_NAME, speed=1.0):
                if not phonemes:
                    continue
                reference_style = self._voice_pack[len(phonemes) - 1]
                audio = self._model(phonemes, reference_style, 1.0)
                chunks.append(audio.detach().float().cpu().numpy().reshape(-1))

            if not chunks:
                raise RuntimeError("Kokoro did not produce any speech audio.")

            waveform = np.concatenate(chunks)
            output = io.BytesIO()
            sf.write(output, waveform, SAMPLE_RATE, format="WAV", subtype="PCM_16")
            return output.getvalue()


speech_engine = SpeechEngine()
