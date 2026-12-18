from __future__ import annotations

import io
import logging
import os
import threading
import time
from pathlib import Path

import soundfile as sf


logger = logging.getLogger("oblivion.speech")
MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
VOICE_DESCRIPTION = (
    "An adult female voice with a natural mid-range pitch and a warm, slightly "
    "resonant tone. Clear articulation without sounding over-enunciated. Calm "
    "and composed, but not flat: let pitch, rhythm, and emphasis shift subtly "
    "with the meaning. Conversational pacing, natural pauses, and understated "
    "expression. Avoid an announcer delivery, exaggerated emotion, and "
    "artificial cheerfulness. Neutral General American English."
)


class SpeechEngine:
    """Local Qwen3-TTS voice design for Oblivion's written replies."""

    def __init__(self) -> None:
        self.data_root = Path(
            os.environ.get("LOCALAPPDATA", Path.home())
        ) / "Oblivion"
        # Share the native speech model cache when the launcher/TTS server
        # provides one; otherwise keep VoiceDesign downloads with speech data.
        self.cache_root = Path(
            os.environ.get("HF_HOME", self.data_root / "qwen-native-cache")
        )
        self._model = None
        self._device = None
        self._lock = threading.Lock()
        self._status_lock = threading.Lock()
        self._status = "not_started"
        self._error = None
        self._preload_thread = None

    @property
    def status(self) -> dict:
        with self._status_lock:
            return {"state": self._status, "device": self.device, "error": self._error}

    @property
    def device(self) -> str:
        return self._device or "not loaded"

    def _set_status(self, state: str, error: str | None = None) -> None:
        with self._status_lock:
            self._status = state
            self._error = error

    def start_preload(self) -> None:
        with self._status_lock:
            if self._status in {"loading", "ready"}:
                return
            self._status = "loading"
            self._error = None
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
            self._set_status("ready")
        except Exception as exc:
            self._set_status("error", str(exc))
            logger.exception("Qwen3-TTS preload failed")

    def _load(self) -> None:
        if self._model is not None:
            return

        os.environ.setdefault("HF_HOME", str(self.cache_root))
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

        try:
            import torch
            from qwen_tts import Qwen3TTSModel
        except ImportError as exc:
            raise RuntimeError(
                "Qwen3-TTS dependencies are missing. Run launch.bat so it can install the speech environment."
            ) from exc

        if torch.cuda.is_available():
            device_map = "cuda:0"
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            device_map = "cpu"
            dtype = torch.float32
            logger.warning("CUDA is unavailable; Qwen3-TTS will run on CPU.")

        model = Qwen3TTSModel.from_pretrained(
            MODEL_ID,
            device_map=device_map,
            dtype=dtype,
            attn_implementation="sdpa",
        )
        self._model = model
        self._device = device_map
        logger.info("Qwen3-TTS loaded model=%s device=%s", MODEL_ID, device_map)

    def synthesize(self, text: str) -> bytes:
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("There is no text to speak.")

        with self._lock:
            self._load()
            generation_started = time.perf_counter()
            wavs, sample_rate = self._model.generate_voice_design(
                text=clean_text,
                language="English",
                instruct=VOICE_DESCRIPTION,
            )
            generation_time = time.perf_counter() - generation_started
            if not wavs or wavs[0] is None:
                raise RuntimeError("Qwen3-TTS did not produce any speech audio.")

            audio_duration = len(wavs[0]) / sample_rate
            encoding_started = time.perf_counter()
            output = io.BytesIO()
            sf.write(output, wavs[0], sample_rate, format="WAV", subtype="PCM_16")
            audio_bytes = output.getvalue()
            logger.info(
                "TTS generated chars=%d words=%d generation=%.3fs audio=%.3fs rtf=%.3f encoding=%.3fs",
                len(clean_text), len(clean_text.split()), generation_time,
                audio_duration, generation_time / max(audio_duration, 0.001),
                time.perf_counter() - encoding_started,
            )
            return audio_bytes


speech_engine = SpeechEngine()
