from __future__ import annotations

import os
import re
import threading
from pathlib import Path

from PySide6.QtCore import QThread, Signal

MODEL_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
VOICES_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"

DEFAULT_VOICE = "af_aoede"
DEFAULT_VOICE_STYLE = "sultry"

# Kokoro voice packs are identified by language and voice code. Keep the
# selectable list feminine so Oblivion's established voice identity remains
# consistent while allowing different accents and vocal characters.
FEMALE_VOICES = [
    ("af_heart", "Heart · American English"),
    ("af_nicole", "Nicole · American English"),
    ("af_aoede", "Aoede · American English"),
    ("af_kore", "Kore · American English"),
    ("af_sarah", "Sarah · American English"),
    ("af_alloy", "Alloy · American English"),
    ("af_nova", "Nova · American English"),
    ("af_jessica", "Jessica · American English"),
    ("af_river", "River · American English"),
    ("af_sky", "Sky · American English"),
    ("bf_emma", "Emma · British English"),
    ("bf_isabella", "Isabella · British English"),
    ("bf_alice", "Alice · British English"),
    ("bf_lily", "Lily · British English"),
]


def available_speech_voices() -> list[tuple[str, str]]:
    """Return Kokoro's curated feminine voice choices (voice id, display name)."""
    return list(FEMALE_VOICES)


def voice_asset_directory() -> Path:
    root = Path(os.getenv("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    return root / "OblivionAI" / "voice"


def _download_asset(url: str, destination: Path, status) -> None:
    import requests

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".download")
    try:
        status.emit(f"Downloading Oblivion's local voice model: {destination.name}…")
        with requests.get(url, stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length", 0))
            downloaded = 0
            with temporary.open("wb") as stream:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    stream.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        status.emit(
                            f"Downloading {destination.name}: {downloaded / total:.0%}"
                        )
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def ensure_voice_assets(status) -> tuple[Path, Path]:
    directory = voice_asset_directory()
    model = directory / "kokoro-v1.0.onnx"
    voices = directory / "voices-v1.0.bin"
    if not model.is_file() or model.stat().st_size < 1_000_000:
        _download_asset(MODEL_URL, model, status)
    if not voices.is_file() or voices.stat().st_size < 100_000:
        _download_asset(VOICES_URL, voices, status)
    return model, voices


def voice_speed(style: str) -> float:
    return {"sultry": 0.92, "measured": 1.0, "crisp": 1.08}.get(style, 0.92)


_ENGINE = None
_ENGINE_LOCK = threading.Lock()


def get_voice_engine(status):
    """Initialise Kokoro through its public API and keep it warm between replies."""
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is not None:
            return _ENGINE

        import onnxruntime as ort
        from kokoro_onnx import Kokoro

        model_path, voices_path = ensure_voice_assets(status)
        status.emit("Initialising ONNX voice model…")

        # Keep inference bounded and avoid the most aggressive graph rewrite
        # pass during first-run initialisation. This is a conservative CPU
        # configuration for a companion that must leave the desktop responsive.
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC

        session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        status.emit("Preparing voice embeddings and pronunciation…")
        engine = Kokoro.from_session(session, str(voices_path))
        status.emit("Neural voice ready.")
        _ENGINE = engine
        return _ENGINE


def warm_voice_engine() -> None:
    """Load Kokoro before the first reply, without blocking the interface."""
    def warm() -> None:
        class SilentStatus:
            @staticmethod
            def emit(_message: str) -> None:
                pass
        try:
            get_voice_engine(SilentStatus())
        except Exception:
            # The normal speech path reports a useful error if initialisation fails.
            pass

    if _ENGINE is None:
        threading.Thread(target=warm, name="OblivionVoiceWarmup", daemon=True).start()


def _limit_speech_length(text: str, max_words: int = 100) -> str:
    """Bound a spoken turn so TTS cannot run away on a model-generated monologue."""
    words = text.strip().split()
    if len(words) <= max_words:
        return text.strip()
    shortened = " ".join(words[:max_words]).rstrip(" ,;:-")
    sentence_end = max(shortened.rfind("."), shortened.rfind("!"), shortened.rfind("?"))
    if sentence_end >= len(shortened) * 0.55:
        return shortened[:sentence_end + 1]
    return shortened + "…"


def _speech_chunks(text: str, max_chars: int = 220) -> list[str]:
    """Split replies into speakable chunks so playback starts before all audio is rendered."""
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        while len(sentence) > max_chars:
            cut = sentence.rfind(" ", 0, max_chars + 1)
            if cut < 1:
                cut = max_chars
            piece, sentence = sentence[:cut].strip(), sentence[cut:].strip()
            if current:
                chunks.append(current)
                current = ""
            if piece:
                chunks.append(piece)
        if current and len(current) + len(sentence) + 1 > max_chars:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks or ([text.strip()] if text.strip() else [])


class VoiceListener(QThread):
    """Local, transient microphone capture with silence-based utterance detection."""

    transcript = Signal(str)
    status = Signal(str)
    failed = Signal(str)
    speaker_sample = Signal(object)
    speaker_rejected = Signal(float)
    speaker_accepted = Signal(float)

    def __init__(self, speaker_profile: dict | None = None, enrollment_mode: bool = False) -> None:
        super().__init__()
        self._stop = threading.Event()
        self._paused = threading.Event()
        self._paused.set()
        import queue
        self._audio = queue.Queue(maxsize=160)
        self.sample_rate = 16000
        self.frame_samples = 480
        self.threshold = int(os.getenv("OBLIVION_VOICE_THRESHOLD", "450"))
        self.model_name = os.getenv("OBLIVION_WHISPER_MODEL", "base")
        self.speaker_profile = speaker_profile
        self.enrollment_mode = bool(enrollment_mode)

    def pause(self) -> None:
        self._paused.set()
        while True:
            try:
                self._audio.get_nowait()
            except Exception:
                break

    def resume(self) -> None:
        self._paused.clear()

    def stop(self) -> None:
        self._stop.set()
        self._paused.clear()

    def _callback(self, indata, frames, timing, status) -> None:
        if self._stop.is_set() or self._paused.is_set():
            return
        try:
            self._audio.put_nowait(indata.copy())
        except Exception:
            try:
                self._audio.get_nowait()
                self._audio.put_nowait(indata.copy())
            except Exception:
                pass

    def run(self) -> None:
        try:
            import numpy as np
            import sounddevice as sd
            from faster_whisper import WhisperModel

            verifier = None
            if self.enrollment_mode or self.speaker_profile:
                from oblivion.speaker import SpeakerVerifier
                verifier = SpeakerVerifier(self.status)
                self.status.emit("Loading local speaker recognition…")
                verifier.load()
            model = None
            if not self.enrollment_mode:
                self.status.emit(f"Loading local speech recognition ({self.model_name})…")
                model = WhisperModel(
                    self.model_name, device="cpu", compute_type="int8",
                    cpu_threads=2, num_workers=1,
                )
            self.status.emit("Microphone active. Listening locally.")
            silence_frames = speech_frames = 0
            recording = []
            max_frames = int(12 * self.sample_rate / self.frame_samples)
            silence_limit = int(0.38 * self.sample_rate / self.frame_samples)
            minimum_speech_frames = int(
                (1.5 if self.enrollment_mode else 0.75) * self.sample_rate / self.frame_samples
            )

            with sd.InputStream(
                samplerate=self.sample_rate, channels=1, dtype="int16",
                blocksize=self.frame_samples, callback=self._callback,
            ):
                while not self._stop.is_set():
                    if self._paused.is_set():
                        recording.clear()
                        speech_frames = silence_frames = 0
                        self.msleep(50)
                        continue
                    try:
                        frame = self._audio.get(timeout=0.1)
                    except Exception:
                        continue
                    rms = float(np.sqrt(np.mean(np.square(frame.astype(np.float32)))))
                    if rms >= self.threshold:
                        recording.append(frame.copy())
                        speech_frames += 1
                        silence_frames = 0
                    elif recording:
                        recording.append(frame.copy())
                        silence_frames += 1
                    if recording and (
                        silence_frames >= silence_limit or len(recording) >= max_frames
                    ):
                        if speech_frames >= minimum_speech_frames and not self._paused.is_set():
                            audio = np.concatenate(recording, axis=0).reshape(-1).astype(np.float32) / 32768.0
                            try:
                                if verifier is not None:
                                    embedding = verifier.embed(audio)
                                    if self.enrollment_mode:
                                        self.speaker_sample.emit(embedding.tolist())
                                        recording.clear()
                                        speech_frames = silence_frames = 0
                                        continue
                                    profile = self.speaker_profile
                                    if len(audio) < self.sample_rate:
                                        profile = dict(profile)
                                        profile["threshold"] = min(
                                            0.85, float(profile.get("threshold", 0.35)) + 0.08
                                        )
                                    accepted, score = verifier.verify_embedding(embedding, profile)
                                    if not accepted:
                                        self.speaker_rejected.emit(score)
                                        recording.clear()
                                        speech_frames = silence_frames = 0
                                        continue
                                    self.speaker_accepted.emit(score)
                                if model is None:
                                    continue
                                segments, _ = model.transcribe(
                                    audio, beam_size=1, best_of=1, vad_filter=True,
                                    condition_on_previous_text=False,
                                )
                                text = " ".join(s.text.strip() for s in segments).strip()
                                if text and not self._paused.is_set():
                                    self.transcript.emit(text)
                            except Exception as exc:
                                self.failed.emit(f"Speech recognition failed: {type(exc).__name__}: {exc}")
                        recording.clear()
                        speech_frames = silence_frames = 0
            self.status.emit("Microphone stopped.")
        except Exception as exc:
            self.failed.emit(f"Voice input unavailable: {type(exc).__name__}: {exc}")


class SpeechOutputThread(QThread):
    completed = Signal()
    failed = Signal(str)
    status = Signal(str)

    def __init__(self, text: str, voice_id: str = DEFAULT_VOICE, speed: float = 0.92) -> None:
        super().__init__()
        self.text = _limit_speech_length(text)
        self.voice_id = voice_id or DEFAULT_VOICE
        self.speed = max(0.5, min(2.0, float(speed)))
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()
        try:
            import sounddevice as sd
            sd.stop()
        except Exception:
            pass

    def run(self) -> None:
        try:
            import sounddevice as sd

            engine = get_voice_engine(self.status)
            chunks = _speech_chunks(self.text)
            for index, chunk in enumerate(chunks):
                if self._stop.is_set():
                    break
                audio, sample_rate = engine.create(
                    chunk, voice=self.voice_id, speed=self.speed, lang="en-us"
                )
                if self._stop.is_set():
                    break
                if index == 0:
                    self.status.emit("Speaking…")
                sd.play(audio, sample_rate, blocking=True)
            self.completed.emit()
        except Exception as exc:
            try:
                import sounddevice as sd
                sd.stop()
            except Exception:
                pass
            self.failed.emit(f"Neural voice unavailable: {type(exc).__name__}: {exc}")
            self.completed.emit()
