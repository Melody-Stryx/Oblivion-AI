from __future__ import annotations

import os
import queue
import threading
import time

from PySide6.QtCore import QThread, Signal


class VoiceListener(QThread):
    """Local, transient microphone capture with silence-based utterance detection."""

    transcript = Signal(str)
    status = Signal(str)
    failed = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self._stop = threading.Event()
        self._paused = threading.Event()
        self._paused.set()
        self._audio: queue.Queue = queue.Queue(maxsize=160)
        self.sample_rate = 16000
        self.frame_samples = 480
        self.threshold = int(os.getenv("OBLIVION_VOICE_THRESHOLD", "450"))
        self.model_name = os.getenv("OBLIVION_WHISPER_MODEL", "base")

    def pause(self) -> None:
        self._paused.set()
        while True:
            try:
                self._audio.get_nowait()
            except queue.Empty:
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
        except queue.Full:
            # Drop oldest audio rather than allowing latency to accumulate.
            try:
                self._audio.get_nowait()
                self._audio.put_nowait(indata.copy())
            except queue.Empty:
                pass

    def run(self) -> None:
        try:
            import numpy as np
            import sounddevice as sd
            from faster_whisper import WhisperModel

            self.status.emit(f"Loading local speech model ({self.model_name})…")
            model = WhisperModel(
                self.model_name,
                device="cpu",
                compute_type="int8",
                cpu_threads=2,
                num_workers=1,
            )
            self.status.emit("Microphone active. Listening locally.")
            silence_frames = 0
            speech_frames = 0
            recording = []
            max_frames = int(12 * self.sample_rate / self.frame_samples)
            silence_limit = int(0.72 * self.sample_rate / self.frame_samples)

            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="int16",
                blocksize=self.frame_samples,
                callback=self._callback,
            ):
                while not self._stop.is_set():
                    if self._paused.is_set():
                        recording.clear()
                        speech_frames = silence_frames = 0
                        time.sleep(0.05)
                        continue
                    try:
                        frame = self._audio.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    rms = float(np.sqrt(np.mean(np.square(frame.astype(np.float32)))))
                    if rms >= self.threshold:
                        recording.append(frame.copy())
                        speech_frames += 1
                        silence_frames = 0
                    elif recording:
                        recording.append(frame.copy())
                        silence_frames += 1

                    if recording and (silence_frames >= silence_limit or len(recording) >= max_frames):
                        if speech_frames >= 12 and not self._paused.is_set():
                            audio = np.concatenate(recording, axis=0).reshape(-1).astype(np.float32) / 32768.0
                            try:
                                segments, _ = model.transcribe(
                                    audio,
                                    beam_size=1,
                                    best_of=1,
                                    vad_filter=True,
                                    condition_on_previous_text=False,
                                )
                                text = " ".join(segment.text.strip() for segment in segments).strip()
                                if text and not self._paused.is_set():
                                    self.transcript.emit(text)
                            except Exception as exc:
                                self.failed.emit(f"Speech recognition failed: {type(exc).__name__}: {exc}")
                        recording.clear()
                        speech_frames = silence_frames = 0
            self.status.emit("Microphone stopped.")
        except Exception as exc:
            self.failed.emit(f"Voice input unavailable: {type(exc).__name__}: {exc}")


def available_speech_voices() -> list[tuple[str, str]]:
    """Return installed SAPI voices as (voice id, display name)."""
    try:
        import pyttsx3
        engine = pyttsx3.init("sapi5" if os.name == "nt" else None)
        voices = [(voice.id, voice.name) for voice in engine.getProperty("voices")]
        engine.stop()
        return voices
    except Exception:
        return []


class SpeechOutputThread(QThread):
    completed = Signal()
    failed = Signal(str)

    def __init__(self, text: str, voice_id: str = "", rate: int | None = None) -> None:
        super().__init__()
        self.text = text
        self.voice_id = voice_id
        self.rate = rate

    def run(self) -> None:
        try:
            import pyttsx3
            engine = pyttsx3.init("sapi5" if os.name == "nt" else None)
            if self.voice_id:
                engine.setProperty("voice", self.voice_id)
            speech_rate = self.rate if self.rate is not None else int(os.getenv("OBLIVION_SPEECH_RATE", "165"))
            engine.setProperty("rate", speech_rate)
            engine.setProperty("volume", 1.0)
            engine.say(self.text)
            engine.runAndWait()
            engine.stop()
            self.completed.emit()
        except Exception as exc:
            self.failed.emit(f"Speech output unavailable: {type(exc).__name__}: {exc}")
            self.completed.emit()
