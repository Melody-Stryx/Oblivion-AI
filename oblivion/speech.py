from __future__ import annotations

import io
import os
import threading
import urllib.request
import wave
from pathlib import Path


VOICE_NAME = "en_US-ryan-medium"
VOICE_BASE_URL = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/"
    "en/en_US/ryan/medium"
)


class SpeechEngine:
    """Lazy, local Piper speech synthesis for Oblivion's written replies."""

    def __init__(self) -> None:
        data_root = Path(
            os.environ.get("LOCALAPPDATA", Path.home())
        ) / "Oblivion"
        self.voice_dir = data_root / "voices"
        self.voice_path = self.voice_dir / f"{VOICE_NAME}.onnx"
        self.config_path = self.voice_dir / f"{VOICE_NAME}.onnx.json"
        self._voice = None
        self._lock = threading.Lock()

    def _download(self, filename: str, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        minimum_size = 10 * 1024 * 1024 if destination.suffix == ".onnx" else 1024
        if destination.is_file() and destination.stat().st_size >= minimum_size:
            return

        url = f"{VOICE_BASE_URL}/{filename}?download=true"
        temporary = destination.with_suffix(destination.suffix + ".part")
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "Oblivion-AI/1.0"},
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                with temporary.open("wb") as output:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        output.write(chunk)
            if temporary.stat().st_size < minimum_size:
                raise RuntimeError(f"Downloaded voice file is incomplete: {filename}")
            temporary.replace(destination)
        finally:
            if temporary.exists():
                temporary.unlink()

    def _load(self):
        if self._voice is not None:
            return self._voice

        self._download(self.voice_path.name, self.voice_path)
        self._download(self.config_path.name, self.config_path)

        try:
            from piper import PiperVoice
        except ImportError as exc:
            raise RuntimeError(
                "Piper is not installed. Restart launch.bat to install speech dependencies."
            ) from exc

        self._voice = PiperVoice.load(str(self.voice_path), use_cuda=False)
        return self._voice

    def synthesize(self, text: str) -> bytes:
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("There is no text to speak.")

        with self._lock:
            voice = self._load()
            output = io.BytesIO()
            with wave.open(output, "wb") as wav_file:
                voice.synthesize_wav(clean_text, wav_file)
            return output.getvalue()


speech_engine = SpeechEngine()
