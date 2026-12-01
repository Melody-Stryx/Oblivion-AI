from __future__ import annotations

import os
import threading
from pathlib import Path

MODEL_URL = (
    "https://huggingface.co/kenrunio/transcriber-speaker-onnx/"
    "resolve/main/ecapa-any-length.onnx"
)
MODEL_SIZE_MIN = 70 * 1024 * 1024
DEFAULT_THRESHOLD = 0.35

_SESSION = None
_SESSION_LOCK = threading.Lock()


class SpeakerVerificationError(RuntimeError):
    pass


def speaker_model_path() -> Path:
    root = Path(os.getenv("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    return root / "OblivionAI" / "voice" / "ecapa-any-length.onnx"


def ensure_speaker_model(status=None) -> Path:
    import requests

    path = speaker_model_path()
    if path.is_file() and path.stat().st_size >= MODEL_SIZE_MIN:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".onnx.download")
    try:
        if status:
            status.emit("Downloading local speaker-recognition model (84 MB)…")
        with requests.get(MODEL_URL, stream=True, timeout=(15, 180)) as response:
            response.raise_for_status()
            with temporary.open("wb") as stream:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        stream.write(chunk)
        if temporary.stat().st_size < MODEL_SIZE_MIN:
            raise SpeakerVerificationError("The downloaded speaker model is incomplete.")
        temporary.replace(path)
        return path
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _session(status=None):
    global _SESSION
    with _SESSION_LOCK:
        if _SESSION is not None:
            return _SESSION
        import onnxruntime as ort

        path = ensure_speaker_model(status)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        _SESSION = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        return _SESSION


class SpeakerVerifier:
    """Local ECAPA-TDNN speaker embeddings and one-person voice verification.

    Model: SpeechBrain ECAPA-TDNN ONNX export, Apache-2.0, pinned revision.
    Raw microphone clips are processed in memory; only the encrypted centroid is stored.
    """

    def __init__(self, status=None) -> None:
        self.status = status

    def load(self):
        return _session(self.status)

    def embed(self, audio):
        import numpy as np

        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        if samples.size < 8000:
            raise SpeakerVerificationError("At least 0.5 seconds of speech is needed.")
        if not np.all(np.isfinite(samples)):
            raise SpeakerVerificationError("Audio contains invalid samples.")
        samples = np.clip(samples, -1.0, 1.0)
        session = _session(self.status)
        result = session.run(
            ["emb"],
            {
                "wav": samples[np.newaxis, :].astype(np.float32, copy=False),
                "lens": np.asarray([1.0], dtype=np.float32),
            },
        )[0][0, 0]
        vector = np.asarray(result, dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm <= 1e-8:
            raise SpeakerVerificationError("The speaker model returned an invalid voiceprint.")
        return (vector / norm).astype(np.float32)

    @staticmethod
    def build_profile(embeddings, threshold: float = DEFAULT_THRESHOLD) -> dict:
        import numpy as np

        vectors = [np.asarray(item, dtype=np.float32).reshape(-1) for item in embeddings]
        if len(vectors) < 3:
            raise SpeakerVerificationError("At least three separate voice samples are required.")
        if any(vector.size != vectors[0].size for vector in vectors):
            raise SpeakerVerificationError("Voice samples have incompatible embeddings.")
        centroid = np.mean(np.stack(vectors), axis=0)
        norm = float(np.linalg.norm(centroid))
        if not np.isfinite(norm) or norm <= 1e-8:
            raise SpeakerVerificationError("The enrolled voice samples are inconsistent.")
        centroid = centroid / norm
        similarities = np.asarray([float(np.dot(vector, centroid)) for vector in vectors])
        if float(np.min(similarities)) < 0.25:
            raise SpeakerVerificationError(
                "The samples don't sound consistent enough. Re-enrol in a quiet room using only your voice."
            )
        calibrated_threshold = max(
            0.28, min(0.55, float(np.percentile(similarities, 10)) - 0.08)
        )
        return {
            "version": 1,
            "model": "speechbrain-ecapa-tdnn-onnx",
            "sample_count": len(vectors),
            "embedding": centroid.tolist(),
            "threshold": float(max(0.20, min(0.75, max(threshold, calibrated_threshold)))),
        }

    @staticmethod
    def validate_profile(profile: dict) -> bool:
        import numpy as np

        if not isinstance(profile, dict) or profile.get("version") != 1:
            return False
        vector = np.asarray(profile.get("embedding", []), dtype=np.float32).reshape(-1)
        if vector.size != 192 or not np.all(np.isfinite(vector)):
            return False
        if not np.isfinite(float(profile.get("threshold", DEFAULT_THRESHOLD))):
            return False
        return float(np.linalg.norm(vector)) > 1e-8

    @staticmethod
    def verify_embedding(embedding, profile: dict) -> tuple[bool, float]:
        import numpy as np

        reference = np.asarray(profile.get("embedding", []), dtype=np.float32).reshape(-1)
        candidate = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if reference.size == 0 or reference.size != candidate.size:
            raise SpeakerVerificationError("The stored voice profile is invalid.")
        denominator = float(np.linalg.norm(reference) * np.linalg.norm(candidate))
        if denominator <= 1e-8:
            raise SpeakerVerificationError("Cannot compare an empty voice embedding.")
        score = float(np.dot(reference, candidate) / denominator)
        threshold = float(profile.get("threshold", DEFAULT_THRESHOLD))
        return score >= threshold, score

    def verify(self, audio, profile: dict) -> tuple[bool, float]:
        return self.verify_embedding(self.embed(audio), profile)
