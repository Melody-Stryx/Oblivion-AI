from __future__ import annotations

import base64
import os
import urllib.parse
from dataclasses import dataclass

import requests


def _local_endpoint(value: str) -> str:
    candidate = (value or "http://127.0.0.1:11434").strip().rstrip("/")
    try:
        parsed = urllib.parse.urlsplit(candidate)
        if (
            parsed.scheme != "http"
            or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or parsed.path not in {"", "/"}
        ):
            return "http://127.0.0.1:11434"
        return f"http://127.0.0.1:{parsed.port or 11434}"
    except (TypeError, ValueError):
        return "http://127.0.0.1:11434"


@dataclass(frozen=True)
class VisionConfig:
    endpoint: str
    model: str

    @classmethod
    def from_environment(cls) -> "VisionConfig":
        return cls(
            _local_endpoint(os.getenv("OBLIVION_OLLAMA_URL", "http://127.0.0.1:11434")),
            os.getenv("OBLIVION_OLLAMA_MODEL", "qwen2.5vl:7b").strip(),
        )


class LocalVisionAnalyzer:
    """Image analysis through a loopback-only Ollama vision model. No cloud route."""

    def __init__(self, config: VisionConfig | None = None) -> None:
        self.config = config or VisionConfig.from_environment()

    def analyse(self, image_bytes: bytes, prompt: str) -> str:
        if not self.config.model:
            raise RuntimeError("Set OBLIVION_OLLAMA_MODEL to a local vision-capable model.")
        payload = {
            "model": self.config.model,
            "messages": [{
                "role": "user", "content": prompt,
                "images": [base64.b64encode(image_bytes).decode("ascii")],
            }],
            "stream": False,
            "keep_alive": "30s",
            "options": {"num_predict": 180, "num_ctx": 4096},
        }
        response = requests.post(
            f"{self.config.endpoint}/api/chat", json=payload, timeout=(3, 15)
        )
        response.raise_for_status()
        result = response.json().get("message", {}).get("content", "").strip()
        if not result:
            raise RuntimeError("The vision model returned an empty observation.")
        return result
