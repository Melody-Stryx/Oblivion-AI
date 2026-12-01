from __future__ import annotations

import base64
import os
import urllib.parse
from dataclasses import dataclass

import requests
import keyring


def normalize_local_ollama_url(value: str) -> str:
    """Return a loopback-only Ollama endpoint; remote/LAN hosts are never accepted."""
    fallback = "http://127.0.0.1:11434"
    candidate = (value or "").strip().strip('"').strip("'")
    try:
        parsed = urllib.parse.urlsplit(candidate)
        port = parsed.port
        if (
            parsed.scheme != "http"
            or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or parsed.path not in {"", "/"}
            or (port is not None and not 1 <= port <= 65535)
            or any(character in candidate for character in "\\r\\n\\t")
        ):
            return fallback
        return f"http://127.0.0.1:{port or 11434}"
    except (TypeError, ValueError):
        return fallback


def get_cloud_api_key() -> str:
    try:
        return keyring.get_password("OblivionAI", "cloud-api-key") or os.getenv("OBLIVION_CLOUD_API_KEY", "").strip()
    except Exception:
        return os.getenv("OBLIVION_CLOUD_API_KEY", "").strip()


@dataclass(frozen=True)
class ProviderConfig:
    ollama_url: str
    ollama_model: str
    cloud_base_url: str
    cloud_model: str
    cloud_api_key: str

    @classmethod
    def from_environment(cls) -> "ProviderConfig":
        return cls(
            ollama_url=normalize_local_ollama_url(os.getenv("OBLIVION_OLLAMA_URL", "http://127.0.0.1:11434")),
            ollama_model=os.getenv("OBLIVION_OLLAMA_MODEL", "").strip(),
            cloud_base_url=os.getenv("OBLIVION_CLOUD_BASE_URL", "").rstrip("/"),
            cloud_model=os.getenv("OBLIVION_CLOUD_MODEL", "").strip(),
            cloud_api_key=get_cloud_api_key(),
        )

    @property
    def local_available(self) -> bool:
        return bool(self.ollama_model)

    @property
    def cloud_available(self) -> bool:
        return bool(self.cloud_base_url and self.cloud_model and self.cloud_api_key)


class ModelRouter:
    def __init__(self, config: ProviderConfig) -> None:
        self.config = config

    def analyse(self, image_bytes: bytes, prompt: str, mode: str) -> tuple[str, str]:
        if mode == "local":
            try:
                return "local", self._ollama(image_bytes, prompt)
            except requests.RequestException:
                # A local server/model failure should not strand the task if
                # remote inference is configured and the resource policy allowed it.
                if self.config.cloud_available:
                    return "cloud", self._cloud(image_bytes, prompt)
                raise
        if mode == "cloud":
            if not self.config.cloud_available:
                raise RuntimeError("Remote inference is not configured.")
            return "cloud", self._cloud(image_bytes, prompt)
        raise RuntimeError(f"Unsupported inference mode: {mode}")

    def _ollama(self, image_bytes: bytes, prompt: str) -> str:
        if not self.config.local_available:
            raise RuntimeError(
                "No local model configured. Set OBLIVION_OLLAMA_MODEL to a vision-capable Ollama model."
            )
        payload = {
            "model": self.config.ollama_model,
            "messages": [{
                "role": "user",
                "content": prompt,
                "images": [base64.b64encode(image_bytes).decode("ascii")],
            }],
            "stream": False,
            "keep_alive": os.getenv("OBLIVION_MODEL_KEEP_ALIVE", "15m"),
            "options": {"num_gpu": int(os.getenv("OBLIVION_GPU_LAYERS", "-1")),
                        "num_ctx": int(os.getenv("OBLIVION_VISION_CONTEXT", "4096")),
                        "num_batch": int(os.getenv("OBLIVION_GPU_BATCH", "128")),
                        "num_predict": int(os.getenv("OBLIVION_VISION_MAX_TOKENS", "140"))},
        }
        response = requests.post(
            f"{self.config.ollama_url}/api/chat",
            json=payload,
            # Vision inference may need to load a cold model or process a multi-frame
            # contact sheet. Twenty seconds caused avoidable failures on slower GPUs.
            timeout=(4, max(30.0, float(os.getenv("OBLIVION_VISION_TIMEOUT_SECONDS", "120"))),),
        )
        response.raise_for_status()
        data = response.json()
        return data.get("message", {}).get("content", "").strip() or "The model returned no text."

    def _cloud(self, image_bytes: bytes, prompt: str) -> str:
        endpoint = self.config.cloud_base_url
        if not endpoint.endswith("/chat/completions"):
            endpoint += "/chat/completions"
        encoded = base64.b64encode(image_bytes).decode("ascii")
        payload = {
            "model": self.config.cloud_model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {
                        "url": f"data:image/jpeg;base64,{encoded}"
                    }},
                ],
            }],
            "max_tokens": 220,
            "stream": False,
        }
        response = requests.post(
            endpoint,
            headers={"Authorization": f"Bearer {self.config.cloud_api_key}"},
            json=payload,
            timeout=(5, 35),
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"].strip()
