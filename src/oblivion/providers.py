from __future__ import annotations

import base64
import os
from dataclasses import dataclass

import requests

from oblivion.inference import LocalModelRuntime


def get_cloud_api_key() -> str:
    try:
        import keyring
        return keyring.get_password("OblivionAI", "cloud-api-key") or os.getenv("OBLIVION_CLOUD_API_KEY", "").strip()
    except Exception:
        return os.getenv("OBLIVION_CLOUD_API_KEY", "").strip()


@dataclass(frozen=True)
class ProviderConfig:
    cloud_base_url: str
    cloud_model: str
    cloud_api_key: str

    @classmethod
    def from_environment(cls) -> "ProviderConfig":
        return cls(
            cloud_base_url=os.getenv("OBLIVION_CLOUD_BASE_URL", "").rstrip("/"),
            cloud_model=os.getenv("OBLIVION_CLOUD_MODEL", "").strip(),
            cloud_api_key=get_cloud_api_key(),
        )

    @property
    def local_available(self) -> bool:
        return True

    @property
    def cloud_available(self) -> bool:
        return bool(self.cloud_base_url and self.cloud_model and self.cloud_api_key)


class ModelRouter:
    def __init__(self, config: ProviderConfig,
                 local_runtime: LocalModelRuntime | None = None) -> None:
        self.config = config
        self.local_runtime = local_runtime or LocalModelRuntime()

    def analyse(self, image_bytes: bytes, prompt: str, mode: str) -> tuple[str, str]:
        if mode == "local":
            try:
                result = self.local_runtime.complete(
                    [{"role": "user", "content": prompt}],
                    image_bytes=image_bytes,
                    max_tokens=int(os.getenv("OBLIVION_VISION_MAX_TOKENS", "220")),
                    temperature=0.1,
                )
                return "local", result or "The model returned no text."
            except Exception:
                if self.config.cloud_available:
                    return "cloud", self._cloud(image_bytes, prompt)
                raise
        if mode == "cloud":
            if not self.config.cloud_available:
                raise RuntimeError("Remote inference is not configured.")
            return "cloud", self._cloud(image_bytes, prompt)
        raise RuntimeError(f"Unsupported inference mode: {mode}")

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
