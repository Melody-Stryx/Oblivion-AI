from __future__ import annotations

import base64
import os
import shutil
import subprocess
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from subprocess import DEVNULL
from typing import Any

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


class VisionServiceUnavailable(RuntimeError):
    """The local Ollama service could not be made available."""


class LocalVisionAnalyzer:
    """Image analysis through a loopback-only Ollama vision model.

    If Ollama is installed but its local server is stopped, start it automatically.
    The service and model remain local; there is no cloud fallback.
    """

    STARTUP_TIMEOUT_SECONDS = 20.0

    def __init__(self, config: VisionConfig | None = None) -> None:
        self.config = config or VisionConfig.from_environment()
        self._managed_process: subprocess.Popen | None = None

    @staticmethod
    def _ollama_executable() -> str | None:
        found = shutil.which("ollama")
        if found:
            return found
        if os.name == "nt":
            candidates = [
                Path(os.getenv("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe",
                Path(os.getenv("ProgramFiles", "C:/Program Files")) / "Ollama" / "ollama.exe",
            ]
            for candidate in candidates:
                if candidate.is_file():
                    return str(candidate)
        return None

    def _start_service(self) -> None:
        if self._managed_process is not None and self._managed_process.poll() is None:
            return
        executable = self._ollama_executable()
        if not executable:
            raise VisionServiceUnavailable(
                "Ollama is not running and its executable was not found. "
                "Install Ollama or add it to PATH; screen learning will retry automatically."
            )
        kwargs: dict[str, Any] = {
            "stdin": DEVNULL,
            "stdout": DEVNULL,
            "stderr": DEVNULL,
            "close_fds": True,
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            kwargs["start_new_session"] = True
        try:
            self._managed_process = subprocess.Popen([executable, "serve"], **kwargs)
        except OSError as exc:
            raise VisionServiceUnavailable(
                f"Ollama was found at {executable}, but its server could not be started: {exc}"
            ) from exc

    def _ensure_service(self) -> dict[str, Any]:
        tags_url = f"{self.config.endpoint}/api/tags"
        try:
            response = requests.get(tags_url, timeout=1.5)
            response.raise_for_status()
            return response.json()
        except requests.ConnectionError:
            self._start_service()

        deadline = time.monotonic() + self.STARTUP_TIMEOUT_SECONDS
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            if self._managed_process is not None and self._managed_process.poll() is not None:
                raise VisionServiceUnavailable(
                    "Ollama exited while starting its local server. "
                    "Check the Ollama installation and logs; screen learning will retry."
                )
            try:
                response = requests.get(tags_url, timeout=1.5)
                response.raise_for_status()
                return response.json()
            except requests.ConnectionError as exc:
                last_error = exc
                time.sleep(0.5)
            except requests.RequestException as exc:
                raise VisionServiceUnavailable(f"Ollama's local API returned an error: {exc}") from exc
        raise VisionServiceUnavailable(
            "Ollama was started, but its local API did not become ready within "
            f"{int(self.STARTUP_TIMEOUT_SECONDS)} seconds. Screen learning will retry."
        ) from last_error

    def _ensure_model(self, tags: dict[str, Any]) -> None:
        installed = {
            str(item.get("name", "")).strip()
            for item in tags.get("models", [])
            if isinstance(item, dict)
        }
        if self.config.model not in installed:
            raise RuntimeError(
                f"The configured vision model '{self.config.model}' is not installed in Ollama. "
                f"Run 'ollama pull {self.config.model}' once; screen learning will retry automatically."
            )

    def analyse(self, image_bytes: bytes, prompt: str) -> str:
        if not self.config.model:
            raise RuntimeError("Set OBLIVION_OLLAMA_MODEL to a local vision-capable model.")
        tags = self._ensure_service()
        self._ensure_model(tags)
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
        try:
            response = requests.post(
                f"{self.config.endpoint}/api/chat", json=payload, timeout=(3, 120)
            )
            response.raise_for_status()
        except requests.ConnectionError as exc:
            raise VisionServiceUnavailable(
                "Ollama became unreachable during image analysis. It will be restarted automatically."
            ) from exc
        result = response.json().get("message", {}).get("content", "").strip()
        if not result:
            raise RuntimeError("The vision model returned an empty observation.")
        return result
