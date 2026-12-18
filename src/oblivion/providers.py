from __future__ import annotations

import base64
import os
import shutil
import subprocess
import tempfile
import threading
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
    """Self-provisioning local Ollama vision provider; never uses cloud inference."""

    STARTUP_TIMEOUT_SECONDS = 45.0
    INSTALLER_URL = "https://ollama.com/download/OllamaSetup.exe"
    INSTALL_TIMEOUT_SECONDS = 900
    MODEL_PULL_TIMEOUT_SECONDS = 7200

    def __init__(self, config: VisionConfig | None = None) -> None:
        self.config = config or VisionConfig.from_environment()
        self._managed_process: subprocess.Popen | None = None
        self._provision_lock = threading.Lock()
        self._active_response_lock = threading.Lock()
        self._active_response: requests.Response | None = None

    def cancel_active(self) -> None:
        """Abort an in-flight observation request when foreground chat needs the GPU."""
        with self._active_response_lock:
            response, self._active_response = self._active_response, None
        if response is not None:
            response.close()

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

    @staticmethod
    def _windows_process_options() -> dict[str, Any]:
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if os.name == "nt" else {}

    def _install_ollama(self) -> str:
        if os.name != "nt":
            raise VisionServiceUnavailable(
                "Ollama is missing. Automatic installation is currently supported on Windows only."
            )
        executable = self._ollama_executable()
        if executable:
            return executable

        installer_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix="Oblivion-Ollama-", suffix=".exe", delete=False
            ) as installer:
                installer_path = Path(installer.name)
                with requests.get(
                    self.INSTALLER_URL, stream=True, timeout=(15, 120)
                ) as response:
                    response.raise_for_status()
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            installer.write(chunk)

            # Do not execute a downloaded binary unless Windows validates its
            # Authenticode signature and the signing identity is Ollama.
            escaped_installer = str(installer_path).replace("'", "''")
            verify_script = (
                f"$s = Get-AuthenticodeSignature -LiteralPath '{escaped_installer}'; "
                "if ($s.Status -ne 'Valid' -or "
                "$s.SignerCertificate.Subject -notmatch 'Ollama') { exit 23 }"
            )
            verified = subprocess.run(
                [
                    "powershell.exe", "-NoProfile", "-NonInteractive",
                    "-ExecutionPolicy", "AllSigned", "-Command", verify_script,
                    str(installer_path),
                ],
                capture_output=True, text=True, timeout=30,
                **self._windows_process_options(),
            )
            if verified.returncode != 0:
                raise VisionServiceUnavailable(
                    "The Ollama installer failed Windows Authenticode verification. "
                    "It was not executed."
                )

            installed = subprocess.run(
                [
                    str(installer_path), "/VERYSILENT",
                    "/SUPPRESSMSGBOXES", "/NORESTART",
                ],
                capture_output=True, text=True,
                timeout=self.INSTALL_TIMEOUT_SECONDS,
                **self._windows_process_options(),
            )
            if installed.returncode != 0:
                detail = (installed.stderr or installed.stdout or "").strip()[-1200:]
                raise VisionServiceUnavailable(
                    f"The verified Ollama installer exited with code {installed.returncode}. {detail}"
                )
        except (requests.RequestException, OSError, subprocess.SubprocessError) as exc:
            raise VisionServiceUnavailable(f"Could not automatically install Ollama: {exc}") from exc
        finally:
            if installer_path is not None:
                installer_path.unlink(missing_ok=True)

        executable = self._ollama_executable()
        if not executable:
            raise VisionServiceUnavailable(
                "Ollama's installer completed, but its CLI was not found in the standard install paths."
            )
        return executable

    def _start_service(self) -> None:
        if self._managed_process is not None and self._managed_process.poll() is None:
            return
        executable = self._ollama_executable()
        if not executable:
            executable = self._install_ollama()
            # The Windows installer may already have launched the tray service.
            try:
                response = requests.get(f"{self.config.endpoint}/api/tags", timeout=1.5)
                response.raise_for_status()
                return
            except requests.RequestException:
                pass
        kwargs: dict[str, Any] = {
            "stdin": DEVNULL,
            "stdout": DEVNULL,
            "stderr": DEVNULL,
            "close_fds": True,
            **self._windows_process_options(),
        }
        if os.name != "nt":
            kwargs["start_new_session"] = True
        try:
            self._managed_process = subprocess.Popen([executable, "serve"], **kwargs)
        except OSError as exc:
            raise VisionServiceUnavailable(
                f"Ollama was installed/found at {executable}, but its server could not be started: {exc}"
            ) from exc

    def _ensure_service(self) -> dict[str, Any]:
        tags_url = f"{self.config.endpoint}/api/tags"
        try:
            response = requests.get(tags_url, timeout=1.5)
            response.raise_for_status()
            return response.json()
        except requests.ConnectionError:
            with self._provision_lock:
                # Another request may have started or installed the service while
                # this worker waited for the lock.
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
                # The desktop installer may have launched the Ollama tray app.
                self._managed_process = None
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
            "Ollama was installed/started, but its local API did not become ready. "
            "Screen learning will retry automatically."
        ) from last_error

    def _ensure_model(self, tags: dict[str, Any]) -> None:
        installed = {
            str(item.get("name", "")).strip()
            for item in tags.get("models", [])
            if isinstance(item, dict)
        }
        if self.config.model in installed:
            return
        executable = self._ollama_executable()
        if not executable:
            raise VisionServiceUnavailable(
                "Ollama's API is available but its CLI could not be located to download the vision model."
            )
        try:
            pulled = subprocess.run(
                [executable, "pull", self.config.model],
                capture_output=True, text=True,
                timeout=self.MODEL_PULL_TIMEOUT_SECONDS,
                **self._windows_process_options(),
            )
        except subprocess.TimeoutExpired as exc:
            raise VisionServiceUnavailable(
                f"Downloading vision model '{self.config.model}' exceeded the two-hour limit. "
                "The next learning cycle will retry."
            ) from exc
        except OSError as exc:
            raise VisionServiceUnavailable(f"Could not start the Ollama model download: {exc}") from exc
        if pulled.returncode != 0:
            detail = (pulled.stderr or pulled.stdout or "").strip()[-1600:]
            raise VisionServiceUnavailable(
                f"Could not download vision model '{self.config.model}': {detail or 'ollama pull failed'}"
            )
        refreshed = self._ensure_service()
        installed = {
            str(item.get("name", "")).strip()
            for item in refreshed.get("models", [])
            if isinstance(item, dict)
        }
        if self.config.model not in installed:
            raise VisionServiceUnavailable(
                f"Ollama completed the download but '{self.config.model}' is still not listed as installed."
            )

    def close(self) -> None:
        """Stop only the Ollama server process started and owned by this instance."""
        with self._provision_lock:
            process, self._managed_process = self._managed_process, None
            if process is None or process.poll() is not None:
                return
            try:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            except (OSError, subprocess.SubprocessError):
                # Cleanup is best-effort; never mask the application's shutdown.
                pass

    def analyse(
        self, image_bytes: bytes, prompt: str,
        *, cancel: threading.Event | None = None,
    ) -> str:
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Screen observation yielded to foreground chat.")
        if not self.config.model:
            raise RuntimeError("Set OBLIVION_OLLAMA_MODEL to a local vision-capable model.")
        tags = self._ensure_service()
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Screen observation yielded to foreground chat.")
        self._ensure_model(tags)
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Screen observation yielded to foreground chat.")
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
        response: requests.Response | None = None
        try:
            response = requests.post(
                f"{self.config.endpoint}/api/chat", json=payload,
                timeout=(3, 180), stream=True,
            )
            with self._active_response_lock:
                self._active_response = response
            if cancel is not None and cancel.is_set():
                response.close()
                raise InterruptedError("Screen observation yielded to foreground chat.")
            response.raise_for_status()
            result = response.json().get("message", {}).get("content", "").strip()
        except requests.ConnectionError as exc:
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Screen observation yielded to foreground chat.") from exc
            raise VisionServiceUnavailable(
                "Ollama became unreachable during image analysis. It will be restarted automatically."
            ) from exc
        finally:
            with self._active_response_lock:
                if self._active_response is response:
                    self._active_response = None
            if response is not None:
                response.close()
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Screen observation yielded to foreground chat.")
        if not result:
            raise RuntimeError("The vision model returned an empty observation.")
        return result
