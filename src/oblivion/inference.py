from __future__ import annotations

import base64
import os
import shutil
import threading
from pathlib import Path
from typing import Callable


MODEL_PROFILES = {
    "qwen3.5-9b-q4": {
        "repository": "gguf/Qwen3.5-9B-GGUF",
        "model_filename": "qwen3.5-9b-Q4_K_M.gguf",
        "vision_filename": "mmproj-qwen3.5-9b-F16.gguf",
    },
}


class LocalModelRuntime:
    """In-process GGUF inference. No HTTP endpoint or model server is created."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        vision_path: str | Path | None = None,
        model_directory: str | Path | None = None,
        model_id: str | None = None,
    ) -> None:
        self.model_id = (model_id or os.getenv("OBLIVION_MODEL_ID", "qwen3.5-9b-q4")).strip()
        profile = MODEL_PROFILES.get(self.model_id)
        if profile is None:
            raise ValueError(
                f"Unknown local model profile {self.model_id!r}. "
                f"Available profiles: {', '.join(sorted(MODEL_PROFILES))}."
            )
        self.model_repository = profile["repository"]
        self.model_filename = profile["model_filename"]
        self.vision_filename = profile["vision_filename"]
        root = Path(model_directory or os.getenv(
            "OBLIVION_MODEL_DIRECTORY",
            Path(os.getenv("LOCALAPPDATA") or Path.home()) / "Oblivion" / "models" / "qwen3.5-9b",
        )).expanduser()
        self.model_directory = root.resolve()
        self.model_path = Path(model_path or os.getenv("OBLIVION_MODEL_PATH", "")).expanduser() if (
            model_path or os.getenv("OBLIVION_MODEL_PATH")
        ) else self.model_directory / self.model_filename
        self.vision_path = Path(vision_path or os.getenv("OBLIVION_MMPROJ_PATH", "")).expanduser() if (
            vision_path or os.getenv("OBLIVION_MMPROJ_PATH")
        ) else self.model_directory / self.vision_filename
        self._model = None
        self._vision_handler = None
        self.context_size = self._env_int("OBLIVION_CHAT_CONTEXT", 8192, 4096, 32768)
        self._lock = threading.RLock()

    @staticmethod
    def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
        try:
            value = int(os.getenv(name, str(default)))
        except (TypeError, ValueError):
            value = default
        return min(maximum, max(minimum, value))

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _download_model_files(self) -> None:
        if self.model_path.is_file() and self.vision_path.is_file():
            return
        try:
            from huggingface_hub import hf_hub_download
            from huggingface_hub.utils import disable_progress_bars
        except ImportError as exc:
            raise RuntimeError(
                "The local model downloader is missing. Update Oblivion's runtime first."
            ) from exc

        self.model_directory.mkdir(parents=True, exist_ok=True)
        missing_model = not self.model_path.is_file()
        missing_vision = not self.vision_path.is_file()
        if missing_model or missing_vision:
            required_bytes = (
                (6_200_000_000 if missing_model else 0)
                + (950_000_000 if missing_vision else 0)
                + 512 * 1024 ** 2
            )
            if shutil.disk_usage(self.model_directory).free < required_bytes:
                raise RuntimeError(
                    "Oblivion does not have enough free disk space to download the missing local model files."
                )
        disable_progress_bars()
        if not self.model_path.is_file():
            self.model_path = Path(hf_hub_download(
                repo_id=self.model_repository,
                filename=self.model_filename,
                local_dir=str(self.model_directory),
            ))
        if not self.vision_path.is_file():
            self.vision_path = Path(hf_hub_download(
                repo_id=self.model_repository,
                filename=self.vision_filename,
                local_dir=str(self.model_directory),
            ))

    def _load(self) -> None:
        if self._model is not None:
            return
        self._download_model_files()
        if not self.model_path.is_file() or not self.vision_path.is_file():
            raise RuntimeError("The local language model or its vision projector is missing.")
        try:
            from llama_cpp import Llama
            from llama_cpp.llama_multimodal import Qwen35ChatHandler
        except ImportError as exc:
            raise RuntimeError(
                "Oblivion's embedded llama.cpp runtime is unavailable. Update the application runtime."
            ) from exc

        context_size = self.context_size
        batch_size = self._env_int("OBLIVION_GPU_BATCH", 128, 16, 512)
        configured_layers = os.getenv("OBLIVION_GPU_LAYERS", "auto").strip().casefold()
        if configured_layers == "auto":
            # llama-cpp-python uses -1 to offload all layers; "auto" is not a valid API value.
            selected_layers = -1
        else:
            try:
                selected_layers = min(256, max(0, int(configured_layers)))
            except ValueError:
                selected_layers = -1
        if configured_layers == "auto":
            # Try full CUDA, then progressively smaller model offload with the
            # multimodal projector on CPU, before falling back to CPU entirely.
            load_attempts = [(-1, True), (24, False), (16, False), (8, False), (0, False)]
        else:
            load_attempts = [(selected_layers, selected_layers > 0), (0, False)]
        last_error = None
        attempted = set()
        for gpu_layers, projector_gpu in load_attempts:
            if (gpu_layers, projector_gpu) in attempted:
                continue
            attempted.add((gpu_layers, projector_gpu))
            handler = None
            try:
                handler = Qwen35ChatHandler(
                    mmproj_path=str(self.vision_path),
                    use_gpu=projector_gpu,
                    image_max_tokens=self._env_int("OBLIVION_IMAGE_MAX_TOKENS", 256, 64, 1024),
                    enable_thinking=False,
                    verbose=False,
                )
                model = Llama(
                    model_path=str(self.model_path),
                    chat_handler=handler,
                    n_ctx=context_size,
                    n_batch=batch_size,
                    n_gpu_layers=gpu_layers,
                    n_threads=self._env_int(
                        "OBLIVION_CPU_THREADS", min(16, max(2, (os.cpu_count() or 4) - 2)), 2, 64
                    ),
                    verbose=False,
                )
                self._vision_handler = handler
                self._model = model
                return
            except Exception as exc:
                last_error = exc
                close = getattr(handler, "close", None)
                if callable(close):
                    close()
                if gpu_layers == 0:
                    break
        raise RuntimeError(
            "Oblivion could not load the embedded model using GPU or CPU inference. "
            f"Last error: {type(last_error).__name__}: {last_error}"
        ) from last_error

    def _content_text_and_image_tokens(self, content: object) -> tuple[str, int]:
        if isinstance(content, str):
            return content, 0
        if not isinstance(content, list):
            return str(content or ""), 0
        text_parts = []
        image_tokens = 0
        for item in content:
            if not isinstance(item, dict):
                text_parts.append(str(item))
                continue
            if item.get("type") == "text":
                text_parts.append(str(item.get("text", "")))
            elif item.get("type") in {"image_url", "input_image"}:
                image_tokens += int(os.getenv("OBLIVION_IMAGE_MAX_TOKENS", "256"))
        return "\n".join(text_parts), image_tokens

    def _message_token_count(self, messages: list[dict]) -> int:
        total = 32 + 12 * len(messages)
        for message in messages:
            text, image_tokens = self._content_text_and_image_tokens(message.get("content", ""))
            tokenizer = getattr(self._model, "tokenize", None)
            if callable(tokenizer):
                try:
                    total += len(tokenizer(text.encode("utf-8"), add_bos=False, special=False))
                except TypeError:
                    total += len(tokenizer(text.encode("utf-8")))
                except Exception:
                    total += max(1, (len(text) + 2) // 3)
            else:
                total += max(1, (len(text) + 2) // 3) if text else 0
            total += image_tokens
        return total

    def _fit_messages_to_context(self, messages: list[dict], max_tokens: int) -> tuple[list[dict], int]:
        """Trim oldest complete conversation turns before M-RoPE reaches its hard context limit."""
        fitted = [dict(message) for message in messages]
        if not fitted:
            raise ValueError("Inference needs at least one message.")
        output_tokens = max(64, min(int(max_tokens), self.context_size // 3))
        prompt_budget = self.context_size - output_tokens - 96
        while self._message_token_count(fitted) > prompt_budget:
            removable = [
                index for index, message in enumerate(fitted)
                if message.get("role") != "system" and index != len(fitted) - 1
            ]
            if not removable:
                break
            # Remove the oldest user/assistant pair together whenever possible.
            first = removable[0]
            del fitted[first]
            if first < len(fitted) and fitted[first].get("role") == "assistant" and first != len(fitted) - 1:
                del fitted[first]
        prompt_tokens = self._message_token_count(fitted)
        if prompt_tokens > prompt_budget:
            raise RuntimeError(
                "The current system instructions and latest message exceed Oblivion's "
                f"{self.context_size}-token context. Reduce the prompt or increase OBLIVION_CHAT_CONTEXT."
            )
        output_tokens = min(output_tokens, max(64, self.context_size - prompt_tokens - 96))
        return fitted, output_tokens

    def complete(
        self,
        messages: list[dict],
        *,
        max_tokens: int = 512,
        temperature: float = 0.7,
        json_mode: bool = False,
        image_bytes: bytes | None = None,
        on_delta: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> str:
        request_messages = list(messages)
        if image_bytes is not None:
            encoded = base64.b64encode(image_bytes).decode("ascii")
            last = dict(request_messages[-1])
            text = str(last.get("content", ""))
            last["content"] = [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}},
                {"type": "text", "text": text},
            ]
            request_messages[-1] = last

        with self._lock:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Inference was cancelled.")
            self._load()
            request_messages, bounded_max_tokens = self._fit_messages_to_context(request_messages, max_tokens)
            options = {
                "messages": request_messages,
                "max_tokens": bounded_max_tokens,
                "temperature": float(temperature),
                "stream": bool(on_delta),
            }
            if json_mode:
                options["response_format"] = {"type": "json_object"}
            result = self._model.create_chat_completion(**options)
            if not on_delta:
                return str(result["choices"][0]["message"].get("content", "")).strip()

            parts: list[str] = []
            try:
                for event in result:
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("Inference was cancelled.")
                    choices = event.get("choices", [])
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {})
                    token = delta.get("content", "")
                    if token:
                        token = str(token)
                        parts.append(token)
                        on_delta(token)
            finally:
                close = getattr(result, "close", None)
                if callable(close):
                    close()
            return "".join(parts).strip()

    def close(self) -> None:
        with self._lock:
            model, handler = self._model, self._vision_handler
            self._model = None
            self._vision_handler = None
            if model is not None:
                close = getattr(model, "close", None)
                if callable(close):
                    close()
            if handler is not None:
                close = getattr(handler, "close", None)
                if callable(close):
                    close()
