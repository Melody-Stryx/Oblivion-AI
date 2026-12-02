"""Small, replaceable adapter around llama.cpp local inference."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from threading import Event, RLock
from typing import Any


class ModelNotConfiguredError(RuntimeError):
    pass


class InferenceInterruptedError(RuntimeError):
    """Raised when foreground chat pre-empts background inference."""



def _filter_reasoning_chunks(chunks: Iterator[str]) -> Iterator[str]:
    """Remove Qwen-style private reasoning blocks, including tags split across chunks."""
    opening = "<think>"
    closing = "</think>"
    buffer = ""
    in_reasoning = False

    for chunk in chunks:
        buffer += chunk
        while buffer:
            lowered = buffer.lower()
            if in_reasoning:
                end = lowered.find(closing)
                if end >= 0:
                    buffer = buffer[end + len(closing):]
                    in_reasoning = False
                    continue
                buffer = buffer[-(len(closing) - 1):]
                break

            start = lowered.find(opening)
            if start >= 0:
                visible = buffer[:start]
                if visible:
                    yield visible
                buffer = buffer[start + len(opening):]
                in_reasoning = True
                continue

            safe_length = len(buffer) - (len(opening) - 1)
            if safe_length > 0:
                yield buffer[:safe_length]
                buffer = buffer[safe_length:]
            break

    if not in_reasoning and buffer:
        yield buffer


class LocalModel:
    """Loads one GGUF model and exposes cancellable streamed completion."""

    def __init__(self) -> None:
        self._model: Any | None = None
        self._loaded_path: str | None = None
        self._lock = RLock()
        self._background_cancel = Event()

    def prioritize_foreground(self) -> None:
        self._background_cancel.set()

    def resume_background(self) -> None:
        self._background_cancel.clear()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self, model_path: str, *, context_size: int = 8192, threads: int = 4) -> None:
        path = Path(model_path).expanduser()
        if not path.is_file() or path.suffix.lower() != ".gguf":
            raise ModelNotConfiguredError("Choose an existing GGUF model file in Settings.")
        with self._lock:
            if self._loaded_path == str(path.resolve()) and self._model is not None:
                return
            self.close()
            try:
                from llama_cpp import Llama
            except ImportError as exc:
                raise RuntimeError("llama-cpp-python is not installed. Install the project dependencies first.") from exc
            self._model = Llama(
                model_path=str(path),
                n_ctx=max(2048, min(32768, int(context_size))),
                n_threads=max(1, min(64, int(threads))),
                n_batch=512,
                n_gpu_layers=-1,
                verbose=False,
            )
            self._loaded_path = str(path.resolve())

    def stream(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        cancel: Event | None = None,
    ) -> Iterator[str]:
        if self._model is None:
            raise ModelNotConfiguredError("No model is loaded. Select a GGUF model in Settings.")
        with self._lock:
            request_messages = [dict(message) for message in messages]
            # Do not append Qwen3's /no_think directive: it disables the
            # model's reasoning mode. Private <think> content is filtered below.
            stream = self._model.create_chat_completion(
                messages=request_messages,
                max_tokens=max(64, min(8192, int(max_tokens))),
                temperature=max(0.0, min(2.0, float(temperature))),
                stream=True,
            )
            def text_chunks() -> Iterator[str]:
                for chunk in stream:
                    if cancel and cancel.is_set():
                        break
                    choice = chunk.get("choices", [{}])[0]
                    delta = choice.get("delta", {}).get("content", "")
                    if delta:
                        yield delta

            yield from _filter_reasoning_chunks(text_chunks())

    def complete(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.1,
        background: bool = False,
    ) -> str:
        """Run a bounded completion; background requests yield to foreground chat."""
        if self._model is None:
            raise ModelNotConfiguredError("No model is loaded.")
        cancel = self._background_cancel if background else None
        with self._lock:
            if cancel is not None and cancel.is_set():
                raise InferenceInterruptedError("Background inference yielded to foreground chat.")
            stream = self._model.create_chat_completion(
                messages=[dict(message) for message in messages],
                max_tokens=max(64, min(2048, int(max_tokens))),
                temperature=max(0.0, min(1.0, float(temperature))),
                stream=True,
            )
            chunks: list[str] = []
            for chunk in stream:
                if cancel is not None and cancel.is_set():
                    raise InferenceInterruptedError("Background inference yielded to foreground chat.")
                choice = chunk.get("choices", [{}])[0]
                delta = choice.get("delta", {}).get("content", "")
                if delta:
                    chunks.append(str(delta))
        return "".join(_filter_reasoning_chunks(iter(["".join(chunks)]))).strip()

    def close(self) -> None:
        with self._lock:
            model, self._model = self._model, None
            self._loaded_path = None
            if model is not None:
                close = getattr(model, "close", None)
                if callable(close):
                    close()
