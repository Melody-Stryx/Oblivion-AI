"""Small, replaceable adapter around llama.cpp local inference."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Sequence
import logging
import re
import time

import psutil
from pathlib import Path
from threading import Event, RLock
from typing import Any


class ModelNotConfiguredError(RuntimeError):
    pass


class InferenceInterruptedError(RuntimeError):
    """Raised when foreground chat pre-empts background inference."""



def _filter_reasoning_chunks(
    chunks: Iterator[str], *, include_reasoning: bool = False,
) -> Iterator[str]:
    """Hide thoughts by default; optionally expose them as her inner voice."""
    # Closing this generator (early wall abort) must close the upstream
    # chunk stream too, or generation keeps running behind the retry.
    try:
        yield from _filter_reasoning_chunks_inner(
            chunks, include_reasoning=include_reasoning,
        )
    finally:
        close = getattr(chunks, "close", None)
        if callable(close):
            close()


def _filter_reasoning_chunks_inner(
    chunks: Iterator[str], *, include_reasoning: bool = False,
) -> Iterator[str]:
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
                    if include_reasoning and buffer[:end]:
                        yield buffer[:end]
                    buffer = buffer[end + len(closing):]
                    in_reasoning = False
                    continue
                safe_length = len(buffer) - (len(closing) - 1)
                if include_reasoning and safe_length > 0:
                    yield buffer[:safe_length]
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
    elif in_reasoning and include_reasoning and buffer:
        yield buffer



ROUTINE_TURN_PATTERNS = (
    r"^(hi|hello|hey|morning|afternoon|evening|good night|thanks|thank you|okay|ok|got it)[.!? ]*$",
    r"^(yes|no|yep|nope|sure|right|exactly|understood)[.!? ]*$",
    r"^(sup|yo|howdy|hey there|what'?s up|how'?s it going)[.!? ]*$",
)

_LONG_OUTPUT_PATTERN = re.compile(
    r"\b(write|draft|compose|story|essay|poem|song|letter|list|"
    r"in detail|detailed|long|full|complete|everything)\b",
    re.IGNORECASE,
)


def is_routine_turn(text: str) -> bool:
    """True for greetings/acknowledgements that need no heavy context."""
    latest = str(text or "").strip()
    return bool(latest) and any(
        re.fullmatch(pattern, latest, re.IGNORECASE)
        for pattern in ROUTINE_TURN_PATTERNS
    )


class LocalModel:
    """Loads one GGUF model and exposes adaptive, latency-instrumented inference."""

    # Allocate deliberation according to task demand, not a blanket setting.
    _DEEP_REASONING_PATTERNS = (
        r"\b(debug|debugging|diagnos|root cause|traceback|exception|stack trace)\b",
        r"\b(implement|refactor|architect|design|optimi[sz]e|review|audit)\b",
        r"\b(compare|evaluate|trade.?off|reason through|step by step|derive|prove)\b",
        r"\b(multiple files|codebase|repository|project-wide|regression test)\b",
        r"\b(canon|lore|continuity|timeline|episode|season|spell|magic system|world.?building)\b",
        r"\b(character motivation|character arc|power limits|supernatural rules|game mechanics)\b",
        r"\b(why did you think|what made you think|what gave you that idea|what are you considering|explain your reasoning)\b",
        r"\b(contradict|inconsisten|verify|fact.?check|source|evidence|uncertain|ambigu)\b",
    )
    _MEDIUM_REASONING_PATTERNS = (
        r"\b(explain|analyse|analyze|work out|figure out|plan|recommend|should i|which is better)\b",
        r"\b(remember|based on what we discussed|earlier conversation|in this story|in this game)\b",
    )
    _ROUTINE_PATTERNS = ROUTINE_TURN_PATTERNS

    @staticmethod
    def _message_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return " ".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        return str(content or "")

    def _reasoning_budget(self, messages: Sequence[dict[str, Any]]) -> int:
        """Choose 0/128/384 reasoning tokens from the current task and its context."""
        import re

        user_messages = [
            self._message_text(item.get("content", ""))
            for item in messages if item.get("role") == "user"
        ]
        latest = user_messages[-1].strip() if user_messages else ""
        if not latest:
            return 0

        # Routine social turns are deliberately cheap, even in a long conversation.
        if any(re.fullmatch(pattern, latest, re.IGNORECASE) for pattern in self._ROUTINE_PATTERNS):
            return 0

        if len(latest) > 1200 or any(
            re.search(pattern, latest, re.IGNORECASE)
            for pattern in self._DEEP_REASONING_PATTERNS
        ):
            return 384

        # Recognise canon-heavy domains from recent context, while keeping simple
        # in-world logistics on the fast path.
        recent_context = " ".join(user_messages[-6:])
        in_buffy_context = bool(re.search(
            r"\b(buffy|angel|slayer|vampire|watcher|hellmouth|the bronze|sunnydale)\b",
            recent_context, re.IGNORECASE,
        ))
        if in_buffy_context and re.search(
            r"\b(canon|lore|continuity|timeline|spell|magic|rule|mechanic|season|episode)\b",
            latest, re.IGNORECASE,
        ):
            return 384

        if any(
            re.search(pattern, latest, re.IGNORECASE)
            for pattern in self._MEDIUM_REASONING_PATTERNS
        ):
            return 128

        # Don't classify every unknown question as trivial.
        if len(latest) > 180 or latest.rstrip().endswith("?"):
            return 128
        return 0

    def _context_limit(self) -> int:
        try:
            return max(2048, int(self._model.n_ctx()))
        except (AttributeError, TypeError, ValueError):
            return 8192

    def _message_token_count(self, message: dict[str, Any]) -> int:
        raw_content = message.get("content", "")
        if isinstance(raw_content, list):
            text_content = self._message_text(raw_content)
            image_count = sum(
                1 for part in raw_content
                if isinstance(part, dict) and part.get("type") == "image_url"
            )
            # Reserve a conservative amount for visual patches; the native
            # multimodal runtime accounts for the exact number during prefill.
            return self._message_token_count({"content": text_content}) + image_count * 1024
        content = self._message_text(raw_content)
        cached = self._token_count_cache.get(content)
        if cached is not None:
            self._token_count_cache.move_to_end(content)
            return cached
        tokenizer = getattr(self._model, "tokenize", None)
        if callable(tokenizer):
            try:
                count = len(tokenizer(content.encode("utf-8"), add_bos=False)) + 8
            except TypeError:
                count = len(tokenizer(content.encode("utf-8"))) + 8
        else:
            count = max(1, (len(content.encode("utf-8")) + 2) // 3) + 8
        content_bytes = len(content.encode("utf-8"))
        if content_bytes <= self._TOKEN_CACHE_MAX_ITEM_BYTES:
            self._token_count_cache[content] = count
            self._token_count_cache_bytes += content_bytes
            while (
                len(self._token_count_cache) > self._TOKEN_CACHE_MAX_ENTRIES
                or self._token_count_cache_bytes > self._TOKEN_CACHE_MAX_BYTES
            ):
                oldest, _ = self._token_count_cache.popitem(last=False)
                self._token_count_cache_bytes -= len(oldest.encode("utf-8"))
        return count

    def _truncate_message(self, message: dict[str, Any], token_budget: int) -> dict[str, Any]:
        result = dict(message)
        content = result.get("content", "")
        if isinstance(content, list):
            image_parts = [
                part for part in content
                if isinstance(part, dict) and part.get("type") == "image_url"
            ]
            text_parts = [
                dict(part) for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            ]
            text_budget = max(32, token_budget - len(image_parts) * 1024)
            text = self._message_text(text_parts)
            text_message = self._truncate_message({"content": text}, text_budget)
            result["content"] = (
                [{"type": "text", "text": text_message["content"]}]
                + image_parts
            )
            return result
        content = self._message_text(content)
        tokenizer = getattr(self._model, "tokenize", None)
        detokenizer = getattr(self._model, "detokenize", None)
        if callable(tokenizer) and callable(detokenizer):
            try:
                tokens = tokenizer(content.encode("utf-8"), add_bos=False)
            except TypeError:
                tokens = tokenizer(content.encode("utf-8"))
            kept = tokens[:max(0, token_budget - 8)]
            result["content"] = detokenizer(kept).decode("utf-8", errors="replace")
        else:
            result["content"] = content[:max(0, (token_budget - 8) * 3)]
        return result

    def _fit_messages_to_context(
        self, messages: Sequence[dict[str, Any]], max_tokens: int,
        *, context_limit_override: int | None = None,
    ) -> list[dict[str, str]]:
        """Keep core instructions and recent turns inside an adaptive context budget."""
        context_limit = self._context_limit()
        if context_limit_override is not None:
            context_limit = min(context_limit, max(2048, int(context_limit_override)))
        # Reserve the complete generation allowance, including private reasoning.
        # Leaving only a quarter of the context caused reasoning-heavy turns to
        # exhaust their output budget before the user-facing answer began.
        output_reserve = min(
            max(64, int(max_tokens)), max(64, context_limit - 512),
        )
        input_budget = max(256, context_limit - output_reserve - 128)
        system_budget = min(input_budget // 2, int(context_limit * 0.42))
        indexed = [(index, dict(message)) for index, message in enumerate(messages)]
        systems = [(i, m) for i, m in indexed if m.get("role") == "system"]
        conversation = [(i, m) for i, m in indexed if m.get("role") != "system"]
        # The primary instructions remain first, but live evidence for the
        # current task outranks optional identity, memory, and historical notes.
        # Otherwise a long stack of generic system context can crowd out the
        # source excerpts that a source-inspection request explicitly needs.
        first_system_index = systems[0][0] if systems else -1

        def system_priority(item):
            index, message = item
            content = self._message_text(message.get("content", ""))
            if index == first_system_index:
                return 0
            if "CURRENT SOURCE INSPECTION" in content:
                return 1
            if "OBLIVION SELF-KNOWLEDGE" in content:
                return 2
            return 3

        systems.sort(key=system_priority)
        selected: dict[int, dict[str, str]] = {}
        used_system = 0
        for index, message in systems:
            cost = self._message_token_count(message)
            remaining = system_budget - used_system
            if remaining <= 8:
                break
            if cost > remaining:
                selected[index] = self._truncate_message(message, remaining)
                used_system += remaining
                break
            selected[index] = message
            used_system += cost

        conversation_budget = input_budget - used_system
        used_conversation = 0
        # Walk backwards so the current request and most recent exchanges survive.
        for index, message in reversed(conversation):
            cost = self._message_token_count(message)
            remaining = conversation_budget - used_conversation
            if remaining <= 8:
                break
            if cost > remaining:
                # The newest message is the most important; retain a bounded prefix.
                if not selected or index == conversation[-1][0]:
                    selected[index] = self._truncate_message(message, remaining)
                break
            selected[index] = message
            used_conversation += cost

        return [selected[index] for index in sorted(selected)]

    @staticmethod
    def _normalize_chat_messages(messages: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
        """Place all system instructions in one leading message for chat-template compatibility."""
        system_parts = []
        conversation = []
        for item in messages:
            role = str(item.get("role", "user"))
            content = LocalModel._message_text(item.get("content", ""))
            if role == "system":
                if content.strip():
                    system_parts.append(content)
            else:
                conversation.append({"role": role, "content": content})
        normalized = []
        if system_parts:
            normalized.append({"role": "system", "content": "\n\n".join(system_parts)})
        normalized.extend(conversation)
        return normalized


    def _create_chat_stream(self, messages: Sequence[dict[str, str]], **kwargs):
        """Create a chat stream, retrying templates that reject system-role messages."""
        normalized = self._normalize_chat_messages(messages)
        try:
            stream = iter(self._model.create_chat_completion(
                messages=normalized, **kwargs,
            ))
            first = next(stream, None)
        except Exception as exc:
            message = str(exc).casefold()
            if "system message must be at the beginning" not in message:
                raise
            system_text = next(
                (item["content"] for item in normalized if item.get("role") == "system"),
                "",
            )
            if not system_text:
                raise
            fallback = []
            inserted = False
            for item in normalized:
                if item.get("role") == "system":
                    continue
                copied = dict(item)
                if copied.get("role") == "user" and not inserted:
                    copied["content"] = (
                        "Instructions for this conversation:\n"
                        + system_text + "\n\n"
                        + str(copied.get("content", ""))
                    )
                    inserted = True
                fallback.append(copied)
            if not inserted:
                fallback.insert(0, {
                    "role": "user",
                    "content": "Instructions for this conversation:\n" + system_text,
                })
            logging.getLogger(__name__).warning(
                "Chat template rejected the system role; retrying with instructions "
                "embedded in the first user message."
            )
            stream = iter(self._model.create_chat_completion(
                messages=fallback, **kwargs,
            ))
            first = next(stream, None)
        if first is not None:
            yield first
            yield from stream



    _TOKEN_CACHE_MAX_ENTRIES = 512
    _TOKEN_CACHE_MAX_BYTES = 8 * 1024 * 1024
    _TOKEN_CACHE_MAX_ITEM_BYTES = 128 * 1024

    def __init__(self) -> None:
        self._model: Any | None = None
        self._loaded_path: str | None = None
        self._mmproj_path: str | None = None
        self._lock = RLock()
        self._background_cancel = Event()
        self._token_count_cache: OrderedDict[str, int] = OrderedDict()
        self._token_count_cache_bytes = 0
        self.last_completion_diagnostics: dict[str, Any] = {}
        self._configured_threads = 4
        self._background_threads = 2

    def prioritize_foreground(self) -> None:
        self._background_cancel.set()

    def resume_background(self) -> None:
        self._background_cancel.clear()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def supports_vision(self) -> bool:
        return self._model is not None and self._mmproj_path is not None

    def load(
        self, model_path: str, *, mmproj_path: str | None = None,
        context_size: int = 8192, threads: int = 4,
    ) -> None:
        path = Path(model_path).expanduser()
        if not path.is_file() or path.suffix.lower() != ".gguf":
            raise ModelNotConfiguredError("Choose an existing GGUF model file in Settings.")
        projector = Path(mmproj_path).expanduser() if mmproj_path else None
        if projector is not None and (
            not projector.is_file() or projector.suffix.lower() != ".gguf"
        ):
            raise ModelNotConfiguredError(
                "Choose an existing GGUF multimodal projector (mmproj) file."
            )
        with self._lock:
            if (
                self._loaded_path == str(path.resolve())
                and self._mmproj_path == (str(projector.resolve()) if projector else None)
                and self._model is not None
            ):
                return
            self.close()
            try:
                from llama_cpp import Llama
            except ImportError as exc:
                raise RuntimeError("llama-cpp-python is not installed. Install the project dependencies first.") from exc
            self._configured_threads = max(1, min(64, int(threads)))
            load_options = {
                "model_path": str(path),
                "mmproj_path": str(projector) if projector else None,
                "n_ctx": max(2048, min(32768, int(context_size))),
                "n_threads": self._configured_threads,
                # Larger prefill batches process the prompt faster on GPU;
                # 128 was needlessly conservative for a 9B model.
                "n_batch": 512,
                "n_gpu_layers": -1,
                # Keep llama.cpp's backend and layer-offload diagnostics visible in
                # the launch console. This is how we verify real CUDA execution.
                "verbose": True,
            }
            try:
                self._model = Llama(**load_options, flash_attn=True)
            except Exception:
                # Some bindings/models reject flash attention; never let an
                # optimisation flag prevent the model loading at all.
                logging.getLogger(__name__).warning(
                    "Flash attention unavailable; loading without it.", exc_info=True,
                )
                self._model = Llama(**load_options)
            self._loaded_path = str(path.resolve())
            self._mmproj_path = str(projector.resolve()) if projector else None
            self._token_count_cache.clear()
            self._token_count_cache_bytes = 0

    def _set_native_threads(self, count: int) -> None:
        """Adjust llama.cpp CPU workers when the installed binding supports it."""
        setter = getattr(self._model, "set_n_threads", None)
        if callable(setter):
            try:
                setter(max(1, int(count)))
            except (TypeError, ValueError, RuntimeError):
                logging.getLogger(__name__).debug("Runtime thread adjustment is unavailable.", exc_info=True)

    @staticmethod
    def _background_resource_pressure() -> tuple[bool, str]:
        """Fail closed when background inference has no measured desktop headroom."""
        try:
            cpu = float(psutil.cpu_percent(interval=None))
            memory = psutil.virtual_memory()
            if cpu >= 70.0:
                return True, f"CPU load is {cpu:.0f}% (background threshold 70%)."
            if float(memory.percent) >= 88.0 or float(memory.available) < 3 * (1024 ** 3):
                return True, f"RAM pressure is {float(memory.percent):.0f}% with {float(memory.available) / (1024 ** 3):.1f} GB available."
        except Exception as exc:
            return True, f"Resource telemetry is unavailable: {type(exc).__name__}."
        return False, ""

    def stream(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        cancel: Event | None = None,
        show_thinking: bool = False,
    ) -> Iterator[str]:
        with self._lock:
            if self._model is None:
                raise ModelNotConfiguredError("No model is loaded. Select a GGUF model in Settings.")
            self._set_native_threads(self._configured_threads)
            bounded_max_tokens = max(64, min(8192, int(max_tokens)))
            latest_user = next((
                self._message_text(item.get("content", ""))
                for item in reversed(messages) if item.get("role") == "user"
            ), "")
            routine_turn = is_routine_turn(latest_user)
            # Oblivion always thinks; show_thinking only controls whether
            # her thoughts are visible in chat. The budget stays adaptive,
            # with one addition: a routine turn with thoughts shown gets a
            # small budget so a greeting carries a brief natural thought
            # before the reply. Hidden routine turns stay fast and direct.
            reasoning_budget = self._reasoning_budget(messages)
            if show_thinking and routine_turn and reasoning_budget == 0:
                reasoning_budget = 64
            fast_path = reasoning_budget == 0
            # Lean prompt/output caps are for routine and other fast turns.
            lean_path = fast_path or routine_turn
            if lean_path:
                # A greeting does not need a 1024-token allowance; the cap
                # also shrinks the output reserve, leaving the prompt lean.
                # Explicit long-form requests keep the configured budget.
                if not _LONG_OUTPUT_PATTERN.search(latest_user):
                    bounded_max_tokens = min(bounded_max_tokens, 256)
            # llama.cpp's max_tokens covers both reasoning and answer tokens.
            # Keep the configured answer allowance intact and add a separate
            # reasoning allowance, rather than making the two compete.
            reasoning_reserve = 0
            if reasoning_budget:
                available_context = max(0, self._context_limit() - bounded_max_tokens - 512)
                reasoning_reserve = min(
                    max(512, reasoning_budget * 4)
                    if reasoning_budget >= 128 else reasoning_budget * 2,
                    available_context,
                )
            response_limit = bounded_max_tokens + reasoning_reserve
            prompt_context_limit = min(self._context_limit(), 3072) if lean_path else self._context_limit()
            request_messages = self._fit_messages_to_context(
                messages, response_limit,
                context_limit_override=prompt_context_limit,
            )
            # A zero reasoning budget must affect generation, not merely its
            # accounting. Qwen3 otherwise may emit a long <think> block anyway,
            # consuming the answer budget on routine social turns.
            if fast_path and not show_thinking:
                # Every model, not only Qwen3: a no-thinking turn must not
                # spend a minute generating an untagged planning wall
                # ("Analyze the Input:", "Drafting the Response:", ...)
                # that then has to be hidden. Hiding it does not reclaim
                # the time.
                direct_instruction = (
                    "\n\nDIRECT ANSWER: This is a routine turn and your "
                    "thoughts are hidden. Answer "
                    "directly and naturally, in character. Do not analyse "
                    "the input, plan, draft, critique, or rehearse the "
                    "response. No internal monologue, no planning sections "
                    "or headings, no checklist. Output only the reply itself."
                )
                for item in request_messages:
                    if item.get("role") == "system" and isinstance(item.get("content"), str):
                        item["content"] += direct_instruction
                        break
                else:
                    request_messages.insert(0, {
                        "role": "system",
                        "content": direct_instruction.strip(),
                    })
            model_name = Path(self._loaded_path or "").name.casefold().replace("_", ".")
            if fast_path and "qwen3" in model_name and "qwen3.5" not in model_name:
                for message in reversed(request_messages):
                    if message.get("role") == "user" and isinstance(message.get("content"), str):
                        message["content"] = message["content"].rstrip() + "\n/no_think"
                        break
            if show_thinking and reasoning_budget:
                for item in request_messages:
                    if item.get("role") == "system":
                        item["content"] += (
                            "\n\nSHOW YOUR THINKING: Your thoughts are visible "
                            "in chat. Begin with your thought as an italic "
                            "blockquote, one line per thought, like:\n"
                            "> *Morning already. I wonder how she slept.*\n"
                            "Then a blank line, then your reply itself, plainly. "
                            "Think in your own first-person inner voice, in "
                            "character, the way a person actually thinks: brief "
                            "and natural for simple exchanges (a sentence or "
                            "two), deeper only when the question deserves it. "
                            "Refer to Melody by name or as she/her, never as "
                            "\"the user\". No analysis headings, no checklists, "
                            "no planning narration (never \"I should respond...\" "
                            "or \"let me draft...\"), no rehearsing near-identical "
                            "drafts, no reciting your instructions. If you notice "
                            "you are circling the same point, settle it or move "
                            "on. The thought is yours; the reply is for her."
                        )
                        break
                else:
                    request_messages.insert(0, {
                        "role": "system",
                        "content": (
                            "SHOW YOUR THINKING: Begin with a brief thought "
                            "in your own first-person inner voice as an italic "
                            "blockquote (> *...*), then a blank line and your "
                            "reply itself. No analysis headings, checklists, "
                            "or planning narration; never \"the user\"."
                        ),
                    })
            request_messages = self._normalize_chat_messages(request_messages)
            started = time.perf_counter()
            prompt_tokens = sum(self._message_token_count(item) for item in request_messages)
            model_name = Path(self._loaded_path or "").name.casefold()
            if "gpt-oss" in model_name or "gpt_oss" in model_name:
                # GPT-OSS is trained for its native MXFP4 weights and the
                # recommended sampling profile is temperature/top_p 1.0
                # with no repetition penalty.
                sampling_options = {
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "repeat_penalty": 1.0,
                }
            else:
                sampling_options = {
                    "temperature": max(0.0, min(2.0, float(temperature))),
                }
            stream = self._create_chat_stream(
                request_messages,
                max_tokens=response_limit,
                **sampling_options,
                reasoning_budget=reasoning_budget,
                stream=True,
            )
            first_token_at: float | None = None
            finish_reason: str | None = None
            generated_parts: list[str] = []
            reasoning_header_emitted = False
            answer_header_emitted = False
            reasoning_pending_newline = False

            def text_chunks() -> Iterator[str]:
                nonlocal first_token_at, finish_reason, reasoning_header_emitted, answer_header_emitted, reasoning_pending_newline
                try:
                    for chunk in stream:
                        if cancel and cancel.is_set():
                            break
                        choice = chunk.get("choices", [{}])[0]
                        if choice.get("finish_reason") is not None:
                            finish_reason = str(choice["finish_reason"])
                        delta_payload = choice.get("delta", {}) or {}
                        if not isinstance(delta_payload, dict):
                            delta_payload = {}
                        content = delta_payload.get("content", "")
                        if isinstance(content, list):
                            content = "".join(
                                str(part.get("text", "")) for part in content
                                if isinstance(part, dict) and part.get("type") == "text"
                            )
                        reasoning = ""
                        if show_thinking:
                            reasoning = next((
                                value for value in (
                                    delta_payload.get("reasoning_content"),
                                    delta_payload.get("reasoning"),
                                    delta_payload.get("thinking"),
                                    choice.get("reasoning_content"),
                                ) if isinstance(value, str) and value
                            ), "")
                        if reasoning:
                            if first_token_at is None:
                                first_token_at = time.perf_counter()
                                logging.getLogger(__name__).info(
                                    "Inference first token: %.2fs (reasoning budget=%d, prompt messages=%d, prompt tokens~%d, context budget=%d)",
                                    first_token_at - started, reasoning_budget, len(request_messages), prompt_tokens, prompt_context_limit,
                                )
                            if not reasoning_header_emitted:
                                reasoning_header_emitted = True
                                yield "> *"
                            elif reasoning_pending_newline:
                                reasoning_pending_newline = False
                                yield "*\n> *"
                            generated_parts.append(reasoning)
                            # Keep every thought line inside the italic
                            # blockquote so it reads as inner voice, visually
                            # distinct from the reply that follows. A trailing
                            # newline is held pending so the quote never ends
                            # on an empty "> *" line.
                            body = reasoning
                            if body.endswith("\n"):
                                reasoning_pending_newline = True
                                body = body[:-1]
                            if body:
                                yield body.replace("\n", "*\n> *")
                        if content:
                            if first_token_at is None:
                                first_token_at = time.perf_counter()
                                logging.getLogger(__name__).info(
                                    "Inference first token: %.2fs (reasoning budget=%d, prompt messages=%d, prompt tokens~%d, context budget=%d)",
                                    first_token_at - started, reasoning_budget, len(request_messages), prompt_tokens, prompt_context_limit,
                                )
                            if reasoning_header_emitted and not answer_header_emitted:
                                answer_header_emitted = True
                                yield "*\n\n"
                            generated_parts.append(str(content))
                            yield str(content)
                finally:
                    close_stream = getattr(stream, "close", None)
                    if callable(close_stream):
                        close_stream()
                    finished = time.perf_counter()
                    generated_text = "".join(generated_parts)
                    tokenizer = getattr(self._model, "tokenize", None)
                    try:
                        output_tokens = len(tokenizer(generated_text.encode("utf-8"), add_bos=False)) if callable(tokenizer) else max(1, len(generated_text) // 4)
                    except (TypeError, ValueError):
                        output_tokens = max(1, len(generated_text) // 4)
                    generation_seconds = max(0.001, finished - (first_token_at or started))
                    total_seconds = finished - started
                    logging.getLogger(__name__).info(
                        "Inference complete: total=%.2fs, time_to_first_token=%.2fs, prompt_tokens~%d, output_tokens~%d, generation_speed=%.2f tok/s, finish_reason=%s, answer_budget=%d, reasoning_reserve=%d, cancelled=%s",
                        total_seconds, (first_token_at - started) if first_token_at else total_seconds,
                        prompt_tokens, output_tokens, output_tokens / generation_seconds,
                        finish_reason or "unknown", bounded_max_tokens, reasoning_reserve,
                        bool(cancel and cancel.is_set()),
                    )

            first_visible = False
            filtered = _filter_reasoning_chunks(
                text_chunks(), include_reasoning=show_thinking,
            )
            try:
                for visible in filtered:
                    if not first_visible:
                        first_visible = True
                        logging.getLogger(__name__).info(
                            "Inference first visible text: %.2fs", time.perf_counter() - started,
                        )
                    yield visible
            finally:
                # Consumer closed us (reasoning-wall early abort): stop
                # generation and release the model lock for the retry.
                filtered.close()
            if reasoning_header_emitted and not answer_header_emitted:
                # Thought with no reply after it: close the blockquote.
                yield "*\n"
            if finish_reason == "length" and not (cancel and cancel.is_set()):
                yield "\n\n[Generation limit reached before a complete response was produced.]"

    def complete(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.1,
        background: bool = False,
        cancel: Event | None = None,
        structured_json: bool = False,
    ) -> str:
        """Run a bounded completion; optionally constrain output to a JSON object."""
        background_cancel = self._background_cancel if background else None
        if background:
            pressured, reason = self._background_resource_pressure()
            if pressured:
                raise InferenceInterruptedError("Background inference deferred to protect foreground applications. " + reason)
        with self._lock:
            if self._model is None:
                raise ModelNotConfiguredError("No model is loaded.")
            if (cancel is not None and cancel.is_set()) or (
                background_cancel is not None and background_cancel.is_set()
            ):
                raise InferenceInterruptedError("Inference was cancelled or yielded to foreground chat.")
            if background:
                self._set_native_threads(self._background_threads)
            bounded_max_tokens = max(64, min(2048, int(max_tokens)))
            request_messages = self._fit_messages_to_context(messages, bounded_max_tokens)
            request_messages = self._normalize_chat_messages(request_messages)
            if structured_json and self._loaded_path:
                # llama-cpp-python's create_chat_completion API does not expose
                # chat_template_kwargs. Qwen3 supports the equivalent per-turn
                # soft switch in the user message itself.
                model_name = Path(self._loaded_path).name.casefold().replace("_", ".")
                if "qwen3" in model_name and "qwen3.5" not in model_name:
                    for message in reversed(request_messages):
                        if message.get("role") == "user" and isinstance(message.get("content"), str):
                            message["content"] = message["content"].rstrip() + "\n/no_think"
                            break
            model_name = Path(self._loaded_path or "").name.casefold()
            if "gpt-oss" in model_name or "gpt_oss" in model_name:
                sampling_options = {
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "repeat_penalty": 1.0,
                }
            else:
                sampling_options = {
                    "temperature": max(0.0, min(1.0, float(temperature))),
                }
            completion_options = {
                "max_tokens": bounded_max_tokens,
                **sampling_options,
                # Tool actions are protocol output, not a conversational answer.
                # Allowing a reasoning pass here lets some models emit channel
                # tokens and consume the constrained JSON response budget before
                # producing the required action envelope.
                "reasoning_budget": 0 if structured_json else 128,
                "stream": True,
            }
            if structured_json:
                # Qwen3's /no_think soft switch was added to the final user
                # message above. Do not pass chat_template_kwargs: the
                # llama-cpp-python create_chat_completion API rejects it.
                # Constrain the model to the execution protocol itself, not just
                # syntactically valid JSON. This prevents alternate keys and
                # malformed action envelopes from reaching the dispatcher.
                completion_options["response_format"] = {
                    # llama-cpp-python expects its native response_format shape:
                    # type=json_object with the JSON Schema under the "schema" key.
                    # The OpenAI-style type=json_schema/json_schema envelope is not
                    # interpreted by its chat formatter and does not activate grammar generation.
                    "type": "json_object",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "action": {
                                "type": "string",
                                "enum": [
                                    "inspect_project", "inspect_runtime",
                                    "list_project_files", "read_project_file",
                                    "search_project", "run_project_tests",
                                    "run_project_command", "apply_project_change",
                                    "finish",
                                ],
                            },
                            "arguments": {
                                "type": "object",
                                "properties": {
                                    "path": {"type": "string"},
                                    "prefix": {"type": "string"},
                                    "query": {"type": "string"},
                                    "command": {"type": "string"},
                                    "request": {"type": "string"},
                                },
                                "additionalProperties": False,
                            },
                        },
                        "required": ["action"],
                        "additionalProperties": False,
                    },
                }
            stream = self._create_chat_stream(request_messages, **completion_options)
            chunks: list[str] = []
            finish_reason: str | None = None
            for chunk in stream:
                if (cancel is not None and cancel.is_set()) or (
                    background_cancel is not None and background_cancel.is_set()
                ):
                    raise InferenceInterruptedError("Inference was cancelled or yielded to foreground chat.")
                choice = chunk.get("choices", [{}])[0]
                if choice.get("finish_reason") is not None:
                    finish_reason = str(choice["finish_reason"])
                delta = choice.get("delta", {}).get("content", "")
                if delta:
                    chunks.append(str(delta))
            raw_response = "".join(chunks)
            if structured_json:
                self.last_completion_diagnostics = {
                    "finish_reason": finish_reason or "unknown",
                    "raw_response": raw_response,
                    "response_format": completion_options["response_format"],
                    "model_path": self._loaded_path,
                }
                logging.getLogger(__name__).info(
                    "Structured generation diagnostics: model=%s finish_reason=%s "
                    "response_chars=%d raw_response=%r",
                    self._loaded_path, finish_reason or "unknown",
                    len(raw_response), raw_response[:3000],
                )
        return "".join(_filter_reasoning_chunks(iter([raw_response if 'raw_response' in locals() else "".join(chunks)]))).strip()

    def close(self) -> None:
        with self._lock:
            model, self._model = self._model, None
            self._loaded_path = None
            self._mmproj_path = None
            self._token_count_cache.clear()
            self._token_count_cache_bytes = 0
            if model is not None:
                close = getattr(model, "close", None)
                if callable(close):
                    close()
