"""Early abort + one retry when the model generates a reasoning wall.

Hiding a wall with the sanitizer does not reclaim the time spent
generating it: a routine "Morning" once ran for over two minutes, hit
the generation limit, and produced no answer at all. So once the
sanitizer has established a reasoning wall and discarded a bounded
amount of text with no visible answer, stop the stream and retry once
with a much stronger direct-reply setup.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from threading import Event
from typing import Any

from oblivion.text_policy import OutputSanitizer

# ~150 tokens of discarded planning is plenty of evidence; a legitimate
# short checklist that precedes an answer is far smaller than this.
WALL_ABORT_DISCARDED_CHARACTERS = 600
RETRY_MAX_TOKENS = 160
RETRY_TEMPERATURE = 0.3

RETRY_INSTRUCTION = (
    "RETRY: Your previous attempt produced internal analysis instead of "
    "a reply, so it was discarded. Now output only the direct reply "
    "itself, in character. No analysis, no planning, no drafting, no "
    "headings, no checklist, no internal monologue. Just the reply."
)
# With thoughts shown, the retry keeps her inner voice: one brief lifelike
# thought, then the reply. Legitimate shown thoughts are never the wall.
RETRY_INSTRUCTION_SHOW_THINKING = (
    "RETRY: Your previous attempt produced analysis headings/checklists "
    "instead of thinking like yourself, so it was discarded. Now think "
    "briefly in your own first-person inner voice as an italic blockquote "
    "(> *...*), a sentence or two, then a blank line and your reply "
    "itself, in character. No analysis headings, no checklist, no "
    "planning narration, never \"the user\"."
)

_log = logging.getLogger(__name__)


def _attempt(
    model: Any,
    messages: Sequence[dict[str, Any]],
    *,
    max_tokens: int,
    temperature: float,
    cancel: Event | None,
    show_thinking: bool,
    emit: Callable[[str], None],
) -> tuple[int, bool, OutputSanitizer]:
    """Stream one attempt through the sanitizer.

    Returns (visible_characters, aborted_for_wall, sanitizer). Visible
    text is handed to ``emit`` as it arrives; discarded wall text never
    reaches it, so nothing about the wall is displayed or persisted.
    """
    sanitizer = OutputSanitizer(show_thinking=show_thinking)
    visible_characters = 0
    aborted = False
    stream = iter(model.stream(
        messages, max_tokens=max_tokens, temperature=temperature,
        cancel=cancel, show_thinking=show_thinking,
    ))
    try:
        for part in stream:
            if cancel is not None and cancel.is_set():
                break
            safe_part = sanitizer.feed(part)
            if safe_part:
                visible_characters += len(safe_part)
                emit(safe_part)
            if (
                visible_characters == 0
                and sanitizer.wall_detected
                and sanitizer.discarded_characters
                >= WALL_ABORT_DISCARDED_CHARACTERS
            ):
                aborted = True
                _log.info(
                    "Reasoning wall aborted early after %d discarded "
                    "characters with no visible answer",
                    sanitizer.discarded_characters,
                )
                break
        if not aborted and not (cancel is not None and cancel.is_set()):
            final_part = sanitizer.finish()
            if final_part:
                visible_characters += len(final_part)
                emit(final_part)
    finally:
        # Closing the generator releases the model lock promptly so the
        # retry (or the next turn) is not stuck behind a dead stream.
        close = getattr(stream, "close", None)
        if callable(close):
            close()
    return visible_characters, aborted, sanitizer


def stream_with_wall_retry(
    model: Any,
    messages: Sequence[dict[str, Any]],
    *,
    max_tokens: int,
    temperature: float,
    cancel: Event | None = None,
    show_thinking: bool = False,
    emit: Callable[[str], None],
) -> int:
    """Stream a chat reply, aborting and retrying once on a reasoning wall.

    Returns the number of visible characters emitted. Zero means the
    caller should show its fallback message. The user's cancel event is
    respected throughout: a cancelled turn is never retried.
    """
    visible, aborted, sanitizer = _attempt(
        model, messages, max_tokens=max_tokens, temperature=temperature,
        cancel=cancel, show_thinking=show_thinking, emit=emit,
    )
    # Any visible text (a shown thought and/or the reply) means this was
    # not a wall-only failure. Shown thoughts never trigger a retry; only
    # a fully discarded wall with nothing visible does, in either mode.
    if visible > 0:
        return visible
    if cancel is not None and cancel.is_set():
        return visible
    if not (aborted or sanitizer.wall_detected
            or sanitizer.discarded_characters > 0):
        # Genuinely empty response, not a wall; leave it to the caller.
        return visible

    _log.info(
        "Retrying once after reasoning wall (aborted=%s, discarded=%d)",
        aborted, sanitizer.discarded_characters,
    )
    # Copy so the retry scaffolding never mutates the caller's message
    # list or gets persisted into conversation history.
    retry_messages = [dict(item) for item in messages]
    retry_messages.append({
        "role": "system",
        "content": (
            RETRY_INSTRUCTION_SHOW_THINKING if show_thinking
            else RETRY_INSTRUCTION
        ),
    })
    retry_visible, _, _ = _attempt(
        model, retry_messages,
        max_tokens=min(max_tokens, RETRY_MAX_TOKENS),
        temperature=RETRY_TEMPERATURE,
        cancel=cancel, show_thinking=show_thinking, emit=emit,
    )
    return retry_visible
