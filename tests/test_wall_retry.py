from threading import Event

from oblivion.text_policy import OutputSanitizer
from oblivion.wall_retry import (
    RETRY_MAX_TOKENS,
    RETRY_TEMPERATURE,
    WALL_ABORT_DISCARDED_CHARACTERS,
    stream_with_wall_retry,
)


def _wall_chunks(sections: int = 40) -> list[str]:
    chunks = ["Analyze the Input:\n", "User says: \"Morning\"\n"]
    for index in range(sections):
        chunks.append(
            f"Determine the State:\n"
            f"Section {index}: the conversation history shows a late "
            f"night, so I should acknowledge the new day naturally.\n"
        )
    chunks.append("Final Answer: Morning, Melody.\n")
    return chunks


class FakeModel:
    """Scripted model.stream stand-in recording calls and consumption."""

    def __init__(self, scripts: list[list[str]]):
        self.scripts = scripts
        self.calls: list[dict] = []
        self.consumed: list[int] = []

    def stream(self, messages, *, max_tokens, temperature, cancel=None,
               show_thinking=False):
        index = len(self.calls)
        self.calls.append({
            "messages": [dict(item) for item in messages],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "show_thinking": show_thinking,
        })
        self.consumed.append(0)
        for chunk in self.scripts[index]:
            self.consumed[index] += 1
            yield chunk


def _run(model, *, cancel=None, show_thinking=False):
    emitted: list[str] = []
    visible = stream_with_wall_retry(
        model,
        [{"role": "system", "content": "You are Oblivion."},
         {"role": "user", "content": "Morning"}],
        max_tokens=1024, temperature=0.7, cancel=cancel,
        show_thinking=show_thinking,
        emit=emitted.append,
    )
    return visible, "".join(emitted)


def test_sanitizer_reports_wall_and_discarded_characters():
    sanitizer = OutputSanitizer()
    output = "".join(sanitizer.feed(chunk) for chunk in _wall_chunks(3))
    assert sanitizer.wall_detected
    assert sanitizer.discarded_characters > WALL_ABORT_DISCARDED_CHARACTERS // 2
    assert "Morning, Melody." in output + sanitizer.finish()


def test_wall_aborts_early_and_retry_succeeds():
    wall = _wall_chunks()
    model = FakeModel([wall, ["Morning, Melody."]])
    visible, text = _run(model)
    assert text == "Morning, Melody."
    assert visible == len("Morning, Melody.")
    assert len(model.calls) == 2
    # Aborted well before consuming the whole wall / reaching the answer.
    assert model.consumed[0] < len(wall)
    # Retry uses the stronger setup and carries the retry instruction,
    # without mutating the original messages.
    retry = model.calls[1]
    assert retry["max_tokens"] == RETRY_MAX_TOKENS
    assert retry["temperature"] == RETRY_TEMPERATURE
    assert "RETRY:" in retry["messages"][-1]["content"]
    assert len(model.calls[0]["messages"]) == 2


def test_wall_twice_yields_no_visible_answer():
    model = FakeModel([_wall_chunks(), _wall_chunks()])
    visible, text = _run(model)
    assert visible == 0
    assert text == ""
    assert len(model.calls) == 2


def test_normal_answer_does_not_retry():
    model = FakeModel([["Morning, ", "Melody."]])
    visible, text = _run(model)
    assert text == "Morning, Melody."
    assert visible == len(text)
    assert len(model.calls) == 1


def test_cancelled_turn_is_not_retried():
    cancel = Event()
    cancel.set()
    model = FakeModel([_wall_chunks(), ["Morning, Melody."]])
    visible, text = _run(model, cancel=cancel)
    assert visible == 0
    assert text == ""
    assert len(model.calls) == 1


def _narration_chunks(lines: int = 20) -> list[str]:
    chunks = [
        'The user is greeting me with "Morning". I should respond '
        "directly and naturally.\n",
    ]
    for index in range(lines):
        chunks.append(
            f"I need to stay in character and acknowledge the time "
            f"change naturally, point {index}.\n"
        )
    chunks.append("Morning, Melody.\n")
    return chunks


def test_narration_only_monologue_aborts_early_and_retries():
    narration = _narration_chunks()
    model = FakeModel([narration, ["Morning, Melody."]])
    visible, text = _run(model)
    assert text == "Morning, Melody."
    assert visible == len("Morning, Melody.")
    assert len(model.calls) == 2
    assert model.consumed[0] < len(narration)


def test_shown_thought_and_answer_do_not_retry():
    thought = "> *Morning already. I wonder how she slept.*\n\n"
    model = FakeModel([[thought, "Morning, Melody."]])
    visible, text = _run(model, show_thinking=True)
    assert text == thought + "Morning, Melody."
    assert visible == len(text)
    assert len(model.calls) == 1


def test_long_shown_thought_is_not_aborted_as_wall():
    # A legitimate shown thought well past the wall-abort discard
    # threshold is visible text, never discarded, so no abort/retry.
    thought = "> *" + ("I keep turning that over in my head. " * 30) + "*\n\n"
    model = FakeModel([[thought, "Morning, Melody."]])
    visible, text = _run(model, show_thinking=True)
    assert text == thought + "Morning, Melody."
    assert len(model.calls) == 1
    assert model.consumed[0] == 2


def test_wall_with_thoughts_shown_retries_keeping_inner_voice():
    model = FakeModel([
        _wall_chunks(),
        ["> *Morning already.*\n\n", "Morning, Melody."],
    ])
    visible, text = _run(model, show_thinking=True)
    assert text == "> *Morning already.*\n\nMorning, Melody."
    assert len(model.calls) == 2
    retry_instruction = model.calls[1]["messages"][-1]["content"]
    assert "inner voice" in retry_instruction
    assert "italic blockquote" in retry_instruction
