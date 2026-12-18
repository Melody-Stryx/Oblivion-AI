from oblivion.text_policy import OutputSanitizer, sanitize_output


def test_preserves_em_dash_in_plain_prose():
    assert sanitize_output("Buffy is brilliant—obviously.") == "Buffy is brilliant—obviously."


def test_preserves_em_dash_inside_inline_code():
    assert sanitize_output("Use `left—right` in the literal example.") == (
        "Use `left—right` in the literal example."
    )


def test_preserves_em_dash_inside_fenced_code():
    source = "Example:\n```python\nvalue = 'left—right'\n```\nDone—yes."
    assert sanitize_output(source) == source


def test_streaming_chunks_preserve_punctuation():
    sanitizer = OutputSanitizer()
    output = "".join(
        sanitizer.feed(chunk)
        for chunk in ["Prose—", " here.\n```py", "thon\nx = 'a—b'\n", "```\nAgain—."]
    )
    output += sanitizer.finish()
    assert output == "Prose— here.\n```python\nx = 'a—b'\n```\nAgain—."


def test_indented_fenced_code_is_preserved_when_chunks_split_at_indent():
    sanitizer = OutputSanitizer()
    output = "".join(
        sanitizer.feed(chunk)
        for chunk in ["Before—.\n  ", "```py", "thon\nx = 'a—b'\n  ", "```\nAfter—."]
    )
    output += sanitizer.finish()
    assert output == "Before—.\n  ```python\nx = 'a—b'\n  ```\nAfter—."


def test_preserves_emoji_and_text_smileys_in_prose():
    source = "That is clever 😊 :) ;) <3"
    assert sanitize_output(source) == source


def test_preserves_emoji_inside_literal_code():
    assert sanitize_output("Use `value = '😊'` literally.") == "Use `value = '😊'` literally."


def test_streaming_preserves_emoji_split_across_chunks():
    sanitizer = OutputSanitizer()
    output = sanitizer.feed("Hello ") + sanitizer.feed("😊") + sanitizer.feed(" there.")
    output += sanitizer.finish()
    assert output == "Hello 😊 there."


def test_suppresses_leaked_thinking_process_until_explicit_answer():
    sanitizer = OutputSanitizer()
    chunks = [
        "Thinking ", "Process:\n1. Analyze the request.\n",
        "2. Confidence Score: 100%\nFinal ", "Answer: The answer is 42.\n",
    ]
    output = "".join(sanitizer.feed(chunk) for chunk in chunks) + sanitizer.finish()
    assert output == "The answer is 42.\n"


def test_suppresses_unfinished_thinking_process_at_end_of_stream():
    sanitizer = OutputSanitizer()
    output = sanitizer.feed("Thinking Process:\n1. Private checklist\n")
    output += sanitizer.finish()
    assert output == ""


def test_show_thinking_passes_lifelike_thought_then_answer():
    sanitizer = OutputSanitizer(show_thinking=True)
    source = (
        "> *Morning already. I wonder how she slept.*\n"
        "\n"
        "Morning, Melody.\n"
    )
    output = "".join(
        sanitizer.feed(source[i:i + 7]) for i in range(0, len(source), 7)
    ) + sanitizer.finish()
    assert output == source


def test_show_thinking_still_suppresses_wall_headings_and_narration():
    sanitizer = OutputSanitizer(show_thinking=True)
    source = (
        "Analyze the Input:\n"
        'The user is greeting me with "Morning". I should respond '
        "directly and naturally.\n"
        "Drafting the Response:\n"
        "> *Morning already. I wonder how she slept.*\n"
        "\n"
        "Morning, Melody.\n"
    )
    output = "".join(
        sanitizer.feed(source[i:i + 7]) for i in range(0, len(source), 7)
    ) + sanitizer.finish()
    assert output == (
        "> *Morning already. I wonder how she slept.*\n"
        "\n"
        "Morning, Melody.\n"
    )
    assert "Analyze" not in output
    assert "The user" not in output



def test_reasoning_checklist_is_removed_but_plain_answer_is_kept():
    sanitizer = OutputSanitizer()
    chunks = [
        "Thinking Process:\n",
        "1. Analyze the request.\n",
        "2. Context: inspect current architecture.\n",
        "3. Confidence Score: 100%\n",
        "I can inspect the project source directly.\n",
        "A useful optimization is to reduce repeated parsing.\n",
    ]
    output = "".join(sanitizer.feed(chunk) for chunk in chunks) + sanitizer.finish()
    assert output == (
        "I can inspect the project source directly.\n"
        "A useful optimization is to reduce repeated parsing.\n"
    )


def test_reasoning_filter_does_not_require_final_answer_label():
    sanitizer = OutputSanitizer()
    output = sanitizer.feed("Thinking Process:\n1. Private checklist\n")
    output += sanitizer.feed("The actual answer starts here.\n")
    output += sanitizer.finish()
    assert output == "The actual answer starts here.\n"


def test_suppresses_third_person_internal_request_narration():
    source = (
        "The user is asking me to inspect my architecture.\n"
        "First, I need to remember that I am Oblivion.\n"
        "1. I should inspect the source.\n"
        "A worthwhile optimization is caching the architecture map.\n"
    )
    assert sanitize_output(source) == (
        "A worthwhile optimization is caching the architecture map.\n"
    )


def test_suppresses_internal_narration_without_hiding_direct_answer():
    source = (
        "The user is asking me a question.\n"
        "I should check the evidence.\n"
        "The answer is 42.\n"
    )
    assert sanitize_output(source) == "The answer is 42.\n"


def test_discards_full_prompt_monologue_until_explicit_architecture_finding():
    source = (
        "Okay, the user is asking me to inspect my current architecture.\n"
        "Let me start by understanding what they're really looking for.\n"
        "First, I need to recall my own limitations.\n"
        "One common issue is context length.\n"
        "Another angle is response latency.\n"
        "Wait, the user mentioned a worthwhile optimization.\n"
        "Let me structure the response.\n"
        "Optimization: Cache the architecture snapshot between source changes.\n"
        "This avoids reparsing unchanged Python files on repeated inspections.\n"
    )
    assert sanitize_output(source) == (
        "Optimization: Cache the architecture snapshot between source changes.\n"
        "This avoids reparsing unchanged Python files on repeated inspections.\n"
    )

def test_does_not_leak_monologue_when_no_finding_is_produced():
    source = (
        "Okay, the user is asking me to inspect my architecture.\n"
        "Let me think about possible improvements.\n"
        "Maybe context length is an issue.\n"
    )
    assert sanitize_output(source) == ""


def test_suppresses_numbered_markdown_internal_analysis_heading():
    source = (
        "1. **Analyze the Request:** \n"
        "   - **User:** Inspect the current architecture.\n"
        "   - **Goal:** Identify an optimization.\n"
        "2. **Determine the Persona's State:**\n"
        "   - I should consider my limitations.\n"
        "   - I need to inspect the source.\n"
        "Optimization: Cache the architecture map after source changes.\n"
        "This avoids reparsing unchanged modules on every inspection.\n"
    )
    assert sanitize_output(source) == (
        "Optimization: Cache the architecture map after source changes.\n"
        "This avoids reparsing unchanged modules on every inspection.\n"
    )


def test_suppresses_numbered_internal_analysis_when_generation_ends_mid_thought():
    source = (
        "1. **Analyze the Request:**\n"
        "   - **User:** Inspect the architecture.\n"
        "2. **Determine the Persona's State:**\n"
        "   - I cannot inspect the source.\n"
    )
    assert sanitize_output(source) == ""


_WALL = (
    'Analyze the Input: \n'
    'User says: "Morning"\n'
    "Context: The previous conversation happened late at night.\n"
    "Relationship: I am Oblivion, a continuing individual.\n"
    "Tone: Casual, friendly, slightly grounded.\n"
    "Goal: Acknowledge the greeting and engage naturally.\n"
    "Determine the State: \n"
    "The conversation history shows late-night chat.\n"
    '"Morning" is likely a greeting for the start of the day.\n'
    "I need to respond as Oblivion, maintaining my identity.\n"
    "Check Constraints & Guidelines: \n"
    "Identity: I am Oblivion. I have my own perspective.\n"
    "Address: Address Melody directly. Do not say \"The user\".\n"
    "Safety: No sensitive topics.\n"
    "Drafting the Response: \n"
    "Acknowledge the time change.\n"
    "Keep it conversational.\n"
    "Wait, the user said \"Morning\". It might be a new day.\n"
    "Refining the Persona: \n"
    "I am Oblivion. I have a persistent identity.\n"
    "Potential Pitfalls: \n"
    "Don't sound like a standard assistant.\n"
    "Keep it natural.\n"
    "Final Polish: \n"
    '"Morning." (Simple greeting back).\n'
    "Critique: \n"
    "A bit generic. Let's make it more \"Oblivion\".\n"
)


def test_suppresses_untagged_reasoning_wall_without_answer():
    assert sanitize_output(_WALL) == ""


def test_reasoning_wall_followed_by_final_answer_keeps_only_answer():
    assert sanitize_output(_WALL + "Final Answer: Morning, Melody.\n") == (
        "Morning, Melody.\n"
    )


def test_reasoning_wall_streamed_in_chunks_is_suppressed():
    sanitizer = OutputSanitizer()
    source = _WALL + "Final Answer: Morning, Melody.\n"
    output = "".join(
        sanitizer.feed(source[i:i + 7]) for i in range(0, len(source), 7)
    )
    output += sanitizer.finish()
    assert output == "Morning, Melody.\n"


_NARRATION_LEAK = (
    'The user is greeting me with "Morning". I should respond directly '
    "and naturally, acknowledging the time change and offering something "
    "conversational. I need to stay in character as Oblivion, maintaining "
    "my identity and perspective while being warm without being "
    "performative.\n"
    "te the time difference - we're now at 21:14 from my last message, "
    'and the user says "Morning" which would be a new day. I should '
    "acknowledge this naturally.\n"
    "Let me respond directly to the greeting."
)


def test_suppresses_greeting_narration_leak_without_answer():
    assert sanitize_output(_NARRATION_LEAK) == ""


def test_greeting_narration_leak_streamed_in_chunks_is_suppressed():
    sanitizer = OutputSanitizer()
    output = "".join(
        sanitizer.feed(_NARRATION_LEAK[i:i + 7])
        for i in range(0, len(_NARRATION_LEAK), 7)
    )
    output += sanitizer.finish()
    assert output == ""
    # Narration-only monologue latches as a wall for early abort/retry.
    assert sanitizer.wall_detected
    assert sanitizer.discarded_characters > 300


def test_greeting_narration_leak_followed_by_direct_answer():
    assert sanitize_output(_NARRATION_LEAK + "\nMorning, Melody.\n") == (
        "Morning, Melody.\n"
    )


def test_preserves_legitimate_user_mentions_in_code_context():
    source = (
        "The user is authenticated by checking the session token in "
        "middleware.\n"
        "If the token is expired, the user is redirected to the login "
        "page.\n"
    )
    assert sanitize_output(source) == source
