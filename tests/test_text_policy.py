from oblivion.text_policy import OutputSanitizer, sanitize_output


def test_replaces_em_dash_in_plain_prose():
    assert sanitize_output("Buffy is brilliant—obviously.") == "Buffy is brilliant-obviously."


def test_preserves_em_dash_inside_inline_code():
    assert sanitize_output("Use `left—right` in the literal example.") == (
        "Use `left—right` in the literal example."
    )


def test_preserves_em_dash_inside_fenced_code():
    source = "Example:\n```python\nvalue = 'left—right'\n```\nDone—yes."
    expected = "Example:\n```python\nvalue = 'left—right'\n```\nDone-yes."
    assert sanitize_output(source) == expected


def test_streaming_chunks_preserve_code_context():
    sanitizer = OutputSanitizer()
    output = "".join(
        sanitizer.feed(chunk)
        for chunk in ["Prose—", " here.\n```py", "thon\nx = 'a—b'\n", "```\nAgain—."]
    )
    output += sanitizer.finish()
    assert output == "Prose- here.\n```python\nx = 'a—b'\n```\nAgain-."



def test_indented_fenced_code_is_preserved_when_chunks_split_at_indent():
    sanitizer = OutputSanitizer()
    output = "".join(
        sanitizer.feed(chunk)
        for chunk in ["Before—.\n  ", "```py", "thon\nx = 'a—b'\n  ", "```\nAfter—."]
    )
    output += sanitizer.finish()
    assert output == "Before-.\n  ```python\nx = 'a—b'\n  ```\nAfter-."


def test_removes_emoji_and_text_smileys_from_prose():
    result = sanitize_output("That is clever 😊 :) ;) <3")
    assert not any(token in result for token in ("😊", ":)", ";)", "<3"))
    assert "That is clever" in result


def test_preserves_emoji_inside_literal_code():
    assert sanitize_output("Use `value = '😊'` literally.") == "Use `value = '😊'` literally."


def test_streaming_removes_emoji_split_across_chunks():
    sanitizer = OutputSanitizer()
    output = sanitizer.feed("Hello ") + sanitizer.feed("😊") + sanitizer.feed(" there.")
    output += sanitizer.finish()
    assert "😊" not in output
    assert "Hello" in output and "there." in output
