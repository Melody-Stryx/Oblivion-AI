"""Output rules enforced after local model generation."""

from __future__ import annotations

import re


_FENCE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
_EMOJI = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0E\uFE0F\u200D\u20E3\U0001F1E6-\U0001F1FF\U0001F3FB-\U0001F3FF]+")
_EMOTICON = re.compile(r"(?i)(?<!\w)(?:[:;=8xX][-^']?[)(/DPp]|<3)(?!\w)")


class OutputSanitizer:
    """Enforce prose rules while preserving literal code."""

    _INTERNAL_REASONING_HEADINGS = (
        "thinking process:", "internal reasoning:", "chain of thought:",
        "constraint checklist:", "private reasoning:",
    )
    _INTERNAL_NARRATION = re.compile(
        r"^(?:okay,?\s+)?(?:the user|the human|the person) is asking\b|"
        r"^(?:first,? )?i need to (?:remember|be careful|consider)\b|"
        r"^i should(?::|\s+)|^the challenge is\b|"
        r"^let me (?:think|analyze|consider)\b",
        re.IGNORECASE,
    )

    def __init__(self, *, allow_internal_reasoning: bool = False) -> None:
        self._pending = ""
        self._fence_char = ""
        self._fence_length = 0
        self._inline_ticks = 0
        self._line_start = True
        self._allow_internal_reasoning = allow_internal_reasoning
        self._discard_internal_reasoning = False
        self._discard_internal_narration = False

    def feed(self, chunk: str) -> str:
        self._pending += chunk
        output: list[str] = []
        while "\n" in self._pending:
            line, self._pending = self._pending.split("\n", 1)
            output.append(self._process_line(line + "\n", complete=True))

        if self._pending:
            possible_ticks = (
                re.fullmatch(r"[ \t]*(`{1,2}|~{1,2})", self._pending)
                or (self._line_start and re.fullmatch(r"[ \t]+", self._pending))
            )
            possible_closer = (
                self._fence_char
                and self._line_start
                and (match := _FENCE.match(self._pending))
                and match.group(1)[0] == self._fence_char
                and len(match.group(1)) >= self._fence_length
                and not match.group(2).strip()
            )
            probe = self._pending.lstrip().casefold()
            possible_reasoning_prefix = (
                not self._allow_internal_reasoning
                and self._line_start
                and len(probe) <= 64
                and any(heading.startswith(probe) for heading in self._INTERNAL_REASONING_HEADINGS)
            )
            possible_narration_prefix = (
                not self._allow_internal_reasoning
                and self._line_start
                and len(probe) <= 80
                and any(prefix.startswith(probe) for prefix in (
                    "the user is asking", "the human is asking", "the person is asking",
                    "first, i need to", "i need to", "i should", "the challenge is",
                    "let me think", "let me analyze", "let me consider",
                ))
            )
            possible_answer_prefix = (
                not self._allow_internal_reasoning
                and self._discard_internal_reasoning
                and self._line_start
                and len(probe) <= 32
                and any(marker.startswith(probe) for marker in ("final answer:", "answer:", "response:"))
            )
            if not possible_ticks and not possible_closer and not possible_reasoning_prefix and not possible_narration_prefix and not possible_answer_prefix:
                output.append(self._process_line(self._pending, complete=False))
                self._pending = ""
        return "".join(output)

    def finish(self) -> str:
        tail, self._pending = self._pending, ""
        return self._process_line(tail, complete=False) if tail else ""

    def _process_line(self, line: str, *, complete: bool) -> str:
        if not self._allow_internal_reasoning and not self._fence_char:
            if self._discard_internal_narration:
                stripped = line.strip()
                if (
                    not stripped
                    or self._INTERNAL_NARRATION.match(stripped)
                    or re.match(r"^(?:[-*•]|\d+[.)])\s+", stripped)
                    or re.match(r"^(?:however|therefore|so|instead),?\s+i (?:need|should|must)\b", stripped, re.IGNORECASE)
                ):
                    self._line_start = line.endswith("\n") or line.endswith("\r")
                    return ""
                # Do not expose speculative paragraphs after a model begins
                # narrating its prompt interpretation. Resume only at a finding.
                finding = re.match(
                    r"^\s*(?:optimization|optimisation|finding|recommendation)\s*[:：]\s*(.*)$",
                    line, re.IGNORECASE,
                )
                if not finding:
                    self._line_start = line.endswith("\n") or line.endswith("\r")
                    return ""
                self._discard_internal_narration = False
                line = finding.group(1) + ("\n" if line.endswith("\n") else "")
            if self._discard_internal_reasoning:
                answer = re.match(
                    r"^\s*(?:final answer|answer|response)\s*[:：]\s*(.*)$",
                    line, re.IGNORECASE,
                )
                if answer:
                    self._discard_internal_reasoning = False
                    line = answer.group(1) + ("\n" if line.endswith("\n") else "")
                else:
                    stripped = line.strip()
                    # Local models sometimes emit an untagged checklist before
                    # their actual answer. Discard checklist/metadata lines, but
                    # do not require a magic "Final Answer:" delimiter: normal
                    # answer prose resumes as soon as the model starts writing it.
                    checklist_line = (
                        not stripped
                        or bool(re.match(r"^(?:[-*•]|\d+[.)])\s+", stripped))
                        or bool(re.match(
                            r"^(?:input|context|constraint checklist|confidence(?: score)?|"
                            r"determine the intent|analyze the request|checklist)\s*:",
                            stripped, re.IGNORECASE,
                        ))
                        or (len(stripped) <= 100 and stripped.endswith(":"))
                    )
                    if checklist_line:
                        self._line_start = line.endswith("\n") or line.endswith("\r")
                        return ""
                    self._discard_internal_reasoning = False
            else:
                heading_line = line.strip().lstrip("#* ").casefold()
                if any(heading_line.startswith(heading)
                       for heading in self._INTERNAL_REASONING_HEADINGS):
                    self._discard_internal_reasoning = True
                    self._line_start = line.endswith("\n") or line.endswith("\r")
                    return ""
                if self._INTERNAL_NARRATION.match(line.strip()):
                    self._discard_internal_narration = True
                    self._line_start = line.endswith("\n") or line.endswith("\r")
                    return ""

        if self._line_start:
            match = _FENCE.match(line)
            if match:
                marker, suffix = match.group(1), match.group(2)
                char, length = marker[0], len(marker)
                if not self._fence_char:
                    self._fence_char, self._fence_length = char, length
                    self._inline_ticks = 0
                    self._line_start = line.endswith("\n") or line.endswith("\r")
                    return line
                if (
                    char == self._fence_char
                    and length >= self._fence_length
                    and not suffix.strip()
                ):
                    self._fence_char, self._fence_length = "", 0
                    self._inline_ticks = 0
                    self._line_start = line.endswith("\n") or line.endswith("\r")
                    return line

        if self._fence_char:
            result = line
        else:
            output: list[str] = []
            index = 0
            while index < len(line):
                char = line[index]
                if char == "`":
                    end = index
                    while end < len(line) and line[end] == "`":
                        end += 1
                    run = end - index
                    if self._inline_ticks == 0:
                        self._inline_ticks = run
                    elif self._inline_ticks == run:
                        self._inline_ticks = 0
                    output.append(line[index:end])
                    index = end
                    continue
                if self._inline_ticks == 0:
                    emoji = _EMOJI.match(line, index)
                    if emoji:
                        index = emoji.end()
                        continue
                    emoticon = _EMOTICON.match(line, index)
                    if emoticon:
                        index = emoticon.end()
                        continue
                output.append("-" if char == "\u2014" and self._inline_ticks == 0 else char)
                index += 1
            result = "".join(output)

        self._line_start = line.endswith("\n") or line.endswith("\r")
        return result


def sanitize_output(text: str) -> str:
    """Sanitize a complete response, retaining em dashes only inside code."""
    sanitizer = OutputSanitizer()
    return sanitizer.feed(text) + sanitizer.finish()
