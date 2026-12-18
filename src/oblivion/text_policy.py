"""Output rules enforced after local model generation."""

from __future__ import annotations

import re


_FENCE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")

class OutputSanitizer:
    """Suppress leaked internal narration while preserving the model output."""

    _INTERNAL_REASONING_HEADINGS = (
        "thinking process:", "internal reasoning:", "chain of thought:",
        "constraint checklist:", "private reasoning:",
        "analyze the input:", "analyse the input:",
        "analyze the request:", "analyse the request:",
        "determine the state:", "check constraints",
        "drafting the response:", "refining the persona:",
        "final polish:", "potential pitfalls:", "critique:",
    )
    # Untagged reasoning "walls": a sequence of planning sections with prose
    # under each heading, instead of a <think> block or a short checklist.
    # Headings must stand alone (optional numbering/Markdown/colon) so a
    # legitimate answer that merely starts with e.g. "Critique: ..." followed
    # by real content on the same line is not swallowed wholesale; the
    # analyze/determine/check family may carry a short suffix.
    _REASONING_SECTION_HEADING = re.compile(
        r"^(?:"
        r"analy[sz]e the (?:input|request|prompt|message|conversation|user(?:'s)? (?:input|request|message))"
        r"|analysis of the (?:input|request|prompt|message)"
        r"|determine (?:the )?(?:state|persona(?:'s)? state|intent|goal|tone|context|approach)"
        r"|check (?:the )?constraints(?:\s*(?:&|and)\s*guidelines)?"
        r"|constraints?(?:\s*(?:&|and)\s*guidelines)? checklist|constraint checklist"
        r"|instruction check|guidelines? check"
        r"|drafting (?:the )?(?:response|reply|answer)|draft (?:response|reply|answer)"
        r"|refining (?:the )?(?:persona|response|reply|answer|tone)"
        r"|revising (?:the )?(?:response|reply|answer|draft)"
        r"|final polish|polishing (?:the )?(?:response|reply|answer)"
        r"|critique|potential pitfalls|pitfalls"
        r"|response planning|planning (?:the )?(?:response|reply|answer)"
        r"|structuring (?:the )?(?:response|reply|answer)"
        r"|thinking process|thought process|reasoning process"
        r"|internal reasoning|private reasoning|chain of thought"
        r")\s*[:：]?\s*$",
        re.IGNORECASE,
    )
    # Metadata labels that appear as section content inside a reasoning wall.
    _REASONING_METADATA = re.compile(
        r"^(?:user says|user|input|context|relationship|tone|goal|identity|"
        r"address|continuity|safety|honesty|social fluency|no disclaimers|"
        r"persona|constraints?|guidelines?|confidence(?: score)?|checklist|"
        r"draft|revised(?: draft)?|critique|note|observation|intent|state)"
        r"\s*[:：]",
        re.IGNORECASE,
    )
    # Labelled findings are how a model legitimately exits a planning wall
    # without a "Final Answer:" marker; keep the label, resume output.
    _FINDING_MARKER = re.compile(
        r"^\s*(?:optimization|optimisation|recommendation|result|finding|"
        r"conclusion|verdict)\s*[:：]\s*\S",
        re.IGNORECASE,
    )
    _INTERNAL_NARRATION = re.compile(
        r"^(?:okay,?\s+)?(?:the user|the human|the person) is asking\b|"
        r"^(?:first,? )?i need to (?:remember|recall|be careful|consider)\b|"
        r"^i should(?::|\s+)|^the challenge is\b|"
        r"^let me (?:think|analyze|consider|start|structure)\b|"
        r"^(?:one common issue|another angle|wait,? the user|maybe|the user might|so i have to)\b",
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
        # True once a reasoning wall (planning sections with prose/metadata
        # content) is established. In wall mode, prose no longer resumes
        # output by itself; only an explicit answer/finding marker does.
        self._reasoning_section_wall = False
        # Observability for early abort: callers can stop generation once a
        # wall is established and enough text has been discarded with no
        # visible answer, instead of letting it run to the token limit.
        self._wall_detected = False
        self._discarded_characters = 0

    @property
    def wall_detected(self) -> bool:
        """True once a reasoning wall has been established at any point."""
        return self._wall_detected or self._reasoning_section_wall

    @property
    def discarded_characters(self) -> int:
        """Characters suppressed as internal reasoning/narration so far."""
        return self._discarded_characters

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
                and any(
                    heading.startswith(probe.lstrip("#*_0123456789.) "))
                    for heading in self._INTERNAL_REASONING_HEADINGS
                )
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
            # While discarding reasoning, never emit a partial line: a
            # fragment like "U" (of "User says:") is not yet recognisable
            # metadata and would falsely resume output. Hold it until the
            # line completes, unless it already is an answer marker.
            discarding = (
                self._discard_internal_reasoning
                or self._discard_internal_narration
            )
            possible_finding_prefix = (
                discarding
                and self._line_start
                and len(probe) <= 32
                and any(marker.startswith(probe) for marker in (
                    "optimization:", "optimisation:", "recommendation:",
                    "result:", "finding:", "conclusion:", "verdict:",
                ))
            )
            answer_marker_started = bool(re.match(
                r"(?:final answer|answer|response)\s*[:：]", probe,
            )) or bool(self._FINDING_MARKER.match(self._pending))
            hold_partial = discarding and not answer_marker_started
            if not hold_partial and not possible_finding_prefix and not possible_ticks and not possible_closer and not possible_reasoning_prefix and not possible_narration_prefix and not possible_answer_prefix:
                output.append(self._process_line(self._pending, complete=False))
                self._pending = ""
        return "".join(output)

    def finish(self) -> str:
        tail, self._pending = self._pending, ""
        return self._process_line(tail, complete=False) if tail else ""

    @classmethod
    def _section_heading(cls, stripped: str) -> bool:
        """True for a standalone reasoning-wall section heading line."""
        heading_line = re.sub(r"^\s*\d+[.)]\s*", "", stripped)
        heading_line = heading_line.lstrip("#*_ ").rstrip("*_ ").strip()
        return bool(cls._REASONING_SECTION_HEADING.match(heading_line))

    def _process_line(self, line: str, *, complete: bool) -> str:
        result = self._process_line_inner(line, complete=complete)
        if len(result) < len(line):
            self._discarded_characters += len(line) - len(result)
        if self._reasoning_section_wall:
            self._wall_detected = True
        return result

    def _process_line_inner(self, line: str, *, complete: bool) -> str:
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
                # Discard recognisable internal monologue line by line. Once it
                # ends, allow the actual answer to resume without a magic heading.
                self._discard_internal_narration = False
            if self._discard_internal_reasoning:
                answer = re.match(
                    r"^\s*(?:final answer|answer|response)\s*[:：]\s*(.*)$",
                    line, re.IGNORECASE,
                )
                if answer:
                    self._discard_internal_reasoning = False
                    self._reasoning_section_wall = False
                    line = answer.group(1) + ("\n" if line.endswith("\n") else "")
                elif self._FINDING_MARKER.match(line):
                    self._discard_internal_reasoning = False
                    self._reasoning_section_wall = False
                else:
                    stripped = line.strip()
                    heading = self._section_heading(stripped)
                    numbered = bool(re.match(r"^\d+[.)]\s+", stripped))
                    # A further planning-section heading, or unnumbered
                    # metadata content under a heading, establishes a
                    # reasoning wall: section prose after this point is
                    # planning, not the answer, however fluent it reads.
                    if heading:
                        self._reasoning_section_wall = True
                        self._line_start = line.endswith("\n") or line.endswith("\r")
                        return ""
                    if not numbered and self._REASONING_METADATA.match(
                        re.sub(r"^[-*•]\s+", "", stripped)
                    ):
                        self._reasoning_section_wall = True
                        self._line_start = line.endswith("\n") or line.endswith("\r")
                        return ""
                    if self._reasoning_section_wall:
                        self._line_start = line.endswith("\n") or line.endswith("\r")
                        return ""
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
                heading_line = line.strip()
                # Models often expose private planning as a numbered Markdown
                # outline instead of labelling it "Thinking Process". Normalise
                # list numbering and Markdown emphasis before checking headings.
                internal_heading = self._section_heading(heading_line)
                if internal_heading:
                    self._discard_internal_reasoning = True
                    self._reasoning_section_wall = False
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

        # Outside fenced code, preserve the complete line verbatim. The
        # previous character loop accidentally appended only backticks,
        # silently deleting ordinary prose, punctuation and visible thoughts.
        result = line

        self._line_start = line.endswith("\n") or line.endswith("\r")
        return result


def sanitize_output(text: str) -> str:
    """Remove leaked internal narration without imposing stylistic restrictions."""
    sanitizer = OutputSanitizer()
    return sanitizer.feed(text) + sanitizer.finish()
