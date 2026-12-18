"""Output rules enforced after local model generation."""

from __future__ import annotations

import re


_FENCE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")

class OutputSanitizer:
    """Suppress analysis walls/narration while preserving the model output.

    With show_thinking, Oblivion's lifelike thoughts (italic blockquote
    lines) pass through as visible inner voice, but analysis-wall
    headings and third-person planning narration are still stripped:
    showing her thinking must not mean showing a checklist.
    """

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
    # Narration at the start of a line. Third-person "the user is ..."
    # only counts for speech acts directed at the model (asking/greeting/
    # saying/... me, or with a quote), so a genuine explanation such as
    # "The user is authenticated by checking the session token" in a code
    # answer is preserved.
    _INTERNAL_NARRATION = re.compile(
        r"^(?:okay,?\s+)?(?:the user|the human|the person) is "
        r"(?:asking|greeting|saying|telling|requesting|talking|speaking|"
        r"chatting|responding|wondering|testing|checking in)\b"
        r"(?:[^.!?]*\b(?:me|us)\b|[^.!?]*[\u201c\"'])|"
        r"^(?:okay,?\s+)?(?:the user|the human|the person) is asking\b|"
        r"^(?:okay,?\s+)?(?:the user|the human|the person) "
        r"(?:says|said|wrote|asked|is saying|is greeting)\b|"
        r"^(?:first,? )?i need to (?:remember|recall|be careful|consider|"
        r"stay|maintain|respond|acknowledge|answer|reply|greet|keep|avoid|"
        r"make sure|ensure|be|sound|come across)\b|"
        r"^i should(?::|\s+)|^the challenge is\b|"
        r"^i (?:must|will) (?:respond|acknowledge|stay|maintain|answer|"
        r"reply|greet)\b|"
        r"^let me (?:think|analyze|analyse|consider|start|structure|respond|"
        r"answer|reply|greet|acknowledge|draft|plan)\b|"
        r"^(?:one common issue|another angle|wait,? the user|maybe|the user might|so i have to)\b",
        re.IGNORECASE,
    )
    # Planning/meta signals anywhere in a line: first-person response
    # planning, persona maintenance, or third-person user plus planning.
    # These require a planning context, so merely mentioning "the user"
    # in an explanatory/code answer does not trigger suppression.
    _NARRATION_META = re.compile(
        r"\b(?:stay|staying|remain|remaining) in character\b|"
        r"\bmaintain(?:ing)? my (?:identity|persona|perspective|character)\b|"
        r"\bin character as\b[^.!?]*\b(?:identity|persona|perspective)\b|"
        r"\b(?:i should|i need to|i must|let me)\b[^.!?]{0,100}"
        r"\b(?:respond|reply|answer|acknowledge|greet|stay|maintain|keep|"
        r"avoid|be warm|sound natural|offer something conversational)\b|"
        r"\bthe (?:user|human|person)\b[^.!?]{0,160}"
        r"\bi (?:should|need to|must|will)\b|"
        r"\brespond directly and naturally\b|"
        r"\bwithout being performative\b",
        re.IGNORECASE,
    )

    def __init__(self, *, show_thinking: bool = False) -> None:
        self._pending = ""
        self._fence_char = ""
        self._fence_length = 0
        self._inline_ticks = 0
        self._line_start = True
        self._show_thinking = show_thinking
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
        self._narration_discard_lines = 0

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
                self._line_start
                and len(probe) <= 64
                and any(
                    heading.startswith(probe.lstrip("#*_0123456789.) "))
                    for heading in self._INTERNAL_REASONING_HEADINGS
                )
            )
            possible_narration_prefix = (
                self._line_start
                and len(probe) <= 80
                and any(prefix.startswith(probe) for prefix in (
                    "the user is asking", "the human is asking", "the person is asking",
                    "the user is greeting", "the user is saying",
                    "the user is telling", "the user says", "the user said",
                    "first, i need to", "i need to", "i should", "the challenge is",
                    "let me think", "let me analyze", "let me consider",
                    "let me respond", "let me answer", "let me reply",
                ))
            )
            # A partial line that already reads as narration, or starts
            # with an ambiguous narration opener, must not emit before
            # the line completes: token-sized chunks would otherwise leak
            # the first sentences before classification is possible.
            narration_partial = (
                self._line_start
                and (
                    self._is_internal_narration(self._pending.strip())
                    or bool(re.match(
                        r"(?:the (?:user|human|person)\b|i should\b|"
                        r"i need to\b|let me\b)",
                        probe,
                    ))
                )
            )
            possible_answer_prefix = (
                self._discard_internal_reasoning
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
            hold_partial = (discarding or narration_partial) and not answer_marker_started
            if hold_partial and len(self._pending) >= 240:
                # Long held segment: classify/discard it now so discarded
                # counts (and therefore wall early-abort) advance even
                # when the model emits one huge line with no newline.
                if discarding or self._is_internal_narration(self._pending.strip()):
                    self._discard_internal_narration = (
                        self._discard_internal_narration or narration_partial
                    )
                    self._narration_discard_lines += 1
                    self._discarded_characters += len(self._pending)
                    if self._narration_discard_lines >= 2 or self._discarded_characters >= 300:
                        self._wall_detected = True
                    self._pending = ""
                    self._line_start = False
                    hold_partial = False
            if self._pending and not hold_partial and not possible_finding_prefix and not possible_ticks and not possible_closer and not possible_reasoning_prefix and not possible_narration_prefix and not possible_answer_prefix:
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

    @classmethod
    def _is_internal_narration(cls, stripped: str) -> bool:
        if not stripped:
            return False
        return bool(
            cls._INTERNAL_NARRATION.match(stripped)
            or cls._NARRATION_META.search(stripped)
        )

    @classmethod
    def _is_narration_continuation(cls, stripped: str) -> bool:
        """Planning/fragment lines that stay discarded once narration began."""
        if not stripped:
            return True
        if cls._is_internal_narration(stripped):
            return True
        if re.match(r"^(?:[-*\u2022]|\d+[.)])\s+", stripped):
            return True
        if re.match(r"^let me\b", stripped, re.IGNORECASE):
            return True
        if re.match(
            r"^(?:however|therefore|so|instead|wait|actually|now|then),?\s+"
            r"i (?:need|should|must|will)\b",
            stripped, re.IGNORECASE,
        ):
            return True
        # First-person planning at any sentence boundary in the line.
        if re.search(
            r"(?:^|[.!?]\s+)i (?:should|need to|must)\b[^.!?]{0,100}"
            r"\b(?:respond|reply|answer|acknowledge|greet|stay|maintain|"
            r"keep|avoid|remember|recall|consider|check|inspect)\b",
            stripped, re.IGNORECASE,
        ):
            return True
        # Truncated fragments (streaming artifacts) that still carry
        # narration signals, e.g. "te the time difference - ... the
        # user says ... I should acknowledge this naturally."
        if stripped[0].islower() and re.search(
            r"\b(?:the user|i should|i need to|let me|respond|acknowledge|"
            r"in character|persona)\b",
            stripped, re.IGNORECASE,
        ):
            return True
        return False

    def _process_line(self, line: str, *, complete: bool) -> str:
        result = self._process_line_inner(line, complete=complete)
        if len(result) < len(line):
            self._discarded_characters += len(line) - len(result)
        if self._reasoning_section_wall:
            self._wall_detected = True
        # Narration-only monologue is a wall too: latch once it is
        # substantial so wall_retry early-abort fires instead of the
        # narration being shown or running to the generation limit.
        if self._discard_internal_narration and (
            self._narration_discard_lines >= 2
            or self._discarded_characters >= 300
        ):
            self._wall_detected = True
        return result

    def _process_line_inner(self, line: str, *, complete: bool) -> str:
        if not self._fence_char:
            if self._show_thinking:
                stripped = line.strip()
                if stripped.startswith(">"):
                    # Visible thought (italic blockquote). It resumes
                    # output after any discarded wall, unless the thought
                    # itself is a wall heading or planning narration.
                    inner = stripped.lstrip(">").strip().strip("*").strip()
                    if inner and (
                        self._section_heading(inner)
                        or self._is_internal_narration(inner)
                    ):
                        self._line_start = line.endswith("\n") or line.endswith("\r")
                        return ""
                    self._discard_internal_reasoning = False
                    self._discard_internal_narration = False
                    self._reasoning_section_wall = False
                    self._line_start = line.endswith("\n") or line.endswith("\r")
                    return line
            if self._discard_internal_narration:
                stripped = line.strip()
                # Explicit answer/finding markers resume output; planning
                # and fragment lines stay discarded. A clearly direct
                # answer line (greeting, declarative finding, plain prose
                # with no planning signals) also resumes.
                answer = re.match(
                    r"^\s*(?:final answer|answer|response)\s*[:：]\s*(.*)$",
                    line, re.IGNORECASE,
                )
                if answer:
                    self._discard_internal_narration = False
                    line = answer.group(1) + ("\n" if line.endswith("\n") else "")
                elif self._FINDING_MARKER.match(line):
                    self._discard_internal_narration = False
                elif self._is_narration_continuation(stripped):
                    self._narration_discard_lines += 1
                    self._line_start = line.endswith("\n") or line.endswith("\r")
                    return ""
                else:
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
                    if self._is_internal_narration(stripped):
                        # Planning narration under a heading is wall
                        # content, not the answer resuming.
                        self._narration_discard_lines += 1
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
                if self._is_internal_narration(line.strip()):
                    self._discard_internal_narration = True
                    self._narration_discard_lines += 1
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
