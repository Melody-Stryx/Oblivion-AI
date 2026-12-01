"""Output rules enforced after local model generation."""

from __future__ import annotations

import re


_FENCE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")


class OutputSanitizer:
    """Replace em dashes in prose while preserving fenced and inline code."""

    def __init__(self) -> None:
        self._pending = ""
        self._fence_char = ""
        self._fence_length = 0
        self._inline_ticks = 0
        self._line_start = True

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
            if not possible_ticks and not possible_closer:
                output.append(self._process_line(self._pending, complete=False))
                self._pending = ""
        return "".join(output)

    def finish(self) -> str:
        tail, self._pending = self._pending, ""
        return self._process_line(tail, complete=False) if tail else ""

    def _process_line(self, line: str, *, complete: bool) -> str:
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
                output.append("-" if char == "\u2014" and self._inline_ticks == 0 else char)
                index += 1
            result = "".join(output)

        self._line_start = line.endswith("\n") or line.endswith("\r")
        return result


def sanitize_output(text: str) -> str:
    """Sanitize a complete response, retaining em dashes only inside code."""
    sanitizer = OutputSanitizer()
    return sanitizer.feed(text) + sanitizer.finish()
