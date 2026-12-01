"""Output rules enforced after local model generation."""

from __future__ import annotations

import re


_FENCE = re.compile(r"^\\s*(`{3,}|~{3,})")


class OutputSanitizer:
    """Replace em dashes in prose while preserving fenced and inline code."""

    def __init__(self) -> None:
        self._pending = ""
        self._fence_char = ""
        self._fence_length = 0
        self._inline_ticks = 0

    def feed(self, chunk: str) -> str:
        self._pending += chunk
        pieces = self._pending.splitlines(keepends=True)
        if pieces and not pieces[-1].endswith(("\\n", "\\r")):
            self._pending = pieces.pop()
        else:
            self._pending = ""
        return "".join(self._process_line(line) for line in pieces)

    def finish(self) -> str:
        tail, self._pending = self._pending, ""
        return self._process_line(tail) if tail else ""

    def _process_line(self, line: str) -> str:
        match = _FENCE.match(line)
        if match:
            marker = match.group(1)
            char, length = marker[0], len(marker)
            if not self._fence_char:
                self._fence_char, self._fence_length = char, length
                self._inline_ticks = 0
                return line
            if char == self._fence_char and length >= self._fence_length:
                self._fence_char, self._fence_length = "", 0
                self._inline_ticks = 0
                return line
        if self._fence_char:
            return line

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
            if char == "\\u2014" and self._inline_ticks == 0:
                output.append("-")
            else:
                output.append(char)
            index += 1
        return "".join(output)


def sanitize_output(text: str) -> str:
    """Sanitize a complete response, retaining em dashes only inside code."""
    sanitizer = OutputSanitizer()
    return sanitizer.feed(text) + sanitizer.finish()
