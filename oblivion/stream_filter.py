"""Incremental filtering of hidden reasoning from streamed replies."""

from __future__ import annotations

import re


class VisibleStreamFilter:
    """Incrementally remove hidden reasoning markup without exposing partial tags."""

    OPEN_TAGS = ("think", "analysis", "reasoning")

    def __init__(self):
        self.buffer = ""
        self.hidden = None
        self.leading = ""
        self.started = False
        self.suppressed = False

    def _release_prefix(self, text: str, final: bool = False) -> str:
        if self.suppressed:
            return ""
        if self.started:
            return text
        self.leading += text
        if re.match(
            r"^\s*(?:thinking process|chain of thought|analysis|reasoning)\s*:",
            self.leading,
            re.IGNORECASE,
        ):
            self.suppressed = True
            self.leading = ""
            return ""
        if ":" in self.leading or len(self.leading) > 24 or final:
            self.started = True
            result, self.leading = self.leading, ""
            return result
        return ""

    def feed(self, value: str) -> str:
        self.buffer += value
        visible = []
        while self.buffer:
            lowered = self.buffer.lower()
            if self.hidden:
                closing = f"</{self.hidden}>"
                position = lowered.find(closing)
                if position < 0:
                    keep = len(closing) - 1
                    if len(self.buffer) > keep:
                        self.buffer = self.buffer[-keep:] if keep else ""
                    break
                self.buffer = self.buffer[position + len(closing):]
                self.hidden = None
                continue
            openings = [
                (lowered.find(f"<{tag}>"), tag)
                for tag in self.OPEN_TAGS
                if lowered.find(f"<{tag}>") >= 0
            ]
            if openings:
                position, tag = min(openings, key=lambda item: item[0])
                visible.append(self.buffer[:position])
                self.buffer = self.buffer[position + len(tag) + 2:]
                self.hidden = tag
                continue
            orphan_closings = [
                (lowered.find(f"</{tag}>"), tag)
                for tag in self.OPEN_TAGS
                if lowered.find(f"</{tag}>") >= 0
            ]
            if orphan_closings:
                position, tag = min(orphan_closings, key=lambda item: item[0])
                if tag == "think" and not self.started:
                    visible.clear()
                    self.leading = ""
                    self.started = True
                else:
                    visible.append(self.buffer[:position])
                self.buffer = self.buffer[position + len(tag) + 3:]
                continue
            keep = max(len(f"<{tag}>") for tag in self.OPEN_TAGS) - 1
            if len(self.buffer) > keep:
                visible.append(self.buffer[:-keep])
                self.buffer = self.buffer[-keep:]
            break
        return self._release_prefix("".join(visible))

    def finish(self) -> str:
        trailing = "" if self.hidden else self.buffer
        self.buffer = ""
        return self._release_prefix(trailing, final=True)
