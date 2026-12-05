from __future__ import annotations

"""Validate the installed Qwen3-TTS package without modifying vendor code."""

import importlib


def main() -> int:
    importlib.import_module("qwen_tts")
    from qwen_tts import Qwen3TTSModel  # noqa: F401

    print("Qwen3-TTS import check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
