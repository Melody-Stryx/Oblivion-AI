from __future__ import annotations

import importlib
from pathlib import Path


def main() -> int:
    package = importlib.import_module("qwen_tts")
    package_root = Path(package.__file__).resolve().parent
    patched_files: list[str] = []

    for path in package_root.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        updated = source.replace(
            "from transformers.utils.generic import check_model_inputs",
            "# Removed: Qwen3-TTS calls this Transformers decorator with an incompatible signature.",
        )
        updated = updated.replace(
            "@check_model_inputs()",
            "# Removed: input validation decorator is incompatible with Transformers 4.57.3.",
        )
        if updated != source:
            path.write_text(updated, encoding="utf-8")
            patched_files.append(str(path.relative_to(package_root)))

    if not patched_files:
        raise RuntimeError(
            "The expected Qwen3-TTS check_model_inputs decorator was not found. "
            "The installed Qwen package layout may have changed."
        )

    print("Patched Qwen3-TTS compatibility:", ", ".join(patched_files))
    from qwen_tts import Qwen3TTSModel  # noqa: F401
    print("Qwen3-TTS import check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
