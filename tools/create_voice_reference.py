"""Create Oblivion's voice reference with the Qwen3 VoiceDesign model.

The native Qwen3 Base speech server clones a speaker embedding from a local
reference WAV.  That file is user-local data and is not committed to the
repository, so a fresh install must generate it once.  This tool does that
with the VoiceDesign model and the voice description in ``oblivion.speech``.
It is run as a subprocess so the VoiceDesign model is unloaded before the
native Base speech model starts.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REFERENCE_TEXT = (
    "Hello, I'm Oblivion. I speak calmly and clearly, with natural pauses "
    "and a little warmth. I can be direct when it matters, curious when "
    "something is interesting, and quiet when quiet is what the moment needs."
)


def default_output() -> Path:
    data_root = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Oblivion"
    return data_root / "voice-benchmark" / "qwen3_tts_sample.wav"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate Oblivion's VoiceDesign voice reference WAV."
    )
    parser.add_argument("--output", type=Path, default=default_output())
    parser.add_argument("--text", default=REFERENCE_TEXT)
    parser.add_argument(
        "--force", action="store_true",
        help="Regenerate even if the reference already exists.",
    )
    args = parser.parse_args()

    output = args.output.expanduser()
    if output.is_file() and output.stat().st_size > 1000 and not args.force:
        print(f"Voice reference already exists: {output}")
        return 0

    from oblivion.speech import SpeechEngine

    audio = SpeechEngine().synthesize(args.text)
    if len(audio) <= 1000 or not audio.startswith(b"RIFF"):
        raise RuntimeError("VoiceDesign did not return a valid WAV reference.")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_bytes(audio)
    temporary.replace(output)
    print(f"Voice reference created: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
