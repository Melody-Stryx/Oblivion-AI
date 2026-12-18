"""Persistent, user-local application settings."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path


def data_directory() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    root = Path(base) if base else Path.home() / ".local" / "share"
    path = root / "Oblivion"
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass(slots=True)
class Settings:
    model_path: str = ""
    fallback_model_path: str = ""
    mmproj_path: str = ""
    context_size: int = 8192
    max_tokens: int = 1024
    temperature: float = 0.7
    show_thinking: bool = False
    threads: int = max(2, min(8, (os.cpu_count() or 4) - 2))
    username: str = "Melody"
    observation_interval_seconds: int = 4
    game_observation_interval_seconds: int = 8
    observation_auto_accept_threshold: float = 0.70
    disabled_mods: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        target = path or data_directory() / "settings.json"
        if not target.exists():
            return cls()
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            return cls(
                model_path=str(raw.get("model_path", "")),
                fallback_model_path=str(raw.get("fallback_model_path", "")),
                mmproj_path=str(raw.get("mmproj_path", "")),
                context_size=_bounded_int(raw.get("context_size"), 8192, 2048, 32768),
                max_tokens=_bounded_int(raw.get("max_tokens"), 1024, 64, 8192),
                temperature=_bounded_float(raw.get("temperature"), 0.7, 0.0, 2.0),
                # Legacy "thinking_enabled" key is ignored: Oblivion
                # always thinks; show_thinking only controls visibility.
                show_thinking=bool(raw.get("show_thinking", False)),
                threads=_bounded_int(raw.get("threads"), cls().threads, 1, 64),
                username=("Melody" if str(raw.get("username", "Melody")).strip().casefold() in {"", "you"} else str(raw.get("username")).strip()),
                observation_interval_seconds=_bounded_int(raw.get("observation_interval_seconds"), 4, 1, 300),
                game_observation_interval_seconds=_bounded_int(raw.get("game_observation_interval_seconds"), 8, 1, 300),
                observation_auto_accept_threshold=_bounded_float(raw.get("observation_auto_accept_threshold"), 0.70, 0.0, 1.0),
                disabled_mods=_normalise_mod_paths(raw.get("disabled_mods", [])),
            )
        except (OSError, ValueError, TypeError):
            return cls()

    def save(self, path: Path | None = None) -> None:
        target = path or data_directory() / "settings.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        temporary.replace(target)


def _normalise_mod_paths(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    paths = set()
    for item in value:
        if isinstance(item, str):
            path = item.strip().replace("\\", "/").strip("/")
            if path and ".." not in path.split("/"):
                paths.add(path)
    return sorted(paths)


def _bounded_int(value: object, default: int, low: int, high: int) -> int:
    try:
        return max(low, min(high, int(value)))
    except (TypeError, ValueError, OverflowError):
        return default


def _bounded_float(value: object, default: float, low: float, high: float) -> float:
    try:
        number = float(value)
        if not (number == number and abs(number) != float("inf")):
            return default
        return max(low, min(high, number))
    except (TypeError, ValueError, OverflowError):
        return default
