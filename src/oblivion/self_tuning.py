from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Mapping


@dataclass(frozen=True)
class TuningSpec:
    minimum: float
    maximum: float
    step: float
    baseline: float


@dataclass(frozen=True)
class TuningChange:
    key: str
    previous: float
    current: float
    reason: str
    evidence: str


@dataclass
class PendingTrial:
    key: str
    previous: float
    candidate: float
    baseline_score: float
    samples: int = 0
    score_total: float = 0.0


class SelfTuner:
    """Bounded, reversible runtime tuning. It cannot modify code or protected data."""

    SPECS: dict[str, TuningSpec] = {
        "normal_interval": TuningSpec(1.0, 30.0, 0.5, 2.5),
        "game_interval": TuningSpec(1.0, 15.0, 0.5, 2.5),
        "analysis_cooldown": TuningSpec(1.0, 30.0, 0.5, 2.5),
        "retrieval_knowledge_limit": TuningSpec(4.0, 30.0, 1.0, 12.0),
        "retrieval_belief_limit": TuningSpec(4.0, 40.0, 1.0, 20.0),
        "reasoning_tokens": TuningSpec(128.0, 2048.0, 64.0, 512.0),
        "screen_keyframes": TuningSpec(2.0, 10.0, 1.0, 6.0),
    }

    PROTECTED_PREFIXES = (
        "identity_", "memory_", "user_", "privacy_", "permission_", "security_",
    )

    def __init__(self, memory) -> None:
        self.memory = memory
        self.pending: PendingTrial | None = None

    @staticmethod
    def _number(value: object) -> float:
        number = float(value)
        if not isfinite(number):
            raise ValueError("Tuning values must be finite numbers.")
        return number

    def current(self, key: str) -> float:
        if key not in self.SPECS:
            raise KeyError(f"Runtime setting is not self-tunable: {key}")
        spec = self.SPECS[key]
        if self.pending is not None and self.pending.key == key:
            return self.pending.candidate
        try:
            stored = self.memory.get_setting(f"self_tune_{key}", str(spec.baseline))
            value = self._number(stored)
        except (TypeError, ValueError):
            value = spec.baseline
        return min(spec.maximum, max(spec.minimum, value))

    def settings(self) -> dict[str, float]:
        return {key: self.current(key) for key in self.SPECS}

    def propose(self, key: str, value: object, reason: str, evidence: str,
                baseline_score: float) -> TuningChange:
        if self.pending is not None:
            raise RuntimeError("A tuning trial is already running.")
        if key not in self.SPECS or key.startswith(self.PROTECTED_PREFIXES):
            raise ValueError("That setting is not available for self-modification.")
        if not reason.strip() or not evidence.strip():
            raise ValueError("A reason and measurable evidence are required.")
        score = self._number(baseline_score)
        spec = self.SPECS[key]
        candidate = self._number(value)
        if candidate < spec.minimum or candidate > spec.maximum:
            raise ValueError(f"{key} must remain between {spec.minimum:g} and {spec.maximum:g}.")
        previous = self.current(key)
        if candidate == previous:
            raise ValueError("The proposed setting already has that value.")
        if abs(candidate - previous) > spec.step * 4:
            raise ValueError("Change is too large for one experiment; use a smaller step.")
        self.pending = PendingTrial(key, previous, candidate, score)
        self.memory.set_setting(f"self_tune_trial_{key}", candidate)
        return TuningChange(key, previous, candidate, reason.strip()[:500], evidence.strip()[:1500])

    def record_trial_sample(self, score: object) -> bool | None:
        """Return True when promoted, False when rolled back, None while collecting samples."""
        if self.pending is None:
            return None
        sample = self._number(score)
        trial = self.pending
        trial.samples += 1
        trial.score_total += sample
        if trial.samples < 5:
            return None
        average = trial.score_total / trial.samples
        improved = average > trial.baseline_score * 1.02
        if improved:
            self.memory.set_setting(f"self_tune_{trial.key}", trial.candidate)
        self.memory.set_setting(f"self_tune_trial_{trial.key}", "")
        self.pending = None
        return improved

    def rollback(self) -> TuningChange | None:
        if self.pending is None:
            return None
        trial = self.pending
        self.memory.set_setting(f"self_tune_trial_{trial.key}", "")
        self.pending = None
        return TuningChange(
            trial.key, trial.candidate, trial.previous,
            "Trial cancelled or did not demonstrate improvement.",
            "Previous stable value restored.",
        )

    def reset(self, key: str) -> float:
        if key not in self.SPECS:
            raise KeyError(f"Runtime setting is not self-tunable: {key}")
        if self.pending and self.pending.key == key:
            self.rollback()
        value = self.SPECS[key].baseline
        self.memory.set_setting(f"self_tune_{key}", value)
        return value

