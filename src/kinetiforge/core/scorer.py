"""Scorer protocol and physics-derived ScoreResult."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from kinetiforge.core.safety import SafetyReport, SafetyViolation
from kinetiforge.core.scenario import Scenario
from kinetiforge.core.types import PhysicsState


@dataclass(frozen=True)
class ScoreResult:
    """Physics-only evaluation of an episode, distinct from reward and episode return."""

    success: bool
    score: float
    metrics: dict[str, float] = field(default_factory=dict)
    safety: SafetyReport | None = None
    failure_mode: str | None = None


@runtime_checkable
class Scorer(Protocol):
    """Protocol for environment-specific physics-only trajectory evaluation."""

    def reset(self, scenario: Scenario, initial_state: PhysicsState) -> None: ...

    def observe_step(
        self,
        step_idx: int,
        state: PhysicsState,
        action: NDArray[np.float64],
        safety_events: list[SafetyViolation],
    ) -> None: ...

    def finalize(self, final_state: PhysicsState, safety_report: SafetyReport) -> ScoreResult: ...
