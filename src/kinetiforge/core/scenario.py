"""Scenario specification, split ranges, and deterministic scenario generation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from kinetiforge.core.types import Difficulty, Split

# Disjoint seed offset namespaces so identical raw seed ints across splits never collide.
SPLIT_SEED_OFFSETS: dict[Split, int] = {
    Split.TRAIN: 0,
    Split.VAL: 100_000_000,
    Split.TEST: 200_000_000,
    Split.OOD: 300_000_000,
}


def make_isolated_rng(env_id: str, split: Split, difficulty: Difficulty, seed: int) -> np.random.Generator:
    """Create an isolated PCG64 generator keyed strictly on (env_id, split, difficulty, seed)."""
    if difficulty not in (1, 2, 3, 4, 5):
        raise ValueError(f"difficulty must be 1..5, got {difficulty}")
    payload = f"{env_id}:{split.value}:{difficulty}:{int(seed)}".encode()
    digest = hashlib.sha256(payload).digest()
    seed_int = int.from_bytes(digest[:16], "little")
    return np.random.Generator(np.random.PCG64(seed_int))


@dataclass(frozen=True)
class RandomizationSpec:
    """Split- and difficulty-scoped parameter distribution bounds."""

    split: Split
    difficulty: Difficulty
    mass_scale_range: tuple[float, float]
    friction_range: tuple[float, float]
    goal_scale_range: tuple[float, float]
    noise_std_range: tuple[float, float]
    disturbance_scale: float
    n_distractors: int


@dataclass(frozen=True)
class Scenario:
    """Immutable, hashable specification of one episode's initial conditions and physics."""

    env_id: str
    split: Split
    difficulty: Difficulty
    seed: int
    physics_params: dict[str, float] = field(default_factory=dict)
    initial_state: dict[str, Any] = field(default_factory=dict)
    goal_spec: dict[str, Any] = field(default_factory=dict)
    noise_spec: dict[str, float] = field(default_factory=dict)
    xml_overrides: dict[str, Any] = field(default_factory=dict)
    param_hash: str = ""

    def __post_init__(self) -> None:
        if not self.param_hash:
            canonical = json.dumps(
                {
                    "env_id": self.env_id,
                    "split": self.split.value,
                    "difficulty": self.difficulty,
                    "seed": self.seed,
                    "physics_params": self.physics_params,
                    "initial_state": self.initial_state,
                    "goal_spec": self.goal_spec,
                    "noise_spec": self.noise_spec,
                    "xml_overrides": self.xml_overrides,
                },
                sort_keys=True,
                default=lambda x: x.tolist() if isinstance(x, np.ndarray) else str(x),
            )
            object.__setattr__(self, "param_hash", hashlib.sha256(canonical.encode()).hexdigest())


@runtime_checkable
class ScenarioGenerator(Protocol):
    """Protocol for deterministic per-environment scenario generators."""

    def get_spec(self, split: Split, difficulty: Difficulty) -> RandomizationSpec: ...

    def generate(self, seed: int, difficulty: Difficulty, split: Split = Split.TRAIN) -> Scenario: ...


def build_standard_split_spec(split: Split, difficulty: Difficulty) -> RandomizationSpec:
    """Return split-separated bounds where OOD lies strictly outside TRAIN/VAL/TEST ranges."""
    if difficulty not in (1, 2, 3, 4, 5):
        raise ValueError(f"difficulty must be 1..5, got {difficulty}")

    d = difficulty
    # Train / Val / Test share in-distribution physical bounds (Val/Test use disjoint seed spaces
    # and slightly narrower or shifted sub-bands for generalization verification);
    # OOD uses strictly out-of-distribution mass, friction, noise, and disturbance scales.
    if split == Split.OOD:
        return RandomizationSpec(
            split=split,
            difficulty=difficulty,
            mass_scale_range=(1.45 + 0.08 * (d - 1), 1.85 + 0.10 * (d - 1)),
            friction_range=(0.15, 0.32),  # significantly lower friction than train/val/test
            goal_scale_range=(1.05, 1.35),
            noise_std_range=(0.015 + 0.004 * (d - 1), 0.025 + 0.005 * (d - 1)),
            disturbance_scale=1.35 + 0.25 * (d - 1),
            n_distractors=min(4, d),
        )

    if split == Split.TEST:
        return RandomizationSpec(
            split=split,
            difficulty=difficulty,
            mass_scale_range=(0.82 - 0.03 * (d - 1), 1.22 + 0.04 * (d - 1)),
            friction_range=(0.45, 1.05),
            goal_scale_range=(0.70, 1.00),
            noise_std_range=(0.002 * (d - 1), 0.005 * (d - 1) + 0.002),
            disturbance_scale=0.25 * d,
            n_distractors=max(0, d - 1),
        )

    if split == Split.VAL:
        return RandomizationSpec(
            split=split,
            difficulty=difficulty,
            mass_scale_range=(0.85 - 0.02 * (d - 1), 1.18 + 0.03 * (d - 1)),
            friction_range=(0.50, 1.00),
            goal_scale_range=(0.65, 0.98),
            noise_std_range=(0.0015 * (d - 1), 0.004 * (d - 1) + 0.002),
            disturbance_scale=0.22 * d,
            n_distractors=max(0, d - 1),
        )

    # Split.TRAIN
    return RandomizationSpec(
        split=split,
        difficulty=difficulty,
        mass_scale_range=(0.80 - 0.03 * (d - 1), 1.25 + 0.04 * (d - 1)),
        friction_range=(0.42, 1.10),
        goal_scale_range=(0.55, 1.00),
        noise_std_range=(0.0, 0.004 * (d - 1) + 0.001),
        disturbance_scale=0.20 * d,
        n_distractors=max(0, d - 1),
    )


def scenario_to_dict(scenario: Scenario) -> dict[str, Any]:
    """Serialize Scenario cleanly for logs and audit files."""
    data = asdict(scenario)
    data["split"] = scenario.split.value
    return data
