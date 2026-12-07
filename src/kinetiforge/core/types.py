"""Core types shared across environments, backends, scorers, and evaluators."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

import numpy as np
from numpy.typing import NDArray


class Split(StrEnum):
    """Evaluation / data split with distinct randomization distributions."""

    TRAIN = "train"
    VAL = "val"
    TEST = "test"
    OOD = "ood"


Difficulty = Literal[1, 2, 3, 4, 5]


@dataclass(frozen=True)
class ContactInfo:
    """Single simulator contact record derived from physics engine state."""

    geom1: str
    geom2: str
    body1: str
    body2: str
    pos: tuple[float, float, float]
    normal: tuple[float, float, float]
    normal_force: float
    tangent_force: float
    penetration_depth: float


@dataclass(frozen=True)
class PhysicsState:
    """Immutable snapshot of simulator state at a discrete step."""

    sim_time: float
    qpos: NDArray[np.float64]
    qvel: NDArray[np.float64]
    act: NDArray[np.float64]
    ctrl: NDArray[np.float64]
    body_xpos: dict[str, NDArray[np.float64]]
    body_xquat: dict[str, NDArray[np.float64]]
    body_cvel: dict[str, NDArray[np.float64]]
    site_xpos: dict[str, NDArray[np.float64]]
    site_xmat: dict[str, NDArray[np.float64]]
    joint_torques: NDArray[np.float64]
    kinetic_energy: float
    potential_energy: float
    contacts: tuple[ContactInfo, ...]
    state_hash: str


def compute_state_hash(
    sim_time: float,
    qpos: NDArray[np.float64],
    qvel: NDArray[np.float64],
    act: NDArray[np.float64],
) -> str:
    """Compute canonical little-endian SHA-256 hash of continuous state vectors."""
    h = hashlib.sha256()
    t_arr = np.array([sim_time], dtype="<f8")
    h.update(t_arr.tobytes())
    for arr in (qpos, qvel, act):
        canonical = np.ascontiguousarray(arr, dtype="<f8")
        h.update(canonical.tobytes())
    return h.hexdigest()
