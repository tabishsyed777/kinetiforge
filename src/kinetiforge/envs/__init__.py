"""Environment registry, Gymnasium registration, and observation flattening utilities."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.envs.registration import register, registry
from numpy.typing import NDArray

from kinetiforge.core.env import BaseRobotEnv
from kinetiforge.envs.arm_pick_place import ArmPickPlaceEnv
from kinetiforge.envs.peg_insert import PegInsertEnv
from kinetiforge.envs.quad_hover import QuadHoverEnv
from kinetiforge.envs.walker import WalkerEnv

ENV_REGISTRY: dict[str, Callable[..., BaseRobotEnv]] = {
    "ArmPickPlaceEnv": ArmPickPlaceEnv,
    "PegInsertEnv": PegInsertEnv,
    "WalkerEnv": WalkerEnv,
    "QuadHoverEnv": QuadHoverEnv,
}

GYM_ID_MAP: dict[str, str] = {
    "ArmPickPlaceEnv": "KinetiForge/ArmPickPlace-v0",
    "PegInsertEnv": "KinetiForge/PegInsert-v0",
    "WalkerEnv": "KinetiForge/Walker-v0",
    "QuadHoverEnv": "KinetiForge/QuadHover-v0",
}


def register_envs() -> None:
    """Idempotently register all KinetiForge environments with Gymnasium."""
    specs = [
        ("KinetiForge/ArmPickPlace-v0", "kinetiforge.envs.arm_pick_place:ArmPickPlaceEnv"),
        ("KinetiForge/PegInsert-v0", "kinetiforge.envs.peg_insert:PegInsertEnv"),
        ("KinetiForge/Walker-v0", "kinetiforge.envs.walker:WalkerEnv"),
        ("KinetiForge/QuadHover-v0", "kinetiforge.envs.quad_hover:QuadHoverEnv"),
    ]
    for env_id, entry_point in specs:
        if env_id not in registry:
            register(id=env_id, entry_point=entry_point)


def flatten_obs(obs: Any) -> NDArray[np.float32]:
    """Flatten Box or goal-conditioned Dict observation into a 1D float32 array."""
    if isinstance(obs, dict):
        parts = [
            np.asarray(obs["observation"], dtype=np.float32).ravel(),
            np.asarray(obs["achieved_goal"], dtype=np.float32).ravel(),
            np.asarray(obs["desired_goal"], dtype=np.float32).ravel(),
        ]
        return np.concatenate(parts, axis=0)
    return np.asarray(obs, dtype=np.float32).ravel()


def obs_flat_dim(space: gym.Space[Any]) -> int:
    """Compute flattened vector dimension of a Box or Dict observation space."""
    if isinstance(space, gym.spaces.Dict):
        return sum(int(np.prod(sub.shape)) for sub in space.spaces.values() if sub.shape is not None)
    assert space.shape is not None
    return int(np.prod(space.shape))


register_envs()

__all__ = [
    "ENV_REGISTRY",
    "GYM_ID_MAP",
    "ArmPickPlaceEnv",
    "PegInsertEnv",
    "QuadHoverEnv",
    "WalkerEnv",
    "flatten_obs",
    "obs_flat_dim",
    "register_envs",
]
