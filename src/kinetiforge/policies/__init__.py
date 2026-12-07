"""Baseline and observation-only scripted/PID expert policies."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray


class DoNothingPolicy:
    """Zero-action baseline policy."""

    name = "do_nothing"
    uses_privileged_state = False

    def __init__(self) -> None:
        self._shape: tuple[int, ...] = (1,)

    def reset(
        self,
        observation_space: gym.Space[Any],
        action_space: gym.Space[Any],
        seed: int | None = None,
    ) -> None:
        assert action_space.shape is not None
        self._shape = action_space.shape

    def act(self, observation: Any) -> NDArray[np.float64]:
        return np.zeros(self._shape, dtype=np.float64)


class RandomPolicy:
    """Uniform random policy within documented action bounds using isolated RNG."""

    name = "random"
    uses_privileged_state = False

    def __init__(self) -> None:
        self._low = np.zeros(1, dtype=np.float64)
        self._high = np.ones(1, dtype=np.float64)
        self._rng = np.random.Generator(np.random.PCG64(0))

    def reset(
        self,
        observation_space: gym.Space[Any],
        action_space: gym.Space[Any],
        seed: int | None = None,
    ) -> None:
        assert isinstance(action_space, gym.spaces.Box)
        self._low = np.asarray(action_space.low, dtype=np.float64)
        self._high = np.asarray(action_space.high, dtype=np.float64)
        self._rng = np.random.Generator(np.random.PCG64(0 if seed is None else int(seed)))

    def act(self, observation: Any) -> NDArray[np.float64]:
        return self._rng.uniform(self._low, self._high).astype(np.float64)
