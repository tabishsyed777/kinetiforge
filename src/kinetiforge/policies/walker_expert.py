"""Standing baseline and observation-only trotting gait controller for WalkerEnv."""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

_NOMINAL_JOINTS = np.array([0.35, -0.70, 0.35, -0.70, 0.35, -0.70, 0.35, -0.70], dtype=np.float64)


class WalkerStandPolicy:
    """Observation-only PD standing controller that maintains posture with zero forward gait."""

    name = "walker_stand_baseline"
    uses_privileged_state = False

    def reset(
        self,
        observation_space: gym.Space[Any],
        action_space: gym.Space[Any],
        seed: int | None = None,
    ) -> None:
        pass

    def act(self, observation: Any) -> NDArray[np.float64]:
        obs = np.asarray(observation, dtype=np.float64)
        pitch = float(obs[1])
        pitch_vel = float(obs[4])
        q = obs[5:13]
        qd = obs[13:21]

        # Symmetric crouch PD + pitch feedback on hip bias
        pitch_corr = -0.6 * pitch - 0.08 * pitch_vel
        targets = _NOMINAL_JOINTS.copy()
        targets[[0, 2, 4, 6]] += pitch_corr
        torque_cmd = 1.6 * (targets - q) - 0.12 * qd
        return np.clip(torque_cmd, -0.95, 0.95).astype(np.float64)


class WalkerGaitExpert:
    """Observation-only diagonal trot CPG + velocity/pitch feedback controller."""

    name = "walker_gait_expert"
    uses_privileged_state = False

    def __init__(self) -> None:
        self._step = 0

    def reset(
        self,
        observation_space: gym.Space[Any],
        action_space: gym.Space[Any],
        seed: int | None = None,
    ) -> None:
        self._step = 0

    def act(self, observation: Any) -> NDArray[np.float64]:
        obs = np.asarray(observation, dtype=np.float64)
        pitch = float(obs[1])
        vx = float(obs[2])
        pitch_vel = float(obs[4])
        q = obs[5:13]
        qd = obs[13:21]
        target_vel = float(obs[25])

        self._step += 1
        # Trot frequency ~2.8 Hz at dt=0.01s per env step
        phase = 2.0 * math.pi * 2.8 * (self._step * 0.01)

        # Diagonal trot pairs: (FL, BR) vs (FR, BL)
        vel_err = target_vel - vx
        stride_amp = float(np.clip(0.36 + 0.22 * vel_err, 0.15, 0.52))
        lift_amp = 0.48
        pitch_bias = -0.75 * pitch - 0.10 * pitch_vel

        targets = _NOMINAL_JOINTS.copy()
        # Pair A: FL (idx 0,1) and BR (idx 6,7)
        s_a = math.sin(phase)
        c_a = math.cos(phase)
        # Swing phase when s_a > 0: flex knee and swing hip forward (-hip angle moves foot +x? Let's check!)
        # With hinge axis +Y (right-hand rule): +angle rotates thigh backward (-X), -angle swings forward (+X).
        targets[0] = 0.32 - stride_amp * s_a + pitch_bias
        targets[1] = -0.68 - lift_amp * max(0.0, c_a)
        targets[6] = 0.32 - stride_amp * s_a + pitch_bias
        targets[7] = -0.68 - lift_amp * max(0.0, c_a)

        # Pair B (anti-phase): FR (idx 2,3) and BL (idx 4,5)
        s_b = -s_a
        c_b = -c_a
        targets[2] = 0.32 - stride_amp * s_b + pitch_bias
        targets[3] = -0.68 - lift_amp * max(0.0, c_b)
        targets[4] = 0.32 - stride_amp * s_b + pitch_bias
        targets[5] = -0.68 - lift_amp * max(0.0, c_b)

        torque_cmd = 1.9 * (targets - q) - 0.10 * qd
        return np.clip(torque_cmd, -0.95, 0.95).astype(np.float64)
