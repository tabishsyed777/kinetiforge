"""Observation-only cascaded position + attitude PID controller for QuadHoverEnv."""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from kinetiforge.assets.quad_hover import GRAVITY, MAX_THRUST, NOMINAL_MASS


def _quat_to_euler_zyx(q: NDArray[np.float64]) -> tuple[float, float, float]:
    """Convert quaternion (w, x, y, z) to roll, pitch, yaw (radians)."""
    w, x, y, z = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


class QuadPIDPolicy:
    """Cascaded PID flight controller using ONLY documented observations."""

    name = "quad_pid_expert"
    uses_privileged_state = False

    def __init__(self) -> None:
        self._int_err = np.zeros(3, dtype=np.float64)
        self._last_target: NDArray[np.float64] | None = None

    def reset(
        self,
        observation_space: gym.Space[Any],
        action_space: gym.Space[Any],
        seed: int | None = None,
    ) -> None:
        self._int_err = np.zeros(3, dtype=np.float64)
        self._last_target = None

    def act(self, observation: Any) -> NDArray[np.float64]:
        obs = np.asarray(observation, dtype=np.float64)
        pos = obs[0:3]
        quat = obs[3:7]
        vel = obs[7:10]
        ang_vel = obs[10:13]
        target = obs[13:16]

        # Reset horizontal integral when advancing to a new waypoint to prevent windup overshoot
        if self._last_target is not None and float(np.linalg.norm(target - self._last_target)) > 0.05:
            self._int_err[:2] = 0.0
        self._last_target = target.copy()

        dt = 0.01
        pos_err = target - pos
        self._int_err = np.clip(self._int_err + pos_err * dt, -1.5, 1.5)

        roll, pitch, yaw = _quat_to_euler_zyx(quat)

        # Outer loop: fast, well-damped desired world accelerations
        kp_xy, kd_xy, ki_xy = 4.2, 2.6, 0.25
        kp_z, kd_z, ki_z = 12.0, 5.2, 4.0

        ax_des = kp_xy * pos_err[0] - kd_xy * vel[0] + ki_xy * self._int_err[0]
        ay_des = kp_xy * pos_err[1] - kd_xy * vel[1] + ki_xy * self._int_err[1]
        az_des = kp_z * pos_err[2] - kd_z * vel[2] + ki_z * self._int_err[2]

        # Rotate desired XY acceleration into yaw-aligned frame for desired pitch & roll
        cy, sy = math.cos(yaw), math.sin(yaw)
        ax_yaw = cy * ax_des + sy * ay_des
        ay_yaw = -sy * ax_des + cy * ay_des

        # Small-angle quadrotor dynamics: ax ≈ g * pitch, ay ≈ -g * roll
        pitch_des = float(np.clip(ax_yaw / GRAVITY, -0.45, 0.45))
        roll_des = float(np.clip(-ay_yaw / GRAVITY, -0.45, 0.45))
        yaw_des = 0.0

        # Thrust command compensating tilt + payload/wind integral term
        cos_tilt = max(0.3, math.cos(roll) * math.cos(pitch))
        thrust_des = NOMINAL_MASS * (GRAVITY + az_des) / cos_tilt
        thrust_frac = float(np.clip(thrust_des / MAX_THRUST, 0.0, 1.0))
        a0 = float(np.clip(thrust_frac * 1.6 - 0.6, -1.0, 1.0))

        # Inner loop: fast attitude PD
        tx = float(np.clip((5.0 * (roll_des - roll) - 0.55 * ang_vel[0]) / 1.8, -0.95, 0.95))
        ty = float(np.clip((5.0 * (pitch_des - pitch) - 0.55 * ang_vel[1]) / 1.8, -0.95, 0.95))
        tz = float(np.clip((2.5 * (yaw_des - yaw) - 0.45 * ang_vel[2]) / 0.8, -0.95, 0.95))
        return np.array([a0, tx, ty, tz], dtype=np.float64)
