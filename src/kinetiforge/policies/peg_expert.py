"""Observation-only compliant spiral-search insertion expert for PegInsertEnv."""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray


class PegInsertExpert:
    """Compliant search + insertion controller using ONLY documented observations."""

    name = "peg_compliant_expert"
    uses_privileged_state = False

    def __init__(self) -> None:
        self._align_steps = 0
        self._search_step = 0
        self._theta = 0.0
        self._phase = "align_above"
        self._search_offset = np.zeros(2, dtype=np.float64)

    def reset(
        self,
        observation_space: gym.Space[Any],
        action_space: gym.Space[Any],
        seed: int | None = None,
    ) -> None:
        self._align_steps = 0
        self._search_step = 0
        self._theta = 0.0
        self._phase = "align_above"
        self._search_offset = np.zeros(2, dtype=np.float64)

    def act(self, observation: Any) -> NDArray[np.float64]:
        obs = np.asarray(observation, dtype=np.float64)
        tip = obs[0:3]
        tilt = obs[3:5]
        ft = obs[10:13]
        nom_hole = obs[13:16]
        clearance = float(obs[16])

        target_xy = nom_hole[:2] + self._search_offset

        if self._phase == "align_above":
            self._align_steps += 1
            xy_err = float(np.linalg.norm(tip[:2] - target_xy))
            safe_z = float(nom_hole[2] + (0.025 if xy_err > 0.006 else 0.008))
            dz = float(np.clip((safe_z - tip[2]) / 0.008, -1.0, 1.0))
            dxy = np.clip((target_xy - tip[:2]) / 0.008, -1.0, 1.0)
            dr = np.clip(-tilt / 0.04, -1.0, 1.0)
            if (xy_err < 0.005 and abs(tip[2] - (nom_hole[2] + 0.008)) < 0.008) or self._align_steps >= 35:
                self._phase = "insert"
            return np.array([dxy[0], dxy[1], dz, dr[0], dr[1]], dtype=np.float64)

        depth = float(nom_hole[2] - tip[2])
        f_mag = float(np.linalg.norm(ft))

        if depth >= 0.004:
            # Inside cavity: force-compliant lateral centering + steady downward insertion
            admittance = -0.0005 * ft[:2]
            dxy = np.clip(admittance / 0.008, -0.5, 0.5)
            if depth >= 0.058:
                dz = 0.0
            elif f_mag > 35.0:
                dz = 0.1
            else:
                dz = -0.85
            dr = np.clip(-tilt / 0.04, -1.0, 1.0)
            return np.array([dxy[0], dxy[1], dz, dr[0], dr[1]], dtype=np.float64)

        # Blocked on rim: step-and-probe Archimedean spiral (dwell at each point so peg can drop in)
        if f_mag > 0.8:
            self._search_step += 1
            if self._search_step % 3 == 1:
                pitch = max(0.0015, clearance * 1.15)
                d_arc = max(0.0012, clearance * 0.90)
                cur_r = float(np.linalg.norm(self._search_offset))
                dtheta = min(0.75, d_arc / max(cur_r, 0.0015))
                self._theta += dtheta
                r = min(0.011, pitch * (self._theta / (2.0 * math.pi)))
                self._search_offset = np.array(
                    [r * math.cos(self._theta), r * math.sin(self._theta)],
                    dtype=np.float64,
                )
            target_xy = nom_hole[:2] + self._search_offset
            dz = 0.05 if f_mag > 15.0 else -0.30
        else:
            dz = -0.55

        dxy = np.clip((target_xy - tip[:2]) / 0.008, -0.9, 0.9)
        dr = np.clip(-tilt / 0.04, -1.0, 1.0)
        return np.array([dxy[0], dxy[1], dz, dr[0], dr[1]], dtype=np.float64)
