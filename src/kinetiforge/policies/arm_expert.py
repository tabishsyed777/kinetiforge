"""Observation-only scripted pick-and-place expert for ArmPickPlaceEnv."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from kinetiforge.assets.arm_pick_place import analytic_arm_ik


class ArmPickPlaceExpert:
    """Finite-state machine + closed-form IK using ONLY documented dict observations."""

    name = "arm_scripted_expert"
    uses_privileged_state = False

    def __init__(self) -> None:
        self._phase = "approach"
        self._hold_steps = 0

    def reset(
        self,
        observation_space: gym.Space[Any],
        action_space: gym.Space[Any],
        seed: int | None = None,
    ) -> None:
        self._phase = "approach"
        self._hold_steps = 0

    def act(self, observation: Any) -> NDArray[np.float64]:
        obs = np.asarray(observation["observation"], dtype=np.float64)
        goal = np.asarray(observation["desired_goal"], dtype=np.float64)

        q_arm = obs[0:4]
        finger_pos = obs[8:10]
        ee_pos = obs[10:13]
        obj_pos = obs[13:16]

        obj_to_goal_xy = float(np.linalg.norm(obj_pos[:2] - goal[:2]))
        gripper_open_cmd = -1.0
        gripper_close_cmd = 1.0

        # If object is already settled near goal, release and retract slightly upward
        if obj_to_goal_xy < 0.025 and abs(float(obj_pos[2] - goal[2])) < 0.025 and self._phase in ("place", "release"):
            self._phase = "release"

        if self._phase == "approach":
            target_ee = obj_pos + np.array([0.0, 0.0, 0.11], dtype=np.float64)
            grip_cmd = gripper_open_cmd
            if np.linalg.norm(ee_pos - target_ee) < 0.025:
                self._phase = "descend"
                self._hold_steps = 0
        elif self._phase == "descend":
            target_ee = obj_pos + np.array([0.0, 0.0, 0.004], dtype=np.float64)
            grip_cmd = gripper_open_cmd
            if np.linalg.norm(ee_pos[:2] - obj_pos[:2]) < 0.018 and abs(float(ee_pos[2] - target_ee[2])) < 0.018:
                self._phase = "grasp"
                self._hold_steps = 0
        elif self._phase == "grasp":
            target_ee = obj_pos + np.array([0.0, 0.0, 0.002], dtype=np.float64)
            grip_cmd = gripper_close_cmd
            self._hold_steps += 1
            if self._hold_steps >= 14 or float(np.mean(finger_pos)) > 0.012 and self._hold_steps >= 8:
                self._phase = "lift"
                self._hold_steps = 0
        elif self._phase == "lift":
            target_ee = np.array([obj_pos[0], obj_pos[1], goal[2] + 0.14], dtype=np.float64)
            grip_cmd = gripper_close_cmd
            if float(ee_pos[2]) >= float(goal[2] + 0.10):
                self._phase = "move"
        elif self._phase == "move":
            target_ee = goal + np.array([0.0, 0.0, 0.13], dtype=np.float64)
            grip_cmd = gripper_close_cmd
            if np.linalg.norm(ee_pos[:2] - goal[:2]) < 0.025:
                self._phase = "place"
                self._hold_steps = 0
        elif self._phase == "place":
            target_ee = goal + np.array([0.0, 0.0, 0.018], dtype=np.float64)
            grip_cmd = gripper_close_cmd
            self._hold_steps += 1
            if (np.linalg.norm(ee_pos - target_ee) < 0.025 and self._hold_steps >= 10) or self._hold_steps >= 25:
                self._phase = "release"
                self._hold_steps = 0
        else:  # release & retract cleanly so object rests undisturbed
            grip_cmd = gripper_open_cmd
            self._hold_steps += 1
            if self._hold_steps < 8:
                target_ee = goal + np.array([0.0, 0.0, 0.025], dtype=np.float64)
            else:
                target_ee = goal + np.array([0.0, 0.0, 0.15], dtype=np.float64)

        q_desired = analytic_arm_ik(target_ee)
        delta_q = np.clip((q_desired - q_arm) / 0.14, -1.0, 1.0)
        return np.array([delta_q[0], delta_q[1], delta_q[2], delta_q[3], grip_cmd], dtype=np.float64)
