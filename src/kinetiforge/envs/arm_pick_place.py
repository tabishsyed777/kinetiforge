"""ArmPickPlaceEnv: 4-DOF robot arm pick-and-place with goal-conditioned dict observations."""

from __future__ import annotations

from typing import Any, Literal

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from kinetiforge.assets.arm_pick_place import (
    TABLE_TOP_Z,
    ArmSceneParams,
    analytic_arm_ik,
    build_arm_pick_place_xml,
)
from kinetiforge.core.backend import MuJoCoBackend, PhysicsBackend
from kinetiforge.core.env import BaseRobotEnv
from kinetiforge.core.safety import SafetyConfig, SafetyReport, SafetyViolation
from kinetiforge.core.scenario import (
    RandomizationSpec,
    Scenario,
    build_standard_split_spec,
    make_isolated_rng,
)
from kinetiforge.core.scorer import ScoreResult
from kinetiforge.core.types import Difficulty, PhysicsState, Split


class ArmPickPlaceGenerator:
    """Deterministic generator for ArmPickPlaceEnv across splits and difficulties 1..5."""

    def get_spec(self, split: Split, difficulty: Difficulty) -> RandomizationSpec:
        return build_standard_split_spec(split, difficulty)

    def generate(self, seed: int, difficulty: Difficulty, split: Split = Split.TRAIN) -> Scenario:
        spec = self.get_spec(split, difficulty)
        rng = make_isolated_rng("ArmPickPlaceEnv", split, difficulty, seed)

        base_mass = 0.22
        obj_mass = float(rng.uniform(*spec.mass_scale_range) * base_mass)
        obj_friction = float(rng.uniform(*spec.friction_range))
        half_size = float(0.024 + 0.002 * (difficulty - 1) * rng.uniform(-0.8, 1.0))
        half_size = float(np.clip(half_size, 0.020, 0.030))

        # Keep spawn & goal inside comfortable kinematic workspace on the table
        spread = 0.08 + 0.035 * (difficulty - 1)
        obj_x = float(rng.uniform(0.35, 0.48))
        obj_y = float(rng.uniform(-spread, spread))
        obj_z = TABLE_TOP_Z + half_size + 0.001

        # Sample goal separated from object start by at least 0.14 m
        goal_x, goal_y = obj_x, obj_y
        for _ in range(30):
            cand_x = float(rng.uniform(0.34, 0.50))
            cand_y = float(rng.uniform(-spread, spread))
            if np.hypot(cand_x - obj_x, cand_y - obj_y) >= 0.14:
                goal_x, goal_y = cand_x, cand_y
                break
        else:
            goal_y = -0.15 if obj_y >= 0.0 else 0.15

        goal_z = TABLE_TOP_Z + half_size

        # Spawn distractors clear of both object start and goal target
        distractors: list[list[float]] = []
        for _ in range(spec.n_distractors):
            for _attempt in range(25):
                dx = float(rng.uniform(0.24, 0.62))
                dy = float(rng.uniform(-0.26, 0.26))
                dhs = 0.022
                d_obj = np.hypot(dx - obj_x, dy - obj_y)
                d_goal = np.hypot(dx - goal_x, dy - goal_y)
                d_others = min((np.hypot(dx - o[0], dy - o[1]) for o in distractors), default=1.0)
                if d_obj > 0.11 and d_goal > 0.11 and d_others > 0.08:
                    distractors.append([dx, dy, TABLE_TOP_Z + dhs + 0.001, dhs])
                    break

        noise_std = float(rng.uniform(*spec.noise_std_range))
        pos_tol = max(0.035, 0.055 - 0.004 * (difficulty - 1))

        # Initial arm pose positioned cleanly above table center
        init_q = analytic_arm_ik(np.array([0.42, 0.0, 0.28], dtype=np.float64))

        return Scenario(
            env_id="ArmPickPlaceEnv",
            split=split,
            difficulty=difficulty,
            seed=seed,
            physics_params={
                "mass:target_obj": obj_mass,
                "friction_slide:obj_geom": obj_friction,
                "obj_half_size": half_size,
            },
            initial_state={
                "arm_qpos": init_q.tolist(),
                "obj_pos": [obj_x, obj_y, obj_z],
                "distractors": distractors,
            },
            goal_spec={
                "goal_pos": [goal_x, goal_y, goal_z],
                "goal_quat": [1.0, 0.0, 0.0, 0.0],
                "pos_tol": pos_tol,
                "lin_vel_tol": 0.06,
                "ang_vel_tol": 0.60,
            },
            noise_spec={
                "observation": noise_std,
                "achieved_goal": noise_std * 0.5,
                "desired_goal": 0.0,
            },
        )


class ArmPickPlaceScorer:
    """Physics-only episode evaluator for ArmPickPlaceEnv."""

    def __init__(self) -> None:
        self._goal_pos = np.zeros(3, dtype=np.float64)
        self._pos_tol = 0.045
        self._lin_vel_tol = 0.06
        self._ang_vel_tol = 0.60
        self._init_dist = 1.0
        self._min_dist = float("inf")

    def reset(self, scenario: Scenario, initial_state: PhysicsState) -> None:
        self._goal_pos = np.asarray(scenario.goal_spec["goal_pos"], dtype=np.float64)
        self._pos_tol = float(scenario.goal_spec["pos_tol"])
        self._lin_vel_tol = float(scenario.goal_spec["lin_vel_tol"])
        self._ang_vel_tol = float(scenario.goal_spec["ang_vel_tol"])
        obj_pos = initial_state.body_xpos["target_obj"]
        self._init_dist = max(float(np.linalg.norm(obj_pos - self._goal_pos)), 1e-4)
        self._min_dist = self._init_dist

    def observe_step(
        self,
        step_idx: int,
        state: PhysicsState,
        action: NDArray[np.float64],
        safety_events: list[SafetyViolation],
    ) -> None:
        obj_pos = state.body_xpos["target_obj"]
        dist = float(np.linalg.norm(obj_pos - self._goal_pos))
        self._min_dist = min(self._min_dist, dist)

    def finalize(self, final_state: PhysicsState, safety_report: SafetyReport) -> ScoreResult:
        obj_pos = final_state.body_xpos["target_obj"]
        # body_cvel is [ang_vel(3), lin_vel(3)] in MuJoCo
        cvel = final_state.body_cvel["target_obj"]
        ang_speed = float(np.linalg.norm(cvel[:3]))
        lin_speed = float(np.linalg.norm(cvel[3:]))
        final_dist = float(np.linalg.norm(obj_pos - self._goal_pos))

        on_table = float(obj_pos[2]) >= TABLE_TOP_Z - 0.005
        within_tol = final_dist <= self._pos_tol
        stably_resting = (lin_speed <= self._lin_vel_tol) and (ang_speed <= self._ang_vel_tol)
        success = bool(on_table and within_tol and stably_resting)

        if not on_table:
            failure_mode: str | None = "dropped_off_table"
            score = 0.0
        else:
            dist_term = float(np.exp(-6.0 * final_dist))
            settled_bonus = 0.25 if success else 0.0
            score = float(np.clip(0.75 * dist_term + settled_bonus, 0.0, 1.0))
            if success:
                failure_mode = None
            elif within_tol and not stably_resting:
                failure_mode = "not_settled"
            else:
                failure_mode = "goal_not_reached"

        return ScoreResult(
            success=success,
            score=score,
            metrics={
                "final_dist": final_dist,
                "min_dist": self._min_dist,
                "lin_speed": lin_speed,
                "ang_speed": ang_speed,
                "on_table": 1.0 if on_table else 0.0,
            },
            safety=safety_report,
            failure_mode=failure_mode,
        )


class ArmPickPlaceEnv(BaseRobotEnv):
    """4-DOF robot arm pick-and-place environment with Gymnasium-Robotics dict observations."""

    # Observation layout (25 floats):
    #   [0:4]   arm joint positions (j_yaw, j_shoulder, j_elbow, j_wrist)
    #   [4:8]   arm joint velocities
    #   [8:10]  gripper finger positions (finger_l, finger_r)
    #   [10:13] end-effector site xyz
    #   [13:16] object xyz
    #   [16:20] object quaternion (w, x, y, z)
    #   [20:23] object linear velocity
    #   [23:25] left/right finger contact flags (0 or 1)
    OBS_DIM = 25

    def __init__(
        self,
        difficulty: Difficulty = 1,
        split: Split = Split.TRAIN,
        max_steps: int = 180,
        frame_skip: int = 8,
        reward_mode: Literal["dense", "sparse"] = "dense",
        action_mode: Literal["clip", "reject"] = "clip",
        render_mode: str | None = None,
        backend: PhysicsBackend | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            env_id="ArmPickPlaceEnv",
            backend=backend or MuJoCoBackend(),
            generator=ArmPickPlaceGenerator(),
            scorer=ArmPickPlaceScorer(),
            safety_config=SafetyConfig(
                joint_limit_margin=0.05,
                torque_saturation_ratio=1.01,  # Position actuators saturate only if external limits hit
                max_contact_force=300.0,
                max_penetration_depth=0.025,
                robot_body_prefixes=("arm_", "gripper_"),
            ),
            difficulty=difficulty,
            split=split,
            max_steps=max_steps,
            frame_skip=frame_skip,
            reward_mode=reward_mode,
            action_mode=action_mode,
            render_mode=render_mode,
            **kwargs,
        )
        # Actions: [delta_q0, delta_q1, delta_q2, delta_q3, gripper_cmd] in [-1, 1]
        # gripper_cmd > 0 closes fingers; < 0 opens fingers
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(5,), dtype=np.float64)
        self.observation_space = gym.spaces.Dict(
            {
                "observation": gym.spaces.Box(
                    low=-10.0, high=10.0, shape=(self.OBS_DIM,), dtype=np.float64
                ),
                "achieved_goal": gym.spaces.Box(
                    low=-5.0, high=5.0, shape=(3,), dtype=np.float64
                ),
                "desired_goal": gym.spaces.Box(
                    low=-5.0, high=5.0, shape=(3,), dtype=np.float64
                ),
            }
        )
        self._arm_ctrl_low = np.array([-1.8, -1.8, -1.2, -2.4], dtype=np.float64)
        self._arm_ctrl_high = np.array([1.8, 1.6, 2.4, 2.4], dtype=np.float64)

    def _build_scenario_xml(self, scenario: Scenario) -> str:
        ox, oy, oz = scenario.initial_state["obj_pos"]
        gx, gy, gz = scenario.goal_spec["goal_pos"]
        distractors = tuple(
            (float(d[0]), float(d[1]), float(d[2]), float(d[3]))
            for d in scenario.initial_state["distractors"]
        )
        params = ArmSceneParams(
            obj_pos=(float(ox), float(oy), float(oz)),
            obj_half_size=float(scenario.physics_params["obj_half_size"]),
            obj_mass=float(scenario.physics_params["mass:target_obj"]),
            obj_friction=float(scenario.physics_params["friction_slide:obj_geom"]),
            goal_pos=(float(gx), float(gy), float(gz)),
            distractors=distractors,
        )
        return build_arm_pick_place_xml(params)

    def _get_initial_qpos_qvel(
        self,
        scenario: Scenario,
    ) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
        qpos = np.zeros(self.backend.nq, dtype=np.float64)
        arm_q = np.asarray(scenario.initial_state["arm_qpos"], dtype=np.float64)
        qpos[:4] = arm_q
        qpos[4:6] = 0.0  # fingers open
        ox, oy, oz = scenario.initial_state["obj_pos"]
        qpos[6:9] = [float(ox), float(oy), float(oz)]
        qpos[9:13] = [1.0, 0.0, 0.0, 0.0]

        offset = 13
        for d in scenario.initial_state["distractors"]:
            qpos[offset : offset + 3] = [float(d[0]), float(d[1]), float(d[2])]
            qpos[offset + 3 : offset + 7] = [1.0, 0.0, 0.0, 0.0]
            offset += 7

        return qpos, np.zeros(self.backend.nv, dtype=np.float64)

    def _action_to_ctrl(self, action: NDArray[np.float64], state: PhysicsState) -> NDArray[np.float64]:
        # Position delta control on the 4 arm joints + symmetric gripper target
        current_arm_q = state.qpos[:4]
        delta_q = action[:4] * 0.14
        target_arm = np.clip(current_arm_q + delta_q, self._arm_ctrl_low, self._arm_ctrl_high)
        # Map action[4] in [-1, 1] -> finger stroke [0.0 (open), 0.040 (closed)]
        finger_target = float(np.clip((action[4] + 1.0) * 0.5 * 0.040, 0.0, 0.042))
        return np.array(
            [target_arm[0], target_arm[1], target_arm[2], target_arm[3], finger_target, finger_target],
            dtype=np.float64,
        )

    def _get_documented_observation(self, state: PhysicsState) -> dict[str, NDArray[np.float64]]:
        assert self._scenario is not None
        ee_pos = state.site_xpos["ee_site"]
        obj_pos = state.body_xpos["target_obj"]
        obj_quat = state.body_xquat["target_obj"]
        obj_vel = state.body_cvel["target_obj"][3:]

        fl_contact = 1.0 if any("finger_l" in c.geom1 or "finger_l" in c.geom2 for c in state.contacts) else 0.0
        fr_contact = 1.0 if any("finger_r" in c.geom1 or "finger_r" in c.geom2 for c in state.contacts) else 0.0

        obs_vec = np.concatenate(
            [
                state.qpos[:4],
                state.qvel[:4],
                state.qpos[4:6],
                ee_pos,
                obj_pos,
                obj_quat,
                obj_vel,
                np.array([fl_contact, fr_contact], dtype=np.float64),
            ]
        ).astype(np.float64)
        goal_pos = np.asarray(self._scenario.goal_spec["goal_pos"], dtype=np.float64)
        return {
            "observation": obs_vec,
            "achieved_goal": obj_pos.copy(),
            "desired_goal": goal_pos.copy(),
        }

    def _compute_step_reward(
        self,
        prev_state: PhysicsState,
        next_state: PhysicsState,
        action: NDArray[np.float64],
    ) -> float:
        assert self._scenario is not None
        goal_pos = np.asarray(self._scenario.goal_spec["goal_pos"], dtype=np.float64)
        pos_tol = float(self._scenario.goal_spec["pos_tol"])
        vel_tol = float(self._scenario.goal_spec["lin_vel_tol"])

        obj_pos = next_state.body_xpos["target_obj"]
        obj_speed = float(np.linalg.norm(next_state.body_cvel["target_obj"][3:]))
        obj_to_goal = float(np.linalg.norm(obj_pos - goal_pos))
        on_table = float(obj_pos[2]) >= TABLE_TOP_Z - 0.005

        if self.reward_mode == "sparse":
            return 1.0 if (on_table and obj_to_goal <= pos_tol and obj_speed <= vel_tol) else 0.0

        ee_pos = next_state.site_xpos["ee_site"]
        ee_to_obj = float(np.linalg.norm(ee_pos - obj_pos))
        reach_r = -0.4 * float(np.tanh(3.0 * ee_to_obj))
        place_r = -0.8 * float(np.tanh(4.0 * obj_to_goal))
        settled_bonus = 1.0 if (on_table and obj_to_goal <= pos_tol and obj_speed <= vel_tol) else 0.0
        act_pen = -0.02 * float(np.mean(action**2))
        return float(np.clip(reach_r + place_r + settled_bonus + act_pen, -2.0, 2.0))

    def _check_termination(self, state: PhysicsState) -> tuple[bool, str | None]:
        # Terminate early only on numerical instability; keep full horizon for settling checks
        if not (np.all(np.isfinite(state.qpos)) and np.all(np.isfinite(state.qvel))):
            return True, "numerical_instability"
        return False, None
