"""WalkerEnv: planar quadruped locomotion over flat and uneven terrain."""

from __future__ import annotations

import math
from typing import Any, Literal

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from kinetiforge.assets.walker import (
    FALL_HEIGHT_Z,
    FALL_PITCH_RAD,
    TORSO_INIT_Z,
    WalkerSceneParams,
    build_walker_xml,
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


def is_walker_fallen(state: PhysicsState) -> bool:
    """Detect fall strictly from torso world height and pitch angle."""
    torso_z = float(state.body_xpos["torso"][2])
    # rooty pitch is qpos[2]
    pitch = float(state.qpos[2])
    return torso_z < FALL_HEIGHT_Z or abs(pitch) > FALL_PITCH_RAD


class WalkerGenerator:
    """Deterministic generator for WalkerEnv with flat (d=1) to uneven terrain (d=2..5)."""

    def get_spec(self, split: Split, difficulty: Difficulty) -> RandomizationSpec:
        return build_standard_split_spec(split, difficulty)

    def generate(self, seed: int, difficulty: Difficulty, split: Split = Split.TRAIN) -> Scenario:
        spec = self.get_spec(split, difficulty)
        rng = make_isolated_rng("WalkerEnv", split, difficulty, seed)

        torso_mass = float(rng.uniform(*spec.mass_scale_range) * 4.5)
        foot_friction = float(rng.uniform(*spec.friction_range))
        if split != Split.OOD:
            foot_friction = max(foot_friction, 0.55)
        noise_std = float(rng.uniform(*spec.noise_std_range))

        target_vel = float(rng.uniform(0.55, 0.78) + 0.12 * (difficulty - 1))
        hip_jit = float(rng.uniform(-0.015, 0.015))
        knee_jit = float(rng.uniform(-0.025, 0.025))

        # Flat terrain on difficulty 1; gentle uneven bumps from difficulty 2..5
        bumps: list[list[float]] = []
        if difficulty >= 2:
            n_bumps = 2 + difficulty
            bump_max_h = 0.010 + 0.005 * (difficulty - 2)
            if split == Split.OOD:
                bump_max_h += 0.008
            x_cursor = 0.85
            for _ in range(n_bumps):
                half_lx = float(rng.uniform(0.18, 0.30))
                h_z = float(rng.uniform(0.006, bump_max_h))
                bumps.append([x_cursor, half_lx, h_z])
                x_cursor += float(rng.uniform(0.55, 0.95))

        return Scenario(
            env_id="WalkerEnv",
            split=split,
            difficulty=difficulty,
            seed=seed,
            physics_params={
                "mass:torso": torso_mass,
                "foot_friction": foot_friction,
            },
            initial_state={
                # Slight symmetric knee/hip crouch so feet rest near z=0 with seeded variation
                "qpos": [
                    0.0, 0.0, 0.0,
                    0.35 + hip_jit, -0.70 + knee_jit,
                    0.35 - hip_jit, -0.70 - knee_jit,
                    0.35 + hip_jit, -0.70 + knee_jit,
                    0.35 - hip_jit, -0.70 - knee_jit,
                ],
                "terrain_bumps": bumps,
            },
            goal_spec={
                "target_velocity": target_vel,
                "min_distance_frac": 0.55,
            },
            noise_spec={
                "default_std": noise_std,
            },
        )


class WalkerScorer:
    """Physics-only Scorer measuring distance at target speed, energy cost, and fall state."""

    def __init__(self) -> None:
        self._init_x = 0.0
        self._target_vel = 0.7
        self._min_dist_frac = 0.55
        self._vel_errors: list[float] = []
        self._energy_used = 0.0
        self._fallen = False
        self._n_steps = 0
        self._dt = 0.01

    def reset(self, scenario: Scenario, initial_state: PhysicsState) -> None:
        self._init_x = float(initial_state.body_xpos["torso"][0])
        self._target_vel = float(scenario.goal_spec["target_velocity"])
        self._min_dist_frac = float(scenario.goal_spec["min_distance_frac"])
        self._vel_errors.clear()
        self._energy_used = 0.0
        self._fallen = False
        self._n_steps = 0
        self._dt = 0.01

    def observe_step(
        self,
        step_idx: int,
        state: PhysicsState,
        action: NDArray[np.float64],
        safety_events: list[SafetyViolation],
    ) -> None:
        self._n_steps += 1
        if is_walker_fallen(state) or any(e.kind == "fall" for e in safety_events):
            self._fallen = True
        vx = float(state.qvel[0])
        self._vel_errors.append(abs(vx - self._target_vel))
        # Mechanical power approximation sum(|tau * qvel|)
        power = float(np.sum(np.abs(state.joint_torques[3:] * state.qvel[3:])))
        self._energy_used += power * self._dt

    def finalize(self, final_state: PhysicsState, safety_report: SafetyReport) -> ScoreResult:
        if is_walker_fallen(final_state) or safety_report.fall_events > 0:
            self._fallen = True

        final_x = float(final_state.body_xpos["torso"][0])
        distance = max(0.0, final_x - self._init_x)
        elapsed_t = max(float(final_state.sim_time), 1e-4)
        expected_dist = self._target_vel * elapsed_t
        mean_vel_err = float(np.mean(self._vel_errors)) if self._vel_errors else self._target_vel
        stationary = distance < 0.15

        if self._fallen or stationary:
            success = False
            score = 0.0
            failure_mode: str | None = "fallen" if self._fallen else "stationary"
        else:
            dist_ratio = float(np.clip(distance / max(expected_dist, 1e-4), 0.0, 1.2))
            speed_score = float(math.exp(-1.5 * mean_vel_err))
            energy_pen = float(np.clip(self._energy_used / max(150.0 * distance, 1.0), 0.0, 0.25))
            success = distance >= self._min_dist_frac * expected_dist
            score = float(np.clip(0.55 * min(1.0, dist_ratio) + 0.45 * speed_score - 0.3 * energy_pen, 0.0, 1.0))
            failure_mode = None if success else "insufficient_speed"

        return ScoreResult(
            success=success,
            score=score,
            metrics={
                "distance_traveled": distance,
                "expected_distance": expected_dist,
                "mean_velocity_error": mean_vel_err,
                "energy_cost": self._energy_used,
                "fallen": 1.0 if self._fallen else 0.0,
            },
            safety=safety_report,
            failure_mode=failure_mode,
        )


class WalkerEnv(BaseRobotEnv):
    """Planar quadruped locomotion environment."""

    # Observation (25 floats):
    #   [0]     torso z height
    #   [1]     torso pitch angle
    #   [2:4]   torso x, z linear velocities
    #   [4]     torso pitch angular velocity
    #   [5:13]  8 leg joint positions (fl_hip, fl_knee, fr_hip, fr_knee, bl_hip, bl_knee, br_hip, br_knee)
    #   [13:21] 8 leg joint velocities
    #   [21:25] 4 foot contact flags (fl, fr, bl, br)
    #   wait + [25] target velocity -> 26 floats
    OBS_DIM = 26

    def __init__(
        self,
        difficulty: Difficulty = 1,
        split: Split = Split.TRAIN,
        max_steps: int = 250,
        frame_skip: int = 5,
        reward_mode: Literal["dense", "sparse"] = "dense",
        action_mode: Literal["clip", "reject"] = "clip",
        render_mode: str | None = None,
        backend: PhysicsBackend | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            env_id="WalkerEnv",
            backend=backend or MuJoCoBackend(),
            generator=WalkerGenerator(),
            scorer=WalkerScorer(),
            safety_config=SafetyConfig(
                joint_limit_margin=0.05,
                torque_saturation_ratio=0.995,
                max_contact_force=1500.0,
                max_penetration_depth=0.025,
                robot_body_prefixes=("torso", "thigh_", "shin_", "foot_"),
                check_self_collision=True,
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
        # 8 normalized torque commands in [-1, 1]
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(8,), dtype=np.float64)
        self.observation_space = gym.spaces.Box(low=-50.0, high=50.0, shape=(self.OBS_DIM,), dtype=np.float64)

    def _build_scenario_xml(self, scenario: Scenario) -> str:
        bumps = tuple(
            (float(b[0]), float(b[1]), float(b[2]))
            for b in scenario.initial_state["terrain_bumps"]
        )
        return build_walker_xml(
            WalkerSceneParams(
                torso_mass=float(scenario.physics_params["mass:torso"]),
                foot_friction=float(scenario.physics_params["foot_friction"]),
                terrain_bumps=bumps,
            )
        )

    def _get_initial_qpos_qvel(
        self,
        scenario: Scenario,
    ) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
        qpos = np.asarray(scenario.initial_state["qpos"], dtype=np.float64)
        # Adjust rootz slightly so feet start resting comfortably on flat ground
        # Nominal torso z = 0.36, leg height = -0.03 - 0.16*cos(0.35) - 0.16*cos(-0.35) = -0.330 -> foot center at 0.030 - radius 0.026 -> 0.004
        return qpos, np.zeros(self.backend.nv, dtype=np.float64)

    def _action_to_ctrl(self, action: NDArray[np.float64], state: PhysicsState) -> NDArray[np.float64]:
        return np.clip(action, -1.0, 1.0).astype(np.float64)

    def _get_documented_observation(self, state: PhysicsState) -> NDArray[np.float64]:
        assert self._scenario is not None
        torso_z = float(state.body_xpos["torso"][2])
        pitch = float(state.qpos[2])
        vx = float(state.qvel[0])
        vz = float(state.qvel[1])
        pitch_vel = float(state.qvel[2])
        joint_pos = state.qpos[3:11]
        joint_vel = state.qvel[3:11]

        foot_names = ("foot_geom_fl", "foot_geom_fr", "foot_geom_bl", "foot_geom_br")
        contacts = np.array(
            [1.0 if any(fn in (c.geom1, c.geom2) for c in state.contacts) else 0.0 for fn in foot_names],
            dtype=np.float64,
        )
        target_vel = np.array([float(self._scenario.goal_spec["target_velocity"])], dtype=np.float64)

        return np.concatenate(
            [
                np.array([torso_z, pitch, vx, vz, pitch_vel], dtype=np.float64),
                joint_pos,
                joint_vel,
                contacts,
                target_vel,
            ]
        ).astype(np.float64)

    def _compute_step_reward(
        self,
        prev_state: PhysicsState,
        next_state: PhysicsState,
        action: NDArray[np.float64],
    ) -> float:
        assert self._scenario is not None
        # Fallen or stationary robot CANNOT earn locomotion reward
        if is_walker_fallen(next_state):
            return 0.0

        vx = float(next_state.qvel[0])
        dx = float(next_state.body_xpos["torso"][0] - prev_state.body_xpos["torso"][0])
        target_vel = float(self._scenario.goal_spec["target_velocity"])

        if self.reward_mode == "sparse":
            return 1.0 if (vx >= 0.7 * target_vel and dx > 0.0) else 0.0

        # Strictly zero locomotion reward when stationary or moving backward
        if vx <= 0.05 or dx <= 0.0:
            loco_r = 0.0
        else:
            vel_err = abs(vx - target_vel)
            loco_r = float(math.exp(-2.0 * vel_err)) * float(min(1.0, vx / max(target_vel, 0.1)))

        energy_pen = -0.05 * float(np.mean(action**2))
        # Upright bonus only scales locomotion when actually moving forward
        upright_factor = max(0.0, 1.0 - abs(float(next_state.qpos[2])) / FALL_PITCH_RAD)
        # Ensure stationary robot gets <= 0 reward (cannot earn positive reward by standing still)
        if loco_r == 0.0:
            return float(np.clip(energy_pen, -1.0, 0.0))
        return float(np.clip(loco_r * upright_factor + energy_pen, -1.0, 1.5))

    def _check_termination(self, state: PhysicsState) -> tuple[bool, str | None]:
        if not (np.all(np.isfinite(state.qpos)) and np.all(np.isfinite(state.qvel))):
            return True, "numerical_instability"
        if is_walker_fallen(state):
            return True, "fall"
        return False, None

    @property
    def nominal_torso_height(self) -> float:
        return TORSO_INIT_Z
