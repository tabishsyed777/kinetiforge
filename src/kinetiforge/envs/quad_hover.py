"""QuadHoverEnv: 6-DOF quadrotor hover and waypoint tracking with wind gusts and payload."""

from __future__ import annotations

import math
from typing import Any, Literal

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from kinetiforge.assets.quad_hover import (
    CEILING_MAX_Z,
    CRASH_MIN_Z,
    MAX_THRUST,
    NOMINAL_MASS,
    QuadSceneParams,
    build_quad_hover_xml,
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


def is_quad_crashed(state: PhysicsState) -> bool:
    """Detect ground crash, ceiling escape, or inverted attitude flip."""
    pos = state.body_xpos["quad"]
    z = float(pos[2])
    if z <= CRASH_MIN_Z or z >= CEILING_MAX_Z:
        return True
    if float(np.hypot(pos[0], pos[1])) > 6.0:
        return True
    # Body +Z axis in world frame from quaternion (w, x, y, z)
    w, x, y, z_q = (float(v) for v in state.body_xquat["quad"])
    body_z_world_z = 1.0 - 2.0 * (x * x + y * y)
    if body_z_world_z < 0.15:
        return True
    # Ground contact check
    return any("ground" in (c.geom1, c.geom2) for c in state.contacts)


class QuadHoverGenerator:
    """Deterministic generator for QuadHoverEnv across difficulties 1..5 and splits."""

    def get_spec(self, split: Split, difficulty: Difficulty) -> RandomizationSpec:
        return build_standard_split_spec(split, difficulty)

    def generate(self, seed: int, difficulty: Difficulty, split: Split = Split.TRAIN) -> Scenario:
        spec = self.get_spec(split, difficulty)
        rng = make_isolated_rng("QuadHoverEnv", split, difficulty, seed)

        payload_mass = float((rng.uniform(*spec.mass_scale_range) - 0.75) * 0.45)
        payload_mass = max(0.0, payload_mass)
        total_mass = NOMINAL_MASS + payload_mass

        n_waypoints = 1 if difficulty == 1 else (2 if difficulty <= 3 else 3)
        wp_radius = 0.20 + 0.25 * (difficulty - 1)
        waypoints: list[list[float]] = []
        for i in range(n_waypoints):
            if i == 0 and difficulty == 1:
                wx = float(rng.uniform(-0.25, 0.25))
                wy = float(rng.uniform(-0.25, 0.25))
                wz = float(rng.uniform(1.05, 1.45))
            else:
                wx = float(rng.uniform(-wp_radius, wp_radius))
                wy = float(rng.uniform(-wp_radius, wp_radius))
                wz = float(rng.uniform(0.95, 1.75))
            waypoints.append([wx, wy, wz])

        wind_amp = 0.20 * (difficulty - 1) * (1.5 if split == Split.OOD else 1.0)
        wind_dir = float(rng.uniform(0.0, 2.0 * math.pi))
        noise_std = float(rng.uniform(*spec.noise_std_range))

        init_x = float(rng.uniform(-0.15, 0.15))
        init_y = float(rng.uniform(-0.15, 0.15))
        init_z = float(rng.uniform(1.05, 1.35))

        return Scenario(
            env_id="QuadHoverEnv",
            split=split,
            difficulty=difficulty,
            seed=seed,
            physics_params={
                "mass:quad": total_mass,
                "payload_mass": payload_mass,
                "wind_amp": wind_amp,
                "wind_dir": wind_dir,
            },
            initial_state={
                "pos": [init_x, init_y, init_z],
                "quat": [1.0, 0.0, 0.0, 0.0],
            },
            goal_spec={
                "waypoints": waypoints,
                "wp_tol": max(0.14, 0.22 - 0.015 * (difficulty - 1)),
            },
            noise_spec={
                "default_std": noise_std,
            },
        )


class QuadHoverScorer:
    """Physics-only Scorer measuring waypoint error, crash flag, and energy use."""

    def __init__(self) -> None:
        self._waypoints: list[NDArray[np.float64]] = []
        self._wp_tol = 0.18
        self._wp_idx = 0
        self._wp_errors: list[float] = []
        self._energy_use = 0.0
        self._crashed = False
        self._dwell_steps = 0

    def reset(self, scenario: Scenario, initial_state: PhysicsState) -> None:
        self._waypoints = [np.asarray(w, dtype=np.float64) for w in scenario.goal_spec["waypoints"]]
        self._wp_tol = float(scenario.goal_spec["wp_tol"])
        self._wp_idx = 0
        self._wp_errors.clear()
        self._energy_use = 0.0
        self._crashed = False
        self._dwell_steps = 0

    def active_waypoint(self) -> NDArray[np.float64]:
        return self._waypoints[min(self._wp_idx, len(self._waypoints) - 1)]

    def remaining_fraction(self) -> float:
        return float(max(0, len(self._waypoints) - self._wp_idx) / max(1, len(self._waypoints)))

    def observe_step(
        self,
        step_idx: int,
        state: PhysicsState,
        action: NDArray[np.float64],
        safety_events: list[SafetyViolation],
    ) -> None:
        if is_quad_crashed(state):
            self._crashed = True

        pos = state.body_xpos["quad"]
        target = self.active_waypoint()
        err = float(np.linalg.norm(pos - target))
        self._wp_errors.append(err)

        if err <= self._wp_tol:
            self._dwell_steps += 1
            if self._dwell_steps >= 6 and self._wp_idx < len(self._waypoints) - 1:
                self._wp_idx += 1
                self._dwell_steps = 0
        else:
            self._dwell_steps = 0

        # Control effort proxy: normalized thrust + torques
        thrust_norm = float(state.ctrl[0] / MAX_THRUST) if state.ctrl.size >= 1 else 0.0
        torque_norm = float(np.sum(state.ctrl[1:] ** 2)) if state.ctrl.size >= 4 else 0.0
        self._energy_use += (thrust_norm**2 + 0.1 * torque_norm) * 0.01

    def finalize(self, final_state: PhysicsState, safety_report: SafetyReport) -> ScoreResult:
        if is_quad_crashed(final_state):
            self._crashed = True

        pos = final_state.body_xpos["quad"]
        final_wp = self._waypoints[-1]
        final_err = float(np.linalg.norm(pos - final_wp))
        mean_err = float(np.mean(self._wp_errors)) if self._wp_errors else final_err
        all_reached = (self._wp_idx == len(self._waypoints) - 1) and (final_err <= self._wp_tol)

        if self._crashed:
            success = False
            score = 0.0
            failure_mode: str | None = "crashed"
        else:
            success = bool(all_reached)
            wp_prog = (self._wp_idx + float(math.exp(-2.5 * final_err))) / len(self._waypoints)
            track_score = float(math.exp(-2.0 * mean_err))
            energy_pen = float(np.clip(self._energy_use / 15.0, 0.0, 0.15))
            score = float(np.clip(0.55 * wp_prog + 0.45 * track_score - energy_pen, 0.0, 1.0))
            failure_mode = None if success else "waypoint_missed"

        return ScoreResult(
            success=success,
            score=score,
            metrics={
                "final_wp_error": final_err,
                "mean_wp_error": mean_err,
                "waypoints_completed": float(self._wp_idx + (1 if all_reached else 0)),
                "total_waypoints": float(len(self._waypoints)),
                "energy_use": self._energy_use,
                "crashed": 1.0 if self._crashed else 0.0,
            },
            safety=safety_report,
            failure_mode=failure_mode,
        )


class QuadHoverEnv(BaseRobotEnv):
    """6-DOF quadrotor hover and waypoint tracking environment."""

    # Observation (20 floats):
    #   [0:3]   quad world position (x, y, z)
    #   [3:7]   quad quaternion (w, x, y, z)
    #   [7:10]  world linear velocity (vx, vy, vz)
    #   [10:13] body angular velocity (wx, wy, wz)
    #   [13:16] active target waypoint (wx, wy, wz)
    #   [16:19] position error (target - pos)
    #   [19]    remaining waypoint fraction
    OBS_DIM = 20

    def __init__(
        self,
        difficulty: Difficulty = 1,
        split: Split = Split.TRAIN,
        max_steps: int = 340,
        frame_skip: int = 5,
        reward_mode: Literal["dense", "sparse"] = "dense",
        action_mode: Literal["clip", "reject"] = "clip",
        render_mode: str | None = None,
        backend: PhysicsBackend | None = None,
        **kwargs: Any,
    ) -> None:
        self._quad_scorer = QuadHoverScorer()
        super().__init__(
            env_id="QuadHoverEnv",
            backend=backend or MuJoCoBackend(),
            generator=QuadHoverGenerator(),
            scorer=self._quad_scorer,
            safety_config=SafetyConfig(
                joint_limit_margin=0.05,
                torque_saturation_ratio=0.995,
                max_contact_force=300.0,
                max_penetration_depth=0.03,
                robot_body_prefixes=("quad",),
                check_self_collision=False,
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
        # Actions: [thrust_norm, roll_torque, pitch_torque, yaw_torque] in [-1, 1]
        # Note: action[0] <= -0.6 yields 0.0 thrust (free fall); action[0] = 0 yields < 1.0*m*g
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float64)
        self.observation_space = gym.spaces.Box(low=-50.0, high=50.0, shape=(self.OBS_DIM,), dtype=np.float64)

    def _build_scenario_xml(self, scenario: Scenario) -> str:
        wps = tuple((float(w[0]), float(w[1]), float(w[2])) for w in scenario.goal_spec["waypoints"])
        return build_quad_hover_xml(
            QuadSceneParams(
                total_mass=float(scenario.physics_params["mass:quad"]),
                waypoints=wps,
            )
        )

    def _get_initial_qpos_qvel(
        self,
        scenario: Scenario,
    ) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
        pos = scenario.initial_state["pos"]
        quat = scenario.initial_state["quat"]
        qpos = np.array(
            [pos[0], pos[1], pos[2], quat[0], quat[1], quat[2], quat[3]],
            dtype=np.float64,
        )
        return qpos, np.zeros(self.backend.nv, dtype=np.float64)

    def _apply_step_disturbance(self, step_idx: int, scenario: Scenario) -> None:
        wind_amp = float(scenario.physics_params["wind_amp"])
        if wind_amp <= 0.0:
            return
        wind_dir = float(scenario.physics_params["wind_dir"])
        t = step_idx * 0.01
        # Smooth + gusting lateral/vertical wind profile
        gust = 0.65 + 0.35 * math.sin(1.7 * t + scenario.seed)
        fx = wind_amp * gust * math.cos(wind_dir + 0.3 * math.sin(0.9 * t))
        fy = wind_amp * gust * math.sin(wind_dir + 0.3 * math.sin(0.9 * t))
        fz = 0.25 * wind_amp * math.sin(2.3 * t + 0.5 * scenario.seed)
        self.backend.set_external_wrench(
            "quad",
            np.array([fx, fy, fz], dtype=np.float64),
            np.zeros(3, dtype=np.float64),
        )

    def _action_to_ctrl(self, action: NDArray[np.float64], state: PhysicsState) -> NDArray[np.float64]:
        # Map action[0] in [-1, 1]: <= -0.6 -> 0.0 N (free fall), +1.0 -> MAX_THRUST
        thrust_frac = float(np.clip((action[0] + 0.6) / 1.6, 0.0, 1.0))
        thrust = thrust_frac * MAX_THRUST
        tx = float(action[1]) * 1.8
        ty = float(action[2]) * 1.8
        tz = float(action[3]) * 0.8
        return np.array([thrust, tx, ty, tz], dtype=np.float64)

    def _get_documented_observation(self, state: PhysicsState) -> NDArray[np.float64]:
        pos = state.body_xpos["quad"]
        quat = state.body_xquat["quad"]
        lin_vel = state.qvel[:3]
        ang_vel = state.qvel[3:6]
        target = self._quad_scorer.active_waypoint()
        err = target - pos
        rem = np.array([self._quad_scorer.remaining_fraction()], dtype=np.float64)
        return np.concatenate([pos, quat, lin_vel, ang_vel, target, err, rem]).astype(np.float64)

    def _compute_step_reward(
        self,
        prev_state: PhysicsState,
        next_state: PhysicsState,
        action: NDArray[np.float64],
    ) -> float:
        assert self._scenario is not None
        if is_quad_crashed(next_state):
            return -1.0 if self.reward_mode == "dense" else 0.0

        pos = next_state.body_xpos["quad"]
        target = self._quad_scorer.active_waypoint()
        err = float(np.linalg.norm(pos - target))
        wp_tol = float(self._scenario.goal_spec["wp_tol"])

        if self.reward_mode == "sparse":
            return 1.0 if err <= wp_tol else 0.0

        track_r = 1.0 - float(np.tanh(1.5 * err))
        # Subtract baseline at stationary origin if far; actually penalize error & effort cleanly
        err_pen = -0.8 * float(np.tanh(1.5 * err))
        hover_bonus = 0.8 if err <= wp_tol else 0.0
        act_pen = -0.04 * float(np.mean(action[1:] ** 2))
        _ = track_r
        return float(np.clip(err_pen + hover_bonus + act_pen, -1.5, 1.5))

    def _check_termination(self, state: PhysicsState) -> tuple[bool, str | None]:
        if not (np.all(np.isfinite(state.qpos)) and np.all(np.isfinite(state.qvel))):
            return True, "numerical_instability"
        if is_quad_crashed(state):
            return True, "crash"
        return False, None
