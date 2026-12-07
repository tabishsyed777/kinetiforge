"""PegInsertEnv: contact-rich peg-in-hole assembly with jam/wedge classification and force safety."""

from __future__ import annotations

import math
from typing import Any, Literal

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from kinetiforge.assets.peg_insert import (
    HOLE_CAVITY_DEPTH,
    PEG_LENGTH,
    PEG_RADIUS,
    PegSceneParams,
    build_peg_insert_xml,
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


def classify_peg_state(
    *,
    depth: float,
    radial_err: float,
    tilt_rad: float,
    speed: float,
    max_contact_force: float,
    clearance: float,
    depth_threshold: float,
    force_limit: float,
    excessive_force_steps: int,
) -> tuple[bool, str | None]:
    """Classify terminal peg-in-hole state into success, wedged, jammed, excessive_force, or missed_hole."""
    vals = (depth, radial_err, tilt_rad, speed, max_contact_force, clearance, depth_threshold, force_limit)
    if any(isinstance(v, bool) or not math.isfinite(float(v)) for v in vals) or isinstance(excessive_force_steps, bool):
        return False, "invalid_non_finite"

    inside_radial = radial_err <= (clearance + 0.0015)

    if excessive_force_steps > 0 or max_contact_force > force_limit:
        return False, "excessive_force"

    if depth >= depth_threshold and inside_radial and tilt_rad <= 0.12:
        return True, None

    # Inside/partially engaged with cavity
    if depth > 0.004:
        if tilt_rad > 0.075 and (max_contact_force > 8.0 or speed < 0.03):
            return False, "wedged"
        if max_contact_force > 12.0 or speed < 0.03:
            return False, "jammed"
        return False, "partial_insertion"

    return False, "missed_hole"


class PegInsertGenerator:
    """Deterministic generator for PegInsertEnv across difficulties 1..5 and splits."""

    def get_spec(self, split: Split, difficulty: Difficulty) -> RandomizationSpec:
        return build_standard_split_spec(split, difficulty)

    def generate(self, seed: int, difficulty: Difficulty, split: Split = Split.TRAIN) -> Scenario:
        spec = self.get_spec(split, difficulty)
        rng = make_isolated_rng("PegInsertEnv", split, difficulty, seed)

        clearance_by_diff = {1: 0.0075, 2: 0.0058, 3: 0.0044, 4: 0.0032, 5: 0.0022}
        clearance = clearance_by_diff[difficulty]
        if split == Split.OOD:
            clearance = max(0.0018, clearance - 0.0005)

        hole_x = float(rng.uniform(-0.045, 0.045))
        hole_y = float(rng.uniform(-0.045, 0.045))
        hole_top_z = float(rng.uniform(0.075, 0.095))

        peg_mass = float(rng.uniform(*spec.mass_scale_range) * 0.30)
        peg_friction = float(rng.uniform(*spec.friction_range))
        hole_friction = float(rng.uniform(*spec.friction_range))
        noise_std = float(rng.uniform(*spec.noise_std_range))

        # Nominal hole estimate has small uncertainty scaling with difficulty
        est_err = 0.002 + 0.0012 * (difficulty - 1)
        nom_hx = hole_x + float(rng.uniform(-est_err, est_err))
        nom_hy = hole_y + float(rng.uniform(-est_err, est_err))

        init_px = float(rng.uniform(-0.04, 0.04))
        init_py = float(rng.uniform(-0.04, 0.04))
        init_pz = float(rng.uniform(-0.01, 0.015))
        init_rx = float(rng.uniform(-0.03, 0.03))
        init_ry = float(rng.uniform(-0.03, 0.03))

        return Scenario(
            env_id="PegInsertEnv",
            split=split,
            difficulty=difficulty,
            seed=seed,
            physics_params={
                "mass:peg_body": peg_mass,
                "friction_slide:peg_geom": peg_friction,
                "hole_friction": hole_friction,
                "clearance": clearance,
            },
            initial_state={
                "peg_qpos": [init_px, init_py, init_pz, init_rx, init_ry],
                "hole_pos": [hole_x, hole_y, hole_top_z],
            },
            goal_spec={
                "hole_pos": [hole_x, hole_y, hole_top_z],
                "nominal_hole_pos": [nom_hx, nom_hy, hole_top_z],
                "clearance": clearance,
                "depth_threshold": 0.048,
                "force_limit": 75.0,
            },
            noise_spec={
                "default_std": noise_std * 0.12,
            },
        )


class PegInsertScorer:
    """Physics-only Scorer for PegInsertEnv checking depth, clearance, force limit, and jam/wedge."""

    def __init__(self) -> None:
        self._hole_pos = np.zeros(3, dtype=np.float64)
        self._clearance = 0.005
        self._depth_threshold = 0.048
        self._force_limit = 75.0
        self._max_depth = 0.0
        self._max_force = 0.0

    def reset(self, scenario: Scenario, initial_state: PhysicsState) -> None:
        self._hole_pos = np.asarray(scenario.goal_spec["hole_pos"], dtype=np.float64)
        self._clearance = float(scenario.goal_spec["clearance"])
        self._depth_threshold = float(scenario.goal_spec["depth_threshold"])
        self._force_limit = float(scenario.goal_spec["force_limit"])
        self._max_depth = 0.0
        self._max_force = 0.0

    def observe_step(
        self,
        step_idx: int,
        state: PhysicsState,
        action: NDArray[np.float64],
        safety_events: list[SafetyViolation],
    ) -> None:
        tip = state.site_xpos["peg_tip_site"]
        depth = float(self._hole_pos[2] - tip[2])
        self._max_depth = max(self._max_depth, depth)
        for c in state.contacts:
            if "peg" in c.geom1 or "peg" in c.geom2:
                f = float(np.hypot(c.normal_force, c.tangent_force))
                self._max_force = max(self._max_force, f)

    def finalize(self, final_state: PhysicsState, safety_report: SafetyReport) -> ScoreResult:
        tip = final_state.site_xpos["peg_tip_site"]
        top = final_state.site_xpos["peg_top_site"]
        depth = float(self._hole_pos[2] - tip[2])
        radial_err = float(np.hypot(tip[0] - self._hole_pos[0], tip[1] - self._hole_pos[1]))

        axis = top - tip
        axis_norm = float(np.linalg.norm(axis))
        cos_tilt = float(np.clip(axis[2] / max(axis_norm, 1e-8), -1.0, 1.0))
        tilt_rad = float(np.arccos(cos_tilt))

        peg_speed = float(np.linalg.norm(final_state.qvel[:3]))
        max_f = max(self._max_force, safety_report.max_contact_force)

        success, failure_mode = classify_peg_state(
            depth=depth,
            radial_err=radial_err,
            tilt_rad=tilt_rad,
            speed=peg_speed,
            max_contact_force=max_f,
            clearance=self._clearance,
            depth_threshold=self._depth_threshold,
            force_limit=self._force_limit,
            excessive_force_steps=safety_report.excessive_force_steps,
        )

        # Bounded quality score: depth progress + alignment, zeroed on excessive force
        depth_frac = float(np.clip(depth / self._depth_threshold, 0.0, 1.0))
        align_term = float(np.exp(-25.0 * radial_err))
        if failure_mode == "excessive_force":
            score = 0.0
        else:
            score = float(np.clip(0.65 * depth_frac + 0.20 * align_term + (0.15 if success else 0.0), 0.0, 1.0))

        return ScoreResult(
            success=success,
            score=score,
            metrics={
                "final_depth": depth,
                "max_depth": self._max_depth,
                "radial_error": radial_err,
                "tilt_rad": tilt_rad,
                "max_contact_force": max_f,
                "clearance": self._clearance,
                "peg_radius": PEG_RADIUS,
                "hole_depth": HOLE_CAVITY_DEPTH,
                "peg_length": PEG_LENGTH,
            },
            safety=safety_report,
            failure_mode=failure_mode,
        )


class PegInsertEnv(BaseRobotEnv):
    """5-DOF compliant peg-in-hole insertion environment."""

    # Observation (17 floats):
    #   [0:3]   peg tip xyz
    #   [3:5]   peg tilt rx, ry
    #   [5:10]  joint velocities qvel[0:5]
    #   [10:13] sensed contact force vector (Fx, Fy, Fz) on peg
    #   [13:16] nominal hole top xyz estimate
    #   [16]    hole radial clearance
    OBS_DIM = 17

    def __init__(
        self,
        difficulty: Difficulty = 1,
        split: Split = Split.TRAIN,
        max_steps: int = 220,
        frame_skip: int = 6,
        reward_mode: Literal["dense", "sparse"] = "dense",
        action_mode: Literal["clip", "reject"] = "clip",
        render_mode: str | None = None,
        backend: PhysicsBackend | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            env_id="PegInsertEnv",
            backend=backend or MuJoCoBackend(),
            generator=PegInsertGenerator(),
            scorer=PegInsertScorer(),
            safety_config=SafetyConfig(
                joint_limit_margin=0.03,
                torque_saturation_ratio=1.01,
                max_contact_force=75.0,
                max_penetration_depth=0.02,
                robot_body_prefixes=("peg_",),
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
        # Actions: [dx, dy, dz, drx, dry] normalized in [-1, 1]
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(5,), dtype=np.float64)
        self.observation_space = gym.spaces.Box(low=-200.0, high=200.0, shape=(self.OBS_DIM,), dtype=np.float64)
        self._ctrl_low = np.array([-0.15, -0.15, -0.18, -0.5, -0.5], dtype=np.float64)
        self._ctrl_high = np.array([0.15, 0.15, 0.12, 0.5, 0.5], dtype=np.float64)
        self._action_scale = np.array([0.008, 0.008, 0.008, 0.04, 0.04], dtype=np.float64)

    def _build_scenario_xml(self, scenario: Scenario) -> str:
        hx, hy, hz = scenario.goal_spec["hole_pos"]
        return build_peg_insert_xml(
            PegSceneParams(
                hole_pos=(float(hx), float(hy), float(hz)),
                clearance=float(scenario.physics_params["clearance"]),
                peg_friction=float(scenario.physics_params["friction_slide:peg_geom"]),
                hole_friction=float(scenario.physics_params["hole_friction"]),
                peg_mass=float(scenario.physics_params["mass:peg_body"]),
            )
        )

    def _get_initial_qpos_qvel(
        self,
        scenario: Scenario,
    ) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
        qpos = np.asarray(scenario.initial_state["peg_qpos"], dtype=np.float64)
        return qpos, np.zeros(self.backend.nv, dtype=np.float64)

    def _action_to_ctrl(self, action: NDArray[np.float64], state: PhysicsState) -> NDArray[np.float64]:
        target = state.qpos[:5] + action * self._action_scale
        return np.clip(target, self._ctrl_low, self._ctrl_high).astype(np.float64)

    def _compute_peg_wrench(self, state: PhysicsState) -> NDArray[np.float64]:
        wrench = np.zeros(3, dtype=np.float64)
        for c in state.contacts:
            if "peg" in c.geom1 or "peg" in c.geom2:
                sign = 1.0 if "peg" in c.geom2 else -1.0
                n = np.asarray(c.normal, dtype=np.float64)
                wrench += sign * c.normal_force * n
        return wrench

    def _get_documented_observation(self, state: PhysicsState) -> NDArray[np.float64]:
        assert self._scenario is not None
        tip = state.site_xpos["peg_tip_site"]
        tilt = state.qpos[3:5]
        vel = state.qvel[:5]
        ft = self._compute_peg_wrench(state)
        nom_hole = np.asarray(self._scenario.goal_spec["nominal_hole_pos"], dtype=np.float64)
        clearance = np.array([float(self._scenario.goal_spec["clearance"])], dtype=np.float64)
        return np.concatenate([tip, tilt, vel, ft, nom_hole, clearance]).astype(np.float64)

    def _compute_step_reward(
        self,
        prev_state: PhysicsState,
        next_state: PhysicsState,
        action: NDArray[np.float64],
    ) -> float:
        assert self._scenario is not None
        hole_pos = np.asarray(self._scenario.goal_spec["hole_pos"], dtype=np.float64)
        depth_thresh = float(self._scenario.goal_spec["depth_threshold"])
        clearance = float(self._scenario.goal_spec["clearance"])
        force_limit = float(self._scenario.goal_spec["force_limit"])

        tip = next_state.site_xpos["peg_tip_site"]
        depth = float(hole_pos[2] - tip[2])
        radial_err = float(np.hypot(tip[0] - hole_pos[0], tip[1] - hole_pos[1]))
        max_f = max(
            (float(np.hypot(c.normal_force, c.tangent_force)) for c in next_state.contacts if "peg" in c.geom1 or "peg" in c.geom2),
            default=0.0,
        )

        if self.reward_mode == "sparse":
            inserted = depth >= depth_thresh and radial_err <= clearance + 0.0015 and max_f <= force_limit
            return 1.0 if inserted else 0.0

        align_r = -0.6 * float(np.tanh(20.0 * radial_err))
        depth_r = float(np.clip(depth / depth_thresh, -0.5, 1.0))
        force_pen = -0.5 * float(np.tanh(max(0.0, max_f - 25.0) / 30.0))
        act_pen = -0.02 * float(np.mean(action**2))
        return float(np.clip(align_r + depth_r + force_pen + act_pen, -2.0, 2.0))

    def _check_termination(self, state: PhysicsState) -> tuple[bool, str | None]:
        if not (np.all(np.isfinite(state.qpos)) and np.all(np.isfinite(state.qvel))):
            return True, "numerical_instability"
        return False, None
