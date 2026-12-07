"""Per-step safety monitoring and physical sanity verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from kinetiforge.core.backend import PhysicsBackend
from kinetiforge.core.types import PhysicsState

ViolationKind = Literal[
    "joint_limit",
    "torque_saturation",
    "self_collision",
    "excessive_contact_force",
    "fall",
    "excessive_penetration",
    "numerical_nan_inf",
]


@dataclass(frozen=True)
class SafetyConfig:
    """Thresholds for physical safety monitoring."""

    joint_limit_margin: float = 0.01  # rad or m beyond limit
    torque_saturation_ratio: float = 0.995
    max_contact_force: float = 250.0
    max_penetration_depth: float = 0.025
    robot_body_prefixes: tuple[str, ...] = ("arm_", "link_", "gripper_", "peg", "torso", "thigh", "shin", "foot", "quad")
    check_self_collision: bool = True


@dataclass(frozen=True)
class SafetyViolation:
    """Single safety violation recorded at a simulation step."""

    step: int
    kind: ViolationKind
    magnitude: float
    limit: float
    detail: str


@dataclass(frozen=True)
class SafetyReport:
    """Aggregated episode safety summary kept distinct from task success and reward."""

    total_violations: int
    joint_limit_hits: int
    torque_saturation_steps: int
    self_collision_steps: int
    excessive_force_steps: int
    fall_events: int
    penetration_violations: int
    nan_inf_detected: bool
    max_contact_force: float
    max_penetration_depth: float
    events: tuple[SafetyViolation, ...] = field(default_factory=tuple)


class SafetyMonitor:
    """Tracks physical safety constraints step-by-step independently of reward."""

    def __init__(self, config: SafetyConfig | None = None) -> None:
        self.config = config or SafetyConfig()
        self._events: list[SafetyViolation] = []
        self._joint_hits = 0
        self._torque_sat_steps = 0
        self._self_collision_steps = 0
        self._excessive_force_steps = 0
        self._fall_events = 0
        self._penetration_violations = 0
        self._nan_inf = False
        self._max_force = 0.0
        self._max_pen = 0.0

    def reset(self) -> None:
        self._events.clear()
        self._joint_hits = 0
        self._torque_sat_steps = 0
        self._self_collision_steps = 0
        self._excessive_force_steps = 0
        self._fall_events = 0
        self._penetration_violations = 0
        self._nan_inf = False
        self._max_force = 0.0
        self._max_pen = 0.0

    def record_fall(self, step_idx: int, detail: str, magnitude: float = 1.0, limit: float = 0.0) -> SafetyViolation:
        v = SafetyViolation(
            step=step_idx,
            kind="fall",
            magnitude=magnitude,
            limit=limit,
            detail=detail,
        )
        self._events.append(v)
        self._fall_events += 1
        return v

    def check_step(
        self,
        step_idx: int,
        state: PhysicsState,
        backend: PhysicsBackend,
        cfg: SafetyConfig | None = None,
    ) -> list[SafetyViolation]:
        c = cfg or self.config
        step_events: list[SafetyViolation] = []

        # 1. Numerical sanity (NaN / Inf)
        if not (
            np.all(np.isfinite(state.qpos))
            and np.all(np.isfinite(state.qvel))
            and np.all(np.isfinite(state.ctrl))
        ):
            self._nan_inf = True
            step_events.append(
                SafetyViolation(
                    step=step_idx,
                    kind="numerical_nan_inf",
                    magnitude=float("inf"),
                    limit=0.0,
                    detail="Non-finite value detected in simulator state or control",
                )
            )

        # 2. Joint limits
        j_low, j_high, j_limited = backend.get_joint_limits()
        j_qpos_idx = backend.get_joint_qpos_indices()
        for j_idx, is_lim in enumerate(j_limited):
            if not is_lim:
                continue
            q_idx = int(j_qpos_idx[j_idx])
            if q_idx >= state.qpos.shape[0]:
                continue
            val = float(state.qpos[q_idx])
            lo, hi = float(j_low[j_idx]), float(j_high[j_idx])
            if val < lo - c.joint_limit_margin or val > hi + c.joint_limit_margin:
                self._joint_hits += 1
                excess = max(lo - val, val - hi)
                step_events.append(
                    SafetyViolation(
                        step=step_idx,
                        kind="joint_limit",
                        magnitude=excess,
                        limit=c.joint_limit_margin,
                        detail=f"Joint {j_idx} pos {val:.4f} outside [{lo:.4f}, {hi:.4f}]",
                    )
                )

        # 3. Actuator torque / control saturation
        u_low, u_high, u_limited = backend.get_actuator_limits()
        sat_detected = False
        for u_idx, is_lim in enumerate(u_limited):
            if not is_lim or u_idx >= state.ctrl.shape[0]:
                continue
            lo, hi = float(u_low[u_idx]), float(u_high[u_idx])
            half_span = 0.5 * (hi - lo)
            mid = 0.5 * (hi + lo)
            if half_span > 0.0 and abs(float(state.ctrl[u_idx]) - mid) >= c.torque_saturation_ratio * half_span:
                sat_detected = True
                break
        if sat_detected:
            self._torque_sat_steps += 1
            step_events.append(
                SafetyViolation(
                    step=step_idx,
                    kind="torque_saturation",
                    magnitude=1.0,
                    limit=c.torque_saturation_ratio,
                    detail="Actuator control saturated at limit",
                )
            )

        # 4. Contacts: penetration, excessive force, self-collision
        excessive_force_hit = False
        penetration_hit = False
        self_coll_hit = False

        for contact in state.contacts:
            total_force = float(np.hypot(contact.normal_force, contact.tangent_force))
            self._max_force = max(self._max_force, total_force)
            self._max_pen = max(self._max_pen, contact.penetration_depth)

            if total_force > c.max_contact_force and not excessive_force_hit:
                excessive_force_hit = True
                self._excessive_force_steps += 1
                step_events.append(
                    SafetyViolation(
                        step=step_idx,
                        kind="excessive_contact_force",
                        magnitude=total_force,
                        limit=c.max_contact_force,
                        detail=f"Contact force {total_force:.2f}N between {contact.body1} and {contact.body2}",
                    )
                )

            if contact.penetration_depth > c.max_penetration_depth and not penetration_hit:
                penetration_hit = True
                self._penetration_violations += 1
                step_events.append(
                    SafetyViolation(
                        step=step_idx,
                        kind="excessive_penetration",
                        magnitude=contact.penetration_depth,
                        limit=c.max_penetration_depth,
                        detail=f"Penetration {contact.penetration_depth:.4f}m ({contact.geom1}/{contact.geom2})",
                    )
                )

            if c.check_self_collision and not self_coll_hit:
                b1_robot = contact.body1.startswith(c.robot_body_prefixes)
                b2_robot = contact.body2.startswith(c.robot_body_prefixes)
                if b1_robot and b2_robot and contact.body1 != contact.body2 and total_force > 1.0:
                    self_coll_hit = True
                    self._self_collision_steps += 1
                    step_events.append(
                        SafetyViolation(
                            step=step_idx,
                            kind="self_collision",
                            magnitude=total_force,
                            limit=1.0,
                            detail=f"Self-collision {contact.body1} <-> {contact.body2}",
                        )
                    )

        self._events.extend(step_events)
        return step_events

    def build_report(self) -> SafetyReport:
        return SafetyReport(
            total_violations=len(self._events),
            joint_limit_hits=self._joint_hits,
            torque_saturation_steps=self._torque_sat_steps,
            self_collision_steps=self._self_collision_steps,
            excessive_force_steps=self._excessive_force_steps,
            fall_events=self._fall_events,
            penetration_violations=self._penetration_violations,
            nan_inf_detected=self._nan_inf,
            max_contact_force=self._max_force,
            max_penetration_depth=self._max_pen,
            events=tuple(self._events),
        )
