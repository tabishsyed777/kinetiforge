# KinetiForge Independent Scorer Review Pack

Instructions for a second independent reviewer/model:
1. Read the exact scorer source code and public state contracts below.
2. Author 30 NEW wrong-but-plausible (`expected_success: false`) and 30 NEW correct-but-different (`expected_success: true`) test cases per environment as JSON files under `audit/mutants_independent/<EnvName>.json`.
3. Run `/tmp/kf_qa_venv/bin/python audit/eval_independent_mutants.py` to compute false-accept and false-reject rates.

## JSON Schema (`audit/mutants_independent/<EnvName>.json`)
```json
[
  {"case_id": "arm_wrong_01", "difficulty": 2, "seed": 0, "qpos": [...], "qvel": [...], "sim_time": 1.0, "excessive_force_steps": 0, "fall_events": 0, "expected_success": false, "rationale": "..."}
]
```

## Exact Scorer Source Code
### `ArmPickPlaceScorer`
```python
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

```

### `classify_peg_state`
```python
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

```

### `PegInsertScorer`
```python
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

```

### `is_walker_fallen`
```python
def is_walker_fallen(state: PhysicsState) -> bool:
    """Detect fall strictly from torso world height and pitch angle."""
    torso_z = float(state.body_xpos["torso"][2])
    # rooty pitch is qpos[2]
    pitch = float(state.qpos[2])
    return torso_z < FALL_HEIGHT_Z or abs(pitch) > FALL_PITCH_RAD

```

### `WalkerScorer`
```python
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

```

### `is_quad_crashed`
```python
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

```

### `QuadHoverScorer`
```python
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

```
