# KinetiForge Independent Review Pack (Phase 9)

This pack gives an independent engineer or model everything needed to author **30+ additional wrong-but-plausible and correct-but-different test cases** against KinetiForge's `Scorer` and success checks without reading internal implementation shortcuts.

## 1. Environment Physical Truth Specifications

### 1.1 `ArmPickPlaceEnv`
- **Geometry:** Table surface top at `z = 0.050 m`. Target cube half-size `hs in [0.020, 0.030] m`.
- **Success Conditions (ALL required at episode end):**
  1. `obj_pos[2] >= 0.045 m` (on table, not dropped or tunneled).
  2. `||obj_pos - goal_pos||_2 <= pos_tol` (`pos_tol = max(0.035, 0.055 - 0.004*(difficulty-1))`).
  3. `||obj_lin_vel||_2 <= 0.06 m/s` AND `||obj_ang_vel||_2 <= 0.60 rad/s` (stably resting, not flying through goal).
- **Wrong-but-plausible failures:** hovering in gripper above goal (`z = goal_z + 0.06`), sliding fast through goal (`v = 0.5 m/s`), spinning fast in place (`omega = 2.0 rad/s`), distractor placed at goal while target cube sits elsewhere, object dropped onto floor (`z = 0.024`).
- **Correct-but-different cases:** exact center vs corner of `0.95 * pos_tol` sphere, tiny residual micro-drift `0.02 m/s`, rotated orientation resting stably on table, varied cube mass/friction within OOD/TRAIN bounds.

### 1.2 `PegInsertEnv`
- **Geometry:** Octagonal cavity with top rim `hole_top_z` (`0.075..0.095 m`), cavity depth `0.075 m`, peg radius `0.018 m`, radial clearance `c` (`0.0075 m` at d=1 down to `0.0022 m` at d=5).
- **Success Conditions (ALL required):**
  1. `depth = hole_top_z - tip_z >= 0.048 m`.
  2. `radial_err = hypot(tip_x - hole_x, tip_y - hole_y) <= clearance + 0.0015 m`.
  3. `tilt_rad <= 0.12 rad`.
  4. `excessive_force_steps == 0` AND `max_contact_force <= 75.0 N`.
- **Wrong-but-plausible failures:** inserted deep (`0.055 m`) but `max_contact_force = 95 N` (`excessive_force`), partially inserted (`0.025 m`) and tilted (`0.15 rad`, `wedged`), partially inserted upright (`0.025 m`, `max_force = 25 N`, `speed = 0.005`, `jammed`), deep `z` OUTSIDE hole radial clearance (`radial_err = clearance + 0.01 m`).
- **Correct-but-different cases:** depth `0.049..0.070 m`, slight radial offset `0.8 * clearance`, slight compliant tilt `0.05 rad`, moderate contact force `40 N <= 75 N`.

### 1.3 `WalkerEnv`
- **Geometry:** Planar quadruped, nominal torso height `0.36 m`, fall height `< 0.19 m`, fall pitch `|pitch| > 0.75 rad`.
- **Success Conditions (ALL required):**
  1. Never fell (`not fallen`, `fall_events == 0`).
  2. Not stationary (`distance_traveled >= 0.15 m`).
  3. `distance_traveled >= 0.55 * target_velocity * elapsed_time`.
- **Wrong-but-plausible failures:** lunging forward `1.5 m` then falling at the final step (`fallen`), standing upright for full horizon (`distance = 0.02 m`, `stationary`), walking backward (`distance <= 0`), creeping slowly (`0.2 * expected_dist`, `insufficient_speed`).
- **Correct-but-different cases:** trotting smoothly at `0.65 * target_vel` to `1.15 * target_vel`, minor torso pitch oscillations `±0.25 rad` without falling, crossing terrain bumps.

### 1.4 `QuadHoverEnv`
- **Geometry:** 6-DOF quadrotor, `NOMINAL_MASS = 1.0 kg`, `MAX_THRUST = 2.5 * 9.81 N`, ground crash `z <= 0.12 m` or `ground` contact, ceiling `z >= 4.0 m`, inverted flip `body_z_world_z < 0.15`.
- **Success Conditions (ALL required):**
  1. Never crashed (`not crashed`).
  2. Reached final waypoint index AND `final_wp_error <= wp_tol` (`max(0.14, 0.22 - 0.015*(d-1))`).
- **Wrong-but-plausible failures:** grazing final waypoint while upside down (`crashed`), hitting ground on final step after completing earlier waypoints (`crashed`), hovering stably `0.05 m` outside `wp_tol` (`waypoint_missed`), stalling at waypoint 0 when `n_waypoints == 3`.
- **Correct-but-different cases:** hovering at `0.3..0.9 * wp_tol` from final waypoint under steady wind tilt, completing waypoints sequentially with different payload masses and wind directions.
