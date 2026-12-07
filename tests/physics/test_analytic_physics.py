"""Analytic physics validation tests for MuJoCoBackend.

Every test compares simulated trajectories against independent closed-form
analytical solutions and states the exact error tolerance and its mathematical
origin (time discretization order, solver stiffness, finite-amplitude error).
"""

from __future__ import annotations

import math

import numpy as np

from kinetiforge.core.backend import MuJoCoBackend


def test_free_fall_matches_analytic_kinematics() -> None:
    """Verify z(t) = z0 - 0.5 * g * t^2 across multiple checkpoints.

    Tolerance derivation:
      With semi-implicit Euler at dt = 0.001 s over T = 0.5 s, velocity lags/leads
      continuous midpoint by 0.5 * g * dt per step, accumulating position error bounded
      by 0.5 * g * dt * T = 0.5 * 9.81 * 0.001 * 0.5 ~= 2.45e-3 m.
      We assert |z_sim(t) - z_analytic(t)| <= 3.0e-3 m at all checkpoints and
      verify RK4 achieves <= 1.0e-6 m on the identical model.
    """
    g = 9.81
    z0 = 5.0
    dt = 0.001
    checkpoints_s = [0.1, 0.2, 0.3, 0.4, 0.5]

    for integrator, tol in (("Euler", 3.0e-3), ("RK4", 1.0e-6)):
        xml = f"""
        <mujoco>
          <option gravity="0 0 -{g}" timestep="{dt}" integrator="{integrator}"/>
          <worldbody>
            <body name="mass" pos="0 0 {z0}">
              <joint name="z" type="slide" axis="0 0 1" damping="0"/>
              <geom type="sphere" size="0.05" mass="1.0" contype="0" conaffinity="0"/>
            </body>
          </worldbody>
        </mujoco>
        """
        backend = MuJoCoBackend(xml)
        try:
            state = backend.reset()
            for t_target in checkpoints_s:
                steps_needed = round((t_target - state.sim_time) / dt)
                state = backend.step(n_substeps=steps_needed)
                t = state.sim_time
                # Slide joint qpos[0] is displacement from initial body pos z0
                z_sim = z0 + float(state.qpos[0])
                z_analytic = z0 - 0.5 * g * (t**2)
                err = abs(z_sim - z_analytic)
                assert err <= tol, (
                    f"Free fall {integrator} error {err:.6e} > tol {tol:.6e} at t={t:.4f}"
                )
        finally:
            backend.close()


def test_simple_pendulum_small_angle_period() -> None:
    """Verify small-angle simple pendulum period matches T = 2*pi*sqrt(L/g).

    Tolerance derivation:
      Initial angle theta0 = 0.04 rad yields finite-amplitude period correction
      1 + theta0^2 / 16 ~= 1.0001 (1e-4 relative). Linear interpolation of zero-crossings
      at dt = 0.0005 s adds < 1e-4 s error over 3 periods (~6 s). Total relative
      tolerance is set conservatively to 5.0e-4.
    """
    g = 9.81
    length = 1.0
    theta0 = 0.04
    dt = 0.0005
    t_analytic = 2.0 * math.pi * math.sqrt(length / g)

    xml = f"""
    <mujoco>
      <option gravity="0 0 -{g}" timestep="{dt}" integrator="RK4"/>
      <worldbody>
        <body name="bob" pos="0 0 0">
          <joint name="pivot" type="hinge" axis="0 1 0" pos="0 0 0" damping="0"/>
          <geom type="sphere" pos="0 0 -{length}" size="0.02" mass="1.0" contype="0" conaffinity="0"/>
        </body>
      </worldbody>
    </mujoco>
    """
    backend = MuJoCoBackend(xml)
    try:
        state = backend.reset(qpos=np.array([theta0]), qvel=np.array([0.0]))
        prev_theta = float(state.qpos[0])
        prev_t = state.sim_time

        # Detect upward zero crossings (theta crosses from < 0 to >= 0)
        crossings: list[float] = []
        total_steps = int(7.0 / dt)
        for _ in range(total_steps):
            state = backend.step(n_substeps=1)
            cur_theta = float(state.qpos[0])
            cur_t = state.sim_time
            if prev_theta < 0.0 and cur_theta >= 0.0:
                frac = -prev_theta / (cur_theta - prev_theta)
                crossings.append(prev_t + frac * (cur_t - prev_t))
            prev_theta = cur_theta
            prev_t = cur_t

        assert len(crossings) >= 3
        measured_periods = np.diff(crossings)
        mean_period = float(np.mean(measured_periods))
        rel_err = abs(mean_period - t_analytic) / t_analytic
        assert rel_err <= 5.0e-4, f"Relative period error {rel_err:.6e} > 5e-4"
    finally:
        backend.close()


def test_energy_conservation_frictionless_and_damped_decay() -> None:
    """Verify frictionless energy conservation and monotonic decay with joint damping.

    Tolerance derivation:
      - Frictionless RK4 at dt = 0.001 s over 2.0 s: 4th-order energy drift is < 1.0e-5 relative.
      - Damped system (damping = 0.4 N*m*s/rad): numerical step dissipation error is <= 1.0e-9 J,
        so E_{k+1} <= E_k + 1e-9 J must hold at every step and final energy decays below 60% of E0.
    """
    g = 9.81
    dt = 0.001

    def make_xml(damping: float) -> str:
        return f"""
        <mujoco>
          <option gravity="0 0 -{g}" timestep="{dt}" integrator="RK4"/>
          <worldbody>
            <body name="pendulum" pos="0 0 0">
              <joint name="hinge" type="hinge" axis="0 1 0" damping="{damping}"/>
              <geom type="capsule" fromto="0 0 0 0 0 -1.0" size="0.02" mass="1.0" contype="0" conaffinity="0"/>
            </body>
          </worldbody>
        </mujoco>
        """

    # 1. Frictionless conservation
    backend_free = MuJoCoBackend(make_xml(0.0))
    try:
        s0 = backend_free.reset(qpos=np.array([0.6]), qvel=np.array([0.0]))
        e0 = s0.kinetic_energy + s0.potential_energy
        max_rel_drift = 0.0
        for _ in range(2000):
            s = backend_free.step(n_substeps=1)
            e = s.kinetic_energy + s.potential_energy
            max_rel_drift = max(max_rel_drift, abs(e - e0) / abs(e0))
        assert max_rel_drift <= 1.0e-5, f"Relative energy drift {max_rel_drift:.6e} > 1e-5"
    finally:
        backend_free.close()

    # 2. Damped monotonic decay
    backend_damp = MuJoCoBackend(make_xml(0.4))
    try:
        s0 = backend_damp.reset(qpos=np.array([0.6]), qvel=np.array([0.0]))
        # Shift reference potential energy so E is positive relative to bottom equilibrium
        prev_e = s0.kinetic_energy + s0.potential_energy
        e_min_ref = -9.81 * 0.5  # COM at z = -0.5 for uniform rod of length 1m, mass 1kg
        e0_above_eq = prev_e - e_min_ref
        for _ in range(2000):
            s = backend_damp.step(n_substeps=1)
            cur_e = s.kinetic_energy + s.potential_energy
            assert cur_e <= prev_e + 1.0e-9, f"Energy increased with damping: {cur_e} > {prev_e}"
            prev_e = cur_e
        e_final_above_eq = prev_e - e_min_ref
        assert e_final_above_eq < 0.60 * e0_above_eq
    finally:
        backend_damp.close()


def test_elastic_collision_momentum_conservation() -> None:
    """Verify total linear momentum is conserved across a 1D elastic two-body collision.

    Tolerance derivation:
      Zero external horizontal forces and zero joint damping yield exact Newton-pair
      constraint impulses; RK4 at dt = 0.0005 s preserves total momentum m1*v1 + m2*v2
      within 1.0e-6 kg*m/s and matches closed-form post-collision velocities within 1.0e-3 m/s
      (finite contact stiffness residual).
    """
    m1, m2 = 1.0, 2.0
    v1_init, v2_init = 1.5, -0.5
    # Closed-form 1D elastic collision velocities
    v1_exact = ((m1 - m2) * v1_init + 2.0 * m2 * v2_init) / (m1 + m2)
    v2_exact = ((m2 - m1) * v2_init + 2.0 * m1 * v1_init) / (m1 + m2)
    p_exact = m1 * v1_init + m2 * v2_init

    xml = f"""
    <mujoco>
      <option gravity="0 0 0" timestep="0.0005" integrator="RK4"/>
      <worldbody>
        <body name="b1" pos="-0.5 0 0">
          <joint name="x1" type="slide" axis="1 0 0" damping="0"/>
          <geom type="sphere" size="0.1" mass="{m1}" solref="-10000 0" solimp="0.99 0.99 0.001"/>
        </body>
        <body name="b2" pos="0.5 0 0">
          <joint name="x2" type="slide" axis="1 0 0" damping="0"/>
          <geom type="sphere" size="0.1" mass="{m2}" solref="-10000 0" solimp="0.99 0.99 0.001"/>
        </body>
      </worldbody>
    </mujoco>
    """
    backend = MuJoCoBackend(xml)
    try:
        backend.reset(qpos=np.array([0.0, 0.0]), qvel=np.array([v1_init, v2_init]))
        state = backend.step(n_substeps=1200)  # 0.6 s: well past collision
        v1_sim, v2_sim = float(state.qvel[0]), float(state.qvel[1])
        p_sim = m1 * v1_sim + m2 * v2_sim

        assert abs(p_sim - p_exact) <= 1.0e-6
        assert abs(v1_sim - v1_exact) <= 1.0e-3
        assert abs(v2_sim - v2_exact) <= 1.0e-3
    finally:
        backend.close()


def test_timestep_convergence_order() -> None:
    """Verify halving dt reduces trajectory error on a nonlinear pendulum.

    Tolerance derivation:
      Using MuJoCo semi-implicit Euler (1st order in velocity/position coupling),
      comparing T = 1.0 s trajectories at dt in {0.01, 0.005, 0.0025} against a
      fine RK4 reference at dt_ref = 0.00025 s must yield error reduction ratio >= 1.8
      per timestep halving (theoretical asymptotic ratio = 2.0).
    """
    total_time = 1.0

    def run_sim(dt: float, integrator: str) -> np.ndarray:
        xml = f"""
        <mujoco>
          <option gravity="0 0 -9.81" timestep="{dt}" integrator="{integrator}"/>
          <worldbody>
            <body name="pendulum" pos="0 0 0">
              <joint name="hinge" type="hinge" axis="0 1 0" damping="0.1"/>
              <geom type="sphere" pos="0 0 -1.0" size="0.03" mass="1.0" contype="0" conaffinity="0"/>
            </body>
          </worldbody>
        </mujoco>
        """
        backend = MuJoCoBackend(xml)
        try:
            backend.reset(qpos=np.array([0.8]), qvel=np.array([0.2]))
            n_steps = round(total_time / dt)
            state = backend.step(n_substeps=n_steps)
            return np.array([state.qpos[0], state.qvel[0]], dtype=np.float64)
        finally:
            backend.close()

    ref = run_sim(0.00025, "RK4")
    err_1 = float(np.linalg.norm(run_sim(0.01, "Euler") - ref))
    err_2 = float(np.linalg.norm(run_sim(0.005, "Euler") - ref))
    err_3 = float(np.linalg.norm(run_sim(0.0025, "Euler") - ref))

    assert err_1 > err_2 > err_3
    assert err_1 / err_2 >= 1.8, f"Expected >= 1.8x convergence on first halving, got {err_1 / err_2:.3f}"
    assert err_2 / err_3 >= 1.8, f"Expected >= 1.8x convergence on second halving, got {err_2 / err_3:.3f}"
