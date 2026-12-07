"""Parametric MJCF builder for QuadHoverEnv."""

from __future__ import annotations

from dataclasses import dataclass

GRAVITY = 9.81
NOMINAL_MASS = 1.0
MAX_THRUST = 2.5 * NOMINAL_MASS * GRAVITY
CRASH_MIN_Z = 0.12
CEILING_MAX_Z = 4.0


@dataclass(frozen=True)
class QuadSceneParams:
    """Physical parameters for QuadHoverEnv."""

    total_mass: float
    waypoints: tuple[tuple[float, float, float], ...]


def build_quad_hover_xml(params: QuadSceneParams) -> str:
    """Build MuJoCo MJCF for a 6-DOF quadrotor with body-frame thrust and torque actuators."""
    wp_xml: list[str] = []
    for i, (wx, wy, wz) in enumerate(params.waypoints):
        rgba = "0.15 0.85 0.35 0.55" if i == 0 else "0.20 0.55 0.95 0.45"
        wp_xml.append(
            f'<site name="wp_site_{i}" pos="{wx:.4f} {wy:.4f} {wz:.4f}" size="0.09" type="sphere" rgba="{rgba}"/>'
        )
    wp_block = "\n    ".join(wp_xml)

    # Scale diagonal inertia modestly with payload mass
    inertia_scale = params.total_mass / NOMINAL_MASS
    ixx = 0.016 * inertia_scale
    iyy = 0.016 * inertia_scale
    izz = 0.028 * inertia_scale

    return f"""
<mujoco model="quad_hover">
  <compiler angle="radian"/>
  <option gravity="0 0 -{GRAVITY}" timestep="0.002" integrator="RK4"/>
  <default>
    <geom condim="3" solref="0.008 1.0" solimp="0.9 0.98 0.001"/>
  </default>

  <worldbody>
    <light pos="0 0 5" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
    <camera name="overview" pos="2.4 -2.4 2.1" xyaxes="0.7 0.7 0 -0.35 0.35 0.86"/>

    <geom name="ground" type="plane" size="10 10 0.1" rgba="0.86 0.89 0.91 1" friction="0.8 0.005 0.0001"/>
    {wp_block}

    <body name="quad" pos="0 0 1.2">
      <freejoint name="quad_free"/>
      <inertial pos="0 0 0" mass="{params.total_mass:.5f}" diaginertia="{ixx:.5f} {iyy:.5f} {izz:.5f}"/>
      <geom name="quad_hub" type="box" size="0.08 0.08 0.025" rgba="0.20 0.24 0.30 1"/>
      <geom name="quad_arm_x" type="capsule" fromto="-0.18 0 0 0.18 0 0" size="0.012" rgba="0.30 0.34 0.42 1"/>
      <geom name="quad_arm_y" type="capsule" fromto="0 -0.18 0 0 0.18 0" size="0.012" rgba="0.30 0.34 0.42 1"/>
      <geom name="quad_rotor_fl" type="cylinder" pos="0.18 0.18 0.015" size="0.065 0.005" rgba="0.90 0.25 0.20 0.8"/>
      <geom name="quad_rotor_fr" type="cylinder" pos="0.18 -0.18 0.015" size="0.065 0.005" rgba="0.90 0.25 0.20 0.8"/>
      <geom name="quad_rotor_bl" type="cylinder" pos="-0.18 0.18 0.015" size="0.065 0.005" rgba="0.20 0.55 0.90 0.8"/>
      <geom name="quad_rotor_br" type="cylinder" pos="-0.18 -0.18 0.015" size="0.065 0.005" rgba="0.20 0.55 0.90 0.8"/>
      <site name="thrust_site" pos="0 0 0" size="0.015" rgba="1 1 0 0.9"/>
    </body>
  </worldbody>

  <actuator>
    <motor name="act_thrust" site="thrust_site" gear="0 0 1 0 0 0" ctrlrange="0 {MAX_THRUST:.4f}" ctrllimited="true"/>
    <motor name="act_tx" site="thrust_site" gear="0 0 0 1 0 0" ctrlrange="-1.8 1.8" ctrllimited="true"/>
    <motor name="act_ty" site="thrust_site" gear="0 0 0 0 1 0" ctrlrange="-1.8 1.8" ctrllimited="true"/>
    <motor name="act_tz" site="thrust_site" gear="0 0 0 0 0 1" ctrlrange="-0.8 0.8" ctrllimited="true"/>
  </actuator>
</mujoco>
"""
