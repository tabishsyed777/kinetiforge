"""Parametric MJCF builder for PegInsertEnv (octagonal cavity + compliant 5-DOF peg)."""

from __future__ import annotations

import math
from dataclasses import dataclass

PEG_RADIUS = 0.018
PEG_LENGTH = 0.11
HOLE_CAVITY_DEPTH = 0.075


@dataclass(frozen=True)
class PegSceneParams:
    """Physical parameters for PegInsertEnv scene."""

    hole_pos: tuple[float, float, float]  # (hx, hy, hole_top_z)
    clearance: float
    peg_friction: float
    hole_friction: float
    peg_mass: float


def build_peg_insert_xml(params: PegSceneParams) -> str:
    """Build MuJoCo MJCF with an 8-wall cavity hole and a 5-DOF compliant peg."""
    hx, hy, hole_top_z = params.hole_pos
    r_inner = PEG_RADIUS + params.clearance
    wall_half_thick = 0.020
    # Inradius of regular octagon is r_inner -> each wall center sits at r_inner + wall_half_thick
    wall_r = r_inner + wall_half_thick
    # Side half-length of regular octagon with inradius r_inner is r_inner * tan(pi/8)
    wall_half_width = (r_inner + 0.005) * math.tan(math.pi / 8.0) + 0.006
    wall_half_height = HOLE_CAVITY_DEPTH / 2.0
    wall_z = hole_top_z - wall_half_height
    floor_z = hole_top_z - HOLE_CAVITY_DEPTH - 0.010

    walls_xml: list[str] = []
    for i in range(8):
        angle = i * (math.pi / 4.0)
        wx = hx + wall_r * math.cos(angle)
        wy = hy + wall_r * math.sin(angle)
        deg_z = math.degrees(angle)
        walls_xml.append(
            f"""
            <geom name="hole_wall_{i}" type="box"
                  pos="{wx:.5f} {wy:.5f} {wall_z:.5f}"
                  euler="0 0 {deg_z:.4f}"
                  size="{wall_half_thick:.5f} {wall_half_width:.5f} {wall_half_height:.5f}"
                  friction="{params.hole_friction:.4f} 0.005 0.0001"
                  rgba="0.32 0.38 0.48 1"/>"""
        )
    walls_block = "\n".join(walls_xml)

    half_len = PEG_LENGTH / 2.0
    start_z = hole_top_z + half_len + 0.045

    return f"""
<mujoco model="peg_insert">
  <compiler angle="radian"/>
  <option gravity="0 0 -9.81" timestep="0.002" integrator="implicitfast"/>
  <default>
    <joint armature="0.01" damping="0.6"/>
    <geom condim="4" solref="0.005 1.0" solimp="0.95 0.99 0.001"/>
  </default>

  <worldbody>
    <light pos="0.0 0.0 1.2" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
    <camera name="overview" pos="0.38 -0.36 0.34" xyaxes="0.7 0.7 0 -0.35 0.35 0.86"/>

    <geom name="table_floor" type="plane" size="1.5 1.5 0.1" rgba="0.88 0.90 0.92 1"
          friction="0.8 0.005 0.0001"/>

    <body name="hole_assembly" pos="0 0 0">
      <geom name="hole_bottom" type="cylinder" pos="{hx:.5f} {hy:.5f} {floor_z:.5f}"
            size="{r_inner + 0.04:.5f} 0.010" friction="{params.hole_friction:.4f} 0.005 0.0001"
            rgba="0.25 0.28 0.34 1"/>
      {walls_block}
      <site name="hole_top_site" pos="{hx:.5f} {hy:.5f} {hole_top_z:.5f}" size="0.008"
            rgba="0.15 0.85 0.35 0.6"/>
    </body>

    <!-- Compliant 5-DOF peg carriage -->
    <body name="peg_carriage_x" pos="0 0 {start_z:.5f}" gravcomp="1">
      <inertial pos="0 0 0" mass="0.02" diaginertia="1e-4 1e-4 1e-4"/>
      <joint name="j_px" type="slide" axis="1 0 0" limited="true" range="-0.15 0.15" damping="1.0"/>
      <body name="peg_carriage_y" pos="0 0 0" gravcomp="1">
        <inertial pos="0 0 0" mass="0.02" diaginertia="1e-4 1e-4 1e-4"/>
        <joint name="j_py" type="slide" axis="0 1 0" limited="true" range="-0.15 0.15" damping="1.0"/>
        <body name="peg_carriage_z" pos="0 0 0" gravcomp="1">
          <inertial pos="0 0 0" mass="0.02" diaginertia="1e-4 1e-4 1e-4"/>
          <joint name="j_pz" type="slide" axis="0 0 1" limited="true" range="-0.18 0.12" damping="1.0"/>
          <body name="peg_tilt_x" pos="0 0 0" gravcomp="1">
            <inertial pos="0 0 0" mass="0.02" diaginertia="1e-4 1e-4 1e-4"/>
            <joint name="j_rx" type="hinge" axis="1 0 0" limited="true" range="-0.5 0.5" damping="0.3"/>
            <body name="peg_body" pos="0 0 0" gravcomp="1">
              <joint name="j_ry" type="hinge" axis="0 1 0" limited="true" range="-0.5 0.5" damping="0.3"/>
              <geom name="peg_geom" type="cylinder" fromto="0 0 -{half_len:.5f} 0 0 {half_len:.5f}"
                    size="{PEG_RADIUS:.5f}" mass="{params.peg_mass:.4f}"
                    friction="{params.peg_friction:.4f} 0.005 0.0001"
                    rgba="0.90 0.45 0.15 1"/>
              <site name="peg_tip_site" pos="0 0 -{half_len:.5f}" size="0.006" rgba="1 0.1 0.1 0.9"/>
              <site name="peg_top_site" pos="0 0 {half_len:.5f}" size="0.006" rgba="0.1 0.5 1 0.9"/>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <position name="act_px" joint="j_px" kp="320" kv="24" ctrlrange="-0.15 0.15" ctrllimited="true"/>
    <position name="act_py" joint="j_py" kp="320" kv="24" ctrlrange="-0.15 0.15" ctrllimited="true"/>
    <position name="act_pz" joint="j_pz" kp="320" kv="24" ctrlrange="-0.18 0.12" ctrllimited="true"/>
    <position name="act_rx" joint="j_rx" kp="30" kv="3.5" ctrlrange="-0.5 0.5" ctrllimited="true"/>
    <position name="act_ry" joint="j_ry" kp="30" kv="3.5" ctrlrange="-0.5 0.5" ctrllimited="true"/>
  </actuator>
</mujoco>
"""
