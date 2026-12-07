"""Parametric MJCF builder for WalkerEnv (planar quadruped over flat/uneven terrain)."""

from __future__ import annotations

from dataclasses import dataclass

TORSO_INIT_Z = 0.36
FALL_HEIGHT_Z = 0.19
FALL_PITCH_RAD = 0.75


@dataclass(frozen=True)
class WalkerSceneParams:
    """Physical parameters for WalkerEnv."""

    torso_mass: float
    foot_friction: float
    terrain_bumps: tuple[tuple[float, float, float], ...]  # (x_center, half_len_x, height_z)


def build_walker_xml(params: WalkerSceneParams) -> str:
    """Build planar sagittal quadruped with 8 torque actuators and optional uneven terrain bumps."""
    bumps_xml: list[str] = []
    for idx, (bx, half_lx, h_z) in enumerate(params.terrain_bumps):
        bumps_xml.append(
            f"""
            <geom name="terrain_bump_{idx}" type="box"
                  pos="{bx:.4f} 0 {h_z / 2.0:.4f}"
                  size="{half_lx:.4f} 0.45 {h_z / 2.0:.4f}"
                  friction="{params.foot_friction:.4f} 0.01 0.001"
                  rgba="0.52 0.48 0.42 1"/>"""
        )
    bumps_block = "\n".join(bumps_xml)

    legs = [
        ("fl", 0.18, 0.10, "0.20 0.55 0.85 1"),
        ("fr", 0.18, -0.10, "0.25 0.65 0.90 1"),
        ("bl", -0.18, 0.10, "0.85 0.45 0.20 1"),
        ("br", -0.18, -0.10, "0.90 0.55 0.25 1"),
    ]
    legs_xml: list[str] = []
    act_xml: list[str] = []
    for prefix, hx, hy, rgba in legs:
        legs_xml.append(
            f"""
            <body name="thigh_{prefix}" pos="{hx:.3f} {hy:.3f} -0.03">
              <joint name="{prefix}_hip" type="hinge" axis="0 1 0" limited="true" range="-1.1 1.1" damping="0.6"/>
              <geom name="thigh_geom_{prefix}" type="capsule" fromto="0 0 0 0 0 -0.16"
                    size="0.024" mass="0.45" rgba="{rgba}" contype="0" conaffinity="0"/>
              <body name="shin_{prefix}" pos="0 0 -0.16">
                <joint name="{prefix}_knee" type="hinge" axis="0 1 0" limited="true" range="-1.4 0.8" damping="0.5"/>
                <geom name="shin_geom_{prefix}" type="capsule" fromto="0 0 0 0 0 -0.16"
                      size="0.020" mass="0.30" rgba="{rgba}" contype="0" conaffinity="0"/>
                <body name="foot_{prefix}" pos="0 0 -0.16">
                  <geom name="foot_geom_{prefix}" type="sphere" size="0.026" mass="0.12"
                        friction="{params.foot_friction:.4f} 0.01 0.001" rgba="0.18 0.20 0.24 1"/>
                  <site name="foot_site_{prefix}" pos="0 0 0" size="0.01"/>
                </body>
              </body>
            </body>"""
        )
        act_xml.append(
            f'<motor name="act_{prefix}_hip" joint="{prefix}_hip" gear="24" ctrlrange="-1 1" ctrllimited="true"/>'
        )
        act_xml.append(
            f'<motor name="act_{prefix}_knee" joint="{prefix}_knee" gear="20" ctrlrange="-1 1" ctrllimited="true"/>'
        )

    legs_block = "\n".join(legs_xml)
    act_block = "\n    ".join(act_xml)

    return f"""
<mujoco model="planar_quadruped">
  <compiler angle="radian"/>
  <option gravity="0 0 -9.81" timestep="0.002" integrator="implicitfast"/>
  <default>
    <joint armature="0.01"/>
    <geom condim="3" solref="0.006 1.0" solimp="0.9 0.98 0.001"/>
  </default>

  <worldbody>
    <light pos="2 0 3" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
    <camera name="side" pos="0.5 -2.2 0.7" xyaxes="1 0 0 0 0.2 0.98" mode="trackcom"/>

    <geom name="floor" type="plane" size="25 2 0.1"
          friction="{params.foot_friction:.4f} 0.01 0.001" rgba="0.86 0.88 0.90 1"/>
    {bumps_block}

    <body name="torso" pos="0 0 {TORSO_INIT_Z}">
      <joint name="rootx" type="slide" axis="1 0 0" damping="0.0"/>
      <joint name="rootz" type="slide" axis="0 0 1" damping="0.0"/>
      <joint name="rooty" type="hinge" axis="0 1 0" damping="0.0"/>
      <geom name="torso_geom" type="box" size="0.22 0.09 0.045"
            mass="{params.torso_mass:.4f}" rgba="0.22 0.26 0.33 1"/>
      <site name="torso_site" pos="0 0 0" size="0.015" rgba="1 0.2 0.2 0.8"/>
      {legs_block}
    </body>
  </worldbody>

  <actuator>
    {act_block}
  </actuator>
</mujoco>
"""
