"""Parametric MJCF builder and independent analytic kinematics for ArmPickPlaceEnv."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

# Arm link geometry constants (meters)
BASE_Z = 0.35
SHOULDER_OFFSET_Z = 0.08
L1 = 0.36
L2 = 0.32
EE_OFFSET_Z = -0.12
TABLE_TOP_Z = 0.05


@dataclass(frozen=True)
class ArmSceneParams:
    """Physical parameters injected into the ArmPickPlace MJCF model."""

    obj_pos: tuple[float, float, float]
    obj_half_size: float
    obj_mass: float
    obj_friction: float
    goal_pos: tuple[float, float, float]
    distractors: tuple[tuple[float, float, float, float], ...]  # (x, y, z, half_size)


def analytic_arm_fk(joint_angles: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute end-effector site position and rotation matrix from first principles.

    Independent of MuJoCo: composes SE(3) homogeneous transforms explicitly using
    scipy.spatial.transform.Rotation along the documented kinematic chain:
      world -> base(0, 0, BASE_Z) -> Rz(q0) -> T(0, 0, SHOULDER_OFFSET_Z) ->
      Ry(q1) -> T(L1, 0, 0) -> Ry(q2) -> T(L2, 0, 0) -> Ry(q3) -> T(0, 0, EE_OFFSET_Z)
    """
    q0, q1, q2, q3 = (float(joint_angles[i]) for i in range(4))

    def _transform(rot: Rotation | None = None, trans: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> NDArray[np.float64]:
        mat = np.eye(4, dtype=np.float64)
        if rot is not None:
            mat[:3, :3] = rot.as_matrix()
        mat[:3, 3] = np.array(trans, dtype=np.float64)
        return mat

    t = (
        _transform(trans=(0.0, 0.0, BASE_Z))
        @ _transform(rot=Rotation.from_euler("z", q0))
        @ _transform(trans=(0.0, 0.0, SHOULDER_OFFSET_Z))
        @ _transform(rot=Rotation.from_euler("y", q1))
        @ _transform(trans=(L1, 0.0, 0.0))
        @ _transform(rot=Rotation.from_euler("y", q2))
        @ _transform(trans=(L2, 0.0, 0.0))
        @ _transform(rot=Rotation.from_euler("y", q3))
        @ _transform(trans=(0.0, 0.0, EE_OFFSET_Z))
    )
    return t[:3, 3].copy(), t[:3, :3].copy()


def analytic_arm_ik(target_pos: NDArray[np.float64]) -> NDArray[np.float64]:
    """Closed-form 4-DOF IK keeping the gripper vertical (q1 + q2 + q3 = 0)."""
    x, y, z = float(target_pos[0]), float(target_pos[1]), float(target_pos[2])
    q0 = math.atan2(y, x)
    r = math.hypot(x, y)

    # Wrist origin sits at z_ee - EE_OFFSET_Z above target when q1 + q2 + q3 = 0
    z_wrist = z - EE_OFFSET_Z - (BASE_Z + SHOULDER_OFFSET_Z)
    # In our Y-axis hinge convention: x_ee = L1*cos(q1) + L2*cos(q1+q2),
    # z_wrist = -L1*sin(q1) - L2*sin(q1+q2) -> work with z_up = -z_wrist
    z_eff = -z_wrist
    d_sq = r * r + z_eff * z_eff
    d = math.sqrt(max(d_sq, 1e-8))
    max_reach = L1 + L2 - 1e-4
    if d > max_reach:
        scale = max_reach / d
        r *= scale
        z_eff *= scale
        d_sq = r * r + z_eff * z_eff

    cos_q2 = (d_sq - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)
    cos_q2 = max(-1.0, min(1.0, cos_q2))
    # Elbow-up configuration (q2 > 0 bends forearm downward since +Ry pitches nose down)
    q2 = math.acos(cos_q2)
    k1 = L1 + L2 * math.cos(q2)
    k2 = L2 * math.sin(q2)
    q1 = math.atan2(z_eff, r) - math.atan2(k2, k1)
    q3 = -(q1 + q2)
    return np.array([q0, q1, q2, q3], dtype=np.float64)


def build_arm_pick_place_xml(params: ArmSceneParams) -> str:
    """Generate parametric MJCF XML for the 4-DOF arm, parallel gripper, table, and objects."""
    ox, oy, oz = params.obj_pos
    gx, gy, gz = params.goal_pos
    hs = params.obj_half_size

    distractor_xml_parts: list[str] = []
    for idx, (dx, dy, dz, dhs) in enumerate(params.distractors):
        distractor_xml_parts.append(
            f"""
            <body name="distractor_{idx}" pos="{dx:.5f} {dy:.5f} {dz:.5f}">
              <freejoint name="distractor_free_{idx}"/>
              <geom name="distractor_geom_{idx}" type="box" size="{dhs:.4f} {dhs:.4f} {dhs:.4f}"
                    mass="0.25" friction="{params.obj_friction:.4f} 0.005 0.0001"
                    rgba="0.45 0.50 0.65 1"/>
            </body>"""
        )
    distractors_block = "\n".join(distractor_xml_parts)

    return f"""
<mujoco model="arm_pick_place">
  <compiler angle="radian"/>
  <option gravity="0 0 -9.81" timestep="0.002" integrator="implicitfast"/>
  <default>
    <joint armature="0.02" damping="0.8"/>
    <geom condim="4" solref="0.006 1.0" solimp="0.95 0.99 0.001"/>
  </default>

  <worldbody>
    <light pos="0.4 0 1.8" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
    <camera name="overview" pos="1.15 -0.85 0.95" xyaxes="0.6 0.8 0 -0.45 0.35 0.82"/>

    <geom name="floor" type="plane" size="2.5 2.5 0.1" rgba="0.88 0.90 0.92 1"
          friction="0.8 0.005 0.0001"/>

    <!-- Workbench table: top surface at z = {TABLE_TOP_Z} -->
    <body name="table" pos="0.42 0 {TABLE_TOP_Z / 2.0:.4f}">
      <geom name="table_top" type="box" size="0.34 0.38 {TABLE_TOP_Z / 2.0:.4f}"
            rgba="0.72 0.63 0.52 1" friction="0.7 0.005 0.0001"/>
    </body>

    <!-- Goal zone visual marker (no collision) -->
    <site name="goal_site" pos="{gx:.5f} {gy:.5f} {gz:.5f}" size="{hs * 1.15:.4f}"
          type="sphere" rgba="0.15 0.82 0.35 0.45"/>

    <!-- Robot arm pedestal and 4-DOF chain -->
    <body name="arm_base" pos="0 0 {BASE_Z}">
      <geom name="pedestal_geom" type="cylinder" fromto="0 0 -{BASE_Z} 0 0 0"
            size="0.06" rgba="0.22 0.25 0.30 1" contype="0" conaffinity="0"/>
      <body name="arm_turret" pos="0 0 0">
        <joint name="j_yaw" type="hinge" axis="0 0 1" limited="true" range="-1.8 1.8" damping="1.5"/>
        <geom name="turret_geom" type="cylinder" fromto="0 0 0 0 0 {SHOULDER_OFFSET_Z}"
              size="0.045" mass="1.2" rgba="0.30 0.34 0.40 1"/>

        <body name="arm_upper" pos="0 0 {SHOULDER_OFFSET_Z}">
          <joint name="j_shoulder" type="hinge" axis="0 1 0" limited="true" range="-1.8 1.6" damping="2.0"/>
          <geom name="upper_geom" type="capsule" fromto="0 0 0 {L1} 0 0"
                size="0.032" mass="1.0" rgba="0.20 0.45 0.78 1"/>

          <body name="arm_forearm" pos="{L1} 0 0">
            <joint name="j_elbow" type="hinge" axis="0 1 0" limited="true" range="-1.2 2.4" damping="1.5"/>
            <geom name="forearm_geom" type="capsule" fromto="0 0 0 {L2} 0 0"
                  size="0.026" mass="0.8" rgba="0.25 0.55 0.85 1"/>

            <body name="arm_wrist" pos="{L2} 0 0">
              <joint name="j_wrist" type="hinge" axis="0 1 0" limited="true" range="-2.4 2.4" damping="0.8"/>
              <geom name="wrist_geom" type="box" pos="0 0 -0.045" size="0.022 0.045 0.015"
                    mass="0.35" rgba="0.20 0.22 0.26 1"/>
              <site name="ee_site" pos="0 0 {EE_OFFSET_Z}" size="0.012" rgba="0.95 0.2 0.2 0.9"/>

              <body name="gripper_left" pos="0 0.045 -0.085">
                <joint name="j_finger_l" type="slide" axis="0 -1 0" limited="true" range="0.0 0.042" damping="0.4"/>
                <geom name="finger_l_geom" type="box" size="0.018 0.008 0.040" mass="0.08"
                      friction="1.6 0.02 0.001" rgba="0.85 0.35 0.15 1"/>
              </body>

              <body name="gripper_right" pos="0 -0.045 -0.085">
                <joint name="j_finger_r" type="slide" axis="0 1 0" limited="true" range="0.0 0.042" damping="0.4"/>
                <geom name="finger_r_geom" type="box" size="0.018 0.008 0.040" mass="0.08"
                      friction="1.6 0.02 0.001" rgba="0.85 0.35 0.15 1"/>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- Target object -->
    <body name="target_obj" pos="{ox:.5f} {oy:.5f} {oz:.5f}">
      <freejoint name="obj_free"/>
      <geom name="obj_geom" type="box" size="{hs:.4f} {hs:.4f} {hs:.4f}"
            mass="{params.obj_mass:.4f}" friction="{params.obj_friction:.4f} 0.01 0.0005"
            rgba="0.90 0.22 0.18 1"/>
      <site name="obj_site" pos="0 0 0" size="0.01" rgba="1 1 0 0.8"/>
    </body>

    {distractors_block}
  </worldbody>

  <actuator>
    <position name="act_yaw" joint="j_yaw" kp="180" kv="18" ctrlrange="-1.8 1.8" ctrllimited="true"/>
    <position name="act_shoulder" joint="j_shoulder" kp="220" kv="22" ctrlrange="-1.8 1.6" ctrllimited="true"/>
    <position name="act_elbow" joint="j_elbow" kp="180" kv="18" ctrlrange="-1.2 2.4" ctrllimited="true"/>
    <position name="act_wrist" joint="j_wrist" kp="100" kv="10" ctrlrange="-2.4 2.4" ctrllimited="true"/>
    <position name="act_finger_l" joint="j_finger_l" kp="95" kv="6" ctrlrange="0.0 0.042" ctrllimited="true"/>
    <position name="act_finger_r" joint="j_finger_r" kp="95" kv="6" ctrlrange="0.0 0.042" ctrllimited="true"/>
  </actuator>
</mujoco>
"""
