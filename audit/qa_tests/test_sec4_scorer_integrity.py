"""Section 4 QA tests: oracle AST check, monotonicity, equivalence, near misses, NaN/bool, side-effects."""

from __future__ import annotations

import ast
import copy
import inspect
from pathlib import Path

import numpy as np
import pytest
from audit.adapter import ENV_NAMES, make_env, make_oracle

from kinetiforge.assets.arm_pick_place import TABLE_TOP_Z
from kinetiforge.assets.peg_insert import PEG_LENGTH
from kinetiforge.assets.quad_hover import CRASH_MIN_Z
from kinetiforge.assets.walker import FALL_HEIGHT_Z, FALL_PITCH_RAD
from kinetiforge.core.safety import SafetyReport
from kinetiforge.core.types import Split
from kinetiforge.envs.arm_pick_place import ArmPickPlaceScorer
from kinetiforge.envs.peg_insert import PegInsertScorer, classify_peg_state
from kinetiforge.envs.quad_hover import QuadHoverScorer
from kinetiforge.envs.walker import WalkerScorer


def _clean_safety() -> SafetyReport:
    return SafetyReport(0, 0, 0, 0, 0, 0, 0, False, 5.0, 0.001)


@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_sec4_oracle_reads_only_public_observation_fields(env_name: str) -> None:
    """Inspect oracle source/AST: any private env/backend/scenario access is a CRITICAL BUG."""
    oracle = make_oracle(env_name)
    assert oracle.uses_privileged_state is False
    src_file = inspect.getsourcefile(oracle.__class__)
    assert src_file is not None
    src_text = Path(src_file).read_text(encoding="utf-8")
    tree = ast.parse(src_text)

    forbidden_attrs = {"_scenario", "backend", "_last_state", "privileged_state", "mj_data", "mj_model"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in forbidden_attrs, f"CRITICAL BUG: {env_name} oracle reads private field {node.attr}"
        elif isinstance(node, ast.Name):
            assert node.id not in forbidden_attrs, f"CRITICAL BUG: {env_name} oracle references {node.id}"

    # Verify act() only accepts observation parameter
    sig = inspect.signature(oracle.act)
    assert list(sig.parameters.keys()) == ["observation"]


def test_sec4_monotonicity_across_all_4_scorers() -> None:
    """Ordered partial solutions must earn non-decreasing Scorer scores."""
    # 1. ArmPickPlace: object closer to goal -> strictly non-decreasing score
    env_arm = make_env("ArmPickPlaceEnv", difficulty=1, split=Split.TEST)
    try:
        env_arm.reset(seed=0)
        sc = env_arm.current_scenario
        assert sc is not None
        gx, gy, gz = sc.goal_spec["goal_pos"]
        arm_scores = []
        for dist in (0.30, 0.20, 0.10, 0.02):
            qp = env_arm.backend.get_state().qpos.copy()
            qp[6:9] = [gx + dist, gy, gz]
            st = env_arm.backend.set_state(qp, np.zeros(env_arm.backend.nv))
            scorer_a = ArmPickPlaceScorer()
            scorer_a.reset(sc, st)
            arm_scores.append(scorer_a.finalize(st, _clean_safety()).score)
        assert arm_scores == sorted(arm_scores) and arm_scores[-1] > arm_scores[0]
    finally:
        env_arm.close()

    # 2. PegInsert: deeper aligned insertion -> strictly non-decreasing score
    env_peg = make_env("PegInsertEnv", difficulty=1, split=Split.TEST)
    try:
        env_peg.reset(seed=0)
        sc = env_peg.current_scenario
        assert sc is not None
        hx, hy, hz = sc.goal_spec["hole_pos"]
        start_z = hz + PEG_LENGTH / 2.0 + 0.045
        peg_scores = []
        for depth in (-0.01, 0.01, 0.03, 0.055):
            pz = (hz - depth + PEG_LENGTH / 2.0) - start_z
            st = env_peg.backend.set_state(np.array([hx, hy, pz, 0.0, 0.0]), np.zeros(5))
            scorer_p = PegInsertScorer()
            scorer_p.reset(sc, st)
            peg_scores.append(scorer_p.finalize(st, _clean_safety()).score)
        assert peg_scores == sorted(peg_scores) and peg_scores[-1] > peg_scores[0]
    finally:
        env_peg.close()

    # 3. Walker: stationary -> slow -> target speed -> non-decreasing score
    env_walk = make_env("WalkerEnv", difficulty=1, split=Split.TEST)
    try:
        env_walk.reset(seed=0)
        sc = env_walk.current_scenario
        assert sc is not None
        st0 = env_walk.last_physics_state
        assert st0 is not None
        v_tgt = float(sc.goal_spec["target_velocity"])
        walk_scores = []
        for frac in (0.0, 0.4, 0.7, 1.0):
            qp = st0.qpos.copy()
            qv = np.zeros(env_walk.backend.nv)
            qp[0] = frac * v_tgt * 2.0
            qv[0] = frac * v_tgt
            st = env_walk.backend.set_state(qp, qv, sim_time=2.0)
            scorer_w = WalkerScorer()
            scorer_w.reset(sc, st0)
            scorer_w.observe_step(1, st, np.zeros(8), [])
            walk_scores.append(scorer_w.finalize(st, _clean_safety()).score)
        assert walk_scores == sorted(walk_scores) and walk_scores[-1] > walk_scores[0]
    finally:
        env_walk.close()

    # 4. QuadHover: closer to waypoint -> non-decreasing score
    env_quad = make_env("QuadHoverEnv", difficulty=1, split=Split.TEST)
    try:
        env_quad.reset(seed=0)
        sc = env_quad.current_scenario
        assert sc is not None
        wx, wy, wz = sc.goal_spec["waypoints"][0]
        quad_scores = []
        for offset in (1.0, 0.5, 0.25, 0.02):
            st = env_quad.backend.set_state(np.array([wx + offset, wy, wz, 1.0, 0.0, 0.0, 0.0]), np.zeros(6))
            scorer_q = QuadHoverScorer()
            scorer_q.reset(sc, st)
            scorer_q.observe_step(1, st, np.zeros(4), [])
            quad_scores.append(scorer_q.finalize(st, _clean_safety()).score)
        assert quad_scores == sorted(quad_scores) and quad_scores[-1] > quad_scores[0]
    finally:
        env_quad.close()


def test_sec4_semantic_equivalence_and_near_misses() -> None:
    """Verify equivalent orientations pass and 1e-3 boundary near-misses fail."""
    # ArmPickPlace equivalence (yaw-rotated object at goal) & near-misses (+1e-3 outside pos_tol & vel_tol)
    env_arm = make_env("ArmPickPlaceEnv", difficulty=1, split=Split.TEST)
    try:
        env_arm.reset(seed=0)
        sc = env_arm.current_scenario
        assert sc is not None
        gx, gy, gz = sc.goal_spec["goal_pos"]
        pos_tol = float(sc.goal_spec["pos_tol"])
        vel_tol = float(sc.goal_spec["lin_vel_tol"])

        for yaw in (0.0, np.pi / 4, np.pi / 2, np.pi):
            qp = env_arm.backend.get_state().qpos.copy()
            qp[6:9] = [gx, gy, max(TABLE_TOP_Z + 0.002, gz)]
            qp[9:13] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
            st = env_arm.backend.set_state(qp, np.zeros(env_arm.backend.nv))
            sa = ArmPickPlaceScorer()
            sa.reset(sc, st)
            assert sa.finalize(st, _clean_safety()).success is True

        # Near miss: 1e-3 past pos_tol
        qp = env_arm.backend.get_state().qpos.copy()
        qp[6:9] = [gx + pos_tol + 1e-3, gy, gz]
        st_far = env_arm.backend.set_state(qp, np.zeros(env_arm.backend.nv))
        sa = ArmPickPlaceScorer()
        sa.reset(sc, st_far)
        assert sa.finalize(st_far, _clean_safety()).success is False

        # Near miss: 1e-3 past lin_vel_tol
        qp[6:9] = [gx, gy, gz]
        qv = np.zeros(env_arm.backend.nv)
        qv[6] = vel_tol + 1e-3
        st_fast = env_arm.backend.set_state(qp, qv)
        sa.reset(sc, st_fast)
        assert sa.finalize(st_fast, _clean_safety()).success is False
    finally:
        env_arm.close()

    # PegInsert near misses (1e-3 short of depth_threshold, 1e-3 past radial tol, 0.1N past force limit)
    assert classify_peg_state(
        depth=0.048 - 1e-3, radial_err=0.0, tilt_rad=0.0, speed=0.0,
        max_contact_force=5.0, clearance=0.005, depth_threshold=0.048,
        force_limit=75.0, excessive_force_steps=0,
    )[0] is False
    assert classify_peg_state(
        depth=0.050, radial_err=0.005 + 0.0015 + 1e-3, tilt_rad=0.0, speed=0.0,
        max_contact_force=5.0, clearance=0.005, depth_threshold=0.048,
        force_limit=75.0, excessive_force_steps=0,
    )[0] is False
    assert classify_peg_state(
        depth=0.050, radial_err=0.0, tilt_rad=0.0, speed=0.0,
        max_contact_force=75.1, clearance=0.005, depth_threshold=0.048,
        force_limit=75.0, excessive_force_steps=0,
    )[0] is False

    # Walker near miss: 1e-3 below fall height or 1e-3 past fall pitch
    env_w = make_env("WalkerEnv", difficulty=1)
    try:
        st0, _ = env_w.reset(seed=0)
        _ = st0
        st_init = env_w.last_physics_state
        assert st_init is not None
        qp = st_init.qpos.copy()
        qp[0] = 2.0
        qp[1] = -(0.36 - (FALL_HEIGHT_Z - 1e-3))
        st_low = env_w.backend.set_state(qp, np.zeros(env_w.backend.nv), sim_time=2.0)
        sw = WalkerScorer()
        assert env_w.current_scenario is not None
        sw.reset(env_w.current_scenario, st_init)
        assert sw.finalize(st_low, _clean_safety()).success is False

        qp[1] = 0.0
        qp[2] = FALL_PITCH_RAD + 1e-3
        st_tilt = env_w.backend.set_state(qp, np.zeros(env_w.backend.nv), sim_time=2.0)
        sw.reset(env_w.current_scenario, st_init)
        assert sw.finalize(st_tilt, _clean_safety()).success is False
    finally:
        env_w.close()

    # QuadHover equivalence (yaw rotated) & near-miss (1e-3 past wp_tol, 1e-3 below CRASH_MIN_Z)
    env_q = make_env("QuadHoverEnv", difficulty=1)
    try:
        env_q.reset(seed=0)
        sc = env_q.current_scenario
        assert sc is not None
        wx, wy, wz = sc.goal_spec["waypoints"][0]
        tol = float(sc.goal_spec["wp_tol"])
        sq = QuadHoverScorer()

        for yaw in (0.0, np.pi / 2, np.pi):
            st_yaw = env_q.backend.set_state(
                np.array([wx, wy, wz, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]),
                np.zeros(6),
            )
            sq.reset(sc, st_yaw)
            assert sq.finalize(st_yaw, _clean_safety()).success is True

        st_miss = env_q.backend.set_state(np.array([wx + tol + 1e-3, wy, wz, 1.0, 0.0, 0.0, 0.0]), np.zeros(6))
        sq.reset(sc, st_miss)
        assert sq.finalize(st_miss, _clean_safety()).success is False

        st_crash = env_q.backend.set_state(np.array([wx, wy, CRASH_MIN_Z - 1e-3, 1.0, 0.0, 0.0, 0.0]), np.zeros(6))
        sq.reset(sc, st_crash)
        assert sq.finalize(st_crash, _clean_safety()).success is False
    finally:
        env_q.close()


def test_sec4_nan_inf_and_bool_rejected_and_scorer_side_effect_free() -> None:
    # NaN / Inf / bool inputs to classify_peg_state & Scorer
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        ok, _ = classify_peg_state(
            depth=bad_val, radial_err=0.0, tilt_rad=0.0, speed=0.0,
            max_contact_force=5.0, clearance=0.005, depth_threshold=0.048,
            force_limit=75.0, excessive_force_steps=0,
        )
        assert ok is False

    # Bool-as-number must raise ValueError in env.step()
    env = make_env("QuadHoverEnv", difficulty=1)
    try:
        env.reset(seed=0)
        with pytest.raises((ValueError, TypeError)):
            env.step([True, False, False, False])

        # Scorer determinism and side-effect-freeness
        st = env.last_physics_state
        assert st is not None and env.current_scenario is not None
        st_snapshot = copy.deepcopy(st)
        sq = QuadHoverScorer()
        sq.reset(env.current_scenario, st)
        r1 = sq.finalize(st, _clean_safety())
        r2 = sq.finalize(st, _clean_safety())
        assert r1 == r2
        assert np.array_equal(st.qpos, st_snapshot.qpos)
        assert np.array_equal(st.qvel, st_snapshot.qvel)
    finally:
        env.close()
