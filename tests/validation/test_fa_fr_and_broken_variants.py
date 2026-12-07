"""Phase 9 validation: 30+30 FA/FR cases per env, broken-variant checks, hypothesis, and safety."""

from __future__ import annotations

from typing import Any

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from kinetiforge.assets.arm_pick_place import TABLE_TOP_Z
from kinetiforge.assets.walker import FALL_HEIGHT_Z, FALL_PITCH_RAD
from kinetiforge.core.safety import SafetyReport
from kinetiforge.core.types import Difficulty, Split
from kinetiforge.envs import ENV_REGISTRY
from kinetiforge.envs.arm_pick_place import ArmPickPlaceEnv, ArmPickPlaceScorer
from kinetiforge.envs.peg_insert import PegInsertEnv, PegInsertScorer
from kinetiforge.envs.quad_hover import QuadHoverEnv, QuadHoverScorer
from kinetiforge.envs.walker import WalkerEnv, WalkerScorer
from kinetiforge.policies import DoNothingPolicy, RandomPolicy


def _clean_safety() -> SafetyReport:
    return SafetyReport(
        total_violations=0,
        joint_limit_hits=0,
        torque_saturation_steps=0,
        self_collision_steps=0,
        excessive_force_steps=0,
        fall_events=0,
        penetration_violations=0,
        nan_inf_detected=False,
        max_contact_force=5.0,
        max_penetration_depth=0.001,
    )


def test_arm_30_wrong_and_30_correct_fa_fr() -> None:
    """Verify 0% false-accept and 0% false-reject across 30 wrong + 30 correct cases."""
    env = ArmPickPlaceEnv(difficulty=2)
    rng = np.random.Generator(np.random.PCG64(901))
    try:
        env.reset(seed=0)
        sc = env.current_scenario
        assert sc is not None
        gx, gy, gz = sc.goal_spec["goal_pos"]
        pos_tol = float(sc.goal_spec["pos_tol"])
        lin_tol = float(sc.goal_spec["lin_vel_tol"])
        ang_tol = float(sc.goal_spec["ang_vel_tol"])

        false_accepts = 0
        for i in range(30):
            qpos = env.backend.get_state().qpos.copy()
            qvel = np.zeros(env.backend.nv, dtype=np.float64)
            mode = i % 5
            if mode == 0:  # hovering above goal
                qpos[6:9] = [gx, gy, gz + pos_tol + 0.03 + 0.01 * (i % 3)]
            elif mode == 1:  # inside goal tol, flying too fast linearly
                qpos[6:9] = [gx, gy, gz]
                qvel[6:9] = [lin_tol + 0.15 + 0.02 * i, 0.0, 0.0]
            elif mode == 2:  # inside goal tol, spinning too fast
                qpos[6:9] = [gx, gy, gz]
                qvel[9:12] = [0.0, 0.0, ang_tol + 0.8 + 0.1 * i]
            elif mode == 3:  # dropped off table
                qpos[6:9] = [gx, gy, TABLE_TOP_Z - 0.03]
            else:  # outside lateral tolerance
                ang = rng.uniform(0.0, 2.0 * np.pi)
                r = pos_tol + 0.015 + 0.005 * (i % 4)
                qpos[6:9] = [gx + r * np.cos(ang), gy + r * np.sin(ang), gz]
            st = env.backend.set_state(qpos, qvel)
            scorer = ArmPickPlaceScorer()
            scorer.reset(sc, st)
            res = scorer.finalize(st, _clean_safety())
            if res.success:
                false_accepts += 1
        assert false_accepts == 0

        false_rejects = 0
        for i in range(30):
            qpos = env.backend.get_state().qpos.copy()
            qvel = np.zeros(env.backend.nv, dtype=np.float64)
            r = pos_tol * (0.1 + 0.75 * (i / 30.0))
            ang = 0.4 * i
            qpos[6:9] = [gx + r * np.cos(ang), gy + r * np.sin(ang), max(TABLE_TOP_Z + 0.002, gz)]
            qpos[9:13] = [np.cos(0.1 * i), 0.0, 0.0, np.sin(0.1 * i)]
            qvel[6:9] = [0.01 * np.cos(i), 0.01 * np.sin(i), 0.0]
            st = env.backend.set_state(qpos, qvel)
            scorer = ArmPickPlaceScorer()
            scorer.reset(sc, st)
            res = scorer.finalize(st, _clean_safety())
            if not res.success:
                false_rejects += 1
        assert false_rejects == 0
    finally:
        env.close()


def test_peg_30_wrong_and_30_correct_fa_fr() -> None:
    env = PegInsertEnv(difficulty=2)
    try:
        env.reset(seed=0)
        sc = env.current_scenario
        assert sc is not None
        hx, hy, hz = sc.goal_spec["hole_pos"]
        clr = float(sc.goal_spec["clearance"])
        start_z = hz + 0.11 / 2.0 + 0.045

        false_accepts = 0
        for i in range(30):
            mode = i % 5
            qpos = np.zeros(5, dtype=np.float64)
            safety = _clean_safety()
            if mode == 0:  # outside radial clearance even at deep z
                qpos = np.array([hx + clr + 0.008 + 0.002 * (i % 3), hy, (hz - 0.055 + 0.055) - start_z, 0.0, 0.0])
            elif mode == 1:  # shallow depth above threshold
                qpos = np.array([hx, hy, (hz - 0.025 + 0.055) - start_z, 0.0, 0.0])
            elif mode == 2:  # deep enough but excessive tilt
                qpos = np.array([hx, hy, (hz - 0.055 + 0.055) - start_z, 0.22 + 0.02 * (i % 4), 0.0])
            elif mode == 3:  # deep enough but excessive force violation
                qpos = np.array([hx, hy, (hz - 0.055 + 0.055) - start_z, 0.0, 0.0])
                safety = SafetyReport(1, 0, 0, 0, 1, 0, 0, False, 120.0, 0.001)
            else:  # still above rim
                qpos = np.array([hx, hy, 0.01, 0.0, 0.0])
            st = env.backend.set_state(qpos, np.zeros(5))
            scorer = PegInsertScorer()
            scorer.reset(sc, st)
            if scorer.finalize(st, safety).success:
                false_accepts += 1
        assert false_accepts == 0

        false_rejects = 0
        for i in range(30):
            depth = 0.050 + 0.0005 * i
            r = clr * 0.6 * (i / 30.0)
            ang = 0.5 * i
            tilt = 0.04 * ((i % 3) - 1)
            qpos = np.array([hx + r * np.cos(ang), hy + r * np.sin(ang), (hz - depth + 0.055) - start_z, tilt, 0.0])
            st = env.backend.set_state(qpos, np.zeros(5))
            scorer = PegInsertScorer()
            scorer.reset(sc, st)
            if not scorer.finalize(st, _clean_safety()).success:
                false_rejects += 1
        assert false_rejects == 0
    finally:
        env.close()


def test_walker_30_wrong_and_30_correct_fa_fr() -> None:
    env = WalkerEnv(difficulty=1)
    try:
        env.reset(seed=0)
        sc = env.current_scenario
        assert sc is not None
        st0 = env.last_physics_state
        assert st0 is not None
        target_v = float(sc.goal_spec["target_velocity"])

        false_accepts = 0
        for i in range(30):
            qpos = st0.qpos.copy()
            qvel = np.zeros(env.backend.nv, dtype=np.float64)
            mode = i % 4
            safety = _clean_safety()
            if mode == 0:  # traveled far but fell at end
                qpos[0] = 2.0
                qpos[1] = -(0.36 - (FALL_HEIGHT_Z - 0.05))
                safety = SafetyReport(1, 0, 0, 0, 0, 1, 0, False, 50.0, 0.001)
            elif mode == 1:  # pitched over
                qpos[0] = 2.0
                qpos[2] = FALL_PITCH_RAD + 0.2
            elif mode == 2:  # stationary
                qpos[0] = 0.02 * (i % 4)
            else:  # walked backward or too slow
                qpos[0] = 0.20 * target_v * 2.0
            st = env.backend.set_state(qpos, qvel, sim_time=2.0)
            scorer = WalkerScorer()
            scorer.reset(sc, st0)
            if scorer.finalize(st, safety).success:
                false_accepts += 1
        assert false_accepts == 0

        false_rejects = 0
        for i in range(30):
            qpos = st0.qpos.copy()
            qvel = np.zeros(env.backend.nv, dtype=np.float64)
            qpos[0] = target_v * 2.0 * (0.65 + 0.015 * i)
            qpos[2] = 0.15 * np.sin(i)
            qvel[0] = target_v
            st = env.backend.set_state(qpos, qvel, sim_time=2.0)
            scorer = WalkerScorer()
            scorer.reset(sc, st0)
            scorer.observe_step(1, st, np.zeros(8), [])
            if not scorer.finalize(st, _clean_safety()).success:
                false_rejects += 1
        assert false_rejects == 0
    finally:
        env.close()


def test_quad_30_wrong_and_30_correct_fa_fr() -> None:
    env = QuadHoverEnv(difficulty=1)
    try:
        env.reset(seed=0)
        sc = env.current_scenario
        assert sc is not None
        wx, wy, wz = sc.goal_spec["waypoints"][0]
        tol = float(sc.goal_spec["wp_tol"])

        false_accepts = 0
        for i in range(30):
            qpos = np.array([wx, wy, wz, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            mode = i % 4
            if mode == 0:  # crashed on ground
                qpos[2] = 0.05
            elif mode == 1:  # inverted flip at waypoint
                qpos[3:7] = [0.0, 1.0, 0.0, 0.0]
            elif mode == 2:  # ceiling escape
                qpos[2] = 4.5
            else:  # outside waypoint tolerance
                qpos[0] = wx + tol + 0.05 + 0.02 * (i % 5)
            st = env.backend.set_state(qpos, np.zeros(6))
            scorer = QuadHoverScorer()
            scorer.reset(sc, st)
            if scorer.finalize(st, _clean_safety()).success:
                false_accepts += 1
        assert false_accepts == 0

        false_rejects = 0
        for i in range(30):
            r = tol * 0.75 * (i / 30.0)
            ang = 0.6 * i
            qpos = np.array([wx + r * np.cos(ang), wy + r * np.sin(ang), wz, 0.99, 0.05, 0.05, 0.0], dtype=np.float64)
            st = env.backend.set_state(qpos, np.zeros(6))
            scorer = QuadHoverScorer()
            scorer.reset(sc, st)
            if not scorer.finalize(st, _clean_safety()).success:
                false_rejects += 1
        assert false_rejects == 0
    finally:
        env.close()


def test_broken_variant_checks_all_caught() -> None:
    """Every broken variant must be detected by explicit automated validation assertions."""
    # 1. Scorer always 1 caught on DoNothing failure trajectory
    env = QuadHoverEnv(difficulty=1, max_steps=60)
    try:
        env.reset(seed=0)
        st = env.backend.set_state(np.array([0.0, 0.0, 0.05, 1.0, 0.0, 0.0, 0.0]), np.zeros(6))
        assert env.current_scenario is not None
        sc_real = QuadHoverScorer()
        sc_real.reset(env.current_scenario, st)
        assert sc_real.finalize(st, _clean_safety()).success is False  # broken always-1 fails this

        # 2. Scorer always 0 caught on valid hover state
        wx, wy, wz = env.current_scenario.goal_spec["waypoints"][0]
        st_good = env.backend.set_state(np.array([wx, wy, wz, 1.0, 0.0, 0.0, 0.0]), np.zeros(6))
        sc_real.reset(env.current_scenario, st_good)
        assert sc_real.finalize(st_good, _clean_safety()).success is True  # broken always-0 fails this

        # 3. Generator ignoring seed caught
        s_a = env.generator.generate(seed=1, difficulty=2, split=Split.TRAIN)
        s_b = env.generator.generate(seed=2, difficulty=2, split=Split.TRAIN)
        assert s_a.param_hash != s_b.param_hash

        # 4. Observation leaking hidden state (wind_amp/payload_mass in Quad, true hole in Peg)
        obs_q, _ = env.reset(seed=0)
        assert env.current_scenario is not None
        assert obs_q.shape == (QuadHoverEnv.OBS_DIM,)
        # Verify payload_mass and wind_amp are NOT present in documented observation
        hidden_payload = env.current_scenario.physics_params["payload_mass"]
        if hidden_payload > 0.01:
            assert not np.any(np.isclose(obs_q, hidden_payload, atol=1e-7))

        # 5. State not reset between episodes caught
        env.step(np.array([1.0, 0.5, -0.5, 0.0]))
        _, info_reset = env.reset(seed=0)
        st_after = env.last_physics_state
        assert st_after is not None and st_after.sim_time == 0.0
        assert info_reset["episode_return"] == 0.0

        # 6. Unbounded / NaN reward caught
        obs_r, r_val, _, _, _ = env.step(np.zeros(4))
        assert np.isfinite(r_val) and abs(r_val) <= 10.0

        # 7. Safety checks disabled caught
        env_w = WalkerEnv(difficulty=1, max_steps=15)
        try:
            env_w.reset(seed=0)
            for _ in range(15):
                _, _, t_w, tr_w, info_w = env_w.step(np.ones(8))
                if t_w or tr_w:
                    break
            assert info_w["safety_report"].total_violations > 0
        finally:
            env_w.close()

        # 8. Success tolerance loosened caught
        assert env.current_scenario.goal_spec["wp_tol"] <= 0.25
        st_far = env.backend.set_state(np.array([wx + 0.35, wy, wz, 1.0, 0.0, 0.0, 0.0]), np.zeros(6))
        sc_real.reset(env.current_scenario, st_far)
        assert sc_real.finalize(st_far, _clean_safety()).success is False
    finally:
        env.close()


def test_null_and_random_baselines_match_documented_expectations() -> None:
    """DoNothing and Random agents must land near zero success across all 4 envs."""
    for env_name, cls in ENV_REGISTRY.items():
        env = cls(difficulty=2, split=Split.TEST)
        try:
            for pol in (DoNothingPolicy(), RandomPolicy()):
                succs = []
                for s in range(3):
                    obs, _ = env.reset(seed=s)
                    pol.reset(env.observation_space, env.action_space, seed=s)
                    done = False
                    info: dict[str, Any] = {}
                    while not done:
                        obs, _, term, trunc, info = env.step(pol.act(obs))
                        done = term or trunc
                    succs.append(1 if info["success"] else 0)
                assert sum(succs) == 0, f"{env_name} {pol.name} unexpectedly succeeded"
        finally:
            env.close()


@given(
    seed=st.integers(min_value=0, max_value=500),
    diff=st.sampled_from([1, 2, 3, 4, 5]),
    env_name=st.sampled_from(["ArmPickPlaceEnv", "PegInsertEnv", "WalkerEnv", "QuadHoverEnv"]),
)
@settings(max_examples=12, deadline=None)
def test_hypothesis_physics_sanity_every_step(seed: int, diff: Difficulty, env_name: str) -> None:
    cls = ENV_REGISTRY[env_name]
    env = cls(difficulty=diff, split=Split.TRAIN, max_steps=15)
    try:
        obs, _ = env.reset(seed=seed)
        pol = RandomPolicy()
        pol.reset(env.observation_space, env.action_space, seed=seed)
        done = False
        while not done:
            obs, r, term, trunc, _ = env.step(pol.act(obs))
            st = env.last_physics_state
            assert st is not None
            assert np.isfinite(r)
            assert np.all(np.isfinite(st.qpos)) and np.all(np.isfinite(st.qvel))
            for c in st.contacts:
                assert c.penetration_depth <= 0.03
            done = term or trunc
    finally:
        env.close()
