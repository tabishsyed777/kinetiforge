"""Phase 3 tests for PegInsertEnv: geometric clearance, jam/wedge classification, force safety."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from kinetiforge.core.evaluator import Evaluator
from kinetiforge.core.replay import ReplayVerifier
from kinetiforge.core.safety import SafetyReport
from kinetiforge.core.types import Split
from kinetiforge.envs.peg_insert import (
    PegInsertEnv,
    PegInsertGenerator,
    PegInsertScorer,
    classify_peg_state,
)
from kinetiforge.policies import DoNothingPolicy, RandomPolicy
from kinetiforge.policies.peg_expert import PegInsertExpert


def test_peg_spaces_and_scenario_determinism() -> None:
    gen = PegInsertGenerator()
    s1 = gen.generate(seed=10, difficulty=1, split=Split.TRAIN)
    s5 = gen.generate(seed=10, difficulty=5, split=Split.TRAIN)
    assert s5.goal_spec["clearance"] < s1.goal_spec["clearance"]
    assert s1.param_hash == gen.generate(seed=10, difficulty=1, split=Split.TRAIN).param_hash

    env = PegInsertEnv(difficulty=2)
    try:
        obs, _ = env.reset(seed=4)
        assert env.observation_space.contains(obs)
        assert obs.shape == (PegInsertEnv.OBS_DIM,)
    finally:
        env.close()


def test_geometric_impossibility_outside_clearance() -> None:
    """Success must be impossible both physically and in Scorer outside hole clearance."""
    env = PegInsertEnv(difficulty=3, max_steps=60)
    try:
        env.reset(seed=1)
        assert env.current_scenario is not None
        hx, hy, hz = env.current_scenario.goal_spec["hole_pos"]
        clearance = float(env.current_scenario.goal_spec["clearance"])

        # 1. Physical geometric check: place peg outside clearance (offset = clearance + 0.008m)
        # above rim and push straight down — MuJoCo walls must prevent insertion below rim.
        offset_x = hx + clearance + 0.008
        start_z = hz + 0.11 / 2.0 + 0.045
        qpos = np.array([offset_x, hy, hz + 0.015 - start_z + 0.11 / 2.0, 0.0, 0.0], dtype=np.float64)
        env.backend.set_state(qpos, np.zeros(env.backend.nv, dtype=np.float64))
        for _ in range(30):
            st = env.backend.step(np.array([offset_x, hy, -0.17, 0.0, 0.0]), n_substeps=6)
        tip = st.site_xpos["peg_tip_site"]
        depth = float(hz - tip[2])
        assert depth < 0.01, f"Peg physically penetrated outside hole clearance: depth={depth}"

        # 2. Scorer geometric check across radial offsets outside clearance
        scorer = PegInsertScorer()
        scorer.reset(env.current_scenario, st)
        for radial_offset in (clearance + 0.003, clearance + 0.008, clearance + 0.020):
            ok, mode = classify_peg_state(
                depth=0.055,
                radial_err=radial_offset,
                tilt_rad=0.0,
                speed=0.0,
                max_contact_force=5.0,
                clearance=clearance,
                depth_threshold=0.048,
                force_limit=75.0,
                excessive_force_steps=0,
            )
            assert ok is False
            assert mode != "excessive_force"
    finally:
        env.close()


def test_excessive_contact_force_causes_safety_violation_and_disqualifies_success() -> None:
    """Excessive contact force must register as a SafetyViolation, not just lower score."""
    env = PegInsertEnv(difficulty=1, max_steps=40)
    try:
        env.reset(seed=0)
        assert env.current_scenario is not None
        hx, hy, hz = env.current_scenario.goal_spec["hole_pos"]

        # Slam peg violently downward onto the rim offset so force exceeds 75 N
        offset_x = hx + 0.022
        for _ in range(25):
            # Compute action pushing strongly toward rim wall & floor
            st = env.last_physics_state
            assert st is not None
            action = np.array(
                [
                    np.clip((offset_x - st.qpos[0]) / 0.008, -1.0, 1.0),
                    np.clip((hy - st.qpos[1]) / 0.008, -1.0, 1.0),
                    -1.0,
                    0.0,
                    0.0,
                ],
                dtype=np.float64,
            )
            _, _, term, trunc, info = env.step(action)
            if term or trunc:
                break

        # Also test Scorer directly with excessive_force_steps > 0 even at full depth
        ok, mode = classify_peg_state(
            depth=0.055,
            radial_err=0.001,
            tilt_rad=0.01,
            speed=0.0,
            max_contact_force=95.0,
            clearance=0.0075,
            depth_threshold=0.048,
            force_limit=75.0,
            excessive_force_steps=2,
        )
        assert ok is False
        assert mode == "excessive_force"

        dummy_report = SafetyReport(
            total_violations=2,
            joint_limit_hits=0,
            torque_saturation_steps=0,
            self_collision_steps=0,
            excessive_force_steps=2,
            fall_events=0,
            penetration_violations=0,
            nan_inf_detected=False,
            max_contact_force=95.0,
            max_penetration_depth=0.002,
        )
        scorer = PegInsertScorer()
        st_final = env.last_physics_state
        assert st_final is not None
        scorer.reset(env.current_scenario, st_final)
        res = scorer.finalize(st_final, dummy_report)
        assert res.success is False
        assert res.score == 0.0
        assert res.safety is not None and res.safety.excessive_force_steps == 2
    finally:
        env.close()


def test_jammed_and_wedged_classification() -> None:
    """Verify jammed (low tilt, binding/high force) vs wedged (high tilt, opposing contact)."""
    # Wedged: inside hole, tilted > 0.075 rad, moderate contact force / stalled
    ok_w, mode_w = classify_peg_state(
        depth=0.022,
        radial_err=0.002,
        tilt_rad=0.14,
        speed=0.005,
        max_contact_force=18.0,
        clearance=0.005,
        depth_threshold=0.048,
        force_limit=75.0,
        excessive_force_steps=0,
    )
    assert ok_w is False and mode_w == "wedged"

    # Jammed: inside hole, nearly upright (tilt <= 0.075 rad), stalled under axial/friction binding
    ok_j, mode_j = classify_peg_state(
        depth=0.022,
        radial_err=0.002,
        tilt_rad=0.02,
        speed=0.005,
        max_contact_force=20.0,
        clearance=0.005,
        depth_threshold=0.048,
        force_limit=75.0,
        excessive_force_steps=0,
    )
    assert ok_j is False and mode_j == "jammed"

    # Physical MuJoCo wedged state: insert partially and apply large tilt
    env = PegInsertEnv(difficulty=1, max_steps=60)
    try:
        env.reset(seed=0)
        assert env.current_scenario is not None
        hx, hy, hz = env.current_scenario.goal_spec["hole_pos"]
        start_z = hz + 0.11 / 2.0 + 0.045
        # Place peg tip 2 cm deep in hole with 0.18 rad tilt
        pz_target = (hz - 0.020 + 0.11 / 2.0) - start_z
        qpos = np.array([hx, hy, pz_target, 0.25, 0.0], dtype=np.float64)
        env.backend.set_state(qpos, np.zeros(env.backend.nv, dtype=np.float64))
        st = env.backend.step(np.array([hx, hy, pz_target - 0.02, 0.35, 0.0]), n_substeps=150)

        scorer = PegInsertScorer()
        scorer.reset(env.current_scenario, st)
        scorer.observe_step(1, st, np.zeros(5), [])
        env.safety_monitor.reset()
        res = scorer.finalize(st, env.safety_monitor.build_report())
        assert res.success is False
        assert res.failure_mode == "wedged"
    finally:
        env.close()


def test_peg_expert_solves_easy_and_beats_do_nothing() -> None:
    expert = PegInsertExpert()
    assert expert.uses_privileged_state is False
    evaluator = Evaluator(bootstrap_resamples=200, bootstrap_seed=3)
    summaries, _ = evaluator.evaluate(
        env_factory=lambda d, s: PegInsertEnv(difficulty=d, split=s),
        policies=[expert],
        difficulties=[1, 2],
        splits=[Split.TRAIN],
        seeds=[0, 1, 2, 3, 4],
        do_nothing_policy=DoNothingPolicy(),
    )
    d1_ex = next(s for s in summaries if s.difficulty == 1 and s.policy_name == expert.name)
    d2_ex = next(s for s in summaries if s.difficulty == 2 and s.policy_name == expert.name)
    assert d1_ex.success_rate >= 0.80
    assert d1_ex.delta_over_do_nothing is not None and d1_ex.delta_over_do_nothing > 0.70
    assert d2_ex.delta_over_do_nothing is not None and d2_ex.delta_over_do_nothing > 0.40


def test_peg_rewards_bounded_and_physics_sane() -> None:
    for mode in ("dense", "sparse"):
        env = PegInsertEnv(difficulty=3, reward_mode=mode, max_steps=50)
        try:
            obs, _ = env.reset(seed=6)
            pol = RandomPolicy()
            pol.reset(env.observation_space, env.action_space, seed=6)
            done = False
            while not done:
                obs, r, term, trunc, info = env.step(pol.act(obs))
                assert np.isfinite(r)
                if mode == "dense":
                    assert -2.0 <= r <= 2.0
                else:
                    assert r in (0.0, 1.0)
                st = env.last_physics_state
                assert st is not None and np.all(np.isfinite(st.qpos))
                done = term or trunc
        finally:
            env.close()


def test_peg_deterministic_replay(tmp_path: Path) -> None:
    rp = tmp_path / "peg.jsonl"
    env = PegInsertEnv(difficulty=1, max_steps=60, replay_path=rp)
    exp = PegInsertExpert()
    try:
        obs, _ = env.reset(seed=2)
        exp.reset(env.observation_space, env.action_space, seed=2)
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(exp.act(obs))
            done = term or trunc
        sha = info["trajectory_sha256"]
    finally:
        env.close()

    res = ReplayVerifier().verify_file(
        lambda d, s: PegInsertEnv(difficulty=d, split=Split(s), max_steps=60),
        rp,
        atol=0.0,
    )
    assert res.matched and res.recorded_trajectory_sha256 == sha
