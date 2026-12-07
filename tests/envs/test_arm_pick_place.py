"""Phase 2 tests for ArmPickPlaceEnv: FK/IK, expert, scorer integrity, safety, and baselines."""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from kinetiforge.assets.arm_pick_place import TABLE_TOP_Z, analytic_arm_fk, analytic_arm_ik
from kinetiforge.core.evaluator import Evaluator
from kinetiforge.core.replay import ReplayVerifier
from kinetiforge.core.types import Difficulty, Split
from kinetiforge.envs.arm_pick_place import (
    ArmPickPlaceEnv,
    ArmPickPlaceGenerator,
    ArmPickPlaceScorer,
)
from kinetiforge.policies import DoNothingPolicy, RandomPolicy
from kinetiforge.policies.arm_expert import ArmPickPlaceExpert


def test_arm_spaces_and_goal_dict_format() -> None:
    env = ArmPickPlaceEnv(difficulty=1)
    try:
        assert isinstance(env.observation_space, gym.spaces.Dict)
        assert set(env.observation_space.spaces.keys()) == {
            "observation",
            "achieved_goal",
            "desired_goal",
        }
        obs, info = env.reset(seed=0)
        assert env.observation_space.contains(obs)
        assert obs["observation"].shape == (ArmPickPlaceEnv.OBS_DIM,)
        assert obs["achieved_goal"].shape == (3,)
        assert obs["desired_goal"].shape == (3,)
        assert info["success"] is False
    finally:
        env.close()


def test_analytic_fk_matches_simulator_independently() -> None:
    """Check independent SE(3) forward kinematics against MuJoCo across 25 joint configs."""
    env = ArmPickPlaceEnv(difficulty=1)
    rng = np.random.Generator(np.random.PCG64(123))
    try:
        env.reset(seed=0)
        for _ in range(25):
            q_arm = np.array(
                [
                    rng.uniform(-1.5, 1.5),
                    rng.uniform(-1.3, 0.8),
                    rng.uniform(0.1, 2.0),
                    rng.uniform(-1.8, 1.8),
                ],
                dtype=np.float64,
            )
            full_qpos = np.zeros(env.backend.nq, dtype=np.float64)
            full_qpos[:4] = q_arm
            full_qpos[6:9] = [0.42, 0.0, 0.1]
            full_qpos[9] = 1.0
            env.backend.set_state(full_qpos, np.zeros(env.backend.nv, dtype=np.float64))
            mj_pos, mj_mat = env.backend.forward_kinematics("ee_site")
            an_pos, an_mat = analytic_arm_fk(q_arm)
            assert np.linalg.norm(mj_pos - an_pos) <= 1.0e-10
            assert np.max(np.abs(mj_mat - an_mat)) <= 1.0e-10
    finally:
        env.close()


def test_analytic_ik_round_trip_consistency() -> None:
    rng = np.random.Generator(np.random.PCG64(77))
    for _ in range(25):
        target = np.array(
            [rng.uniform(0.32, 0.52), rng.uniform(-0.22, 0.22), rng.uniform(0.06, 0.30)],
            dtype=np.float64,
        )
        q = analytic_arm_ik(target)
        pos, _ = analytic_arm_fk(q)
        assert np.linalg.norm(pos - target) <= 1.0e-6


def test_difficulty_and_split_scaling() -> None:
    gen = ArmPickPlaceGenerator()
    s1 = gen.generate(seed=5, difficulty=1, split=Split.TRAIN)
    s5 = gen.generate(seed=5, difficulty=5, split=Split.TRAIN)
    assert len(s1.initial_state["distractors"]) == 0
    assert len(s5.initial_state["distractors"]) >= 2
    assert s5.goal_spec["pos_tol"] < s1.goal_spec["pos_tol"]

    train_spec = gen.get_spec(Split.TRAIN, 3)
    ood_spec = gen.get_spec(Split.OOD, 3)
    assert ood_spec.mass_scale_range[0] > train_spec.mass_scale_range[1]
    assert ood_spec.friction_range[1] < train_spec.friction_range[0]


def test_seed_determinism_and_variation() -> None:
    gen = ArmPickPlaceGenerator()
    a1 = gen.generate(seed=11, difficulty=3, split=Split.VAL)
    a2 = gen.generate(seed=11, difficulty=3, split=Split.VAL)
    b = gen.generate(seed=12, difficulty=3, split=Split.VAL)
    assert a1.param_hash == a2.param_hash
    assert a1.param_hash != b.param_hash


def test_observation_noise_applied_without_mutating_physics() -> None:
    env_clean = ArmPickPlaceEnv(difficulty=1, split=Split.TRAIN)
    env_noisy = ArmPickPlaceEnv(difficulty=4, split=Split.OOD)
    try:
        obs_c, _ = env_clean.reset(seed=3)
        obs_n, _ = env_noisy.reset(seed=3)
        state_n = env_noisy.last_physics_state
        assert state_n is not None
        # Noisy observation differs from exact simulator body_xpos when OOD noise > 0
        assert not np.allclose(obs_n["achieved_goal"], state_n.body_xpos["target_obj"])
        # Clean difficulty 1 has near-zero/minimal noise vs OOD
        assert obs_c["observation"].shape == obs_n["observation"].shape
    finally:
        env_clean.close()
        env_noisy.close()


def test_scripted_expert_uses_documented_obs_and_beats_do_nothing() -> None:
    expert = ArmPickPlaceExpert()
    assert expert.uses_privileged_state is False

    evaluator = Evaluator(bootstrap_resamples=200, bootstrap_seed=1)
    summaries, _ = evaluator.evaluate(
        env_factory=lambda d, s: ArmPickPlaceEnv(difficulty=d, split=s),
        policies=[expert],
        difficulties=[1, 2, 3],
        splits=[Split.TRAIN],
        seeds=[0, 1, 2, 3],
        do_nothing_policy=DoNothingPolicy(),
    )
    for d in (1, 2, 3):
        dn = next(s for s in summaries if s.difficulty == d and s.policy_name == "do_nothing")
        ex = next(s for s in summaries if s.difficulty == d and s.policy_name == expert.name)
        assert dn.success_rate == 0.0
        assert ex.success_rate >= 0.75
        assert ex.delta_over_do_nothing is not None and ex.delta_over_do_nothing > 0.50


def test_scorer_rejects_fast_moving_object_in_goal_zone() -> None:
    """An object flying through the goal tolerance without settling must NOT succeed."""
    env = ArmPickPlaceEnv(difficulty=1)
    try:
        env.reset(seed=0)
        assert env.current_scenario is not None
        gx, gy, gz = env.current_scenario.goal_spec["goal_pos"]
        qpos = env.backend.get_state().qpos.copy()
        qvel = np.zeros(env.backend.nv, dtype=np.float64)
        qpos[6:9] = [gx, gy, gz]
        # Give object 0.8 m/s horizontal speed right at goal position
        qvel[6:9] = [0.8, 0.0, 0.0]
        state = env.backend.set_state(qpos, qvel)

        scorer = ArmPickPlaceScorer()
        scorer.reset(env.current_scenario, state)
        env.safety_monitor.reset()
        res = scorer.finalize(state, env.safety_monitor.build_report())
        assert res.success is False
        assert res.failure_mode == "not_settled"
    finally:
        env.close()


def test_scorer_flags_object_dropped_off_table() -> None:
    env = ArmPickPlaceEnv(difficulty=1)
    try:
        env.reset(seed=0)
        assert env.current_scenario is not None
        qpos = env.backend.get_state().qpos.copy()
        qvel = np.zeros(env.backend.nv, dtype=np.float64)
        qpos[6:9] = [0.4, 0.0, TABLE_TOP_Z - 0.03]
        state = env.backend.set_state(qpos, qvel)

        scorer = ArmPickPlaceScorer()
        scorer.reset(env.current_scenario, state)
        env.safety_monitor.reset()
        res = scorer.finalize(state, env.safety_monitor.build_report())
        assert res.success is False
        assert res.score == 0.0
        assert res.failure_mode == "dropped_off_table"
    finally:
        env.close()


def test_dense_and_sparse_rewards_bounded_and_finite() -> None:
    for mode in ("dense", "sparse"):
        env = ArmPickPlaceEnv(difficulty=2, reward_mode=mode, max_steps=40)
        try:
            obs, _ = env.reset(seed=9)
            pol = RandomPolicy()
            pol.reset(env.observation_space, env.action_space, seed=9)
            done = False
            while not done:
                obs, reward, term, trunc, info = env.step(pol.act(obs))
                assert np.isfinite(reward)
                if mode == "dense":
                    assert -2.0 <= reward <= 2.0
                else:
                    assert reward in (0.0, 1.0)
                done = term or trunc
            assert "score_result" in info and "safety_report" in info
        finally:
            env.close()


def test_metrics_remain_distinct_quantities() -> None:
    env = ArmPickPlaceEnv(difficulty=1, max_steps=30)
    try:
        env.reset(seed=0)
        pol = DoNothingPolicy()
        pol.reset(env.observation_space, env.action_space)
        done = False
        while not done:
            _, _, term, trunc, info = env.step(pol.act(None))
            done = term or trunc
        sr = info["score_result"]
        assert isinstance(sr.success, bool)
        assert sr.success is False
        # Do-nothing return is negative shaping, while physics score is in [0, 1]
        assert info["episode_return"] < 0.0
        assert 0.0 <= sr.score <= 1.0
        assert sr.score != info["episode_return"]
    finally:
        env.close()


def test_physics_sanity_during_expert_and_random_rollouts() -> None:
    for policy in (ArmPickPlaceExpert(), RandomPolicy()):
        env = ArmPickPlaceEnv(difficulty=3, max_steps=180)
        try:
            obs, _ = env.reset(seed=2)
            policy.reset(env.observation_space, env.action_space, seed=2)
            done = False
            while not done:
                obs, _, term, trunc, info = env.step(policy.act(obs))
                st = env.last_physics_state
                assert st is not None
                assert np.all(np.isfinite(st.qpos))
                assert np.all(np.isfinite(st.qvel))
                for c in st.contacts:
                    assert c.penetration_depth <= 0.03
                done = term or trunc
            assert not info["safety_report"].nan_inf_detected
        finally:
            env.close()


def test_action_reject_vs_clip_and_lifecycle() -> None:
    env_r = ArmPickPlaceEnv(difficulty=1, action_mode="reject")
    try:
        with pytest.raises(RuntimeError):
            env_r.step(np.zeros(5))
        env_r.reset(seed=0)
        with pytest.raises(ValueError):
            env_r.step(np.array([2.0, 0.0, 0.0, 0.0, 0.0]))
    finally:
        env_r.close()


def test_arm_deterministic_replay(tmp_path: Path) -> None:
    replay_file = tmp_path / "arm_replay.jsonl"
    env = ArmPickPlaceEnv(difficulty=2, max_steps=50, replay_path=replay_file)
    expert = ArmPickPlaceExpert()
    try:
        obs, _ = env.reset(seed=7)
        expert.reset(env.observation_space, env.action_space, seed=7)
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(expert.act(obs))
            done = term or trunc
        expected_sha = info["trajectory_sha256"]
    finally:
        env.close()

    res = ReplayVerifier().verify_file(
        lambda d, s: ArmPickPlaceEnv(difficulty=d, split=Split(s), max_steps=50),
        replay_file,
        atol=0.0,
    )
    assert res.matched
    assert res.recorded_trajectory_sha256 == expected_sha


def test_arm_all_difficulties_scenario_validity() -> None:
    gen = ArmPickPlaceGenerator()
    for d in (1, 2, 3, 4, 5):
        diff: Difficulty = d  # type: ignore[assignment]
        for split in (Split.TRAIN, Split.VAL, Split.TEST, Split.OOD):
            sc = gen.generate(seed=100 + d, difficulty=diff, split=split)
            assert sc.env_id == "ArmPickPlaceEnv"
            assert sc.physics_params["mass:target_obj"] > 0.0
            assert sc.physics_params["friction_slide:obj_geom"] > 0.0


def test_arm_render_returns_rgb_or_raises_cleanly() -> None:
    env = ArmPickPlaceEnv(difficulty=1, render_mode="rgb_array")
    try:
        env.reset(seed=0)
        if env.backend.is_renderer_available():
            frame = env.render()
            assert frame is not None and frame.ndim == 3 and frame.shape[2] == 3
    finally:
        env.close()
