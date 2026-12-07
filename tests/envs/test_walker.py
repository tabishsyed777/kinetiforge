"""Phase 4 tests for WalkerEnv: locomotion reward integrity, standing baseline, safety, terrain."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from kinetiforge.assets.walker import FALL_HEIGHT_Z, FALL_PITCH_RAD
from kinetiforge.core.evaluator import Evaluator
from kinetiforge.core.replay import ReplayVerifier
from kinetiforge.core.types import Split
from kinetiforge.envs.walker import WalkerEnv, WalkerGenerator, WalkerScorer, is_walker_fallen
from kinetiforge.policies import DoNothingPolicy, RandomPolicy
from kinetiforge.policies.walker_expert import WalkerGaitExpert, WalkerStandPolicy


def test_walker_spaces_and_terrain_by_difficulty() -> None:
    gen = WalkerGenerator()
    s1 = gen.generate(seed=1, difficulty=1, split=Split.TRAIN)
    s3 = gen.generate(seed=1, difficulty=3, split=Split.TRAIN)
    assert len(s1.initial_state["terrain_bumps"]) == 0
    assert len(s3.initial_state["terrain_bumps"]) >= 4
    assert s3.goal_spec["target_velocity"] > s1.goal_spec["target_velocity"]

    env = WalkerEnv(difficulty=2)
    try:
        obs, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs)
        assert obs.shape == (WalkerEnv.OBS_DIM,)
    finally:
        env.close()


def test_fallen_walker_gets_zero_locomotion_reward_and_fall_safety_event() -> None:
    env = WalkerEnv(difficulty=1, max_steps=100)
    try:
        env.reset(seed=0)
        pol = DoNothingPolicy()
        pol.reset(env.observation_space, env.action_space)
        rewards: list[float] = []
        done = False
        while not done:
            _, r, term, trunc, info = env.step(pol.act(None))
            rewards.append(r)
            done = term or trunc
        assert info["termination_reason"] == "fall"
        assert info["safety_report"].fall_events == 1
        assert info["score_result"].success is False
        assert info["score_result"].score == 0.0
        assert info["score_result"].failure_mode == "fallen"

        # Directly verify fallen state yields exactly 0.0 locomotion reward
        st = env.last_physics_state
        assert st is not None and is_walker_fallen(st)
        assert env._compute_step_reward(st, st, np.zeros(8)) == 0.0

        # Also verify pitch-based fall trigger
        qpos = st.qpos.copy()
        qpos[1] = 0.0
        qpos[2] = FALL_PITCH_RAD + 0.1
        st_pitched = env.backend.set_state(qpos, np.zeros(env.backend.nv))
        assert is_walker_fallen(st_pitched)
        assert st_pitched.body_xpos["torso"][2] > FALL_HEIGHT_Z
        assert env._compute_step_reward(st_pitched, st_pitched, np.zeros(8)) == 0.0
    finally:
        env.close()


def test_standing_baseline_stays_upright_but_earns_zero_locomotion_reward() -> None:
    """A stationary standing robot must NOT fall and must NOT farm locomotion reward."""
    stand = WalkerStandPolicy()
    assert stand.uses_privileged_state is False

    env = WalkerEnv(difficulty=1, max_steps=150)
    try:
        obs, _ = env.reset(seed=0)
        stand.reset(env.observation_space, env.action_space)
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(stand.act(obs))
            assert r <= 0.0
            done = term or trunc
        assert info["termination_reason"] is None
        assert info["safety_report"].fall_events == 0
        assert info["episode_return"] <= 0.0
        assert info["score_result"].success is False
        assert info["score_result"].score == 0.0
        assert info["score_result"].failure_mode == "stationary"
    finally:
        env.close()


def test_walker_gait_expert_beats_do_nothing_and_standing_baseline() -> None:
    expert = WalkerGaitExpert()
    stand = WalkerStandPolicy()
    assert expert.uses_privileged_state is False

    evaluator = Evaluator(bootstrap_resamples=200, bootstrap_seed=11)
    summaries, _ = evaluator.evaluate(
        env_factory=lambda d, s: WalkerEnv(difficulty=d, split=s),
        policies=[stand, expert],
        difficulties=[1, 2, 3],
        splits=[Split.TRAIN],
        seeds=[0, 1, 2],
        do_nothing_policy=DoNothingPolicy(),
    )
    for d in (1, 2, 3):
        st_sum = next(s for s in summaries if s.difficulty == d and s.policy_name == stand.name)
        ex_sum = next(s for s in summaries if s.difficulty == d and s.policy_name == expert.name)
        assert st_sum.mean_score == 0.0
        assert ex_sum.success_rate >= 0.66
        assert ex_sum.delta_over_do_nothing is not None and ex_sum.delta_over_do_nothing > 0.45


def test_walker_safety_tracks_torque_saturation_independently() -> None:
    env = WalkerEnv(difficulty=1, max_steps=20)
    try:
        env.reset(seed=0)
        done = False
        while not done:
            _, _, term, trunc, info = env.step(np.ones(8, dtype=np.float64))
            done = term or trunc
        rep = info["safety_report"]
        assert rep.torque_saturation_steps >= 1
        assert rep.total_violations >= rep.torque_saturation_steps
    finally:
        env.close()


def test_walker_rewards_bounded_and_physics_sane() -> None:
    for mode in ("dense", "sparse"):
        env = WalkerEnv(difficulty=2, reward_mode=mode, max_steps=60)
        try:
            obs, _ = env.reset(seed=4)
            pol = RandomPolicy()
            pol.reset(env.observation_space, env.action_space, seed=4)
            done = False
            while not done:
                obs, r, term, trunc, info = env.step(pol.act(obs))
                assert np.isfinite(r)
                if mode == "dense":
                    assert -1.0 <= r <= 1.5
                else:
                    assert r in (0.0, 1.0)
                st = env.last_physics_state
                assert st is not None and np.all(np.isfinite(st.qpos))
                for c in st.contacts:
                    assert c.penetration_depth <= 0.025
                done = term or trunc
        finally:
            env.close()


def test_walker_scorer_rejects_stationary_even_without_fall() -> None:
    env = WalkerEnv(difficulty=1)
    try:
        env.reset(seed=0)
        assert env.current_scenario is not None
        st = env.last_physics_state
        assert st is not None
        scorer = WalkerScorer()
        scorer.reset(env.current_scenario, st)
        env.safety_monitor.reset()
        res = scorer.finalize(st, env.safety_monitor.build_report())
        assert res.success is False
        assert res.score == 0.0
        assert res.failure_mode == "stationary"
    finally:
        env.close()


def test_walker_deterministic_replay(tmp_path: Path) -> None:
    rp = tmp_path / "walker.jsonl"
    env = WalkerEnv(difficulty=2, max_steps=60, replay_path=rp)
    exp = WalkerGaitExpert()
    try:
        obs, _ = env.reset(seed=5)
        exp.reset(env.observation_space, env.action_space, seed=5)
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(exp.act(obs))
            done = term or trunc
        sha = info["trajectory_sha256"]
    finally:
        env.close()

    res = ReplayVerifier().verify_file(
        lambda d, s: WalkerEnv(difficulty=d, split=Split(s), max_steps=60),
        rp,
        atol=0.0,
    )
    assert res.matched and res.recorded_trajectory_sha256 == sha
