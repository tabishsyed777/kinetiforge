"""Phase 5 tests for QuadHoverEnv: analytic hover/free-fall dynamics, PID tracking, scorer."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from kinetiforge.assets.quad_hover import GRAVITY, MAX_THRUST
from kinetiforge.core.evaluator import Evaluator
from kinetiforge.core.replay import ReplayVerifier
from kinetiforge.core.types import Split
from kinetiforge.envs.quad_hover import QuadHoverEnv, QuadHoverGenerator, QuadHoverScorer
from kinetiforge.policies import DoNothingPolicy, RandomPolicy
from kinetiforge.policies.quad_pid import QuadPIDPolicy


def test_analytic_hover_thrust_equals_mg() -> None:
    """Equilibrium hover requires T = m_total * g; zero vertical drift over 250 steps."""
    for difficulty in (1, 4):
        env = QuadHoverEnv(difficulty=difficulty, split=Split.TRAIN)
        try:
            env.reset(seed=0)
            assert env.current_scenario is not None
            total_mass = float(env.current_scenario.physics_params["mass:quad"])
            # Disable wind disturbance on backend check to isolate vertical hover equilibrium
            st0 = env.backend.set_state(
                np.array([0.0, 0.0, 1.5, 1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                np.zeros(env.backend.nv, dtype=np.float64),
            )
            z0 = float(st0.qpos[2])
            hover_thrust = total_mass * GRAVITY
            ctrl = np.array([hover_thrust, 0.0, 0.0, 0.0], dtype=np.float64)
            st = env.backend.step(ctrl, n_substeps=250)
            assert abs(float(st.qpos[2]) - z0) <= 1.0e-8
            assert abs(float(st.qvel[2])) <= 1.0e-8
            assert abs(float(st.ctrl[0]) - total_mass * GRAVITY) <= 1.0e-12
        finally:
            env.close()


def test_analytic_free_fall_without_thrust() -> None:
    """With zero thrust (action[0] = -1.0 -> ctrl[0] = 0), z(t) = z0 - 0.5 * g * t^2."""
    env = QuadHoverEnv(difficulty=1, max_steps=50)
    try:
        env.reset(seed=0)
        st0 = env.backend.set_state(
            np.array([0.0, 0.0, 2.5, 1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            np.zeros(env.backend.nv, dtype=np.float64),
        )
        env._last_state = st0
        z0 = float(st0.qpos[2])

        zero_thrust_action = np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        for step_k in range(1, 26):
            _, _, term, trunc, _ = env.step(zero_thrust_action)
            assert not term and not trunc
            st = env.last_physics_state
            assert st is not None
            assert float(st.ctrl[0]) == 0.0
            t = step_k * env.frame_skip * env.backend.dt
            z_analytic = z0 - 0.5 * GRAVITY * (t**2)
            assert abs(float(st.qpos[2]) - z_analytic) <= 1.0e-5
    finally:
        env.close()


def test_quad_pid_tracks_waypoints_using_documented_obs_only() -> None:
    pid = QuadPIDPolicy()
    assert pid.uses_privileged_state is False

    evaluator = Evaluator(bootstrap_resamples=200, bootstrap_seed=9)
    summaries, _ = evaluator.evaluate(
        env_factory=lambda d, s: QuadHoverEnv(difficulty=d, split=s),
        policies=[pid],
        difficulties=[1, 2, 3, 4],
        splits=[Split.TRAIN],
        seeds=[0, 1, 2, 3],
        do_nothing_policy=DoNothingPolicy(),
    )
    for d in (1, 2, 3, 4):
        dn = next(s for s in summaries if s.difficulty == d and s.policy_name == "do_nothing")
        ex = next(s for s in summaries if s.difficulty == d and s.policy_name == pid.name)
        assert dn.success_rate == 0.0
        assert ex.success_rate >= 0.75
        assert ex.delta_over_do_nothing is not None and ex.delta_over_do_nothing > 0.45


def test_quad_scorer_records_wp_error_crash_flag_and_energy() -> None:
    env = QuadHoverEnv(difficulty=1, max_steps=150)
    try:
        # 1. Crash via DoNothing
        env.reset(seed=0)
        dn = DoNothingPolicy()
        dn.reset(env.observation_space, env.action_space)
        done = False
        while not done:
            _, _, term, trunc, info = env.step(dn.act(None))
            done = term or trunc
        sr_crash = info["score_result"]
        assert sr_crash.success is False
        assert sr_crash.score == 0.0
        assert sr_crash.metrics["crashed"] == 1.0
        assert sr_crash.failure_mode == "crashed"

        # 2. PID hover achieves low waypoint error, zero crash, positive finite energy
        obs, _ = env.reset(seed=0)
        pid = QuadPIDPolicy()
        pid.reset(env.observation_space, env.action_space)
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(pid.act(obs))
            done = term or trunc
        sr_pid = info["score_result"]
        assert sr_pid.success is True
        assert sr_pid.metrics["crashed"] == 0.0
        assert sr_pid.metrics["final_wp_error"] <= 0.22
        assert sr_pid.metrics["energy_use"] > 0.0
        assert 0.0 < sr_pid.score <= 1.0
    finally:
        env.close()


def test_quad_wind_and_payload_difficulty_and_ood_scaling() -> None:
    gen = QuadHoverGenerator()
    s1 = gen.generate(seed=5, difficulty=1, split=Split.TRAIN)
    s5 = gen.generate(seed=5, difficulty=5, split=Split.TRAIN)
    s5_ood = gen.generate(seed=5, difficulty=5, split=Split.OOD)
    assert s5.physics_params["wind_amp"] > s1.physics_params["wind_amp"]
    assert s5_ood.physics_params["wind_amp"] > s5.physics_params["wind_amp"]
    assert s5_ood.physics_params["payload_mass"] > s1.physics_params["payload_mass"]
    assert len(s5.goal_spec["waypoints"]) >= 3


def test_quad_rewards_bounded_and_physics_sane() -> None:
    for mode in ("dense", "sparse"):
        env = QuadHoverEnv(difficulty=3, reward_mode=mode, max_steps=60)
        try:
            obs, _ = env.reset(seed=7)
            pol = RandomPolicy()
            pol.reset(env.observation_space, env.action_space, seed=7)
            done = False
            while not done:
                obs, r, term, trunc, info = env.step(pol.act(obs))
                assert np.isfinite(r)
                if mode == "dense":
                    assert -1.5 <= r <= 1.5
                else:
                    assert r in (0.0, 1.0)
                st = env.last_physics_state
                assert st is not None and np.all(np.isfinite(st.qpos))
                assert 0.0 <= float(st.ctrl[0]) <= MAX_THRUST + 1e-9
                done = term or trunc
        finally:
            env.close()


def test_quad_deterministic_replay(tmp_path: Path) -> None:
    rp = tmp_path / "quad.jsonl"
    env = QuadHoverEnv(difficulty=2, max_steps=80, replay_path=rp)
    pid = QuadPIDPolicy()
    try:
        obs, _ = env.reset(seed=3)
        pid.reset(env.observation_space, env.action_space, seed=3)
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(pid.act(obs))
            done = term or trunc
        sha = info["trajectory_sha256"]
    finally:
        env.close()

    res = ReplayVerifier().verify_file(
        lambda d, s: QuadHoverEnv(difficulty=d, split=Split(s), max_steps=80),
        rp,
        atol=0.0,
    )
    assert res.matched and res.recorded_trajectory_sha256 == sha


def test_quad_scorer_direct_energy_and_wp_init() -> None:
    env = QuadHoverEnv(difficulty=1)
    try:
        env.reset(seed=0)
        assert env.current_scenario is not None
        st = env.last_physics_state
        assert st is not None
        sc = QuadHoverScorer()
        sc.reset(env.current_scenario, st)
        assert sc.remaining_fraction() == 1.0
    finally:
        env.close()
