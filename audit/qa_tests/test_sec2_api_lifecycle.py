"""Section 2 QA tests: Gymnasium API, lifecycle, malformed/budget actions, reset & isolation."""

from __future__ import annotations

import numpy as np
import pytest
from audit.adapter import ENV_NAMES, make_env
from gymnasium.utils.env_checker import check_env

from kinetiforge.core.env import EnvLifecycleState
from kinetiforge.core.types import Split


@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_sec2_gymnasium_env_checker_passes(env_name: str) -> None:
    env = make_env(env_name, difficulty=1, split=Split.TEST)
    try:
        check_env(env.unwrapped, skip_render_check=True)
    finally:
        env.close()


@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_sec2_lifecycle_and_resource_cleanup(env_name: str) -> None:
    env = make_env(env_name, difficulty=1, split=Split.TEST, max_steps=5)
    assert env.lifecycle_state == EnvLifecycleState.UNINITIALIZED

    with pytest.raises(RuntimeError):
        env.step(np.zeros(env.action_space.shape, dtype=np.float64))  # type: ignore[arg-type]

    obs, info = env.reset(seed=7)
    assert env.observation_space.contains(obs)
    assert isinstance(info, dict)

    zero_act = np.zeros(env.action_space.shape, dtype=np.float64)  # type: ignore[arg-type]
    terminated = False
    truncated = False
    steps = 0
    while not (terminated or truncated):
        step_out = env.step(zero_act)
        assert len(step_out) == 5
        obs, rew, terminated, truncated, info = step_out
        assert env.observation_space.contains(obs)
        assert isinstance(rew, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        steps += 1
        assert steps <= 5

    # If it didn't terminate early (fall/crash), step budget triggers truncated=True
    if not terminated:
        assert truncated is True and steps == 5
    assert "score_result" in info and "safety_report" in info
    assert info["success"] == info["score_result"].success

    with pytest.raises(RuntimeError):
        env.step(zero_act)

    env.close()
    env.close()  # idempotent
    assert env.lifecycle_state == EnvLifecycleState.CLOSED
    assert env.backend._model is None  # type: ignore[attr-defined]
    assert env.backend._renderer is None  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError):
        env.reset()


@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_sec2_malformed_actions_and_budget_rule(env_name: str) -> None:
    # 1. Clip mode: out-of-range and huge finite actions are clipped; NaN/Inf/bad-shape/bool/str rejected
    env_clip = make_env(env_name, difficulty=1, action_mode="clip", max_steps=6)
    try:
        env_clip.reset(seed=0)
        act_dim = env_clip.action_space.shape[0]  # type: ignore[index]

        _, _, _, _, _ = env_clip.step(np.full(act_dim, 1e9, dtype=np.float64))
        st = env_clip.last_physics_state
        assert st is not None and np.all(np.isfinite(st.qpos))

        for bad in (
            np.full(act_dim, float("nan")),
            np.full(act_dim, float("inf")),
            np.zeros(act_dim + 1),
            ["bad"] * act_dim,
            [True] * act_dim,
            np.array([True] * act_dim, dtype=bool),
        ):
            with pytest.raises(ValueError):
                env_clip.step(bad)
    finally:
        env_clip.close()

    # 2. Reject mode: out-of-range raises ValueError AND must NOT consume step budget
    env_rej = make_env(env_name, difficulty=1, action_mode="reject", max_steps=4)
    try:
        env_rej.reset(seed=0)
        act_dim = env_rej.action_space.shape[0]  # type: ignore[index]
        for _ in range(3):
            with pytest.raises(ValueError):
                env_rej.step(np.full(act_dim, 2.5, dtype=np.float64))
        # Must still have full 4-step budget remaining
        assert env_rej._step_count == 0
        for _ in range(3):
            _, _, term, trunc, _ = env_rej.step(np.zeros(act_dim, dtype=np.float64))
            if term:
                break
            assert not trunc
    finally:
        env_rej.close()


@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_sec2_mid_episode_reset_matches_fresh_and_instance_isolation(env_name: str) -> None:
    env_live = make_env(env_name, difficulty=2, split=Split.TEST)
    env_fresh = make_env(env_name, difficulty=2, split=Split.TEST)
    try:
        act_dim = env_live.action_space.shape[0]  # type: ignore[index]
        # Dirty live env mid-episode
        env_live.reset(seed=99)
        for k in range(6):
            _, _, t, tr, _ = env_live.step(np.full(act_dim, 0.2 * ((-1) ** k), dtype=np.float64))
            if t or tr:
                break

        obs_live, info_live = env_live.reset(seed=17)
        obs_fresh, info_fresh = env_fresh.reset(seed=17)
        assert info_live["state_hash"] == info_fresh["state_hash"]
        if isinstance(obs_live, dict):
            for k in obs_live:
                assert np.array_equal(obs_live[k], obs_fresh[k])
        else:
            assert np.array_equal(obs_live, obs_fresh)

        # Interleaved step on env_live does not affect env_fresh
        act = np.full(act_dim, 0.3, dtype=np.float64)
        env_live.step(act)
        st_f = env_fresh.last_physics_state
        assert st_f is not None and st_f.sim_time == 0.0

        # Async interface check (explicitly sync-only)
        assert not hasattr(env_live, "step_async")
    finally:
        env_live.close()
        env_fresh.close()
