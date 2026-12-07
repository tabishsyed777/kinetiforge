"""Phase 6 tests for RL agents, device selection, and multi-split evaluation harness."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kinetiforge.core.evaluator import Policy
from kinetiforge.core.types import Split
from kinetiforge.envs import ArmPickPlaceEnv, QuadHoverEnv, flatten_obs, obs_flat_dim
from kinetiforge.experiments.eval_baselines import (
    evaluate_mass_perturbation_curve,
    evaluate_sensor_noise_curve,
)
from kinetiforge.policies.quad_pid import QuadPIDPolicy
from kinetiforge.rl import (
    PPOAgent,
    PPOConfig,
    SACAgent,
    SACConfig,
    device_capabilities,
    resolve_device,
)


def test_device_selection_priority_and_explicit_errors() -> None:
    caps = device_capabilities()
    selected = resolve_device()
    assert str(selected) == caps["selected_device"]
    cpu_dev = resolve_device("cpu")
    assert cpu_dev.type == "cpu"
    with pytest.raises(ValueError):
        resolve_device("tpu")


def test_ppo_and_sac_protocol_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    env = ArmPickPlaceEnv(difficulty=1, max_steps=20)
    try:
        obs_dim = obs_flat_dim(env.observation_space)
        act_dim = int(env.action_space.shape[0])  # type: ignore[index]
        obs, _ = env.reset(seed=0)
        assert flatten_obs(obs).shape == (obs_dim,)

        ppo = PPOAgent(obs_dim, act_dim, config=PPOConfig(rollout_steps=32, minibatch_size=16), seed=1, device="cpu")
        assert isinstance(ppo, Policy)
        assert ppo.uses_privileged_state is False
        logs_p = ppo.train_on_env(lambda d: ArmPickPlaceEnv(difficulty=d, max_steps=20), total_timesteps=64, seed=1)
        assert len(logs_p) == 2

        ppo_path = tmp_path / "ppo.pt"
        ppo.save(ppo_path)
        ppo_reloaded = PPOAgent.load(ppo_path, device="cpu")
        assert np.allclose(ppo.act(obs), ppo_reloaded.act(obs), atol=1e-6)

        sac = SACAgent(obs_dim, act_dim, config=SACConfig(warmup_steps=16, batch_size=16, buffer_size=200), seed=2, device="cpu")
        assert isinstance(sac, Policy)
        assert sac.uses_privileged_state is False
        _ = sac.train_on_env(lambda d: ArmPickPlaceEnv(difficulty=d, max_steps=20), total_timesteps=40, seed=2)
        sac_path = tmp_path / "sac.pt"
        sac.save(sac_path)
        sac_reloaded = SACAgent.load(sac_path, device="cpu")
        assert np.allclose(sac.act(obs), sac_reloaded.act(obs), atol=1e-6)
    finally:
        env.close()


def test_robustness_curves_produce_ordered_metrics() -> None:
    noise_rows = evaluate_sensor_noise_curve("QuadHoverEnv", QuadPIDPolicy(), [0.0, 0.02], seeds=[0, 1])
    assert len(noise_rows) == 2
    assert noise_rows[0]["extra_noise_std"] == 0.0

    mass_rows = evaluate_mass_perturbation_curve("QuadHoverEnv", QuadPIDPolicy(), [0.8, 1.2], seeds=[0, 1])
    assert len(mass_rows) == 2
    assert all(0.0 <= float(r["mean_score"]) <= 1.0 for r in mass_rows)

    # Also verify Gymnasium registration via gymnasium.make
    import gymnasium as gym

    g_env = gym.make("KinetiForge/QuadHover-v0", difficulty=1, split=Split.TEST)
    try:
        o, _ = g_env.reset(seed=0)
        assert o.shape == (QuadHoverEnv.OBS_DIM,)
    finally:
        g_env.close()
