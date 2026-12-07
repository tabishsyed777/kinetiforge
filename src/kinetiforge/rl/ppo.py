"""Compact CPU/MPS-friendly PPO implementation conforming to KinetiForge Policy protocol."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray

from kinetiforge.envs import flatten_obs
from kinetiforge.rl.device import resolve_device
from kinetiforge.rl.networks import GaussianActorCritic


@dataclass
class PPOConfig:
    """Hyperparameters for PPO training."""

    hidden_sizes: tuple[int, ...] = (128, 128)
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.005
    max_grad_norm: float = 0.5
    update_epochs: int = 6
    minibatch_size: int = 64
    rollout_steps: int = 512
    action_smoothness_coef: float = 0.0


class PPOAgent:
    """PPO trainer and Policy wrapper using strictly documented observations."""

    uses_privileged_state = False

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        config: PPOConfig | None = None,
        seed: int = 0,
        device: str | None = None,
        name: str = "ppo",
    ) -> None:
        self.name = name
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.config = config or PPOConfig()
        self.device = resolve_device(device)

        torch.manual_seed(seed)
        self._rng = np.random.Generator(np.random.PCG64(seed))
        self.net = GaussianActorCritic(obs_dim, act_dim, self.config.hidden_sizes).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.config.lr)
        self.total_env_steps = 0

    def reset(
        self,
        observation_space: gym.Space[Any],
        action_space: gym.Space[Any],
        seed: int | None = None,
    ) -> None:
        if seed is not None:
            self._rng = np.random.Generator(np.random.PCG64(int(seed)))

    def to(self, device: str | torch.device) -> PPOAgent:
        """Move actor-critic network to target device."""
        self.device = torch.device(device)
        self.net.to(self.device)
        return self

    @torch.no_grad()
    def act(self, observation: Any, deterministic: bool = True) -> NDArray[np.float64]:
        obs_vec = flatten_obs(observation)
        obs_t = torch.as_tensor(obs_vec, dtype=torch.float32, device=self.device).unsqueeze(0)
        dist, _ = self.net.get_dist_and_value(obs_t)
        raw = dist.mean if deterministic else dist.sample()
        out: NDArray[np.float64] = np.clip(raw.squeeze(0).cpu().numpy(), -1.0, 1.0).astype(np.float64)
        return out

    @torch.no_grad()
    def _act_with_logprob_value(
        self, obs_vec: NDArray[np.float32]
    ) -> tuple[NDArray[np.float64], float, float]:
        obs_t = torch.as_tensor(obs_vec, dtype=torch.float32, device=self.device).unsqueeze(0)
        dist, value = self.net.get_dist_and_value(obs_t)
        raw = dist.sample()
        log_prob = dist.log_prob(raw).sum(dim=-1)
        act = np.clip(raw.squeeze(0).cpu().numpy(), -1.0, 1.0).astype(np.float64)
        return act, float(log_prob.item()), float(value.item())

    def train_on_env(
        self,
        env_factory: Any,
        total_timesteps: int,
        seed: int = 0,
        difficulty_schedule: list[int] | None = None,
        progress_cb: Any = None,
    ) -> list[dict[str, float]]:
        """Collect on-policy rollouts and perform PPO updates with optional difficulty curriculum."""
        cfg = self.config
        logs: list[dict[str, float]] = []
        n_updates = max(1, total_timesteps // cfg.rollout_steps)
        schedule = difficulty_schedule or [1]
        ep_seed = seed

        env = env_factory(schedule[0])
        obs, _ = env.reset(seed=ep_seed)
        prev_action = np.zeros(self.act_dim, dtype=np.float64)
        ep_ret = 0.0
        ep_returns: list[float] = []
        ep_successes: list[float] = []

        try:
            for update_idx in range(n_updates):
                # Curriculum difficulty interpolation across training progress
                sched_idx = min(len(schedule) - 1, int((update_idx / max(1, n_updates)) * len(schedule)))
                target_diff = schedule[sched_idx]

                obs_buf = np.zeros((cfg.rollout_steps, self.obs_dim), dtype=np.float32)
                act_buf = np.zeros((cfg.rollout_steps, self.act_dim), dtype=np.float32)
                logp_buf = np.zeros(cfg.rollout_steps, dtype=np.float32)
                rew_buf = np.zeros(cfg.rollout_steps, dtype=np.float32)
                done_buf = np.zeros(cfg.rollout_steps, dtype=np.float32)
                val_buf = np.zeros(cfg.rollout_steps, dtype=np.float32)

                for t in range(cfg.rollout_steps):
                    obs_flat = flatten_obs(obs)
                    act, logp, val = self._act_with_logprob_value(obs_flat)
                    next_obs, reward, term, trunc, info = env.step(act)

                    if cfg.action_smoothness_coef > 0.0:
                        reward -= cfg.action_smoothness_coef * float(np.mean((act - prev_action) ** 2))
                    prev_action = act

                    obs_buf[t] = obs_flat
                    act_buf[t] = act.astype(np.float32)
                    logp_buf[t] = logp
                    rew_buf[t] = float(reward)
                    done_buf[t] = 1.0 if (term or trunc) else 0.0
                    val_buf[t] = val
                    ep_ret += float(reward)
                    self.total_env_steps += 1

                    if term or trunc:
                        ep_returns.append(ep_ret)
                        ep_successes.append(1.0 if info.get("success", False) else 0.0)
                        ep_ret = 0.0
                        prev_action = np.zeros(self.act_dim, dtype=np.float64)
                        ep_seed += 1
                        obs, _ = env.reset(seed=ep_seed, options={"difficulty": target_diff})
                    else:
                        obs = next_obs

                # Bootstrap value for GAE
                with torch.no_grad():
                    last_t = torch.as_tensor(flatten_obs(obs), dtype=torch.float32, device=self.device).unsqueeze(0)
                    _, last_val_t = self.net.get_dist_and_value(last_t)
                    last_val = float(last_val_t.item())

                adv_buf = np.zeros(cfg.rollout_steps, dtype=np.float32)
                last_gae = 0.0
                for t in reversed(range(cfg.rollout_steps)):
                    next_nonterminal = 1.0 - done_buf[t]
                    next_val = last_val if t == cfg.rollout_steps - 1 else val_buf[t + 1]
                    delta = rew_buf[t] + cfg.gamma * next_val * next_nonterminal - val_buf[t]
                    last_gae = float(delta) + cfg.gamma * cfg.gae_lambda * next_nonterminal * last_gae
                    adv_buf[t] = last_gae
                ret_buf = adv_buf + val_buf
                adv_norm = (adv_buf - adv_buf.mean()) / (adv_buf.std() + 1e-8)

                # PPO minibatch updates
                obs_t = torch.as_tensor(obs_buf, dtype=torch.float32, device=self.device)
                act_t = torch.as_tensor(act_buf, dtype=torch.float32, device=self.device)
                old_logp_t = torch.as_tensor(logp_buf, dtype=torch.float32, device=self.device)
                adv_t = torch.as_tensor(adv_norm, dtype=torch.float32, device=self.device)
                ret_t = torch.as_tensor(ret_buf, dtype=torch.float32, device=self.device)

                n_samples = cfg.rollout_steps
                last_pg_loss = 0.0
                last_vf_loss = 0.0
                for _ in range(cfg.update_epochs):
                    perm = self._rng.permutation(n_samples)
                    for start in range(0, n_samples, cfg.minibatch_size):
                        mb = perm[start : start + cfg.minibatch_size]
                        mb_idx = torch.as_tensor(mb, dtype=torch.long, device=self.device)
                        dist, values = self.net.get_dist_and_value(obs_t[mb_idx])
                        new_logp = dist.log_prob(act_t[mb_idx]).sum(dim=-1)
                        entropy = dist.entropy().sum(dim=-1).mean()
                        ratio = torch.exp(new_logp - old_logp_t[mb_idx])

                        surr1 = ratio * adv_t[mb_idx]
                        surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_t[mb_idx]
                        pg_loss = -torch.min(surr1, surr2).mean()
                        vf_loss = 0.5 * ((values - ret_t[mb_idx]) ** 2).mean()
                        loss = pg_loss + cfg.vf_coef * vf_loss - cfg.ent_coef * entropy

                        self.optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
                        self.optimizer.step()
                        last_pg_loss = float(pg_loss.item())
                        last_vf_loss = float(vf_loss.item())

                row = {
                    "update": float(update_idx + 1),
                    "total_steps": float(self.total_env_steps),
                    "difficulty": float(target_diff),
                    "mean_ep_return": float(np.mean(ep_returns[-10:])) if ep_returns else 0.0,
                    "mean_ep_success": float(np.mean(ep_successes[-10:])) if ep_successes else 0.0,
                    "pg_loss": last_pg_loss,
                    "vf_loss": last_vf_loss,
                }
                logs.append(row)
                if progress_cb is not None:
                    progress_cb(row)
        finally:
            env.close()
        return logs

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "obs_dim": self.obs_dim,
                "act_dim": self.act_dim,
                "config": asdict(self.config),
                "state_dict": self.net.state_dict(),
                "total_env_steps": self.total_env_steps,
                "name": self.name,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, device: str | None = None) -> PPOAgent:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        cfg = PPOConfig(**payload["config"])
        agent = cls(
            obs_dim=int(payload["obs_dim"]),
            act_dim=int(payload["act_dim"]),
            config=cfg,
            device=device,
            name=str(payload.get("name", "ppo")),
        )
        agent.net.load_state_dict(payload["state_dict"])
        agent.total_env_steps = int(payload.get("total_env_steps", 0))
        return agent
