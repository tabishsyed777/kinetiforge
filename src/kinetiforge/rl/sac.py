"""Compact CPU/MPS-friendly SAC implementation conforming to KinetiForge Policy protocol."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as fn
from numpy.typing import NDArray

from kinetiforge.envs import flatten_obs
from kinetiforge.rl.device import resolve_device
from kinetiforge.rl.networks import SquashedGaussianActor, TwinQCritic


@dataclass
class SACConfig:
    """Hyperparameters for SAC training."""

    hidden_sizes: tuple[int, ...] = (128, 128)
    lr: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    alpha: float = 0.15
    buffer_size: int = 20_000
    batch_size: int = 64
    warmup_steps: int = 256
    update_every: int = 4


class _ReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int, capacity: int, seed: int) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.idx = 0
        self.size = 0
        self._rng = np.random.Generator(np.random.PCG64(seed))

    def add(
        self,
        obs: NDArray[np.float32],
        act: NDArray[np.float64],
        rew: float,
        next_obs: NDArray[np.float32],
        done: bool,
    ) -> None:
        self.obs[self.idx] = obs
        self.act[self.idx] = act.astype(np.float32)
        self.rew[self.idx] = float(rew)
        self.next_obs[self.idx] = next_obs
        self.done[self.idx] = 1.0 if done else 0.0
        self.idx = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = self._rng.integers(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.act[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.rew[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.next_obs[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.done[idx], dtype=torch.float32, device=device),
        )


class SACAgent:
    """SAC trainer and Policy wrapper using strictly documented observations."""

    uses_privileged_state = False

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        config: SACConfig | None = None,
        seed: int = 0,
        device: str | None = None,
        name: str = "sac",
    ) -> None:
        self.name = name
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.config = config or SACConfig()
        self.device = resolve_device(device)

        torch.manual_seed(seed)
        self._rng = np.random.Generator(np.random.PCG64(seed))
        self.actor = SquashedGaussianActor(obs_dim, act_dim, self.config.hidden_sizes).to(self.device)
        self.critic = TwinQCritic(obs_dim, act_dim, self.config.hidden_sizes).to(self.device)
        self.target_critic = TwinQCritic(obs_dim, act_dim, self.config.hidden_sizes).to(self.device)
        self.target_critic.load_state_dict(self.critic.state_dict())

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.config.lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.config.lr)
        self.buffer = _ReplayBuffer(obs_dim, act_dim, self.config.buffer_size, seed=seed + 1)
        self.total_env_steps = 0

    def reset(
        self,
        observation_space: gym.Space[Any],
        action_space: gym.Space[Any],
        seed: int | None = None,
    ) -> None:
        if seed is not None:
            self._rng = np.random.Generator(np.random.PCG64(int(seed)))

    def to(self, device: str | torch.device) -> SACAgent:
        """Move actor and critic networks to target device."""
        self.device = torch.device(device)
        self.actor.to(self.device)
        self.critic.to(self.device)
        self.target_critic.to(self.device)
        return self

    @torch.no_grad()
    def act(self, observation: Any, deterministic: bool = True) -> NDArray[np.float64]:
        obs_vec = flatten_obs(observation)
        obs_t = torch.as_tensor(obs_vec, dtype=torch.float32, device=self.device).unsqueeze(0)
        act_t, _ = self.actor.sample(obs_t, deterministic=deterministic)
        out: NDArray[np.float64] = np.clip(act_t.squeeze(0).cpu().numpy(), -1.0, 1.0).astype(np.float64)
        return out

    def _update_step(self) -> tuple[float, float]:
        cfg = self.config
        obs, act, rew, next_obs, done = self.buffer.sample(cfg.batch_size, self.device)

        with torch.no_grad():
            next_act, next_logp = self.actor.sample(next_obs, deterministic=False)
            tq1, tq2 = self.target_critic(next_obs, next_act)
            target_q = rew + cfg.gamma * (1.0 - done) * (torch.min(tq1, tq2) - cfg.alpha * next_logp)

        q1, q2 = self.critic(obs, act)
        critic_loss = fn.mse_loss(q1, target_q) + fn.mse_loss(q2, target_q)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        pi_act, pi_logp = self.actor.sample(obs, deterministic=False)
        q1_pi, q2_pi = self.critic(obs, pi_act)
        actor_loss = (cfg.alpha * pi_logp - torch.min(q1_pi, q2_pi)).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        with torch.no_grad():
            for p, tp in zip(self.critic.parameters(), self.target_critic.parameters(), strict=True):
                tp.data.mul_(1.0 - cfg.tau).add_(cfg.tau * p.data)

        return float(critic_loss.item()), float(actor_loss.item())

    def train_on_env(
        self,
        env_factory: Any,
        total_timesteps: int,
        seed: int = 0,
        difficulty_schedule: list[int] | None = None,
    ) -> list[dict[str, float]]:
        cfg = self.config
        schedule = difficulty_schedule or [1]
        env = env_factory(schedule[0])
        ep_seed = seed
        obs, _ = env.reset(seed=ep_seed)
        ep_ret = 0.0
        ep_returns: list[float] = []
        ep_successes: list[float] = []
        logs: list[dict[str, float]] = []

        try:
            for step in range(total_timesteps):
                sched_idx = min(len(schedule) - 1, int((step / max(1, total_timesteps)) * len(schedule)))
                target_diff = schedule[sched_idx]

                if step < cfg.warmup_steps:
                    act = self._rng.uniform(-1.0, 1.0, size=(self.act_dim,)).astype(np.float64)
                else:
                    act = self.act(obs, deterministic=False)

                next_obs, reward, term, trunc, info = env.step(act)
                self.buffer.add(
                    flatten_obs(obs),
                    act,
                    float(reward),
                    flatten_obs(next_obs),
                    bool(term),  # bootstrap on time truncation
                )
                ep_ret += float(reward)
                self.total_env_steps += 1

                if self.buffer.size >= cfg.batch_size and step >= cfg.warmup_steps and (step % cfg.update_every == 0):
                    c_loss, a_loss = self._update_step()
                    if (step + 1) % 256 == 0:
                        logs.append(
                            {
                                "total_steps": float(self.total_env_steps),
                                "difficulty": float(target_diff),
                                "mean_ep_return": float(np.mean(ep_returns[-10:])) if ep_returns else 0.0,
                                "mean_ep_success": float(np.mean(ep_successes[-10:])) if ep_successes else 0.0,
                                "critic_loss": c_loss,
                                "actor_loss": a_loss,
                            }
                        )

                if term or trunc:
                    ep_returns.append(ep_ret)
                    ep_successes.append(1.0 if info.get("success", False) else 0.0)
                    ep_ret = 0.0
                    ep_seed += 1
                    obs, _ = env.reset(seed=ep_seed, options={"difficulty": target_diff})
                else:
                    obs = next_obs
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
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "total_env_steps": self.total_env_steps,
                "name": self.name,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, device: str | None = None) -> SACAgent:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        cfg = SACConfig(**payload["config"])
        agent = cls(
            obs_dim=int(payload["obs_dim"]),
            act_dim=int(payload["act_dim"]),
            config=cfg,
            device=device,
            name=str(payload.get("name", "sac")),
        )
        agent.actor.load_state_dict(payload["actor"])
        agent.critic.load_state_dict(payload["critic"])
        agent.target_critic.load_state_dict(payload["critic"])
        agent.total_env_steps = int(payload.get("total_env_steps", 0))
        return agent
