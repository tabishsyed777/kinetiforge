"""Compact MLP actor-critic and Q-networks for CPU/MPS-friendly PPO and SAC."""

from __future__ import annotations

import torch
import torch.nn as nn


def build_mlp(in_dim: int, out_dim: int, hidden_sizes: tuple[int, ...] = (128, 128)) -> nn.Sequential:
    """Build a Tanh/ReLU MLP with orthogonal weight initialization."""
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_sizes:
        lin = nn.Linear(prev, h)
        nn.init.orthogonal_(lin.weight, gain=1.0)
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        layers.append(nn.Tanh())
        prev = h
    out = nn.Linear(prev, out_dim)
    nn.init.orthogonal_(out.weight, gain=0.05)
    nn.init.zeros_(out.bias)
    layers.append(out)
    return nn.Sequential(*layers)


class GaussianActorCritic(nn.Module):
    """Diagonal Gaussian actor + state-value critic for PPO."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes: tuple[int, ...] = (128, 128)) -> None:
        super().__init__()
        self.actor_mean = build_mlp(obs_dim, act_dim, hidden_sizes)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))
        self.critic = build_mlp(obs_dim, 1, hidden_sizes)

    def get_dist_and_value(
        self, obs: torch.Tensor
    ) -> tuple[torch.distributions.Normal, torch.Tensor]:
        mean = torch.tanh(self.actor_mean(obs))
        std = torch.exp(torch.clamp(self.log_std, -4.0, 1.0))
        dist = torch.distributions.Normal(mean, std)
        value = self.critic(obs).squeeze(-1)
        return dist, value


class SquashedGaussianActor(nn.Module):
    """Reparameterized tanh-squashed Gaussian actor for SAC."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes: tuple[int, ...] = (128, 128)) -> None:
        super().__init__()
        self.net = build_mlp(obs_dim, act_dim * 2, hidden_sizes)
        self.act_dim = act_dim

    def sample(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(obs)
        mean, log_std = out[..., : self.act_dim], out[..., self.act_dim :]
        log_std = torch.clamp(log_std, -5.0, 1.5)
        std = torch.exp(log_std)
        if deterministic:
            action = torch.tanh(mean)
            log_prob = torch.zeros(obs.shape[0], device=obs.device, dtype=obs.dtype)
            return action, log_prob

        dist = torch.distributions.Normal(mean, std)
        u = dist.rsample()
        action = torch.tanh(u)
        # Change-of-variables correction for tanh squashing
        log_prob = dist.log_prob(u) - torch.log(torch.clamp(1.0 - action.pow(2), min=1e-6))
        return action, log_prob.sum(dim=-1)


class TwinQCritic(nn.Module):
    """Clipped double-Q critic network for SAC."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes: tuple[int, ...] = (128, 128)) -> None:
        super().__init__()
        self.q1 = build_mlp(obs_dim + act_dim, 1, hidden_sizes)
        self.q2 = build_mlp(obs_dim + act_dim, 1, hidden_sizes)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)
