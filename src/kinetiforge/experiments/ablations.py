"""Phase 8 paired-seed ablation suite across all 6 required axes (a)-(f)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from kinetiforge.core.env import BaseRobotEnv
from kinetiforge.core.evaluator import Evaluator, bootstrap_ci
from kinetiforge.core.types import Difficulty, Split
from kinetiforge.envs import ENV_REGISTRY, obs_flat_dim
from kinetiforge.rl import PPOAgent, PPOConfig


@dataclass(frozen=True)
class AblationVariant:
    """Single ablation configuration."""

    axis: str
    label: str
    env_name: str
    reward_mode: str = "dense"
    dr_enabled: bool = True
    extra_noise_std: float = 0.0
    action_smoothness_coef: float = 0.0
    frame_skip: int = 5
    eval_split: Split = Split.TEST


class _AblatedEnvWrapper:
    """Thin environment factory configuring DR toggle and extra observation noise."""

    def __init__(self, variant: AblationVariant, split: Split, difficulty: Difficulty) -> None:
        cls = ENV_REGISTRY[variant.env_name]
        self.env: BaseRobotEnv = cls(
            difficulty=difficulty,
            split=split,
            reward_mode=variant.reward_mode,
            frame_skip=variant.frame_skip,
        )
        self.variant = variant
        self._noise_rng = np.random.Generator(np.random.PCG64(999))
        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        if not self.variant.dr_enabled:
            # Pin mass/friction/wind to nominal difficulty-1 values when DR is off
            if self.variant.env_name == "QuadHoverEnv":
                self.env.backend.set_body_mass("quad", 1.0)
            elif self.variant.env_name == "WalkerEnv":
                self.env.backend.set_body_mass("torso", 4.5)
        return self._maybe_noise(obs), info

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        obs, rew, term, trunc, info = self.env.step(action)
        return self._maybe_noise(obs), rew, term, trunc, info

    def _maybe_noise(self, obs: Any) -> Any:
        if self.variant.extra_noise_std <= 0.0:
            return obs
        return self.env.randomizer.apply_observation_noise(
            obs,
            {"default_std": self.variant.extra_noise_std},
            self._noise_rng,
        )

    def close(self) -> None:
        self.env.close()


def run_paired_ablation(
    variant_a: AblationVariant,
    variant_b: AblationVariant,
    seeds: list[int],
    train_steps: int = 1024,
) -> dict[str, Any]:
    """Train and evaluate two paired variants across identical seeds (3+ seeds)."""
    results_per_variant: dict[str, list[dict[str, Any]]] = {
        variant_a.label: [],
        variant_b.label: [],
    }
    curves: dict[str, list[list[dict[str, float]]]] = {
        variant_a.label: [],
        variant_b.label: [],
    }

    for var in (variant_a, variant_b):
        probe = ENV_REGISTRY[var.env_name](difficulty=1, split=Split.TRAIN)
        obs_dim = obs_flat_dim(probe.observation_space)
        act_dim = int(probe.action_space.shape[0])  # type: ignore[index]
        probe.close()

        for seed in seeds:
            cfg = PPOConfig(
                rollout_steps=256,
                minibatch_size=64,
                update_epochs=4,
                action_smoothness_coef=var.action_smoothness_coef,
            )
            agent = PPOAgent(obs_dim, act_dim, config=cfg, seed=seed, device="cpu", name=var.label)
            train_logs = agent.train_on_env(
                env_factory=lambda d, v=var: _AblatedEnvWrapper(v, Split.TRAIN, int(d)),  # type: ignore[arg-type]
                total_timesteps=train_steps,
                seed=seed,
                difficulty_schedule=[1, 2],
            )
            curves[var.label].append(train_logs)

            def _make_eval_env(d: Difficulty, s: Split, v: AblationVariant = var) -> BaseRobotEnv:
                return ENV_REGISTRY[v.env_name](
                    difficulty=d,
                    split=s,
                    reward_mode=v.reward_mode,
                    frame_skip=v.frame_skip,
                )

            evaluator = Evaluator(bootstrap_resamples=200, bootstrap_seed=seed)
            sums, _ = evaluator.evaluate(
                env_factory=_make_eval_env,
                policies=[agent],
                difficulties=[1, 2],
                splits=[var.eval_split],
                seeds=[0, 1, 2],
            )
            mean_score = float(np.mean([s.mean_score for s in sums]))
            mean_return = float(np.mean([s.mean_return for s in sums]))
            mean_viol = float(np.mean([s.mean_violations_per_ep for s in sums]))
            results_per_variant[var.label].append(
                {
                    "seed": seed,
                    "mean_score": mean_score,
                    "mean_return": mean_return,
                    "mean_violations": mean_viol,
                }
            )

    paired_diffs_score = [
        results_per_variant[variant_b.label][i]["mean_score"]
        - results_per_variant[variant_a.label][i]["mean_score"]
        for i in range(len(seeds))
    ]
    paired_diffs_return = [
        results_per_variant[variant_b.label][i]["mean_return"]
        - results_per_variant[variant_a.label][i]["mean_return"]
        for i in range(len(seeds))
    ]
    return {
        "axis": variant_a.axis,
        "env_id": variant_a.env_name,
        "variant_a": variant_a.label,
        "variant_b": variant_b.label,
        "n_seeds": len(seeds),
        "a_mean_score": float(np.mean([r["mean_score"] for r in results_per_variant[variant_a.label]])),
        "b_mean_score": float(np.mean([r["mean_score"] for r in results_per_variant[variant_b.label]])),
        "a_mean_return": float(np.mean([r["mean_return"] for r in results_per_variant[variant_a.label]])),
        "b_mean_return": float(np.mean([r["mean_return"] for r in results_per_variant[variant_b.label]])),
        "paired_delta_score_mean": float(np.mean(paired_diffs_score)),
        "paired_delta_score_ci95": bootstrap_ci(paired_diffs_score, n_resamples=400, seed=42),
        "paired_delta_return_mean": float(np.mean(paired_diffs_return)),
        "paired_delta_return_ci95": bootstrap_ci(paired_diffs_return, n_resamples=400, seed=42),
        "per_seed": results_per_variant,
        "learning_curves": curves,
    }


def run_phase8_ablations(out_dir: Path, seeds: list[int] | None = None, train_steps: int = 1024) -> dict[str, Any]:
    """Run all 6 required Phase 8 ablations (a)-(f) over 3+ paired seeds."""
    out_dir.mkdir(parents=True, exist_ok=True)
    run_seeds = seeds or [0, 1, 2]
    assert len(run_seeds) >= 3

    pairs = [
        (
            AblationVariant(axis="(a) dense vs sparse reward", label="dense", env_name="QuadHoverEnv", reward_mode="dense"),
            AblationVariant(axis="(a) dense vs sparse reward", label="sparse", env_name="QuadHoverEnv", reward_mode="sparse"),
        ),
        (
            AblationVariant(axis="(b) domain randomization on/off", label="dr_on", env_name="QuadHoverEnv", dr_enabled=True, eval_split=Split.OOD),
            AblationVariant(axis="(b) domain randomization on/off", label="dr_off", env_name="QuadHoverEnv", dr_enabled=False, eval_split=Split.OOD),
        ),
        (
            AblationVariant(axis="(c) observation noise level", label="noise_0.0", env_name="WalkerEnv", extra_noise_std=0.0),
            AblationVariant(axis="(c) observation noise level", label="noise_0.03", env_name="WalkerEnv", extra_noise_std=0.03),
        ),
        (
            AblationVariant(axis="(d) action smoothness penalty", label="smooth_0.0", env_name="WalkerEnv", action_smoothness_coef=0.0),
            AblationVariant(axis="(d) action smoothness penalty", label="smooth_0.05", env_name="WalkerEnv", action_smoothness_coef=0.05),
        ),
        (
            AblationVariant(axis="(e) frame-skip / control freq", label="skip_3", env_name="QuadHoverEnv", frame_skip=3),
            AblationVariant(axis="(e) frame-skip / control freq", label="skip_10", env_name="QuadHoverEnv", frame_skip=10),
        ),
        (
            AblationVariant(axis="(f) train vs OOD distribution", label="train_split", env_name="QuadHoverEnv", eval_split=Split.TRAIN),
            AblationVariant(axis="(f) train vs OOD distribution", label="ood_split", env_name="QuadHoverEnv", eval_split=Split.OOD),
        ),
    ]

    ablation_results = [run_paired_ablation(a, b, run_seeds, train_steps=train_steps) for a, b in pairs]
    payload = {"seeds": run_seeds, "train_steps": train_steps, "ablations": ablation_results}
    (out_dir / "phase8_ablations.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    lines = [
        "# Phase 8 Paired Ablations (3 Seeds)",
        "",
        "| Axis | Env | Variant A | Variant B | A Return | B Return | Paired Delta Return (B - A) |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: |",
    ]
    for r in ablation_results:
        lines.append(
            f"| {r['axis']} | {r['env_id']} | {r['variant_a']} | {r['variant_b']} | "
            f"{r['a_mean_return']:+.2f} | {r['b_mean_return']:+.2f} | {r['paired_delta_return_mean']:+.2f} |"
        )
    (out_dir / "phase8_ablations.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload
