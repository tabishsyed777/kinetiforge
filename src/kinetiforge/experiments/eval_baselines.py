"""Phase 6 baseline evaluation harness: multi-split tables and robustness curves."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from kinetiforge.core.env import BaseRobotEnv
from kinetiforge.core.evaluator import EvalSummary, Evaluator, Policy
from kinetiforge.core.types import Difficulty, Split
from kinetiforge.envs import ENV_REGISTRY, obs_flat_dim
from kinetiforge.policies import DoNothingPolicy, RandomPolicy
from kinetiforge.policies.arm_expert import ArmPickPlaceExpert
from kinetiforge.policies.peg_expert import PegInsertExpert
from kinetiforge.policies.quad_pid import QuadPIDPolicy
from kinetiforge.policies.walker_expert import WalkerGaitExpert, WalkerStandPolicy
from kinetiforge.rl import PPOAgent, PPOConfig, SACAgent, SACConfig, device_capabilities


def make_expert_policies(env_name: str) -> list[Policy]:
    """Return observation-only expert/baseline policies for a given environment."""
    if env_name == "ArmPickPlaceEnv":
        return [ArmPickPlaceExpert()]
    if env_name == "PegInsertEnv":
        return [PegInsertExpert()]
    if env_name == "WalkerEnv":
        return [WalkerStandPolicy(), WalkerGaitExpert()]
    if env_name == "QuadHoverEnv":
        return [QuadPIDPolicy()]
    raise KeyError(f"Unknown env {env_name}")


def evaluate_sensor_noise_curve(
    env_name: str,
    policy: Policy,
    noise_levels: list[float],
    seeds: list[int],
    difficulty: Difficulty = 2,
) -> list[dict[str, float | str]]:
    """Measure policy robustness as additional documented observation noise increases."""
    cls = ENV_REGISTRY[env_name]
    results: list[dict[str, float | str]] = []
    for extra_std in noise_levels:
        scores: list[float] = []
        succs: list[int] = []
        rng = np.random.Generator(np.random.PCG64(1000 + int(extra_std * 10000)))
        env: BaseRobotEnv = cls(difficulty=difficulty, split=Split.TEST)
        try:
            for s in seeds:
                obs, _ = env.reset(seed=s)
                policy.reset(env.observation_space, env.action_space, seed=s)
                done = False
                last_info: dict[str, Any] = {}
                while not done:
                    noisy_obs = env.randomizer.apply_observation_noise(
                        obs,
                        {"default_std": extra_std, "observation": extra_std, "achieved_goal": extra_std, "desired_goal": 0.0},
                        rng,
                    )
                    obs, _, term, trunc, last_info = env.step(policy.act(noisy_obs))
                    done = term or trunc
                sr = last_info["score_result"]
                scores.append(float(sr.score))
                succs.append(1 if sr.success else 0)
        finally:
            env.close()
        results.append(
            {
                "env_id": env_name,
                "policy": policy.name,
                "extra_noise_std": float(extra_std),
                "success_rate": float(np.mean(succs)),
                "mean_score": float(np.mean(scores)),
            }
        )
    return results


def evaluate_mass_perturbation_curve(
    env_name: str,
    policy: Policy,
    mass_scales: list[float],
    seeds: list[int],
    difficulty: Difficulty = 2,
) -> list[dict[str, float | str]]:
    """Measure policy robustness as primary body mass is perturbed at runtime."""
    cls = ENV_REGISTRY[env_name]
    mass_body_map = {
        "ArmPickPlaceEnv": "target_obj",
        "PegInsertEnv": "peg_body",
        "WalkerEnv": "torso",
        "QuadHoverEnv": "quad",
    }
    body_name = mass_body_map[env_name]
    results: list[dict[str, float | str]] = []
    for scale in mass_scales:
        scores: list[float] = []
        succs: list[int] = []
        env: BaseRobotEnv = cls(difficulty=difficulty, split=Split.TEST)
        try:
            for s in seeds:
                obs, _ = env.reset(seed=s)
                assert env.current_scenario is not None
                base_mass = float(env.current_scenario.physics_params[f"mass:{body_name}"])
                env.backend.set_body_mass(body_name, base_mass * scale)
                policy.reset(env.observation_space, env.action_space, seed=s)
                done = False
                last_info: dict[str, Any] = {}
                while not done:
                    obs, _, term, trunc, last_info = env.step(policy.act(obs))
                    done = term or trunc
                sr = last_info["score_result"]
                scores.append(float(sr.score))
                succs.append(1 if sr.success else 0)
        finally:
            env.close()
        results.append(
            {
                "env_id": env_name,
                "policy": policy.name,
                "mass_scale": float(scale),
                "success_rate": float(np.mean(succs)),
                "mean_score": float(np.mean(scores)),
            }
        )
    return results


def run_phase6_suite(
    out_dir: Path,
    seeds_per_diff: int = 8,
    rl_train_steps: int = 2048,
) -> dict[str, Any]:
    """Run full Phase 6 evaluation matrix across all 4 envs, 4 splits, 5 difficulties."""
    out_dir.mkdir(parents=True, exist_ok=True)
    evaluator = Evaluator(bootstrap_resamples=500, bootstrap_seed=42)
    seeds = list(range(seeds_per_diff))
    difficulties: list[Difficulty] = [1, 2, 3, 4, 5]
    splits = [Split.TRAIN, Split.VAL, Split.TEST, Split.OOD]

    all_summaries: list[EvalSummary] = []
    noise_curves: list[dict[str, Any]] = []
    mass_curves: list[dict[str, Any]] = []

    for env_name, env_cls in ENV_REGISTRY.items():
        probe = env_cls(difficulty=1, split=Split.TRAIN)
        obs_dim = obs_flat_dim(probe.observation_space)
        act_dim = int(probe.action_space.shape[0])  # type: ignore[index]
        probe.close()

        # Train short CPU/MPS-friendly PPO & SAC baselines so Phase 6 includes real RL policies
        ppo = PPOAgent(
            obs_dim,
            act_dim,
            config=PPOConfig(rollout_steps=256, update_epochs=4, minibatch_size=64),
            seed=10,
            name="ppo_baseline",
        )
        ppo.train_on_env(
            lambda d, cls=env_cls: cls(difficulty=d, split=Split.TRAIN),
            total_timesteps=rl_train_steps,
            seed=10,
            difficulty_schedule=[1, 2],
        )
        # Batch-1 evaluation inference is 26x faster on CPU than MPS without changing weights
        ppo.to("cpu")

        sac = SACAgent(
            obs_dim,
            act_dim,
            config=SACConfig(warmup_steps=128, batch_size=64, buffer_size=5000, update_every=4),
            seed=20,
            name="sac_baseline",
        )
        sac.train_on_env(
            lambda d, cls=env_cls: cls(difficulty=d, split=Split.TRAIN),
            total_timesteps=rl_train_steps,
            seed=20,
            difficulty_schedule=[1, 2],
        )
        sac.to("cpu")

        experts = make_expert_policies(env_name)
        policies: list[Policy] = [RandomPolicy(), *experts, ppo, sac]

        def _make_eval_env(d: Difficulty, s: Split, factory: Any = env_cls) -> BaseRobotEnv:
            env_inst: BaseRobotEnv = factory(difficulty=d, split=s)
            return env_inst

        sums, _ = evaluator.evaluate(
            env_factory=_make_eval_env,
            policies=policies,
            difficulties=difficulties,
            splits=splits,
            seeds=seeds,
            do_nothing_policy=DoNothingPolicy(),
        )
        all_summaries.extend(sums)

        primary_expert = experts[-1]
        noise_curves.extend(
            evaluate_sensor_noise_curve(
                env_name,
                primary_expert,
                [0.0, 0.005, 0.01, 0.02, 0.04],
                seeds[:5],
            )
        )
        mass_curves.extend(
            evaluate_mass_perturbation_curve(
                env_name,
                primary_expert,
                [0.7, 1.0, 1.3, 1.6],
                seeds[:5],
            )
        )

    payload = {
        "device_capabilities": device_capabilities(),
        "seeds_per_difficulty": seeds_per_diff,
        "rl_train_steps": rl_train_steps,
        "summaries": [asdict(s) for s in all_summaries],
        "noise_robustness": noise_curves,
        "mass_robustness": mass_curves,
    }
    (out_dir / "phase6_baselines.json").write_text(
        json.dumps(payload, indent=2, default=str),
        encoding="utf-8",
    )

    # Also write concise Markdown summary table directly from saved EvalSummary list
    lines = [
        "# Phase 6 Baseline Summary (TEST Split, Mean Across Difficulties 1-5)",
        "",
        "| Environment | Policy | Privileged? | Success Rate | Score | Do-Nothing Score | Delta vs Do-Nothing | Violation Rate |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for env_name in ENV_REGISTRY:
        env_test = [s for s in all_summaries if s.env_id == env_name and s.split == Split.TEST]
        policy_names = list(dict.fromkeys(s.policy_name for s in env_test))
        for pname in policy_names:
            rows = [s for s in env_test if s.policy_name == pname]
            succ = float(np.mean([r.success_rate for r in rows]))
            sc = float(np.mean([r.mean_score for r in rows]))
            dn = float(np.mean([r.do_nothing_score or 0.0 for r in rows]))
            delta = float(np.mean([r.delta_over_do_nothing or 0.0 for r in rows]))
            viol = float(np.mean([r.safety_violation_rate for r in rows]))
            priv = "Yes" if rows[0].uses_privileged_state else "No"
            lines.append(
                f"| {env_name} | {pname} | {priv} | {succ:.3f} | {sc:.3f} | {dn:.3f} | {delta:+.3f} | {viol:.3f} |"
            )

    (out_dir / "phase6_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    run_phase6_suite(Path("audit/phase6/metrics"), seeds_per_diff=8, rl_train_steps=2048)
