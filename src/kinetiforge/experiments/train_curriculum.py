"""Phase 7 curriculum RL training with checkpointing, offline W&B, and before/after eval."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from kinetiforge.core.env import BaseRobotEnv
from kinetiforge.core.evaluator import Evaluator
from kinetiforge.core.types import Difficulty, Split
from kinetiforge.envs import ENV_REGISTRY, obs_flat_dim
from kinetiforge.policies import DoNothingPolicy
from kinetiforge.rl import PPOAgent, PPOConfig, device_capabilities
from kinetiforge.rl.logging import MetricLogger


def load_training_config(config_path: Path) -> dict[str, Any]:
    """Load YAML training configuration."""
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict config in {config_path}")
    return data


def train_and_evaluate_curriculum(
    env_name: str,
    config: dict[str, Any],
    out_dir: Path,
    use_wandb: bool = True,
) -> dict[str, Any]:
    """Train PPO with difficulty curriculum and evaluate reloaded before/after checkpoints."""
    env_cls = ENV_REGISTRY[env_name]
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints" / env_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    probe = env_cls(difficulty=1, split=Split.TRAIN)
    obs_dim = obs_flat_dim(probe.observation_space)
    act_dim = int(probe.action_space.shape[0])  # type: ignore[index]
    probe.close()

    ppo_raw = config["ppo"]
    ppo_cfg = PPOConfig(
        hidden_sizes=tuple(int(x) for x in ppo_raw["hidden_sizes"]),
        lr=float(ppo_raw["lr"]),
        gamma=float(ppo_raw["gamma"]),
        gae_lambda=float(ppo_raw["gae_lambda"]),
        clip_eps=float(ppo_raw["clip_eps"]),
        vf_coef=float(ppo_raw["vf_coef"]),
        ent_coef=float(ppo_raw["ent_coef"]),
        max_grad_norm=float(ppo_raw["max_grad_norm"]),
        update_epochs=int(ppo_raw["update_epochs"]),
        minibatch_size=int(ppo_raw["minibatch_size"]),
        rollout_steps=int(ppo_raw["rollout_steps"]),
        action_smoothness_coef=float(ppo_raw.get("action_smoothness_coef", 0.0)),
    )

    seed = int(config["seed"])
    agent = PPOAgent(
        obs_dim=obs_dim,
        act_dim=act_dim,
        config=ppo_cfg,
        seed=seed,
        device=config.get("device"),
        name=f"ppo_curriculum_{env_name}",
    )

    # Save initial (before-training) checkpoint and reload from disk
    before_ckpt = ckpt_dir / "before.pt"
    agent.save(before_ckpt)
    before_agent = PPOAgent.load(before_ckpt, device="cpu")
    before_agent.name = "ppo_before"

    eval_diffs: list[Difficulty] = [int(d) for d in config["eval_difficulties"]]  # type: ignore[misc]
    eval_seeds: list[int] = [int(s) for s in config["eval_seeds"]]
    eval_splits = [Split.TEST, Split.OOD]
    evaluator = Evaluator(bootstrap_resamples=300, bootstrap_seed=seed)

    def _make_eval_env(d: Difficulty, s: Split) -> BaseRobotEnv:
        return env_cls(difficulty=d, split=s)

    before_sums, _ = evaluator.evaluate(
        env_factory=_make_eval_env,
        policies=[before_agent],
        difficulties=eval_diffs,
        splits=eval_splits,
        seeds=eval_seeds,
        do_nothing_policy=DoNothingPolicy(),
    )

    # Curriculum training on TRAIN split
    wb_cfg = config.get("wandb", {})
    wb_mode_raw = str(wb_cfg.get("mode", "offline"))
    wb_mode: Any = wb_mode_raw if wb_mode_raw in ("online", "offline", "disabled", "shared") else "offline"
    logger = MetricLogger(
        log_dir=out_dir / "logs" / env_name,
        run_name=f"{env_name}_seed{seed}",
        config=config,
        use_wandb=use_wandb,
        wandb_project=str(wb_cfg.get("project", "kinetiforge")),
        wandb_mode=wb_mode,
    )
    try:
        schedule = [int(d) for d in config["difficulty_schedule"]]
        total_steps = int(config["total_timesteps"])
        train_logs = agent.train_on_env(
            env_factory=lambda d: env_cls(difficulty=d, split=Split.TRAIN),
            total_timesteps=total_steps,
            seed=seed,
            difficulty_schedule=schedule,
            progress_cb=lambda row: logger.log(row, step=int(row["total_steps"])),
        )
    finally:
        logger.close()

    # Save trained checkpoint and reload from disk for identical after-training evaluation
    after_ckpt = ckpt_dir / "after.pt"
    agent.save(after_ckpt)
    after_agent = PPOAgent.load(after_ckpt, device="cpu")
    after_agent.name = "ppo_after"

    after_sums, _ = evaluator.evaluate(
        env_factory=_make_eval_env,
        policies=[after_agent],
        difficulties=eval_diffs,
        splits=eval_splits,
        seeds=eval_seeds,
        do_nothing_policy=DoNothingPolicy(),
    )

    comparisons: list[dict[str, Any]] = []
    for sp in eval_splits:
        b_rows = [r for r in before_sums if r.policy_name == "ppo_before" and r.split == sp]
        a_rows = [r for r in after_sums if r.policy_name == "ppo_after" and r.split == sp]
        b_score = float(np.mean([r.mean_score for r in b_rows]))
        a_score = float(np.mean([r.mean_score for r in a_rows]))
        b_succ = float(np.mean([r.success_rate for r in b_rows]))
        a_succ = float(np.mean([r.success_rate for r in a_rows]))
        b_ret = float(np.mean([r.mean_return for r in b_rows]))
        a_ret = float(np.mean([r.mean_return for r in a_rows]))
        comparisons.append(
            {
                "env_id": env_name,
                "split": sp.value,
                "before_success_rate": b_succ,
                "after_success_rate": a_succ,
                "delta_success_rate": a_succ - b_succ,
                "before_mean_score": b_score,
                "after_mean_score": a_score,
                "delta_mean_score": a_score - b_score,
                "before_mean_return": b_ret,
                "after_mean_return": a_ret,
                "delta_mean_return": a_ret - b_ret,
                "status": "improved" if a_score > b_score + 1e-4 else ("worse" if a_score < b_score - 1e-4 else "unchanged"),
            }
        )

    return {
        "env_id": env_name,
        "device_capabilities": device_capabilities(),
        "before_checkpoint": str(before_ckpt),
        "after_checkpoint": str(after_ckpt),
        "train_updates": len(train_logs),
        "comparisons": comparisons,
        "before_summaries": [asdict(s) for s in before_sums],
        "after_summaries": [asdict(s) for s in after_sums],
    }


def run_phase7_training(config_path: Path, out_dir: Path) -> dict[str, Any]:
    """Run Phase 7 curriculum training across all 4 environments and persist audit summary."""
    cfg = load_training_config(config_path)
    results = {}
    all_comparisons: list[dict[str, Any]] = []
    for env_name in ENV_REGISTRY:
        res = train_and_evaluate_curriculum(env_name, cfg, out_dir, use_wandb=True)
        results[env_name] = res
        all_comparisons.extend(res["comparisons"])

    metrics_dir = out_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    summary_payload = {
        "config": cfg,
        "device_capabilities": device_capabilities(),
        "comparisons": all_comparisons,
        "per_env": results,
    }
    (metrics_dir / "phase7_training.json").write_text(
        json.dumps(summary_payload, indent=2, default=str),
        encoding="utf-8",
    )

    md_lines = [
        "# Phase 7 Before/After Reloaded Checkpoint Evaluation",
        "",
        f"Device selected: `{device_capabilities()['selected_device']}` (CUDA available: `{device_capabilities()['cuda_available']}`, GPU/MJX NOT RUN).",
        "",
        "| Environment | Split | Before Score | After Score | Delta Score | Before Return | After Return | Status |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for c in all_comparisons:
        md_lines.append(
            f"| {c['env_id']} | {c['split']} | {c['before_mean_score']:.3f} | {c['after_mean_score']:.3f} | "
            f"{c['delta_mean_score']:+.3f} | {c['before_mean_return']:+.2f} | {c['after_mean_return']:+.2f} | {c['status']} |"
        )
    (metrics_dir / "phase7_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary_payload


if __name__ == "__main__":
    run_phase7_training(Path("configs/ppo_curriculum.yaml"), Path("audit/phase7"))
