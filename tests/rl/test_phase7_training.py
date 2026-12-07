"""Phase 7 tests for curriculum training, offline W&B logging, and before/after reload eval."""

from __future__ import annotations

import json
from pathlib import Path

from kinetiforge.experiments.train_curriculum import (
    load_training_config,
    train_and_evaluate_curriculum,
)
from kinetiforge.rl.logging import MetricLogger


def test_offline_metric_logger_writes_jsonl(tmp_path: Path) -> None:
    logger = MetricLogger(
        log_dir=tmp_path / "logs",
        run_name="smoke",
        config={"lr": 3e-4},
        use_wandb=True,
        wandb_mode="offline",
    )
    logger.log({"loss": 0.25, "return": 1.5}, step=10)
    logger.close()
    lines = (tmp_path / "logs" / "smoke_metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["loss"] == 0.25 and row["step"] == 10.0


def test_curriculum_training_checkpoint_reload_before_after(tmp_path: Path) -> None:
    cfg = load_training_config(Path("configs/ppo_curriculum.yaml"))
    cfg["total_timesteps"] = 128
    cfg["ppo"]["rollout_steps"] = 64
    cfg["ppo"]["minibatch_size"] = 32
    cfg["eval_difficulties"] = [1]
    cfg["eval_seeds"] = [0, 1]
    cfg["device"] = "cpu"

    res = train_and_evaluate_curriculum("QuadHoverEnv", cfg, tmp_path / "p7", use_wandb=False)
    assert Path(res["before_checkpoint"]).exists()
    assert Path(res["after_checkpoint"]).exists()
    assert res["train_updates"] == 2
    assert len(res["comparisons"]) == 2
    for comp in res["comparisons"]:
        assert comp["split"] in ("test", "ood")
        assert comp["status"] in ("improved", "worse", "unchanged")
