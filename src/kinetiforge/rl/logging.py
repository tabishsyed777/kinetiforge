"""Offline-capable W&B + local JSONL experiment logger."""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from typing import Any, Literal


class MetricLogger:
    """Writes training metrics to local JSONL and optionally W&B (offline-capable)."""

    def __init__(
        self,
        log_dir: Path,
        run_name: str,
        config: dict[str, Any],
        use_wandb: bool = True,
        wandb_project: str = "kinetiforge",
        wandb_mode: Literal["online", "offline", "disabled", "shared"] = "offline",
    ) -> None:
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.log_dir / f"{run_name}_metrics.jsonl"
        self._fp = self.jsonl_path.open("w", encoding="utf-8")
        self._wandb_run: Any = None

        if use_wandb:
            try:
                import wandb

                os.environ.setdefault("WANDB_SILENT", "true")
                self._wandb_run = wandb.init(
                    project=wandb_project,
                    name=run_name,
                    config=config,
                    dir=str(self.log_dir),
                    mode=wandb_mode,
                    reinit="finish_previous",
                )
            except Exception:
                self._wandb_run = None

    def log(self, metrics: dict[str, float], step: int | None = None) -> None:
        payload = dict(metrics)
        if step is not None:
            payload["step"] = float(step)
        self._fp.write(json.dumps(payload, sort_keys=True) + "\n")
        self._fp.flush()
        if self._wandb_run is not None:
            with contextlib.suppress(Exception):
                self._wandb_run.log(payload, step=step)

    def close(self) -> None:
        self._fp.close()
        if self._wandb_run is not None:
            with contextlib.suppress(Exception):
                self._wandb_run.finish()
            self._wandb_run = None
