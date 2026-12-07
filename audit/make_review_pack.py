"""Build audit/independent_review_pack.md directly from scorer source code."""

from __future__ import annotations

import inspect
from pathlib import Path

from kinetiforge.envs.arm_pick_place import ArmPickPlaceScorer
from kinetiforge.envs.peg_insert import PegInsertScorer, classify_peg_state
from kinetiforge.envs.quad_hover import QuadHoverScorer, is_quad_crashed
from kinetiforge.envs.walker import WalkerScorer, is_walker_fallen


def main() -> None:
    parts = [
        "# KinetiForge Independent Scorer Review Pack",
        "",
        "Instructions for a second independent reviewer/model:",
        "1. Read the exact scorer source code and public state contracts below.",
        "2. Author 30 NEW wrong-but-plausible (`expected_success: false`) and 30 NEW correct-but-different (`expected_success: true`) test cases per environment as JSON files under `audit/mutants_independent/<EnvName>.json`.",
        "3. Run `/tmp/kf_qa_venv/bin/python audit/eval_independent_mutants.py` to compute false-accept and false-reject rates.",
        "",
        "## JSON Schema (`audit/mutants_independent/<EnvName>.json`)",
        "```json",
        "[",
        '  {"case_id": "arm_wrong_01", "difficulty": 2, "seed": 0, "qpos": [...], "qvel": [...], "sim_time": 1.0, "excessive_force_steps": 0, "fall_events": 0, "expected_success": false, "rationale": "..."}',
        "]",
        "```",
        "",
        "## Exact Scorer Source Code",
    ]
    for obj in (
        ArmPickPlaceScorer,
        classify_peg_state,
        PegInsertScorer,
        is_walker_fallen,
        WalkerScorer,
        is_quad_crashed,
        QuadHoverScorer,
    ):
        parts.append(f"### `{obj.__name__}`")
        parts.append("```python")
        parts.append(inspect.getsource(obj))
        parts.append("```")
        parts.append("")

    Path("audit/independent_review_pack.md").write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    main()
