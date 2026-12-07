"""Evaluate independent review mutants placed in audit/mutants_independent/*.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from audit.adapter import ENV_NAMES, make_env

from kinetiforge.core.safety import SafetyReport
from kinetiforge.core.types import Difficulty, Split
from kinetiforge.envs.arm_pick_place import ArmPickPlaceScorer
from kinetiforge.envs.peg_insert import PegInsertScorer
from kinetiforge.envs.quad_hover import QuadHoverScorer
from kinetiforge.envs.walker import WalkerScorer


def eval_independent_mutants(mutants_dir: Path, out_path: Path) -> dict[str, Any]:
    """Load external JSON mutant cases from audit/mutants_independent/ and score FA/FR rates."""
    files = sorted(mutants_dir.glob("*.json")) if mutants_dir.exists() else []
    if not files:
        res = {
            "status": "NOT RUN",
            "reason": "No independent second-model mutant JSON files found in audit/mutants_independent/",
            "command": "/tmp/kf_qa_venv/bin/python audit/eval_independent_mutants.py",
            "expected_files": [f"audit/mutants_independent/{n}.json" for n in ENV_NAMES],
        }
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return res

    scorer_map = {
        "ArmPickPlaceEnv": ArmPickPlaceScorer,
        "PegInsertEnv": PegInsertScorer,
        "WalkerEnv": WalkerScorer,
        "QuadHoverEnv": QuadHoverScorer,
    }
    summary: dict[str, Any] = {"status": "RUN", "envs": {}}
    for fp in files:
        env_name = fp.stem
        if env_name not in scorer_map:
            continue
        cases = json.loads(fp.read_text(encoding="utf-8"))
        fa, fr = 0, 0
        for case in cases:
            diff: Difficulty = int(case.get("difficulty", 1))  # type: ignore[assignment]
            env = make_env(env_name, difficulty=diff, split=Split.TEST)
            try:
                env.reset(seed=int(case.get("seed", 0)))
                st0 = env.last_physics_state
                assert st0 is not None and env.current_scenario is not None
                qp = np.asarray(case["qpos"], dtype=np.float64)
                qv = np.asarray(case["qvel"], dtype=np.float64)
                st = env.backend.set_state(qp, qv, sim_time=float(case.get("sim_time", 1.0)))
                rep = SafetyReport(
                    total_violations=int(case.get("excessive_force_steps", 0)) + int(case.get("fall_events", 0)),
                    joint_limit_hits=0,
                    torque_saturation_steps=0,
                    self_collision_steps=0,
                    excessive_force_steps=int(case.get("excessive_force_steps", 0)),
                    fall_events=int(case.get("fall_events", 0)),
                    penetration_violations=0,
                    nan_inf_detected=False,
                    max_contact_force=float(case.get("max_contact_force", 5.0)),
                    max_penetration_depth=0.001,
                )
                sc = scorer_map[env_name]()
                sc.reset(env.current_scenario, st0)
                if env_name in ("WalkerEnv", "QuadHoverEnv"):
                    sc.observe_step(1, st, np.zeros(env.action_space.shape), [])  # type: ignore[arg-type]
                got = sc.finalize(st, rep).success
                exp = bool(case["expected_success"])
                if got and not exp:
                    fa += 1
                elif not got and exp:
                    fr += 1
            finally:
                env.close()
        summary["envs"][env_name] = {"total": len(cases), "false_accepts": fa, "false_rejects": fr}

    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(eval_independent_mutants(Path("audit/mutants_independent"), Path("audit/logs/sec4_independent_mutants.json")), indent=2))
