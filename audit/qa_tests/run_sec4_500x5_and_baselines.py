"""Section 4 QA script: 500x5 oracle sweep (public obs only) + null/1-step/random baselines."""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from audit.adapter import ENV_NAMES, make_env, make_oracle, run_episode

from kinetiforge.core.evaluator import wilson_ci
from kinetiforge.core.types import Difficulty, Split
from kinetiforge.policies import DoNothingPolicy, RandomPolicy
from kinetiforge.policies.walker_expert import WalkerStandPolicy


def _oracle_chunk(args: tuple[str, int, list[int]]) -> dict[str, Any]:
    env_name, diff, seeds = args
    d: Difficulty = diff  # type: ignore[assignment]
    env = make_env(env_name, difficulty=d, split=Split.TEST)
    oracle = make_oracle(env_name)
    succs = 0
    rewards: list[float] = []
    scores: list[float] = []
    failing_seeds: list[int] = []
    try:
        for s in seeds:
            res = run_episode(env, seed=s, difficulty=d, policy=oracle, split=Split.TEST, record_traj=False)
            rewards.append(res["reward"])
            scores.append(res["score"])
            if res["success"]:
                succs += 1
            else:
                failing_seeds.append(s)
    finally:
        env.close()
    return {
        "env_id": env_name,
        "difficulty": diff,
        "n": len(seeds),
        "successes": succs,
        "rewards": rewards,
        "scores": scores,
        "failing_seeds": failing_seeds,
    }


def run_sec4_audit() -> None:
    out_dir = Path("audit/logs")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # 1. 500 seeds x 5 difficulties for all 4 public-obs-only oracles (STUB/SCRIPTED)
    tasks: list[tuple[str, int, list[int]]] = []
    for env_name in ENV_NAMES:
        for diff in (1, 2, 3, 4, 5):
            for start in range(0, 500, 100):
                tasks.append((env_name, diff, list(range(start, start + 100))))

    with ProcessPoolExecutor(max_workers=6) as pool:
        chunks = list(pool.map(_oracle_chunk, tasks))

    oracle_rows: list[dict[str, Any]] = []
    for env_name in ENV_NAMES:
        for diff in (1, 2, 3, 4, 5):
            sub = [c for c in chunks if c["env_id"] == env_name and c["difficulty"] == diff]
            n = sum(c["n"] for c in sub)
            succ = sum(c["successes"] for c in sub)
            rews = [r for c in sub for r in c["rewards"]]
            scs = [s for c in sub for s in c["scores"]]
            fails = sorted(s for c in sub for s in c["failing_seeds"])
            oracle_rows.append(
                {
                    "env_id": env_name,
                    "policy_label": f"STUB:{make_oracle(env_name).name}",
                    "difficulty": diff,
                    "n_episodes": n,
                    "success_rate": succ / n,
                    "wilson_ci95": wilson_ci(succ, n),
                    "reward_mean": float(np.mean(rews)),
                    "reward_std": float(np.std(rews)),
                    "reward_min": float(np.min(rews)),
                    "reward_max": float(np.max(rews)),
                    "score_mean": float(np.mean(scs)),
                    "n_failing_seeds": len(fails),
                    "failing_seeds_sample": fails[:20],
                }
            )

    (out_dir / "sec4_oracle_500x5.json").write_text(
        json.dumps({"wall_seconds": time.perf_counter() - t0, "rows": oracle_rows}, indent=2),
        encoding="utf-8",
    )

    # 2. Null (DoNothing), 1-step immediate-horizon, Random, and Stand (Walker) vs Scripted Oracle (20 seeds x 5 diffs)
    baseline_rows: list[dict[str, Any]] = []
    seeds_b = list(range(20))
    for env_name in ENV_NAMES:
        for diff in (1, 2, 3, 4, 5):
            d: Difficulty = diff  # type: ignore[assignment]
            dn_scores: list[float] = []
            # Run DoNothing first
            env = make_env(env_name, difficulty=d, split=Split.TEST)
            try:
                dn_pol = DoNothingPolicy()
                dn_succ = 0
                dn_rews: list[float] = []
                for s in seeds_b:
                    r = run_episode(env, seed=s, difficulty=d, policy=dn_pol, split=Split.TEST)
                    dn_scores.append(r["score"])
                    dn_rews.append(r["reward"])
                    dn_succ += int(r["success"])
                dn_mean = float(np.mean(dn_scores))
                baseline_rows.append(
                    {
                        "env_id": env_name,
                        "difficulty": diff,
                        "policy": "do_nothing",
                        "n": len(seeds_b),
                        "success_rate": dn_succ / len(seeds_b),
                        "mean_score": dn_mean,
                        "do_nothing_score": dn_mean,
                        "delta_over_do_nothing": 0.0,
                        "mean_return": float(np.mean(dn_rews)),
                    }
                )

                # Immediate 1-step horizon probe (equivalent of immediate submit)
                env_1 = make_env(env_name, difficulty=d, split=Split.TEST, max_steps=1)
                try:
                    imm_scs, imm_rews, imm_succ = [], [], 0
                    for s in seeds_b:
                        r = run_episode(env_1, seed=s, difficulty=d, policy=dn_pol, split=Split.TEST)
                        imm_scs.append(r["score"])
                        imm_rews.append(r["reward"])
                        imm_succ += int(r["success"])
                    imm_mean = float(np.mean(imm_scs))
                    baseline_rows.append(
                        {
                            "env_id": env_name,
                            "difficulty": diff,
                            "policy": "immediate_1step",
                            "n": len(seeds_b),
                            "success_rate": imm_succ / len(seeds_b),
                            "mean_score": imm_mean,
                            "do_nothing_score": dn_mean,
                            "delta_over_do_nothing": imm_mean - dn_mean,
                            "mean_return": float(np.mean(imm_rews)),
                        }
                    )
                finally:
                    env_1.close()

                extra_pols: list[tuple[str, Any]] = [("random", RandomPolicy())]
                if env_name == "WalkerEnv":
                    extra_pols.append(("STUB:walker_stand_baseline", WalkerStandPolicy()))
                oracle = make_oracle(env_name)
                extra_pols.append((f"STUB:{oracle.name}", oracle))

                for label, pol in extra_pols:
                    scs, rews, succ_c = [], [], 0
                    for s in seeds_b:
                        r = run_episode(env, seed=s, difficulty=d, policy=pol, split=Split.TEST)
                        scs.append(r["score"])
                        rews.append(r["reward"])
                        succ_c += int(r["success"])
                    m_sc = float(np.mean(scs))
                    baseline_rows.append(
                        {
                            "env_id": env_name,
                            "difficulty": diff,
                            "policy": label,
                            "n": len(seeds_b),
                            "success_rate": succ_c / len(seeds_b),
                            "mean_score": m_sc,
                            "do_nothing_score": dn_mean,
                            "delta_over_do_nothing": m_sc - dn_mean,
                            "mean_return": float(np.mean(rews)),
                        }
                    )
            finally:
                env.close()

    (out_dir / "sec4_baselines.json").write_text(json.dumps(baseline_rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run_sec4_audit()
