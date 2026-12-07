"""Phase 9 validation suite: 500x5 sweeps, 10,000-episode perf/memory, and 20-order flake check."""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import time
import tracemalloc
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from kinetiforge.core.evaluator import Policy, wilson_ci
from kinetiforge.core.types import Difficulty, Split
from kinetiforge.envs import ENV_REGISTRY
from kinetiforge.policies.arm_expert import ArmPickPlaceExpert
from kinetiforge.policies.peg_expert import PegInsertExpert
from kinetiforge.policies.quad_pid import QuadPIDPolicy
from kinetiforge.policies.walker_expert import WalkerGaitExpert


def _run_expert_chunk(args: tuple[str, int, list[int]]) -> dict[str, Any]:
    env_name, difficulty, seeds = args
    cls = ENV_REGISTRY[env_name]
    expert_map: dict[str, Callable[[], Policy]] = {
        "ArmPickPlaceEnv": ArmPickPlaceExpert,
        "PegInsertEnv": PegInsertExpert,
        "WalkerEnv": WalkerGaitExpert,
        "QuadHoverEnv": QuadPIDPolicy,
    }
    diff: Difficulty = difficulty  # type: ignore[assignment]
    env = cls(difficulty=diff, split=Split.TEST)
    policy = expert_map[env_name]()

    succs = 0
    scores: list[float] = []
    viols = 0
    steps = 0
    try:
        for s in seeds:
            obs, _ = env.reset(seed=s)
            policy.reset(env.observation_space, env.action_space, seed=s)
            done = False
            last_info: dict[str, Any] = {}
            while not done:
                obs, _, term, trunc, last_info = env.step(policy.act(obs))
                steps += 1
                done = term or trunc
            sr = last_info["score_result"]
            if sr.success:
                succs += 1
            scores.append(float(sr.score))
            viols += int(last_info["safety_report"].total_violations)
    finally:
        env.close()
    return {
        "env_name": env_name,
        "difficulty": difficulty,
        "n_episodes": len(seeds),
        "successes": succs,
        "scores": scores,
        "total_violations": viols,
        "steps": steps,
    }


def run_500x5_expert_sweep(
    out_dir: Path,
    n_seeds: int = 500,
    max_workers: int = 6,
) -> dict[str, Any]:
    """Run n_seeds x 5 difficulties = 2,500 episodes/env (10,000 total) across CPU workers."""
    out_dir.mkdir(parents=True, exist_ok=True)
    chunk_size = max(50, n_seeds // max_workers)
    tasks: list[tuple[str, int, list[int]]] = []
    for env_name in ENV_REGISTRY:
        for diff in (1, 2, 3, 4, 5):
            for start in range(0, n_seeds, chunk_size):
                tasks.append((env_name, diff, list(range(start, min(n_seeds, start + chunk_size)))))

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        chunk_results = list(pool.map(_run_expert_chunk, tasks))
    wall_s = time.perf_counter() - t0

    agg: dict[tuple[str, int], dict[str, Any]] = {}
    total_steps = 0
    for c in chunk_results:
        key = (str(c["env_name"]), int(c["difficulty"]))
        if key not in agg:
            agg[key] = {"successes": 0, "n": 0, "scores": [], "violations": 0, "steps": 0}
        agg[key]["successes"] += int(c["successes"])
        agg[key]["n"] += int(c["n_episodes"])
        agg[key]["scores"].extend(c["scores"])
        agg[key]["violations"] += int(c["total_violations"])
        agg[key]["steps"] += int(c["steps"])
        total_steps += int(c["steps"])

    rows: list[dict[str, Any]] = []
    for env_name in ENV_REGISTRY:
        for diff in (1, 2, 3, 4, 5):
            rec = agg[(env_name, diff)]
            n = rec["n"]
            succ = rec["successes"]
            rows.append(
                {
                    "env_id": env_name,
                    "difficulty": diff,
                    "n_episodes": n,
                    "success_rate": succ / n,
                    "wilson_ci95": wilson_ci(succ, n),
                    "mean_score": float(np.mean(rec["scores"])),
                    "std_score": float(np.std(rec["scores"])),
                    "mean_violations": rec["violations"] / n,
                    "total_steps": rec["steps"],
                }
            )

    payload = {
        "n_seeds_per_difficulty": n_seeds,
        "total_episodes": len(rows) * n_seeds,
        "total_steps": total_steps,
        "wall_seconds": wall_s,
        "aggregate_steps_per_sec": total_steps / max(wall_s, 1e-6),
        "rows": rows,
    }
    (out_dir / "phase9_500x5_experts.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_10000_episode_perf_benchmark(out_dir: Path, n_episodes: int = 10_000) -> dict[str, Any]:
    """Single-process 10,000-episode benchmark measuring steps/s, latency, and RSS/tracemalloc memory."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tracemalloc.start()
    rss_start_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    cur_start, _ = tracemalloc.get_traced_memory()

    envs = {name: cls(difficulty=1, split=Split.TEST, max_steps=10) for name, cls in ENV_REGISTRY.items()}
    env_names = list(envs.keys())
    step_latencies_us: list[float] = []
    total_steps = 0
    t0 = time.perf_counter()

    try:
        for ep_idx in range(n_episodes):
            name = env_names[ep_idx % len(env_names)]
            env = envs[name]
            env.reset(seed=ep_idx % 500)
            act_shape = env.action_space.shape
            assert act_shape is not None
            zero_act = np.zeros(act_shape, dtype=np.float64)
            done = False
            while not done:
                ts = time.perf_counter()
                _, _, term, trunc, _ = env.step(zero_act)
                step_latencies_us.append((time.perf_counter() - ts) * 1e6)
                total_steps += 1
                done = term or trunc
    finally:
        for env in envs.values():
            env.close()

    wall_s = time.perf_counter() - t0
    cur_end, peak_end = tracemalloc.get_traced_memory()
    rss_end_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    tracemalloc.stop()

    lat_arr = np.asarray(step_latencies_us, dtype=np.float64)
    # macOS ru_maxrss is in bytes; normalize to MiB
    rss_div = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    perf = {
        "episodes": n_episodes,
        "total_steps": total_steps,
        "wall_seconds": wall_s,
        "steps_per_second": total_steps / max(wall_s, 1e-6),
        "step_latency_us_mean": float(np.mean(lat_arr)),
        "step_latency_us_p95": float(np.quantile(lat_arr, 0.95)),
        "step_latency_us_p99": float(np.quantile(lat_arr, 0.99)),
        "tracemalloc_start_kib": cur_start / 1024.0,
        "tracemalloc_end_kib": cur_end / 1024.0,
        "tracemalloc_peak_kib": peak_end / 1024.0,
        "rss_start_mib": rss_start_kb / rss_div,
        "rss_end_mib": rss_end_kb / rss_div,
    }
    (out_dir / "phase9_perf_10k.json").write_text(json.dumps(perf, indent=2), encoding="utf-8")
    return perf


def run_20_random_order_pytest_runs(out_dir: Path, n_runs: int = 20) -> dict[str, Any]:
    """Run pytest across 20 distinct --randomly-seed values to verify zero flaky tests."""
    out_dir.mkdir(parents=True, exist_ok=True)
    runs: list[dict[str, Any]] = []
    for k in range(1, n_runs + 1):
        seed = 1000 + k * 7919
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", f"--randomly-seed={seed}", "-q"],
            capture_output=True,
            text=True,
            env={**os.environ},
        )
        runs.append({"run": k, "randomly_seed": seed, "returncode": proc.returncode})
        if proc.returncode != 0:
            raise RuntimeError(f"Flaky failure on run {k} (seed={seed}):\n{proc.stdout}\n{proc.stderr}")

    summary = {"n_runs": n_runs, "all_passed": True, "runs": runs}
    (out_dir / "phase9_random_order_20.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
