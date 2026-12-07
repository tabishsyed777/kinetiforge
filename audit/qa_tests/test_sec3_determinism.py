"""Section 3 QA tests: determinism, 100 cross-process replays, 60-seed diversity, 16-worker parity."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from audit.adapter import ENV_NAMES, make_env, make_oracle, public_task_view, run_episode

from kinetiforge.core.types import Difficulty, Split


def _worker_replay_episode(args: tuple[str, int, int]) -> dict[str, Any]:
    env_name, seed, diff = args
    diff_t: Difficulty = diff  # type: ignore[assignment]
    res = run_episode(env_name, seed=seed, difficulty=diff_t, policy=make_oracle(env_name), max_steps=35)
    return {
        "env": env_name,
        "seed": seed,
        "reward": res["reward"],
        "score": res["score"],
        "success": res["success"],
        "hashes": [s["state_hash"] for s in res["traj"]],
    }


@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_sec3_same_seed_and_actions_identical(env_name: str) -> None:
    r1 = run_episode(env_name, seed=13, difficulty=3, policy=make_oracle(env_name), max_steps=40)
    r2 = run_episode(env_name, seed=13, difficulty=3, policy=make_oracle(env_name), max_steps=40)
    assert r1["task"] == r2["task"]
    assert r1["reward"] == r2["reward"]
    assert r1["score"] == r2["score"]
    assert r1["success"] == r2["success"]
    assert r1["traj"] == r2["traj"]

    # Corrupt global RNGs between runs: must have zero impact
    np.random.seed(99999)
    random.seed(99999)
    r3 = run_episode(env_name, seed=13, difficulty=3, policy=make_oracle(env_name), max_steps=40)
    assert r3["traj"] == r1["traj"]


def test_sec3_replay_100_pairs_across_3_fresh_processes() -> None:
    """Replay 100 fixed (env, seed, actions) pairs in 3 subprocesses with distinct HASHSEED/locale/TZ."""
    rng = np.random.Generator(np.random.PCG64(2026))
    pairs: list[dict[str, Any]] = []
    for i in range(100):
        env_name = ENV_NAMES[i % len(ENV_NAMES)]
        probe = make_env(env_name, difficulty=2, max_steps=12)
        act_dim = probe.action_space.shape[0]  # type: ignore[index]
        probe.close()
        actions = rng.uniform(-0.8, 0.8, size=(10, act_dim)).tolist()
        pairs.append({"env": env_name, "seed": i, "difficulty": (i % 5) + 1, "actions": actions})

    def run_in_proc(hash_seed: str, tz: str, lc: str) -> list[str]:
        script = f"""
import hashlib, json, numpy as np
from audit.adapter import make_env
from kinetiforge.core.types import Split
pairs = json.loads({json.dumps(pairs)!r})
out = []
for p in pairs:
    env = make_env(p["env"], difficulty=p["difficulty"], split=Split.TEST, max_steps=12)
    env.reset(seed=p["seed"])
    h = hashlib.sha256()
    for a in p["actions"]:
        _, r, term, trunc, info = env.step(np.array(a, dtype=np.float64))
        h.update(f"{{info['state_hash']}}:{{r:.17g}}:{{term}}:{{trunc}}".encode())
        if term or trunc:
            break
    env.close()
    out.append(h.hexdigest())
print(json.dumps(out))
"""
        env_vars = os.environ.copy()
        env_vars["PYTHONHASHSEED"] = hash_seed
        env_vars["TZ"] = tz
        env_vars["LC_ALL"] = lc
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(Path(__file__).resolve().parents[2]),
            env=env_vars,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout.strip().splitlines()[-1])  # type: ignore[no-any-return]

    h_proc1 = run_in_proc("1", "UTC", "C")
    h_proc2 = run_in_proc("424242", "America/New_York", "C")
    h_proc3 = run_in_proc("987654", "Asia/Tokyo", "C")
    assert len(h_proc1) == 100
    assert h_proc1 == h_proc2 == h_proc3


@pytest.mark.parametrize("env_name", ENV_NAMES)
def test_sec3_distinct_tasks_over_60_seeds_per_difficulty(env_name: str) -> None:
    for diff in (1, 2, 3, 4, 5):
        d: Difficulty = diff  # type: ignore[assignment]
        env = make_env(env_name, difficulty=d, split=Split.TEST)
        seen: set[str] = set()
        try:
            for s in range(60):
                env.reset(seed=s)
                t_json = json.dumps(public_task_view(env), sort_keys=True)
                seen.add(t_json)
        finally:
            env.close()
        assert len(seen) >= 58, f"{env_name} d={diff}: only {len(seen)}/60 distinct public tasks"


def test_sec3_parallel_16_workers_reproduce_serial_exactly() -> None:
    jobs = [(ENV_NAMES[i % len(ENV_NAMES)], i, (i % 5) + 1) for i in range(32)]
    serial = [_worker_replay_episode(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=16) as pool:
        parallel = list(pool.map(_worker_replay_episode, jobs))
    assert serial == parallel
