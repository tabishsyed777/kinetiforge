"""Evaluation harness with Wilson/bootstrap confidence intervals and baseline deltas."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from kinetiforge.core.env import BaseRobotEnv
from kinetiforge.core.safety import SafetyReport
from kinetiforge.core.scorer import ScoreResult
from kinetiforge.core.types import Difficulty, Split


@runtime_checkable
class Policy(Protocol):
    """Policy interface using only documented observations unless explicitly marked privileged."""

    name: str
    uses_privileged_state: bool

    def reset(
        self,
        observation_space: gym.Space[Any],
        action_space: gym.Space[Any],
        seed: int | None = None,
    ) -> None: ...

    def act(self, observation: Any) -> NDArray[np.float64]: ...


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        raise ValueError("total must be > 0")
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Compute deterministic percentile bootstrap CI for the sample mean."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("values cannot be empty")
    if arr.size == 1:
        val = float(arr[0])
        return (val, val)
    rng = np.random.Generator(np.random.PCG64(seed))
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = arr[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return (lo, hi)


@dataclass(frozen=True)
class EpisodeRecord:
    """Single evaluated episode summary."""

    env_id: str
    policy_name: str
    split: Split
    difficulty: Difficulty
    seed: int
    success: bool
    score: float
    episode_return: float
    steps: int
    total_violations: int
    failure_mode: str | None


@dataclass(frozen=True)
class EvalSummary:
    """Aggregated statistics for (env, policy, split, difficulty)."""

    env_id: str
    policy_name: str
    uses_privileged_state: bool
    split: Split
    difficulty: Difficulty
    n_episodes: int
    success_rate: float
    success_ci95_wilson: tuple[float, float]
    mean_score: float
    score_ci95_bootstrap: tuple[float, float]
    mean_return: float
    do_nothing_score: float | None
    delta_over_do_nothing: float | None
    safety_violation_rate: float
    mean_violations_per_ep: float
    failure_modes: dict[str, int] = field(default_factory=dict)


class Evaluator:
    """Runs policies across splits, difficulties, and seeds to produce auditable metrics."""

    def __init__(self, bootstrap_resamples: int = 1000, bootstrap_seed: int = 42) -> None:
        self.bootstrap_resamples = bootstrap_resamples
        self.bootstrap_seed = bootstrap_seed

    def run_episode(
        self,
        env: BaseRobotEnv,
        policy: Policy,
        seed: int,
        difficulty: Difficulty,
        split: Split,
    ) -> EpisodeRecord:
        obs, _ = env.reset(seed=seed, options={"difficulty": difficulty, "split": split})
        policy.reset(env.observation_space, env.action_space, seed=seed)

        done = False
        steps = 0
        last_info: dict[str, Any] = {}
        while not done:
            action = policy.act(obs)
            obs, _, terminated, truncated, last_info = env.step(action)
            steps += 1
            done = bool(terminated or truncated)

        score_result = last_info.get("score_result")
        safety_report = last_info.get("safety_report")
        assert isinstance(score_result, ScoreResult)
        assert isinstance(safety_report, SafetyReport)

        return EpisodeRecord(
            env_id=env.env_id,
            policy_name=policy.name,
            split=split,
            difficulty=difficulty,
            seed=seed,
            success=bool(score_result.success),
            score=float(score_result.score),
            episode_return=float(last_info["episode_return"]),
            steps=steps,
            total_violations=int(safety_report.total_violations),
            failure_mode=score_result.failure_mode,
        )

    def evaluate(
        self,
        env_factory: Callable[[Difficulty, Split], BaseRobotEnv],
        policies: Sequence[Policy],
        difficulties: Sequence[Difficulty],
        splits: Sequence[Split],
        seeds: Sequence[int],
        do_nothing_policy: Policy | None = None,
    ) -> tuple[list[EvalSummary], list[EpisodeRecord]]:
        all_records: list[EpisodeRecord] = []
        summaries: list[EvalSummary] = []

        # Run do-nothing first if supplied separately and not already in policies
        policy_list = list(policies)
        if do_nothing_policy is not None and all(
            p.name != do_nothing_policy.name for p in policy_list
        ):
            policy_list = [do_nothing_policy, *policy_list]

        do_nothing_name = do_nothing_policy.name if do_nothing_policy is not None else None
        do_nothing_scores: dict[tuple[Split, Difficulty], float] = {}

        for split in splits:
            for difficulty in difficulties:
                env = env_factory(difficulty, split)
                try:
                    for policy in policy_list:
                        ep_records: list[EpisodeRecord] = []
                        for seed in seeds:
                            rec = self.run_episode(env, policy, seed, difficulty, split)
                            ep_records.append(rec)
                            all_records.append(rec)

                        mean_score = float(np.mean([r.score for r in ep_records]))
                        if do_nothing_name is not None and policy.name == do_nothing_name:
                            do_nothing_scores[(split, difficulty)] = mean_score

                        dn_score = do_nothing_scores.get((split, difficulty))
                        delta_dn = (mean_score - dn_score) if dn_score is not None else None

                        n_eps = len(ep_records)
                        n_succ = sum(1 for r in ep_records if r.success)
                        n_viol_eps = sum(1 for r in ep_records if r.total_violations > 0)
                        fm_counts: dict[str, int] = {}
                        for r in ep_records:
                            if r.failure_mode:
                                fm_counts[r.failure_mode] = fm_counts.get(r.failure_mode, 0) + 1

                        summaries.append(
                            EvalSummary(
                                env_id=env.env_id,
                                policy_name=policy.name,
                                uses_privileged_state=bool(policy.uses_privileged_state),
                                split=split,
                                difficulty=difficulty,
                                n_episodes=n_eps,
                                success_rate=n_succ / n_eps,
                                success_ci95_wilson=wilson_ci(n_succ, n_eps),
                                mean_score=mean_score,
                                score_ci95_bootstrap=bootstrap_ci(
                                    [r.score for r in ep_records],
                                    n_resamples=self.bootstrap_resamples,
                                    seed=self.bootstrap_seed,
                                ),
                                mean_return=float(np.mean([r.episode_return for r in ep_records])),
                                do_nothing_score=dn_score,
                                delta_over_do_nothing=delta_dn,
                                safety_violation_rate=n_viol_eps / n_eps,
                                mean_violations_per_ep=float(
                                    np.mean([r.total_violations for r in ep_records])
                                ),
                                failure_modes=fm_counts,
                            )
                        )
                finally:
                    env.close()

        return summaries, all_records
