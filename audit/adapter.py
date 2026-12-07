"""Independent QA adapter exposing ENV_NAMES and standardized run_episode()."""

from __future__ import annotations

from typing import Any

import numpy as np

from kinetiforge.core.env import BaseRobotEnv
from kinetiforge.core.evaluator import Policy
from kinetiforge.core.types import Difficulty, Split
from kinetiforge.envs import ENV_REGISTRY
from kinetiforge.policies import DoNothingPolicy, RandomPolicy
from kinetiforge.policies.arm_expert import ArmPickPlaceExpert
from kinetiforge.policies.peg_expert import PegInsertExpert
from kinetiforge.policies.quad_pid import QuadPIDPolicy
from kinetiforge.policies.walker_expert import WalkerGaitExpert, WalkerStandPolicy

ENV_NAMES: tuple[str, ...] = tuple(ENV_REGISTRY.keys())


def make_env(env_name: str, difficulty: Difficulty = 1, split: Split = Split.TEST, **kwargs: Any) -> BaseRobotEnv:
    """Instantiate a real environment by name."""
    return ENV_REGISTRY[env_name](difficulty=difficulty, split=split, **kwargs)


def make_oracle(env_name: str) -> Policy:
    """Return the documented observation-only oracle/expert policy for env_name."""
    mapping: dict[str, type[Any]] = {
        "ArmPickPlaceEnv": ArmPickPlaceExpert,
        "PegInsertEnv": PegInsertExpert,
        "WalkerEnv": WalkerGaitExpert,
        "QuadHoverEnv": QuadPIDPolicy,
    }
    pol: Policy = mapping[env_name]()
    assert pol.uses_privileged_state is False
    return pol


def public_task_view(env: BaseRobotEnv) -> dict[str, Any]:
    """Extract strictly public task content (no private/hidden ground truth or timing)."""
    sc = env.current_scenario
    assert sc is not None
    # Note: expose public difficulty/split/goal observation fields only (not hidden wind/true hole offset)
    public_goal: dict[str, Any] = {}
    if env.env_id == "ArmPickPlaceEnv":
        public_goal = {
            "goal_pos": list(sc.goal_spec["goal_pos"]),
            "pos_tol": float(sc.goal_spec["pos_tol"]),
        }
    elif env.env_id == "PegInsertEnv":
        public_goal = {
            "nominal_hole_pos": list(sc.goal_spec["nominal_hole_pos"]),
            "clearance": float(sc.goal_spec["clearance"]),
            "depth_threshold": float(sc.goal_spec["depth_threshold"]),
        }
    elif env.env_id == "WalkerEnv":
        public_goal = {
            "target_velocity": float(sc.goal_spec["target_velocity"]),
            "n_terrain_bumps": len(sc.initial_state["terrain_bumps"]),
        }
    elif env.env_id == "QuadHoverEnv":
        public_goal = {
            "waypoints": [list(w) for w in sc.goal_spec["waypoints"]],
            "wp_tol": float(sc.goal_spec["wp_tol"]),
        }
    return {
        "env_id": sc.env_id,
        "split": sc.split.value,
        "difficulty": int(sc.difficulty),
        "public_goal": public_goal,
    }


def _obs_to_list(obs: Any) -> Any:
    if isinstance(obs, dict):
        return {k: np.asarray(v).tolist() for k, v in obs.items()}
    return np.asarray(obs).tolist()


def run_episode(
    env: BaseRobotEnv | str,
    seed: int,
    difficulty: Difficulty,
    policy: Policy,
    *,
    split: Split = Split.TEST,
    max_steps: int | None = None,
    record_traj: bool = True,
) -> dict[str, Any]:
    """Run one episode and return standardized QA dict with no timing fields in traj."""
    owns_env = isinstance(env, str)
    kwargs: dict[str, Any] = {}
    if max_steps is not None:
        kwargs["max_steps"] = max_steps
    env_inst = make_env(env, difficulty=difficulty, split=split, **kwargs) if owns_env else env

    try:
        obs, _ = env_inst.reset(seed=seed, options={"difficulty": difficulty, "split": split})
        task = public_task_view(env_inst)
        policy.reset(env_inst.observation_space, env_inst.action_space, seed=seed)

        traj: list[dict[str, Any]] = []
        done = False
        steps = 0
        last_info: dict[str, Any] = {}
        while not done:
            act = np.asarray(policy.act(obs), dtype=np.float64)
            next_obs, rew, term, trunc, last_info = env_inst.step(act)
            steps += 1
            done = bool(term or trunc)
            if record_traj:
                traj.append(
                    {
                        "step": steps,
                        "action": act.tolist(),
                        "obs": _obs_to_list(next_obs),
                        "reward": float(rew),
                        "terminated": bool(term),
                        "truncated": bool(trunc),
                        "state_hash": str(last_info["state_hash"]),
                    }
                )
            obs = next_obs

        sr = last_info["score_result"]
        return {
            "reward": float(last_info["episode_return"]),
            "score": float(sr.score),
            "success": bool(sr.success),
            "steps": steps,
            "task": task,
            "traj": traj,
            "failure_mode": sr.failure_mode,
            "safety_violations": int(last_info["safety_report"].total_violations),
        }
    finally:
        if owns_env:
            env_inst.close()


__all__ = [
    "ENV_NAMES",
    "DoNothingPolicy",
    "RandomPolicy",
    "WalkerStandPolicy",
    "make_env",
    "make_oracle",
    "public_task_view",
    "run_episode",
]
