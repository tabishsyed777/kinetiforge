"""Deterministic JSONL trajectory replay logger and verifier."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from kinetiforge.core.types import ContactInfo


def current_git_hash() -> str:
    """Return current HEAD commit hash if inside git repo, else 'unknown'."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


@dataclass(frozen=True)
class ReplayHeader:
    """Metadata header written as the first line of a JSONL trajectory replay."""

    format_version: str
    env_id: str
    scenario_hash: str
    seed: int
    difficulty: int
    split: str
    backend_name: str
    dt: float
    frame_skip: int
    git_hash: str
    platform: str
    python_version: str

    @classmethod
    def create(
        cls,
        *,
        env_id: str,
        scenario_hash: str,
        seed: int,
        difficulty: int,
        split: str,
        backend_name: str,
        dt: float,
        frame_skip: int,
    ) -> ReplayHeader:
        return cls(
            format_version="1.0",
            env_id=env_id,
            scenario_hash=scenario_hash,
            seed=seed,
            difficulty=difficulty,
            split=split,
            backend_name=backend_name,
            dt=dt,
            frame_skip=frame_skip,
            git_hash=current_git_hash(),
            platform=f"{platform.system()}-{platform.machine()}",
            python_version=sys.version.split()[0],
        )


@dataclass(frozen=True)
class ReplayStep:
    """Single step payload written to JSONL trajectory replay."""

    step_idx: int
    sim_time: float
    action: list[float]
    qpos: list[float]
    qvel: list[float]
    reward: float
    terminated: bool
    truncated: bool
    contacts: list[dict[str, Any]]
    safety_violations: list[dict[str, Any]]
    state_hash: str


def contacts_to_dicts(contacts: tuple[ContactInfo, ...]) -> list[dict[str, Any]]:
    """Convert ContactInfo tuple into JSON-serializable dicts."""
    return [asdict(c) for c in contacts]


def _hash_trajectory_header(
    hasher: Any,
    *,
    env_id: str,
    scenario_hash: str,
    seed: int,
    difficulty: int,
    split: str,
    dt: float,
    frame_skip: int,
) -> None:
    payload = json.dumps(
        {
            "env_id": env_id,
            "scenario_hash": scenario_hash,
            "seed": int(seed),
            "difficulty": int(difficulty),
            "split": str(split),
            "dt": float(dt),
            "frame_skip": int(frame_skip),
        },
        sort_keys=True,
    )
    hasher.update(payload.encode("utf-8"))


def _hash_trajectory_step(
    hasher: Any,
    *,
    step_idx: int,
    action: list[float],
    state_hash: str,
    terminated: bool,
    truncated: bool,
) -> None:
    payload = json.dumps(
        {
            "step_idx": int(step_idx),
            "action": action,
            "state_hash": state_hash,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
        },
        sort_keys=True,
    )
    hasher.update(payload.encode("utf-8"))


class ReplayLogger:
    """Streams deterministic JSONL trajectory logs and computes a canonical trajectory hash."""

    def __init__(self) -> None:
        self._fp: Any = None
        self._hasher = hashlib.sha256()
        self._path: Path | None = None
        self._n_steps = 0

    def open(self, path: Path, header: ReplayHeader) -> None:
        if self._fp is not None:
            self.close()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._fp = path.open("w", encoding="utf-8")
        self._hasher = hashlib.sha256()
        self._n_steps = 0
        line = json.dumps({"type": "header", **asdict(header)}, sort_keys=True)
        self._fp.write(line + "\n")
        _hash_trajectory_header(
            self._hasher,
            env_id=header.env_id,
            scenario_hash=header.scenario_hash,
            seed=header.seed,
            difficulty=header.difficulty,
            split=header.split,
            dt=header.dt,
            frame_skip=header.frame_skip,
        )

    def log_step(self, record: ReplayStep) -> None:
        if self._fp is None:
            raise RuntimeError("ReplayLogger is not open; call open() first.")
        line = json.dumps({"type": "step", **asdict(record)}, sort_keys=True)
        self._fp.write(line + "\n")
        _hash_trajectory_step(
            self._hasher,
            step_idx=record.step_idx,
            action=record.action,
            state_hash=record.state_hash,
            terminated=record.terminated,
            truncated=record.truncated,
        )
        self._n_steps += 1

    def close(self) -> str:
        if self._fp is not None:
            digest = self._hasher.hexdigest()
            footer = json.dumps(
                {"type": "footer", "n_steps": self._n_steps, "trajectory_sha256": digest},
                sort_keys=True,
            )
            self._fp.write(footer + "\n")
            self._fp.close()
            self._fp = None
            return digest
        return self._hasher.hexdigest()


@dataclass(frozen=True)
class ReplayCheckResult:
    """Outcome of replaying a saved JSONL log against a fresh environment instance."""

    matched: bool
    n_steps: int
    recorded_trajectory_sha256: str
    replayed_trajectory_sha256: str
    max_qpos_diff: float
    max_qvel_diff: float
    first_mismatch_step: int | None
    note: str


class ReplayVerifier:
    """Replays logged actions in a fresh env and checks state equality or bounded tolerance."""

    def verify_file(
        self,
        env_factory: Callable[[int, str], Any],
        replay_path: Path,
        atol: float = 0.0,
    ) -> ReplayCheckResult:
        lines = replay_path.read_text(encoding="utf-8").splitlines()
        if not lines:
            raise ValueError(f"Empty replay file: {replay_path}")

        header = json.loads(lines[0])
        if header.get("type") != "header":
            raise ValueError("Missing replay header on line 1")

        steps: list[dict[str, Any]] = []
        recorded_sha = ""
        for raw in lines[1:]:
            rec = json.loads(raw)
            if rec.get("type") == "step":
                steps.append(rec)
            elif rec.get("type") == "footer":
                recorded_sha = str(rec.get("trajectory_sha256", ""))

        env = env_factory(int(header["difficulty"]), str(header["split"]))
        hasher = hashlib.sha256()
        _hash_trajectory_header(
            hasher,
            env_id=str(header["env_id"]),
            scenario_hash=str(header["scenario_hash"]),
            seed=int(header["seed"]),
            difficulty=int(header["difficulty"]),
            split=str(header["split"]),
            dt=float(header["dt"]),
            frame_skip=int(header["frame_skip"]),
        )
        max_qpos_diff = 0.0
        max_qvel_diff = 0.0
        first_mismatch: int | None = None

        try:
            env.reset(
                seed=int(header["seed"]),
                options={
                    "difficulty": int(header["difficulty"]),
                    "split": str(header["split"]),
                },
            )
            for step_rec in steps:
                action = np.asarray(step_rec["action"], dtype=np.float64)
                _, _, terminated, truncated, info = env.step(action)
                state = env.last_physics_state
                assert state is not None

                rec_qpos = np.asarray(step_rec["qpos"], dtype=np.float64)
                rec_qvel = np.asarray(step_rec["qvel"], dtype=np.float64)
                qpos_diff = float(np.max(np.abs(state.qpos - rec_qpos))) if rec_qpos.size else 0.0
                qvel_diff = float(np.max(np.abs(state.qvel - rec_qvel))) if rec_qvel.size else 0.0
                max_qpos_diff = max(max_qpos_diff, qpos_diff)
                max_qvel_diff = max(max_qvel_diff, qvel_diff)

                if atol == 0.0:
                    step_ok = (
                        state.state_hash == step_rec["state_hash"]
                        and bool(terminated) == bool(step_rec["terminated"])
                        and bool(truncated) == bool(step_rec["truncated"])
                    )
                else:
                    step_ok = (
                        qpos_diff <= atol
                        and qvel_diff <= atol
                        and bool(terminated) == bool(step_rec["terminated"])
                        and bool(truncated) == bool(step_rec["truncated"])
                    )
                if not step_ok and first_mismatch is None:
                    first_mismatch = int(step_rec["step_idx"])

                _hash_trajectory_step(
                    hasher,
                    step_idx=int(step_rec["step_idx"]),
                    action=step_rec["action"],
                    state_hash=info["state_hash"],
                    terminated=bool(terminated),
                    truncated=bool(truncated),
                )
        finally:
            env.close()

        replayed_sha = hasher.hexdigest()
        matched = (first_mismatch is None) and (
            replayed_sha == recorded_sha if atol == 0.0 else max(max_qpos_diff, max_qvel_diff) <= atol
        )
        note = "exact hash match" if atol == 0.0 and matched else f"tolerance check (atol={atol})"
        return ReplayCheckResult(
            matched=matched,
            n_steps=len(steps),
            recorded_trajectory_sha256=recorded_sha,
            replayed_trajectory_sha256=replayed_sha,
            max_qpos_diff=max_qpos_diff,
            max_qvel_diff=max_qvel_diff,
            first_mismatch_step=first_mismatch,
            note=note,
        )
