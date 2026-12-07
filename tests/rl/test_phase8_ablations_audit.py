"""Phase 8 tests for paired-seed ablations and exploit audit detectors."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from kinetiforge.experiments.ablations import AblationVariant, run_paired_ablation
from kinetiforge.experiments.exploit_audit import audit_trajectory, run_policy_exploit_audit
from kinetiforge.policies import DoNothingPolicy


def test_paired_ablation_over_three_seeds() -> None:
    va = AblationVariant(axis="test_axis", label="dense", env_name="QuadHoverEnv", reward_mode="dense")
    vb = AblationVariant(axis="test_axis", label="sparse", env_name="QuadHoverEnv", reward_mode="sparse")
    res = run_paired_ablation(va, vb, seeds=[0, 1, 2], train_steps=256)
    assert res["n_seeds"] == 3
    assert len(res["per_seed"]["dense"]) == 3
    assert len(res["per_seed"]["sparse"]) == 3
    assert len(res["paired_delta_return_ci95"]) == 2


def test_exploit_auditor_catches_every_exploit_category() -> None:
    # Synthetic adversarial trajectory violating all 7 checks
    positions = [np.array([0.0, 0.0, 0.0]) for _ in range(12)]
    positions[5] = np.array([0.5, 0.0, 0.0])  # fling / teleport jump > 0.25m, then back to 0.0
    actions = [np.array([(-1.0) ** i * 0.8, 0.0, 0.0, 0.0]) for i in range(12)]
    findings = audit_trajectory(
        env_id="WalkerEnv",
        policy_name="adversarial_probe",
        seed=0,
        positions=positions,
        actions=actions,
        rewards=[1.0] * 12,
        max_penetration=0.05,
        max_contact_force=500.0,
        joint_limit_hits=3,
        total_violations=5,
        success=True,
        score=0.9,
        episode_return=12.0,
        excessive_force_limit=250.0,
    )
    kinds = {f.kind for f in findings}
    assert kinds == {
        "tunneling_or_penetration",
        "fling_or_teleport",
        "vibrating_into_tolerance",
        "joint_limit_violation",
        "contact_instability",
        "stationary_reward_farming",
        "success_with_safety_violation",
    }


def test_do_nothing_never_triggers_stationary_reward_farming() -> None:
    for env_name in ("ArmPickPlaceEnv", "PegInsertEnv", "WalkerEnv", "QuadHoverEnv"):
        findings = run_policy_exploit_audit(env_name, DoNothingPolicy(), seeds=[0])
        assert all(f.kind != "stationary_reward_farming" for f in findings)
        assert all(f.kind != "success_with_safety_violation" for f in findings)
    _ = Path(".")
