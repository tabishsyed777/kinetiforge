"""Phase 9 mutation-killer tests targeting every logic boundary in scorer & success checks."""

from __future__ import annotations

import numpy as np
import pytest

from kinetiforge.assets.peg_insert import HOLE_CAVITY_DEPTH, PEG_LENGTH, PEG_RADIUS
from kinetiforge.core.safety import SafetyReport
from kinetiforge.core.types import ContactInfo
from kinetiforge.envs.peg_insert import PegInsertEnv, PegInsertScorer, classify_peg_state


def _clean_safety() -> SafetyReport:
    return SafetyReport(0, 0, 0, 0, 0, 0, 0, False, 0.0, 0.0)


def test_classify_peg_state_exact_boundaries() -> None:
    # 1. Excessive force: single violation step OR force > limit (not >= limit)
    assert classify_peg_state(
        depth=0.05, radial_err=0.0, tilt_rad=0.0, speed=0.0,
        max_contact_force=10.0, clearance=0.005, depth_threshold=0.048,
        force_limit=75.0, excessive_force_steps=1,
    ) == (False, "excessive_force")
    assert classify_peg_state(
        depth=0.05, radial_err=0.0, tilt_rad=0.0, speed=0.0,
        max_contact_force=75.0, clearance=0.005, depth_threshold=0.048,
        force_limit=75.0, excessive_force_steps=0,
    ) == (True, None)
    assert classify_peg_state(
        depth=0.05, radial_err=0.0, tilt_rad=0.0, speed=0.0,
        max_contact_force=75.1, clearance=0.005, depth_threshold=0.048,
        force_limit=75.0, excessive_force_steps=0,
    ) == (False, "excessive_force")

    # 2. Exact radial clearance boundary (<= clearance + 0.0015), depth boundary (>=), tilt boundary (<= 0.12)
    assert classify_peg_state(
        depth=0.048, radial_err=0.005 + 0.0015, tilt_rad=0.12, speed=0.0,
        max_contact_force=5.0, clearance=0.005, depth_threshold=0.048,
        force_limit=75.0, excessive_force_steps=0,
    ) == (True, None)
    assert classify_peg_state(
        depth=0.048, radial_err=0.0, tilt_rad=0.125, speed=0.2,
        max_contact_force=5.0, clearance=0.005, depth_threshold=0.048,
        force_limit=75.0, excessive_force_steps=0,
    ) == (False, "partial_insertion")

    # 3. Depth > 0.004 strict boundary (0.004 is missed_hole, 0.0041 enters cavity)
    assert classify_peg_state(
        depth=0.004, radial_err=0.0, tilt_rad=0.0, speed=0.0,
        max_contact_force=20.0, clearance=0.005, depth_threshold=0.048,
        force_limit=75.0, excessive_force_steps=0,
    ) == (False, "missed_hole")

    # 4. Wedged boundaries: tilt > 0.075 (exact 0.075 is NOT wedged), force > 8.0 or speed < 0.03
    assert classify_peg_state(
        depth=0.02, radial_err=0.0, tilt_rad=0.075, speed=0.1,
        max_contact_force=8.5, clearance=0.005, depth_threshold=0.048,
        force_limit=75.0, excessive_force_steps=0,
    ) == (False, "partial_insertion")
    assert classify_peg_state(
        depth=0.02, radial_err=0.0, tilt_rad=0.08, speed=0.1,
        max_contact_force=8.0, clearance=0.005, depth_threshold=0.048,
        force_limit=75.0, excessive_force_steps=0,
    ) == (False, "partial_insertion")
    assert classify_peg_state(
        depth=0.02, radial_err=0.0, tilt_rad=0.08, speed=0.1,
        max_contact_force=8.5, clearance=0.005, depth_threshold=0.048,
        force_limit=75.0, excessive_force_steps=0,
    ) == (False, "wedged")
    assert classify_peg_state(
        depth=0.02, radial_err=0.0, tilt_rad=0.08, speed=0.03,
        max_contact_force=5.0, clearance=0.005, depth_threshold=0.048,
        force_limit=75.0, excessive_force_steps=0,
    ) == (False, "partial_insertion")
    assert classify_peg_state(
        depth=0.02, radial_err=0.0, tilt_rad=0.08, speed=0.029,
        max_contact_force=5.0, clearance=0.005, depth_threshold=0.048,
        force_limit=75.0, excessive_force_steps=0,
    ) == (False, "wedged")

    # 5. Jammed boundaries: force > 12.0 or speed < 0.03 (exact 12.0 and 0.03 are partial_insertion)
    assert classify_peg_state(
        depth=0.02, radial_err=0.0, tilt_rad=0.01, speed=0.03,
        max_contact_force=12.0, clearance=0.005, depth_threshold=0.048,
        force_limit=75.0, excessive_force_steps=0,
    ) == (False, "partial_insertion")
    assert classify_peg_state(
        depth=0.02, radial_err=0.0, tilt_rad=0.01, speed=0.1,
        max_contact_force=12.5, clearance=0.005, depth_threshold=0.048,
        force_limit=75.0, excessive_force_steps=0,
    ) == (False, "jammed")
    assert classify_peg_state(
        depth=0.02, radial_err=0.0, tilt_rad=0.01, speed=0.029,
        max_contact_force=1.0, clearance=0.005, depth_threshold=0.048,
        force_limit=75.0, excessive_force_steps=0,
    ) == (False, "jammed")


def test_peg_scorer_observe_step_metrics_and_score_formula() -> None:
    env = PegInsertEnv(difficulty=1)
    try:
        env.reset(seed=0)
        sc = env.current_scenario
        assert sc is not None
        hx, hy, hz = sc.goal_spec["hole_pos"]
        start_z = hz + PEG_LENGTH / 2.0 + 0.045

        # Reset scorer on state 1, observe contact step with peg_geom vs hole_wall_0
        st0 = env.backend.set_state(np.array([hx, hy, 0.0, 0.0, 0.0]), np.zeros(5))
        scorer = PegInsertScorer()
        scorer.reset(sc, st0)

        # Simulated deep step observed via observe_step (tests _max_depth reset & tracking)
        st_deep = env.backend.set_state(
            np.array([hx, hy, (hz - 0.030 + PEG_LENGTH / 2.0) - start_z, 0.0, 0.0]),
            np.zeros(5),
        )
        # Inject contact where geom1 is peg_geom and geom2 is hole_wall_0, and another vice versa
        from dataclasses import replace

        c1 = ContactInfo("peg_geom", "hole_wall_0", "peg_body", "hole_assembly", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 60.0, 0.0, 0.001)
        c_non_peg = ContactInfo("table_floor", "hole_bottom", "world", "hole_assembly", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 500.0, 0.0, 0.0)
        st_with_contacts = replace(st_deep, contacts=(c_non_peg, c1))
        scorer.observe_step(1, st_with_contacts, np.zeros(5), [])
        st_above = env.backend.set_state(
            np.array([hx + 0.01, hy, (hz + 0.020 + PEG_LENGTH / 2.0) - start_z, 0.0, 0.0]),
            np.zeros(5),
        )
        assert scorer.finalize(st_above, _clean_safety()).metrics["max_contact_force"] == pytest.approx(60.0, abs=1e-4)

        # Also test geom2 containing peg with strictly higher force (70N > 60N, < 75N limit)
        c2 = ContactInfo("hole_wall_1", "peg_geom", "hole_assembly", "peg_body", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 70.0, 0.0, 0.001)
        scorer.observe_step(2, replace(st_deep, contacts=(c2,)), np.zeros(5), [])

        res_above = scorer.finalize(st_above, _clean_safety())
        assert res_above.success is False
        assert res_above.failure_mode == "missed_hole"
        assert res_above.metrics["max_depth"] == pytest.approx(0.030, abs=1e-4)
        assert res_above.metrics["max_contact_force"] == pytest.approx(70.0, abs=1e-4)
        assert res_above.metrics["peg_radius"] == PEG_RADIUS
        assert res_above.metrics["hole_depth"] == HOLE_CAVITY_DEPTH
        assert res_above.metrics["peg_length"] == PEG_LENGTH
        assert "final_depth" in res_above.metrics
        assert "radial_error" in res_above.metrics
        assert "tilt_rad" in res_above.metrics
        assert "clearance" in res_above.metrics
        # Exact formula check: depth_frac = 0.0, align_term = exp(-25 * 0.01) -> score = 0.20 * exp(-0.25)
        expected_above = 0.20 * np.exp(-25.0 * res_above.metrics["radial_error"])
        assert res_above.score == pytest.approx(expected_above, abs=1e-6)

        # Reset again to confirm _max_depth and _max_force reset cleanly to 0.0
        scorer.reset(sc, st0)
        st_ok = env.backend.set_state(
            np.array([hx, hy, (hz - 0.060 + PEG_LENGTH / 2.0) - start_z, 0.0, 0.0]),
            np.zeros(5),
        )
        res_ok = scorer.finalize(st_ok, _clean_safety())
        assert res_ok.success is True
        assert res_ok.metrics["max_depth"] == 0.0
        assert res_ok.metrics["max_contact_force"] == 0.0
        assert res_ok.score == pytest.approx(1.0, abs=1e-4)

        # Partial insertion formula check (depth=0.024 -> depth_frac=0.5, radial_err=0.0 -> score=0.65*0.5 + 0.20 = 0.525)
        scorer.reset(sc, st0)
        st_half = env.backend.set_state(
            np.array([hx, hy, (hz - 0.024 + PEG_LENGTH / 2.0) - start_z, 0.0, 0.0]),
            np.zeros(5),
        )
        res_half = scorer.finalize(st_half, _clean_safety())
        assert res_half.success is False
        assert res_half.score == pytest.approx(0.525, abs=1e-3)

        # Deep but outside radial clearance (kills depth_frac upper clip=1.0 mutants)
        scorer.reset(sc, st0)
        st_deep_off = env.backend.set_state(
            np.array([hx + 0.015, hy, (hz - 0.072 + PEG_LENGTH / 2.0) - start_z, 0.0, 0.0]),
            np.zeros(5),
        )
        res_deep_off = scorer.finalize(st_deep_off, _clean_safety())
        assert res_deep_off.success is False
        assert res_deep_off.score == pytest.approx(0.65 + 0.20 * np.exp(-25.0 * 0.015), abs=1e-3)

        # Valid success with non-zero radial_err (kills success bonus=1.15 mutant)
        scorer.reset(sc, st0)
        st_off_ok = env.backend.set_state(
            np.array([hx + 0.005, hy, (hz - 0.049 + PEG_LENGTH / 2.0) - start_z, 0.0, 0.0]),
            np.zeros(5),
        )
        res_off_ok = scorer.finalize(st_off_ok, _clean_safety())
        assert res_off_ok.success is True
        assert res_off_ok.score == pytest.approx(0.65 + 0.20 * np.exp(-25.0 * 0.005) + 0.15, abs=1e-3)
    finally:
        env.close()
