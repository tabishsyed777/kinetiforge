"""Generate all report tables and test/coverage counts strictly from saved audit/ artifacts."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


def parse_junit_xml(path: Path) -> dict[str, int]:
    """Parse pytest JUnit XML into exact tests/passed/failed/skipped counts."""
    root = ET.parse(path).getroot()
    suite = root.find("testsuite") if root.tag == "testsuites" else root
    assert suite is not None
    total = int(suite.attrib.get("tests", 0))
    failures = int(suite.attrib.get("failures", 0))
    errors = int(suite.attrib.get("errors", 0))
    skipped = int(suite.attrib.get("skipped", 0))
    failed = failures + errors
    passed = total - failed - skipped
    return {"tests": total, "passed": passed, "failed": failed, "skipped": skipped}


def parse_coverage_xml(path: Path) -> float:
    """Parse Cobertura coverage XML line-rate into percentage."""
    root = ET.parse(path).getroot()
    return float(root.attrib.get("line-rate", 0.0)) * 100.0


def build_all_tables(audit_root: Path) -> dict[str, Any]:
    """Compile all Phase 1-9 audit metrics into report_tables.md and summary_stats.json."""
    summary: dict[str, Any] = {"phases": {}}
    for p_dir in sorted(audit_root.glob("phase*")):
        junit = p_dir / "pytest_junit.xml"
        cov = p_dir / "coverage.xml"
        if junit.exists():
            stats = parse_junit_xml(junit)
            if cov.exists():
                stats["coverage_pct"] = round(parse_coverage_xml(cov), 2)
            summary["phases"][p_dir.name] = stats

    p9_dir = audit_root / "phase9" / "metrics"
    s500 = json.loads((p9_dir / "phase9_500x5_experts.json").read_text())
    p10k = json.loads((p9_dir / "phase9_perf_10k.json").read_text())
    r20 = json.loads((p9_dir / "phase9_random_order_20.json").read_text())
    p6 = json.loads((audit_root / "phase6" / "metrics" / "phase6_baselines.json").read_text())
    p7 = json.loads((audit_root / "phase7" / "metrics" / "phase7_training.json").read_text())
    p8_abl = json.loads((audit_root / "phase8" / "metrics" / "phase8_ablations.json").read_text())
    p8_exp = json.loads((audit_root / "phase8" / "metrics" / "phase8_exploit_audit.json").read_text())

    mut_sum = json.loads((p9_dir / "mutmut_summary.json").read_text())

    summary["validation_500x5"] = {
        "total_episodes": s500["total_episodes"],
        "total_steps": s500["total_steps"],
        "wall_seconds": round(s500["wall_seconds"], 2),
        "aggregate_steps_per_sec": round(s500["aggregate_steps_per_sec"], 1),
        "rows": s500["rows"],
    }
    summary["perf_10k"] = p10k
    summary["random_order_20"] = r20
    summary["mutmut"] = mut_sum
    summary["exploit_audit"] = p8_exp["counts_by_kind"]

    md: list[str] = ["# Audit-Generated Report Tables", ""]

    # 1. 500x5 Expert Sweep Table
    md.extend(
        [
            "## 1. Observation-Only Expert Sweep (500 Seeds x 5 Difficulties = 10,000 Episodes)",
            "",
            "| Environment | Difficulty | Episodes | Success Rate | 95% Wilson CI | Mean Score | Mean Violations |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in s500["rows"]:
        ci_lo, ci_hi = r["wilson_ci95"]
        md.append(
            f"| {r['env_id']} | {r['difficulty']} | {r['n_episodes']} | {r['success_rate']:.3f} | "
            f"[{ci_lo:.3f}, {ci_hi:.3f}] | {r['mean_score']:.3f} | {r['mean_violations']:.2f} |"
        )

    # 2. Phase 6 Test Split Summary
    md.extend(["", "## 2. Phase 6 Baselines (TEST Split)", (audit_root / "phase6" / "metrics" / "phase6_summary.md").read_text()])

    # 3. Phase 7 Before/After Summary
    md.extend(["", "## 3. Phase 7 Curriculum Training", (audit_root / "phase7" / "metrics" / "phase7_summary.md").read_text()])

    # 4. Phase 8 Ablations
    md.extend(["", "## 4. Phase 8 Paired Ablations (3 Seeds)", (audit_root / "phase8" / "metrics" / "phase8_ablations.md").read_text()])

    # 5. Performance & Mutation Summary
    md.extend(
        [
            "",
            "## 5. Performance (10,000 Episodes) & Validation Summary",
            f"- **10,000-episode single-process throughput:** {p10k['steps_per_second']:.1f} steps/s "
            f"({p10k['total_steps']} steps in {p10k['wall_seconds']:.2f} s)",
            f"- **Step latency (mean / p95 / p99):** {p10k['step_latency_us_mean']:.1f} / "
            f"{p10k['step_latency_us_p95']:.1f} / {p10k['step_latency_us_p99']:.1f} us",
            f"- **Memory (RSS start -> end):** {p10k['rss_start_mib']:.1f} MiB -> {p10k['rss_end_mib']:.1f} MiB",
            f"- **20 randomized-order pytest runs:** all_passed={r20['all_passed']} (n={r20['n_runs']})",
            f"- **Mutation testing (`classify_peg_state` + `PegInsertScorer`):** "
            f"{mut_sum['killed']} killed / {mut_sum['survived']} survived "
            f"({mut_sum['survived_logic']} logic, {mut_sum['survived_equivalent']} equivalent) "
            f"of {mut_sum['total_checked']} checked mutants",
            f"- **Exploit audit counts on Phase 7 checkpoints:** {p8_exp['counts_by_kind']}",
        ]
    )

    _ = p6, p7, p8_abl
    (audit_root / "summary_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (audit_root / "report_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    build_all_tables(Path("audit"))
    print("Generated audit/summary_stats.json and audit/report_tables.md")
