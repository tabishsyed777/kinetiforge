# Contributing to KinetiForge

We welcome contributions that improve physics fidelity, environment coverage, validation rigor, and documentation.

## Development Setup

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -e ".[dev]"
```

## Non-Negotiable Engineering Standards

1. **Physics-Only Ground Truth:** `Scorer` and success checks must derive outcomes exclusively from simulator state (`PhysicsState`: body poses, velocities, contacts, forces), never from agent actions or reward accumulators.
2. **Metric Separation:** Keep `success`, `score`, per-step `reward`, `episode_return`, and `safety_violations` strictly separate.
3. **Non-Circular Tests:** Derive expected physics values independently (closed-form equations, analytic kinematics, or geometric bounds). Never loosen tests or add `skip`/`xfail` to make CI pass.
4. **Observation-Only Policies:** Standard baselines and experts must set `uses_privileged_state = False` and consume only documented observations.
5. **Audit Trail:** Run `./scripts/run_audit_tests.sh <tag> tests` before submitting a PR and verify `ruff check`, `mypy`, and `pytest` pass with zero flaky failures.
