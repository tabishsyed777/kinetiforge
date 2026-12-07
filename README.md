# KinetiForge

**Physics-validated, deterministic Gymnasium robotics benchmarks built on CPU MuJoCo — with strict reward/success/safety separation and full trajectory auditability.**

KinetiForge provides four continuous-control environments designed to catch reward hacking, circular testing, and silent physics glitches before they reach real hardware:

1. **`ArmPickPlaceEnv`** — 4-DOF arm + parallel gripper pick-and-place with goal-conditioned `Dict` observations, distractors, and settling verification.
2. **`PegInsertEnv`** — 5-DOF compliant peg-in-hole assembly with octagonal clearance walls, wrist force-torque feedback, and `jammed`/`wedged` failure classification.
3. **`WalkerEnv`** — Planar quadruped locomotion over flat and uneven terrain with explicit fall detection, energy accounting, and a standing baseline.
4. **`QuadHoverEnv`** — 6-DOF quadrotor hover and multi-waypoint tracking under randomized payload mass and wind gusts.

---

## Visual Demos (Headless MuJoCo RGB Renders)

| `ArmPickPlaceEnv` | `PegInsertEnv` | `WalkerEnv` | `QuadHoverEnv` |
| :---: | :---: | :---: | :---: |
| ![ArmPickPlaceEnv](docs/assets/ArmPickPlaceEnv.gif) | ![PegInsertEnv](docs/assets/PegInsertEnv.gif) | ![WalkerEnv](docs/assets/WalkerEnv.gif) | ![QuadHoverEnv](docs/assets/QuadHoverEnv.gif) |

*(Rendered on host via `scripts/render_demos.py` using `ArmPickPlaceExpert`, `PegInsertExpert`, `WalkerGaitExpert`, and `QuadPIDPolicy`.)*

---

## 30-Second Quickstart

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -e ".[dev]"
pytest tests
```

```python
import gymnasium as gym
import kinetiforge.envs  # registers KinetiForge/*-v0
from kinetiforge.core.types import Split
from kinetiforge.policies.quad_pid import QuadPIDPolicy

env = gym.make("KinetiForge/QuadHover-v0", difficulty=2, split=Split.TEST)
obs, info = env.reset(seed=42)
policy = QuadPIDPolicy()
policy.reset(env.observation_space, env.action_space, seed=42)

done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(policy.act(obs))
    done = terminated or truncated

print("Success:", info["success"], "Score:", info["score"], "Violations:", info["safety_report"].total_violations)
env.close()
```

---

## Architecture Overview

```text
  Policy (obs only) ──action──▶ BaseRobotEnv (lifecycle guards, action clip/reject)
                                  │
           ┌──────────────────────┼──────────────────────┐
           ▼                      ▼                      ▼
    PhysicsBackend         SafetyMonitor              Scorer
    (MuJoCoBackend)   (limits, forces, falls)   (physics-only truth)
           │                      │                      │
           └──────────────────────┼──────────────────────┘
                                  ▼
                 ReplayLogger (JSONL + SHA256) / Evaluator (Wilson & Bootstrap CIs)
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for full interface specifications and [docs/REPORT.md](docs/REPORT.md) for the technical report.

---

## Key Results (Audit-Generated from `audit/`)

### Observation-Only Expert vs. Baselines (`TEST` Split, Mean Across Difficulties 1–5)

| Environment | Policy | Success Rate | Mean Score | Do-Nothing Score | Delta vs Do-Nothing | Violation Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `ArmPickPlaceEnv` | `do_nothing` | 0.000 | 0.243 | 0.243 | +0.000 | 0.000 |
| `ArmPickPlaceEnv` | `arm_scripted_expert` | 0.850 | 0.856 | 0.243 | +0.613 | 0.000 |
| `PegInsertEnv` | `do_nothing` | 0.000 | 0.067 | 0.067 | +0.000 | 0.000 |
| `PegInsertEnv` | `peg_compliant_expert` | 0.500 | 0.662 | 0.067 | +0.594 | 0.000 |
| `WalkerEnv` | `do_nothing` | 0.000 | 0.000 | 0.000 | +0.000 | 1.000 |
| `WalkerEnv` | `walker_stand_baseline` | 0.000 | 0.000 | 0.000 | +0.000 | 0.000 |
| `WalkerEnv` | `walker_gait_expert` | 0.900 | 0.618 | 0.000 | +0.618 | 0.000 |
| `QuadHoverEnv` | `do_nothing` | 0.000 | 0.000 | 0.000 | +0.000 | 0.000 |
| `QuadHoverEnv` | `quad_pid_expert` | 0.850 | 0.674 | 0.000 | +0.674 | 0.000 |

### Large-Scale Validation & Performance (`audit/phase9/`)
- **500 seeds × 5 difficulties (10,000 expert episodes, 2,475,000 steps):** 12,056.3 aggregate steps/s across 6 CPU workers (`ArmPickPlaceEnv` d1=1.000 → d5=0.738; `PegInsertEnv` d1=1.000 → d5=0.000; `WalkerEnv` d1=1.000 → d5=0.704; `QuadHoverEnv` d1=1.000 → d5=0.192).
- **10,000-episode single-process benchmark:** 787.5 steps/s (including 10,000 full XML recompilations), 901.2 μs mean step latency, 0.0 MiB RSS growth (`76.4 MiB -> 76.4 MiB`).
- **20 randomized-order `pytest` runs:** 20/20 passed (`0` flaky tests).
- **Mutation testing (`mutmut` on `classify_peg_state` + `PegInsertScorer`):** 238 killed, 23 survived (`0` logic, `0` cosmetic, `23` equivalent) of 261 checked mutants.
- **Non-CPU hardware / real robot:** CUDA GPU training, MuJoCo MJX, and real-robot transfer are **NOT RUN** (this host has Apple MPS + CPU only; no NVIDIA CUDA GPU or physical robot attached).
