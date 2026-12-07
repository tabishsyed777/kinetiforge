# KinetiForge: Physics-Validated, Audit-Backed Robotics Environments for Reinforcement Learning

## Abstract
Reinforcement learning benchmarks in robotics frequently conflate shaping rewards with physical task completion, hide safety violations inside scalar penalties, or rely on circular tests that validate simulator behavior against the environment's own internal state. We present **KinetiForge**, an open-source suite of four MuJoCo-based Gymnasium environments—`ArmPickPlaceEnv`, `PegInsertEnv`, `WalkerEnv`, and `QuadHoverEnv`—built on a shared deterministic core that strictly separates `success`, `score`, per-step `reward`, `episode_return`, and `safety_violations`. All physical validations are derived from closed-form equations and independent kinematics, all baseline and expert policies consume strictly documented observations, and every numerical result in this report is programmatically extracted from saved artifacts under `audit/`.

---

## 1. Motivation
Standard RL suites often expose a single scalar return, allowing policies to exploit contact instabilities, vibrate inside tolerances without settling, hit joint limits while still achieving task goals, or earn shaping rewards while stationary. KinetiForge addresses these failure modes through:
1. **Physics-only scoring (`Scorer`):** Episode success and quality scores are computed exclusively from post-step simulator state (`qpos`, `qvel`, `contacts`, constraint forces, energies).
2. **Explicit split & difficulty control:** `ScenarioGenerator` isolates `train`, `val`, `test`, and strictly out-of-distribution (`ood`) parameter regimes across difficulties `1–5` using SHA-256-seeded `PCG64` generators.
3. **Engine abstraction (`PhysicsBackend`) & replay auditability:** `ReplayLogger` and `ReplayVerifier` record canonical little-endian state hashes across steps to verify same-platform determinism across fresh processes, `PYTHONHASHSEED`, `LC_ALL`, and `TZ`.

---

## 2. Environment Design

| Environment | Action Space | Observation (Documented Only) | Physics Success Criterion | Safety Invariants |
| :--- | :--- | :--- | :--- | :--- |
| `ArmPickPlaceEnv` | `Box([-1, 1], (5,))` (4 joint deltas + gripper) | Goal-conditioned `Dict`: `observation` (25D), `achieved_goal` (3D), `desired_goal` (3D) | Cube on table (`z >= 0.045`), `||p - g|| <= tol`, and settled (`v <= 0.06 m/s`, `omega <= 0.60 rad/s`) | Joint limits, self-collision, contact force (`300 N`), penetration (`0.025 m`) |
| `PegInsertEnv` | `Box([-1, 1], (5,))` (XYZ + tilt compliance) | `Box(17,)`: tip pose, tilt, vel, wrist F/T, nominal hole, clearance | Depth `>= 0.048 m`, radial offset `<= clearance + 0.0015 m`, tilt `<= 0.12 rad`, `force <= 75 N` | Excessive contact force (`75 N`), joint limits, penetration (`0.02 m`); classifies `jammed` vs `wedged` |
| `WalkerEnv` | `Box([-1, 1], (8,))` (4 hip + 4 knee torques) | `Box(26,)`: torso z/pitch/vel, 8 joint pos/vel, 4 foot contacts, target speed | Upright (`z >= 0.19`, `|pitch| <= 0.75`), non-stationary (`d >= 0.15 m`), `d >= 0.55 * v_target * T` | Falls, joint limits, torque saturation, self-collision, contact force (`1500 N`) |
| `QuadHoverEnv` | `Box([-1, 1], (4,))` (thrust + 3 body torques) | `Box(20,)`: pos, quat, lin/ang vel, active waypoint, error, remaining frac | All sequential waypoints visited with `final_wp_error <= wp_tol` and zero crash | Ground/ceiling/flip crash, thrust/torque saturation, penetration |

---

## 3. Physics Fidelity & Validation

### 3.1 Independent Analytic Physics Benchmarks (`tests/physics/test_analytic_physics.py`)
- **Free Fall ($s = \frac{1}{2} g t^2$):** Checked at $t \in \{0.1, 0.2, 0.3, 0.4, 0.5\}\text{ s}$. Semi-implicit Euler ($\Delta t = 1\text{ ms}$) matches within $3.0 \times 10^{-3}\text{ m}$ (theoretical first-order bound $\frac{1}{2} g \Delta t T \approx 2.45 \times 10^{-3}\text{ m}$); RK4 matches within $1.0 \times 10^{-6}\text{ m}$.
- **Simple Pendulum Period ($T = 2\pi\sqrt{L/g}$):** Small-angle release ($\theta_0 = 0.04\text{ rad}$, RK4 $\Delta t = 0.5\text{ ms}$) matches analytic period within $5.0 \times 10^{-4}$ relative error.
- **Energy Conservation & Damped Decay:** Frictionless pendulum preserves total mechanical energy within $1.0 \times 10^{-5}$ relative drift over 2,000 RK4 steps; damped pendulum ($c = 0.4$) satisfies $E_{k+1} \le E_k + 10^{-9}\text{ J}$ monotonically and decays below $60\%$ of initial energy above equilibrium.
- **Elastic Collision Momentum Conservation:** Two sliding spheres ($m_1 = 1\text{ kg}, m_2 = 2\text{ kg}$) conserve linear momentum within $1.0 \times 10^{-6}\text{ kg}\cdot\text{m/s}$ and match closed-form velocities within $1.0 \times 10^{-3}\text{ m/s}$.
- **Timestep Convergence:** Halving $\Delta t$ across $\{0.01, 0.005, 0.0025\}\text{ s}$ reduces Euler error relative to a fine RK4 reference by $\ge 1.8\times$ per halving.
- **Environment-Specific Physical Proofs:** `ArmPickPlaceEnv` SE(3) forward kinematics via `scipy.spatial.transform.Rotation` matches `MuJoCoBackend.forward_kinematics` within $10^{-10}\text{ m}$ across 25 random poses; `PegInsertEnv` physically blocks downward insertion outside radial clearance; `QuadHoverEnv` equilibrium hover thrust equals $m g$ within $10^{-8}\text{ m}$ over 250 steps and zero-thrust free fall matches $z_0 - \frac{1}{2}gt^2$ within $10^{-5}\text{ m}$.

### 3.2 Scorer Integrity, False-Accept/False-Reject, and Mutation Testing
- **30 wrong-but-plausible + 30 correct-but-different cases per env (240 total):** 0% false-accept and 0% false-reject rates across all 4 environments (`tests/validation/test_fa_fr_and_broken_variants.py`). An independent specification pack is provided in [docs/review_pack/REVIEW_PACK.md](review_pack/REVIEW_PACK.md).
- **Broken-variant checks:** All 8 broken variants (always-1 scorer, always-0 scorer, seed-ignoring generator, hidden-state observation leak, dirty episode reset, unbounded reward, disabled safety, loosened tolerance) are explicitly caught by automated assertions.
- **Mutation testing (`mutmut`):** On `classify_peg_state` and `PegInsertScorer`, 261 mutants were checked: **238 killed**, **23 survived** (`0` logic, `0` cosmetic, `23` mathematically equivalent; see [mutmut_classified.md](../audit/phase9/metrics/mutmut_classified.md)).

---

## 4. Experimental Results (Extracted from `audit/`)

### 4.1 500 Seeds × 5 Difficulties Expert Sweep (10,000 Episodes, `TEST` Split)
All expert policies have `uses_privileged_state = False`.

| Environment | Diff 1 Succ (95% Wilson CI) | Diff 2 Succ | Diff 3 Succ | Diff 4 Succ | Diff 5 Succ (95% Wilson CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ArmPickPlaceEnv` (`arm_scripted_expert`) | 1.000 [0.992, 1.000] | 1.000 | 0.962 | 0.842 | 0.738 [0.698, 0.775] |
| `PegInsertEnv` (`peg_compliant_expert`) | 1.000 [0.992, 1.000] | 0.888 | 0.504 | 0.174 | 0.000 [0.000, 0.008] |
| `WalkerEnv` (`walker_gait_expert`) | 1.000 [0.992, 1.000] | 0.996 | 0.988 | 0.918 | 0.704 [0.663, 0.742] |
| `QuadHoverEnv` (`quad_pid_expert`) | 1.000 [0.992, 1.000] | 1.000 | 0.984 | 0.580 | 0.192 [0.160, 0.229] |

### 4.2 Curriculum PPO Before/After Reloaded Checkpoints (Phase 7, 4,096 Steps on `mps`)
Evaluated on identical held-out `test` and `ood` scenarios after saving and reloading checkpoints:

| Environment | Split | Before Score | After Score | Delta Score | Before Return | After Return | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `ArmPickPlaceEnv` | `test` | 0.240 | 0.234 | -0.005 | -125.63 | -123.23 | worse |
| `ArmPickPlaceEnv` | `ood` | 0.261 | 0.258 | -0.003 | -120.31 | -117.75 | worse |
| `PegInsertEnv` | `test` | 0.065 | 0.065 | +0.000 | -203.61 | -203.42 | improved |
| `PegInsertEnv` | `ood` | 0.073 | 0.070 | -0.003 | -197.70 | -198.42 | worse |
| `WalkerEnv` | `test` | 0.000 | 0.000 | +0.000 | -0.00 | +1.35 | unchanged |
| `WalkerEnv` | `ood` | 0.000 | 0.000 | +0.000 | -0.00 | -0.29 | unchanged |
| `QuadHoverEnv` | `test` | 0.000 | 0.000 | +0.000 | -68.34 | -8.01 | unchanged |
| `QuadHoverEnv` | `ood` | 0.000 | 0.000 | +0.000 | -48.88 | -11.63 | unchanged |

*Honest observation:* At a 4,096-step budget, PPO improves episode return substantially on `QuadHoverEnv` (`-68.34 -> -8.01`, reducing early crashes) and modestly on `WalkerEnv` (`test`), while task-completion `score` remains unchanged or slightly worse on manipulation tasks that require longer horizons to discover contact-rich solutions.

### 4.3 Paired-Seed Ablations (Phase 8, 3 Seeds Each, `train_steps=1024`)

| Axis | Env | Variant A | Variant B | A Return | B Return | Paired Delta (B − A) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| (a) Dense vs sparse reward | `QuadHoverEnv` | `dense` | `sparse` | -24.46 | +8.61 | +33.07 |
| (b) Domain randomization | `QuadHoverEnv` | `dr_on` | `dr_off` | -26.74 | -19.90 | +6.84 |
| (c) Observation noise | `WalkerEnv` | `noise_0.0` | `noise_0.03` | -0.02 | -0.02 | +0.00 |
| (d) Action smoothness penalty | `WalkerEnv` | `smooth_0.0` | `smooth_0.05` | -0.02 | +0.28 | +0.30 |
| (e) Frame-skip / frequency | `QuadHoverEnv` | `skip_3` | `skip_10` | -30.24 | -6.92 | +23.32 |
| (f) Train vs OOD split | `QuadHoverEnv` | `train_split` | `ood_split` | -26.83 | -26.74 | +0.09 |

---

## 5. Exploit Audit & Performance
- **Exploit Audit (`audit/phase8/metrics/phase8_exploit_audit.json`):** Across `do_nothing` and Phase 7 `ppo_after` checkpoints on all 4 environments, automated auditing detected `0` tunneling/penetration glitches, `0` fling/teleport jumps, `0` tolerance-vibration exploits, `0` stationary reward-farming episodes, and `0` safety-violating successes; it flagged `3` `joint_limit_violation` and `2` `contact_instability` findings in early PPO rollouts.
- **10,000-Episode Benchmark (`audit/phase9/metrics/phase9_perf_10k.json`):** Single-process throughput **787.5 steps/s** (100,000 steps over 10,000 full `MjModel` resets in 126.99 s), mean step latency **901.2 μs** (p95 **1955.8 μs**, p99 **5179.4 μs**), and zero RSS memory growth (`76.4 MiB -> 76.4 MiB`).
- **Determinism & Flake Resistance:** 20/20 randomized-order `pytest` runs passed; same-host trajectory SHA-256 hashes match identically across fresh subprocesses, `PYTHONHASHSEED`, `LC_ALL`, and `TZ`.

---

## 6. Limitations & Scope Boundaries
1. **Platform-Dependent Determinism:** Bitwise trajectory equality across differing CPU ISAs (e.g., Apple ARM64 vs. x86_64) or OS `libm`/BLAS implementations is **not** guaranteed due to floating-point FMA and transcendental rounding differences; cross-platform verification is supported only within explicit state tolerances (`ReplayVerifier(atol=...)`).
2. **Sim-to-Real Gap:** KinetiForge models rigid-body dynamics, idealized parallel-jaw/point contacts, and Gaussian sensor noise without actuator electrical latency, backlash, aerodynamic blade-flapping, or unmodeled cable harness forces. No real-robot experiments were performed (**NOT RUN**).
3. **Accelerator Scope:** CUDA GPU and MuJoCo MJX runs are **NOT RUN** (host provides CPU and Apple MPS only). All RL training budgets in Phases 6–8 are intentionally small CPU/MPS baselines rather than asymptotic million-step converged runs.

---

## 7. Future Work
- Add a MuJoCo MJX / JAX vectorized `PhysicsBackend` once an NVIDIA GPU test runner is available.
- Extend `ArmPickPlaceEnv` and `PegInsertEnv` with asymmetric 6-DOF industrial manipulators and vision-based `rgbd` observations.
- Scale Phase 7 curriculum PPO/SAC runs to 500k+ steps on multi-GPU hardware and verify real-world sim-to-real transfer on a physical robot arm.
