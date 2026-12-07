# KinetiForge Architecture Specification (Phase 0)

> **Status:** Phase 0 Design Specification (no implementation code in this phase).
> **Target Runtime:** Python 3.11, MuJoCo (CPU primary), Gymnasium-compatible API, PyTorch (`cuda -> mps -> cpu`).

---

## 1. Design Principles & Invariants

1. **Physics-Only Ground Truth:** `success` and `score` are computed exclusively from post-step simulator physics state (body poses, velocities, contacts, constraint forces, energies)—never from policy outputs, action history shortcuts, or internal reward accumulators.
2. **Strict Metric Separation:** Every episode exposes five distinct quantities that are never conflated:
   - `success` (`bool`): binary task completion from physics state.
   - `score` (`float`): continuous normalized or physical task quality computed by `Scorer`.
   - `reward` (`float`): per-step RL shaping signal returned by `env.step()`.
   - `episode_return` (`float`): $\sum_t r_t$ accumulated over an episode.
   - `safety_violations` (`SafetyReport`): discrete/continuous physical constraint violations (joint limits, torque saturation, self-collision, excessive contact force, falls, penetration).
3. **Engine Isolation:** `BaseRobotEnv` and `Scorer` communicate with simulation only through the `PhysicsBackend` protocol, allowing `MuJoCoBackend` (CPU) to be swapped or tested against analytic/mock backends without modifying environment or scorer logic.
4. **Observation Integrity:** Policies and scripted experts receive only the documented `observation` space. Privileged true state (`info["privileged_state"]` or direct backend queries) is strictly segregated for `Scorer`, `SafetyMonitor`, and explicitly labelled privileged upper-bound baselines.
5. **Split & Seed Determinism:** Every scenario is uniquely determined by `(env_id, split, difficulty, seed)` using an isolated `numpy.random.Generator` (PCG64). Same-platform trajectory hashes are deterministic across fresh processes; cross-platform equality across CPU/OS architectures is **not** bitwise guaranteed and is verified only within explicit floating-point tolerances.
6. **Audit-Driven Reporting:** All experimental tables, test counts, coverage metrics, and benchmark numbers are generated programmatically by scripts reading saved artifacts under `audit/`.

---

## 2. Repository Folder Tree

```text
kinetiforge/
├── pyproject.toml                     # Python 3.11, ruff, mypy, pytest, hypothesis, mutmut config
├── Dockerfile                         # Reproducible CPU build & headless verification image
├── LICENSE                            # Apache-2.0 or MIT
├── CONTRIBUTING.md
├── README.md
│
├── docs/
│   ├── ARCHITECTURE.md                # This specification (Phase 0)
│   ├── REPORT.md                      # arXiv-style technical report (Phase 10)
│   └── review_pack/                   # Independent 30+30 edge-case review specs per env
│
├── configs/
│   ├── splits.toml                    # Train / val / test / OOD randomization bounds
│   ├── ppo_default.toml               # PPO hyperparameters & curriculum schedule
│   ├── sac_default.toml               # SAC hyperparameters & curriculum schedule
│   └── ablations.toml                 # Phase 8 ablation matrix
│
├── src/
│   └── kinetiforge/
│       ├── __init__.py
│       ├── core/
│       │   ├── __init__.py
│       │   ├── types.py               # Split, Difficulty, PhysicsState, ContactInfo, SafetyReport
│       │   ├── backend.py             # PhysicsBackend protocol + MuJoCoBackend
│       │   ├── scenario.py            # Scenario, RandomizationSpec, ScenarioGenerator
│       │   ├── randomizer.py          # DomainRandomizer (mass, friction, noise, wind, terrain)
│       │   ├── safety.py              # SafetyMonitor & per-step physics sanity assertions
│       │   ├── scorer.py              # Scorer protocol & ScoreResult dataclass
│       │   ├── replay.py              # ReplayLogger (JSONL) & ReplayVerifier (SHA256)
│       │   ├── env.py                 # BaseRobotEnv (Gymnasium-compatible lifecycle & contract)
│       │   └── evaluator.py           # Evaluator, Wilson/bootstrap CIs, table generation
│       │
│       ├── assets/                    # Parametric MJCF / XML generators & meshes
│       │   ├── common.xml
│       │   ├── arm_pick_place.py      # Parametric MJCF builder for 4-6 DOF arm + gripper + table
│       │   ├── peg_insert.py          # Parametric MJCF builder for peg + chamfered/tight hole
│       │   ├── walker.py              # Parametric MJCF builder for planar biped + terrain heightfield
│       │   └── quad_hover.py          # Parametric MJCF builder for quadrotor + payload + markers
│       │
│       ├── envs/
│       │   ├── __init__.py            # Gymnasium registration (KinetiForge/*-v0)
│       │   ├── arm_pick_place.py      # ArmPickPlaceEnv + ArmPickPlaceScorer
│       │   ├── peg_insert.py          # PegInsertEnv + PegInsertScorer + jam/wedge classifier
│       │   ├── walker.py              # WalkerEnv + WalkerScorer + fall/stand detector
│       │   └── quad_hover.py          # QuadHoverEnv + QuadHoverScorer + wind dynamics
│       │
│       ├── policies/
│       │   ├── __init__.py            # Policy protocol + DoNothingPolicy + RandomPolicy
│       │   ├── arm_expert.py          # Observation-only IK/state-machine expert
│       │   ├── peg_expert.py          # Observation-only compliant/search expert
│       │   ├── walker_expert.py       # Standing baseline + observation-only gait controller
│       │   └── quad_pid.py            # Observation-only cascaded attitude/position PID
│       │
│       ├── rl/
│       │   ├── __init__.py
│       │   ├── device.py              # Device resolver: cuda -> mps -> cpu
│       │   ├── networks.py            # Actor-critic / Q-networks (PyTorch)
│       │   ├── ppo.py                 # PPO trainer with curriculum & checkpointing
│       │   ├── sac.py                 # SAC trainer with replay buffer & checkpointing
│       │   └── logging.py             # Offline-capable W&B + local JSONL metric logger
│       │
│       └── experiments/
│           ├── __init__.py
│           ├── eval_baselines.py      # Phase 6 multi-seed / multi-difficulty evaluation
│           ├── train_curriculum.py    # Phase 7 curriculum training + before/after eval
│           ├── ablations.py           # Phase 8 ablation suite
│           └── exploit_audit.py       # Phase 8 glitch/exploit detector
│
├── scripts/
│   ├── run_audit_tests.sh             # Captures SHA256(tests/), pip freeze, git hash, JUnit/cov XML
│   ├── generate_report_tables.py      # Reads audit/ artifacts -> markdown/LaTeX tables
│   └── render_demos.py                # Optional headless GIF renderer (marks NOT RUN if unavailable)
│
├── tests/
│   ├── conftest.py
│   ├── physics/                       # Analytic physics benchmarks (free fall, pendulum, energy, momentum, dt)
│   ├── core/                          # Backend, randomizer, replay determinism, lifecycle, evaluator
│   ├── envs/
│   │   ├── test_arm_pick_place.py     # FK cross-check, expert, 15+ tests
│   │   ├── test_peg_insert.py         # Geometric impossibility, jam/wedge, contact safety
│   │   ├── test_walker.py             # Standing baseline, fall/stationary zero locomotion score
│   │   └── test_quad_hover.py         # Hover m*g, free fall, PID tracking error
│   ├── validation/                    # Phase 9: 500x5 sweeps, 30+30 FA/FR, broken variants, perf
│   └── rl/                            # Phase 6-8: PPO/SAC smoke, checkpoint reload, device fallback
│
└── audit/                             # Saved immutable run evidence (per-phase & full validation)
    └── phase<N>/
        ├── commands.log
        ├── git_hash.txt
        ├── pip_freeze.txt
        ├── tests_sha256.txt
        ├── pytest_junit.xml
        ├── coverage.xml
        ├── raw_test.log
        └── metrics/                   # JSONL / JSON evaluation & ablation outputs
```

---

## 3. Text Class Diagram

```text
                          +----------------------+
                          |   <<gymnasium.Env>>  |
                          +----------+-----------+
                                     ^
                                     | inherits
+-------------------+     uses       |             uses     +---------------------+
|  PhysicsBackend   |<---------------+--------------------->|     Scorer          |
|  <<Protocol>>     |                |                      |    <<Protocol>>     |
+-------------------+                |                      +----------+----------+
| +load_model()     |         +------+-------+                         ^
| +reset()          |         | BaseRobotEnv |                         | implements
| +step()           |         +--------------+              +----------+-----------+
| +get_state()      |         | -backend     |              | ArmPickPlaceScorer   |
| +set_state()      |         | -generator   |              | PegInsertScorer      |
| +get_contacts()   |         | -randomizer  |              | WalkerScorer         |
| +get_energies()   |         | -scorer      |              | QuadHoverScorer      |
| +render_rgb()     |         | -safety      |              +----------+-----------+
+---------+---------+         | -logger      |                         | returns
          ^                   +------+-------+                         v
          | implements               |                      +----------------------+
+---------+---------+                |                      |     ScoreResult      |
|   MuJoCoBackend   |                | composed of          +----------------------+
+-------------------+                |                      | +success: bool       |
                                     +--------+             | +score: float        |
          +--------------------------+--------+------+      | +metrics: dict       |
          |                          |               |      | +failure_mode: str?  |
          v                          v               v      | +safety: SafetyReport|
+-------------------+      +------------------+   +---------------+ +--------------+
| ScenarioGenerator |      | DomainRandomizer |   | SafetyMonitor |
+-------------------+      +------------------+   +---------------+
| +generate()       |      | +sample_params() |   | +check_step() |
+---------+---------+      | +apply()         |   | +report()     |
          | produces       | +noisy_obs()     |   +-------+-------+
          v                +------------------+           | produces
+-------------------+                                     v
|     Scenario      |                             +---------------+
+-------------------+                             | SafetyReport  |
| +env_id: str      |                             +---------------+
| +split: Split     |                             | +joint_hits   |
| +difficulty: int  |                             | +torque_sat   |
| +seed: int        |                             | +self_coll    |
| +params: dict     |                             | +force_viol   |
+-------------------+                             | +falls        |
                                                  | +penetration  |
                                                  +---------------+
+-------------------+      logs      +----------------+
|   ReplayLogger    |<---------------+  BaseRobotEnv  |
+-------------------+                +----------------+
| +start_episode()  |                        ^
| +log_step()       |                        | interacts via obs/action
| +end_episode()    |                        |
+---------+---------+                +-------+--------+
          | verified by              |     Policy     |
          v                          |  <<Protocol>>  |
+-------------------+                +-------+--------+
|  ReplayVerifier   |                        ^
+-------------------+          +-------------+-------------+
| +replay_and_hash()|          |             |             |
+-------------------+   +------+-----+ +-----+------+ +----+-------+
                        | DoNothing/ | | Scripted / | | PPO / SAC  |
                        | Random     | | PID Expert | | Agents     |
                        +------------+ +------------+ +------------+
                                             ^
                                             | evaluated by
                                     +-------+--------+
                                     |   Evaluator    |
                                     +----------------+
                                     | +run_suite()   |
                                     | +wilson_ci()   |
                                     | +bootstrap_ci()|
                                     +----------------+
```

---

## 4. Key Core Interfaces

*(Interface specifications below define method contracts and data types; no runtime code is implemented in Phase 0.)*

### 4.1 `core/types.py`

```python
class Split(str, Enum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"
    OOD = "ood"

Difficulty = Literal[1, 2, 3, 4, 5]

@dataclass(frozen=True)
class ContactInfo:
    geom1: str
    geom2: str
    body1: str
    body2: str
    pos: tuple[float, float, float]
    normal: tuple[float, float, float]
    normal_force: float
    tangent_force: float
    penetration_depth: float  # >= 0.0; positive indicates interpenetration

@dataclass(frozen=True)
class PhysicsState:
    sim_time: float
    qpos: np.ndarray          # float64, copy-isolated
    qvel: np.ndarray          # float64, copy-isolated
    act: np.ndarray           # float64, actuator activations
    ctrl: np.ndarray          # float64, applied controls
    body_xpos: dict[str, np.ndarray]   # world position (3,)
    body_xquat: dict[str, np.ndarray]  # world quaternion (w, x, y, z)
    body_cvel: dict[str, np.ndarray]   # 6D velocity
    site_xpos: dict[str, np.ndarray]
    joint_torques: np.ndarray
    kinetic_energy: float
    potential_energy: float
    contacts: tuple[ContactInfo, ...]
    state_hash: str           # SHA256 of canonical little-endian qpos/qvel/time bytes
```

### 4.2 `core/backend.py` — `PhysicsBackend`

Swappable simulation interface so MuJoCo (CPU) can be replaced or cross-checked against analytic or future backends:

```python
class RendererUnavailableError(RuntimeError):
    """Raised when headless RGB rendering is unsupported on the current host."""

class PhysicsBackend(Protocol):
    @property
    def name(self) -> str: ...
    @property
    def dt(self) -> float: ...
    @property
    def nq(self) -> int: ...
    @property
    def nv(self) -> int: ...
    @property
    def nu(self) -> int: ...

    def load_xml(self, xml_string: str) -> None: ...
    def reset(self, qpos: np.ndarray | None = None, qvel: np.ndarray | None = None) -> PhysicsState: ...
    def step(self, ctrl: np.ndarray, n_substeps: int = 1) -> PhysicsState: ...
    def get_state(self) -> PhysicsState: ...
    def set_state(self, qpos: np.ndarray, qvel: np.ndarray, sim_time: float = 0.0) -> PhysicsState: ...

    # Parameter mutation hooks for DomainRandomizer (must act on the loaded model cleanly)
    def set_body_mass(self, body_name: str, mass: float) -> None: ...
    def set_geom_friction(self, geom_name: str, slide: float, spin: float, roll: float) -> None: ...
    def set_external_wrench(self, body_name: str, force: np.ndarray, torque: np.ndarray) -> None: ...
    def get_joint_limits(self) -> tuple[np.ndarray, np.ndarray]: ...
    def get_actuator_limits(self) -> tuple[np.ndarray, np.ndarray]: ...
    def forward_kinematics(self, site_name: str) -> tuple[np.ndarray, np.ndarray]: ...

    # Optional rendering; must fail honestly if offscreen GL context is unavailable
    def is_renderer_available(self) -> bool: ...
    def render_rgb(self, width: int = 480, height: int = 360, camera: str | None = None) -> np.ndarray: ...
    def close(self) -> None: ...
```

### 4.3 `core/scenario.py` — `Scenario` & `ScenarioGenerator`

```python
@dataclass(frozen=True)
class RandomizationSpec:
    split: Split
    difficulty: Difficulty
    mass_scale_range: tuple[float, float]
    friction_range: tuple[float, float]
    goal_radius_range: tuple[float, float]
    noise_std_range: tuple[float, float]
    disturbance_scale: float
    n_distractors: int
    # Split ranges are strictly disjoint or held-out for OOD (e.g., unseen mass/friction/noise)

@dataclass(frozen=True)
class Scenario:
    env_id: str
    split: Split
    difficulty: Difficulty
    seed: int
    xml_overrides: dict[str, Any]
    physics_params: dict[str, float]
    initial_state: dict[str, Any]
    goal_spec: dict[str, Any]
    noise_spec: dict[str, float]
    param_hash: str  # SHA256 of canonical JSON so Scenario identity is auditable

class ScenarioGenerator(Protocol):
    def get_spec(self, split: Split, difficulty: Difficulty) -> RandomizationSpec: ...
    def generate(self, seed: int, difficulty: Difficulty, split: Split = Split.TRAIN) -> Scenario: ...
```

### 4.4 `core/randomizer.py` — `DomainRandomizer`

```python
class DomainRandomizer:
    """Applies deterministic, split-scoped physical perturbations and observation noise."""
    def make_rng(self, env_id: str, split: Split, difficulty: Difficulty, seed: int) -> np.random.Generator: ...
    def apply_to_backend(self, backend: PhysicsBackend, scenario: Scenario) -> None: ...
    def apply_observation_noise(
        self,
        obs: np.ndarray | dict[str, np.ndarray],
        noise_spec: dict[str, float],
        rng: np.random.Generator,
    ) -> np.ndarray | dict[str, np.ndarray]: ...
```

- **RNG isolation:** `make_rng` hashes `(env_id, split.value, difficulty, seed)` with SHA-256 into a 128-bit integer seed for `np.random.Generator(np.random.PCG64(...))`. Global `np.random` and Python `random` are never used.
- **Train / Val / Test / OOD separation:**
  - `TRAIN`: standard in-distribution difficulty scaling `1..5`.
  - `VAL` & `TEST`: non-overlapping seed subspaces + distinct parameter sub-intervals or stratified held-out seeds.
  - `OOD`: strictly outside `TRAIN` bounds (e.g., higher/lower object mass, lower/higher friction, elevated sensor noise, stronger wind gusts, steeper terrain roughness).

### 4.5 `core/safety.py` — `SafetyMonitor` & `SafetyReport`

```python
@dataclass(frozen=True)
class SafetyViolation:
    step: int
    kind: Literal[
        "joint_limit",
        "torque_saturation",
        "self_collision",
        "excessive_contact_force",
        "fall",
        "excessive_penetration",
        "numerical_nan_inf",
    ]
    magnitude: float
    limit: float
    detail: str

@dataclass(frozen=True)
class SafetyReport:
    total_violations: int
    joint_limit_hits: int
    torque_saturation_steps: int
    self_collision_steps: int
    excessive_force_steps: int
    fall_events: int
    penetration_violations: int
    nan_inf_detected: bool
    max_contact_force: float
    max_penetration_depth: float
    events: tuple[SafetyViolation, ...]

class SafetyMonitor:
    def reset(self) -> None: ...
    def check_step(self, step_idx: int, state: PhysicsState, backend: PhysicsBackend, cfg: SafetyConfig) -> list[SafetyViolation]: ...
    def build_report(self) -> SafetyReport: ...
```

### 4.6 `core/scorer.py` — `Scorer` & `ScoreResult`

```python
@dataclass(frozen=True)
class ScoreResult:
    success: bool                    # Derived strictly from physics state
    score: float                     # Bounded task quality metric (distinct from episode_return)
    metrics: dict[str, float]        # Domain-specific physical quantities (errors, depth, speed, energy)
    safety: SafetyReport             # Tracked independently; never hidden inside score alone
    failure_mode: str | None         # e.g., "jammed", "wedged", "fallen", "crashed", "timeout", None

class Scorer(Protocol):
    def reset(self, scenario: Scenario, initial_state: PhysicsState) -> None: ...
    def observe_step(self, step_idx: int, state: PhysicsState, action: np.ndarray, safety_events: list[SafetyViolation]) -> None: ...
    def finalize(self, final_state: PhysicsState) -> ScoreResult: ...
```

### 4.7 `core/replay.py` — `ReplayLogger` & `ReplayVerifier`

```python
@dataclass(frozen=True)
class ReplayHeader:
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

@dataclass(frozen=True)
class ReplayStep:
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

class ReplayLogger:
    def open(self, path: Path, header: ReplayHeader) -> None: ...
    def log_step(self, record: ReplayStep) -> None: ...
    def close(self) -> str: ...  # Returns SHA256 digest of complete trajectory

class ReplayVerifier:
    def verify_file(
        self,
        env_factory: Callable[[], BaseRobotEnv],
        replay_path: Path,
        atol: float = 0.0,           # 0.0 on identical host/OS/arch; explicit tolerance cross-platform
    ) -> ReplayCheckResult: ...
```

### 4.8 `core/env.py` — `BaseRobotEnv`

```python
class EnvLifecycleState(str, Enum):
    UNINITIALIZED = "uninitialized"
    READY = "ready"
    DONE = "done"      # terminated or truncated
    CLOSED = "closed"

class BaseRobotEnv(gymnasium.Env, ABC):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        backend: PhysicsBackend,
        generator: ScenarioGenerator,
        randomizer: DomainRandomizer,
        scorer: Scorer,
        safety_monitor: SafetyMonitor,
        difficulty: Difficulty = 1,
        split: Split = Split.TRAIN,
        max_steps: int = 200,
        frame_skip: int = 5,
        action_mode: Literal["clip", "reject"] = "clip",
        reward_mode: Literal["dense", "sparse"] = "dense",
        replay_logger: ReplayLogger | None = None,
    ) -> None: ...

    # Gymnasium lifecycle with strict guards:
    # - step() before reset() -> raises RuntimeError
    # - step() after terminated/truncated -> raises RuntimeError
    # - step() with NaN/inf or wrong shape -> raises ValueError
    # - out-of-range finite action -> clipped ("clip") or raises ValueError ("reject")
    # - close() is idempotent
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]: ...
    def step(self, action: np.ndarray) -> tuple[Any, float, bool, bool, dict[str, Any]]: ...
    def render(self) -> np.ndarray | None: ...
    def close(self) -> None: ...

    # Subclass hooks (no direct access to reward internals by Scorer)
    @abstractmethod
    def _build_scenario_xml(self, scenario: Scenario) -> str: ...
    @abstractmethod
    def _get_documented_observation(self, state: PhysicsState) -> np.ndarray | dict[str, np.ndarray]: ...
    @abstractmethod
    def _compute_step_reward(self, prev_state: PhysicsState, next_state: PhysicsState, action: np.ndarray) -> float: ...
    @abstractmethod
    def _check_termination(self, state: PhysicsState) -> tuple[bool, str | None]: ...
```

`info` returned on `step()` / final step always separates:
- `info["success"]` (`bool`, from physics / `Scorer` on episode end or current check)
- `info["score_result"]` (`ScoreResult` on episode end)
- `info["episode_return"]` (`float`, running sum of `reward`)
- `info["safety_violations_step"]` and `info["safety_report"]`
- `info["state_hash"]`

### 4.9 `core/evaluator.py` — `Evaluator`

```python
class Policy(Protocol):
    name: str
    uses_privileged_state: bool  # Must be False for all standard baselines & experts
    def reset(self, observation_space: gymnasium.Space, action_space: gymnasium.Space, seed: int | None = None) -> None: ...
    def act(self, observation: Any) -> np.ndarray: ...

@dataclass(frozen=True)
class EvalSummary:
    env_id: str
    policy_name: str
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
    failure_modes: dict[str, int]

class Evaluator:
    def evaluate(
        self,
        env_factory: Callable[[Difficulty, Split], BaseRobotEnv],
        policies: Sequence[Policy],
        difficulties: Sequence[Difficulty],
        splits: Sequence[Split],
        seeds: Sequence[int],
        do_nothing_policy: Policy | None = None,
    ) -> list[EvalSummary]: ...
```

---

## 5. Environment Contracts Overview

| Environment | Observation Space (Documented Only) | Action Space | Physics Success Criterion | Safety Violations |
| :--- | :--- | :--- | :--- | :--- |
| **`ArmPickPlaceEnv`** | Dict (`observation`: joint pos/vel, gripper width/contact, object pose/vel; `achieved_goal`: object xyz+quat; `desired_goal`: target xyz+quat) + optional noise | Joint delta-position or velocity + gripper command $\in [-1, 1]^d$ | Object within position/orientation tolerance of goal **and** linear/angular velocity below settling threshold (stably resting, not flying through) | Joint limits, torque saturation, self-collision, table/object excessive impact force, penetration |
| **`PegInsertEnv`** | Joint/end-effector pos/vel, peg pose, wrist F/T sensor (noisy), nominal hole pose estimate | Cartesian impedance / joint delta + vertical insertion command $\in [-1, 1]^d$ | Peg tip inserted past depth threshold **and** inside hole radial clearance **and** contact force $\le F_{\max}$; classifies `jammed` vs `wedged` | Excessive contact force ($> F_{\text{safe}}$), joint limits, torque saturation, excessive penetration |
| **`WalkerEnv`** | Joint angles/velocities, torso pitch/height/vel, foot contact booleans, target velocity $v^*$ (no terrain height lookahead unless documented) | Joint torque targets $\in [-1, 1]^d$ | Tracked forward distance at target velocity over horizon without falling | Falls (torso height/pitch breach), joint-limit hits, torque saturation, self-collision |
| **`QuadHoverEnv`** | Position, quaternion/rotation, linear & angular velocity, current waypoint target, payload-free nominal state + optional sensor noise | Collective thrust + body rate / rotor commands $\in [-1, 1]^4$ | Waypoint error below threshold for dwell window without crash | Crash (ground/obstacle impact), attitude flip/bounds, thrust saturation, penetration |

---

## 6. Physics Fidelity & Reward Integrity Validation Plan

### 6.1 Physics Fidelity Validation (`tests/physics/` & Environment Validators)
Every numerical tolerance is derived explicitly from integration step size $\Delta t$, solver iterations, and finite-precision arithmetic:
1. **Free Fall ($s = \frac{1}{2}gt^2$):** Drop an unconstrained body from rest under gravity $g = 9.81\,\text{m/s}^2$; compare simulated $z(t)$ at multiple checkpoints $t_k$ against analytic $z_0 - \frac{1}{2}gt_k^2$ within semi-implicit Euler discretization bound $O(g\,\Delta t \cdot t_k)$.
2. **Simple Pendulum Period ($T = 2\pi\sqrt{L/g}$):** Small-angle release ($\theta_0 \le 0.05\,\text{rad}$); zero-crossing period measured over multiple cycles compared against analytic small-angle formula + finite-amplitude correction $\left(1 + \frac{\theta_0^2}{16}\right)$.
3. **Energy Conservation & Damped Decay:**
   - Frictionless / zero-damping system: relative total energy drift $|\Delta E / E_0|$ bounded over $N$ steps.
   - Damped system ($c > 0$): $E(t_{k+1}) \le E(t_k) + \epsilon_{\text{num}}$ monotonically non-increasing.
4. **Momentum Conservation in Elastic Collision:** Two colliding bodies with restitution $e=1$ and zero external horizontal forces preserve $\sum m_i v_i$ within solver tolerance.
5. **Timestep Convergence:** Running with $\Delta t$ vs $\Delta t / 2$ reduces trajectory error $\|x_{\Delta t}(T) - x_{\text{ref}}(T)\|$ by the expected integrator order factor.
6. **Env-Specific Analytic & Geometric Checks:**
   - `ArmPickPlaceEnv`: Independent closed-form forward kinematics (`scipy.spatial.transform` / homogeneous transforms from DH/MJCF joint frames) matches `backend.forward_kinematics("ee_site")` across random joint configurations.
   - `PegInsertEnv`: Geometric sweep proving `success == False` whenever peg centerline offset exceeds radial hole clearance minus peg radius.
   - `WalkerEnv`: Stationary / fallen robot yields zero locomotion score; standing controller stays upright without forward progress.
   - `QuadHoverEnv`: Equilibrium hover thrust equals $m_{\text{total}} g$; zero-thrust free fall matches $z_0 - \frac{1}{2}gt^2$; observation-only cascaded PID meets target tracking bound.
7. **Per-Step Physics Sanity Invariants:** Asserted in tests on every step: no `NaN`/`Inf` in `qpos`/`qvel`/observations/rewards, penetration depth $\le \delta_{\max}$, joint and actuator bounds respected.

### 6.2 Reward & Scorer Integrity Validation
1. **Non-Circular Test Derivation:** Expected values in tests are computed independently from closed-form physics, analytic geometry, or brute-force grids—never read back from `env` or `scorer` internal attributes.
2. **Distinction Enforcement:** Tests verify that `success`, `score`, `reward`, `episode_return`, and `safety_violations` respond independently (e.g., high shaping reward during a safety violation still flags `safety_report.total_violations > 0`; a policy vibrating into tolerance without settling fails `success`).
3. **False-Accept & False-Reject Suite (Phase 9):** 30 wrong-but-plausible failure trajectories (e.g., object hovering above goal, peg wedged near rim, walker lunging and falling, quadrotor grazing waypoint while crashing) and 30 correct-but-different valid trajectories per environment, plus an exported `docs/review_pack/` spec for independent model review.
4. **Broken-Variant Mutation Checks (Phase 9):** Automated verification that test suite fails if:
   - Scorer always returns `1` or always returns `0`
   - `ScenarioGenerator` ignores `seed`
   - Observation leaks goal or hidden privileged state (where undocumented)
   - `reset()` leaks state from prior episode
   - Reward is unbounded / `NaN`
   - Safety checks are disabled
   - Success tolerance is loosened beyond spec
5. **Mutation Testing (`mutmut`):** Executed against `scorer.py` and environment success-check modules; every surviving mutant is classified (`cosmetic`, `equivalent`, `logic`) and every `logic` survivor is eliminated with a new unit test.
6. **Exploit Audit (Phase 8):** Automated trajectory scanner checking trained RL policies for tunneling/interpenetration, fling-and-catch exploits, boundary vibration, contact instability farming, stationary metric gaming, and high-score + high-safety-violation episodes.

### 6.3 Determinism, Platform Scope & Audit Pipeline
- **Same-Platform Determinism:** Verified across fresh Python subprocesses, varied `PYTHONHASHSEED`, `LC_ALL`, `TZ`, and 20 randomized `pytest` execution orders via `ReplayVerifier` SHA-256 trajectory digests.
- **Cross-Platform Caveat (Documented Limitation):** Bitwise identical trajectories across different CPUs (x86_64 vs ARM64) or OS math libraries are **not** guaranteed due to floating-point FMA/libm/SIMD differences; cross-platform tests compare states only within explicit numerical tolerance.
- **Audit Artifact Chain (`audit/phase<N>/`):** Every test/eval run records pre-run SHA-256 of `tests/`, `git rev-parse HEAD`, `uv pip freeze`, exact `commands.log`, JUnit XML, coverage XML, and raw stdout/stderr logs. All report tables are compiled strictly from these artifacts.
