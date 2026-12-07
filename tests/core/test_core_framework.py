"""Core framework tests: backend, randomizer, scenarios, lifecycle, replay determinism, evaluator."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
from numpy.typing import NDArray

from kinetiforge.core.backend import MuJoCoBackend, PhysicsBackend, RendererUnavailableError
from kinetiforge.core.env import BaseRobotEnv, EnvLifecycleState
from kinetiforge.core.evaluator import Evaluator, bootstrap_ci, wilson_ci
from kinetiforge.core.randomizer import DomainRandomizer
from kinetiforge.core.replay import ReplayVerifier
from kinetiforge.core.safety import SafetyConfig, SafetyReport, SafetyViolation
from kinetiforge.core.scenario import Scenario, build_standard_split_spec, make_isolated_rng
from kinetiforge.core.scorer import ScoreResult
from kinetiforge.core.types import Difficulty, PhysicsState, Split

_MINI_ARM_XML = """
<mujoco>
  <option gravity="0 0 -9.81" timestep="0.005"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" friction="0.8 0.005 0.0001"/>
    <body name="arm_link1" pos="0 0 0.5">
      <joint name="j1" type="hinge" axis="0 1 0" limited="true" range="-1.5 1.5" damping="0.1"/>
      <geom name="link1_geom" type="capsule" fromto="0 0 0 0.4 0 0" size="0.03" mass="1.0"/>
      <site name="ee_site" pos="0.4 0 0"/>
    </body>
    <body name="target_box" pos="0.3 0 0.1">
      <freejoint name="box_free"/>
      <geom name="box_geom" type="box" size="0.04 0.04 0.04" mass="0.5" friction="0.6 0.005 0.0001"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="m1" joint="j1" ctrlrange="-10 10" ctrllimited="true"/>
  </actuator>
</mujoco>
"""


class _MiniGenerator:
    def get_spec(self, split: Split, difficulty: Difficulty) -> Any:
        return build_standard_split_spec(split, difficulty)

    def generate(self, seed: int, difficulty: Difficulty, split: Split = Split.TRAIN) -> Scenario:
        spec = self.get_spec(split, difficulty)
        rng = make_isolated_rng("MiniTestEnv", split, difficulty, seed)
        mass = float(rng.uniform(*spec.mass_scale_range)) * 0.5
        friction = float(rng.uniform(*spec.friction_range))
        noise_std = float(rng.uniform(*spec.noise_std_range))
        return Scenario(
            env_id="MiniTestEnv",
            split=split,
            difficulty=difficulty,
            seed=seed,
            physics_params={"mass:target_box": mass, "friction_slide:box_geom": friction},
            initial_state={"j1": float(rng.uniform(-0.2, 0.2))},
            goal_spec={"target_qpos": 0.4},
            noise_spec={"default_std": noise_std},
        )


class _MiniScorer:
    def __init__(self) -> None:
        self._target = 0.0
        self._best_err = float("inf")

    def reset(self, scenario: Scenario, initial_state: PhysicsState) -> None:
        self._target = float(scenario.goal_spec["target_qpos"])
        self._best_err = abs(float(initial_state.qpos[0]) - self._target)

    def observe_step(
        self,
        step_idx: int,
        state: PhysicsState,
        action: NDArray[np.float64],
        safety_events: list[SafetyViolation],
    ) -> None:
        self._best_err = min(self._best_err, abs(float(state.qpos[0]) - self._target))

    def finalize(self, final_state: PhysicsState, safety_report: SafetyReport) -> ScoreResult:
        err = abs(float(final_state.qpos[0]) - self._target)
        success = err < 0.25
        score = float(max(0.0, 1.0 - err))
        return ScoreResult(
            success=success,
            score=score,
            metrics={"final_error": err, "best_error": self._best_err},
            safety=safety_report,
            failure_mode=None if success else "target_missed",
        )


class _MiniEnv(BaseRobotEnv):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(
            env_id="MiniTestEnv",
            backend=MuJoCoBackend(),
            generator=_MiniGenerator(),
            scorer=_MiniScorer(),
            safety_config=SafetyConfig(max_contact_force=500.0),
            max_steps=15,
            frame_skip=2,
            **kwargs,
        )
        self.observation_space = gym.spaces.Box(low=-10.0, high=10.0, shape=(3,), dtype=np.float64)
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float64)

    def _build_scenario_xml(self, scenario: Scenario) -> str:
        return _MINI_ARM_XML

    def _get_initial_qpos_qvel(
        self,
        scenario: Scenario,
    ) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
        qpos = np.zeros(self.backend.nq, dtype=np.float64)
        qpos[0] = float(scenario.initial_state["j1"])
        qpos[1:4] = [0.3, 0.0, 0.1]
        qpos[4] = 1.0  # identity quat w
        return qpos, np.zeros(self.backend.nv, dtype=np.float64)

    def _action_to_ctrl(self, action: NDArray[np.float64], state: PhysicsState) -> NDArray[np.float64]:
        return np.array([float(action[0]) * 10.0], dtype=np.float64)

    def _get_documented_observation(self, state: PhysicsState) -> NDArray[np.float64]:
        assert self._scenario is not None
        return np.array(
            [state.qpos[0], state.qvel[0], self._scenario.goal_spec["target_qpos"]],
            dtype=np.float64,
        )

    def _compute_step_reward(
        self,
        prev_state: PhysicsState,
        next_state: PhysicsState,
        action: NDArray[np.float64],
    ) -> float:
        assert self._scenario is not None
        target = float(self._scenario.goal_spec["target_qpos"])
        err = abs(float(next_state.qpos[0]) - target)
        return float(-err - 0.01 * float(action[0] ** 2))

    def _check_termination(self, state: PhysicsState) -> tuple[bool, str | None]:
        return False, None


def test_backend_protocol_and_state_isolation() -> None:
    backend = MuJoCoBackend(_MINI_ARM_XML)
    assert isinstance(backend, PhysicsBackend)
    try:
        s1 = backend.reset()
        qpos_mut = s1.qpos
        qpos_mut[0] = 999.0
        s2 = backend.get_state()
        assert s2.qpos[0] != 999.0

        backend.set_body_mass("target_box", 1.25)
        backend.set_geom_friction("box_geom", 0.3, 0.01, 0.001)
        pos, mat = backend.forward_kinematics("ee_site")
        assert pos.shape == (3,) and mat.shape == (3, 3)

        # Renderer check must either succeed with RGB image or raise RendererUnavailableError honestly
        if backend.is_renderer_available():
            img = backend.render_rgb(width=64, height=64)
            assert img.shape == (64, 64, 3) and img.dtype == np.uint8
        else:
            with pytest.raises(RendererUnavailableError):
                backend.render_rgb()
    finally:
        backend.close()


def test_split_separation_and_rng_isolation() -> None:
    gen = _MiniGenerator()
    # Save global RNG states before scenario generation and noise injection
    np_state = np.random.get_state()
    py_state = random.getstate()

    train_s = gen.generate(seed=7, difficulty=3, split=Split.TRAIN)
    ood_s = gen.generate(seed=7, difficulty=3, split=Split.OOD)
    assert train_s.param_hash != ood_s.param_hash
    # OOD mass and friction must lie strictly outside TRAIN bounds
    train_spec = gen.get_spec(Split.TRAIN, 3)
    ood_spec = gen.get_spec(Split.OOD, 3)
    assert ood_spec.mass_scale_range[0] > train_spec.mass_scale_range[1]
    assert ood_spec.friction_range[1] < train_spec.friction_range[0]

    rand = DomainRandomizer()
    rng = rand.make_rng("MiniTestEnv", Split.TRAIN, 3, 7)
    _ = rand.apply_observation_noise(np.zeros(3), {"default_std": 0.05}, rng)

    np_state_after = np.random.get_state()
    assert np.array_equal(np_state[1], np_state_after[1])
    assert random.getstate() == py_state


def test_env_lifecycle_action_modes_and_instance_isolation() -> None:
    env_clip = _MiniEnv(action_mode="clip")
    assert env_clip.lifecycle_state == EnvLifecycleState.UNINITIALIZED
    with pytest.raises(RuntimeError):
        env_clip.step(np.array([0.0]))

    env_clip.reset(seed=1)
    assert env_clip.lifecycle_state == EnvLifecycleState.READY

    # Invalid shape / NaN rejected
    with pytest.raises(ValueError):
        env_clip.step(np.array([0.0, 0.0]))
    with pytest.raises(ValueError):
        env_clip.step(np.array([float("nan")]))

    # Out-of-range action clipped cleanly and torque saturation flagged by SafetyMonitor
    for _ in range(15):
        _, _, term, trunc, info = env_clip.step(np.array([5.0]))
    assert term or trunc
    assert env_clip.lifecycle_state == EnvLifecycleState.DONE
    assert info["safety_report"].torque_saturation_steps == 15

    # Step after done raises
    with pytest.raises(RuntimeError):
        env_clip.step(np.array([0.0]))

    # Idempotent close
    env_clip.close()
    env_clip.close()
    assert env_clip.lifecycle_state == EnvLifecycleState.CLOSED
    with pytest.raises(RuntimeError):
        env_clip.reset()

    # Reject mode refuses out-of-range actions
    env_reject = _MiniEnv(action_mode="reject")
    try:
        env_reject.reset(seed=1)
        with pytest.raises(ValueError):
            env_reject.step(np.array([1.5]))
    finally:
        env_reject.close()

    # Parallel instance isolation
    e1, e2 = _MiniEnv(), _MiniEnv()
    try:
        o1, _ = e1.reset(seed=10)
        o2, _ = e2.reset(seed=20)
        assert not np.allclose(o1, o2)
        e1.step(np.array([0.8]))
        s2_before = e2.last_physics_state
        assert s2_before is not None and s2_before.sim_time == 0.0
    finally:
        e1.close()
        e2.close()


def test_deterministic_replay_across_fresh_processes(tmp_replay_path: Path) -> None:
    actions = [[0.2], [-0.4], [0.9], [0.0], [-0.1], [0.3], [0.5], [-0.8], [0.1], [0.0]]

    def run_subprocess(out_path: Path, hash_seed: str, tz: str, lc: str) -> str:
        script = f"""
import json, numpy as np
from pathlib import Path
from tests.core.test_core_framework import _MiniEnv
env = _MiniEnv(replay_path=Path({str(out_path)!r}))
env.reset(seed=42, options={{"difficulty": 2, "split": "train"}})
actions = {actions!r}
last_info = {{}}
for a in actions:
    _, _, term, trunc, last_info = env.step(np.array(a))
# Step remaining horizon to finalize replay
while not (term or trunc):
    _, _, term, trunc, last_info = env.step(np.array([0.0]))
env.close()
print(last_info["trajectory_sha256"])
"""
        proc_env = os.environ.copy()
        proc_env["PYTHONHASHSEED"] = hash_seed
        proc_env["TZ"] = tz
        proc_env["LC_ALL"] = lc
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(Path(__file__).resolve().parents[2]),
            env=proc_env,
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip().splitlines()[-1]

    p1 = tmp_replay_path.with_name("run1.jsonl")
    p2 = tmp_replay_path.with_name("run2.jsonl")
    h1 = run_subprocess(p1, "1", "UTC", "C")
    h2 = run_subprocess(p2, "99999", "America/New_York", "C")
    assert h1 == h2

    verifier = ReplayVerifier()
    res_exact = verifier.verify_file(lambda d, s: _MiniEnv(), p1, atol=0.0)
    assert res_exact.matched and res_exact.recorded_trajectory_sha256 == h1

    res_tol = verifier.verify_file(lambda d, s: _MiniEnv(), p2, atol=1e-9)
    assert res_tol.matched and res_tol.max_qpos_diff == 0.0

    # Verify JSONL structure
    lines = p1.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["type"] == "header"
    assert json.loads(lines[-1])["type"] == "footer"


def test_evaluator_cis_and_do_nothing_delta() -> None:
    class _ZeroPolicy:
        name = "do_nothing"
        uses_privileged_state = False

        def reset(self, observation_space: Any, action_space: Any, seed: int | None = None) -> None:
            pass

        def act(self, observation: Any) -> NDArray[np.float64]:
            return np.zeros(1, dtype=np.float64)

    class _PushPolicy:
        name = "push_pos"
        uses_privileged_state = False

        def reset(self, observation_space: Any, action_space: Any, seed: int | None = None) -> None:
            pass

        def act(self, observation: Any) -> NDArray[np.float64]:
            return np.array([0.4], dtype=np.float64)

    lo_w, hi_w = wilson_ci(8, 10)
    assert 0.0 <= lo_w < 0.8 < hi_w <= 1.0
    lo_b, hi_b = bootstrap_ci([0.1, 0.2, 0.3, 0.4, 0.5], n_resamples=200, seed=1)
    assert lo_b <= 0.3 <= hi_b

    evaluator = Evaluator(bootstrap_resamples=200, bootstrap_seed=7)
    summaries, records = evaluator.evaluate(
        env_factory=lambda d, s: _MiniEnv(difficulty=d, split=s),
        policies=[_PushPolicy()],
        difficulties=[1],
        splits=[Split.TRAIN],
        seeds=[0, 1, 2],
        do_nothing_policy=_ZeroPolicy(),
    )
    assert len(summaries) == 2
    assert len(records) == 6
    push_sum = next(s for s in summaries if s.policy_name == "push_pos")
    assert push_sum.do_nothing_score is not None
    assert push_sum.delta_over_do_nothing == pytest.approx(
        push_sum.mean_score - push_sum.do_nothing_score
    )
