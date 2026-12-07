"""BaseRobotEnv: Gymnasium-compatible lifecycle, action safety, and metric separation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from kinetiforge.core.backend import PhysicsBackend
from kinetiforge.core.randomizer import DomainRandomizer
from kinetiforge.core.replay import ReplayHeader, ReplayLogger, ReplayStep, contacts_to_dicts
from kinetiforge.core.safety import SafetyConfig, SafetyMonitor
from kinetiforge.core.scenario import Scenario, ScenarioGenerator
from kinetiforge.core.scorer import Scorer, ScoreResult
from kinetiforge.core.types import Difficulty, PhysicsState, Split


class EnvLifecycleState(StrEnum):
    """Explicit lifecycle state machine preventing invalid step/reset sequences."""

    UNINITIALIZED = "uninitialized"
    READY = "ready"
    DONE = "done"
    CLOSED = "closed"


class BaseRobotEnv(gym.Env, ABC):
    """Shared base class for all KinetiForge physics environments."""

    metadata: dict[str, Any] = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        *,
        env_id: str,
        backend: PhysicsBackend,
        generator: ScenarioGenerator,
        scorer: Scorer,
        randomizer: DomainRandomizer | None = None,
        safety_monitor: SafetyMonitor | None = None,
        safety_config: SafetyConfig | None = None,
        difficulty: Difficulty = 1,
        split: Split = Split.TRAIN,
        max_steps: int = 200,
        frame_skip: int = 5,
        action_mode: Literal["clip", "reject"] = "clip",
        reward_mode: Literal["dense", "sparse"] = "dense",
        render_mode: str | None = None,
        replay_path: Path | None = None,
    ) -> None:
        super().__init__()
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        if frame_skip < 1:
            raise ValueError(f"frame_skip must be >= 1, got {frame_skip}")
        if action_mode not in ("clip", "reject"):
            raise ValueError(f"action_mode must be 'clip' or 'reject', got {action_mode}")
        if reward_mode not in ("dense", "sparse"):
            raise ValueError(f"reward_mode must be 'dense' or 'sparse', got {reward_mode}")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode={render_mode}")

        self.env_id = env_id
        self.backend = backend
        self.generator = generator
        self.scorer = scorer
        self.randomizer = randomizer or DomainRandomizer()
        self.safety_monitor = safety_monitor or SafetyMonitor(safety_config)
        self.safety_config = safety_config or SafetyConfig()
        self.difficulty: Difficulty = difficulty
        self.split: Split = split
        self.max_steps = max_steps
        self.frame_skip = frame_skip
        self.action_mode = action_mode
        self.reward_mode = reward_mode
        self.render_mode = render_mode
        self.replay_path = replay_path

        self._lifecycle = EnvLifecycleState.UNINITIALIZED
        self._scenario: Scenario | None = None
        self._obs_rng: np.random.Generator | None = None
        self._step_count = 0
        self._episode_return = 0.0
        self._last_state: PhysicsState | None = None
        self._replay_logger: ReplayLogger | None = None
        self._episode_seed: int = 0

    @property
    def lifecycle_state(self) -> EnvLifecycleState:
        return self._lifecycle

    @property
    def current_scenario(self) -> Scenario | None:
        return self._scenario

    @property
    def last_physics_state(self) -> PhysicsState | None:
        return self._last_state

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        if self._lifecycle == EnvLifecycleState.CLOSED:
            raise RuntimeError(f"{self.env_id}: cannot reset() after close().")

        super().reset(seed=seed)
        opts = options or {}
        if "difficulty" in opts:
            diff_val = int(opts["difficulty"])
            if diff_val not in (1, 2, 3, 4, 5):
                raise ValueError(f"difficulty must be 1..5, got {diff_val}")
            self.difficulty = diff_val  # type: ignore[assignment]
        if "split" in opts:
            s_val = opts["split"]
            self.split = s_val if isinstance(s_val, Split) else Split(str(s_val))
        if "replay_path" in opts:
            rp = opts["replay_path"]
            self.replay_path = Path(rp) if rp is not None else None

        if seed is not None:
            self._episode_seed = int(seed)
        elif self._scenario is None:
            self._episode_seed = 0
        else:
            self._episode_seed = self._episode_seed + 1

        # Close any prior replay file cleanly
        if self._replay_logger is not None:
            self._replay_logger.close()
            self._replay_logger = None

        scenario = self.generator.generate(
            seed=self._episode_seed,
            difficulty=self.difficulty,
            split=self.split,
        )
        self._scenario = scenario
        self._obs_rng = self.randomizer.make_rng(
            f"{self.env_id}:obs_noise",
            self.split,
            self.difficulty,
            self._episode_seed,
        )

        xml_str = self._build_scenario_xml(scenario)
        self.backend.load_xml(xml_str)
        self.randomizer.apply_to_backend(self.backend, scenario)

        qpos_init, qvel_init = self._get_initial_qpos_qvel(scenario)
        state = self.backend.reset(qpos=qpos_init, qvel=qvel_init)

        self.safety_monitor.reset()
        self.scorer.reset(scenario, state)
        self._step_count = 0
        self._episode_return = 0.0
        self._last_state = state
        self._lifecycle = EnvLifecycleState.READY

        if self.replay_path is not None:
            logger = ReplayLogger()
            header = ReplayHeader.create(
                env_id=self.env_id,
                scenario_hash=scenario.param_hash,
                seed=self._episode_seed,
                difficulty=self.difficulty,
                split=self.split.value,
                backend_name=self.backend.name,
                dt=self.backend.dt,
                frame_skip=self.frame_skip,
            )
            logger.open(self.replay_path, header)
            self._replay_logger = logger

        obs = self._observe_with_noise(state)
        info: dict[str, Any] = {
            "scenario_hash": scenario.param_hash,
            "seed": self._episode_seed,
            "difficulty": self.difficulty,
            "split": self.split.value,
            "state_hash": state.state_hash,
            "episode_return": 0.0,
            "success": False,
        }
        return obs, info

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        if self._lifecycle == EnvLifecycleState.UNINITIALIZED:
            raise RuntimeError(f"{self.env_id}: step() called before reset().")
        if self._lifecycle == EnvLifecycleState.DONE:
            raise RuntimeError(f"{self.env_id}: step() called after episode ended; call reset().")
        if self._lifecycle == EnvLifecycleState.CLOSED:
            raise RuntimeError(f"{self.env_id}: step() called after close().")

        assert self._scenario is not None
        assert self._last_state is not None

        validated_action = self._validate_action(action)
        ctrl = self._action_to_ctrl(validated_action, self._last_state)
        self._apply_step_disturbance(self._step_count, self._scenario)

        prev_state = self._last_state
        next_state = self.backend.step(ctrl, n_substeps=self.frame_skip)
        self.backend.clear_external_wrenches()

        self._step_count += 1
        step_safety = self.safety_monitor.check_step(
            self._step_count,
            next_state,
            self.backend,
            self.safety_config,
        )
        terminated, term_reason = self._check_termination(next_state)
        if term_reason == "fall":
            fall_event = self.safety_monitor.record_fall(
                self._step_count,
                detail="Robot fell beyond stability bounds",
            )
            step_safety.append(fall_event)

        self.scorer.observe_step(self._step_count, next_state, validated_action, step_safety)

        reward = float(self._compute_step_reward(prev_state, next_state, validated_action))
        if not np.isfinite(reward):
            raise RuntimeError(f"Non-finite step reward computed: {reward}")
        self._episode_return += reward
        truncated = (not terminated) and (self._step_count >= self.max_steps)

        if self._replay_logger is not None:
            self._replay_logger.log_step(
                ReplayStep(
                    step_idx=self._step_count,
                    sim_time=next_state.sim_time,
                    action=validated_action.tolist(),
                    qpos=next_state.qpos.tolist(),
                    qvel=next_state.qvel.tolist(),
                    reward=reward,
                    terminated=terminated,
                    truncated=truncated,
                    contacts=contacts_to_dicts(next_state.contacts),
                    safety_violations=[asdict(v) for v in step_safety],
                    state_hash=next_state.state_hash,
                )
            )

        self._last_state = next_state
        obs = self._observe_with_noise(next_state)

        info: dict[str, Any] = {
            "step": self._step_count,
            "sim_time": next_state.sim_time,
            "state_hash": next_state.state_hash,
            "episode_return": self._episode_return,
            "safety_violations_step": [asdict(v) for v in step_safety],
            "termination_reason": term_reason,
        }

        if terminated or truncated:
            self._lifecycle = EnvLifecycleState.DONE
            safety_report = self.safety_monitor.build_report()
            score_result: ScoreResult = self.scorer.finalize(next_state, safety_report)
            info["success"] = bool(score_result.success)
            info["score"] = float(score_result.score)
            info["score_result"] = score_result
            info["safety_report"] = safety_report
            if self._replay_logger is not None:
                info["trajectory_sha256"] = self._replay_logger.close()
                self._replay_logger = None
        else:
            info["success"] = False

        return obs, reward, terminated, truncated, info

    def _validate_action(self, action: Any) -> NDArray[np.float64]:
        if isinstance(action, (list, tuple)) and any(isinstance(v, bool) for v in action):
            raise ValueError("Action cannot contain boolean elements")
        raw = np.asarray(action)
        if np.issubdtype(raw.dtype, np.bool_):
            raise ValueError("Action cannot have boolean dtype")
        if raw.dtype == object and any(isinstance(v, bool) for v in raw.ravel()):
            raise ValueError("Action cannot contain boolean elements")
        try:
            arr = np.asarray(action, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Action could not be converted to float64: {exc}") from exc
        expected_shape = self.action_space.shape
        if expected_shape is None or arr.shape != expected_shape:
            raise ValueError(f"Expected action shape {expected_shape}, got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Action contains NaN or Inf values")

        low = np.asarray(self.action_space.low, dtype=np.float64)  # type: ignore[attr-defined]
        high = np.asarray(self.action_space.high, dtype=np.float64)  # type: ignore[attr-defined]
        if np.any(arr < low) or np.any(arr > high):
            if self.action_mode == "reject":
                raise ValueError(f"Action {arr} outside bounds [{low}, {high}]")
            arr = np.clip(arr, low, high)
        return arr

    def _observe_with_noise(self, state: PhysicsState) -> Any:
        assert self._scenario is not None
        assert self._obs_rng is not None
        clean_obs = self._get_documented_observation(state)
        return self.randomizer.apply_observation_noise(
            clean_obs,
            self._scenario.noise_spec,
            self._obs_rng,
        )

    def render(self) -> NDArray[np.uint8] | None:
        if self._lifecycle in (EnvLifecycleState.UNINITIALIZED, EnvLifecycleState.CLOSED):
            return None
        return self.backend.render_rgb()

    def close(self) -> None:
        if self._lifecycle == EnvLifecycleState.CLOSED:
            return
        if self._replay_logger is not None:
            self._replay_logger.close()
            self._replay_logger = None
        self.backend.close()
        self._lifecycle = EnvLifecycleState.CLOSED

    # --- Subclass implementation hooks ---

    @abstractmethod
    def _build_scenario_xml(self, scenario: Scenario) -> str:
        """Build MuJoCo MJCF XML string for the generated Scenario."""

    def _get_initial_qpos_qvel(
        self,
        scenario: Scenario,
    ) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
        """Optional initial qpos/qvel override derived from scenario.initial_state."""
        return None, None

    def _apply_step_disturbance(self, step_idx: int, scenario: Scenario) -> None:
        """Optional external wrench disturbances (e.g., wind gusts)."""

    @abstractmethod
    def _action_to_ctrl(self, action: NDArray[np.float64], state: PhysicsState) -> NDArray[np.float64]:
        """Map normalized action to simulator actuator control vector."""

    @abstractmethod
    def _get_documented_observation(self, state: PhysicsState) -> Any:
        """Return strictly documented observation (never privileged hidden state)."""

    @abstractmethod
    def _compute_step_reward(
        self,
        prev_state: PhysicsState,
        next_state: PhysicsState,
        action: NDArray[np.float64],
    ) -> float:
        """Compute bounded finite per-step reward (dense or sparse)."""

    @abstractmethod
    def _check_termination(self, state: PhysicsState) -> tuple[bool, str | None]:
        """Return (terminated, optional_reason) from physics state."""
