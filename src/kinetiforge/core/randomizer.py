"""Domain randomization utilities for physics parameters and observation noise."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from kinetiforge.core.backend import PhysicsBackend
from kinetiforge.core.scenario import Scenario, make_isolated_rng
from kinetiforge.core.types import Difficulty, Split


class DomainRandomizer:
    """Applies deterministic scenario parameters to a PhysicsBackend and adds sensor noise."""

    def make_rng(
        self,
        env_id: str,
        split: Split,
        difficulty: Difficulty,
        seed: int,
    ) -> np.random.Generator:
        """Create an isolated PCG64 generator without mutating global RNG state."""
        return make_isolated_rng(env_id, split, difficulty, seed)

    def apply_to_backend(self, backend: PhysicsBackend, scenario: Scenario) -> None:
        """Apply mass and friction overrides from scenario.physics_params to loaded backend."""
        params = scenario.physics_params
        for key, value in params.items():
            if key.startswith("mass:"):
                body_name = key.split(":", 1)[1]
                backend.set_body_mass(body_name, float(value))
            elif key.startswith("friction_slide:"):
                geom_name = key.split(":", 1)[1]
                spin = float(params.get(f"friction_spin:{geom_name}", 0.005))
                roll = float(params.get(f"friction_roll:{geom_name}", 0.0001))
                backend.set_geom_friction(geom_name, float(value), spin, roll)

    def apply_observation_noise(
        self,
        obs: NDArray[np.float64] | dict[str, NDArray[np.float64]],
        noise_spec: Mapping[str, float],
        rng: np.random.Generator,
    ) -> NDArray[np.float64] | dict[str, NDArray[np.float64]]:
        """Add zero-mean Gaussian sensor noise according to noise_spec without mutating input."""
        default_std = float(noise_spec.get("default_std", 0.0))
        if isinstance(obs, dict):
            noisy: dict[str, NDArray[np.float64]] = {}
            for key, arr in obs.items():
                std = float(noise_spec.get(key, default_std))
                arr_copy = np.array(arr, dtype=np.float64, copy=True)
                if std > 0.0:
                    arr_copy = arr_copy + rng.normal(0.0, std, size=arr_copy.shape)
                noisy[key] = arr_copy
            return noisy

        arr_copy = np.array(obs, dtype=np.float64, copy=True)
        if default_std > 0.0:
            arr_copy = arr_copy + rng.normal(0.0, default_std, size=arr_copy.shape)
        return arr_copy
