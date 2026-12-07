"""Render short headless GIF demonstrations for all 4 KinetiForge environments."""

from __future__ import annotations

import json
from pathlib import Path

import imageio.v2 as imageio

from kinetiforge.core.backend import RendererUnavailableError
from kinetiforge.core.types import Split
from kinetiforge.envs import ENV_REGISTRY
from kinetiforge.policies.arm_expert import ArmPickPlaceExpert
from kinetiforge.policies.peg_expert import PegInsertExpert
from kinetiforge.policies.quad_pid import QuadPIDPolicy
from kinetiforge.policies.walker_expert import WalkerGaitExpert


def render_all_demos(out_dir: Path, max_frames: int = 80) -> dict[str, str]:
    """Render GIF demos using expert policies, marking NOT RUN honestly if GL is unavailable."""
    out_dir.mkdir(parents=True, exist_ok=True)
    experts = {
        "ArmPickPlaceEnv": ArmPickPlaceExpert(),
        "PegInsertEnv": PegInsertExpert(),
        "WalkerEnv": WalkerGaitExpert(),
        "QuadHoverEnv": QuadPIDPolicy(),
    }
    status: dict[str, str] = {}
    for env_name, cls in ENV_REGISTRY.items():
        env = cls(difficulty=2, split=Split.TEST, render_mode="rgb_array")
        policy = experts[env_name]
        try:
            obs, _ = env.reset(seed=0)
            policy.reset(env.observation_space, env.action_space, seed=0)
            if not env.backend.is_renderer_available():
                status[env_name] = "NOT RUN: MuJoCo offscreen renderer unavailable on host"
                continue
            frames = []
            for step_i in range(max_frames * 2):
                if step_i % 2 == 0:
                    frame = env.render()
                    if frame is not None:
                        frames.append(frame)
                obs, _, term, trunc, _ = env.step(policy.act(obs))
                if term or trunc or len(frames) >= max_frames:
                    break
            gif_path = out_dir / f"{env_name}.gif"
            imageio.mimsave(gif_path, frames, fps=15, loop=0)
            status[env_name] = f"SAVED: {gif_path} ({len(frames)} frames)"
        except RendererUnavailableError as exc:
            status[env_name] = f"NOT RUN: {exc}"
        finally:
            env.close()
    (out_dir / "render_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status


if __name__ == "__main__":
    print(json.dumps(render_all_demos(Path("docs/assets")), indent=2))
