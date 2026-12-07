"""Swappable physics backend protocol and primary MuJoCo CPU implementation."""

from __future__ import annotations

import contextlib
from typing import Protocol, runtime_checkable

import mujoco
import numpy as np
from numpy.typing import NDArray

from kinetiforge.core.types import ContactInfo, PhysicsState, compute_state_hash


class RendererUnavailableError(RuntimeError):
    """Raised when offscreen OpenGL rendering is unavailable on the host."""


@runtime_checkable
class PhysicsBackend(Protocol):
    """Abstract interface decoupling environments and scorers from physics engines."""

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

    def reset(
        self,
        qpos: NDArray[np.float64] | None = None,
        qvel: NDArray[np.float64] | None = None,
    ) -> PhysicsState: ...

    def step(self, ctrl: NDArray[np.float64] | None = None, n_substeps: int = 1) -> PhysicsState: ...

    def get_state(self) -> PhysicsState: ...

    def set_state(
        self,
        qpos: NDArray[np.float64],
        qvel: NDArray[np.float64],
        sim_time: float = 0.0,
    ) -> PhysicsState: ...

    def set_body_mass(self, body_name: str, mass: float) -> None: ...

    def set_geom_friction(self, geom_name: str, slide: float, spin: float, roll: float) -> None: ...

    def set_external_wrench(
        self,
        body_name: str,
        force: NDArray[np.float64],
        torque: NDArray[np.float64],
    ) -> None: ...

    def clear_external_wrenches(self) -> None: ...

    def get_joint_limits(self) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]: ...

    def get_joint_qpos_indices(self) -> NDArray[np.int64]: ...

    def get_actuator_limits(self) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]: ...

    def forward_kinematics(self, site_name: str) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

    def is_renderer_available(self) -> bool: ...

    def render_rgb(
        self,
        width: int = 480,
        height: int = 360,
        camera: str | None = None,
    ) -> NDArray[np.uint8]: ...

    def close(self) -> None: ...


class MuJoCoBackend:
    """CPU MuJoCo physics backend with deterministic state extraction and copy isolation."""

    def __init__(self, xml_string: str | None = None) -> None:
        self._model: mujoco.MjModel | None = None
        self._data: mujoco.MjData | None = None
        self._renderer: mujoco.Renderer | None = None
        self._renderer_dims: tuple[int, int] | None = None
        self._body_names: list[str] = []
        self._site_names: list[str] = []
        self._geom_names: list[str] = []
        if xml_string is not None:
            self.load_xml(xml_string)

    @property
    def name(self) -> str:
        return f"mujoco-cpu-{mujoco.__version__}"

    def _require_loaded(self) -> tuple[mujoco.MjModel, mujoco.MjData]:
        if self._model is None or self._data is None:
            raise RuntimeError("PhysicsBackend has no model loaded; call load_xml() first.")
        return self._model, self._data

    @property
    def model(self) -> mujoco.MjModel:
        return self._require_loaded()[0]

    @property
    def data(self) -> mujoco.MjData:
        return self._require_loaded()[1]

    @property
    def dt(self) -> float:
        m, _ = self._require_loaded()
        return float(m.opt.timestep)

    @property
    def nq(self) -> int:
        return int(self.model.nq)

    @property
    def nv(self) -> int:
        return int(self.model.nv)

    @property
    def nu(self) -> int:
        return int(self.model.nu)

    def load_xml(self, xml_string: str) -> None:
        self._close_renderer()
        model = mujoco.MjModel.from_xml_string(xml_string)
        model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        self._model = model
        self._data = data
        self._body_names = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or f"body_{i}"
            for i in range(model.nbody)
        ]
        self._site_names = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, i) or f"site_{i}"
            for i in range(model.nsite)
        ]
        self._geom_names = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or f"geom_{i}"
            for i in range(model.ngeom)
        ]

    def reset(
        self,
        qpos: NDArray[np.float64] | None = None,
        qvel: NDArray[np.float64] | None = None,
    ) -> PhysicsState:
        m, d = self._require_loaded()
        mujoco.mj_resetData(m, d)
        if qpos is not None:
            if qpos.shape != (m.nq,):
                raise ValueError(f"Expected qpos shape {(m.nq,)}, got {qpos.shape}")
            d.qpos[:] = qpos
        if qvel is not None:
            if qvel.shape != (m.nv,):
                raise ValueError(f"Expected qvel shape {(m.nv,)}, got {qvel.shape}")
            d.qvel[:] = qvel
        mujoco.mj_forward(m, d)
        return self.get_state()

    def set_state(
        self,
        qpos: NDArray[np.float64],
        qvel: NDArray[np.float64],
        sim_time: float = 0.0,
    ) -> PhysicsState:
        m, d = self._require_loaded()
        if qpos.shape != (m.nq,):
            raise ValueError(f"Expected qpos shape {(m.nq,)}, got {qpos.shape}")
        if qvel.shape != (m.nv,):
            raise ValueError(f"Expected qvel shape {(m.nv,)}, got {qvel.shape}")
        d.qpos[:] = qpos
        d.qvel[:] = qvel
        d.time = float(sim_time)
        mujoco.mj_forward(m, d)
        return self.get_state()

    def step(self, ctrl: NDArray[np.float64] | None = None, n_substeps: int = 1) -> PhysicsState:
        if n_substeps < 1:
            raise ValueError(f"n_substeps must be >= 1, got {n_substeps}")
        m, d = self._require_loaded()
        if m.nu > 0:
            if ctrl is None:
                d.ctrl[:] = 0.0
            else:
                ctrl_arr = np.asarray(ctrl, dtype=np.float64)
                if ctrl_arr.shape != (m.nu,):
                    raise ValueError(f"Expected ctrl shape {(m.nu,)}, got {ctrl_arr.shape}")
                d.ctrl[:] = ctrl_arr
        for _ in range(n_substeps):
            mujoco.mj_step(m, d)
        # Recompute forward quantities/energies cleanly after final step
        mujoco.mj_forward(m, d)
        return self.get_state()

    def get_state(self) -> PhysicsState:
        m, d = self._require_loaded()
        qpos = np.array(d.qpos, dtype=np.float64, copy=True)
        qvel = np.array(d.qvel, dtype=np.float64, copy=True)
        act = np.array(d.act, dtype=np.float64, copy=True)
        ctrl = np.array(d.ctrl, dtype=np.float64, copy=True)
        joint_torques = np.array(d.qfrc_actuator, dtype=np.float64, copy=True)

        body_xpos = {
            name: np.array(d.xpos[i], dtype=np.float64, copy=True)
            for i, name in enumerate(self._body_names)
        }
        body_xquat = {
            name: np.array(d.xquat[i], dtype=np.float64, copy=True)
            for i, name in enumerate(self._body_names)
        }
        body_cvel = {
            name: np.array(d.cvel[i], dtype=np.float64, copy=True)
            for i, name in enumerate(self._body_names)
        }
        site_xpos = {
            name: np.array(d.site_xpos[i], dtype=np.float64, copy=True)
            for i, name in enumerate(self._site_names)
        }
        site_xmat = {
            name: np.array(d.site_xmat[i], dtype=np.float64, copy=True).reshape(3, 3)
            for i, name in enumerate(self._site_names)
        }

        contacts: list[ContactInfo] = []
        cf = np.zeros(6, dtype=np.float64)
        for i in range(int(d.ncon)):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
            mujoco.mj_contactForce(m, d, i, cf)
            normal_force = float(cf[0])
            tangent_force = float(np.hypot(cf[1], cf[2]))
            contacts.append(
                ContactInfo(
                    geom1=self._geom_names[g1],
                    geom2=self._geom_names[g2],
                    body1=self._body_names[b1],
                    body2=self._body_names[b2],
                    pos=(float(c.pos[0]), float(c.pos[1]), float(c.pos[2])),
                    normal=(float(c.frame[0]), float(c.frame[1]), float(c.frame[2])),
                    normal_force=normal_force,
                    tangent_force=tangent_force,
                    penetration_depth=max(0.0, -float(c.dist)),
                )
            )

        pot_e = float(d.energy[0])
        kin_e = float(d.energy[1])
        sim_time = float(d.time)
        state_hash = compute_state_hash(sim_time, qpos, qvel, act)

        return PhysicsState(
            sim_time=sim_time,
            qpos=qpos,
            qvel=qvel,
            act=act,
            ctrl=ctrl,
            body_xpos=body_xpos,
            body_xquat=body_xquat,
            body_cvel=body_cvel,
            site_xpos=site_xpos,
            site_xmat=site_xmat,
            joint_torques=joint_torques,
            kinetic_energy=kin_e,
            potential_energy=pot_e,
            contacts=tuple(contacts),
            state_hash=state_hash,
        )

    def set_body_mass(self, body_name: str, mass: float) -> None:
        if mass <= 0.0:
            raise ValueError(f"Body mass must be > 0, got {mass}")
        m, d = self._require_loaded()
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            raise KeyError(f"Unknown body '{body_name}'")
        old_mass = float(m.body_mass[bid])
        if old_mass > 0.0:
            scale = mass / old_mass
            m.body_inertia[bid] *= scale
        m.body_mass[bid] = mass
        mujoco.mj_setConst(m, d)

    def set_geom_friction(self, geom_name: str, slide: float, spin: float, roll: float) -> None:
        m, _ = self._require_loaded()
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        if gid < 0:
            raise KeyError(f"Unknown geom '{geom_name}'")
        m.geom_friction[gid, 0] = slide
        m.geom_friction[gid, 1] = spin
        m.geom_friction[gid, 2] = roll

    def set_external_wrench(
        self,
        body_name: str,
        force: NDArray[np.float64],
        torque: NDArray[np.float64],
    ) -> None:
        m, d = self._require_loaded()
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            raise KeyError(f"Unknown body '{body_name}'")
        d.xfrc_applied[bid, :3] = force
        d.xfrc_applied[bid, 3:] = torque

    def clear_external_wrenches(self) -> None:
        _, d = self._require_loaded()
        d.xfrc_applied[:] = 0.0

    def get_joint_limits(self) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
        m, _ = self._require_loaded()
        limited = np.asarray(m.jnt_limited, dtype=bool)
        low = np.asarray(m.jnt_range[:, 0], dtype=np.float64).copy()
        high = np.asarray(m.jnt_range[:, 1], dtype=np.float64).copy()
        return low, high, limited

    def get_joint_qpos_indices(self) -> NDArray[np.int64]:
        m, _ = self._require_loaded()
        return np.asarray(m.jnt_qposadr, dtype=np.int64).copy()

    def get_actuator_limits(self) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
        m, _ = self._require_loaded()
        limited = np.asarray(m.actuator_ctrllimited, dtype=bool)
        low = np.asarray(m.actuator_ctrlrange[:, 0], dtype=np.float64).copy()
        high = np.asarray(m.actuator_ctrlrange[:, 1], dtype=np.float64).copy()
        return low, high, limited

    def forward_kinematics(self, site_name: str) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        m, d = self._require_loaded()
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if sid < 0:
            raise KeyError(f"Unknown site '{site_name}'")
        pos = np.array(d.site_xpos[sid], dtype=np.float64, copy=True)
        mat = np.array(d.site_xmat[sid], dtype=np.float64, copy=True).reshape(3, 3)
        return pos, mat

    def is_renderer_available(self) -> bool:
        m, d = self._require_loaded()
        try:
            r = mujoco.Renderer(m, height=64, width=64)
            r.update_scene(d)
            _ = r.render()
            r.close()
            return True
        except Exception:
            return False

    def render_rgb(
        self,
        width: int = 480,
        height: int = 360,
        camera: str | None = None,
    ) -> NDArray[np.uint8]:
        m, d = self._require_loaded()
        try:
            if self._renderer is None or self._renderer_dims != (width, height):
                self._close_renderer()
                self._renderer = mujoco.Renderer(m, height=height, width=width)
                self._renderer_dims = (width, height)
            if camera is None:
                self._renderer.update_scene(d)
            else:
                self._renderer.update_scene(d, camera=camera)
            img = self._renderer.render()
            return np.asarray(img, dtype=np.uint8).copy()
        except Exception as exc:
            raise RendererUnavailableError(f"MuJoCo offscreen renderer unavailable: {exc}") from exc

    def _close_renderer(self) -> None:
        if self._renderer is not None:
            with contextlib.suppress(Exception):
                self._renderer.close()
            self._renderer = None
            self._renderer_dims = None

    def close(self) -> None:
        self._close_renderer()
        self._model = None
        self._data = None
