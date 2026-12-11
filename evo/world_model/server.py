"""The WORLD-MODEL process: the agent's own practice world (a world file, in its sandbox) as a predictive simulator, for a skill program during an episode (practice or target). It runs in the
core environment (MuJoCo), in a process of its own, and knows nothing but what its host sends it:

  - the model world's FILE (the agent's: its scene(), optional model(), optional success());
  - the program's requests: its own estimate of the scene, its candidate action chunks;
  - the robot's OWN state: measured joint positions, the commanded joint and gripper targets, the episode's robot time (the same things the robot's controller holds in every episode).

It is never given the target's (or the practice world's) true state, its scene file, its physics, its judge or its records. Requests (client.py is the host side):

  reset     the model's state: the world's things as its scene() (seed 0) builds them, or as its model(estimate, scene, rng) builds them from the program's estimate; bodies placed as
            the program says; the arms and grippers as the robot is now
  simulate  candidates (lists of robot commands) from that SAME state, each in its own copy
  state     the reset state;  stats  the accounting
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
import traceback
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from evo.sim2sim import mj  # noqa: E402
from evo.sim2sim.boxed import wire  # noqa: E402
from evo.sim2sim.boxed.frame import Frame  # noqa: E402
from evo.sim2sim.sweep_blocks import program_api as PA  # noqa: E402
from evo.sim2sim.x5 import spec as S  # noqa: E402
from evo.world_model.world_box import World, WorldFailure  # noqa: E402

TABLE_Z = PA.TABLE_Z
STEP_LIMIT = mj.STEP_LIMIT
MAX_THING_SPEED = (
    5.0  # m/s: faster than anything on the table moves (the arms: at most about 1 m/s)
)
MAX_OVERLAP_MM = 5.0  # a reset state whose things overlap more than this is not a physical state
COMMANDS = ("move", "turn", "home", "set_gripper", "wait", "actions")
BASE_SCENE = dict(mjcf="", table=dict(mj.TABLE_DEFAULT, size_mm=[1400, 1100]))
DEFAULT_BUDGET = dict(
    threads=6,  # candidates simulated at the same time (MuJoCo steps without the GIL)
    rollouts=4000,  # candidates simulated in one episode
    sim_s=4000.0,  # simulated robot seconds in one episode (rollouts and settling)
    wall_s=1500.0,  # wall-clock seconds spent in the world model in one episode
    per_call=64,  # candidates in one simulate request
    commands=200,  # commands in one candidate
    horizon_s=None,  # longest horizon of one candidate (None: the task's episode length)
)


class WMError(Exception):
    """A request the world model refuses or cannot carry out: said to the program as an error."""


class Budget(WMError):
    """The episode's world-model budget is spent."""


def _quat_of(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


def _rz(deg):
    a = math.radians(float(deg))
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _grip_goal(q_cmd, g_cmd):
    goal = np.zeros(16)
    for i, arm in enumerate(("left", "right")):
        g = (
            float(np.clip(g_cmd[arm], 0, 1)) * (mj.GRIP_SCALE[1] - mj.GRIP_SCALE[0])
            + mj.GRIP_SCALE[0]
        )
        goal[8 * i : 8 * i + 6] = np.asarray(q_cmd[arm], float)
        goal[8 * i + 6] = goal[8 * i + 7] = g
    return goal


def copy_data(m, d):
    """An independent copy of a simulation state (its derived quantities, contacts included, recomputed: a copied MjData's contact list is not valid until then)."""
    d2 = copy.copy(d)
    mujoco.mj_forward(m, d2)
    return d2


def _volume(m, g):
    """A geom's volume (m^3): primitives exactly, meshes from their faces."""
    G, s = mujoco.mjtGeom, m.geom_size[g]
    t = m.geom_type[g]
    if t == G.mjGEOM_BOX:
        return 8 * s[0] * s[1] * s[2]
    if t == G.mjGEOM_SPHERE:
        return 4 / 3 * math.pi * s[0] ** 3
    if t == G.mjGEOM_CAPSULE:
        return math.pi * s[0] ** 2 * 2 * s[1] + 4 / 3 * math.pi * s[0] ** 3
    if t == G.mjGEOM_CYLINDER:
        return math.pi * s[0] ** 2 * 2 * s[1]
    if t == G.mjGEOM_ELLIPSOID:
        return 4 / 3 * math.pi * s[0] * s[1] * s[2]
    if t == G.mjGEOM_MESH:
        k = m.geom_dataid[g]
        V = m.mesh_vert[m.mesh_vertadr[k] : m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        F = m.mesh_face[m.mesh_faceadr[k] : m.mesh_faceadr[k] + m.mesh_facenum[k]]
        return abs(
            float(np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum()) / 6.0
        )
    return 0.0


def dynamics(task):
    """What a world's things are physically, apart from their shapes and places: for each free thing its effective
    density (mass / collision volume), its centre of mass against its shapes' centroid (mm, its frame), its collision
    geoms' friction, condim, solref, solimp and margin, its joints' damping, armature and friction loss; and the table's
    friction. (Two builds that differ only in geometry or poses have the same signature.)"""
    m, d = task.m, task.d
    out = {}
    tg = next((g for g in range(m.ngeom) if m.geom(g).name == "table"), None)
    if tg is not None:
        out["table friction"] = tuple(round(float(v), 4) for v in m.geom_friction[tg])
    for n, th in sorted(task.things.items()):
        if th["qadr"] is None:
            continue
        i = th["id"]
        geoms = [
            g
            for g in range(m.ngeom)
            if task._root(m.geom_bodyid[g]) == i and (m.geom_contype[g] or m.geom_conaffinity[g])
        ]
        bodies = [b for b in range(m.nbody) if task._root(b) == i]
        vol = sum(_volume(m, g) for g in geoms)
        mass = float(sum(m.body_mass[b] for b in bodies))
        if vol > 0:
            c = sum(_volume(m, g) * d.geom_xpos[g] for g in geoms) / vol
            com = sum(m.body_mass[b] * d.xipos[b] for b in bodies) / max(mass, 1e-12)
            off = d.xmat[i].reshape(3, 3).T @ (com - c) * 1000
        else:
            off = np.zeros(3)
        dofs = [j for j in range(m.njnt) if task._root(m.jnt_bodyid[j]) == i]
        out[n] = dict(
            density=round(mass / vol, 1) if vol > 0 else None,
            com_offset_mm=tuple(round(float(v), 1) for v in off),
            friction=tuple(
                sorted({tuple(round(float(v), 4) for v in m.geom_friction[g]) for g in geoms})
            ),
            contact=tuple(
                sorted(
                    {
                        (
                            int(m.geom_condim[g]),
                            tuple(round(float(v), 4) for v in m.geom_solref[g]),
                            tuple(round(float(v), 4) for v in m.geom_solimp[g]),
                            round(float(m.geom_margin[g]), 5),
                            round(float(m.geom_gap[g]), 5),
                            round(float(m.geom_solmix[g]), 4),
                            int(m.geom_priority[g]),
                        )
                        for g in geoms
                    }
                )
            ),
            joints=tuple(
                sorted(
                    {
                        (
                            round(float(m.dof_damping[m.jnt_dofadr[j]]), 5),
                            round(float(m.dof_armature[m.jnt_dofadr[j]]), 5),
                            round(float(m.dof_frictionloss[m.jnt_dofadr[j]]), 5),
                        )
                        for j in dofs
                    }
                )
            ),
            gravcomp=tuple(sorted({round(float(m.body_gravcomp[b]), 4) for b in bodies}))
            if hasattr(m, "body_gravcomp")
            else (),
        )
    return out


def mass_props(task):
    """Each free thing's mass (kg), its rotational inertia's principal values (kg m^2, sorted) and its centre of mass in
    its own frame (mm): what a change of shape alone also changes. (Locked after an episode's first build, with
    lock_dynamics: a later build may move things, not reshape them.)"""
    m, d = task.m, task.d
    out = {}
    for n, th in sorted(task.things.items()):
        if th["qadr"] is None:
            continue
        i = th["id"]
        bodies = [b for b in range(m.nbody) if task._root(b) == i]
        mass = float(sum(m.body_mass[b] for b in bodies))
        R0, p0 = d.xmat[i].reshape(3, 3), d.xpos[i]
        com = sum(m.body_mass[b] * d.xipos[b] for b in bodies) / max(mass, 1e-12)
        I = np.zeros((3, 3))
        for b in bodies:
            Rb = d.ximat[b].reshape(3, 3)
            Ib = Rb @ np.diag(m.body_inertia[b]) @ Rb.T
            r = d.xipos[b] - com
            I += Ib + m.body_mass[b] * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
        geoms = [
            g
            for g in range(m.ngeom)
            if task._root(m.geom_bodyid[g]) == i and (m.geom_contype[g] or m.geom_conaffinity[g])
        ]
        out[n] = dict(
            mass=mass,
            inertia=sorted(float(v) for v in np.linalg.eigvalsh(I)),
            com_mm=[float(v) for v in R0.T @ (com - p0) * 1000],
            collision_geoms=len(geoms),
            collision_volume=sum(_volume(m, g) for g in geoms),
        )
    return out


def mass_differs(a, b):
    out = []
    for n in sorted(set(a) | set(b)):
        x, y = a.get(n), b.get(n)
        if x is None or y is None:
            out.append(f"{n}: present in one build only")
            continue
        if abs(x["mass"] - y["mass"]) > 0.01 * max(y["mass"], 1e-9):
            out.append(f"{n} mass: {y['mass']:.4g} -> {x['mass']:.4g} kg")
        if any(abs(p - q) > 0.02 * max(abs(q), 1e-12) for p, q in zip(x["inertia"], y["inertia"])):
            out.append(
                f"{n} inertia: {[f'{v:.3g}' for v in y['inertia']]} -> {[f'{v:.3g}' for v in x['inertia']]}"
            )
        if max(abs(p - q) for p, q in zip(x["com_mm"], y["com_mm"])) > 1.0:
            out.append(
                f"{n} centre of mass (its frame): {[round(v, 1) for v in y['com_mm']]} -> {[round(v, 1) for v in x['com_mm']]} mm"
            )
        if x["collision_geoms"] != y["collision_geoms"] or abs(
            x["collision_volume"] - y["collision_volume"]
        ) > 0.01 * max(y["collision_volume"], 1e-12):
            out.append(
                f"{n} collision shape: {y['collision_geoms']} geoms, {y['collision_volume'] * 1e6:.1f} cm3 -> {x['collision_geoms']} geoms, {x['collision_volume'] * 1e6:.1f} cm3"
            )
    return out


def differs(a, b):
    """-> what differs between two dynamics signatures (densities within 1 %, centres of mass within 1 mm)."""
    out = []
    for k in sorted(set(a) | set(b)):
        x, y = a.get(k), b.get(k)
        if x is None or y is None:
            out.append(f"{k}: present in one build only")
            continue
        if not isinstance(x, dict):
            if x != y:
                out.append(f"{k}: {y} -> {x}")
            continue
        for f in x:
            u, v = x[f], y.get(f)
            if f == "density":
                if (u is None) != (v is None) or (
                    u and v and abs(u - v) > 0.01 * max(abs(v), 1e-9)
                ):
                    out.append(f"{k} {f}: {v} -> {u}")
            elif f == "com_offset_mm":
                if max(abs(p - q) for p, q in zip(u, v)) > 1.0:
                    out.append(f"{k} centre of mass: {v} -> {u} mm")
            elif u != v:
                out.append(f"{k} {f}: {v} -> {u}")
    return out


def _clean(v):
    """A result as plain data (what crosses back to the program)."""
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, (np.floating, float)):
        return float(v)
    if isinstance(v, (np.integer, int)) and not isinstance(v, bool):
        return int(v)
    if isinstance(v, np.ndarray):
        return _clean(v.tolist())
    return v


class WorldModel:
    def __init__(self, world_path, budget=None):
        self.t_start = time.time()
        self.budget = dict(DEFAULT_BUDGET, **(budget or {}))
        if self.budget.get("horizon_s") is None:
            self.budget["horizon_s"] = STEP_LIMIT * PA.ACTION_S
        self.stats = dict(
            resets=0,
            simulate_calls=0,
            rollouts=0,
            sim_s=0.0,
            wall_s=0.0,
            failed_rollouts=0,
            rebuilds=0,
            refused=0,
            frames=0,
            dynamics_changes=0,
            replays=0,
            refused_dynamics=0,
            changes=[],
            past_resets=0,
        )
        code = Path(world_path).read_text()
        from evo.sim2sim.practice_run import check_world

        bad = check_world(code)
        if bad:
            raise WMError("the model world is not taken: " + "; ".join(bad))
        self.world = World(code)
        sc = self.world.scene(BASE_SCENE, 0)
        if not isinstance(sc, dict) or not isinstance(sc.get("mjcf"), str):
            raise WMError("the model world's scene() did not return a scene with its mjcf")
        self.base = self._task(sc)
        self.base_dynamics = dynamics(self.base)
        self.lock = bool(self.budget.get("lock_dynamics"))
        self.last_dynamics = self.base_dynamics
        self.first_build, self.last_mass = None, mass_props(self.base)
        self.task, self.reset_d, self.robot0 = None, None, None
        self._t_req = time.time()
        import threading

        self.threads = int(self.budget.get("threads", 6))
        self._lock = (
            threading.Lock()
        )  # (the world's sandbox, the renderer, the counters: one at a time)

    # ------------------------------------------------------------------ the model's state
    def _task(self, sc):
        try:
            t = mj.MJTask(
                sc["mjcf"], sc.get("table") if isinstance(sc.get("table"), dict) else None
            )
        except mj.WorldError as e:
            raise WMError(f"the model world does not build: {str(e)[:400]}")
        t.d0 = copy.copy(t.d)  # (after the world's own settling)
        t.things = {}
        for n, i in t.bodies.items():
            if t.m.body_parentid[i] != 0:
                continue
            j = t.m.body_jntadr[i]
            free = t.m.body_jntnum[i] > 0 and t.m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
            t.things[n] = dict(
                id=i,
                qadr=int(t.m.jnt_qposadr[j]) if free else None,
                vadr=int(t.m.jnt_dofadr[j]) if free else None,
            )
        return t

    def _charge(self, sim_s=0.0, rollouts=0):
        B, s = self.budget, self.stats
        if s["rollouts"] + rollouts > B["rollouts"]:
            raise Budget(f"the world model's rollouts for this episode are spent ({B['rollouts']})")
        if s["sim_s"] + sim_s > B["sim_s"] + 1e-9:
            raise Budget(
                f"the world model's simulated time for this episode is spent ({B['sim_s']:g} s)"
            )
        if s["wall_s"] + (time.time() - self._t_req) > B["wall_s"]:
            raise Budget(
                f"the world model's computing time for this episode is spent ({B['wall_s']:g} s)"
            )

    def reset(
        self,
        robot: dict,
        objects: dict | None = None,
        estimate: dict | None = None,
        absent: str = "keep",
        settle_s: float = 0.0,
    ) -> dict:
        if self.world.has_model and estimate is not None:
            try:
                sc = self.world.model(estimate, BASE_SCENE, 0)
            except WorldFailure as e:
                raise WMError(
                    f"the model world's model() failed: {e.kind}: {e.msg[:300]}\n{e.tb[-500:]}"
                )
            if not isinstance(sc, dict) or not isinstance(sc.get("mjcf"), str):
                raise WMError("model() must return the scene dict with its mjcf")
            task = self._task(sc)
            self.stats["rebuilds"] += 1
            dyn, mp = dynamics(task), mass_props(task)
            if self.lock:
                diff = differs(dyn, self.base_dynamics)
                if diff:
                    self.stats["refused_dynamics"] += 1
                    raise WMError(
                        "in this episode the world model's dynamics are fixed: model() may build the things' "
                        "shapes and places from your estimate, not other physical properties ("
                        + "; ".join(diff[:4])
                        + ")"
                    )
                if self.first_build is not None:
                    diff = mass_differs(mp, self.first_build)
                    if diff:
                        self.stats["refused_dynamics"] += 1
                        raise WMError(
                            "in this episode the world model's dynamics are fixed: after the episode's first build "
                            "the things may be moved (objects=), not reshaped, which would change their mass, "
                            "inertia or contacts (" + "; ".join(diff[:4]) + ")"
                        )
            changed = (
                differs(dyn, self.last_dynamics) + mass_differs(mp, self.last_mass)
                if self.last_mass is not None
                else differs(dyn, self.last_dynamics)
            )
            if changed:
                self.stats["dynamics_changes"] += 1
                if len(self.stats["changes"]) < 50:
                    self.stats["changes"].append(
                        dict(
                            at_robot_s=round(int(robot.get("steps", 0)) * PA.ACTION_S, 2),
                            what=changed[:8],
                        )
                    )
            if self.first_build is None:
                self.first_build = mp
            self.last_dynamics, self.last_mass = dyn, mp
        elif estimate is not None:
            raise WMError(
                "estimate= needs a model(estimate, scene, rng) in the model world; give objects= instead"
            )
        else:
            task = copy.copy(self.base)
            task.d = copy_data(task.m, self.base.d0)
        m, d = task.m, task.d
        q = np.asarray(robot["q"], float).reshape(16)
        d.qpos[task.qadr] = q
        d.qvel[:] = 0.0
        d.ctrl[task.act] = _grip_goal(robot["q_cmd"], robot["g_cmd"])
        given = dict(objects or {})
        if not all(isinstance(k, str) for k in given):
            raise WMError("objects: {body name: {pos: [x, y, z] mm, yaw_deg | quat | rot}}")
        for n in given:
            if n not in task.things:
                raise WMError(
                    f"objects: the model world has no body {n!r} (its things: {sorted(task.things)})"
                )
            if task.things[n]["qadr"] is None:
                raise WMError(f"objects: {n!r} has no free joint: it cannot be placed")
        if absent not in ("keep", "park"):
            raise WMError('absent must be "keep" or "park"')
        k_park = 0
        for n, th in task.things.items():
            a = th["qadr"]
            if a is None:
                continue
            if n in given:
                o = given[n]
                if not isinstance(o, dict) or "pos" not in o:
                    raise WMError(f"objects[{n!r}] needs pos: [x, y, z] (mm, table frame)")
                p = np.asarray(o["pos"], float).reshape(3)
                if not np.all(np.isfinite(p)):
                    raise WMError(f"objects[{n!r}]: pos must be finite")
                if "quat" in o:
                    qt = np.asarray(o["quat"], float).reshape(4)
                    qt = qt / max(np.linalg.norm(qt), 1e-12)
                elif "rot" in o:
                    qt = _quat_of(np.asarray(o["rot"], float).reshape(3, 3))
                elif "yaw_deg" in o:
                    qt = _quat_of(_rz(o["yaw_deg"]))
                else:
                    qt = d.qpos[a + 3 : a + 7].copy()
                d.qpos[a : a + 3] = [p[0] / 1000.0, p[1] / 1000.0, p[2] / 1000.0 + TABLE_Z]
                d.qpos[a + 3 : a + 7] = qt
            elif absent == "park":  # (on the floor, far from the table)
                d.qpos[a : a + 3] = [4.0 + 0.5 * k_park, 4.0, 0.2]
                k_park += 1
            d.qvel[th["vadr"] : th["vadr"] + 6] = 0.0
        mujoco.mj_forward(m, d)
        n_settle = int(round(float(settle_s) / S.DT))
        if n_settle > 0:
            self._charge(sim_s=n_settle * S.DT)
            for _ in range(n_settle):
                mujoco.mj_step(m, d, task.sub)
            self.stats["sim_s"] += n_settle * S.DT
        task.steps = int(robot.get("steps", 0))
        task.done, task.success = task.steps >= STEP_LIMIT, False
        if robot.get("past"):
            self.stats["past_resets"] += 1
        task.start = {n: task.pose(n) for n in task.bodies}
        self.task, self.reset_d = task, copy_data(m, d)
        self._root = np.array([task._root(b) for b in range(m.nbody)])
        self._fingers = [(m.body(f"{s}_link7").id, m.body(f"{s}_link8").id) for s in ("L", "R")]
        self.robot0 = dict(
            q_cmd={a: list(map(float, robot["q_cmd"][a])) for a in ("left", "right")},
            g_cmd={a: float(robot["g_cmd"][a]) for a in ("left", "right")},
        )
        self.stats["resets"] += 1
        st = self.state()
        self.physical = st["physical"]
        return st

    def _bodies(self, task, full=True):
        out = {}
        for n, th in task.things.items():
            p, R = task.pose(n)
            b = dict(
                pos=[round(float(v) * 1000, 2) for v in (p - [0, 0, TABLE_Z])],
                quat=[round(float(v), 6) for v in _quat_of(R)],
            )
            if full:
                b.update(
                    rot=[[round(float(v), 6) for v in r] for r in R],
                    touching=task.touching(n),
                    held=task.held(n),
                    speed_mm_s=round(task.speed(n), 2),
                )
            out[n] = b
        return out

    def _penetrations(self, task, tol=0.002):
        bad = {}
        for i in range(task.d.ncon):
            c = task.d.contact[i]
            if c.dist < -tol:
                names = []
                for g in (c.geom1, c.geom2):
                    b = task._root(task.m.geom_bodyid[g])
                    names.append(task.m.body(b).name or task.m.geom(g).name or "world")
                k = " / ".join(sorted(names))
                bad[k] = max(bad.get(k, 0.0), round(-float(c.dist) * 1000, 1))
        return bad

    def state(self) -> dict:
        if self.task is None:
            raise WMError("no state yet: call wm_reset first")
        t = copy.copy(self.task)
        t.d = copy_data(t.m, self.reset_d)
        pen = self._penetrations(t)
        return dict(
            bodies=self._bodies(t),
            penetration_mm=pen,
            physical=not any(v > MAX_OVERLAP_MM for v in pen.values()),
            things=sorted(self.task.things),
            robot_time_s=round(t.steps * PA.ACTION_S, 2),
        )

    # ------------------------------------------------------------------ rollouts
    def _parse(self, c):
        if isinstance(c, dict):
            name, a, k = c.get("name"), list(c.get("args") or []), dict(c.get("kwargs") or {})
        elif isinstance(c, (list, tuple)) and c:
            name, a, k = c[0], list(c[1:]), {}
            if a and isinstance(a[-1], dict) and name == "move":
                k = a.pop()
        else:
            raise WMError(
                f"a command must be [name, *args] or {{name, args, kwargs}}: {str(c)[:80]}"
            )
        if name not in COMMANDS:
            raise WMError(
                f"{name!r} cannot be simulated (a candidate's commands are {', '.join(COMMANDS)})"
            )
        if (
            name == "actions"
            # (["actions", [[14 numbers], ...]]: joint targets, one per 40 ms action, replayed exactly)
        ):
            try:
                acts = np.asarray(a[0] if a else k.get("actions"), float)
            except (TypeError, ValueError):
                raise WMError("actions: a list of actions, each 14 numbers")
            if acts.ndim != 2 or acts.shape[1] != 14 or not np.all(np.isfinite(acts)):
                raise WMError(
                    "actions: a list of actions, each 14 numbers (left arm 6 joints, left gripper 0..1, right arm 6, right gripper 0..1)"
                )
            return name, [acts], {}
        return name, a, k

    def simulate(
        self,
        candidates: list,
        horizon_s: float = 10.0,
        settle_s: float = 0.0,
        record: str = "end",
        frames: tuple | list = (),
        world_check: bool = True,
    ) -> list[dict]:
        if self.task is None:
            raise WMError("no state to simulate from: call wm_reset first")
        B = self.budget
        if not isinstance(candidates, (list, tuple)) or not candidates:
            raise WMError("candidates: a non-empty list of command lists")
        if len(candidates) > B["per_call"]:
            raise WMError(f"at most {B['per_call']} candidates a call")
        if not 0 < float(horizon_s) <= B["horizon_s"]:
            raise WMError(f"horizon_s must be in (0, {B['horizon_s']:g}]")
        if record not in ("end", "each"):
            raise WMError('record must be "end" or "each"')
        frames = list(frames or ())
        for c in frames:
            if c not in PA.CAMERAS:
                raise WMError(f"frames: cameras are {list(PA.CAMERAS)}")
        parsed = []
        for c in candidates:
            if not isinstance(c, (list, tuple)):
                raise WMError("a candidate is a list of commands")
            if len(c) > B["commands"]:
                raise WMError(f"at most {B['commands']} commands a candidate")
            parsed.append([self._parse(x) for x in c])
        # (charged before it runs: every candidate its full horizon and settling, whatever it uses)
        per = min(float(horizon_s), (STEP_LIMIT - self.task.steps) * PA.ACTION_S) + min(
            float(settle_s), 10.0
        )
        self._charge(rollouts=len(parsed), sim_s=len(parsed) * max(per, 0.0))
        self.stats["simulate_calls"] += 1
        self.stats["replays"] += sum(1 for p in parsed if any(n == "actions" for n, _, _ in p))
        args = (float(horizon_s), float(settle_s), record, frames, world_check)
        if self.threads <= 1 or len(parsed) == 1:
            return [self._one(p, *args) for p in parsed]
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=min(self.threads, len(parsed))) as ex:
            return list(ex.map(lambda p: self._one(p, *args), parsed))

    def _one(self, cmds, horizon_s, settle_s, record, frames, world_check):
        t0 = time.time()
        clone = copy.copy(self.task)
        clone.d = copy_data(clone.m, self.reset_d)
        steps0 = clone.steps
        limit = min(STEP_LIMIT, steps0 + int(round(horizon_s / PA.ACTION_S)))
        gripped, squeeze, bad = {}, {n: 0 for n in clone.things}, []
        lin = [
            th["vadr"] + i
            for th in clone.things.values()
            if th["vadr"] is not None
            for i in range(3)
        ]

        def watch():
            d = clone.d
            if not (np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))):
                bad.append("the simulation diverged (non-finite state)")
                raise _Unstable()
            if float(np.abs(d.qvel).max()) > 200.0:
                bad.append("the simulation became unstable (a speed above 200 rad/s or m/s)")
                raise _Unstable()
            if lin:
                v = float(np.linalg.norm(d.qvel[lin].reshape(-1, 3), axis=1).max())
                if v > MAX_THING_SPEED:
                    bad.append(f"the simulation became unstable (a thing moved at {v:.1f} m/s)")
                    raise _Unstable()
            # (a thing can be gripped only if both fingers of one hand touch it: found from the contact list at once; the full test, held(), only for those)
            near = set()
            if d.ncon:
                b1 = self.task.m.geom_bodyid[d.contact.geom1[: d.ncon]]
                b2 = self.task.m.geom_bodyid[d.contact.geom2[: d.ncon]]
                for fa, fb in self._fingers:
                    ra = set(self._root[b2[b1 == fa]]) | set(self._root[b1[b2 == fa]])
                    rb = set(self._root[b2[b1 == fb]]) | set(self._root[b1[b2 == fb]])
                    near |= ra & rb
            for n, th in clone.things.items():
                h = clone.held(n) if th["id"] in near else None
                squeeze[n] = squeeze[n] + 1 if h else 0
                if squeeze[n] >= 3 and n not in gripped:
                    gripped[n] = dict(arm=h, at_s=round((clone.steps - steps0) * PA.ACTION_S, 2))

        robot = mj.X5RobotMJ(clone, segmenter=None, on_step=watch)
        robot.q_cmd = {a: np.asarray(v, float).copy() for a, v in self.robot0["q_cmd"].items()}
        robot.g_cmd = dict(self.robot0["g_cmd"])
        robot.rng = np.random.default_rng(0)  # (the same joint seeds for every candidate)
        robot.env_limit = lambda: limit
        results, trace, ended, error = [], [], "end", None
        for name, a, k in cmds:
            try:
                if name == "actions":
                    for act in a[0]:
                        robot.q_cmd = {"left": act[0:6].copy(), "right": act[7:13].copy()}
                        robot.g_cmd = {"left": float(act[6]), "right": float(act[13])}
                        robot._act()
                    r = dict(done=True, moved=True, why="", actions=int(len(a[0])))
                else:
                    r = getattr(robot, name)(*a, **k)
                results.append(_clean(r))
            except PA.TimeUp:
                ended = "horizon" if limit < STEP_LIMIT else "episode time"
                break
            except _Unstable:
                ended = "unstable"
                break
            except (TypeError, ValueError, KeyError) as e:
                ended, error = "error", f"{name}: {type(e).__name__}: {str(e)[:200]}"
                break
            if record == "each":
                trace.append({n: b["pos"] for n, b in self._bodies(clone, full=False).items()})
        if ended == "end" and settle_s > 0:
            try:
                robot.wait(min(settle_s, 10.0))
            except PA.TimeUp:
                pass
            except _Unstable:
                ended = "unstable"
        sim_s = (clone.steps - steps0) * PA.ACTION_S
        with self._lock:
            self.stats["sim_s"] += sim_s
            self.stats["rollouts"] += 1
        if not self.physical:
            bad.append(
                f"the reset state is not physical (things overlap by more than {MAX_OVERLAP_MM:g} mm)"
            )
        ok = ended in ("end", "horizon", "episode time") and not bad
        out = dict(
            ok=bool(ok),
            ended=ended,
            error=error or ("; ".join(bad) if bad else None),
            results=results,
            sim_s=round(sim_s, 3),
            refused=sum(1 for r in results if isinstance(r, dict) and r.get("moved") is False),
        )
        if not ok:
            with self._lock:
                self.stats["failed_rollouts"] += 1
        out["bodies"] = self._bodies(clone)
        out["gripped"] = gripped
        out["arms"] = {
            arm: dict(
                tcp_mm=[round(float(v) * 1000, 1) for v in robot._tool(arm)[0]],
                approach_dir=[round(float(v), 4) for v in robot._tool(arm)[1][:, 0]],
                closing_dir=[round(float(v), 4) for v in robot._tool(arm)[1][:, 1]],
                opening_mm=round(robot._opening(arm) * 1000, 1),
            )
            for arm in ("left", "right")
        }
        if record == "each":
            out["trace"] = trace
        out["world_success"] = None
        if ok and world_check and self.world.has_success:
            try:
                with self._lock:
                    yes, chk = self.world.success(mj.State(clone))
                out["world_success"] = _clean(chk if isinstance(chk, dict) else dict(ok=bool(yes)))
            except WorldFailure as e:
                out["world_success"] = dict(
                    ok=False, error=f"the model world's success() failed: {e.kind}: {e.msg[:200]}"
                )
        if frames and ok:
            with self._lock:
                out["frames"] = {c: clone.frame(c, t=clone.steps * PA.ACTION_S) for c in frames}
                self.stats["frames"] += len(frames)
        out["wall_s"] = round(time.time() - t0, 3)
        return out


class _Unstable(Exception):
    pass


def serve(ch: wire.Channel, wm: WorldModel) -> None:
    while True:
        try:
            m = ch.recv()
        except wire.Closed:
            return
        op = m.get("op") if isinstance(m, dict) else None
        wm._t_req = time.time()
        try:
            if op == "reset":
                r = wm.reset(
                    m["robot"],
                    m.get("objects"),
                    m.get("estimate"),
                    m.get("absent", "keep"),
                    float(m.get("settle_s", 0.0)),
                )
            elif op == "simulate":
                r = wm.simulate(
                    m["candidates"],
                    float(m.get("horizon_s", 10.0)),
                    float(m.get("settle_s", 0.0)),
                    m.get("record", "end"),
                    m.get("frames") or (),
                    bool(m.get("world_check", True)),
                )
            elif op == "state":
                r = wm.state()
            elif op == "stats":
                r = dict(wm.stats, budget=wm.budget)
            elif op == "bye":
                ch.send({"ok": dict(wm.stats)})
                return
            else:
                raise WMError(f"unknown request {op!r}")
            reply = {"ok": r}
        except WMError as e:
            wm.stats["refused"] += 1
            reply = {"err": {"type": "RuntimeError", "msg": f"world model: {e}"}}
        except Exception as e:
            reply = {
                "err": {
                    "type": "RuntimeError",
                    "msg": f"world model failure: {type(e).__name__}: {str(e)[:300]}",
                    "tb": traceback.format_exc()[-1500:],
                }
            }
        finally:
            wm.stats["wall_s"] = round(wm.stats["wall_s"] + time.time() - wm._t_req, 4)
        try:
            ch.send(reply)
        except wire.Closed:
            return


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", required=True)
    ap.add_argument("--fd", type=int, required=True)
    ap.add_argument("--budget", default="{}")
    ap.add_argument("--task", default="sweep_blocks")
    a = ap.parse_args()
    from evo.world_model import tasks

    tasks.apply_hooks(a.task)  # (push_object: outline geoms, 100 s)
    global STEP_LIMIT
    STEP_LIMIT = mj.STEP_LIMIT
    import socket

    ch = wire.Channel(socket.socket(fileno=a.fd), Frame)
    try:
        wm = WorldModel(a.world, json.loads(a.budget))
        ch.send(
            {
                "ok": dict(
                    things=sorted(wm.base.things),
                    has_model=wm.world.has_model,
                    has_success=wm.world.has_success,
                )
            }
        )
    except Exception as e:
        ch.send({"err": {"type": "RuntimeError", "msg": f"world model: {e}"}})
        return
    try:
        serve(ch, wm)
    finally:
        wm.world.close()


if __name__ == "__main__":
    main()
