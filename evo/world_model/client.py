"""The host side of the world model: starts the world-model process (server.py, core
environment) for one episode and gives the skill program its API. Used by both episode runners (practice: practice_episode.py; target: target_episode.py). Imports no simulator.

What crosses to the world model: the model world's file name; the program's own requests (its estimate, its candidates, which are data, never code); the robot's own state (measured joint
positions, commanded joint and gripper targets, the episode's robot time). Nothing else: this
module is never handed the simulator of the episode, its scene or its judge (the runner gives it only robot_state, a function of the robot's controller)."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from pathlib import Path

from evo.sim2sim.boxed import wire
from evo.sim2sim.boxed.frame import Frame

API = ("wm_available", "wm_reset", "wm_simulate", "wm_state", "wm_stats", "wm_note", "wm_actions")
SECRETS = ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY")


def core_python():
    from evo.world_model import core_python as path

    return str(path())


def robot_state_of(robot):
    """The robot's own state, as its controller holds it (X5Robot in the target, X5RobotMJ in practice): measured joint positions (16: each arm's 6 joints and 2 fingers), the commanded
    joint targets and gripper commands, the episode's robot time (actions)."""
    return dict(
        q=[float(v) for v in robot.env.q()],
        q_cmd={a: [float(v) for v in robot.q_cmd[a]] for a in ("left", "right")},
        g_cmd={a: float(robot.g_cmd[a]) for a in ("left", "right")},
        steps=int(robot.env.steps),
    )


class History:
    """The robot's own record of an episode, action by action: the joint targets it executed (14 numbers: what it commanded) and the joint positions it measured after each (16). From it: the
    robot's state at any earlier moment, and the actions it executed between two moments."""

    def __init__(self, q0=None, actions=None, q=None):
        self.q0 = list(q0) if q0 is not None else None
        self.actions = [list(map(float, a)) for a in (actions or [])]
        self.q = [list(map(float, v)) for v in (q or [])]

    def add(self, action, q):
        self.actions.append([float(v) for v in action])
        self.q.append([float(v) for v in q])

    def state_at(self, t_s):
        k = int(round(float(t_s) / 0.04))
        if not 0 <= k <= len(self.actions):
            raise RuntimeError(
                f"at_s: the episode's record goes from 0 to {len(self.actions) * 0.04:.2f} s"
            )
        if k == 0:
            from evo.sim2sim.x5 import spec as S

            q = (
                self.q0
                or [0.0] * 6 + [float(S.GRIP_OPEN)] * 2 + [0.0] * 6 + [float(S.GRIP_OPEN)] * 2
            )
            return dict(
                q=list(q),
                q_cmd={"left": [0.0] * 6, "right": [0.0] * 6},
                g_cmd={"left": 1.0, "right": 1.0},
                steps=0,
            )
        a = self.actions[k - 1]
        return dict(
            q=list(self.q[k - 1]),
            q_cmd={"left": a[0:6], "right": a[7:13]},
            g_cmd={"left": a[6], "right": a[13]},
            steps=k,
        )

    def between(self, since_s=0.0, until_s=None):
        k0 = max(0, int(round(float(since_s) / 0.04)))
        k1 = (
            len(self.actions)
            if until_s is None
            else min(len(self.actions), int(round(float(until_s) / 0.04)))
        )
        return dict(
            since_s=round(k0 * 0.04, 2), until_s=round(k1 * 0.04, 2), actions=self.actions[k0:k1]
        )

    def to_json(self):
        return dict(q0=self.q0, actions=self.actions, q=self.q)


class Tap:
    """The episode's task as the robot sees it, each executed action (and the joints measured after it) kept in a History. Nothing else changes."""

    def __init__(self, env, history):
        object.__setattr__(self, "_env", env)
        object.__setattr__(self, "_h", history)
        if history.q0 is None:
            history.q0 = [float(v) for v in env.q()]

    def step(self, action):
        r = self._env.step(action)
        self._h.add(action, self._env.q())
        return r

    def __getattr__(self, k):
        return getattr(self._env, k)

    def __setattr__(self, k, v):
        setattr(self._env, k, v)


class Disabled:
    """The world model switched off (an evaluation setting): every call raises."""

    MSG = "world model: simulation is disabled in this episode"

    def wm_available(self) -> dict:
        return dict(simulation=False, dynamics_adaptation=False)

    def __getattr__(self, name):
        if name in API:

            def call(*a, **k):
                raise RuntimeError(self.MSG)

            return call
        raise AttributeError(name)

    def close(self) -> dict:
        return dict(disabled=True)


class WMClient:
    def __init__(
        self,
        world,
        robot_state,
        log_path=None,
        budget=None,
        wall_s=120,
        history=None,
        task="sweep_blocks",
    ):
        self.robot_state = robot_state
        self.history = history
        self.budget = dict(budget or {})
        self.windows, self.probes = [], 0
        self.log_path = Path(log_path) if log_path else None
        self.notes, self.calls, self.t_wall = 0, 0, 0.0
        a, b = socket.socketpair()
        env = {k: v for k, v in os.environ.items() if k not in SECRETS}
        env.update(PYTHONNOUSERSITE="1", MUJOCO_GL="egl")
        env.pop("CUDA_VISIBLE_DEVICES", None)  # (MuJoCo renders with EGL on its own device)
        cmd = [
            core_python(),
            "-I",
            "-m",
            "evo.world_model.server",
            "--world",
            str(world),
            "--fd",
            str(b.fileno()),
            "--budget",
            json.dumps(budget or {}),
            "--task",
            str(task),
        ]
        self.err = (
            open(self.log_path.with_suffix(".stderr"), "w") if self.log_path else subprocess.DEVNULL
        )
        try:
            self.p = subprocess.Popen(
                cmd,
                pass_fds=[b.fileno()],
                stdin=subprocess.DEVNULL,
                stdout=self.err,
                stderr=self.err,
                env=env,
                close_fds=True,
            )
        finally:
            b.close()
        self.ch = wire.Channel(a, Frame)
        r = self.ch.recv()
        if "err" in r:
            raise RuntimeError(r["err"]["msg"])
        self.info = r["ok"]

    def _log(self, rec):
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(rec, default=lambda o: f"<{type(o).__name__}>") + "\n")

    def request(self, op, **kw):
        t = time.time()
        self.ch.send(dict(op=op, **kw))
        r = self.ch.recv()
        dt = time.time() - t
        self.t_wall += dt
        self.calls += 1
        if "err" in r:
            self._log(
                dict(op=op, error=r["err"]["msg"], tb=r["err"].get("tb"), wall_s=round(dt, 3))
            )
            raise RuntimeError(r["err"]["msg"])
        return r["ok"], dt

    # ---------------------------------------------------------------- the program's API
    def wm_reset(
        self,
        objects: dict | None = None,
        estimate: dict | None = None,
        absent: str = "keep",
        settle_s: float = 0.0,
        at_s: float | None = None,
    ) -> dict:
        if at_s is not None:
            if self.history is None:
                raise RuntimeError("world model: at_s needs the episode's record (not kept here)")
            rs = dict(self.history.state_at(at_s), past=True)
        else:
            rs = self.robot_state()
        r, dt = self.request(
            "reset", robot=rs, objects=objects, estimate=estimate, absent=absent, settle_s=settle_s
        )
        self._log(
            dict(
                op="reset",
                robot_steps=rs["steps"],
                objects=objects,
                estimate=estimate,
                absent=absent,
                settle_s=settle_s,
                penetration_mm=r.get("penetration_mm"),
                wall_s=round(dt, 3),
                bodies={
                    n: dict(pos=b["pos"], quat=b["quat"])
                    for n, b in (r.get("bodies") or {}).items()
                },
            )
        )
        return r

    def _steps(self):
        try:
            return self.robot_state()["steps"]
        except Exception:
            return None

    def wm_simulate(
        self,
        candidates: list,
        horizon_s: float = 10.0,
        settle_s: float = 0.0,
        record: str = "end",
        frames: tuple | list = (),
        world_check: bool = True,
    ) -> list[dict]:
        rs = dict(steps=self._steps())
        r, dt = self.request(
            "simulate",
            candidates=candidates,
            horizon_s=horizon_s,
            settle_s=settle_s,
            record=record,
            frames=list(frames or ()),
            world_check=world_check,
        )
        self._log(
            dict(
                op="simulate",
                robot_steps=rs["steps"],
                n=len(candidates),
                horizon_s=horizon_s,
                candidates=candidates,
                wall_s=round(dt, 3),
                outcomes=[{k: v for k, v in o.items() if k not in ("frames", "trace")} for o in r],
            )
        )
        return r

    def wm_state(self) -> dict:
        return self.request("state")[0]

    def wm_actions(self, since_s: float = 0.0, until_s: float | None = None) -> dict:
        """The joint-target actions the robot executed in this episode between since_s and until_s (robot time): to replay exactly what it did (["actions", ...] in a candidate)."""
        if self.history is None:
            raise RuntimeError("world model: the episode's record is not kept here")
        r = self.history.between(since_s, until_s)
        if len(self.windows) < 500:
            self.windows.append([r["since_s"], r["until_s"], len(r["actions"])])
        return r

    def wm_available(self) -> dict:
        """-> what this episode's world model allows (never raises): simulation, and whether the model's dynamics may
        change within the episode."""
        return dict(simulation=True, dynamics_adaptation=not bool(self.budget.get("lock_dynamics")))

    def wm_stats(self) -> dict:
        s = self.request("stats")[0]
        s["host_wall_s"] = round(self.t_wall, 3)
        return s

    def wm_note(self, info: object) -> bool:
        """The program's own record of a decision (its scores, its choice, why): kept in the episode's
        planner log, for whoever reads the run. Returns True."""
        self.notes += 1
        if isinstance(info, dict) and (
            info.get("probe")
            or str(info.get("kind", "")).lower() in ("probe", "exploration", "explore")
        ):
            self.probes += 1
        if self.notes <= 2000:
            self._log(dict(op="note", robot_steps=self._steps(), info=info))
        return True

    def close(self) -> dict:
        out = None
        try:
            self.ch.send(dict(op="bye"))
            out = self.ch.recv().get("ok")
        except Exception:
            pass
        try:
            self.p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
        if self.err not in (None, subprocess.DEVNULL):
            self.err.close()
        return dict(
            out or {},
            host_wall_s=round(self.t_wall, 3),
            requests=self.calls,
            notes=self.notes,
            probe_notes=self.probes,
            replay_windows=len(self.windows),
            replay_window_s=round(sum(max(0.0, b - a) for a, b, _ in self.windows), 2),
            windows=self.windows[:50],
        )


def _summary(name, r):
    if name == "wm_simulate" and isinstance(r, list):
        return f"{len(r)} candidates, {sum(1 for o in r if o.get('ok'))} simulated, {sum(o.get('sim_s', 0) for o in r):.1f} s simulated"
    if name == "wm_reset" and isinstance(r, dict):
        pen = r.get("penetration_mm") or {}
        return (
            f"state set ({len(r.get('bodies', {}))} things"
            + (f"; overlapping: {pen}" if pen else "")
            + ")"
        )
    return "ok"


def attach(given, client, trace, robot):
    """The world model's calls, added to the program's robot (program_robot's object), logged in the episode's log as the other calls are."""
    for name in API:
        fn = getattr(client, name)

        def call(*a, _fn=fn, _name=name, **k):
            t = time.time()
            r = _fn(*a, **k)
            if trace is not None and _name not in ("wm_stats", "wm_available"):
                trace.write(
                    f"# t={robot.time_s():5.1f} {_name}(...) -> {_summary(_name, r)} | {time.time() - t:.2f} s computing\n"
                )
            return r

        call.__name__ = name
        setattr(type(given), name, staticmethod(call))
    return given
