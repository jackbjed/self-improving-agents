"""The world-model API of a program's robot, answered by the ORACLE for simulation (target process, ManiSkill
environment). The program's calls and results keep their form (evo.world_model.docs.DOC); what differs:

  wm_reset      done by the program's OWN world model (MuJoCo, evo.world_model.client.WMClient: its estimate, its
                model(), the dynamics lock, wm_state) AND noted for the oracle: the TRUE state at that moment (or at
                at_s), and the program's estimate of the object (the free body of its model nearest the true object)
  wm_simulate   each candidate run by the oracle (server.py) from that TRUE state with the target's own
                geometry and dynamics; the object's predicted pose is returned in the PROGRAM'S OWN estimate frame
                (E1 = T1 T0^-1 E: the true motion applied to the program's estimate, so that the true pose itself is
                not handed over); arms, contacts and grips from the oracle; the program's other bodies as it set them;
                world_success from the program's own world at the predicted poses (a private MuJoCo copy)
  budgets       rollouts and simulated seconds charged exactly as the MuJoCo world model charges them (the same
                rules and numbers); the oracle's computing time is NOT charged (recorded separately: it runs at
                another speed than MuJoCo, and the program's choices must not depend on that)

Shadow mode (the candidate-ranking diagnostic): the program's simulations are answered by its OWN world model as in
the primary evaluation, and the same candidates are ALSO run by the oracle from the true state, into a private log
(shadow_log.jsonl) that nothing returns to the program."""

from __future__ import annotations

import copy
import json
import math
import os
import socket
import subprocess
import time
from pathlib import Path

import numpy as np

from evo.sim2sim.boxed import wire
from evo.sim2sim.boxed.frame import Frame
from evo.world_model.client import WMClient, robot_state_of

# (evo.world_model.server's DEFAULT_BUDGET and rules, copied: that module needs MuJoCo, which this environment lacks)
DEFAULT_BUDGET = dict(
    threads=6, rollouts=4000, sim_s=4000.0, wall_s=1500.0, per_call=64, commands=200, horizon_s=None
)
COMMANDS = ("move", "turn", "home", "set_gripper", "wait", "actions")
ACTION_S = 0.04


def np_state(d):
    return {
        k: np_state(v) if isinstance(v, dict) else v.detach().cpu().numpy().astype(np.float64)
        for k, v in d.items()
    }


def snapshot(env, robot):
    """The TRUE state now (evaluator side): the object's and the robot's state, the controller's targets and random
    streams, the judge's previous pose."""
    return dict(
        state=np_state(env.U.get_state_dict()),
        target=np.asarray(env.target, float).copy(),
        steps=int(env.steps),
        prev_p=np.asarray(env._prev[0], float).copy(),
        prev_R=np.asarray(env._prev[1], float).copy(),
        q_cmd={a: np.asarray(v, float).copy() for a, v in robot.q_cmd.items()},
        g_cmd=dict(robot.g_cmd),
        rng=copy.deepcopy(robot.rng.bit_generator.state),
        frng=copy.deepcopy(robot.frng.bit_generator.state),
    )


def T_of(p_mm, R):
    T = np.eye(4)
    T[:3, :3] = np.asarray(R, float)
    T[:3, 3] = np.asarray(p_mm, float)
    return T


def T_body(b):
    return T_of(b["pos"], b["rot"])


TABLE_Z_MM = 765.0


def T_oracle(pose):
    """an oracle pose (the simulator's world frame) -> 4x4 in the TABLE frame (mm), the program's frame"""
    p = np.asarray(pose["p_mm"], float) - [0.0, 0.0, TABLE_Z_MM]
    return T_of(p, pose["R"])


def T_snap(snap):
    """the object's TRUE pose in a snapshot -> 4x4, table frame (mm)"""
    raw = np.asarray(snap["state"]["actors"]["object"], float).reshape(-1)
    w, x, y, z = raw[3:7] / np.linalg.norm(raw[3:7])
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
    return T_of(raw[:3] * 1000 - [0.0, 0.0, TABLE_Z_MM], R)


def quat_of(R):
    R = np.asarray(R, float)
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return [w, x, y, z]


class Tracker:
    """Every action's TRUE state, kept for resets at an earlier robot time (wm_reset(at_s=...))."""

    def __init__(self, env, robot):
        object.__setattr__(self, "_env", env)
        object.__setattr__(self, "_robot", robot)
        object.__setattr__(self, "snaps", {int(env.steps): snapshot(env, robot)})

    def step(self, action):
        r = self._env.step(action)
        self.snaps[int(self._env.steps)] = snapshot(self._env, self._robot)
        return r

    def __getattr__(self, k):
        return getattr(self._env, k)

    def __setattr__(self, k, v):
        setattr(self._env, k, v)


class OracleClient:
    def __init__(
        self,
        world,
        env,
        robot,
        layout,
        budget=None,
        log_path=None,
        task="push_object",
        history=None,
        tracker=None,
        shadow=False,
        workers=1,
        fresh=False,
    ):
        self.env, self.robot, self.tracker, self.shadow, self.fresh = (
            env,
            robot,
            tracker,
            bool(shadow),
            bool(fresh),
        )
        self.dyn_first, self.dyn_now = None, None
        self.budget = dict(DEFAULT_BUDGET, **(budget or {}))
        if self.budget.get("horizon_s") is None:
            self.budget["horizon_s"] = env.step_limit * ACTION_S
        self.log_path = Path(log_path) if log_path else None
        self.mj = WMClient(
            world,
            lambda: robot_state_of(robot),
            log_path=log_path,
            budget=budget,
            history=history,
            task=task,
        )
        big = dict(budget or {}, rollouts=10**7, sim_s=1e9, wall_s=1e9, lock_dynamics=False)
        self.priv = WMClient(
            world, lambda: robot_state_of(robot), budget=big, task=task
        )  # (world_success at predicted poses)
        self.free = None
        self.R = None
        self.used = dict(rollouts=0, sim_s=0.0, simulate_calls=0)
        self.extra = dict(
            oracle_rollouts=0,
            oracle_sim_s=0.0,
            oracle_wall_s=0.0,
            priv_wall_s=0.0,
            shadow_decisions=0,
        )
        import threading

        self.err = (
            open(self.log_path.with_name("oracle_server.stderr"), "w")
            if self.log_path
            else subprocess.DEVNULL
        )
        # (independent copies of the scene, one process each: a call's candidates run side by side)
        self.servers = []
        for _ in range(max(1, int(workers))):
            a, b = socket.socketpair()
            cmd = [
                str(Path(os.sys.executable)),
                "-I",
                "-m",
                "evo.world_model.oracle.server",
                "--layout",
                str(layout),
                "--fd",
                str(b.fileno()),
            ] + (["--fresh"] if fresh else [])
            try:
                p = subprocess.Popen(
                    cmd,
                    pass_fds=[b.fileno()],
                    stdin=subprocess.DEVNULL,
                    stdout=self.err,
                    stderr=self.err,
                    env=dict(os.environ, PYTHONNOUSERSITE="1"),
                    close_fds=True,
                )
            finally:
                b.close()
            self.servers.append(dict(p=p, ch=wire.Channel(a, Frame), lock=threading.Lock()))
        for sv in self.servers:
            r = sv["ch"].recv()
            if "err" in r:
                raise RuntimeError("the oracle did not start: " + r["err"])
        self._acc = threading.Lock()

    # ------------------------------------------------------------------ helpers
    def _dyn_count(self, estimate):
        """(evaluator side) the program's model's dynamics changes so far, read from its world-model server directly
        (not through the program's client, whose counters the program can see; the server's stats op changes nothing)."""
        try:
            self.mj.ch.send(dict(op="stats"))
            n = int((self.mj.ch.recv().get("ok") or {}).get("dynamics_changes", 0))
        except Exception:
            n = None
        if n is not None and estimate is not None and self.dyn_first is None:
            self.dyn_first = n
        self.dyn_now = n

    def _dyn_fields(self):
        n, f = getattr(self, "dyn_now", None), getattr(self, "dyn_first", None)
        return dict(
            dyn_changes=n,
            dyn_changes_since_first_build=None if n is None else (n - f if f is not None else 0),
        )

    def _log(self, rec, name="oracle_log.jsonl"):
        if self.log_path:
            with open(self.log_path.with_name(name), "a") as f:
                f.write(json.dumps(rec, default=lambda o: f"<{type(o).__name__}>") + "\n")

    def _free_bodies(self, st):
        if self.free is None:
            self.free = []
            for n, b in st["bodies"].items():
                try:
                    self.priv.wm_reset(objects={n: {"pos": b["pos"], "quat": b["quat"]}})
                    self.free.append(n)
                except RuntimeError:
                    pass
        return self.free

    def _oracle(self, snap, cmds, horizon_s, settle_s, record, frames, sv=None):
        sv = sv or self.servers[0]
        with sv["lock"]:
            sv["ch"].send(
                dict(
                    op="rollout",
                    snap=snap,
                    commands=cmds,
                    horizon_steps=int(round(horizon_s / ACTION_S)),
                    settle_s=settle_s,
                    record=record,
                    frames=list(frames or ()),
                )
            )
            r = sv["ch"].recv()
        if "err" in r:
            raise RuntimeError("oracle failure: " + str(r["err"]))
        out = r["ok"]
        with self._acc:
            self.extra["oracle_rollouts"] += 1
            self.extra["oracle_sim_s"] += float(out["sim_s"])
        return out

    def _batch(self, cmd_lists, horizon_s, settle_s, record, frames):
        """the candidates of one call, from the same true state, spread over the oracle processes"""
        from concurrent.futures import ThreadPoolExecutor

        t = time.time()
        n = len(self.servers)
        snap = self.R["snap"]
        with ThreadPoolExecutor(max_workers=n) as ex:
            outs = list(
                ex.map(
                    lambda ic: self._oracle(
                        snap, ic[1], horizon_s, settle_s, record, frames, self.servers[ic[0] % n]
                    ),
                    enumerate(cmd_lists),
                )
            )
        self.extra["oracle_wall_s"] += time.time() - t
        return outs

    def _mapped(self, o_pose):
        """The program-frame pose of the object for an oracle pose T1: E1 = T1 T0^-1 E."""
        return T_oracle(o_pose) @ self.R["O"]

    # ------------------------------------------------------------------ the program's API
    def wm_available(self):
        return self.mj.wm_available()

    def wm_reset(self, objects=None, estimate=None, absent="keep", settle_s=0.0, at_s=None):
        st = self.mj.wm_reset(objects, estimate, absent, settle_s, at_s=at_s)
        self._dyn_count(estimate)
        k = int(round(float(at_s) / ACTION_S)) if at_s is not None else int(self.env.steps)
        snap = (
            self.tracker.snaps.get(k)
            if (at_s is not None and self.tracker is not None)
            else snapshot(self.env, self.robot)
        )
        if snap is None:
            raise RuntimeError("world model: no record of that robot time")
        T0 = T_snap(snap)
        p = T0[:3, 3]
        free = self._free_bodies(st) or list(st["bodies"])
        body = min(
            free,
            key=lambda n: math.hypot(
                st["bodies"][n]["pos"][0] - p[0], st["bodies"][n]["pos"][1] - p[1]
            ),
        )
        E = T_body(st["bodies"][body])
        self.R = dict(
            k=k,
            snap=snap,
            body=body,
            O=np.linalg.inv(T0) @ E,
            T0=T0,
            E=E,
            state=st,
            call=dict(objects=objects, estimate=estimate, absent=absent, settle_s=settle_s),
        )
        self._log(
            dict(
                op="reset",
                robot_steps=k,
                body=body,
                est_mm=[round(float(v), 1) for v in E[:3, 3]],
                true_mm=[round(float(v), 1) for v in T0[:3, 3]],
            )
        )
        return st

    def _check(self, candidates, horizon_s, settle_s):
        B = self.budget
        if self.R is None:
            raise RuntimeError("world model: no state to simulate from: call wm_reset first")
        if not isinstance(candidates, (list, tuple)) or not candidates:
            raise RuntimeError("world model: candidates: a non-empty list of command lists")
        if len(candidates) > B["per_call"]:
            raise RuntimeError(f"world model: at most {B['per_call']} candidates a call")
        if not 0 < float(horizon_s) <= B["horizon_s"]:
            raise RuntimeError(f"world model: horizon_s must be in (0, {B['horizon_s']:g}]")
        for c in candidates:
            if not isinstance(c, (list, tuple)) or len(c) > B["commands"]:
                raise RuntimeError(
                    f"world model: a candidate is a list of at most {B['commands']} commands"
                )
            for x in c:
                name = (
                    x.get("name")
                    if isinstance(x, dict)
                    else (x[0] if isinstance(x, (list, tuple)) and x else None)
                )
                if name not in COMMANDS:
                    raise RuntimeError(
                        f"world model: {name!r} cannot be simulated (a candidate's commands are {', '.join(COMMANDS)})"
                    )
        per = min(float(horizon_s), (self.env.step_limit - self.R["k"]) * ACTION_S) + min(
            float(settle_s), 10.0
        )
        if self.used["rollouts"] + len(candidates) > B["rollouts"]:
            raise RuntimeError(
                f"world model: the world model's rollouts for this episode are spent ({B['rollouts']})"
            )
        if self.used["sim_s"] + len(candidates) * max(per, 0.0) > B["sim_s"] + 1e-9:
            raise RuntimeError(
                f"world model: the world model's simulated time for this episode is spent ({B['sim_s']:g} s)"
            )

    @staticmethod
    def _plain(c):
        out = []
        for x in c:
            if isinstance(x, dict):
                out.append(
                    [x["name"]]
                    + list(x.get("args") or [])
                    + ([dict(x["kwargs"])] if x.get("kwargs") else [])
                )
            else:
                out.append(list(x))
        return out

    def wm_simulate(
        self, candidates, horizon_s=10.0, settle_s=0.0, record="end", frames=(), world_check=True
    ):
        if self.shadow:
            r = self.mj.wm_simulate(candidates, horizon_s, settle_s, record, frames, world_check)
            self._shadow(candidates, horizon_s, settle_s, r)
            return r
        self._check(candidates, horizon_s, settle_s)
        self.used["simulate_calls"] += 1
        outs = []
        body = self.R["body"]
        oracle_outs = self._batch(
            [self._plain(c) for c in candidates], float(horizon_s), float(settle_s), record, frames
        )
        for c, o in zip(candidates, oracle_outs):
            self.used["rollouts"] += 1
            self.used["sim_s"] += float(o["sim_s"])
            E1 = self._mapped(o["end"])
            bodies = copy.deepcopy(self.R["state"]["bodies"])
            bodies[body] = dict(
                pos=[round(float(v), 2) for v in E1[:3, 3]],
                quat=[round(float(v), 6) for v in quat_of(E1[:3, :3])],
                rot=[[round(float(v), 6) for v in row] for row in E1[:3, :3]],
                touching=dict(
                    robot=bool(o["robot_contact_n"] > 0.0),
                    others=["table"] if o["low_mm"] <= 2.0 else [],
                ),
                held=None,
                speed_mm_s=round(float(o["speed_mm_s"]), 2),
            )
            out = dict(
                ok=bool(o["ok"]),
                ended=o["ended"],
                error=o["error"],
                results=o["results"],
                sim_s=o["sim_s"],
                refused=o["refused"],
                bodies=bodies,
                gripped=({body: dict(arm=None, at_s=o["gripped_at_s"])} if o["gripped"] else {}),
                arms=o["arms"],
                world_success=None,
                wall_s=o["wall_s"],
                backend="oracle",
            )
            if record == "each":
                out["trace"] = [
                    dict(
                        {n: b["pos"] for n, b in self.R["state"]["bodies"].items()},
                        **{body: [round(float(v), 2) for v in self._mapped(t)[:3, 3]]},
                    )
                    for t in (o.get("trace") or [])
                ]
            if o.get("frames"):
                out["frames"] = o["frames"]
            if world_check and out["ok"] and self.mj.info.get("has_success"):
                t = time.time()
                try:
                    call = self.R["call"]
                    objs = dict(call["objects"] or {})
                    objs[body] = {"pos": bodies[body]["pos"], "rot": bodies[body]["rot"]}
                    self.priv.wm_reset(objs, call["estimate"], call["absent"], 0.0)
                    out["world_success"] = self.priv.wm_simulate([[["wait", 0.0]]], horizon_s=0.04)[
                        0
                    ].get("world_success")
                except RuntimeError as e:
                    out["world_success"] = dict(ok=False, error=f"not evaluated: {str(e)[:160]}")
                self.extra["priv_wall_s"] += time.time() - t
            outs.append(out)
        self.mj._log(
            dict(
                op="simulate",
                backend="oracle",
                robot_steps=self.R["k"],
                n=len(candidates),
                horizon_s=horizon_s,
                candidates=candidates,
                outcomes=[
                    {k: v for k, v in o.items() if k not in ("frames", "trace")} for o in outs
                ],
            )
        )
        # (evaluator side, never returned: each candidate's TRUE outcome, for the regret of the program's own choice)
        ends = []
        for o in oracle_outs:
            T = T_oracle(o["end"])
            ends.append(
                dict(p_mm=T[:3, 3].tolist(), yaw_deg=math.degrees(math.atan2(T[1, 0], T[0, 0])))
            )
        self._log(
            dict(
                op="decision",
                robot_steps=self.R["k"],
                n=len(candidates),
                ok=[bool(o["ok"]) for o in oracle_outs],
                **self._dyn_fields(),
                oracle_coverage=[o.get("coverage") for o in oracle_outs],
                oracle_end=ends,
                oracle_violation=[o.get("violation") for o in oracle_outs],
            )
        )
        return outs

    def _shadow(self, candidates, horizon_s, settle_s, mj_out):
        """The same candidates in the oracle from the true state (diagnostic only: nothing of it is returned)."""
        try:
            rec = dict(
                robot_steps=self.R["k"],
                body=self.R["body"],
                n=len(candidates),
                horizon_s=horizon_s,
                candidates=[],
                **self._dyn_fields(),
            )
            oracle_outs = self._batch(
                [self._plain(c) for c in candidates], float(horizon_s), float(settle_s), "end", ()
            )
            for c, m, o in zip(candidates, mj_out, oracle_outs):
                Tm = (
                    T_body(m["bodies"][self.R["body"]])
                    if m.get("ok") and self.R["body"] in m.get("bodies", {})
                    else None
                )
                # (the program's predicted pose, mapped into the true frame: T = E1 O^-1)
                Tm_true = Tm @ np.linalg.inv(self.R["O"]) if Tm is not None else None
                To = T_oracle(o["end"])
                rec["candidates"].append(
                    dict(
                        mj_ok=bool(m.get("ok")),
                        or_ok=bool(o["ok"]),
                        oracle_coverage=o.get("coverage"),
                        oracle_violation=o.get("violation"),
                        mj_gripped=bool(m.get("gripped")),
                        oracle_end=dict(
                            p_mm=To[:3, 3].tolist(),
                            yaw_deg=math.degrees(math.atan2(To[1, 0], To[0, 0])),
                        ),
                        mj_end_true_frame=None
                        if Tm_true is None
                        else dict(
                            p_mm=Tm_true[:3, 3].tolist(),
                            yaw_deg=math.degrees(math.atan2(Tm_true[1, 0], Tm_true[0, 0])),
                        ),
                    )
                )
            rec["start"] = dict(
                p_mm=self.R["T0"][:3, 3].tolist(),
                yaw_deg=math.degrees(math.atan2(self.R["T0"][1, 0], self.R["T0"][0, 0])),
            )
            self.extra["shadow_decisions"] += 1
            self._log(rec, "shadow_log.jsonl")
        except Exception as e:
            self._log(dict(error=f"{type(e).__name__}: {str(e)[:300]}"), "shadow_log.jsonl")

    def wm_state(self):
        return self.mj.wm_state()

    def wm_stats(self):
        s = self.mj.wm_stats()
        if not self.shadow:
            s.update(
                rollouts=self.used["rollouts"],
                sim_s=self.used["sim_s"],
                simulate_calls=self.used["simulate_calls"],
            )
        return s

    def wm_note(self, info):
        return self.mj.wm_note(info)

    def wm_actions(self, since_s=0.0, until_s=None):
        return self.mj.wm_actions(since_s, until_s)

    def close(self):
        out = self.mj.close()
        ost = []
        for sv in self.servers:
            try:
                sv["ch"].send(dict(op="bye"))
                ost.append(sv["ch"].recv().get("ok"))
            except Exception:
                ost.append(None)
            try:
                sv["p"].wait(timeout=20)
            except subprocess.TimeoutExpired:
                sv["p"].kill()
        self.priv.close()
        if not self.shadow:
            out.update(
                rollouts=self.used["rollouts"],
                sim_s=round(self.used["sim_s"], 3),
                simulate_calls=self.used["simulate_calls"],
            )
        out.update(
            backend="shadow" if self.shadow else "oracle",
            oracle=dict(
                self.extra,
                servers=ost,
                workers=len(self.servers),
                fresh=self.fresh,
                note="oracle computing is not charged to the program's world-model wall-clock budget",
            ),
        )
        return out
