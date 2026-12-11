"""The ORACLE process (the ManiSkill environment): an independent copy of one push_object target scene. It is the
evaluator's: it is given the scene file and, for each rollout, the episode's TRUE state (the object's and the robot's
poses and velocities, the controller's targets and random state); it never runs inside the program's sandbox and
nothing of it reaches the program but the predictions client.py makes of its answers.

    python -I -m evo.world_model.oracle.server --layout SCENE.json --fd N [--fresh]   (started by client.py)

Requests over the socket N: {"op": "rollout", "snap": ..., "commands": [[name, *args] ...], "horizon_steps": n,
"settle_s": s, "record": "end"|"each", "frames": [...]} -> the outcome of the commands from that state in the copy;
{"op": "stats"}; {"op": "bye"} (the stats, then exit)."""

from __future__ import annotations

import argparse
import copy
import math
import socket
import time

import numpy as np  # noqa: E402
import torch  # noqa: E402

from evo.sim2sim.api import TimeUp  # noqa: E402
from evo.sim2sim.boxed import wire  # noqa: E402
from evo.sim2sim.boxed.frame import Frame  # noqa: E402
from evo.sim2sim.push_object import judge  # noqa: E402
from evo.sim2sim.push_object.env import robot_for  # noqa: E402
from evo.sim2sim.push_object.hard import (
    # noqa: E402  (push_object's PushObject; with a hard layout's distractors and obstacles)
    make_env as PushObject,
)

COMMANDS = ("move", "turn", "home", "set_gripper", "wait", "actions")
MAX_SPEED_MM_S = 5000.0


def to_torch(d):
    return {
        k: to_torch(v) if isinstance(v, dict) else torch.tensor(np.asarray(v), dtype=torch.float32)
        for k, v in d.items()
    }


class Oracle:
    def __init__(self, layout, fresh=False):
        self.layout, self.fresh = str(layout), bool(fresh)
        self.env = PushObject(self.layout, cameras=())
        self.robot = robot_for(self.env)
        self.stats = dict(
            rollouts=0, sim_s=0.0, wall_s=0.0, restores=0, rebuilds=0, rebuild_wall_s=0.0
        )

    def rebuild(self):
        """A new copy of the scene (fresh: before every rollout, so that no rollout's contact state carries into the
        next one: a prediction then does not depend on the order the candidates are run in)."""
        t = time.time()
        try:
            self.env.close()
        except Exception:
            pass
        self.env = PushObject(self.layout, cameras=())
        self.robot = robot_for(self.env)
        self.stats["rebuilds"] += 1
        self.stats["rebuild_wall_s"] += time.time() - t

    def restore(self, s):
        e, r = self.env, self.robot
        e.U.set_state_dict(to_torch(s["state"]))
        e.target = np.asarray(s["target"], float).copy()
        e.steps, e.closing_steps, e.done, e.success = int(s["steps"]), 0, False, False
        e._prev = (np.asarray(s["prev_p"], float), np.asarray(s["prev_R"], float))
        e._acc, e._top = {}, False
        e.hold = judge.Hold()
        e.grip, e.lift, e.press = (
            judge.Run(judge.GRIP_ACTIONS),
            judge.Run(judge.LIFT_ACTIONS),
            judge.Run(judge.PRESS_ACTIONS),
        )
        e.kinds = dict(
            finger=judge.Run(judge.PUSH_ACTIONS),
            other_link=judge.Run(judge.PUSH_ACTIONS),
            top_contact=judge.Run(judge.PUSH_ACTIONS),
            both_arms=judge.Run(judge.PUSH_ACTIONS),
        )
        e.gripped, e.max_robot_n, e.links_seen = {}, 0.0, {}
        r.q_cmd = {a: np.asarray(v, float).copy() for a, v in s["q_cmd"].items()}
        r.g_cmd = {a: float(v) for a, v in s["g_cmd"].items()}
        r.rng.bit_generator.state = copy.deepcopy(s["rng"])
        r.frng.bit_generator.state = copy.deepcopy(s["frng"])
        self.stats["restores"] += 1

    def pose(self):
        p, R = self.env.pose("object")
        return dict(
            p_mm=[float(v) * 1000 for v in p],
            R=R.tolist(),
            yaw_deg=math.degrees(math.atan2(R[1, 0], R[0, 0])),
        )

    def rollout(self, m):
        t0 = time.time()
        if self.fresh or m.get("fresh"):
            self.rebuild()
        e, r = self.env, self.robot
        self.restore(m["snap"])
        steps0 = e.steps
        limit = min(e.step_limit, steps0 + int(m["horizon_steps"]))
        e_limit = e.step_limit
        e.step_limit = (
            limit  # (the robot's TimeUp at the horizon, as the world model's rollouts end there)
        )
        results, trace, ended, error, bad = [], [], "end", None, []
        start = self.pose()
        try:
            for c in m["commands"]:
                name, a = c[0], list(c[1:])
                k = {}
                if name == "move" and a and isinstance(a[-1], dict):
                    k = a.pop()
                try:
                    if name == "actions":
                        for act in np.asarray(a[0], float):
                            r.q_cmd = {"left": act[0:6].copy(), "right": act[7:13].copy()}
                            r.g_cmd = {"left": float(act[6]), "right": float(act[13])}
                            r._act()
                        res = dict(done=True, moved=True, why="", actions=int(len(a[0])))
                    else:
                        res = getattr(r, name)(*a, **k)
                    results.append(res)
                except TimeUp:
                    ended = "horizon" if limit < e_limit else "episode time"
                    break
                except (TypeError, ValueError, KeyError) as x:
                    ended, error = "error", f"{name}: {type(x).__name__}: {str(x)[:200]}"
                    break
                if m.get("record") == "each":
                    trace.append(self.pose())
                st = (e._last or {}).get("measured", {})
                if (
                    float(st.get("speed_mm_s", 0.0)) > MAX_SPEED_MM_S
                    or max(abs(v) for v in self.pose()["p_mm"]) > 3000
                ):
                    bad.append("the target simulator became unstable")
                    ended = "unstable"
                    break
            if ended == "end" and float(m.get("settle_s", 0.0)) > 0:
                try:
                    r.wait(min(float(m["settle_s"]), 10.0))
                except TimeUp:
                    pass
        finally:
            e.step_limit = e_limit
        last = e._last or {}
        meas = last.get("measured", {})
        out = dict(
            ok=ended in ("end", "horizon", "episode time") and not bad,
            ended=ended,
            error=error or ("; ".join(bad) or None),
            results=results,
            sim_s=round((e.steps - steps0) * 0.04, 3),
            refused=sum(1 for x in results if isinstance(x, dict) and x.get("moved") is False),
            start=start,
            end=self.pose(),
            trace=trace if m.get("record") == "each" else None,
            robot_contact_n=float(
                last.get("robot_contact_n", meas.get("robot_contact_n", 0.0)) or 0.0
            ),
            low_mm=float(meas.get("low_mm", 0.0)),
            speed_mm_s=float(meas.get("speed_mm_s", 0.0)),
            gripped=e.grip.first is not None,
            gripped_at_s=None if e.grip.first is None else round((e.grip.first - steps0) * 0.04, 2),
            coverage=meas.get("coverage"),
            arms={
                a: dict(
                    tcp_mm=[round(float(v) * 1000, 1) for v in r._tool(a)[0]],
                    approach_dir=[round(float(v), 4) for v in r._tool(a)[1][:, 0]],
                    closing_dir=[round(float(v), 4) for v in r._tool(a)[1][:, 1]],
                    opening_mm=round(r._opening(a) * 1000, 1),
                )
                for a in ("left", "right")
            },
        )
        # (evaluator side, never passed to a program: the judge's rules; a rule broken at any time so far fails the episode)
        out["violation"] = dict(
            gripped=e.grip.first is not None,
            lifted=e.lift.first is not None,
            pressed=e.press.first is not None,
        )
        if m.get("frames") and out["ok"]:
            out["frames"] = r.look(list(m["frames"]))
        self.stats["rollouts"] += 1
        self.stats["sim_s"] += out["sim_s"]
        self.stats["wall_s"] += time.time() - t0
        out["wall_s"] = round(time.time() - t0, 3)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", required=True)
    ap.add_argument("--fd", type=int, required=True)
    ap.add_argument(
        "--fresh", action="store_true", help="a new copy of the scene before every rollout"
    )
    a = ap.parse_args()
    ch = wire.Channel(socket.socket(fileno=a.fd), Frame)
    try:
        o = Oracle(a.layout, fresh=a.fresh)
        ch.send({"ok": dict(step_limit=o.env.step_limit)})
    except Exception as e:
        ch.send({"err": f"{type(e).__name__}: {e}"})
        return
    while True:
        try:
            m = ch.recv()
        except wire.Closed:
            return
        try:
            if m.get("op") == "rollout":
                r = o.rollout(m)
            elif m.get("op") == "stats":
                r = dict(o.stats)
            elif m.get("op") == "bye":
                ch.send({"ok": dict(o.stats)})
                return
            else:
                raise ValueError("unknown request")
            ch.send({"ok": r})
        except wire.Closed:
            return
        except Exception as e:
            import traceback

            ch.send(
                {"err": f"{type(e).__name__}: {str(e)[:300]}", "tb": traceback.format_exc()[-1200:]}
            )


if __name__ == "__main__":
    main()
