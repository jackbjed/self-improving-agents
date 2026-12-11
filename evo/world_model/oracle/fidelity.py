"""Oracle-MPC validation: does the oracle (an independent copy of the target set to the true state, in its own
process) predict what the target then does? A scripted pusher (test harness only: it reads the true pose) makes pushes
of several kinds on each scene; before each, the oracle predicts its outcome from the true state; then the push is
made on the target and the outcomes are compared.

    envs/.maniskill/bin/python -I -m evo.world_model.oracle.fidelity --out OUT SCENE.json [SCENE.json ...]

Kinds: centre (through the object's centre, towards the marked area: translation), offcentre (40 mm to one side:
rotation), long (120 mm at full speed: sliding, coasting on a slippery scene), other_arm (the far arm, where it
reaches). Written: OUT/fidelity.json (every push: predicted and actual pose change, errors) and OUT/summary.json
(also printed)."""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np  # noqa: E402

from evo.sim2sim.boxed import wire  # noqa: E402
from evo.sim2sim.boxed.frame import Frame  # noqa: E402
from evo.sim2sim.push_object.env import PushObject, robot_for  # noqa: E402
from evo.world_model.oracle.client import T_oracle, T_snap, snapshot  # noqa: E402


def server(layout):
    a, b = socket.socketpair()
    p = subprocess.Popen(
        [
            sys.executable,
            "-I",
            "-m",
            "evo.world_model.oracle.server",
            "--layout",
            str(layout),
            "--fd",
            str(b.fileno()),
        ],
        pass_fds=[b.fileno()],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=dict(os.environ, PYTHONNOUSERSITE="1"),
        close_fds=True,
    )
    b.close()
    ch = wire.Channel(a, Frame)
    assert "ok" in ch.recv()
    return p, ch


def yaw(T):
    return math.degrees(math.atan2(T[1, 0], T[0, 0]))


def push_cmds(env, kind):
    p, R = env.pose("object")
    x, y = p[0] * 1000, p[1] * 1000
    g = env.layout["Target"]["xy_mm"]
    d = np.array([g[0] - x, g[1] - y])
    d = d / max(np.linalg.norm(d), 1e-6)
    n = np.array([-d[1], d[0]])
    off = 40.0 if kind == "offcentre" else 0.0
    L = 120.0 if kind == "long" else 60.0
    c = np.array([x, y]) - 110 * d + off * n
    e = c + (110 - 40 + L) * d
    arm = "right" if c[0] > 0 else "left"
    if kind == "other_arm":
        arm = "left" if arm == "right" else "right"
    cl = [float(d[0]), float(d[1]), 0.0]
    return arm, [
        ["set_gripper", arm, 0],
        ["move", arm, [c[0], c[1], 80.0], [0, 0, -1], cl],
        ["move", arm, [c[0], c[1], 22.0], [0, 0, -1], cl],
        ["move", arm, [e[0], e[1], 22.0], [0, 0, -1], cl],
        ["move", arm, [e[0], e[1], 80.0], [0, 0, -1], cl],
        ["home", arm],
        ["wait", 0.5],
    ]


def run(layout, kinds=("centre", "offcentre", "long", "other_arm")):
    env = PushObject(str(layout), cameras=())
    robot = robot_for(env)
    p, ch = server(layout)
    rows = []
    meta = (env.layout.get("Scene") or {}).get("meta") or {}
    shape = env.layout["Object"]["shape"]
    for kind in kinds:
        snap = snapshot(env, robot)
        T0 = T_snap(snap)
        arm, cmds = push_cmds(env, kind)
        t = time.time()
        ch.send(
            dict(
                op="rollout",
                snap=snap,
                commands=cmds,
                horizon_steps=2500,
                settle_s=0.0,
                record="end",
                frames=[],
            )
        )
        o = ch.recv()["ok"]
        t_or = time.time() - t
        t = time.time()
        res = []
        for c in cmds:
            res.append(getattr(robot, c[0])(*c[1:]))
        t_real = time.time() - t
        p1, R1 = env.pose("object")
        T1 = np.eye(4)
        T1[:3, :3], T1[:3, 3] = R1, p1 * 1000 - [0, 0, 765.0]
        To = T_oracle(o["end"])
        real_move = float(np.linalg.norm(T1[:2, 3] - T0[:2, 3]))
        real_turn = abs((yaw(T1) - yaw(T0) + 180) % 360 - 180)
        rows.append(
            dict(
                scene=Path(layout).stem,
                letter=shape.get("letter"),
                friction_class=meta.get("friction_class"),
                kind=kind,
                arm=arm,
                real_move_mm=round(real_move, 1),
                real_turn_deg=round(real_turn, 2),
                err_mm=round(float(np.linalg.norm(To[:2, 3] - T1[:2, 3])), 2),
                err_deg=round(abs((yaw(To) - yaw(T1) + 180) % 360 - 180), 2),
                oracle_ok=o["ok"],
                refused=o["refused"],
                oracle_wall_s=round(t_or, 2),
                real_wall_s=round(t_real, 2),
                sim_s=o["sim_s"],
                gripped_pred=o["gripped"],
                gripped_real=env.grip.first is not None,
            )
        )
    ch.send(dict(op="bye"))
    p.wait(timeout=30)
    env.close()
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("scenes", nargs="+")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in a.scenes:
        rows += run(f)
        (out / "fidelity.json").write_text(json.dumps(rows, indent=1))
    moved = [r for r in rows if r["real_move_mm"] > 5 or r["real_turn_deg"] > 2]
    summ = dict(
        pushes=len(rows),
        that_moved_the_object=len(moved),
        err_mm_median=float(np.median([r["err_mm"] for r in moved])) if moved else None,
        err_mm_p90=float(np.percentile([r["err_mm"] for r in moved], 90)) if moved else None,
        err_mm_max=float(max([r["err_mm"] for r in moved] or [0])),
        err_deg_median=float(np.median([r["err_deg"] for r in moved])) if moved else None,
        err_deg_p90=float(np.percentile([r["err_deg"] for r in moved], 90)) if moved else None,
        err_deg_max=float(max([r["err_deg"] for r in moved] or [0])),
        real_move_mm_median=float(np.median([r["real_move_mm"] for r in moved])) if moved else None,
        oracle_speed_x_real_time=round(
            sum(r["sim_s"] for r in rows) / max(sum(r["oracle_wall_s"] for r in rows), 1e-9), 2
        ),
        grip_agreement=sum(r["gripped_pred"] == r["gripped_real"] for r in rows),
    )
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
