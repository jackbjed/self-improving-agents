"""Does an oracle prediction depend on the order its candidates are run in (the copies' residual contact state)?

On each scene, after a first push, from ONE true state: K candidate pushes (directions and offsets around the
object), each predicted
  - reuse mode, forward order, by one copy;      - reuse mode, reversed order, by another copy;
  - reuse mode, shuffled, by a third copy;       - fresh mode (a new copy before every rollout), twice, in two orders.
-> per candidate the spread of its predicted end pose across the reuse-mode runs and across the fresh-mode runs (mm,
deg), and each mode's wall time per rollout.

    envs/.maniskill/bin/python -I -m evo.world_model.oracle.order_sensitivity --out OUT SCENE.json [SCENE.json ...]
        -> OUT/order.json, OUT/summary.json"""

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
from evo.world_model.oracle.client import T_oracle, snapshot  # noqa: E402
from evo.world_model.oracle.fidelity import push_cmds  # noqa: E402


def server(layout, fresh):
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
        ]
        + (["--fresh"] if fresh else []),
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


def cands(env, k=8):
    p, R = env.pose("object")
    x, y = p[0] * 1000, p[1] * 1000
    out = []
    for i in range(k):
        a = 2 * math.pi * i / k
        d = np.array([math.cos(a), math.sin(a)])
        n = np.array([-d[1], d[0]])
        off = (-30, 0, 30)[i % 3]
        c = np.array([x, y]) - 120 * d + off * n
        e = c + 120 * d
        arm = "right" if c[0] > 0 else "left"
        cl = [float(d[0]), float(d[1]), 0.0]
        out.append(
            [
                ["set_gripper", arm, 0],
                ["move", arm, [c[0], c[1], 80.0], [0, 0, -1], cl],
                ["move", arm, [c[0], c[1], 22.0], [0, 0, -1], cl],
                ["move", arm, [e[0], e[1], 22.0], [0, 0, -1], cl],
                ["move", arm, [e[0], e[1], 80.0], [0, 0, -1], cl],
            ]
        )
    return out


def run_all(ch, snap, C, order):
    res, t = {}, time.time()
    for i in order:
        ch.send(
            dict(
                op="rollout",
                snap=snap,
                commands=C[i],
                horizon_steps=2500,
                settle_s=0.3,
                record="end",
                frames=[],
            )
        )
        o = ch.recv()["ok"]
        T = T_oracle(o["end"])
        res[i] = (T[0, 3], T[1, 3], math.degrees(math.atan2(T[1, 0], T[0, 0])), o["ok"])
    return res, (time.time() - t) / len(order)


def spread(runs, i):
    P = np.array([[r[i][0], r[i][1]] for r in runs])
    Y = np.array([r[i][2] for r in runs])
    dy = max(abs((a - b + 180) % 360 - 180) for a in Y for b in Y)
    return float(np.max(np.linalg.norm(P[:, None] - P[None], axis=2))), float(dy)


def scene(layout):
    env = PushObject(str(layout), cameras=())
    robot = robot_for(env)
    arm, first = push_cmds(env, "centre")
    for c in first[:5]:
        getattr(robot, c[0])(*c[1:])
    snap = snapshot(env, robot)
    C = cands(env)
    K = len(C)
    rng = np.random.default_rng(0)
    reuse, fresh, t_reuse, t_fresh = [], [], [], []
    for order in (list(range(K)), list(range(K))[::-1], list(rng.permutation(K))):
        p, ch = server(layout, False)
        r, t = run_all(ch, snap, C, order)
        reuse.append(r)
        t_reuse.append(t)
        ch.send(dict(op="bye"))
        p.wait(timeout=30)
    p, ch = server(layout, True)
    for order in (list(range(K)), list(rng.permutation(K))):
        r, t = run_all(ch, snap, C, order)
        fresh.append(r)
        t_fresh.append(t)
    ch.send(dict(op="bye"))
    p.wait(timeout=30)
    env.close()
    rows = []
    for i in range(K):
        moved = math.hypot(
            reuse[0][i][0] - snap["state"]["actors"]["object"][0][0] * 1000,
            reuse[0][i][1] - snap["state"]["actors"]["object"][0][1] * 1000,
        )
        sr, yr = spread(reuse, i)
        sf, yf = spread(fresh, i)
        rows.append(
            dict(
                scene=Path(layout).stem,
                candidate=i,
                predicted_move_mm=round(moved, 1),
                reuse_spread_mm=round(sr, 2),
                reuse_spread_deg=round(yr, 2),
                fresh_spread_mm=round(sf, 2),
                fresh_spread_deg=round(yf, 2),
            )
        )
    return rows, float(np.mean(t_reuse)), float(np.mean(t_fresh))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("scenes", nargs="+")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, tr, tf = [], [], []
    for f in a.scenes:
        r, x, y = scene(f)
        rows += r
        tr.append(x)
        tf.append(y)
        (out / "order.json").write_text(json.dumps(rows, indent=1))
    mv = [r for r in rows if r["predicted_move_mm"] > 5]
    summ = dict(
        candidates=len(rows),
        that_move_the_object=len(mv),
        reuse_spread_mm=dict(
            median=float(np.median([r["reuse_spread_mm"] for r in mv])),
            p90=float(np.percentile([r["reuse_spread_mm"] for r in mv], 90)),
            max=float(max(r["reuse_spread_mm"] for r in mv)),
        ),
        reuse_spread_deg=dict(
            median=float(np.median([r["reuse_spread_deg"] for r in mv])),
            p90=float(np.percentile([r["reuse_spread_deg"] for r in mv], 90)),
            max=float(max(r["reuse_spread_deg"] for r in mv)),
        ),
        fresh_spread_mm=dict(
            median=float(np.median([r["fresh_spread_mm"] for r in mv])),
            max=float(max(r["fresh_spread_mm"] for r in mv)),
        ),
        fresh_spread_deg=dict(
            median=float(np.median([r["fresh_spread_deg"] for r in mv])),
            max=float(max(r["fresh_spread_deg"] for r in mv)),
        ),
        wall_s_per_rollout=dict(reuse=float(np.mean(tr)), fresh=float(np.mean(tf))),
    )
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
