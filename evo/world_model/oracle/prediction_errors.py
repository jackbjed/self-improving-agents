"""Translational and rotational PREDICTION ERRORS of executed decisions, for any backend (the program's own world
model or the oracle), in the TRUE object frame (evaluator side): at each reset the program's estimate E of its object
body and the true pose T0 (object_track.json) give the planar map O = T0^-1 E; a predicted end pose E1 of the executed
candidate is mapped to T1_pred = E1 O^-1 and compared with the true pose at the predicted time. (Comparing the motion
of the program's body origin with that of the true centre of mass instead would mix two reference points when the
object turns.)

    .venv/bin/python -I -m evo.world_model.oracle.prediction_errors ROOT   -> ROOT/summary/prediction_errors.{md,json}
        (every episode below ROOT with wm_log.jsonl and object_track.json)"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np  # noqa: E402


def M(x, y, yaw):
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return np.array([[c, -s, x], [s, c, y], [0, 0, 1.0]])


def xyyaw(T):
    return T[0, 2], T[1, 2], math.degrees(math.atan2(T[1, 0], T[0, 0]))


def qyaw(q):
    w, x, y, z = q
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def episode(d):
    d = Path(d)
    if not ((d / "wm_log.jsonl").exists() and (d / "object_track.json").exists()):
        return []
    track = {int(r[0]): r for r in json.loads((d / "object_track.json").read_text())["track"]}
    ks = sorted(track)

    def true_at(k):
        i = max((j for j in ks if j <= k), default=None)
        return None if i is None else track[i]

    from evo.world_model.oracle.matching import decisions

    resets = [json.loads(x) for x in (d / "wm_log.jsonl").read_text().splitlines()]
    out = []
    for dec in decisions(d):
        r, j = dec["record"], dec["executed"]
        if j is None or dec["ambiguous"] or not r["outcomes"][j].get("ok"):
            continue
        k0 = int(r.get("robot_steps") or 0)
        t0 = true_at(k0)
        # (the last reset before this simulation: the state it simulated from)
        reset = None
        for x in resets:
            if x is r:
                break
        idx = resets.index(r) if r in resets else None
        for x in (resets[:idx] if idx is not None else resets)[::-1]:
            if x.get("op") == "reset" and x.get("bodies"):
                reset = x
                break
        if t0 is None or reset is None:
            continue
        body = min(
            reset["bodies"],
            key=lambda n: math.hypot(
                reset["bodies"][n]["pos"][0] - t0[1], reset["bodies"][n]["pos"][1] - t0[2]
            ),
        )
        b0, b1 = reset["bodies"][body], r["outcomes"][j]["bodies"].get(body)
        if b1 is None:
            continue
        E0 = M(b0["pos"][0], b0["pos"][1], qyaw(b0["quat"]))
        O = np.linalg.inv(M(t0[1], t0[2], t0[3])) @ E0
        pred = M(b1["pos"][0], b1["pos"][1], qyaw(b1["quat"])) @ np.linalg.inv(O)
        t1 = true_at(k0 + int(round(float(r["outcomes"][j].get("sim_s", 0.0)) / 0.04)))
        px, py, pyaw = xyyaw(pred)
        out.append(
            dict(
                t=round(k0 * 0.04, 2),
                backend=r.get("backend", "world model"),
                n_candidates=len(r["candidates"]),
                chosen=j,
                trans_err_mm=round(math.hypot(px - t1[1], py - t1[2]), 1),
                rot_err_deg=round(abs((pyaw - t1[3] + 180) % 360 - 180), 2),
                true_move_mm=round(math.hypot(t1[1] - t0[1], t1[2] - t0[2]), 1),
                true_turn_deg=round(abs((t1[3] - t0[3] + 180) % 360 - 180), 2),
            )
        )
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Prediction errors of executed decisions, in the true object frame: every episode below ROOT "
        "with wm_log.jsonl and object_track.json -> ROOT/summary/prediction_errors.{md,json}."
    )
    ap.add_argument(
        "root", help="an evaluation folder (evo.world_model.evaluate or oracle.evaluate --out)"
    )
    root = Path(ap.parse_args(argv).root)
    if not root.is_dir():
        ap.error(f"{root}: not a folder")
    rows = {}
    for res in sorted(root.rglob("result.json")):
        parts = res.relative_to(root).parts
        key = "/".join(parts[:-2]) or root.name
        rows.setdefault(key, []).extend(episode(res.parent))
    L = [
        "# Prediction errors of executed decisions (true object frame)",
        "",
        "| condition / variant | decisions | trans. error mm (median) | p90 | rot. error deg (median) | p90 | of decisions that moved the object (> 5 mm) |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, v in sorted(rows.items()):
        if not v:
            continue
        tr, ro = [x["trans_err_mm"] for x in v], [x["rot_err_deg"] for x in v]
        mv = [x for x in v if x["true_move_mm"] > 5]
        L.append(
            f"| {k} | {len(v)} | {np.median(tr):.1f} | {np.percentile(tr, 90):.1f} | {np.median(ro):.1f} | {np.percentile(ro, 90):.1f} | "
            + (
                f"{len(mv)}: {np.median([x['trans_err_mm'] for x in mv]):.1f} mm, {np.median([x['rot_err_deg'] for x in mv]):.1f} deg |"
                if mv
                else "0 |"
            )
        )
    out = root / "summary"
    out.mkdir(parents=True, exist_ok=True)
    (out / "prediction_errors.md").write_text("\n".join(L) + "\n")
    (out / "prediction_errors.json").write_text(json.dumps(rows, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
