"""Renders and error decomposition for a visual-diagnostic episode (a folder written by visual_episode.py).

Per decision whose executed candidate is known (matching.py "matched"; ambiguous and unmatched ones get the
pictures without a prediction):
  panels    target (ManiSkill head camera at the decision) | seed 0 (the model world as scene(seed 0) builds it, the
            robot as it is) | synced (the model after the program's own wm_reset) | predicted (the executed candidate's
            end in the program's model) | actual (the target when that prediction ends, or at the episode's end)
            [| before adaptation: the same candidate predicted with the episode's FIRST build (after a dynamics change)]
  top view  the true letter drawn at: the true start (grey), the program's synchronized start (red, dashed: perception),
            the actual end (black), the program's predicted end (blue), the oracle's (green), before adaptation (orange),
            on the marked area (light green)
  numbers   start offset = synchronized vs true start (perception; includes any frame convention of the model)
            model error  = the program's predicted end vs the actual end (its prediction mapped into the true frame by
                           the start offset: motion error, offset removed; prediction_errors.py's mapping)
            oracle error = the oracle's predicted end vs the actual end (the copy's residual) model-oracle = the program's predicted end vs the oracle's (what the program's model
            gets wrong given its start)
The private world-model process runs without the lock (an accepted reset builds the same model either way); every
re-prediction is checked against the program's own logged prediction (determinism).

    envs/.maniskill/bin/python -I -m evo.world_model.oracle.render_vis DIR
        -> DIR/vis/ (decision_NNN.jpg, episode_sheet.jpg, decisions.json)"""

from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from evo.sim2sim.push_object import letters  # noqa: E402
from evo.world_model.oracle.matching import decisions  # noqa: E402

W, H = 320, 240
MAX_FIGS = 8


def M(x, y, yaw):
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return np.array([[c, -s, x], [s, c, y], [0, 0, 1.0]])


def xyyaw(T):
    return float(T[0, 2]), float(T[1, 2]), math.degrees(math.atan2(T[1, 0], T[0, 0]))


def qyaw(q):
    w, x, y, z = q
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def dyaw(a, b, sym):
    step = 360.0 / sym
    d = (a - b) % step
    return abs(d - step if d > step / 2 else d)


def jpg(b):
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)


def tile(img_bgr, title, sub=""):
    t = cv2.resize(img_bgr, (W, H)) if img_bgr is not None else np.full((H, W, 3), 40, np.uint8)
    cv2.rectangle(t, (0, 0), (W, 20), (0, 0, 0), -1)
    cv2.putText(t, title, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    if sub:
        cv2.rectangle(t, (0, H - 18), (W, H), (0, 0, 0), -1)
        cv2.putText(
            t, sub[:52], (4, H - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA
        )
    return t


def top_view(shape, area, poses):
    """poses: [(label, (x, y, yaw) or None, bgr, thickness, dashed)] -> a top view (mm, the table frame, +y up)"""
    P = [np.vstack(letters.placed(shape, area[:2], area[2]))]
    for _, p, *_ in poses:
        if p is not None:
            P.append(np.vstack(letters.placed(shape, p[:2], p[2])))
    V = np.vstack(P)
    lo, hi = V.min(0) - 25, V.max(0) + 25
    s = min((W - 10) / max(hi[0] - lo[0], 1), (H - 40) / max(hi[1] - lo[1], 1))
    img = np.full((H, W, 3), 255, np.uint8)
    px = lambda Q: np.round(
        np.c_[(Q[:, 0] - lo[0]) * s + 5, H - 20 - (Q[:, 1] - lo[1]) * s]
    ).astype(np.int32)  # noqa: E731
    for Q in letters.placed(shape, area[:2], area[2]):
        cv2.fillConvexPoly(img, px(Q), (190, 235, 190))
    for label, p, col, th, dashed in poses:
        if p is None:
            continue
        for Q in letters.placed(shape, p[:2], p[2]):
            q = px(Q)
            if dashed:
                for a, b in zip(q, np.roll(q, -1, 0)):
                    for t in np.linspace(0, 1, 8)[::2]:
                        u = (a + (b - a) * t).astype(int)
                        v = (a + (b - a) * min(t + 1 / 7, 1)).astype(int)
                        cv2.line(img, tuple(u), tuple(v), col, th, cv2.LINE_AA)
            else:
                cv2.polylines(img, [q], True, col, th, cv2.LINE_AA)
    x, y = 4, 11
    for label, p, col, *_ in poses:
        if p is None:
            continue
        if x + 7 * len(label) > W - 4:
            x, y = 4, y + 12
        cv2.putText(img, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)
        x += 8 + 7 * len(label)
    cv2.putText(
        img,
        f"top view, {1 / s:.1f} mm/px",
        (4, H - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        (90, 90, 90),
        1,
        cv2.LINE_AA,
    )
    return img


def render(out):
    from evo.world_model.client import WMClient

    out = Path(out)
    vis = pickle.load(open(out / "vis.pkl", "rb"))
    res = json.loads((out / "result.json").read_text())
    L = json.loads(Path(res["layout"]).read_text())
    shape = L["Object"]["shape"]
    sym = letters.SYMMETRY.get(shape["letter"], 1)
    g = L["Target"]
    area = (g["xy_mm"][0], g["xy_mm"][1], g["yaw_deg"])
    tr = json.loads((out / "object_track.json").read_text())["track"]
    o0 = L["Scene"]["object"]
    track = {0: (o0["xy_mm"][0], o0["xy_mm"][1], o0["yaw_deg"])}
    track.update({int(r[0]): (r[1], r[2], r[3]) for r in tr})
    ks = sorted(track)
    true_at = lambda k: track[max([j for j in ks if j <= k] or [0])]  # noqa: E731
    last_k = ks[-1]
    D = decisions(out)
    shadow = (
        [json.loads(x) for x in (out / "shadow_log.jsonl").read_text().splitlines()]
        if (out / "shadow_log.jsonl").exists()
        else []
    )
    shadow = [x for x in shadow if "candidates" in x]
    V = vis["decisions"]
    note = (
        None
        if len(V) == len(D) == len(shadow)
        else f"records do not line up: visual {len(V)}, log {len(D)}, shadow {len(shadow)} (aligned by order)"
    )
    CUR = {}
    priv = WMClient(
        vis["world"],
        lambda: CUR["rs"],
        budget=dict(rollouts=10**7, sim_s=1e9, wall_s=1e9, lock_dynamics=False),
        task="push_object",
    )
    first_est = next((r["estimate"] for r in vis["resets"] if r.get("estimate") is not None), None)
    shots = {k: v for k, v in vis["shots"].items() if isinstance(k, int)}

    def frame_after_reset(**kw):
        priv.wm_reset(**kw)
        o = priv.wm_simulate([[["wait", 0.0]]], horizon_s=0.04, frames=["head"])[0]
        return (
            cv2.cvtColor(np.asarray(o["frames"]["head"].rgb), cv2.COLOR_RGB2BGR)
            if o.get("ok") and o.get("frames")
            else None
        )

    rows, figs = [], []
    seed0_img = None
    try:
        for i, v in enumerate(V):
            d = D[i] if i < len(D) else dict(status="unmatched", executed=None)
            if d.get("status") == "replay":
                continue
            r = vis["resets"][v["reset"]] if v["reset"] >= 0 else None
            if r is None or r.get("rs") is None:
                continue
            body = r["body"]
            CUR["rs"] = r["rs"]
            row = dict(
                decision=i,
                t_s=round(v["k"] * 0.04, 2),
                status=d.get("status"),
                candidates=len(v["candidates"]),
                executed=d.get("executed"),
                prefix=d.get("prefix"),
                body=body,
                dyn_changes_since_first_build=r.get("dyn_changes_since_first_build"),
            )
            img_seed0 = frame_after_reset(objects=None, estimate=None, absent="keep", settle_s=0.0)
            if seed0_img is None:
                seed0_img = img_seed0
            img_sync = frame_after_reset(
                objects=r["objects"],
                estimate=r["estimate"],
                absent=r["absent"],
                settle_s=r["settle_s"],
            )
            t0 = true_at(v["k"])
            b0 = r["bodies"][body]
            s0 = (b0["pos"][0], b0["pos"][1], qyaw(b0["quat"]))
            row.update(
                true_start=t0,
                synced_start=s0,
                start_offset_mm=round(math.hypot(s0[0] - t0[0], s0[1] - t0[1]), 1),
                start_offset_deg=round(dyaw(s0[2], t0[2], sym), 1),
            )
            O = np.linalg.inv(M(*t0)) @ M(*s0)
            j = d.get("executed") if d.get("status") == "matched" else None
            img_pred = img_pre = None
            pred = orc = pre = act = None
            if j is not None and v["outcomes"][j].get("ok"):
                cand = v["candidates"][j]
                p = priv.wm_simulate(
                    [cand], horizon_s=v["horizon_s"], settle_s=v["settle_s"], frames=["head"]
                )[0]
                if p.get("ok"):
                    img_pred = (
                        cv2.cvtColor(np.asarray(p["frames"]["head"].rgb), cv2.COLOR_RGB2BGR)
                        if p.get("frames")
                        else None
                    )
                    e1 = p["bodies"][body]
                    lg = v["outcomes"][j]["bodies"][body]
                    row["determinism_mm"] = round(
                        float(np.linalg.norm(np.array(e1["pos"][:2]) - np.array(lg["pos"][:2]))), 3
                    )
                pb = v["outcomes"][j]["bodies"][body]
                pred = xyyaw(M(pb["pos"][0], pb["pos"][1], qyaw(pb["quat"])) @ np.linalg.inv(O))
                k1 = v["k"] + int(round(float(v["outcomes"][j].get("sim_s") or 0.0) / 0.04))
                act = true_at(min(k1, last_k))
                row.update(
                    actual_at_s=round(min(k1, last_k) * 0.04, 2),
                    full_candidate=bool(d.get("prefix") == len(cand)),
                    predicted_end=pred,
                    actual_end=act,
                    model_err_mm=round(math.hypot(pred[0] - act[0], pred[1] - act[1]), 1),
                    model_err_deg=round(dyaw(pred[2], act[2], sym), 1),
                    true_move_mm=round(math.hypot(act[0] - t0[0], act[1] - t0[1]), 1),
                )
                if i < len(shadow) and j < len(shadow[i]["candidates"]):
                    oe = shadow[i]["candidates"][j]["oracle_end"]
                    orc = (oe["p_mm"][0], oe["p_mm"][1], oe["yaw_deg"])
                    row.update(
                        oracle_end=orc,
                        oracle_err_mm=round(math.hypot(orc[0] - act[0], orc[1] - act[1]), 1),
                        oracle_err_deg=round(dyaw(orc[2], act[2], sym), 1),
                        model_vs_oracle_mm=round(math.hypot(pred[0] - orc[0], pred[1] - orc[1]), 1),
                        model_vs_oracle_deg=round(dyaw(pred[2], orc[2], sym), 1),
                    )
                if r.get("dyn_changes_since_first_build") and first_est is not None:
                    try:
                        priv.wm_reset(
                            objects={body: dict(pos=b0["pos"], quat=b0["quat"])},
                            estimate=first_est,
                            absent=r["absent"],
                            settle_s=r["settle_s"],
                        )
                        q = priv.wm_simulate(
                            [cand],
                            horizon_s=v["horizon_s"],
                            settle_s=v["settle_s"],
                            frames=["head"],
                        )[0]
                        if q.get("ok"):
                            img_pre = (
                                cv2.cvtColor(np.asarray(q["frames"]["head"].rgb), cv2.COLOR_RGB2BGR)
                                if q.get("frames")
                                else None
                            )
                            qb = q["bodies"][body]
                            pre = xyyaw(
                                M(qb["pos"][0], qb["pos"][1], qyaw(qb["quat"])) @ np.linalg.inv(O)
                            )
                            row.update(
                                pre_adapt_end=pre,
                                pre_adapt_err_mm=round(
                                    math.hypot(pre[0] - act[0], pre[1] - act[1]), 1
                                ),
                                pre_adapt_err_deg=round(dyaw(pre[2], act[2], sym), 1),
                            )
                    except Exception as e:  # noqa: BLE001
                        row["pre_adapt_error"] = str(e)[:200]
                ka = min(k1, last_k)
                near = [k for k in shots if k <= ka]
                img_act = (
                    jpg(vis["shots"]["end"])
                    if (k1 >= last_k and "end" in vis["shots"])
                    else (jpg(shots[max(near)]) if near else None)
                )
            else:
                img_act = None
            rows.append(row)
            sub_pred = (
                f"err {row.get('model_err_mm', '-')} mm / {row.get('model_err_deg', '-')} deg"
                if pred
                else "no executed candidate"
            )
            panels = [
                tile(jpg(vis["shots"][f"decision_{i}"]), f"target t={row['t_s']} s (ManiSkill)"),
                tile(img_seed0, "model world, seed 0 (MuJoCo)"),
                tile(
                    img_sync,
                    "model after sync (MuJoCo)",
                    f"start offset {row['start_offset_mm']} mm / {row['start_offset_deg']} deg",
                ),
                tile(img_pred, f"predicted, cand. {j} of {len(v['candidates'])}", sub_pred),
                tile(
                    img_act,
                    f"actual t={row.get('actual_at_s', '-')} s (ManiSkill)",
                    f"oracle err {row.get('oracle_err_mm', '-')} mm / {row.get('oracle_err_deg', '-')} deg",
                ),
            ]
            if img_pre is not None:
                panels.append(
                    tile(
                        img_pre,
                        "predicted before adaptation",
                        f"err {row.get('pre_adapt_err_mm')} mm / {row.get('pre_adapt_err_deg')} deg",
                    )
                )
            panels.append(
                top_view(
                    shape,
                    area,
                    [
                        ("true start", t0, (150, 150, 150), 1, False),
                        ("synced", s0, (40, 40, 220), 1, True),
                        ("actual", act, (0, 0, 0), 2, False),
                        ("predicted", pred, (200, 80, 0), 1, False),
                        ("oracle", orc, (0, 150, 0), 1, False),
                        ("pre-adapt", pre, (0, 140, 255), 1, False),
                    ],
                )
            )
            strip = np.hstack(panels)
            head = np.full((22, strip.shape[1], 3), 235, np.uint8)
            cls = L["Scene"]["meta"].get("friction_class") or ""
            hard = (L["Scene"]["meta"].get("hard") or {}).get("group")
            txt = (
                f"{Path(res['layout']).parent.name}/{Path(res['layout']).stem}  letter {shape['letter']} ({cls}{', hard: ' + hard if hard else ''})   "
                f"decision {i} at {row['t_s']} s: {row['status']}, candidate {j} of {len(v['candidates'])}"
                f"{' (executed in full)' if row.get('full_candidate') else (' (executed in part)' if j is not None else '')}   "
                f"dynamics changes so far: {row.get('dyn_changes_since_first_build')}   episode: {'SUCCESS' if res.get('success') else 'failure'}, "
                f"final coverage {res.get('final_coverage')}"
            )
            cv2.putText(
                head, txt, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA
            )
            figs.append((i, np.vstack([head, strip])))
    finally:
        priv.close()
    vd = out / "vis"
    vd.mkdir(exist_ok=True)
    keep = [
        f
        for f in figs
        if any(r["decision"] == f[0] and r.get("executed") is not None for r in rows)
    ] or figs
    if len(keep) > MAX_FIGS:
        idx = sorted(
            set([0, 1, 2] + list(np.linspace(3, len(keep) - 1, MAX_FIGS - 3).round().astype(int)))
        )
        keep = [keep[x] for x in idx]
    for i, f in keep:
        cv2.imwrite(str(vd / f"decision_{i:03d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if keep:
        wmax = max(f.shape[1] for _, f in keep)
        sheet = np.vstack(
            [
                np.pad(f, ((0, 4), (0, wmax - f.shape[1]), (0, 0)), constant_values=255)
                for _, f in keep
            ]
        )
        cv2.imwrite(str(vd / "episode_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    summ = dict(
        scene=Path(res["layout"]).stem,
        success=res.get("success"),
        final_coverage=res.get("final_coverage"),
        letter=shape["letter"],
        decisions=len(V),
        rendered=len(rows),
        figures=[f"decision_{i:03d}.jpg" for i, _ in keep],
        note=note,
        rows=rows,
    )
    (vd / "decisions.json").write_text(json.dumps(summ, indent=1, default=float))
    return {
        k: summ[k] for k in ("scene", "success", "final_coverage", "decisions", "rendered", "note")
    }


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Pictures of an episode's planning decisions (from evo.world_model.oracle.visual_episode) "
        "-> DIR/vis/: decision_NNN.jpg, episode_sheet.jpg, decisions.json."
    )
    ap.add_argument("dir", metavar="DIR", help="a visual_episode output folder (vis.pkl)")
    print(json.dumps(render(ap.parse_args(argv).dir), indent=1))


if __name__ == "__main__":
    main()
