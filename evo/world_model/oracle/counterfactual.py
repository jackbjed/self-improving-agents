"""Adaptation on IDENTICAL states and candidate sets (evaluator side only; never shown to an agent).

For an episode rerun in shadow mode with recording (visual_episode.py --no-render: the program runs exactly as in the
`final` variant, adaptation on; the oracle predicts the same candidates privately), every planning decision is
re-predicted with the program's PRE-ADAPTATION model: the same synchronized state (the recorded robot state, the same
estimate) but with the physical entries of the estimate (PHYS keys, e.g. mu, table_mu, mass, density_scale) taken from
the episode's first decision. Then, per decision and over its whole candidate set:
  - prediction error of each candidate's end pose vs the oracle's (true physics), adapted vs pre-adaptation model;
  - ranking: Spearman correlation of a COMMON objective (distance of the predicted pose to the marked area) with the
    oracle's, and top-1 agreement with the oracle, for both models;
  - choice: does the common objective pick a different candidate under the two models? (The program's own objective
    is inside its code; this is a proxy.)
  - regret under the oracle: the true distance of the oracle-best candidate vs the one picked under each model.
The same ranking, choice and regret measures are also computed under two objectives that count ORIENTATION (the
positional measures above are unchanged):
  - cov: the share of the marked area covered by the object at the predicted pose (letters.coverage, the judge's
    measure); regret in coverage share under the oracle;
  - pose: -(distance / shift tolerance + |yaw error| / turn tolerance), both tolerances the scene's own at the
    protocol's threshold (judge.COVER_MIN: the shift and turn at which coverage falls below it); regret in those units.
  Coverage is 0 for every candidate while the object is far from the area, so its ranking is reported over the
  decisions where it is informative (the oracle's coverages differ); `pose` is informative throughout.
Offline re-simulation control: every adapted decision is also re-simulated offline with its ORIGINAL (adapted)
estimate, through the same private client as the pre-adaptation model. Its predictions are compared with the logged
online ones (`control_*`: how far offline replay alone moves a prediction), and every adapted-vs-initial measure is
also given with both models re-simulated offline (`*_adapted_offline`), so that a difference attributed to adaptation
is not an artifact of offline re-simulation.
Decisions whose physical entries equal the first decision's use the same model in both (adapted=False); aggregate()
compares the adapted decisions only.

    envs/.maniskill/bin/python -I -m evo.world_model.oracle.counterfactual EPISODE_DIR [EPISODE_DIR ...]
        -> EPISODE_DIR/counterfactual.json"""

from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
from pathlib import Path

import numpy as np  # noqa: E402

from evo.sim2sim.push_object import judge as J  # noqa: E402
from evo.sim2sim.push_object import letters  # noqa: E402
from evo.world_model.oracle.matching import decisions  # noqa: E402
from evo.world_model.oracle.render_vis import M, dyaw, qyaw, xyyaw  # noqa: E402

PHYS = ("mu", "table_mu", "mass", "density_scale", "friction", "density", "fixed_dynamics")


def phys_of(e):
    """the physical entries of an estimate, by path"""
    out = {}

    def walk(x, path):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in PHYS:
                    out[path + (k,)] = v
                else:
                    walk(v, path + (k,))
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, path + (i,))

    walk(e, ())
    return out


def with_phys(e, ph):
    e = copy.deepcopy(e)
    for path, v in ph.items():
        x = e
        try:
            for p in path[:-1]:
                x = x[p]
            x[path[-1]] = v
        except (KeyError, IndexError, TypeError):
            pass
    return e


def spear(a, b):
    from scipy.stats import spearmanr

    if len(set(a)) < 2 or len(set(b)) < 2:
        return None
    return float(spearmanr(a, b).correlation)


def tolerances(shape, tg, thr):
    """the scene's shift (mm) and turn (deg) tolerances at coverage threshold thr, as in make_hard.tolerance"""
    area = letters.placed(shape, tg["xy_mm"], tg["yaw_deg"])

    def cov(dx, dy, dyaw):
        return letters.coverage(
            letters.placed(shape, np.asarray(tg["xy_mm"]) + [dx, dy], tg["yaw_deg"] + dyaw), area
        )

    def first(f, hi):
        lo = 0.0
        if f(hi) >= thr:
            return hi
        for _ in range(18):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) >= thr else (lo, mid)
        return hi

    shift = min(
        first(lambda r, t=t: cov(r * math.cos(t), r * math.sin(t), 0.0), 60.0)
        for t in np.linspace(0, 2 * math.pi, 16, endpoint=False)
    )
    turn = min(first(lambda r, s=s: cov(0.0, 0.0, s * r), 45.0) for s in (1.0, -1.0))
    return max(shift, 0.1), max(turn, 0.1)


def episode(out):
    from evo.world_model.client import WMClient

    out = Path(out)
    vis = pickle.load(open(out / "vis.pkl", "rb"))
    res = json.loads((out / "result.json").read_text())
    L = json.loads(Path(res["layout"]).read_text())
    shape, g = L["Object"]["shape"], L["Target"]
    sym = letters.SYMMETRY.get(shape["letter"], 1)
    gx = np.array(g["xy_mm"], float)
    tg = L["Scene"]["target"]
    area = letters.placed(shape, tg["xy_mm"], tg["yaw_deg"])
    # noqa: E731
    covf = lambda p: float(letters.coverage(letters.placed(shape, [p[0], p[1]], p[2]), area))
    s_tol, t_tol = tolerances(shape, tg, J.COVER_MIN)
    posef = lambda p: -(
        math.hypot(p[0] - tg["xy_mm"][0], p[1] - tg["xy_mm"][1]) / s_tol
        + dyaw(p[2], tg["yaw_deg"], sym) / t_tol
    )  # noqa: E731
    tr = json.loads((out / "object_track.json").read_text())["track"]
    o0 = L["Scene"]["object"]
    track = {0: (o0["xy_mm"][0], o0["xy_mm"][1], o0["yaw_deg"])}
    track.update({int(r[0]): (r[1], r[2], r[3]) for r in tr})
    ks = sorted(track)
    true_at = lambda k: track[max([j for j in ks if j <= k] or [0])]  # noqa: E731
    D = decisions(out)
    shadow = [json.loads(x) for x in (out / "shadow_log.jsonl").read_text().splitlines()]
    shadow = [x for x in shadow if "candidates" in x]
    V = vis["decisions"]
    first_est = next(
        (
            vis["resets"][v["reset"]]["estimate"]
            for i, v in enumerate(V)
            if (D[i]["status"] if i < len(D) else "") != "replay"
        ),
        None,
    )
    ph0 = phys_of(first_est) if first_est is not None else {}
    CUR = {}
    priv = WMClient(
        vis["world"],
        lambda: CUR["rs"],
        budget=dict(rollouts=10**7, sim_s=1e9, wall_s=1e9, lock_dynamics=False),
        task="push_object",
    )
    rows = []
    try:
        for i, v in enumerate(V):
            st = D[i]["status"] if i < len(D) else "unmatched"
            if st == "replay" or i >= len(shadow):
                continue
            r = vis["resets"][v["reset"]]
            if r.get("rs") is None or r.get("estimate") is None:
                continue
            adapted = phys_of(r["estimate"]) != ph0
            body = r["body"]
            t0 = true_at(v["k"])
            b0 = r["bodies"][body]
            O = np.linalg.inv(M(*t0)) @ M(b0["pos"][0], b0["pos"][1], qyaw(b0["quat"]))
            # noqa: E731
            mapT = lambda b: xyyaw(M(b["pos"][0], b["pos"][1], qyaw(b["quat"])) @ np.linalg.inv(O))
            C = shadow[i]["candidates"]
            n = min(len(C), len(v["outcomes"]))
            idx = [
                j
                for j in range(n)
                if v["outcomes"][j].get("ok")
                and C[j]["or_ok"]
                and (v["outcomes"][j].get("bodies") or {}).get(body)
            ]
            row = dict(
                decision=i,
                t_s=round(v["k"] * 0.04, 2),
                status=st,
                adapted=adapted,
                n=len(idx),
                executed=D[i].get("executed") if i < len(D) else None,
            )
            if len(idx) < 2:
                rows.append(row)
                continue
            pa = {j: mapT(v["outcomes"][j]["bodies"][body]) for j in idx}
            orc = {
                j: (
                    C[j]["oracle_end"]["p_mm"][0],
                    C[j]["oracle_end"]["p_mm"][1],
                    C[j]["oracle_end"]["yaw_deg"],
                )
                for j in idx
            }
            pc = dict(pa)
            po = None
            if adapted:
                CUR["rs"] = r["rs"]
                priv.wm_reset(
                    objects=r["objects"],
                    estimate=with_phys(r["estimate"], ph0),
                    absent=r["absent"],
                    settle_s=r["settle_s"],
                )
                q = priv.wm_simulate(
                    [v["candidates"][j] for j in idx],
                    horizon_s=v["horizon_s"],
                    settle_s=v["settle_s"],
                )
                pc = {
                    j: (
                        mapT(o["bodies"][body])
                        if o.get("ok") and body in (o.get("bodies") or {})
                        else None
                    )
                    for j, o in zip(idx, q)
                }
                # control: the ORIGINAL adapted estimate, re-simulated offline the same way
                CUR["rs"] = r["rs"]
                priv.wm_reset(
                    objects=r["objects"],
                    estimate=copy.deepcopy(r["estimate"]),
                    absent=r["absent"],
                    settle_s=r["settle_s"],
                )
                q2 = priv.wm_simulate(
                    [v["candidates"][j] for j in idx],
                    horizon_s=v["horizon_s"],
                    settle_s=v["settle_s"],
                )
                po = {
                    j: (
                        mapT(o["bodies"][body])
                        if o.get("ok") and body in (o.get("bodies") or {})
                        else None
                    )
                    for j, o in zip(idx, q2)
                }
            idx2 = [
                j for j in idx if pc.get(j) is not None and (po is None or po.get(j) is not None)
            ]
            if len(idx2) < 2:
                rows.append(row)
                continue
            dist = lambda p: -math.hypot(p[0] - gx[0], p[1] - gx[1])  # noqa: E731
            so, sa, sc = (
                [dist(orc[j]) for j in idx2],
                [dist(pa[j]) for j in idx2],
                [dist(pc[j]) for j in idx2],
            )
            bo, ba, bc = (
                idx2[int(np.argmax(so))],
                idx2[int(np.argmax(sa))],
                idx2[int(np.argmax(sc))],
            )
            ea = [math.hypot(pa[j][0] - orc[j][0], pa[j][1] - orc[j][1]) for j in idx2]
            ec = [math.hypot(pc[j][0] - orc[j][0], pc[j][1] - orc[j][1]) for j in idx2]
            ya = [dyaw(pa[j][2], orc[j][2], sym) for j in idx2]
            yc = [dyaw(pc[j][2], orc[j][2], sym) for j in idx2]
            row.update(
                err_mm_adapted=float(np.median(ea)),
                err_mm_pre=float(np.median(ec)),
                err_deg_adapted=float(np.median(ya)),
                err_deg_pre=float(np.median(yc)),
                spearman_adapted=spear(sa, so),
                spearman_pre=spear(sc, so),
                top1_adapted=ba == bo,
                top1_pre=bc == bo,
                choice_differs=ba != bc,
                regret_mm_adapted=dist(orc[bo]) - dist(orc[ba]),
                regret_mm_pre=dist(orc[bo]) - dist(orc[bc]),
            )
            if po is not None:
                ctl_mm = [math.hypot(po[j][0] - pa[j][0], po[j][1] - pa[j][1]) for j in idx2]
                ctl_deg = [dyaw(po[j][2], pa[j][2], sym) for j in idx2]
                so_ = [dist(po[j]) for j in idx2]
                bo_ = idx2[int(np.argmax(so_))]
                row.update(
                    control_mm_median=float(np.median(ctl_mm)),
                    control_mm_max=float(np.max(ctl_mm)),
                    control_deg_median=float(np.median(ctl_deg)),
                    control_deg_max=float(np.max(ctl_deg)),
                    control_choice_same=bo_ == ba,
                    err_mm_adapted_offline=float(
                        np.median(
                            [math.hypot(po[j][0] - orc[j][0], po[j][1] - orc[j][1]) for j in idx2]
                        )
                    ),
                    err_deg_adapted_offline=float(
                        np.median([dyaw(po[j][2], orc[j][2], sym) for j in idx2])
                    ),
                    spearman_adapted_offline=spear(so_, so),
                    top1_adapted_offline=bo_ == bo,
                    choice_differs_offline=bo_ != bc,
                    regret_mm_adapted_offline=dist(orc[bo]) - dist(orc[bo_]),
                )
            ex = row["executed"]
            if ex in idx2:
                row.update(
                    exec_err_mm_adapted=math.hypot(pa[ex][0] - orc[ex][0], pa[ex][1] - orc[ex][1]),
                    exec_err_mm_pre=math.hypot(pc[ex][0] - orc[ex][0], pc[ex][1] - orc[ex][1]),
                )
            # orientation-aware objectives (the positional fields above are unchanged)
            for name, fn in (("cov", covf), ("pose", posef)):
                o_, a_, c_ = (
                    [fn(orc[j]) for j in idx2],
                    [fn(pa[j]) for j in idx2],
                    [fn(pc[j]) for j in idx2],
                )
                bo_, ba_, bc_ = int(np.argmax(o_)), int(np.argmax(a_)), int(np.argmax(c_))
                row.update(
                    {
                        f"{name}_informative": len({round(v, 6) for v in o_}) > 1,
                        f"{name}_err_adapted": float(
                            np.median([abs(x - y) for x, y in zip(a_, o_)])
                        ),
                        f"{name}_err_pre": float(np.median([abs(x - y) for x, y in zip(c_, o_)])),
                        f"spearman_{name}_adapted": spear(a_, o_),
                        f"spearman_{name}_pre": spear(c_, o_),
                        f"top1_{name}_adapted": ba_ == bo_ or o_[ba_] == o_[bo_],
                        f"top1_{name}_pre": bc_ == bo_ or o_[bc_] == o_[bo_],
                        f"choice_differs_{name}": idx2[ba_] != idx2[bc_],
                        f"regret_{name}_adapted": o_[bo_] - o_[ba_],
                        f"regret_{name}_pre": o_[bo_] - o_[bc_],
                    }
                )
                if ex in idx2:
                    row[f"regret_{name}_executed"] = o_[bo_] - o_[idx2.index(ex)]
            if "cov_informative" in row:
                row["tolerances"] = dict(
                    shift_mm=round(s_tol, 2), turn_deg=round(t_tol, 2), cover_min=J.COVER_MIN
                )
            rows.append(row)
    finally:
        priv.close()
    summ = dict(
        scene=Path(res["layout"]).stem,
        success=res.get("success"),
        decisions=len(rows),
        adapted_decisions=sum(1 for r in rows if r["adapted"]),
        rows=rows,
    )
    (out / "counterfactual.json").write_text(json.dumps(summ, indent=1, default=float))
    return summ


def aggregate(dirs):
    R = [
        r
        for d in dirs
        if (Path(d) / "counterfactual.json").exists()
        for r in json.loads((Path(d) / "counterfactual.json").read_text())["rows"]
    ]
    A = [r for r in R if r.get("adapted") and "err_mm_adapted" in r]
    f = lambda k, g=np.median: (
        round(float(g([r[k] for r in A if r.get(k) is not None])), 3)
        if any(r.get(k) is not None for r in A)
        else None
    )  # noqa: E731
    scenes = sorted({Path(d).name for d in dirs if (Path(d) / "counterfactual.json").exists()})
    sc_used = sorted(
        {
            Path(d).name
            for d in dirs
            if (Path(d) / "counterfactual.json").exists()
            and any(
                r.get("adapted") and "err_mm_adapted" in r
                for r in json.loads((Path(d) / "counterfactual.json").read_text())["rows"]
            )
        }
    )
    C = [r for r in A if "control_mm_median" in r]
    g = lambda k, fn=np.median: (
        round(float(fn([r[k] for r in C if r.get(k) is not None])), 3)
        if any(r.get(k) is not None for r in C)
        else None
    )  # noqa: E731
    return dict(
        scenes=len(scenes),
        scenes_with_compared_decisions=len(sc_used),
        decisions=len(R),
        adapted_decisions_compared=len(A),
        offline_control=dict(
            decisions=len(C),
            median_mm=g("control_mm_median"),
            p90_of_decision_max_mm=g("control_mm_max", lambda v: np.percentile(v, 90)),
            median_deg=g("control_deg_median"),
            same_choice_share=g("control_choice_same", np.mean),
            err_mm_adapted_offline=g("err_mm_adapted_offline"),
            err_deg_adapted_offline=g("err_deg_adapted_offline"),
            spearman_adapted_offline=g("spearman_adapted_offline"),
            top1_adapted_offline=g("top1_adapted_offline", np.mean),
            choice_differs_offline=g("choice_differs_offline", np.mean),
            mean_regret_mm_adapted_offline=g("regret_mm_adapted_offline", np.mean),
        ),
        median_err_mm=dict(adapted=f("err_mm_adapted"), pre_adaptation=f("err_mm_pre")),
        median_err_deg=dict(adapted=f("err_deg_adapted"), pre_adaptation=f("err_deg_pre")),
        executed_err_mm=dict(adapted=f("exec_err_mm_adapted"), pre_adaptation=f("exec_err_mm_pre")),
        share_lower_error_with_adaptation=round(
            float(np.mean([r["err_mm_adapted"] < r["err_mm_pre"] for r in A])), 3
        )
        if A
        else None,
        spearman_median=dict(adapted=f("spearman_adapted"), pre_adaptation=f("spearman_pre")),
        top1_with_oracle=dict(
            adapted=f("top1_adapted", np.mean), pre_adaptation=f("top1_pre", np.mean)
        ),
        common_objective_choice_differs=f("choice_differs", np.mean),
        mean_regret_mm=dict(
            adapted=f("regret_mm_adapted", np.mean), pre_adaptation=f("regret_mm_pre", np.mean)
        ),
        **{f"objective_{name}": objective(A, name) for name in ("cov", "pose")},
    )


def objective(A, name):
    """ranking, choice and regret under an orientation-aware objective (coverage, or the tolerance-normalized pose)"""
    B = [r for r in A if f"{name}_informative" in r]
    I = [r for r in B if r[f"{name}_informative"]]

    def g(k, fn=np.median, rows=None):
        v = [r[k] for r in (I if rows is None else rows) if r.get(k) is not None]
        return round(float(fn(v)), 4) if v else None

    return dict(
        decisions=len(B),
        informative=len(I),
        prediction_err_median=dict(
            adapted=g(f"{name}_err_adapted", rows=B), pre_adaptation=g(f"{name}_err_pre", rows=B)
        ),
        spearman_median=dict(
            adapted=g(f"spearman_{name}_adapted"), pre_adaptation=g(f"spearman_{name}_pre")
        ),
        top1_with_oracle=dict(
            adapted=g(f"top1_{name}_adapted", np.mean),
            pre_adaptation=g(f"top1_{name}_pre", np.mean),
        ),
        choice_differs=g(f"choice_differs_{name}", np.mean),
        mean_regret=dict(
            adapted=g(f"regret_{name}_adapted", np.mean),
            pre_adaptation=g(f"regret_{name}_pre", np.mean),
            executed=g(f"regret_{name}_executed", np.mean),
        ),
        units="coverage share"
        if name == "cov"
        else "tolerance units (distance/shift tolerance + |yaw error|/turn tolerance)",
    )


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Counterfactual re-simulation of recorded decision states with the initial and the fitted "
        "parameters (episodes rerun with evo.world_model.oracle.visual_episode) -> EPISODE_DIR/counterfactual.json."
    )
    ap.add_argument(
        "episodes",
        nargs="+",
        metavar="EPISODE_DIR",
        help="a visual_episode output folder (vis.pkl)",
    )
    for d in ap.parse_args(argv).episodes:
        s = episode(d)
        print(
            "COUNTERFACTUAL",
            json.dumps({k: s[k] for k in ("scene", "success", "decisions", "adapted_decisions")}),
            flush=True,
        )


if __name__ == "__main__":
    main()
