"""The candidate-ranking and regret diagnostics (evaluator side, never shown to an agent).

Shadow episodes (variants shadow, shadow_locked): every decision's candidates were predicted by the program's own world
model (which chose) and by the oracle (privately, from the true state). Both predictions are scored by the SAME
functions: (a) the true coverage of the marked area by the object at the predicted pose (the target's letter and area,
push_object.letters.coverage), (b) the negative distance from the predicted position to the area's centre.
Oracle-MPC episodes (variants oracle, oracle_locked): the program chose among the oracle's predictions; the oracle's
true outcome of every candidate is in oracle_log.jsonl.

Regrets, all measured on the TRUE coverage (the oracle's outcome) of the candidates of one decision:
  prediction regret  (shadow)  best true coverage minus that of the candidate the common objective picks from the
                               program's OWN predictions: what the simulator's errors cost, with the objective fixed
  program regret     (shadow)  minus that of the candidate the program actually executed: its own objective AND its
                               own simulator
  objective regret   (oracle)  minus that of the candidate the program executed when its predictions were the oracle's:
                               what its own objective costs, with prediction errors removed
The executed candidate comes from matching.py; ambiguous and unmatched decisions are counted, never assigned.

    .venv/bin/python -I -m evo.world_model.oracle.ranking ROOT   -> ROOT/summary/ranking.{md,json}"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np  # noqa: E402

from evo.sim2sim.push_object import letters  # noqa: E402
from evo.world_model.oracle.matching import decisions  # noqa: E402


def coverage(shape, area_parts, p):
    return float(letters.coverage(letters.placed(shape, p["p_mm"][:2], p["yaw_deg"]), area_parts))


def violated(v):
    return bool(v) and any(bool(x) for x in v.values())


def spearman(a, b):
    from scipy.stats import spearmanr

    if len(set(a)) < 2 or len(set(b)) < 2:
        return None
    return float(spearmanr(a, b).correlation)


def scene_of(d):
    res = json.loads((Path(d) / "result.json").read_text())
    L = json.loads(Path(res["layout"]).read_text())
    g = L["Target"]
    return (
        L["Object"]["shape"],
        letters.placed(g["shape"], g["xy_mm"], g["yaw_deg"]),
        np.array(g["xy_mm"], float),
    )


def shadow_episode(d):
    d = Path(d)
    f = d / "shadow_log.jsonl"
    if not f.exists():
        return []
    shape, area, gx = scene_of(d)
    decs = decisions(d)
    out = []
    for k, ln in enumerate(f.read_text().splitlines()):
        r = json.loads(ln)
        if "candidates" not in r:
            continue
        status = decs[k]["status"] if k < len(decs) else "unmatched"
        if status == "replay":
            continue
        C = r["candidates"]
        ok = [i for i, c in enumerate(C) if c["mj_ok"] and c["or_ok"] and c["mj_end_true_frame"]]
        row = dict(
            t=r["robot_steps"] * 0.04,
            n=len(C),
            valid=len(ok),
            status=status,
            adapted=bool(r.get("dyn_changes_since_first_build")),
        )
        if len(ok) >= 2:
            # (a candidate that breaks the judge's rules in the oracle (gripped, lifted, pressed) fails: true coverage 0, and
            # it is no candidate for the distance; the common objective sees what the program's own simulator predicts: its grips)
            bad = [violated(C[i].get("oracle_violation")) for i in ok]
            mj = [
                0.0 if C[i].get("mj_gripped") else coverage(shape, area, C[i]["mj_end_true_frame"])
                for i in ok
            ]
            orc = [0.0 if b else coverage(shape, area, C[i]["oracle_end"]) for i, b in zip(ok, bad)]
            mjd = [
                -1e9
                if C[i].get("mj_gripped")
                else -float(np.linalg.norm(np.array(C[i]["mj_end_true_frame"]["p_mm"][:2]) - gx))
                for i in ok
            ]
            ord_ = [
                -1e9 if b else -float(np.linalg.norm(np.array(C[i]["oracle_end"]["p_mm"][:2]) - gx))
                for i, b in zip(ok, bad)
            ]
            row.update(violating=sum(bad), pick_violates_prediction=bad[int(np.argmax(mj))])
            tr = [
                float(
                    np.linalg.norm(
                        np.array(C[i]["mj_end_true_frame"]["p_mm"][:2])
                        - np.array(C[i]["oracle_end"]["p_mm"][:2])
                    )
                )
                for i in ok
            ]
            rot = [
                abs(
                    (C[i]["mj_end_true_frame"]["yaw_deg"] - C[i]["oracle_end"]["yaw_deg"] + 180)
                    % 360
                    - 180
                )
                for i in ok
            ]
            b_or, b_mj, bd_or, bd_mj = (
                int(np.argmax(orc)),
                int(np.argmax(mj)),
                int(np.argmax(ord_)),
                int(np.argmax(mjd)),
            )
            ex = decs[k]["executed"] if (k < len(decs) and status == "matched") else None
            chosen = ok.index(ex) if ex in ok else None
            legal = [j for j in range(len(ok)) if not bad[j]]
            dreg = lambda j: None if (not legal or bad[j]) else ord_[bd_or] - ord_[j]  # noqa: E731
            row.update(
                spearman=spearman(mj, orc),
                top1=b_or == b_mj,
                regret_prediction=orc[b_or] - orc[b_mj],
                regret_program=None if chosen is None else orc[b_or] - orc[chosen],
                program_violates=None if chosen is None else bad[chosen],
                informative=max(orc) - min(orc) > 0.01,
                spearman_dist=spearman([mjd[j] for j in legal], [ord_[j] for j in legal])
                if len(legal) >= 2
                else None,
                top1_dist=bd_or == bd_mj,
                regret_dist_mm=dreg(bd_mj),
                regret_program_dist_mm=None if chosen is None else dreg(chosen),
                trans_err_mm=float(np.median(tr)),
                rot_err_deg=float(np.median(rot)),
                best_cov=orc[b_or],
            )
        out.append(row)
    return out


def oracle_episode(d):
    d = Path(d)
    f = d / "oracle_log.jsonl"
    if not f.exists():
        return []
    decs = decisions(d)
    _, _, gx = scene_of(d)
    recs = [json.loads(x) for x in f.read_text().splitlines()]
    recs = [r for r in recs if r.get("op") == "decision"]
    out = []
    for k, r in enumerate(recs):
        status = decs[k]["status"] if k < len(decs) else "unmatched"
        if status == "replay":
            continue
        vio = r.get("oracle_violation") or [None] * r["n"]
        cov = [
            (0.0 if violated(v) else c) if (c is not None and o) else None
            for c, o, v in zip(r["oracle_coverage"], r["ok"], vio)
        ]
        valid = [i for i, c in enumerate(cov) if c is not None]
        row = dict(
            t=r["robot_steps"] * 0.04,
            n=r["n"],
            valid=len(valid),
            status=status,
            adapted=bool(r.get("dyn_changes_since_first_build")),
        )
        ex = decs[k]["executed"] if (k < len(decs) and status == "matched") else None
        if len(valid) >= 2 and ex in valid:
            best = max(cov[i] for i in valid)
            dist = {
                i: -float(np.linalg.norm(np.array(r["oracle_end"][i]["p_mm"][:2]) - gx))
                for i in valid
                if not violated(vio[i])
            }
            row.update(
                regret_objective=best - cov[ex],
                best_cov=best,
                informative=best - min(cov[i] for i in valid) > 0.01,
                objective_violates=violated(vio[ex]),
                violating=sum(1 for i in valid if violated(vio[i])),
                regret_objective_dist_mm=(max(dist.values()) - dist[ex]) if ex in dist else None,
            )
        out.append(row)
    return out


def table(rows):
    L = [
        "# Candidate ranking and regret under the oracle (true coverage of the marked area)",
        "",
        "Decisions: matched / ambiguous / unmatched / nothing executed (oracle/matching.py; only matched decisions give a "
        "program or objective regret; ambiguous and unmatched ones are never assigned). Informative: decisions whose "
        "candidates' true coverages differ by more than 0.01 (elsewhere coverage regret is 0 by construction). "
        "Rows '[adapted]' / '[not adapted]': decisions after / before the program's first change of its model's dynamics "
        "since the episode's first build.",
        "",
        "Regrets (true coverage, 0-1; distance in mm): prediction = common objective on the program's own predictions "
        "(the simulator's cost); program = the candidate the program executed with its own simulator and objective; "
        "objective = the candidate it executed when its predictions were the oracle's (its objective's cost). A candidate "
        "that breaks the judge's rules in the oracle's rollout (grips, lifts or presses the object) is a failure: true "
        "coverage 0, never the best for the distance; 'picks violating' counts executed (or, for prediction, commonly "
        "picked) candidates that broke them.",
        "",
        "| program / variant | decisions | matched | ambiguous | unmatched | nothing exec. | informative | picks violating (pred. / program / objective) | coverage Spearman (median) | top-1 | prediction regret | program regret | objective regret | distance Spearman | top-1 | prediction regret mm | program regret mm | objective regret mm | trans. err mm (median) | rot. err deg (median) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    ext = {}
    for k, v in rows.items():
        ext[k] = v
        if any(x.get("adapted") for x in v):
            ext[k + " [adapted]"] = [x for x in v if x.get("adapted")]
            ext[k + " [not adapted]"] = [x for x in v if not x.get("adapted")]
    for k, v in sorted(ext.items()):
        if not v:
            continue
        st = lambda s: sum(1 for x in v if x["status"] == s)  # noqa: E731

        def med(key, f=np.median):
            x = [r[key] for r in v if r.get(key) is not None]
            return f"{f(x):.3f}" if x else "-"

        L.append(
            f"| {k} | {len(v)} | {st('matched')} ({100 * st('matched') / len(v):.0f}%) | {st('ambiguous')} | {st('unmatched')} | {st('nothing executed')} | "
            f"{sum(1 for x in v if x.get('informative'))} | "
            f"{sum(1 for x in v if x.get('pick_violates_prediction'))} / {sum(1 for x in v if x.get('program_violates'))} / {sum(1 for x in v if x.get('objective_violates'))} | "
            f"{med('spearman')} | {med('top1', np.mean)} | {med('regret_prediction', np.mean)} | {med('regret_program', np.mean)} | "
            f"{med('regret_objective', np.mean)} | {med('spearman_dist')} | {med('top1_dist', np.mean)} | {med('regret_dist_mm', np.mean)} | "
            f"{med('regret_program_dist_mm', np.mean)} | {med('regret_objective_dist_mm', np.mean)} | {med('trans_err_mm')} | {med('rot_err_deg')} |"
        )
    return L


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Candidate-ranking and regret diagnostics of shadow and Oracle-MPC episodes below ROOT "
        "-> ROOT/summary/ranking.{md,json}."
    )
    ap.add_argument(
        "root",
        help="an evaluation folder holding shadow or oracle variants (oracle.evaluate --out)",
    )
    root = Path(ap.parse_args(argv).root)
    if not root.is_dir():
        ap.error(f"{root}: not a folder")
    rows = {}
    for res in sorted(root.rglob("result.json")):
        parts = res.relative_to(root).parts
        key = "/".join(parts[:-2]) or root.name
        if any(p.startswith("shadow") for p in parts):
            rows.setdefault(key, []).extend(shadow_episode(res.parent))
        elif any(p.startswith("oracle") for p in parts):
            rows.setdefault(key, []).extend(oracle_episode(res.parent))
    L = table(rows)
    out = root / "summary"
    out.mkdir(parents=True, exist_ok=True)
    (out / "ranking.md").write_text("\n".join(L) + "\n")
    (out / "ranking.json").write_text(json.dumps(rows, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
