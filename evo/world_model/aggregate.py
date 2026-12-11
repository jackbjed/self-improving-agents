"""Summaries of held-out evaluations (evo.world_model.evaluate's folders: OUT/[<split>/]<group>/<name>/<variant>/ep_NN/),
every judged episode counted, harness failures listed.

    python -I -m evo.world_model.aggregate OUT [--out OUT/summary]

Per split, condition (root/session) and variant: successes (Wilson 95%), mean final coverage and pose errors
(push_object), robot and wall-clock time, and the world model's use: episodes that called it, rollouts, simulated
seconds, its computing time, exact replays of executed actions, changes of the model's dynamics within the episode.
Then every pair of conditions on the SAME scenes: exact sign test on discordant pairs."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The Wilson score interval of k successes in n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def sign_test(a: int, b: int) -> float:
    """Exact two-sided binomial test of a vs b discordant counts (McNemar's exact test)."""
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2**n
    return min(1.0, 2 * p)


def rows(root: str | Path) -> list[dict]:
    R = []
    for f in sorted(Path(root).rglob("ep_*/result.json")):
        parts = f.relative_to(root).parts  # [split,] root, session, variant, ep, result.json
        if len(parts) == 5:
            parts = (Path(root).name,) + parts
        if len(parts) != 6:
            continue
        r = json.loads(f.read_text())
        wm = r.get("world_model") or {}
        from evo.world_model import decisions

        dec = decisions.episode(f.parent)
        R.append(
            dict(
                split=parts[0],
                cond=f"{parts[1]}/{parts[2]}",
                variant=parts[3],
                ep=parts[4],
                success=bool(r.get("success")),
                coverage=r.get("final_coverage"),
                pos_err=r.get("final_position_error_mm"),
                yaw_err=r.get("final_yaw_error_deg"),
                robot_s=r.get("robot_s"),
                wall_s=r.get("wall_s"),
                harness=r.get("harness_error"),
                wm_used=bool(wm.get("resets") or wm.get("simulate_calls")),
                rollouts=wm.get("rollouts", 0),
                sim_s=wm.get("sim_s", 0.0),
                wm_wall_s=wm.get("wall_s", 0.0),
                replays=wm.get("replays", 0),
                dyn_changes=wm.get("dynamics_changes", 0),
                notes=wm.get("notes", 0),
                disabled=bool(wm.get("disabled")),
                **{"d_" + k: v for k, v in dec.items() if k != "changes"},
                changes=dec.get("changes"),
            )
        )
    return R


def mean(v: list) -> float:
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else float("nan")


def report(root: str | Path) -> tuple[str, list[dict]]:
    R = rows(root)
    L = [f"# Held-out evaluation: {root}", "", f"{len(R)} judged episodes.", ""]
    for split in sorted({r["split"] for r in R}):
        S = [r for r in R if r["split"] == split]
        L += [
            f"## {split}",
            "",
            "| condition | variant | n | success | 95% CI | coverage | pos err mm | yaw err deg | robot s | wall s | episodes using the model | rollouts | sim s | model s | replays | dynamics changes |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for c, v in sorted({(r["cond"], r["variant"]) for r in S}):
            e = [r for r in S if r["cond"] == c and r["variant"] == v]
            k, n = sum(r["success"] for r in e), len(e)
            lo, hi = wilson(k, n)
            L.append(
                f"| {c} | {v} | {n} | {k}/{n} = {100 * k / n:.0f}% | {100 * lo:.0f}-{100 * hi:.0f} | {mean([r['coverage'] for r in e]):.3f} | "
                f"{mean([r['pos_err'] for r in e]):.0f} | {mean([abs(r['yaw_err']) if r['yaw_err'] is not None else None for r in e]):.0f} | "
                f"{mean([r['robot_s'] for r in e]):.1f} | {mean([r['wall_s'] for r in e]):.0f} | {sum(r['wm_used'] for r in e)}/{n} | "
                f"{mean([r['rollouts'] for r in e]):.0f} | {mean([r['sim_s'] for r in e]):.0f} | {mean([r['wm_wall_s'] for r in e]):.0f} | "
                f"{mean([r['replays'] for r in e]):.1f} | {mean([r['dyn_changes'] for r in e]):.1f} |"
            )
        L += [
            "",
            "What the programs did with their world model (means per episode):",
            "",
            "| condition | variant | decisions | candidates per decision | followed | predictive | chosen not cand. 0 | noted chosen != nominal | replan interval s | replays | past resets | probes noted | dynamics changes | refused changes |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for c, v in sorted({(r["cond"], r["variant"]) for r in S}):
            e = [r for r in S if r["cond"] == c and r["variant"] == v]
            L.append(
                f"| {c} | {v} | {mean([r['d_decisions'] for r in e]):.1f} | {mean([r['d_candidates_mean'] for r in e]):.1f} | {mean([r['d_followed'] for r in e]):.1f} | "
                f"{mean([r['d_predictive'] for r in e]):.1f} | {mean([r['d_chosen_not_first'] for r in e]):.1f} | {mean([r['d_chosen_not_nominal'] for r in e]):.1f} | "
                f"{mean([r['d_replan_interval_s'] for r in e]):.1f} | {mean([r['d_replays'] for r in e]):.1f} | {mean([r['d_past_resets'] for r in e]):.1f} | "
                f"{mean([r['d_probes'] for r in e]):.1f} | {mean([r['d_dynamics_changes'] for r in e]):.1f} | {mean([r['d_refused_dynamics'] for r in e]):.1f} |"
            )
        keys = sorted({(r["cond"], r["variant"]) for r in S})
        L += [
            "",
            "| A | B | pairs | both | only A | only B | sign test p |",
            "|---|---|---|---|---|---|---|",
        ]
        for a, b in itertools.combinations(keys, 2):
            A = {r["ep"]: r["success"] for r in S if (r["cond"], r["variant"]) == a}
            B = {r["ep"]: r["success"] for r in S if (r["cond"], r["variant"]) == b}
            ks = sorted(set(A) & set(B))
            oa = sum(A[x] and not B[x] for x in ks)
            ob = sum(B[x] and not A[x] for x in ks)
            L.append(
                f"| {a[0]} {a[1]} | {b[0]} {b[1]} | {len(ks)} | {sum(A[x] and B[x] for x in ks)} | {oa} | {ob} | {sign_test(oa, ob):.3f} |"
            )
        L.append("")
    bad = [r for r in R if r["harness"]]
    if bad:
        L += ["## Harness failures", ""] + [
            f"- {r['split']} {r['cond']} {r['variant']} {r['ep']}: {str(r['harness'])[:150]}"
            for r in bad
        ]
    return "\n".join(L) + "\n", R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out")
    a = ap.parse_args()
    text, R = report(a.root)
    out = Path(a.out or Path(a.root) / "summary")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text(text)
    (out / "episodes.json").write_text(json.dumps(R, indent=1))
    print(text)
