"""Held-out results across runs, from experiment roots evaluated with `launch evaluate`.

Per condition: the success rates (mean and sample standard deviation over runs), the cost, the
session's wall time and its simulator episodes.

    python -m evo.sim2sim.aggregate ROOT[=LABEL] ... [--select FILE.json] [--out DIR]

Every session of every root is a run, unless --select names the runs: {"GROUP":
["ROOT_LABEL/SESSION", ...], ...}. A root given with a LABEL (ROOT=B-1000) is one group of that
name, whatever its sessions' conditions; without one, a session's group is its condition (a root's
label in --select is its folder's name unless given). Overall is over ID, OOD-visual and OOD-spatial
(70 scenes); the stress splits (dimensions, physics) are reported apart, as in the report's Table
1."""

import argparse
import json
import statistics
from pathlib import Path

COLUMNS = dict(
    overall=("test_id", "ood_appearance", "ood_mirrored"),
    id=("test_id",),
    ood_visual=("ood_appearance",),
    ood_spatial=("ood_mirrored",),
    ood=("ood_appearance", "ood_mirrored"),
    stress=("ood_dimensions", "ood_physics"),
)


def runs(roots):
    """-> [dict(root, label, session, condition, manifest, splits)] for every session with a
    manifest."""
    out = []
    for spec in roots:
        path, _, label = spec.partition("=")
        R = Path(path)
        summary = (
            json.loads((R / "final_eval" / "summary.json").read_text())
            if (R / "final_eval" / "summary.json").exists()
            else {}
        )
        for m in sorted((R / "sessions").glob("*/manifest.json")):
            man = json.loads(m.read_text())
            out.append(
                dict(
                    root=str(R),
                    label=label or R.name,
                    labelled=bool(label),
                    session=m.parent.name,
                    condition=man["condition"],
                    manifest=man,
                    splits=(summary.get(m.parent.name) or {}).get("splits") or {},
                )
            )
    return out


def rate(run, splits):
    s = run["splits"]
    if not all(k in s for k in splits):
        return None
    return 100.0 * sum(s[k]["successes"] for k in splits) / sum(s[k]["episodes"] for k in splits)


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return dict(
        mean=round(statistics.mean(xs), 1),
        sd=round(statistics.stdev(xs), 1) if len(xs) > 1 else 0.0,
        n=len(xs),
    )


def table(all_runs, select=None):
    groups = {}
    for r in all_runs:
        name = f"{r['label']}/{r['session']}"
        if select is not None:
            for g, members in select.items():
                if name in members:
                    groups.setdefault(g, []).append(r)
        else:
            groups.setdefault(r["label"] if r["labelled"] else r["condition"], []).append(r)
    out = {}
    for g, rs in sorted(groups.items()):
        m = [r["manifest"] for r in rs]
        out[g] = dict(
            runs=[f"{r['label']}/{r['session']}" for r in rs],
            **{c: mean_sd([rate(r, s) for r in rs]) for c, s in COLUMNS.items()},
            cost_usd=mean_sd([(x.get("cost") or {}).get("total_usd") for x in m]),
            wall_min=mean_sd(
                [x["wall_s"] / 60 if x.get("wall_s") is not None else None for x in m]
            ),
            practice_episodes=mean_sd([x.get("practice_episodes") for x in m]),
            simulator_episodes=mean_sd(
                [(x.get("practice_episodes") or 0) + (x.get("validation_jobs") or 0) for x in m]
            ),
            target_interactions=mean_sd([x.get("target_interactions") for x in m]),
        )
    return out


def markdown(t):
    def f(v):
        return "-" if v is None else f"{v['mean']:.1f} ± {v['sd']:.1f}"

    lines = [
        "| group | runs | overall (70) | ID (30) | OOD-visual (10) | OOD-spatial (30) | stress "
        "(20) | cost $ | time min | practice episodes |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for g, r in t.items():
        lines.append(
            f"| {g} | {len(r['runs'])} | {f(r['overall'])} | {f(r['id'])} | {f(r['ood_visual'])} "
            f"| {f(r['ood_spatial'])} | {f(r['stress'])} | "
            f"{f(r['cost_usd'])} | {f(r['wall_min'])} | {f(r['practice_episodes'])} |"
        )
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--select")
    ap.add_argument("--out")
    a = ap.parse_args()
    t = table(runs(a.roots), json.loads(Path(a.select).read_text()) if a.select else None)
    print(markdown(t))
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "aggregate.json").write_text(json.dumps(t, indent=1))
        (Path(a.out) / "aggregate.md").write_text(markdown(t))


if __name__ == "__main__":
    main()
