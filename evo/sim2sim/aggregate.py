"""Held-out results across runs, from experiment roots evaluated with `launch evaluate`.

Per condition: the success rates (mean and sample standard deviation over runs), the cost, the
session's wall time and its simulator episodes.

    python -m evo.sim2sim.aggregate ROOT[=LABEL] ... [--select FILE.json] [--out DIR]
        [--count-harness-failures]

Every session of every root is a run, unless --select names the runs: {"GROUP":
["ROOT_LABEL/SESSION", ...], ...}. A root given with a LABEL (ROOT=B-1000) is one group of that
name, whatever its sessions' conditions; without one, a session's group is its condition (a root's
label in --select is its folder's name unless given). Overall is over ID, OOD-visual and OOD-spatial
(70 scenes in the report's setting); the stress splits (dimensions, physics) are reported apart, as
in the report's Table 3.

Every cell says how many runs it is over (n): a run that was not evaluated on all of a column's
splits is not in that column. The standard deviation is given from two runs on.

No table is made (Refused; the command exits with status 1) when a root is given more than once,
when --select names a run that was not found, a name that more than one run carries or the same run
twice in a group, when the runs of a column were evaluated on different numbers of episodes, or when
an evaluation is invalid: some of its episodes ended on a harness failure (launch.ending), which
says nothing about the program. Such an evaluation is to be run again (launch evaluate does it).
--count-harness-failures makes the table all the same, with those episodes counted as failures and
their number under the table."""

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


class Refused(Exception):
    """The records cannot be aggregated as they are."""


def runs(roots):
    """-> [dict(root, label, session, condition, manifest, splits)] for every session with a
    manifest. A root is given once: its runs would be counted twice otherwise."""
    given = [str(Path(spec.partition("=")[0]).resolve()) for spec in roots]
    twice = sorted({p for p in given if given.count(p) > 1})
    if twice:
        raise Refused(f"a root is given more than once: {', '.join(twice)}")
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


def name(run):
    return f"{run['label']}/{run['session']}"


def harness_failures(split):
    """The episodes of an evaluated split that ended on a harness failure, not on the program."""
    return int((split.get("endings") or {}).get("harness_failure") or 0)


def rate(run, splits):
    """The run's success rate (%) over the splits; None if it was not evaluated on all of them."""
    s = run["splits"]
    if not all(k in s for k in splits):
        return None
    return 100.0 * sum(s[k]["successes"] for k in splits) / sum(s[k]["episodes"] for k in splits)


def mean_sd(xs):
    """-> dict(mean, sd, n) of the values that are not None (sd: None for one value), or None."""
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return dict(
        mean=round(statistics.mean(xs), 1),
        sd=round(statistics.stdev(xs), 1) if len(xs) > 1 else None,
        n=len(xs),
    )


def grouped(all_runs, select=None):
    """-> {group: its runs}, by --select's lists or by label / condition. A name in --select is
    that of one run, and a group lists it once."""
    groups = {}
    if select is None:
        for r in all_runs:
            groups.setdefault(r["label"] if r["labelled"] else r["condition"], []).append(r)
        return groups
    found = {}
    for r in all_runs:
        found.setdefault(name(r), []).append(r)
    named = {n for members in select.values() for n in members}
    missing = sorted(named - set(found))
    if missing:
        raise Refused(
            f"--select names runs that were not found: {', '.join(missing)} "
            f"(there are: {', '.join(sorted(found))})"
        )
    ambiguous = [
        f"{n} (in {', '.join(r['root'] for r in found[n])})"
        for n in sorted(named)
        if len(found[n]) > 1
    ]
    if ambiguous:
        raise Refused(
            f"--select names runs that more than one root holds: {'; '.join(ambiguous)}. "
            "Give these roots labels that differ (ROOT=LABEL)."
        )
    repeated = [
        f"{n} in {g}"
        for g, members in select.items()
        for n in sorted(set(members))
        if members.count(n) > 1
    ]
    if repeated:
        raise Refused(f"--select names a run more than once in a group: {'; '.join(repeated)}")
    return {g: [found[n][0] for n in members] for g, members in select.items()}


def episodes(rs):
    """-> {column: the episodes a run was evaluated on}, the same for every run in the column."""
    out = {}
    for c, splits in COLUMNS.items():
        counts = {}
        for r in rs:
            if all(k in r["splits"] for k in splits):
                counts.setdefault(sum(r["splits"][k]["episodes"] for k in splits), []).append(r)
        if len(counts) > 1:
            raise Refused(
                f"the runs were evaluated on different numbers of episodes in the column {c}: "
                + "; ".join(
                    f"{n} episodes: {', '.join(name(r) for r in members)}"
                    for n, members in sorted(counts.items())
                )
            )
        out[c] = next(iter(counts), None)
    return out


def table(all_runs, select=None, count_harness_failures=False):
    groups = grouped(all_runs, select)
    rs = [r for members in groups.values() for r in members]
    invalid = [
        f"{name(r)} {k}: {harness_failures(s)} of {s['episodes']} episodes"
        for r in rs
        for k, s in r["splits"].items()
        if harness_failures(s)
    ]
    if invalid and not count_harness_failures:
        raise Refused(
            "invalid evaluations (episodes that ended on a harness failure, not on the program): "
            + "; ".join(invalid)
            + ". Evaluate them again (launch evaluate), or count these episodes as failures "
            "(--count-harness-failures)."
        )
    per_run = episodes(rs)
    out = {}
    for g, members in sorted(groups.items()):
        m = [r["manifest"] for r in members]
        cells = {}
        for c, splits in COLUMNS.items():
            cell = mean_sd([rate(r, splits) for r in members])
            cells[c] = cell and dict(cell, episodes=per_run[c])
        out[g] = dict(
            runs=[name(r) for r in members],
            harness_failures=sum(
                harness_failures(s) for r in members for s in r["splits"].values()
            ),
            **cells,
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
    def cell(v):
        if v is None:
            return "-"
        sd = "" if v["sd"] is None else f" ± {v['sd']:.1f}"
        return f"{v['mean']:.1f}{sd} (n={v['n']})"

    def header(title, column):
        counts = {r[column]["episodes"] for r in t.values() if r[column]}
        return f"{title} ({counts.pop()})" if counts else title

    rates = dict(
        overall="overall",
        id="ID",
        ood_visual="OOD-visual",
        ood_spatial="OOD-spatial",
        stress="stress",
    )
    others = dict(cost_usd="cost $", wall_min="time min", practice_episodes="practice episodes")
    titles = [header(title, c) for c, title in rates.items()] + list(others.values())
    lines = [
        "| group | runs | " + " | ".join(titles) + " |",
        "|" + "---|" * (2 + len(titles)),
    ]
    for g, r in t.items():
        cells = [cell(r[c]) for c in list(rates) + list(others)]
        lines.append(f"| {g} | {len(r['runs'])} | " + " | ".join(cells) + " |")
    counted = [f"{g}: {r['harness_failures']}" for g, r in t.items() if r["harness_failures"]]
    if counted:
        lines += ["", "Episodes that ended on a harness failure, counted as failures: "]
        lines[-1] += ", ".join(counted) + "."
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--select")
    ap.add_argument("--out")
    ap.add_argument(
        "--count-harness-failures",
        action="store_true",
        help="make the table although some episodes ended on a harness failure: they count as "
        "failures, and the table says how many there are",
    )
    a = ap.parse_args()
    select = json.loads(Path(a.select).read_text()) if a.select else None
    try:
        t = table(runs(a.roots), select, a.count_harness_failures)
    except Refused as e:
        raise SystemExit(f"aggregate: {e}")
    print(markdown(t))
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "aggregate.json").write_text(json.dumps(t, indent=1))
        (Path(a.out) / "aggregate.md").write_text(markdown(t))


if __name__ == "__main__":
    main()
