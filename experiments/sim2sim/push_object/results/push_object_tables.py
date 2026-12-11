"""Regenerate the object-pushing tables and paired statistics of the report from data/*.csv.

    python3 push_object_tables.py [--data DIR] [--seed N] [--resamples N]

Prints Markdown: successes on the primary and on the hard (stress-test) scenes, the inference-time
ablations, success rates by evaluation distribution, the paired comparisons within programs,
prediction error and ranking on matched decision states, high-precision costs, and the world-model
budget overruns with the sensitivity of the results to them. Supplementary output, not in the
report: the standard-protocol costs and the agreement between original and diagnostic reruns.
README.md maps the printed headings to the report's table numbers. Success is the judge's verdict;
an episode that the harness stopped at its wall-clock limit counts as a failure."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

PROTOCOLS = ("standard", "high_precision")
CONDITIONS = ("A", "B", "C", "EVO", "EVO-MPC", "Ada-EVO-MPC")
MPC = ("EVO-MPC", "Ada-EVO-MPC")
PRIMARY_SPLITS = {"test_id": 30, "ood_dynamics": 20, "ood_geometry": 20, "ood_combinations": 20}
STRESS_SPLITS = {"hard": 30, "hard_ext": 20}
SPLITS = dict(primary=PRIMARY_SPLITS, pinned=PRIMARY_SPLITS, stress=STRESS_SPLITS)
SPLITS["stress_pinned"] = STRESS_SPLITS
DASH = "–"
Count = tuple[int, int]  # (successes, scenes)
# Parsers of the CSV text by field annotation (a string under `from __future__ import annotations`)
PARSE: dict[str, Callable[[str], object]] = {
    "str": str,
    "bool": lambda v: v == "1",
    "int": lambda v: int(v or 0),
    "float | None": lambda v: float(v) if v else None,
}


@dataclass(frozen=True)
class Episode:
    """The columns of episodes.csv that the tables use (a missing count is 0)."""

    protocol: str
    evaluation: str
    split: str
    scene: str
    condition: str
    session: str
    variant: str
    success: bool
    wall_clock_stop: bool
    budget_overrun: bool
    robot_s: float | None
    wall_s: float | None
    wm_wall_s: float | None
    wm_rollouts: int
    wm_replays: int
    command_digest: str
    candidate_digest: str

    @classmethod
    def from_row(cls, row: dict[str, str]) -> Episode:
        return cls(**{f.name: PARSE[f.type](row[f.name]) for f in fields(cls)})

    def solved(self, strict: bool = False) -> bool:
        """The verdict; strict counts a success whose world-model computing overran as a failure."""
        return self.success and not (strict and self.budget_overrun)


Run = dict[str, Episode]  # scene -> episode: one program under one evaluation and variant


def count(run: Run, split: str | None = None, strict: bool = False) -> Count | None:
    """Successes and scenes of a run (or of one split); None unless the run has all its scenes."""
    if not run or len(run) != sum(SPLITS[next(iter(run.values())).evaluation].values()):
        return None
    episodes = [e for e in run.values() if split in (None, e.split)]
    return sum(e.solved(strict) for e in episodes), len(episodes)


class Results:
    """The episodes grouped into runs; sessions ordered by protocol, condition and name."""

    def __init__(self, episodes: Iterable[Episode]):
        self.runs: dict[tuple[str, str, str, str], Run] = defaultdict(dict)
        sessions = set()
        for e in episodes:
            self.runs[e.protocol, e.session, e.evaluation, e.variant][e.scene] = e
            sessions.add((e.protocol, e.condition, e.session))
        self.sessions = sorted(
            sessions, key=lambda x: (PROTOCOLS.index(x[0]), CONDITIONS.index(x[1]), x[2])
        )

    def run(
        self, protocol: str, session: str, evaluation: str = "primary", variant: str = "final"
    ) -> Run:
        return self.runs.get((protocol, session, evaluation, variant), {})

    def sessions_of(self, protocol: str, condition: str) -> list[str]:
        return [s for p, c, s in self.sessions if (p, c) == (protocol, condition)]

    def counts(
        self,
        protocol: str,
        condition: str,
        evaluation: str = "primary",
        variant: str = "final",
        split: str | None = None,
        strict: bool = False,
    ) -> list[Count | None]:
        """count() of the run of each session of a condition."""
        sessions = self.sessions_of(protocol, condition)
        return [count(self.run(protocol, s, evaluation, variant), split, strict) for s in sessions]


def exact_p(b: int, c: int) -> float:
    """Exact two-sided binomial test of b against c discordant pairs (McNemar's exact test)."""
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def signed_rank_p(differences: list[float]) -> float | None:
    """Two-sided Wilcoxon signed-rank p with scipy's defaults (zero differences dropped)."""
    return float(wilcoxon(differences).pvalue) if any(differences) else None


def mean_rate(counts: list[Count | None]) -> float | None:
    """Mean of the session success rates (%), if every session's run is complete."""
    if not counts or None in counts:
        return None
    return 100 * sum(k / n for k, n in counts) / len(counts)


def fmt(x: float | None, spec: str = ".1f") -> str:
    return DASH if x is None else format(x, spec)


def fmt_count(k: Count | None, of: bool = False) -> str:
    if k is None:
        return DASH
    return f"{k[0]}/{k[1]}" if of else str(k[0])


def fmt_p(p: float | None) -> str:
    return DASH if p is None else f"{p:.2g}"


def markdown(title: str, header: str, rows: Iterable[Iterable], note: str = "") -> str:
    """A Markdown table; header holds the column names separated by ' | '."""
    lines = [f"## {title}", "", f"| {header} |", "|" + "---|" * (header.count("|") + 1)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(lines + ([f"\n{note}"] if note else [])) + "\n"


def by_session(std: list[Count | None], hp: list[Count | None]) -> list[str]:
    """Standard, high-precision sessions 1 and 2, and the high-precision mean rate."""
    hp_cells = [fmt_count(k) for k in hp] + [DASH] * (2 - len(hp))
    return [" ".join(map(fmt_count, std)) or DASH, *hp_cells, fmt(mean_rate(hp))]


def successes_table(R: Results, evaluation: str, title: str) -> str:
    """Successes per frozen program, on the primary or on the hard (stress-test) scenes."""
    rows = [[c, *by_session(*(R.counts(p, c, evaluation) for p in PROTOCOLS))] for c in CONDITIONS]
    return markdown(title, "Method | Standard | HP 1 | HP 2 | HP mean (%)", rows)


ABLATION_ROWS = [  # (label, condition, evaluation, variant, protocols whose columns show the run)
    ("EVO-MPC", "EVO-MPC", "primary", "final", PROTOCOLS),
    ("  without simulation", "EVO-MPC", "primary", "disabled", PROTOCOLS),
    ("  Oracle-MPC", "EVO-MPC", "primary", "oracle", PROTOCOLS),
    ("Ada-EVO-MPC", "Ada-EVO-MPC", "primary", "final", PROTOCOLS),
    ("  without simulation", "Ada-EVO-MPC", "primary", "disabled", PROTOCOLS),
    ("  without online identification", "Ada-EVO-MPC", "pinned", "final", ("standard",)),
    ("  without friction and mass updates", "Ada-EVO-MPC", "pinned", "final", ("high_precision",)),
    ("  Oracle-MPC, identification off", "Ada-EVO-MPC", "primary", "oracle_locked", PROTOCOLS),
]


def ablation_table(R: Results) -> str:
    rows = []
    for label, c, evaluation, variant, shown in ABLATION_ROWS:
        counts = (R.counts(p, c, evaluation, variant) if p in shown else [None] for p in PROTOCOLS)
        rows.append([label, *by_session(*counts)])
    note = (
        f"{DASH}: not evaluated on all 90 scenes. The pinned evaluation removes online"
        " identification (standard) or holds simulated friction and mass fixed (high precision)."
    )
    header = "Controller and variant | Standard | HP 1 | HP 2 | HP mean (%)"
    return markdown("Inference-time ablations (successes of 90)", header, rows, note)


def rates_table(R: Results) -> str:
    rows, stops = [], []
    for c in CONDITIONS:
        row = [c]
        for p in PROTOCOLS:
            row += [fmt(mean_rate(R.counts(p, c, split=split))) for split in PRIMARY_SPLITS]
            row += [fmt(mean_rate(R.counts(p, c))), fmt(mean_rate(R.counts(p, c, "stress")))]
            runs = [R.run(p, s, "stress") for s in R.sessions_of(p, c)]
            stopped = [
                f"{p} {e.session} {e.scene}" for r in runs for e in r.values() if e.wall_clock_stop
            ]
            row[-1] += "§" if stopped else ""
            stops += stopped
        rows.append(row)
    cols = ("ID", "Dyn.", "Geom.", "Comb.", "Overall", "Hard")
    header = " | ".join(["Method"] + [f"{p} {x}" for p in ("Std", "HP") for x in cols])
    note = "§ includes episodes stopped at the harness's wall-clock limit, counted as failures: "
    title = (
        "Success rates by evaluation distribution (%); high precision: mean of the two"
        " session rates"
    )
    return markdown(title, header, rows, note + "; ".join(stops) if stops else "")


@dataclass(frozen=True)
class Metric:
    label: str
    column: str  # decisions.csv holds <column>_initial and <column>_fitted
    aggregate: Callable[[np.ndarray], float]
    subset: str = ""  # flag column selecting the informative decisions
    scale: float = 1.0
    discordant: str = ""  # what the paired counts (initial > fitted, fitted > initial) mean


LOWER_HIGHER, ONLY = "lower / higher after fitting", "only initial / only fitted agrees"
POSE, COVERAGE = "pose_informative", "coverage_informative"
PREDICTION_METRICS = [
    Metric("Translation error (mm), median", "translation_mm", np.median, discordant=LOWER_HIGHER),
    Metric("Rotation error (deg), median", "rotation_deg", np.median, discordant=LOWER_HIGHER),
    Metric("Position: rank correlation, median", "position_rank", np.median),
    Metric("Position: top-1 agreement (%)", "position_top1", np.mean, scale=100, discordant=ONLY),
    Metric("Position: regret (mm), mean", "position_regret_mm", np.mean),
    Metric("Pose: rank correlation, median", "pose_rank", np.median, POSE),
    Metric("Pose: top-1 agreement (%)", "pose_top1", np.mean, POSE, 100, ONLY),
    Metric("Pose: regret (tolerance units), mean", "pose_regret", np.mean, POSE),
    Metric("Coverage: rank correlation, median", "coverage_rank", np.median, COVERAGE),
    Metric("Coverage: top-1 agreement (%)", "coverage_top1", np.mean, COVERAGE, 100, ONLY),
    Metric("Coverage: regret (points), mean", "coverage_regret", np.mean, COVERAGE, 100),
]


def metric_row(m: Metric, decisions: list[dict[str, str]], draws: np.ndarray) -> list:
    """One row of a prediction-diagnostics table, over the decisions of the metric's subset where
    both values are defined (a rank correlation is not when the oracle's outcomes are all equal)."""
    initial, fitted = (
        np.array([float(d[f"{m.column}_{side}"] or "nan") for d in decisions]) * m.scale
        for side in ("initial", "fitted")
    )
    keep = np.array([not m.subset or d[m.subset] == "1" for d in decisions])
    keep &= ~np.isnan(initial) & ~np.isnan(fitted)
    scenes = np.array([d["scene"] for d in decisions])
    by_scene = [np.flatnonzero(keep & (scenes == s)) for s in sorted(set(scenes))]

    def delta(idx: np.ndarray) -> float:
        return float(m.aggregate(fitted[idx]) - m.aggregate(initial[idx]))

    resampled = [delta(np.concatenate([by_scene[i] for i in draw])) for draw in draws]
    lo, hi = np.percentile(resampled, [2.5, 97.5])
    idx = np.flatnonzero(keep)
    b, c = int(np.sum(initial[idx] > fitted[idx])), int(np.sum(fitted[idx] > initial[idx]))
    paired = f"{m.discordant}: {b} / {c}, p = {exact_p(b, c):.2g}" if m.discordant else ""
    values = f"{m.aggregate(initial[idx]):.3f} | {m.aggregate(fitted[idx]):.3f}"
    return [m.label, values, f"{delta(idx):+.3f} [{lo:+.3f}, {hi:+.3f}]", len(idx), paired]


def prediction_tables(decisions: list[dict[str, str]], resamples: int, seed: int) -> str:
    """Initial against fitted simulator parameters on the same decisions; 95 % intervals of the
    difference (fitted minus initial) from resampling whole scenes; exact two-sided binomial tests
    of the paired counts."""
    out = []
    header = "Metric | Initial | Fitted | Δ [95 % CI] | Decisions | Paired"
    for protocol in PROTOCOLS:
        D = [d for d in decisions if d["protocol"] == protocol]
        n = len({d["scene"] for d in D})
        draws = np.random.default_rng(seed).integers(0, n, size=(resamples, n))
        title = (
            f"Prediction error and ranking on matched decision states ({protocol},"
            f" {D[0]['session']}): {len(D)} decisions in {n} scenes"
        )
        out.append(markdown(title, header, [metric_row(m, D, draws) for m in PREDICTION_METRICS]))
    return "\n".join(out)


COST_TITLES = {  # the high-precision table is the report's; the standard one is supplementary
    "standard": "Supplementary: standard-protocol costs",
    "high_precision": "High-precision costs",
}


def cost_tables(R: Results, sessions: list[dict[str, str]]) -> str:
    """Development (means over sessions) and execution (medians over all primary episodes)."""
    out = []
    header = (
        "Method | Sessions | Dev. cost ($) | Practice episodes | World checks | Episodes"
        " | Wall time (s) | Robot time (s) | Planning rollouts | Identification replays"
    )
    for protocol in PROTOCOLS:
        rows = []
        for c in CONDITIONS:
            S = [s for s in sessions if (s["protocol"], s["condition"]) == (protocol, c)]
            S = [s for s in S if s["cost_usd"]]  # A, the shared starting program, was not developed
            eps = [e for s in S for e in R.run(protocol, s["session"]).values()]
            if not eps:
                continue
            development = [
                f"{np.mean([float(s['cost_usd']) for s in S]):.2f}",
                f"{np.mean([int(s['practice_episodes']) for s in S]):g}",
                "-".join(map(str, sorted({int(s["world_check_episodes"]) for s in S}))),
            ]
            execution = [
                np.median([e.wall_s for e in eps]),
                np.median([e.robot_s for e in eps]),
                np.median([e.wm_rollouts - e.wm_replays for e in eps]),
                np.median([e.wm_replays for e in eps]),
            ]
            rows.append([c, len(S), *development, len(eps), *(f"{x:g}" for x in execution)])
        title = f"{COST_TITLES[protocol]} (development: mean over sessions; execution: median)"
        out.append(markdown(title, header, rows))
    return "\n".join(out)


def rerun_agreement_table(R: Results) -> str:
    """Original runs against diagnostic re-runs of the same program on the same scenes
    (supplementary)."""
    rows = []
    for protocol, _, session in R.sessions:
        for rerun_variant in ("shadow", "shadow_locked", "counterfactual"):
            variant = "locked" if rerun_variant.endswith("_locked") else "final"
            original = R.run(protocol, session, variant=variant)
            rerun = R.run(protocol, session, variant=rerun_variant)
            pairs = [(original[s], e) for s, e in rerun.items() if s in original]
            if pairs:
                same = [
                    sum(getattr(a, k) == getattr(b, k) for a, b in pairs)
                    for k in ("success", "command_digest", "candidate_digest")
                ]
                rows.append([protocol, session, f"{variant} vs {rerun_variant}", len(pairs), *same])
    header = (
        "Protocol | Program | Runs | Scenes | Same verdict | Same commands | Same candidate counts"
    )
    title = "Supplementary: agreement between original and diagnostic reruns"
    return markdown(title, header, rows)


@dataclass(frozen=True)
class Paired:
    scenes: int
    successes: Count  # of the reference, of the variant
    discordant: Count  # scenes solved only by the reference, only by the variant
    joint: int  # scenes both solve
    robot: tuple[float | None, float | None]  # median of variant - reference, Wilcoxon p
    wall: tuple[float | None, float | None]

    @property
    def mcnemar_p(self) -> float:
        return exact_p(*self.discordant)


def paired(ref: Run, var: Run, strict: bool = False) -> Paired:
    """Two runs of one program on their common scenes."""
    scenes = sorted(ref.keys() & var.keys())
    a = {s: ref[s].solved(strict) for s in scenes}
    b = {s: var[s].solved(strict) for s in scenes}
    joint = [s for s in scenes if a[s] and b[s]]

    def difference(attr: str) -> tuple[float | None, float | None]:
        # times are recorded to 0.01 s or coarser: rounding keeps equal differences tied
        d = [round(getattr(var[s], attr) - getattr(ref[s], attr), 2) for s in joint]
        return (float(np.median(d)), signed_rank_p(d)) if d else (None, None)

    only = (sum(a[s] and not b[s] for s in scenes), sum(b[s] and not a[s] for s in scenes))
    successes = (sum(a.values()), sum(b.values()))
    return Paired(
        len(scenes), successes, only, len(joint), difference("robot_s"), difference("wall_s")
    )


CONTRASTS = [  # (reference, variant) as (evaluation, variant), within each program having both
    (("primary", "final"), ("primary", "disabled")),
    (("primary", "final"), ("pinned", "final")),
    (("primary", "final"), ("primary", "oracle")),
    (("pinned", "final"), ("primary", "oracle_locked")),
    (("stress", "final"), ("stress", "disabled")),
    (("stress", "final"), ("stress_pinned", "final")),
]


def contrasts(R: Results, strict: bool = False) -> list[tuple[str, str, str, str, Paired]]:
    out = []
    for protocol, _, session in R.sessions:
        for ref, var in CONTRASTS:
            a, b = R.run(protocol, session, *ref), R.run(protocol, session, *var)
            if a and b:
                out.append((protocol, session, ":".join(ref), ":".join(var), paired(a, b, strict)))
    return out


def paired_table(R: Results) -> str:
    rows = []
    for *names, p in contrasts(R):
        counts = [p.scenes, "%d / %d" % p.successes, "%d / %d" % p.discordant, fmt_p(p.mcnemar_p)]
        times = [
            fmt(p.robot[0], "+.2f"),
            fmt_p(p.robot[1]),
            fmt(p.wall[0], "+.1f"),
            fmt_p(p.wall[1]),
        ]
        rows.append([*names, *counts, p.joint, *times])
    header = (
        "Protocol | Program | Reference | Variant | Scenes | Successes | Only ref. / only var."
        " | McNemar p | Jointly solved | Robot time diff. (s) | Wilcoxon p | Wall time diff. (s)"
        " | Wilcoxon p"
    )
    note = (
        "Differences: variant minus reference, median of the per-scene differences over the jointly"
        " solved scenes. Exact two-sided McNemar and two-sided Wilcoxon signed-rank tests, all"
        " exploratory. High-precision oracle runs: the 60 out-of-distribution scenes were added"
        " after the 30 in-distribution results had been seen (post hoc)."
    )
    return markdown("Paired comparisons within programs (same scenes)", header, rows, note)


def overrun_table(R: Results) -> str:
    """Runs in which the charged world-model computing of some episodes exceeded the budget."""
    rows = []
    for (protocol, session, evaluation, variant), run in R.runs.items():
        over = [e for e in run.values() if e.budget_overrun]
        if over:
            change = f"{fmt_count(count(run), True)} -> {fmt_count(count(run, strict=True), True)}"
            worst = max(e.wm_wall_s for e in over)
            row = [protocol, session, f"{evaluation}:{variant}", len(run), len(over)]
            rows.append(row + [sum(e.success for e in over), f"{worst:.0f}", change])
    header = (
        "Protocol | Program | Run | Episodes | Over budget | Of them successes | Max (s)"
        " | Successes -> strict"
    )
    note = "strict: successes with a world-model budget overrun counted as failures."
    return markdown(
        "World-model budget overruns (charged computing above 600 s)", header, rows, note
    )


def strict_tables(R: Results) -> str:
    """Condition rates and paired comparisons that change when the overrun successes fail."""

    def rate(p: str, c: str, strict: bool) -> str:
        return fmt(mean_rate(R.counts(p, c, strict=strict)))

    rates = [[p, c, f"{rate(p, c, False)} -> {rate(p, c, True)}"] for p in PROTOCOLS for c in MPC]
    changed = []
    for (*names, p), (*_, q) in zip(contrasts(R), contrasts(R, strict=True)):
        if p.discordant != q.discordant:
            p_values = f"{fmt_p(p.mcnemar_p)} -> {fmt_p(q.mcnemar_p)}"
            changed.append([*names, "%d / %d -> %d / %d" % (p.discordant + q.discordant), p_values])
    header = "Protocol | Program | Reference | Variant | Only ref. / only var. | McNemar p"
    tables = [
        markdown(
            "Strict scoring: success rates (%)", "Protocol | Condition | Reported -> strict", rates
        ),
        markdown("Strict scoring: paired comparisons that change", header, changed),
    ]
    return "\n".join(tables)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data")
    ap.add_argument(
        "--seed", type=int, default=0, help="seed of the scene resampling (prediction diagnostics)"
    )
    ap.add_argument(
        "--resamples", type=int, default=2000, help="scene resamples (prediction diagnostics)"
    )
    a = ap.parse_args()
    R = Results(Episode.from_row(r) for r in read_csv(a.data / "episodes.csv"))
    sections = [
        successes_table(
            R, "primary", "Success on primary scenes: successes of 90 per frozen program"
        ),
        ablation_table(R),
        rates_table(R),
        successes_table(
            R, "stress", "Success on hard scenes (stress test): successes of 50 per frozen program"
        ),
        paired_table(R),
        prediction_tables(read_csv(a.data / "decisions.csv"), a.resamples, a.seed),
        cost_tables(R, read_csv(a.data / "sessions.csv")),
        rerun_agreement_table(R),
        overrun_table(R),
        strict_tables(R),
    ]
    print("\n".join(sections))


if __name__ == "__main__":
    main()
