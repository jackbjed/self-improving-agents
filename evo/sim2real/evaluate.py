"""Evaluation and metrics for Sim2Real experiments.

    python -m evo.sim2real.evaluate sim --program P.py --world W.py --seeds 2001-2030 --out DIR
        [--practice] [--jobs 8] [--count-no-result]
    python -m evo.sim2real.evaluate sim --session SESSION --versions 0-N --worlds K1,K2
        --seeds 2001-2030 --out DIR
    python -m evo.sim2real.evaluate summary DIR [--count-no-result]
        success per (version, world) of DIR/episodes.jsonl
    python -m evo.sim2real.evaluate real RUN ... [--intervened count|exclude]
        success of real-robot runs

`sim` runs programs in worlds on fresh seeds, each episode judged by that world's own success(), and
appends one line per episode to DIR/episodes.jsonl (resumable: an episode with a result is skipped).
By default the programs run as in an evaluation (robot.truth() and robot.judge() give None);
--practice gives them the truth, as in a session. Episodes need the SAM3 service (python -m
evo.services start sam3_text) when the programs call robot.segment.

An episode ends in one of three ways, kept apart:
  judged            the program returned, raised, was refused or used up its robot time
                    (--time-limit): the world's success() decides.
  wall-clock limit  the episode's process was stopped after its budget of computing (a program that
                    never returns and sends no robot command): a failure of the program. Its line
                    says wall_clock_limit and the summary gives their number.
  no result         the process crashed: the episode was not judged, which says nothing about the
                    program. Its line says no_result, it is in no rate, the summary counts it apart,
                    and `sim` and `summary` exit with status 1 while there is one. The same `sim`
                    command runs such episodes again; --count-no-result counts them as failures.

`real` reads the operator's verdicts of real runs (evo.sim2real.real.run: result.json). The verdict
decides: a run the operator marked as intervened is a success if its verdict says so (a run can be
stopped by hand after it succeeded on its own), and a run without a verdict (stopped before it
ended) is a failure. --intervened exclude leaves both kinds out instead. The output states the rule
and how many runs of each kind there are.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .. import config
from .sim import practice, scenes
from .sim.grippers import GripperSim


def wilson(k, n, z=1.96):
    """The Wilson score interval of k successes in n trials (%), or (None, None)."""
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(100 * (c - h), 1), round(100 * (c + h), 1)


def run_sim(jobs, out, practice_mode=False, workers=8, time_limit_s=600.0, log=print):
    """jobs: [(label, program, world, seed)] -> appends to out/episodes.jsonl."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    book = out / "episodes.jsonl"
    bridge = practice.SegmenterBridge()

    def one(job):
        label, program, world, seed = job
        d = out / label / f"s{seed}"
        if (d / "result.json").exists():
            return
        t = time.time()
        r = practice.run_sandboxed(
            "insert_varied",
            seed,
            program,
            d,
            trace=True,
            bridge=bridge,
            time_limit_s=time_limit_s,
            wall_s=max(1800.0, 4 * time_limit_s),
            scene=scenes.empty(seed),
            practice=practice_mode,
            world=world,
        )
        line = dict(
            label=label,
            program=str(program),
            world=str(world),
            seed=seed,
            ok=bool(r.get("ok")),
            no_result=bool(r.get("no_result")),
            wall_clock_limit=bool(r.get("wall_clock_limit")),
            robot_s=r.get("robot_s"),
            ended=str(r.get("ended"))[:200],
            check=r.get("world_check"),
            wall_s=round(time.time() - t),
        )
        with open(book, "a") as f:
            f.write(json.dumps(line, default=str) + "\n")
        verdict = "NO RESULT" if line["no_result"] else "ok" if line["ok"] else "FAIL"
        log(f"{label} s{seed} {verdict} {line['robot_s']} {line['ended'][:70]}")

    try:
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, jobs))
    finally:
        bridge.close()


def wall_clock_limit(line):
    """An episode's line of a process stopped at the wall-clock limit (a line written before that
    was marked: by how it ended)."""
    stopped = str(line.get("ended")).startswith("stopped after")
    return bool(line.get("wall_clock_limit", stopped))


def no_result(line):
    """An episode's line of a process that crashed (a line written before that was marked: only an
    episode that was not judged has no robot time)."""
    unjudged = line.get("robot_s") is None and not wall_clock_limit(line)
    return bool(line.get("no_result", unjudged))


def summary(out, count_no_result=False):
    """Success per label (a program in a world) of out/episodes.jsonl (the latest line per
    episode). n counts the judged episodes and those stopped at the wall-clock limit, which are
    failures (their number: wall_clock_limit); those without a result are counted apart
    (no_result), or as failures too with count_no_result."""
    last = {}
    for line in open(Path(out) / "episodes.jsonl"):
        j = json.loads(line)
        last[(j["label"], j["seed"])] = j
    rows = {}
    for (label, _), j in sorted(last.items()):
        r = rows.setdefault(
            label, dict(label=label, k=0, n=0, no_result=0, wall_clock_limit=0, robot_s=[])
        )
        r["wall_clock_limit"] += wall_clock_limit(j)
        if no_result(j):
            r["no_result"] += 1
            if not count_no_result:
                continue
        r["n"] += 1
        r["k"] += j["ok"]
        r["robot_s"] += [j["robot_s"]] if j["ok"] and j["robot_s"] is not None else []
    for r in rows.values():
        r.update(
            pct=round(100 * r["k"] / r["n"], 1) if r["n"] else None,
            ci95=wilson(r["k"], r["n"]),
            robot_s_mean=round(sum(r["robot_s"]) / len(r["robot_s"]), 1) if r["robot_s"] else None,
        )
        del r["robot_s"]
    return list(rows.values())


def real(runs, intervened="count"):
    """The operator's verdicts of real runs -> dict(success, counted, runs, no_verdict, intervened,
    rate). intervened="count": every run counts, by its verdict (a run without one is a failure);
    "exclude": the runs the operator intervened in and those without a verdict are left out."""
    out = dict(runs=0, success=0, no_verdict=0, intervened=0, counted=0)
    for d in runs:
        f = Path(d) / "result.json"
        v = (json.loads(f.read_text()).get("verdict") or None) if f.exists() else None
        out["runs"] += 1
        stopped = v is None or bool(v.get("intervened"))
        out["no_verdict"] += v is None
        out["intervened"] += bool(v and v.get("intervened"))
        if stopped and intervened == "exclude":
            continue
        out["counted"] += 1
        out["success"] += bool(v and v.get("success"))
    out["rate"] = round(100 * out["success"] / out["counted"], 1) if out["counted"] else None
    out["ci95"] = wilson(out["success"], out["counted"])
    out["rule"] = (
        "runs with the operator's intervention and runs without a verdict are left out"
        if intervened == "exclude"
        else "the operator's verdict decides, also for a run with an intervention; "
        "a run without a verdict is a failure"
    )
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sim", help="programs in worlds on seeds, judged by each world's success()")
    p.add_argument("--program", help="one program file")
    p.add_argument("--world", help="one world file")
    p.add_argument(
        "--session",
        help="a session's record: its versions and worlds (with --versions and --worlds)",
    )
    p.add_argument("--versions", help='e.g. "0-80" (with --session)')
    p.add_argument("--worlds", help='e.g. "16,21,25" (with --session)')
    p.add_argument("--seeds", required=True, help='e.g. "2001-2030"')
    p.add_argument("--out", required=True)
    p.add_argument(
        "--practice", action="store_true", help="the programs can read the truth (as in a session)"
    )
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--time-limit", type=float, default=600.0, help="robot seconds of an episode")
    count = dict(action="store_true", help="count the episodes without a result as failures")
    p.add_argument("--count-no-result", **count)
    p = sub.add_parser("summary")
    p.add_argument("out")
    p.add_argument("--count-no-result", **count)
    p = sub.add_parser("real")
    p.add_argument("runs", nargs="+")
    p.add_argument(
        "--intervened",
        choices=["count", "exclude"],
        default="count",
        help="runs the operator intervened in: counted by their verdict, or left out (with the "
        "runs without a verdict)",
    )
    a = ap.parse_args(argv)
    if a.cmd == "sim":
        try:  # (the simulated rig's model is one of the lab's files)
            config.external("sim2real", f"{GripperSim.NAME}.xml")
        except FileNotFoundError as e:
            raise SystemExit(str(e))
        seeds = practice.parse_seeds(a.seeds)
        if a.session:
            S = Path(a.session)
            pairs = [
                (
                    f"v{v:02d}_in_w{w:02d}",
                    S / "versions" / f"v{v:02d}.py",
                    S / "worlds" / f"w{w:02d}.py",
                )
                for v in practice.parse_seeds(a.versions)
                for w in practice.parse_seeds(a.worlds)
            ]
        elif a.program and a.world:
            pairs = [
                (f"{Path(a.program).stem}_in_{Path(a.world).stem}", Path(a.program), Path(a.world))
            ]
        else:
            ap.error("--program and --world, or --session with --versions and --worlds")
        missing = [str(f) for _, p_, w_ in pairs for f in (p_, w_) if not f.exists()]
        if missing:
            ap.error("missing: " + ", ".join(sorted(set(missing))[:5]))
        # (seed by seed: a partial run covers every pair)
        jobs = [(label, p_, w_, s) for s in seeds for label, p_, w_ in pairs]
        run_sim(jobs, a.out, practice_mode=a.practice, workers=a.jobs, time_limit_s=a.time_limit)
    elif a.cmd == "real":
        print(json.dumps(real(a.runs, a.intervened), indent=1))
        return 0
    rows = summary(a.out, a.count_no_result)
    (Path(a.out) / "summary.json").write_text(json.dumps(rows, indent=1) + "\n")
    for r in rows:
        pct = "    -" if r["pct"] is None else f"{r['pct']:5.1f}"
        print(
            f"{r['label']:24s} {r['k']:3d}/{r['n']:<3d} {pct}%  95% CI {r['ci95']}  "
            f"mean robot time of successes {r['robot_s_mean']}"
        )
    stopped = sum(r["wall_clock_limit"] for r in rows)
    if stopped:
        print(f"{stopped} episodes were stopped at the wall-clock limit: failures, in the rates")
    missing = sum(r["no_result"] for r in rows)
    if missing and a.count_no_result:
        print(f"{missing} episodes without a result are counted as failures")
    elif missing:
        print(
            f"{missing} episodes gave no result (their process crashed) and are in no rate: run "
            "the same sim command again, or count them as failures (--count-no-result)"
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
