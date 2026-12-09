"""Evaluate a program on frozen scene sets, under the original judge, into hash-bound records.

No model is called and no session is given anything (launch.evaluate_program). For the final
programs of a root's sessions use `launch evaluate`; this is for any program and any scene set
(scenes.py draws new ones from any seeds).

    python -m evo.sim2sim.evaluate --program P.py --scenes DIR ... --out DIR [--config C]
        [--sensitivity]

--sensitivity: afterwards, every success of the original judge is simulated again with its contacts
recorded (sweep_blocks/judge_strict.py): the two named sensitivity analyses, reported NEXT to the
judge's count, never in its place.

An evaluation with episodes that ended on a harness failure is invalid (launch.py): it is printed as
such and the command exits with status 1."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evo.sim2sim import launch, settings, target
from evo.sim2sim.task import TEXT


def sensitivity(records, out, jobs=6):
    """Every judged success in the evaluation records, simulated again with contacts. ->
    out/sensitivity.json"""
    out = Path(out)
    txt = out / "task.txt"
    txt.write_text(TEXT)
    todo = [
        (rec, r)
        for rec in records
        for r in json.loads((rec / "results.json").read_text())
        if r.get("success")
    ]

    def one(job):
        rec, r = job
        d = out / "sensitivity" / rec.parent.name / rec.name / f"ep_{r['episode']:02d}"
        p = target.maniskill(
            "evo.sim2sim.sweep_blocks.judge_strict",
            "--layout",
            r["config"],
            "--program",
            rec / "program.py",
            "--out",
            d,
            "--task-text-file",
            txt,
            timeout=1500,
        )
        line = next((x for x in p.stdout.splitlines() if x.startswith("STRICT_JSON ")), None)
        s = json.loads(line[12:]) if line else dict(error=p.stderr[-300:])
        same = "result" in s and (
            s["result"]["success"],
            s["result"]["robot_s"],
            s["result"]["commands"],
        ) == (r["success"], r["robot_s"], r["commands"])
        return dict(
            record=str(rec),
            episode=r["episode"],
            replay_reproduces_the_record=bool(same),
            strict=s.get("strict"),
            error=s.get("error"),
        )

    with ThreadPoolExecutor(jobs) as ex:
        rows = list(ex.map(one, todo))
    table = dict(
        original_judge=len(rows),
        replays_that_reproduce=sum(x["replay_reproduces_the_record"] for x in rows),
        settled_and_resting=sum(bool((x["strict"] or {}).get("settled_and_resting")) for x in rows),
        no_robot_contact=sum(bool((x["strict"] or {}).get("no_robot_contact")) for x in rows),
        both=sum(bool((x["strict"] or {}).get("strict")) for x in rows),
    )
    res = dict(
        note="the original judge is the experiment's definition; the two analyses are reported "
        "next to it, never in place of it",
        table=table,
        episodes=rows,
    )
    (out / "sensitivity.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--program", required=True)
    ap.add_argument(
        "--scenes", nargs="+", required=True, help="frozen scene sets (with panel_manifest.json)"
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--config")
    ap.add_argument("--sensitivity", action="store_true")
    a = ap.parse_args()
    cfg = settings.load(a.config)
    launch.require_segmentation()
    records, invalid = [], False
    for d in a.scenes:
        priv, rec, reused = launch.evaluate_program(
            Path(a.program).resolve(),
            Path(d).resolve(),
            Path(a.out) / Path(d).name,
            cfg,
            Path(d).name,
        )
        records.append(rec)
        s = launch.split_summary(priv)
        invalid = invalid or not s["valid"]
        print(f"{Path(d).name}: {launch.score(s)} ({'reused ' if reused else ''}{rec})")
    if a.sensitivity:
        print(json.dumps(sensitivity(records, a.out, jobs=int(cfg["target_jobs"]))["table"]))
    if invalid:
        raise SystemExit(
            "evaluate: invalid evaluations (see the episodes' harness_error.txt); once the cause "
            "is removed, run the command again"
        )


if __name__ == "__main__":
    main()
