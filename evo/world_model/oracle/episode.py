"""One push_object TARGET episode whose world model is answered by the ORACLE (client.py), or shadowed by it (the
program's own world model answers; the oracle runs the same candidates privately, for the ranking diagnostic).
Everything else is evo.world_model.target_episode's push_object episode (the same task, robot, judge and records),
imported unchanged.

    envs/.maniskill/bin/python -I -m evo.world_model.oracle.episode --layout SCENE.json --program P.py
        --model-world W.py --out DIR --task-text-file T [--backend oracle|shadow] [--lock] [--wm-budget JSON]
        [--workers 3] [--fresh] [--run-id ID]"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
from pathlib import Path


def episode(
    layout,
    program,
    out,
    task_text,
    model_world,
    wm_budget=None,
    backend="oracle",
    lock=False,
    run_id=None,
    workers=3,
    fresh=False,
):
    from evo.program_check import check_program
    from evo.sim2sim import media, provenance
    from evo.sim2sim.boxed.host import run_program
    from evo.sim2sim.seg import Segmenter
    from evo.sim2sim.sweep_blocks.program_api import TABLE_Z, program_robot
    from evo.world_model import client as wm_client
    from evo.world_model.oracle.client import OracleClient, Tracker
    from evo.world_model.target_episode import TASKS

    if (lambda L: L.get("Distractors") or L.get("Obstacles"))(json.loads(Path(layout).read_text())):
        import evo.sim2sim.push_object.env as PE  # (a stress-test layout: hard.py)
        from evo.sim2sim.push_object.hard import PushObjectHard

        PE.PushObject = PushObjectHard

    T = TASKS["push_object"]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    code = Path(program).read_text()
    t0 = time.time()
    seg = Segmenter()
    seg.require()
    rec = media.Recorder()
    holder, track = {}, []

    def on_step():
        env = holder["env"]
        t = env.steps * 0.04
        if getattr(env, "has_object", False):
            p, R = env.pose("object")
            track.append(
                [
                    env.steps,
                    round(float(p[0]) * 1000, 2),
                    round(float(p[1]) * 1000, 2),
                    round(math.degrees(math.atan2(R[1, 0], R[0, 0])), 3),
                ]
            )
        if env.steps % media.OVER_EVERY == 0:
            rec.add_overview(t, env.image("overview"))
        if env.steps % media.HEAD_EVERY == 0:
            rec.add_head(t, *env.image_depth("head"))

    env, robot = T.make(layout, seg, on_step)
    holder["env"] = env
    history = wm_client.History()
    robot.env = wm_client.Tap(robot.env, history)
    tracker = Tracker(robot.env, robot)
    robot.env = tracker

    def truth():
        return {
            n: [round(float(v) * 1000, 1) for v in env.pose(n)[0] - [0, 0, TABLE_Z]]
            for n in env.U.objects
        }

    budget = dict(wm_budget or {})
    if lock:
        budget["lock_dynamics"] = True
    rec.add_overview(0.0, env.image("overview"))
    rec.add_head(0.0, *env.image_depth("head"))
    wm, how = None, None
    with open(out / "output.txt", "w", buffering=1) as log:
        log.write(f"# the target environment; model world {Path(model_world).name}\n")
        log.write(T.header(env))
        bad = check_program(code)
        try:
            given, counts = program_robot(robot, out, trace=log, truth=truth)
            wm = OracleClient(
                model_world,
                env,
                robot,
                layout,
                budget=budget,
                log_path=out / "wm_log.jsonl",
                task="push_object",
                history=history,
                tracker=tracker,
                shadow=(backend == "shadow"),
                workers=workers,
                fresh=fresh,
            )
            wm_client.attach(given, wm, log, robot)
        except Exception as e:
            how = f"error: the world model did not start (a harness failure): {str(e)[:400]}"
            given, counts = None, dict(commands=0, shown=0)
        if how is None:
            if bad:
                how = "refused: " + "; ".join(bad)
            else:
                with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    how = run_program(code, given, task_text, log)
        if seg.calls:
            seg.require()
        info, success, acted = T.finish(env)
        log.write(
            f"# ended: {how}\n# the judge's test at the end: {json.dumps(info)}\n# TRUE positions at the end (mm): {json.dumps(truth())}\n"
        )
    wms = wm.close() if wm is not None else None
    t_end = (env.steps + getattr(env, "closing_steps", 0)) * 0.04
    rec.add_overview(t_end, env.image("overview"))
    rec.add_head(t_end, *env.image_depth("head"))
    res = dict(
        layout=str(layout),
        simulator="maniskill (target)",
        condition=f"world model answered by the {backend}" + (" (dynamics fixed)" if lock else ""),
        backend=backend,
        model_world=str(model_world),
        success=success,
        ended=how,
        commands=counts["commands"],
        shown=counts["shown"],
        segment_calls=seg.calls,
        safety_stops=0,
        check=info,
        world_model=wms,
        wall_s=round(time.time() - t0, 1),
        **T.result(env, info, acted),
    )
    res["provenance"] = provenance.stamp(run_id, program, layout, started=round(t0, 1))
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    if track:
        (out / "object_track.json").write_text(
            json.dumps(dict(columns=["action", "x_mm", "y_mm", "yaw_deg"], track=track))
        )
    env.close()
    rec.save(out)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", required=True)
    ap.add_argument("--program", required=True)
    ap.add_argument("--model-world", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task-text-file", required=True)
    ap.add_argument("--backend", choices=["oracle", "shadow"], default="oracle")
    ap.add_argument("--lock", action="store_true")
    ap.add_argument("--wm-budget", default="{}")
    ap.add_argument("--run-id")
    ap.add_argument(
        "--workers", type=int, default=3, help="oracle processes (copies of the scene) per episode"
    )
    ap.add_argument(
        "--fresh",
        action="store_true",
        help="a new copy of the scene before every oracle rollout (order-independent predictions)",
    )
    a = ap.parse_args()
    r = episode(
        a.layout,
        a.program,
        a.out,
        Path(a.task_text_file).read_text(),
        a.model_world,
        json.loads(a.wm_budget),
        a.backend,
        a.lock,
        a.run_id,
        a.workers,
        a.fresh,
    )
    print(
        "XSIM_JSON "
        + json.dumps(
            {k: r.get(k) for k in ("success", "final_coverage", "ended", "robot_s", "wall_s")}
        )
    )


if __name__ == "__main__":
    main()
