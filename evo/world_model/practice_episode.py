"""One PRACTICE episode (MuJoCo, a practice world), as evo.sim2sim.practice_run runs it, with the world-model API added to the program's robot when a MODEL WORLD is given (the agent's file used as
its predictive simulator; it may be the practice world itself or another of its worlds).

    python -I -m evo.world_model.practice_episode --world W.py --seed 3 --program P.py --out DIR
        --task-text-file T.txt [--model-world M.py] [--wm-budget JSON] [--time-limit 40]

Without --model-world this is evo's practice episode exactly (the same function)."""

from __future__ import annotations

import argparse
import contextlib
import json
import time
from pathlib import Path

from evo.program_check import check_program  # noqa: E402
from evo.sim2sim import mj, practice_run, provenance  # noqa: E402
from evo.sim2sim.boxed import host as boxed  # noqa: E402
from evo.sim2sim.sweep_blocks import program_api as PA  # noqa: E402
from evo.world_model import client as wm_client  # noqa: E402


def episode(
    world,
    seed,
    program,
    out,
    task_text,
    model_world=None,
    wm_budget=None,
    time_limit=None,
    segmenter=True,
    run_id=None,
    task_name="sweep_blocks",
    validate=False,
    wm_disabled=False,
):
    from evo.world_model import tasks

    tasks.apply_hooks(task_name)  # (push_object: outline geoms, 100 s: before anything is built)
    time_limit = float(time_limit or tasks.episode_s(task_name))
    if not model_world or validate:
        return practice_run.episode(
            world, seed, program, out, task_text, time_limit, segmenter, validate, run_id
        )
    from evo.sim2sim import media

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = dict(
        seed=int(seed),
        simulator="mujoco (practice)",
        ok=False,
        world_check=None,
        robot_s=0.0,
        commands=0,
        model_world=str(model_world),
        provenance=provenance.stamp(run_id, program, world, seed=int(seed), started=round(t0, 1)),
    )
    wd = None
    try:
        wd, sc = practice_run.load_world(world, seed)
        task = mj.MJTask(sc["mjcf"], sc.get("table") if isinstance(sc.get("table"), dict) else None)
    except mj.WorldError as e:
        if wd is not None:
            wd.close()
        res.update(
            ended=f"the world does not build: {str(e)[:900]}", wall_s=round(time.time() - t0, 1)
        )
        (out / "output.txt").write_text("# " + res["ended"] + "\n")
        (out / "result.json").write_text(json.dumps(res, indent=1))
        return res
    seg = None
    if segmenter:
        from evo.sim2sim.seg import Segmenter

        seg = Segmenter()
        seg.require()
    rec = media.Recorder()

    def shoot():
        t = task.steps * PA.ACTION_S
        f = task.frame("head", t=t)
        rec.add_head(t, f.rgb, f.depth)

    state, succ, won = mj.State(task), wd if wd.has_success else None, {}

    def on_step():
        if task.steps % media.OVER_EVERY == 0:
            rec.add_overview(task.steps * PA.ACTION_S, task.image("overview"))
        if task.steps % media.HEAD_EVERY == 0:
            shoot()
        if succ is not None and not task.done:
            try:
                yes, c = succ.success(state)
                if yes:
                    won["check"] = c if isinstance(c, dict) else dict(ok=True)
                    task.success = task.done = True
            except boxed.WorldFailure:
                pass

    robot = mj.X5RobotMJ(task, segmenter=seg, on_step=on_step)
    robot.env_limit = staticmethod(lambda: int(round(float(time_limit) / PA.ACTION_S)))
    history = wm_client.History()
    robot.env = wm_client.Tap(robot.env, history)

    def truth():
        return {
            n: [round(float(v) * 1000, 1) for v in task.pose(n)[0] - [0, 0, mj.TABLE_Z]]
            for n in task.bodies
        }

    code = Path(program).read_text()
    rec.add_overview(0.0, task.image("overview"))
    shoot()
    wm = None
    with open(out / "output.txt", "w", buffering=1) as log:
        log.write(
            f"# practice world {Path(world).name}, scene {seed} (MuJoCo); model world {Path(model_world).name}"
            + (" (switched off for this episode)" if wm_disabled else "")
            + "\n"
            f"# while the scene settled, its bodies moved: {json.dumps(task.settle)}\n"
        )
        given, counts = PA.program_robot(robot, out, trace=log, truth=truth)
        try:
            if wm_disabled:
                wm = wm_client.Disabled()
            else:
                wm = wm_client.WMClient(
                    model_world,
                    lambda: wm_client.robot_state_of(robot),
                    log_path=out / "wm_log.jsonl",
                    budget=wm_budget,
                    history=history,
                    task=task_name,
                )
            wm_client.attach(given, wm, log, robot)
            wm_err = None
        except Exception as e:
            wm_err = f"the world model did not start: {str(e)[:400]}"
        wd.sink = log.write
        bad = check_program(code)
        if wm_err:
            how = "error: " + wm_err
        elif bad:
            how = "refused: " + "; ".join(bad)
        else:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                how = boxed.run_program(code, given, task_text, log)
        chk = practice_run.self_check(wd, task, won)
        log.write(
            f"# ended: {how}\n# the world's own success(): {json.dumps(chk)}\n# TRUE positions at the end (mm): {json.dumps(truth())}\n"
        )
        wd.sink = None
    wd.close()
    wms = wm.close() if wm is not None else None
    rec.add_overview(task.steps * PA.ACTION_S, task.image("overview"))
    shoot()
    rec.save(out)
    res.update(
        ok=bool(chk.get("ok")),
        world_check=chk,
        ended=how,
        robot_s=round(task.steps * PA.ACTION_S, 2),
        actions=task.steps,
        commands=counts["commands"],
        shown=counts["shown"],
        segment_calls=(seg.calls if seg else 0),
        settle=task.settle,
        world_model=wms,
        wall_s=round(time.time() - t0, 1),
    )
    (out / "result.json").write_text(json.dumps(res, indent=1))
    task.close()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--program", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task-text-file")
    ap.add_argument("--model-world")
    ap.add_argument("--wm-budget", default="{}")
    ap.add_argument("--time-limit", type=float)
    ap.add_argument("--task", default="sweep_blocks")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--wm-disabled", action="store_true")
    ap.add_argument("--no-segmenter", action="store_true")
    ap.add_argument("--run-id")
    a = ap.parse_args()
    text = Path(a.task_text_file).read_text() if a.task_text_file else ""
    r = episode(
        a.world,
        a.seed,
        a.program,
        a.out,
        text,
        a.model_world,
        json.loads(a.wm_budget),
        a.time_limit,
        segmenter=not a.no_segmenter,
        run_id=a.run_id,
        task_name=a.task,
        validate=a.validate,
        wm_disabled=a.wm_disabled,
    )
    print(
        "XSIM_JSON "
        + json.dumps(
            {k: r.get(k) for k in ("ok", "ended", "robot_s", "world_check", "commands", "wall_s")}
        )
    )


if __name__ == "__main__":
    main()
