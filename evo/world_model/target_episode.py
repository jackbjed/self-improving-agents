"""One TARGET episode in ManiSkill (sweep_blocks, as evo.sim2sim.target_run runs it, or push_object), with
(optionally) the program's world model.

    python -I -m evo.world_model.target_episode --layout SCENE.json --program P.py --out PRIVATE_DIR
        --task-text-file T [--public PUBLIC_DIR] [--model-world M.py] [--wm-budget JSON] [--task push_object]
        [--hard] [--ablation nominal_fixed|nominal_pinned]

  no --model-world     evo's target episode (sweep_blocks), or this runner without a world model (push_object)
  --model-world        the program's robot also has the world-model API (wm_*), served by the world-model
                       process from the program's MODEL WORLD
  --wm-disabled        the world-model calls exist but raise (the evaluation without simulation)
  --hard               the stress-test environment (distractors and obstacles; evo.sim2sim.push_object.hard)
  --ablation NAME      the corrected adaptation ablation: the world-model client pins the physical parameters
                       (evo.world_model.ablation; nominal_fixed: standard protocol, nominal_pinned: high precision)

The private record is evo's (result.json, output.txt with TRUE positions, videos/, frames/), plus wm_log.jsonl (every world-model request, its candidates and predicted outcomes, the program's own
notes) and the world model's accounting in result.json. Nothing of the target reaches the world model but the head camera's frames that the program gives it and the robot's own state."""

from __future__ import annotations

import argparse
import contextlib
import json
import time
from pathlib import Path


def _blocks(info):
    c = info.get("cubes_in_dustpan") or {}
    return int(sum(bool(v) for v in c.values()))


N_FRAMES = 40  # frames of the program's own looks kept in a recording


def recording_look(robot, rec_dir, kept):
    """robot.look, each returned frame also kept (the program's own observation) in rec_dir."""
    import cv2
    import numpy as np

    look = robot.look
    rec_dir = Path(rec_dir)
    (rec_dir / "frames").mkdir(parents=True, exist_ok=True)

    def f(cameras=None):
        out = look(cameras)
        for name, fr in out.items():
            if len(kept) >= N_FRAMES:
                kept.append(None)
                continue
            i = len(kept)
            base = f"{i:03d}_t{fr.t:05.2f}_{name}"
            np.savez_compressed(
                rec_dir / "frames" / (base + ".npz"),
                rgb=fr.rgb,
                depth_mm=fr.depth.astype(np.float32),
                K=np.array([fr.width, fr.height, fr.fx, fr.fy, fr.cx, fr.cy], float),
                eye_mm=fr.eye,
                R=fr.R,
                t=np.array(fr.t),
                camera=np.array(name),
            )
            cv2.imwrite(str(rec_dir / "frames" / (base + ".png")), fr.rgb[..., ::-1])
            kept.append(
                dict(i=i, t=round(float(fr.t), 2), camera=name, file="frames/" + base + ".npz")
            )
        return out

    return f


class Sweep:
    """sweep_blocks (evo): SweepBlocks, X5Robot, the judge's info() at the end."""

    name = "sweep_blocks"

    @staticmethod
    def direct(layout, program, out, task_text, public, segmenter, run_id):
        from evo.sim2sim import target_run

        res = target_run.episode(layout, program, out, task_text, public, segmenter, run_id)
        res.update(condition="direct", blocks_in_dustpan=_blocks(res.get("check") or {}))
        return res

    @staticmethod
    def make(layout, seg, on_step):
        from evo.sim2sim.sweep_blocks.env import SweepBlocks
        from evo.sim2sim.sweep_blocks.program_api import X5Robot

        env = SweepBlocks(layout=str(layout), cameras=())
        return env, X5Robot(env, segmenter=seg, on_step=on_step)

    header = staticmethod(lambda env: "")

    @staticmethod
    def finish(env):
        info = env.info()
        return info, bool(env.success or info["success"]), env.steps

    @staticmethod
    def result(env, info, acted):
        return dict(
            task="robodojo sweep_blocks",
            blocks_in_dustpan=_blocks(info),
            robot_s=round(acted * 0.04, 2),
            actions=acted,
        )

    @staticmethod
    def publish(out, pub, res):
        from evo.sim2sim.target_run import publish

        publish(out, pub, res)


class PushObject:
    """push_object: PushObject, its robot (100 s), env.finish() (the closing
    interval the judge watches), its result fields; plus the final pose error (object vs marked area)."""

    name = "push_object"

    @staticmethod
    def direct(layout, program, out, task_text, public, segmenter, run_id):
        from evo.sim2sim.push_object import target_run

        res = target_run.episode(layout, program, out, task_text, public, segmenter, run_id)
        res.update(condition="direct", **PushObject.extra(Path(out)))
        (Path(out) / "result.json").write_text(json.dumps(res, indent=1))
        return res

    @staticmethod
    def make(layout, seg, on_step):
        from evo.sim2sim.push_object.env import PushObject as Env
        from evo.sim2sim.push_object.env import robot_for

        env = Env(str(layout), cameras=())
        return env, robot_for(env, segmenter=seg, on_step=on_step)

    @staticmethod
    def header(env):
        a = env.layout["Target"]
        return (
            f"# the scene's marked area (TRUE): centre {a['xy_mm']} mm, turned {a['yaw_deg']} deg\n"
        )

    @staticmethod
    def finish(env):
        acted = env.steps
        info = env.finish()
        return info, bool(info["success"]), acted

    @staticmethod
    def result(env, info, acted):
        from evo.sim2sim.push_object import GENERATOR_VERSION, JUDGE_VERSION

        meta = (env.layout.get("Scene") or {}).get("meta") or {}
        return dict(
            task="push_object",
            judge=JUDGE_VERSION,
            generator=env.layout.get("GeneratorVersion", GENERATOR_VERSION),
            fingers_only=bool(info["contact_metrics"]["fingers_only"]),
            pressed=bool(info["pressed_at_action"] is not None),
            both_arms_actions=int(info["robot_contact"]["actions"]["both_arms"]),
            robot_s=round(acted * 0.04, 2),
            closing_s=round(env.closing_steps * 0.04, 2),
            actions=acted,
            scene=dict(
                friction_class=meta.get("friction_class"),
                distribution=meta.get("distribution"),
                shift=meta.get("shift"),
            ),
            time_limit_s=round(env.step_limit * 0.04, 2),
            **PushObject.pose_error(env),
        )

    @staticmethod
    def pose_error(env):
        """the final overlap (the judge's coverage), and the object's pose against the marked area's (raw: a letter's
        symmetry is not taken out)"""
        import math

        st = env.object_state()
        a = env.layout["Target"]
        d = (st["yaw_deg"] - float(a["yaw_deg"]) + 180.0) % 360.0 - 180.0
        cov = (env.info().get("measured") or {}).get("coverage")
        return dict(
            final_coverage=cov,
            final_position_error_mm=round(
                math.hypot(st["xy_mm"][0] - a["xy_mm"][0], st["xy_mm"][1] - a["xy_mm"][1]), 1
            ),
            final_yaw_error_deg=round(d, 1),
        )

    @staticmethod
    def extra(out):
        """(the direct path) the same final measurements, read from the judge's report in result.json"""
        r = json.loads((Path(out) / "result.json").read_text())
        return dict(final_coverage=((r.get("check") or {}).get("measured") or {}).get("coverage"))

    @staticmethod
    def publish(out, pub, res):
        import shutil

        from evo.sim2sim.push_object.target_run import public_log

        pub.mkdir(parents=True, exist_ok=True)
        ep = dict(
            success=res["success"],
            ended=res["ended"],
            robot_s=res["robot_s"],
            wall_s=res["wall_s"],
            commands=res["commands"],
            segmentation_calls=res["segment_calls"],
        )
        (pub / "episode.json").write_text(json.dumps(ep, indent=1))
        (pub / "output.txt").write_text(
            public_log((out / "output.txt").read_text(errors="replace"))
        )
        if (out / "shown").is_dir():
            shutil.copytree(out / "shown", pub / "shown", dirs_exist_ok=True)


TASKS = {"sweep_blocks": Sweep, "push_object": PushObject}


def episode(
    layout,
    program,
    out,
    task_text,
    public=None,
    model_world=None,
    wm_budget=None,
    segmenter=True,
    run_id=None,
    record=None,
    wm_disabled=False,
    task="sweep_blocks",
):
    T = TASKS[task]
    # (sweep_blocks without the world model: evo's own episode. push_object: always this runner, which gives the same
    #  episode as push_object/target_run.py (tests/test_target.py) and also records the final pose error and the
    #  object's true track for the prediction diagnostics)
    if task == "sweep_blocks" and not model_world and not record and not wm_disabled:
        res = T.direct(layout, program, out, task_text, public, segmenter, run_id)
        (Path(out) / "result.json").write_text(json.dumps(res, indent=1))
        return res
    from evo.program_check import check_program
    from evo.sim2sim import media, provenance
    from evo.sim2sim.boxed.host import run_program
    from evo.sim2sim.sweep_blocks.program_api import TABLE_Z, program_robot
    from evo.world_model import client as wm_client

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    code = Path(program).read_text()
    t0 = time.time()
    seg = None
    if segmenter:
        from evo.sim2sim.seg import Segmenter

        seg = Segmenter()
        seg.require()
    rec = media.Recorder()
    holder = {}

    # (push_object: the object's TRUE pose after every action: evaluator side, for prediction errors)
    track = []

    def on_step():
        env = holder["env"]
        t = env.steps * 0.04
        if task == "push_object" and getattr(env, "has_object", False):
            import math as _m

            p, R = env.pose("object")
            track.append(
                [
                    env.steps,
                    round(float(p[0]) * 1000, 2),
                    round(float(p[1]) * 1000, 2),
                    round(_m.degrees(_m.atan2(R[1, 0], R[0, 0])), 3),
                ]
            )
        if env.steps % media.OVER_EVERY == 0:
            rec.add_overview(t, env.image("overview"))
        if env.steps % media.HEAD_EVERY == 0:
            rec.add_head(t, *env.image_depth("head"))

    env, robot = T.make(layout, seg, on_step)
    holder["env"] = env
    history = wm_client.History()
    robot.env = wm_client.Tap(
        robot.env, history
    )  # (the robot's own record, for at_s and wm_actions)
    kept = []
    if record:
        robot.look = recording_look(robot, record, kept)

    def truth():
        return {
            n: [round(float(v) * 1000, 1) for v in env.pose(n)[0] - [0, 0, TABLE_Z]]
            for n in env.U.objects
        }

    rec.add_overview(0.0, env.image("overview"))
    rec.add_head(0.0, *env.image_depth("head"))
    wm, how = None, None
    with open(out / "output.txt", "w", buffering=1) as log:
        log.write(
            "# the target environment"
            + (f"; model world {Path(model_world).name}" if model_world else "")
            + "\n"
        )
        log.write(T.header(env))
        bad = check_program(code)
        try:
            given, counts = program_robot(robot, out, trace=log, truth=truth)
            if wm_disabled:
                wm = wm_client.Disabled()
                wm_client.attach(given, wm, log, robot)
            elif model_world:
                wm = wm_client.WMClient(
                    model_world,
                    lambda: wm_client.robot_state_of(robot),
                    log_path=out / "wm_log.jsonl",
                    budget=wm_budget,
                    history=history,
                    task=task,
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
        if seg is not None and seg.calls:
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
        condition="world model disabled"
        if wm_disabled
        else "world-model API"
        if model_world
        else "recorded, no world model",
        model_world=str(model_world) if model_world else None,
        success=success,
        ended=how,
        commands=counts["commands"],
        shown=counts["shown"],
        segment_calls=(seg.calls if seg else 0),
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
    # (the program's own observations and the robot's own record: what an exploration gives back)
    if record:
        (Path(record) / "trace.json").write_text(
            json.dumps(dict(history.to_json(), robot_s=res["robot_s"]))
        )
        (Path(record) / "recording.json").write_text(
            json.dumps(
                dict(
                    frames=[k for k in kept if k],
                    frames_not_kept=sum(1 for k in kept if k is None),
                    robot_s=res["robot_s"],
                    actions=len(history.actions),
                    ended=how,
                ),
                indent=1,
            )
        )
    env.close()
    if public:
        T.publish(out, Path(public), res)
    rec.save(*([out] + ([Path(public)] if public else [])))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", required=True)
    ap.add_argument("--program", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task-text-file")
    ap.add_argument("--public")
    ap.add_argument("--model-world")
    ap.add_argument("--wm-budget", default="{}")
    ap.add_argument(
        "--record",
        help="keep the program's own observations and the robot's record here (explorations)",
    )
    ap.add_argument(
        "--wm-disabled",
        action="store_true",
        help="the world-model calls exist but raise (simulation disabled)",
    )
    ap.add_argument("--task", default="sweep_blocks", choices=sorted(TASKS))
    ap.add_argument("--no-segmenter", action="store_true")
    ap.add_argument("--run-id")
    ap.add_argument(
        "--hard", action="store_true", help="the stress-test environment (distractors, obstacles)"
    )
    ap.add_argument(
        "--ablation",
        choices=("nominal_fixed", "nominal_pinned"),
        help="pin the physical parameters",
    )
    a = ap.parse_args()
    if a.ablation:
        from evo.world_model import ablation
        from evo.world_model import client as wm_client

        wm_client.WMClient = ablation.CLIENTS[a.ablation]
    if a.hard:
        import evo.sim2sim.push_object.env as push_env
        from evo.sim2sim.push_object import hard

        push_env.PushObject = hard.PushObjectHard
    r = episode(
        a.layout,
        a.program,
        a.out,
        Path(a.task_text_file).read_text() if a.task_text_file else "",
        a.public,
        a.model_world,
        json.loads(a.wm_budget),
        segmenter=not a.no_segmenter,
        run_id=a.run_id,
        record=a.record,
        wm_disabled=a.wm_disabled,
        task=a.task,
    )
    if a.hard:
        _note_hard(Path(a.out) / "result.json", a.layout)
    print(
        "XSIM_JSON "
        + json.dumps(
            {
                k: r.get(k)
                for k in (
                    "success",
                    "blocks_in_dustpan",
                    "final_coverage",
                    "ended",
                    "robot_s",
                    "commands",
                    "wall_s",
                )
            }
        )
    )


def _note_hard(result_file, layout):
    """Adds the stress-test scene's group and tolerance, and where the distractors went, to result.json."""
    from evo.sim2sim.push_object import hard

    if not result_file.exists():
        return
    r = json.loads(result_file.read_text())
    meta = json.loads(Path(layout).read_text())["Scene"]["meta"]
    r["hard"] = dict(
        hard.LAST,
        group=(meta.get("hard") or {}).get("group"),
        tolerance=(meta.get("hard") or {}).get("tolerance"),
        runner="evo.world_model.target_episode --hard",
    )
    result_file.write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
