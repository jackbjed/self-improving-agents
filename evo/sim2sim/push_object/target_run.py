"""One episode of a program on a push_object scene, as the experiments' evaluator runs it (push_object's counterpart of
evo.sim2sim.target_run, which runs sweep_blocks). Runs in the ManiSkill environment. Nothing here is reachable by an
agent.

    envs/.maniskill/bin/python -I -m evo.sim2sim.push_object.target_run episode --layout SCENE.json --program P.py
        --out PRIVATE_DIR --task-text-file T [--public PUBLIC_DIR] [--no-segmenter] [--time-limit S] [--run-id ID]
    envs/.maniskill/bin/python -I -m evo.sim2sim.push_object.target_run look --layout SCENE.json --out DIR

The PRIVATE record: result.json (the judge's own measurements, the robot-contact log, the scene's parameters by
reference), output.txt (with TRUE positions), videos/, frames/, shown/. The PUBLIC payload (what a development agent may
see) has the same form as sweep_blocks': episode.json (success, how the program ended, times and counts), output.txt
without true positions or anything of the judge, the videos and frames, shown/."""

import argparse
import contextlib
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np


def public_log(text):
    """An episode's log without what only the evaluator knows."""
    import re

    out = []
    for l in text.splitlines():
        if l.startswith("# TRUE") or l.startswith("# the judge") or l.startswith("# the scene"):
            continue
        out.append(re.sub(r" \| NOW .*$", "", l))
    return "\n".join(out) + "\n"


def episode(
    layout, program, out, task_text, public=None, segmenter=True, run_id=None, time_limit_s=None
):
    from evo import program_check as api
    from evo.sim2sim import media
    from evo.sim2sim.boxed.host import run_program as RUN_PROGRAM
    from evo.sim2sim.push_object import GENERATOR_VERSION, JUDGE_VERSION
    from evo.sim2sim.push_object.env import TABLE_Z, PushObject, robot_for
    from evo.sim2sim.sweep_blocks.program_api import program_robot

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    code = Path(program).read_text()
    t0 = time.time()
    env = PushObject(str(layout), cameras=(), time_limit_s=time_limit_s)
    seg = None
    if segmenter:
        from evo.sim2sim.seg import Segmenter

        seg = Segmenter()
        if not seg.alive():
            raise RuntimeError(f"the SAM3 text service does not answer at {seg.url}")
    rec = media.Recorder()

    def head():
        U = env.U
        U.scene.update_render(update_sensors=True, update_human_render_cameras=False)
        s = U._sensors["head"]
        s.capture()
        col = s.camera.get_picture("Color")
        pos = s.camera.get_picture("Position")
        col = (col[0] if isinstance(col, (list, tuple)) else col).cpu().numpy()
        pos = (pos[0] if isinstance(pos, (list, tuple)) else pos).cpu().numpy()
        col = col[0] if col.ndim == 4 else col
        pos = pos[0] if pos.ndim == 4 else pos
        z = (-pos[..., 2]).astype(np.float64) * 1000.0
        return np.ascontiguousarray(
            (np.clip(col[..., :3], 0, 1) * 255 + 0.5).astype(np.uint8)
        ), np.where((z > 5) & (z < 9000), z, np.nan)

    def on_step():
        t = env.steps * 0.04
        if env.steps % media.OVER_EVERY == 0:
            rec.add_overview(t, env.image("overview"))
        if env.steps % media.HEAD_EVERY == 0:
            rec.add_head(t, *head())

    robot = robot_for(env, segmenter=seg, on_step=on_step)
    truth = lambda: {
        n: [round(float(v) * 1000, 1) for v in (env.pose(n)[0] - [0, 0, TABLE_Z])]
        for n in env.U.objects
    }
    area = env.layout["Target"]
    rec.add_overview(0.0, env.image("overview"))
    rec.add_head(0.0, *head())
    with open(out / "output.txt", "w", buffering=1) as log:
        log.write("# the target environment\n")
        log.write(
            f"# the scene's marked area (TRUE): centre {area['xy_mm']} mm, turned {area['yaw_deg']} deg\n"
        )
        given, counts = program_robot(robot, out, trace=log, truth=truth)
        bad = api.check_program(code)
        if bad:
            how = "refused: " + "; ".join(bad)
        else:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                how = RUN_PROGRAM(
                    code, given, task_text, log
                )  # (in the sandbox: evo.sim2sim.boxed)
        acted = env.steps
        info = env.finish()  # (the closing interval: the robot stands still, the judge watches)
        success = bool(info["success"])
        log.write(
            f"# ended: {how}\n# the judge's test at the end: {json.dumps(info)}\n# TRUE positions at the end (mm): {json.dumps(truth())}\n"
        )
    t_end = (env.steps + env.closing_steps) * 0.04
    rec.add_overview(t_end, env.image("overview"))
    rec.add_head(t_end, *head())
    meta = (env.layout.get("Scene") or {}).get("meta") or {}
    res = dict(
        layout=str(layout),
        simulator="maniskill (target)",
        task="push_object",
        judge=JUDGE_VERSION,
        generator=env.layout.get("GeneratorVersion", GENERATOR_VERSION),
        success=success,
        fingers_only=bool(info["contact_metrics"]["fingers_only"]),
        pressed=bool(info["pressed_at_action"] is not None),
        both_arms_actions=int(info["robot_contact"]["actions"]["both_arms"]),
        ended=how,
        robot_s=round(acted * 0.04, 2),
        closing_s=round(env.closing_steps * 0.04, 2),
        actions=acted,
        commands=counts["commands"],
        shown=counts["shown"],
        segment_calls=(seg.calls if seg else 0),
        safety_stops=0,
        check=info,
        scene=dict(
            friction_class=meta.get("friction_class"),
            distribution=meta.get("distribution"),
            shift=meta.get("shift"),
        ),
        time_limit_s=round(env.step_limit * 0.04, 2),
        wall_s=round(time.time() - t0, 1),
    )
    from evo.sim2sim import provenance

    res["provenance"] = provenance.stamp(run_id, program, layout, started=round(t0, 1))
    (out / "result.json").write_text(json.dumps(res, indent=1))
    env.close()
    if public:
        pub = Path(public)
        pub.mkdir(parents=True, exist_ok=True)
        ep = dict(
            success=success,
            ended=how,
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
    rec.save(*([out] + ([Path(public)] if public else [])))
    return res


def look(layout, out):
    """The first look at a scene, for the shared initial observation (the same files as sweep_blocks' look)."""
    from evo.sim2sim.push_object.env import PushObject, robot_for
    from evo.sim2sim.sweep_blocks.look import depth_numbers, depth_picture

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    env = PushObject(str(layout), cameras=())
    robot = robot_for(env)
    for c, f in robot.look().items():
        cv2.imwrite(str(out / f"look_{c}.png"), f.rgb[..., ::-1])
        cv2.imwrite(
            str(out / f"look_{c}_depth.png"), depth_picture(np.nan_to_num(f.depth, nan=0.0))
        )
        (out / f"look_{c}_depth.txt").write_text(depth_numbers(f))
    st = {a: robot.state(a) for a in ("left", "right")}
    lines = [
        f"{a} arm: tool point {s['tcp_mm']}, approach_dir {s['approach_dir']}, closing_dir {s['closing_dir']}, opening {s['opening_mm']} mm"
        for a, s in st.items()
    ]
    (out / "state.txt").write_text("\n".join(lines) + "\n")
    env.close()
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["episode", "look"])
    ap.add_argument("--layout", required=True)
    ap.add_argument("--program")
    ap.add_argument("--out", required=True)
    ap.add_argument("--task-text-file")
    ap.add_argument("--public")
    ap.add_argument("--no-segmenter", action="store_true")
    ap.add_argument("--time-limit", type=float)
    ap.add_argument(
        "--run-id",
        help="the id of this execution, given by the batch runner: written into result.json",
    )
    a = ap.parse_args()
    if a.cmd == "look":
        look(a.layout, a.out)
        print("XSIM_JSON " + json.dumps(sorted(p.name for p in Path(a.out).iterdir())))
    else:
        r = episode(
            a.layout,
            a.program,
            a.out,
            Path(a.task_text_file).read_text() if a.task_text_file else "",
            a.public,
            segmenter=not a.no_segmenter,
            run_id=a.run_id,
            time_limit_s=a.time_limit,
        )
        print(
            "XSIM_JSON "
            + json.dumps({k: r[k] for k in ("success", "ended", "robot_s", "commands", "wall_s")})
        )


if __name__ == "__main__":
    main()
