"""The harness's side of practice: a program's episodes in a practice world (MuJoCo,
practice_run.py, the core environment) or, for condition F, in the target simulator on scenes of a
practice file (oracle_run.py, the ManiSkill environment). Each episode runs in a fresh process and
writes into a folder of its own; only the result it wrote is taken (provenance.py)."""

from __future__ import annotations

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evo.sim2sim import provenance, target
from evo.sim2sim.task import EPISODE_S, TEXT

# (kept as it was in the experiments, long lines included: a world's check shows its lines in a
# traceback)
INTERFACE_CHECK = """def run(robot, task):
    # the harness's own check that a world supports the documented interface (not a skill, not the task)
    frames = robot.look()
    for name, f in frames.items():
        robot.show(name, f.rgb)
        print("camera", name, f.rgb.shape, "depth seen on", int((f.depth == f.depth).mean() * 100), "% of the pixels")
    for arm in ("left", "right"):
        s = robot.state(arm)
        print(arm, "state", s)
        p = s["tcp_mm"]
        print(arm, "move", robot.move(arm, (p[0], p[1], p[2] - 30), s["approach_dir"], s["closing_dir"]))
        print(arm, "gripper", robot.set_gripper(arm, 40), robot.set_gripper(arm, 88))
        print(arm, "home", robot.home(arm))
"""  # noqa: E501
# condition F's starting practice file
PRACTICE_START = Path(__file__).resolve().parent / "fixtures" / "practice_start.py"


def check_world(code):
    from evo.sim2sim.practice_run import check_world as chk

    return chk(code)


def check_practice(code):
    """-> the reasons a practice file (condition F: scene requests and self-check) is not taken."""
    from evo.sim2sim.oracle_run import check_practice as chk

    return chk(code)


def _batch(run_one, jobs, items):
    with ThreadPoolExecutor(max_workers=int(jobs)) as ex:
        return list(ex.map(run_one, items))


def _task_text(out_dirs):
    txt = Path(out_dirs[0]).parent / "task.txt"
    if not txt.exists():
        txt.write_text(TEXT)
    return txt


def _taken(d, rid, program, scene, r):
    res, why = provenance.accept(d, rid, program, scene)
    if res is not None:
        return res
    return dict(
        ok=False,
        ended="the practice run failed (an error of the harness or a crash of the simulation; "
        f"{why}): " + r.stderr[-300:],
    )


def practice(program, world, seeds, out_dirs, cfg, time_limit=None, validate=False):
    """A program on scenes (seeds) of a practice world, in MuJoCo -> one result per seed."""
    txt = _task_text(out_dirs)

    def one(sd):
        s, d = sd
        try:
            provenance.must_be_new(d)
            rid = provenance.new_run_id()
            args = [
                "--world",
                world,
                "--seed",
                s,
                "--program",
                program,
                "--out",
                d,
                "--task-text-file",
                txt,
                "--time-limit",
                time_limit or EPISODE_S,
                "--run-id",
                rid,
            ] + (["--validate"] if validate else [])
            r = subprocess.run(
                [sys.executable, "-I", "-m", "evo.sim2sim.practice_run"] + [str(x) for x in args],
                capture_output=True,
                text=True,
                env=target.child_env(MUJOCO_GL="egl"),
                timeout=900,
            )
            return _taken(d, rid, program, world, r)
        except subprocess.TimeoutExpired:
            return dict(ok=False, ended="the practice run was stopped (wall-clock limit)")
        except Exception as e:
            return dict(ok=False, ended=f"runner error: {type(e).__name__}: {str(e)[:200]}")

    return _batch(one, cfg["practice_jobs"], list(zip(seeds, out_dirs)))


def oracle_practice(
    program, setup, seeds, out_dirs, private_dirs, cfg, time_limit=None, validate=False
):
    """Condition F: a program on scenes of a practice file IN THE TARGET SIMULATOR, judged by the
    developer's own self-check (oracle_run.py). What the official judge would have said stays in
    private_dirs."""
    txt = _task_text(out_dirs)

    def one(sdp):
        s, d, p = sdp
        try:
            provenance.must_be_new(d)
            provenance.must_be_new(p)
            rid = provenance.new_run_id()
            r = target.maniskill(
                "evo.sim2sim.oracle_run",
                "--setup",
                setup,
                "--seed",
                s,
                "--program",
                program,
                "--out",
                d,
                "--private",
                p,
                "--task-text-file",
                txt,
                "--time-limit",
                time_limit or EPISODE_S,
                "--run-id",
                rid,
                *(["--validate"] if validate else []),
                timeout=900,
            )
            return _taken(d, rid, program, setup, r)
        except subprocess.TimeoutExpired:
            return dict(ok=False, ended="the practice run was stopped (wall-clock limit)")
        except Exception as e:
            return dict(ok=False, ended=f"runner error: {type(e).__name__}: {str(e)[:200]}")

    return _batch(one, cfg["target_jobs"], list(zip(seeds, out_dirs, private_dirs)))
