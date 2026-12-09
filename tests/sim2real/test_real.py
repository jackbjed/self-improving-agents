"""The physical execution path without the robot: the task settings, the operator's verdict rule,
the rig's safety limits, and whole episodes on the simulated rig (the episode server's sim backend,
the program's host in the sandbox, a world's scene and check): one that returns, then the feedback
pack's refusal of a run that is not the robot's, and one that the fourth safety stop ends."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from evo.sim2real import feedback
from evo.sim2real.real import run

WORLD = (Path(__file__).resolve().parent / "fixtures" / "world.py").read_text()
PROGRAM = """def run(robot, task):
    print("refused:", robot.move("left", (-300, 40, 5), (0, 0, -1), (0, 1, 0))["why"])
    for y in (40, 290):
        r = robot.move("left", (-300, y, 28), (0, 0, -1), (0, 1, 0))
        print("move", y, r["done"], r["why"])
    robot.move("left", (-300, 290, 200), (0, 0, -1), (0, 1, 0))
    robot.home("left")
"""
PUSHES = """def run(robot, task):
    for k in range(1, 6):
        robot.move("left", (-300, 40, 28), (0, 0, -1), (0, 1, 0))
        r = robot.move("left", (-300, 290, 28), (0, 0, -1), (0, 1, 0))
        print("push", k, r["done"], r["moved"], r["why"])
"""


def args(**kw):
    d = dict(
        sponge=None,
        scrub=None,
        sponge_on=None,
        pieces=None,
        target=None,
        backend="robot",
        mode="live",
        verdict=None,
        note="",
        held_question="held?",
        count=None,
    )
    return SimpleNamespace(**dict(d, **kw))


def test_task_settings():
    ins, sw = run.task_config("insertion"), run.task_config("sweeping")
    assert (
        ins["text"].startswith("Task: put the cylinder on the stick.")
        and "1.5 mm wider than the stick" in ins["text"]
    )
    assert ins["rig"] == dict(time=2.5, trajectories=400) and sw["rig"] == dict(
        time=3.0, trajectories=800
    )
    t = run.sweep_text(
        args(sponge="Yellow", pieces="dried  lentils", target="white paper", scrub="green"), sw
    )
    assert t == (
        "Pick up the yellow sponge with the green scrubbing side and use it to sweep the dried "
        "lentils on the table into the "
        "target area, the white sheet of paper. Every one of them should end up inside that area. "
        "Leave everything else "
        "on the table where it is."
    )
    assert run.sweep_text(args(), sw) is None
    for bad in (
        dict(sponge="yellow"),
        dict(sponge="mauve", pieces="beans", target="white paper"),
        dict(sponge="red", pieces="beans", target="white"),
    ):
        with pytest.raises(SystemExit):
            run.sweep_text(args(**bad), sw)


def test_operator_verdict(monkeypatch):
    """success = the task's end state held, nothing knocked off, no intervention, the run not
    interrupted."""
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    for answers, interrupted, ok in (
        (["y", "n", "n", ""], False, True),
        (["y", "y", "n", ""], False, False),
        (["y", "n", "y", "x"], False, False),
        (["y", "n", "n", ""], True, False),
        (["n", "n", "n", ""], False, False),
    ):
        it = iter(answers)
        monkeypatch.setattr("builtins.input", lambda q: next(it))
        v = run.verdict(args(), {}, interrupted, {})
        assert v["by"] == "operator" and v["success"] is ok
    it = iter(["n", "20", "19", "n", "n", ""])  # (a sweep: the count is kept beside the verdict)
    monkeypatch.setattr("builtins.input", lambda q: next(it))
    v = run.verdict(args(count=run.task_config("sweeping")["count"]), {}, False, {})
    assert (v["inside"], v["total"], v["fraction"], v["success"]) == (19, 20, 0.95, False)
    assert run.verdict(args(mode="dry"), {}, False, {})["success"] is None
    assert run.verdict(args(), {}, False, dict(fake=True))["success"] is None


def test_verdict_after_the_run(tmp_path):
    (tmp_path / "result.json").write_text(json.dumps(dict(verdict=None)))
    run.set_verdict(
        SimpleNamespace(
            dir=str(tmp_path),
            result="fail",
            knocked_off=True,
            intervened=False,
            note="tipped",
            inside=3,
            total=12,
        )
    )
    v = json.loads((tmp_path / "result.json").read_text())["verdict"]
    assert v["success"] is False and v["knocked_off"] and (v["inside"], v["total"]) == (3, 12)
    with pytest.raises(SystemExit):
        run.set_verdict(
            SimpleNamespace(
                dir=str(tmp_path),
                result="success",
                knocked_off=False,
                intervened=False,
                note="",
                inside=3,
                total=None,
            )
        )


@pytest.mark.lab
def test_rig_limits_refuse_unsafe_trajectories():
    """The arm server's second check, which the simulated rig's server applies too: joints within
    the rig's range, the tool point in its box over the table, a trajectory that starts at the
    arm."""
    from evo.sim2real.real import twin
    from evo.sim2real.sim import grippers, scenes

    rig = twin.load_rig()
    lim = twin.Limits(rig, twin.Kin(rig, {}))
    # (the left arm's start pose)
    q = grippers.GripperSim(scenes.empty(1), sensors="ideal").arms["L"].home
    assert lim.check_traj(np.array([0.0, 1.0]), np.array([q, q]), q) is None
    far = q.copy()
    far[0] = 3.5  # (beyond joint 1's range)
    assert lim.check_traj(np.array([0.0, 1.0]), np.array([q, far]), q)
    # (does not start where the arm is)
    assert lim.check_traj(np.array([0.0, 1.0]), np.array([q, q]), q + 0.2)


def rehearse(tmp_path, program, tag, *options):
    """One episode of the program on the simulated rig, in the fixture world as a session's task
    world -> (the run's directory, its result, the program's output)."""
    session = tmp_path / "session"
    (session / "worlds").mkdir(parents=True)
    (session / "worlds" / "w00.py").write_text(WORLD)
    (session / "program.py").write_text(program)
    (session / "result.json").write_text(json.dumps(dict(task_world=0)))
    run.main(
        [
            "program",
            "--task",
            "insertion",
            "--program",
            str(session / "program.py"),
            "--backend",
            "sim",
            "--mode",
            "live",
            "--seed",
            "3",
            "--out-root",
            str(tmp_path / "runs"),
            "--tag",
            tag,
            *options,
        ]
    )
    d = next((tmp_path / "runs").iterdir())
    r = json.loads((d / "result.json").read_text())
    return d, r, (d / "program" / "output.txt").read_text()


@pytest.mark.gpu
@pytest.mark.sam3
@pytest.mark.lab
def test_episode_on_the_simulated_rig(tmp_path):
    d, r, text = rehearse(tmp_path, PROGRAM, "push")
    assert r["backend"] == "sim" and r["program_result"]["ended"] == "returned"
    assert "refused: the tool point may not go below 10 mm above the table" in text
    assert "# task: Push the red block" in text  # (the world's own task text)
    assert (
        r["verdict"]["by"].startswith("the world's success()")
        and r["verdict"]["world_check"]["moved_mm"] > 0
    )
    assert (
        (d / "frames").exists() is True
        and (d / "actions.jsonl").read_text().strip()
        and (d / "skill" / "world.py").exists()
    )
    (tmp_path / "pack").mkdir()
    (tmp_path / "pack" / "manifest.json").write_text(
        json.dumps(dict(episodes=[dict(name="R1", run=str(d))]))
    )
    with pytest.raises(SystemExit, match="not a live episode on the robot"):
        feedback.build(tmp_path / "pack" / "manifest.json")
    assert not any(Path(tmp_path / "pack").glob("R1/episode.json"))


@pytest.mark.gpu
@pytest.mark.sam3
@pytest.mark.lab
def test_the_fourth_safety_stop_ends_the_episode(tmp_path):
    """A move that ends in the arm server's safety stop answers "SAFETY STOP: ..." and the program
    goes on; max_stops=3 of them are allowed, and the fourth ends the episode. (The simulated rig's
    server is told to stop at 6 N, so that every push against the block ends in a safety stop.)"""
    d, r, text = rehearse(tmp_path, PUSHES, "stops", "--sim-force-abort", "6")
    for k in (1, 2, 3):
        assert f"push {k} False True SAFETY STOP: " in text
    assert "push 4" not in text
    assert "EPISODE ENDS: 4 safety stops of the arm server" in text
    result = r["program_result"]
    assert result["safety_stops"] == 4
    assert result["ended"].startswith("ended: 4 safety stops of the arm server")
