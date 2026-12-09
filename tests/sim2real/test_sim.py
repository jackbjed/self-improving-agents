"""The practice simulator: the program and world rules, an episode in a world, and the sandbox."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from evo import config, sandbox
from evo.program_check import check_program
from evo.sim2real.sim import practice, scenes

WORLD = (Path(__file__).resolve().parent / "fixtures" / "world.py").read_text()
PUSH = """def run(robot, task):
    for y in (40, 290):
        robot.move("left", (-300, y, 28), (0, 0, -1), (0, 1, 0))
    robot.move("left", (-300, 290, 200), (0, 0, -1), (0, 1, 0))
    print("truth", robot.truth() is not None)
"""


def test_program_rules():
    assert check_program(PUSH) == []
    assert check_program("import os\ndef run(robot, task):\n    os.system('id')\n")
    assert check_program("def run(robot, task):\n    open('x')\n")
    assert check_program("def run(robot, task):\n    robot._S\n")
    assert check_program("x = 1\n") == ["it does not define run(robot, task)"]


def test_world_rules():
    assert practice.check_world(WORLD) == []
    # goal() without success()
    assert practice.check_world("def goal(scene, rng):\n    return 'x'\n")
    assert practice.check_world("import subprocess\ndef scene(scene, rng):\n    return scene\n")


def test_empty_scene_and_world_scene():
    sc = scenes.empty(7)
    assert sc["seed"] == 7 and sc["arm"] == "left" and set(scenes.WITHOUT) <= set(sc["without"])
    assert scenes.describe(sc).startswith("an empty table, the left arm alone")
    with pytest.raises(ValueError):
        # names start with w_
        scenes.world_scene(
            dict(sc, mjcf='<mujoco><worldbody><body name="block"/></worldbody></mujoco>'), sc
        )


def test_a_camera_own_depth_setting_holds_over_the_common_one():
    """A world may set a depth parameter for all cameras and again for one of them (the brief:
    "for all of them, or under "scene", ... for that one"). Such a scene used to pass the check and
    then fail to build: TypeError, dict() got multiple values for keyword argument 'subpx'."""
    cameras = dict(depth=dict(noise_px=0.1, dropout=0.2), scene=dict(depth=dict(noise_px=0.3)))
    assert scenes.world_cameras(cameras) == cameras
    base = dict(subpx=0.08, dropout=0.0, corr=0.5)
    calib = {cam: (0.003, 0.5) for cam in scenes.CAMERAS}
    P, Z, *_ = scenes.camera_models(dict(cameras=cameras), base, 0.275, calib)
    assert P["scene"] == dict(subpx=0.3, dropout=0.2, corr=0.5)
    assert P["left_wrist"] == P["right_wrist"] == dict(subpx=0.1, dropout=0.2, corr=0.5)
    assert set(Z.values()) == {0.275} and base == dict(subpx=0.08, dropout=0.0, corr=0.5)


@pytest.mark.gpu
@pytest.mark.lab
def test_episode_in_a_world(tmp_path):
    (tmp_path / "p.py").write_text(PUSH)
    (tmp_path / "w.py").write_text(WORLD)
    for prac in (True, False):
        r = practice.run_sandboxed(
            "insert_varied",
            3,
            tmp_path / "p.py",
            tmp_path / f"e{prac}",
            trace=True,
            scene=scenes.empty(3),
            practice=prac,
            world=tmp_path / "w.py",
            wall_s=600.0,
        )
        assert r["judged_by"] == "world" and r["ok"] and r["world_check"]["moved_mm"] > 30, r
        out = (tmp_path / f"e{prac}" / "output.txt").read_text()
        assert "# the world's own task: Push the red block" in out and f"truth {prac}" in out


@pytest.mark.gpu
@pytest.mark.lab
def test_refused_program_is_not_run(tmp_path):
    (tmp_path / "p.py").write_text("import os\ndef run(robot, task):\n    pass\n")
    (tmp_path / "w.py").write_text(WORLD)
    r = practice.run_sandboxed(
        "insert_varied",
        1,
        tmp_path / "p.py",
        tmp_path / "e",
        scene=scenes.empty(1),
        world=tmp_path / "w.py",
        wall_s=300.0,
    )
    assert str(r["ended"]).startswith("refused") and not r["ok"]


@pytest.mark.gpu
def test_an_episode_stopped_at_the_wall_clock_limit_is_marked(tmp_path):
    (tmp_path / "p.py").write_text(PUSH)
    (tmp_path / "w.py").write_text(WORLD)
    r = practice.run_sandboxed(
        "insert_varied",
        1,
        tmp_path / "p.py",
        tmp_path / "e",
        scene=scenes.empty(1),
        world=tmp_path / "w.py",
        wall_s=0.2,
    )
    # (a failure of the program, apart from a crash: evaluate.summary)
    assert r["wall_clock_limit"] and not r["no_result"] and not r["ok"] and r["robot_s"] is None, r
    assert not (tmp_path / "e" / "result.json").exists()


@pytest.mark.gpu
def test_sandbox_is_closed(tmp_path):
    assert sandbox.selftest()["ok"]
    code = (
        "import os, socket, json\ntry:\n    socket.create_connection(('1.1.1.1', 53), timeout=2); "
        "net = True\nexcept OSError:\n    net = False\n"
        "print(json.dumps(dict(net=net, home=os.environ.get('HOME'), keys=sorted(k for k in "
        "os.environ if 'KEY' in k or 'TOKEN' in k), "
        f"configs=os.path.exists({str(config.CONFIGS)!r}), "
        f"runs=os.path.exists({str(config.RUNS)!r}))))\n"
    )
    prog, out, sock = tmp_path / "p", tmp_path / "o", tmp_path / "s"
    for d in (prog, out, sock):
        d.mkdir()
    got = json.loads(
        subprocess.run(
            sandbox.program_cmd([sys.executable, "-c", code], prog, out, sock),
            capture_output=True,
            text=True,
            timeout=120,
        ).stdout
    )
    assert got == dict(net=False, home="/tmp", keys=[], configs=False, runs=False), got
