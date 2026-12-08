"""The practice simulator: the program and world rules, an episode in a world, and the sandbox."""
import json
import subprocess
import sys

import pytest

from evo import config, sandbox
from evo.sim2real.sim import practice, scenes

WORLD = '''import numpy as np

def scene(scene, rng):
    x = -0.30 + 0.04 * float(rng.uniform(-1, 1))
    scene["mjcf"] = ('<mujoco><worldbody><body name="w_block" pos="%.3f 0.16 0.021"><freejoint name="w_block_joint"/>'
                     '<geom type="box" size=".02 .02 .02" mass=".05" rgba=".8 .2 .2 1"/></body></worldbody></mujoco>' % x)
    return scene

def goal(scene, rng):
    return "Push the red block at least 30 mm away from where it starts, and take the hand off it."

def success(state):
    d = float(np.linalg.norm(np.array(state.pos("w_block"))[:2] - np.array(state.start["w_block"])[:2]))
    return {"ok": d > 30 and not state.touching("w_block")["robot"], "moved_mm": d}
'''
PUSH = '''def run(robot, task):
    for y in (40, 290):
        robot.move("left", (-300, y, 28), (0, 0, -1), (0, 1, 0))
    robot.move("left", (-300, 290, 200), (0, 0, -1), (0, 1, 0))
    print("truth", robot.truth() is not None)
'''


def test_program_rules():
    assert practice.check_program(PUSH) == []
    assert practice.check_program("import os\ndef run(robot, task):\n    os.system('id')\n")
    assert practice.check_program("def run(robot, task):\n    open('x')\n")
    assert practice.check_program("def run(robot, task):\n    robot._S\n")
    assert practice.check_program("x = 1\n") == ["it does not define run(robot, task)"]


def test_world_rules():
    assert practice.check_world(WORLD) == []
    assert practice.check_world("def goal(scene, rng):\n    return 'x'\n")          # goal() without success()
    assert practice.check_world("import subprocess\ndef scene(scene, rng):\n    return scene\n")


def test_empty_scene_and_world_scene():
    sc = scenes.empty(7)
    assert sc["seed"] == 7 and sc["arm"] == "left" and set(scenes.WITHOUT) <= set(sc["without"])
    assert scenes.describe(sc).startswith("an empty table, the left arm alone")
    with pytest.raises(ValueError):
        scenes.world_scene(dict(sc, mjcf='<mujoco><worldbody><body name="block"/></worldbody></mujoco>'), sc)   # names start with w_


@pytest.mark.gpu
@pytest.mark.lab
def test_episode_in_a_world(tmp_path):
    (tmp_path / "p.py").write_text(PUSH); (tmp_path / "w.py").write_text(WORLD)
    for prac in (True, False):
        r = practice.run_sandboxed("insert_varied", 3, tmp_path / "p.py", tmp_path / f"e{prac}", trace=True, scene=scenes.empty(3),
                                   practice=prac, world=tmp_path / "w.py", wall_s=600.0)
        assert r["judged_by"] == "world" and r["ok"] and r["world_check"]["moved_mm"] > 30, r
        out = (tmp_path / f"e{prac}" / "output.txt").read_text()
        assert "# the world's own task: Push the red block" in out and f"truth {prac}" in out


@pytest.mark.gpu
@pytest.mark.lab
def test_refused_program_is_not_run(tmp_path):
    (tmp_path / "p.py").write_text("import os\ndef run(robot, task):\n    pass\n"); (tmp_path / "w.py").write_text(WORLD)
    r = practice.run_sandboxed("insert_varied", 1, tmp_path / "p.py", tmp_path / "e", scene=scenes.empty(1), world=tmp_path / "w.py", wall_s=300.0)
    assert str(r["ended"]).startswith("refused") and not r["ok"]


@pytest.mark.gpu
def test_sandbox_is_closed(tmp_path):
    assert sandbox.selftest()["ok"]
    code = ("import os, socket, json\ntry:\n    socket.create_connection(('1.1.1.1', 53), timeout=2); net = True\nexcept OSError:\n    net = False\n"
            "print(json.dumps(dict(net=net, home=os.environ.get('HOME'), keys=sorted(k for k in os.environ if 'KEY' in k or 'TOKEN' in k), "
            f"configs=os.path.exists({str(config.CONFIGS)!r}), runs=os.path.exists({str(config.RUNS)!r}))))\n")
    prog, out, sock = tmp_path / "p", tmp_path / "o", tmp_path / "s"
    for d in (prog, out, sock):
        d.mkdir()
    got = json.loads(subprocess.run(sandbox.program_cmd([sys.executable, "-c", code], prog, out, sock), capture_output=True, text=True, timeout=120).stdout)
    assert got == dict(net=False, home="/tmp", keys=[], configs=False, runs=False), got
