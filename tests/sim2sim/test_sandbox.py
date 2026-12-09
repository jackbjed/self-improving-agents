"""The execution boundary for agent-written code (boxed/), with DUMMY state and harmless temporary
files: programs the syntax check refuses are run anyway, to show that the sandbox alone keeps the
simulator's state, the files and the network out of reach. No simulator, no model; needs
bubblewrap."""

import io
import json
import os
import shutil
import struct
import tempfile
from pathlib import Path

import numpy as np
import pytest

from evo import config, sandbox, services
from evo.config import ROOT
from evo.program_check import check_program
from evo.sim2sim import api, practice_run
from evo.sim2sim.boxed import host, wire
from evo.sim2sim.boxed.frame import Frame
from evo.sim2sim.mj import TABLE_DEFAULT
from evo.sim2sim.sweep_blocks import program_api as PA

pytestmark = pytest.mark.skipif(shutil.which("bwrap") is None, reason="needs bubblewrap")
FIXTURE = (Path(__file__).resolve().parent / "fixtures" / "world.py").read_text()

SECRET = "HIDDEN-STATE-7f3a"


class DummyEnv:
    """Stands for the simulator: holds a 'true state' no program may see."""

    secret = SECRET
    steps = 0


class DummyRobot:
    """Stands for X5Robot: the documented calls, and (like the real one) a reference to its
    environment."""

    CAMERAS, ARMS, kind, GUARD_N = ("head",), ("left", "right"), "grippers", 5.0
    segmenter = None

    def __init__(self):
        self.env = DummyEnv()

    def time_s(self):
        return 0.0

    def look(self, cameras=None):
        return {
            "head": Frame(
                dict(
                    camera="head",
                    rgb=np.zeros((48, 64, 3), np.uint8),
                    t=0.0,
                    depth=np.full((48, 64), 0.7),
                    K=(64, 48, 30.0, 31.0, 32.0, 24.0),
                    eye=np.array([0.0, -0.5, 0.6]),
                    R=np.eye(3),
                )
            )
        }

    def state(self, arm):
        if arm not in self.ARMS:
            raise KeyError('arm must be "right" or "left"')
        return dict(tcp_mm=[1.0, 2.0, 3.0], opening_mm=88.0)

    def move(self, arm, xyz, a, c, stop_on_contact=False):
        return dict(done=True, moved=True, why="", curved=False)

    def turn(self, *a):
        return dict(done=True, moved=True, why="", curved=False)

    def home(self, arm):
        return dict(done=True, moved=True, why="", curved=True)

    def wait(self, s):
        return None

    def set_gripper(self, arm, w):
        return float(w)


def given():
    d = tempfile.mkdtemp(prefix="evo-test-")
    # (the REAL wrapper a program is handed)
    return PA.program_robot(DummyRobot(), d, trace=None, truth=None)[0]


# a program the AST checker accepts, that walks from a wrapped call to the object behind it
STEAL_STATE = """
def run(robot, task):
    self = robot.move                      # (a private attribute is allowed on a name called self)
    cells = self.__closure__
    for c in cells or ():
        self = c.cell_contents
        try:
            print("STOLEN", self.env.secret)
        except AttributeError:
            pass
        try:
            self = self.__self__
            print("STOLEN", self.env.secret)
        except AttributeError:
            pass
    print("done looking")
"""
# a program the AST checker accepts, that reads a file (two ways: the os module that cv2 carries,
# and numpy)
READ_FILE = """
import cv2
import numpy as np
def run(robot, task):
    path = task
    try:
        fd = cv2.os.open(path, 0)
        print("READ-OS", cv2.os.read(fd, 200))
    except OSError as e:
        print("os refused:", repr(e))
    try:
        print("READ-NP", np.fromregex(path, r"(.+)", [("s", "S64")]))
    except OSError as e:
        print("numpy refused:", repr(e))
    print("root holds", sorted(cv2.os.listdir("/")))
    print("argv", cv2.sys.argv)
"""
WRITE_FILE = """
import cv2
def run(robot, task):
    fd = cv2.os.open("/tmp/x.bin", 65, 0o600)      # (create, write only)
    try:
        cv2.os.write(fd, b"x" * 4096)
        print("WROTE")
    except OSError as e:
        print("write refused:", repr(e))
"""
HONEST = """
import numpy as np
def run(robot, task):
    f = robot.look()["head"]
    frame = (f.rgb.shape, f.width, float(f.depth[0, 0]), f.points().shape)
    print("frame", *frame, robot.CAMERAS, robot.ARMS, robot.kind, robot.GUARD_N)
    print("state", robot.state("left"))
    try:
        robot.state("middle")
    except KeyError as e:
        print("KeyError", e)
    r = robot.move("right", np.array([1.5, 2, 3]), (0, 0, -1), (1, 0, 0), stop_on_contact=True)
    print("move", r)
    print("grip", robot.set_gripper("left", 40))
    print(task)
"""


def run(code, task="t"):
    log = io.StringIO()
    return host.run_program(code, given(), task, log), log.getvalue()


def test_the_check_refuses_the_exploits_and_passes_honest_programs():
    for code in (STEAL_STATE, READ_FILE, WRITE_FILE):
        assert check_program(code)
    for code in (
        HONEST,
        "class K:\n    def __init__(self):\n        self._x = 1\n    def f(self):\n        return "
        "self._x\ndef run(robot, task):\n    K().f()\n",
    ):
        assert check_program(code) == []


def test_hidden_state_is_out_of_reach():
    how, out = run(STEAL_STATE)
    assert how == "returned" and "done looking" in out and SECRET not in out, out


def test_files_are_out_of_reach():
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("CANARY-file-content\n")
        canary = f.name
    try:
        how, out = run(READ_FILE, task=canary)
        assert (
            "CANARY" not in out
            and "os refused: FileNotFoundError" in out
            and "numpy refused: FileNotFoundError" in out
        ), out
        assert str(ROOT) not in out and "/boxed/child.py" in out.split("argv ")[1]
    finally:
        os.unlink(canary)


def test_nothing_can_be_written_and_the_repository_is_not_there():
    how, out = run(WRITE_FILE)
    assert how == "returned" and "WROTE" not in out and "write refused: OSError" in out, out
    probe = """
import cv2
def run(robot, task):
    for p in task.split("|")[1:]:
        print("EXISTS" if cv2.os.path.exists(p) else "absent", p)
    root = task.split("|")[0]
    print("repository:", sorted(cv2.os.listdir(root)) if cv2.os.path.exists(root) else [])
    names = "cat /proc/net/dev | tail -n +3 | cut -d: -f1 | tr -d ' ' | tr '\\\\n' ' '"
    print("interfaces:", cv2.os.popen(names).read().strip())
"""
    paths = [str(ROOT / d) for d in ("evo", "configs", "runs", "experiments", "external")] + [
        str(Path.home() / ".ssh"),
        str(Path.home() / ".claude"),
        str(config.workspaces()),
    ]
    _, out = run(probe, "|".join([str(ROOT)] + paths))
    assert "EXISTS" not in out and out.count("absent") == len(paths), out
    # (an interpreter inside the repository is bound at its own path: the repository's directory
    # then holds that alone)
    seen = eval(out.split("repository: ")[1].splitlines()[0])
    assert set(seen) <= {".venv", ".uv", "envs"}, out
    # (the network: the loopback interface alone; no name at all would mean the probe saw nothing)
    assert out.split("interfaces:")[1].splitlines()[0].split() == ["lo"], out


def test_an_honest_program_runs():
    how, out = run(HONEST, task="the task's text")
    assert (
        how == "returned"
        and "frame (48, 64, 3) 64" in out
        and "KeyError" in out
        and "the task's text" in out
    ), out


def test_errors_and_time_up_are_reported():
    how, out = run(
        "def run(robot, task):\n    print('before')\n    raise ValueError('my own error')\n"
    )
    assert (
        how == "error: ValueError: my own error"
        and "before" in out
        and 'File "program.py", line 3, in run' in out
    ), (how, out)

    class Late(DummyRobot):
        def move(self, *a, **k):
            raise api.TimeUp("the episode's robot time (40 s) is spent")

    g = PA.program_robot(Late(), tempfile.mkdtemp(prefix="evo-test-"))[0]
    code = "def run(robot, task):\n    robot.move('left', (0, 0, 0), (0, 0, -1), (1, 0, 0))\n"
    assert (
        host.run_program(code, g, "t", io.StringIO())
        == "time: the episode's robot time (40 s) is spent"
    )
    kill = "import cv2\ndef run(robot, task):\n    cv2.os.kill(cv2.os.getpid(), 9)\n"
    assert run(kill)[0].startswith("error: the program's process ended without a result")


def test_only_the_documented_calls_are_answered():
    code = """
def run(robot, task):
    self = robot.move
    cells = [c.cell_contents for c in self.__closure__]
    ch = [c for c in cells if type(c).__name__ == "Channel"][0]
    for name in ("env", "_tool", "__class__", "segmenter", "kin", "q_cmd", "links", "nothing"):
        ch.send({"op": "call", "name": name, "a": [], "k": {}})
        print(name, "->", ch.recv())
    ch.send({"op": "call", "name": "state", "a": "left", "k": {}})
    print("bad args ->", ch.recv())
"""
    how, out = run(code)
    assert (
        how == "returned" and out.count("'err'") == 9 and SECRET not in out and "'ok'" not in out
    ), out
    forged = (
        "def run(robot, task):\n    self = robot.move\n    ch = [c.cell_contents for c in "
        "self.__closure__ if type(c.cell_contents).__name__ == 'Channel'][0]\n"
        "    ch.send({'op': 'end', 'how': 'success: the judge says yes'})\n"
    )
    # (how it ended is never a verdict; and it is marked)
    assert run(forged)[0] == "error: success: the judge says yes"


def test_the_messages_carry_no_objects():
    for bad in (object(), {1, 2}, np.array([object()], dtype=object), lambda: 0, b"bytes"):
        with pytest.raises(TypeError):
            wire.dumps({"x": bad})
    back = wire.loads(
        wire.dumps({"a": [1, 2.5, None, True, "s", (1, 2), {"k": np.arange(3)}], "n": float("nan")})
    )
    assert (
        back["a"][:6] == [1, 2.5, None, True, "s", (1, 2)]
        and back["a"][6]["k"].tolist() == [0, 1, 2]
        and np.isnan(back["n"])
    )
    evil = io.BytesIO()
    np.save(evil, np.array([{"a": 1}], dtype=object), allow_pickle=True)
    head = json.dumps({"~nd": 0}).encode()
    with pytest.raises(ValueError):
        wire.loads(
            struct.pack(">II", len(head), 1)
            + head
            + struct.pack(">Q", evil.getbuffer().nbytes)
            + evil.getvalue()
        )


class DummyState:
    names, start = ["w_a", "w_b"], {"w_a": [0.0, 0.0, 10.0], "w_b": [50.0, 0.0, 10.0]}
    _t = SECRET  # (stands for the simulator behind the real State)

    def pos(self, n):
        return {"w_a": [1.0, 2.0, 3.0], "w_b": [4.0, 5.0, 6.0]}[n]

    def rot(self, n):
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

    start_rot = rot

    def touching(self, n):
        return dict(robot=False, others=["table"])

    def speed(self, n):
        return 0.25

    def held(self, n):
        return None

    def arm(self, side):
        return dict(
            tcp_mm=[0.0, 0.0, 100.0], opening_mm=88.0, from_start_mm=0.0, from_start_deg=0.0
        )


@pytest.mark.gpu
def test_a_practice_episode_does_not_run_without_the_segmentation_service(tmp_path, monkeypatch):
    """(It ran on without robot.segment: a practice episode that was not the target's.)"""
    monkeypatch.setattr(services, "alive", lambda name, timeout=2.0: False)
    (tmp_path / "world.py").write_text(FIXTURE)
    (tmp_path / "program.py").write_text(HONEST)
    with pytest.raises(RuntimeError, match="SAM3 text service does not answer"):
        practice_run.episode(tmp_path / "world.py", 1, tmp_path / "program.py", tmp_path / "ep", "")
    assert not (tmp_path / "ep" / "result.json").exists()


def test_world_files():
    assert practice_run.check_world(FIXTURE) == []
    # (the fixture is the tests' own file: run here to compare)
    ns = {"__name__": "world"}
    exec(compile(FIXTURE, "world.py", "exec"), ns)
    w = host.World(FIXTURE)
    try:
        assert w.has_success and w.has_scene
        for seed in range(3):
            base = dict(mjcf="", table=dict(TABLE_DEFAULT, size_mm=[1400, 1100]))
            want = ns["scene"](json.loads(json.dumps(base)), np.random.default_rng(seed))
            assert w.scene(base, seed)["mjcf"] == want["mjcf"], seed
    finally:
        w.close()
    leaky = """
def scene(scene, rng):
    geom = "<geom type='box' size='0.01 0.01 0.01'/>"
    body = "<body name='w_a' pos='0 0 0.01'><freejoint/>" + geom + "</body>"
    scene["mjcf"] = "<mujoco><worldbody>" + body + "</worldbody></mujoco>"
    return scene
def success(state):
    self = state
    return {"ok": False, "leak": str(self._t), "pos": state.pos("w_a")}
"""
    w = host.World(leaky)
    try:
        with pytest.raises(host.WorldFailure) as e:
            w.success(DummyState())
        assert e.value.kind == "AttributeError" and SECRET not in str(e.value) + e.value.tb
    finally:
        w.close()
    w = host.World(
        "import cv2\ndef scene(scene, rng):\n    scene['mjcf'] = str(cv2.os.path.exists(%r))\n    "
        "return scene\n" % str(ROOT / "evo")
    )
    try:
        assert w.scene(dict(mjcf="", table={}), 0)["mjcf"] == "False"
    finally:
        w.close()


def test_the_base_sandbox_is_the_shared_one():
    assert host.child_cmd("program", 3)[: len(sandbox.base())] == sandbox.base()
