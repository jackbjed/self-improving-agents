"""The syntax check of agent-written code (program_check.py), which Sim2Sim and Sim2Real share."""

import pytest

from evo.program_check import check_program
from evo.sim2real.sim import practice

RUN = "def run(robot, task):\n"
REFUSED = {
    "an import outside the list": "import os\n" + RUN + "    os.system('id')\n",
    "a relative import": "from . import core\n" + RUN + "    pass\n",
    "a builtin that reaches files": RUN + "    open('x')\n",
    "getattr": RUN + "    getattr(robot, 'x')\n",
    "a private attribute": RUN + "    robot._S\n",
    "a file function of numpy": "import numpy as np\n" + RUN + "    np.load('x.npy')\n",
    "the same, imported by name": "from numpy import load\n" + RUN + "    load('x.npy')\n",
    "a module an allowed library carries": "import cv2\n" + RUN + "    cv2.os.listdir('/')\n",
    "a dunder name as a string": RUN + "    '__globals__'\n",
    # a private attribute is allowed on a name called self: the name cannot be given to anything
    "self rebound": RUN + "    self = robot.move\n    g = self.__globals__\n",
    "self rebound by a loop": RUN + "    for self in [robot]:\n        self._S\n",
    "self as a second argument": "def f(a, self):\n    return self._S\n"
    + RUN
    + "    f(0, robot)\n",
    "cls as a keyword argument": "def f(*, cls):\n    return cls._S\n" + RUN + "    f(cls=robot)\n",
    "self as a lambda's argument": RUN + "    (lambda a, self: self._S)(0, robot)\n",
}
ALLOWED = {
    "a plain program": "import numpy as np\n" + RUN + "    robot.move('left', np.zeros(3))\n",
    "a class with private attributes of its own": (
        "class K:\n    def __init__(self):\n        self._x = 1\n    def f(self):\n"
        "        return self._x\n" + RUN + "    K().f()\n"
    ),
    "a class method": "class K:\n    @classmethod\n    def f(cls):\n        return cls._n\n"
    + RUN
    + "    K.f()\n",
}
# Known to pass: the check is a first line, not a boundary (program_check.py).
NOT_CAUGHT = {
    "a private name through operator": (
        "import operator\n" + RUN + "    operator.attrgetter('_' + 'S')(robot)\n"
    ),
    "a dunder name put together": RUN + "    name = '__glo' + 'bals__'\n",
    "an allowed library's function replaced": (
        "import numpy as np\n" + RUN + "    np.linalg.norm = lambda v: 0.0\n"
    ),
}


@pytest.mark.parametrize("what", REFUSED)
def test_refused(what):
    assert check_program(REFUSED[what]), what


@pytest.mark.parametrize("what", ALLOWED)
def test_allowed(what):
    assert check_program(ALLOWED[what]) == []


@pytest.mark.parametrize("what", NOT_CAUGHT)
def test_known_to_pass(what):
    assert check_program(NOT_CAUGHT[what]) == []


def test_messages():
    assert check_program("x = 1\n") == ["it does not define run(robot, task)"]
    assert check_program("def run(:\n") == ["line 1: syntax error: invalid syntax"]
    assert check_program(REFUSED["self rebound"]) == [
        "line 2: self cannot be assigned to (it is a method's first argument only)"
    ]
    assert len(check_program(RUN + "    open('x')\n" * 30)) == 12  # (the first twelve reasons)


def test_a_world_file():
    scene = "def scene(scene, rng):\n    return scene\n"
    assert check_program(scene, needs=("scene", "success")) == []
    assert check_program("x = 1\n", needs=("scene",)) == [
        "it defines none of scene(scene, rng), robot(robot, rng, kit), goal(scene, rng) "
        "and success(state)"
    ]
    assert check_program("import subprocess\n" + scene, needs=("scene",))
    # a task of the world's own has its text and its check: only where a world can define one
    success = "def success(state):\n    return True, {}\n"
    assert check_program(scene + success, needs=("scene", "success")) == []
    assert practice.check_world(scene) == []
    assert "come together" in practice.check_world(scene + success)[0]


def test_the_sim2real_rules_are_these_rules():
    """Sim2Real's own check missed the rules on self and cls, and a program there shares its
    process with the simulation's true state."""
    assert practice.check_program is check_program
    assert practice.check_world(
        REFUSED["self rebound"].replace("run(robot, task)", "scene(s, rng)")
    )
