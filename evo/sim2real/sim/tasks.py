"""The base task of a practice episode and the Episode itself.

insert_varied is the simulator's own task: a cylinder with a hole and a stand with one vertical
stick, with sizes, colours, weights and places varied (scenes.py). A session's episodes run on an
empty table (scenes.empty) that a world fills; when the world sets a task of its own (goal() and
success()), its text and its check replace this task's (practice.py), and this task's verdict is
kept beside them as simulator_ok.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from . import scenes
from .api import Robot
from .grippers import GripperSim


@dataclass(frozen=True)
class Task:
    name: str
    text: str
    judge: Callable  # S -> dict(ok, ...): TRUE state, at the episode's end
    time_limit_s: float  # robot time
    scene: Callable  # seed -> the task's own scene for that seed


TASKS = {
    "insert_varied": Task(
        "insert_varied",
        "Task: put the cylinder on the stick. A cylinder with a hole and a stand with one "
        "vertical stick are on the table in "
        "front of the robot. Thread the cylinder onto the stick, so that the stick passes through "
        "its hole, and let go of it: "
        "at the end the cylinder must be on the stick, the robot not touching it, and the stand "
        "upright on the table. The "
        "task requires mm level precision.",
        lambda S: S.judge_insert(),
        600.0,
        scenes.sample,
    )
}


class Episode:
    """One episode: the simulation, the robot a program gets, the judge."""

    def __init__(
        self,
        task,
        seed=0,
        sensors="d415",
        record=False,
        time_limit_s=None,
        segmenter=None,
        scene=None,
    ):
        """scene: this scene instead of the task's own for `seed`; the seed then only sets the
        episode's sensor errors (camera calibration, depth scale and noise)."""
        self.task = TASKS[task] if isinstance(task, str) else task
        self.seed, self.sensors = int(seed), sensors
        self.scene = scene if scene is not None else self.task.scene(self.seed)
        self.layout = scenes.layout(self.scene)
        self.S = GripperSim(self.scene, seed=self.seed, sensors=sensors, record=record)
        self.robot = Robot(
            self.S,
            time_limit_s=self.task.time_limit_s if time_limit_s is None else time_limit_s,
            segmenter=segmenter,
        )
        self.text = self.task.text
        self.verdict = None

    def finish(self):
        """Let the scene come to rest for 1 s, then judge it. (Idempotent.)"""
        if self.verdict is None:
            self.S.run(1.0)
            self.verdict = dict(
                self.task.judge(self.S),
                task=self.task.name,
                seed=self.seed,
                robot_s=round(self.robot.time_s() - 1.0, 1),
            )
        return self.verdict
