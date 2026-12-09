"""A minimal world: one red block on the table, which the task asks to push away. A world is
restricted Python, under the same rules as a program: scene() puts bodies on the empty table (MJCF;
every name starts with w_), goal() gives the task's text, success() judges the episode on the
simulator's true state."""

import numpy as np


def scene(scene, rng):
    x = -0.30 + 0.04 * float(rng.uniform(-1, 1))  # metres, the robot's frame; the block's x varies
    scene["mjcf"] = (
        '<mujoco><worldbody><body name="w_block" pos="%.3f 0.16 0.021"><freejoint '
        'name="w_block_joint"/>'
        '<geom type="box" size=".02 .02 .02" mass=".05" rgba=".8 .2 .2 '
        '1"/></body></worldbody></mujoco>' % x
    )
    return scene


def goal(scene, rng):
    return "Push the red block at least 30 mm away from where it starts, and take the hand off it."


def success(state):
    moved = float(
        np.linalg.norm(np.array(state.pos("w_block"))[:2] - np.array(state.start["w_block"])[:2])
    )
    return {"ok": moved > 30 and not state.touching("w_block")["robot"], "moved_mm": moved}
