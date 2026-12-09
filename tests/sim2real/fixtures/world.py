# A stand-in practice world for the harness's own tests (not an agent's, not used in any
# experiment): a red block to push away.
import numpy as np


def scene(scene, rng):
    x = -0.30 + 0.04 * float(rng.uniform(-1, 1))
    scene["mjcf"] = (
        '<mujoco><worldbody><body name="w_block" pos="%.3f 0.16 0.021">'
        '<freejoint name="w_block_joint"/>'
        '<geom type="box" size=".02 .02 .02" mass=".05" rgba=".8 .2 .2 1"/>'
        "</body></worldbody></mujoco>" % x
    )
    return scene


def goal(scene, rng):
    return "Push the red block at least 30 mm away from where it starts, and take the hand off it."


def success(state):
    start = np.array(state.start["w_block"])[:2]
    d = float(np.linalg.norm(np.array(state.pos("w_block"))[:2] - start))
    return {"ok": d > 30 and not state.touching("w_block")["robot"], "moved_mm": d}
