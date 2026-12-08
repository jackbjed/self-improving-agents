"""A minimal program: it finds the red block in the scene camera's image and depth, and pushes it along y with the
fingertips."""
import numpy as np


def run(robot, task):
    frame = robot.look(["scene"])["scene"]
    red = (frame.rgb[..., 0] > 150) & (frame.rgb[..., 1] < 90) & (frame.rgb[..., 2] < 90)
    pts = frame.points()[red]                                       # mm, the table frame; nan where there is no depth
    pts = pts[np.isfinite(pts).all(axis=1)]
    top = pts[pts[:, 2] > pts[:, 2].max() - 5]                      # the block's top face
    x, y = np.median(top[:, 0]), np.median(top[:, 1])
    print(f"the block is near x {x:.0f}, y {y:.0f} mm")
    robot.move("left", (x, y - 120, 28), (0, 0, -1), (0, 1, 0))       # beside it, the fingertips low
    robot.move("left", (x, y + 130, 28), (0, 0, -1), (0, 1, 0))       # through it
    robot.move("left", (x, y + 130, 200), (0, 0, -1), (0, 1, 0))      # the hand off it
