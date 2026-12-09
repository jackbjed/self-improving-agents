"""The look a development session is given: one target scene seen by the robot's three cameras, the
arms at their start poses (look_<camera>.png, look_<camera>_depth.png, look_<camera>_depth.txt,
state.txt). ManiSkill environment."""

from pathlib import Path

import cv2
import numpy as np


def depth_picture(dep):
    """Near red, far blue between the 2nd and 98th percentile; the scale on top (mm); no depth =
    black."""
    ok = dep[dep > 0]
    lo, hi = (float(np.percentile(ok, 2)), float(np.percentile(ok, 98))) if len(ok) else (0.0, 1.0)
    hi = max(hi, lo + 1.0)
    x = np.clip((dep.astype(np.float32) - lo) / (hi - lo), 0, 1)
    out = cv2.applyColorMap((255 * (1 - x)).astype(np.uint8), cv2.COLORMAP_TURBO)
    out[dep == 0] = 0
    out[:14] = cv2.applyColorMap(
        np.tile(np.linspace(255, 0, out.shape[1]).astype(np.uint8), (14, 1)), cv2.COLORMAP_TURBO
    )
    for i in range(5):
        cv2.putText(
            out,
            f"{lo + (hi - lo) * i / 4:.0f} mm",
            (min(int(i / 4 * (out.shape[1] - 1)), out.shape[1] - 62), 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return out


def depth_numbers(f):
    """The depth as text: statistics and a grid of values; here also the camera's pose."""
    dep = np.nan_to_num(f.depth, nan=0.0)
    H, W = dep.shape
    ok = dep[dep > 0]
    us = sorted({int(round(x)) for x in np.linspace(0, W - 1, 24)})
    vs = sorted({int(round(x)) for x in np.linspace(0, H - 1, 18)})
    head = (
        f"depth in mm along the camera's axis (0 = no depth); the image is {W} x {H}, fx "
        f"{f.fx:.1f}, fy {f.fy:.1f}, cx {f.cx:.1f}, cy {f.cy:.1f}.\n"
        f"the camera's position (mm, table frame): {np.round(f.eye, 1).tolist()}; its axes in the "
        "table frame (x right, y down, z forward): "
        f"{np.round(f.R[:, 0], 3).tolist()}, {np.round(f.R[:, 1], 3).tolist()}, "
        f"{np.round(f.R[:, 2], 3).tolist()}.\n"
        + (
            f"{100 * (1 - len(ok) / dep.size):.0f}% of the pixels without depth; of the others: "
            f"nearest {int(ok.min())}, 5% {int(np.percentile(ok, 5))}, "
            f"median {int(np.median(ok))}, 95% {int(np.percentile(ok, 95))}, farthest "
            f"{int(ok.max())} mm."
            if len(ok)
            else "no pixel has depth."
        )
    )
    return (
        head
        + "\n"
        + "\n".join(
            [" v \\ u " + "".join(f"{u:5d}" for u in us)]
            + [f"{v:6d} " + "".join(f"{int(dep[v, u]):5d}" for u in us) for v in vs]
        )
        + "\n"
    )


def look(layout, out):
    from evo.sim2sim.sweep_blocks.env import SweepBlocks
    from evo.sim2sim.sweep_blocks.program_api import X5Robot

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    env = SweepBlocks(layout=layout, cameras=())
    robot = X5Robot(env)
    fr = robot.look()
    for c, f in fr.items():
        cv2.imwrite(str(out / f"look_{c}.png"), f.rgb[..., ::-1])
        cv2.imwrite(
            str(out / f"look_{c}_depth.png"), depth_picture(np.nan_to_num(f.depth, nan=0.0))
        )
        (out / f"look_{c}_depth.txt").write_text(depth_numbers(f))
    st = {a: robot.state(a) for a in ("left", "right")}
    lines = [
        f"{a} arm: tool point {s['tcp_mm']}, approach_dir {s['approach_dir']}, closing_dir "
        f"{s['closing_dir']}, opening {s['opening_mm']} mm"
        for a, s in st.items()
    ]
    (out / "state.txt").write_text("\n".join(lines) + "\n")
    env.close()
    return lines
