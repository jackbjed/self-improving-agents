"""The log formatting of a skill program, shared by both simulators: how a command and its result
are written to an episode's log, and the camera frame a program gets. No true object state passes
through here. (What a program may import and name: evo/program_check.py.)"""

from __future__ import annotations

import numpy as np

# the camera frame: one definition, also what the sandboxed side imports
from .boxed.frame import Frame  # noqa: F401


class TimeUp(Exception):
    """The episode's robot time is spent: no further command runs."""


def _fmt(v):
    if isinstance(v, str):
        return repr(v)
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k} {_fmt(x)}" for k, x in v.items()) + "}"
    if isinstance(v, (bool, np.bool_)) or v is None:
        return str(v)
    if isinstance(v, (list, tuple)) and v and all(isinstance(x, str) for x in v):
        return "[" + ", ".join(v) + "]"
    try:
        a = np.asarray(v, float)
    except (TypeError, ValueError):
        return type(v).__name__
    if a.ndim == 0:
        return f"{round(float(a), 2):g}"
    if a.size <= 4:
        return "(" + ", ".join(f"{round(float(x), 2):g}" for x in a.ravel()) + ")"
    return f"<{'x'.join(map(str, a.shape))}>"


def _result(r):
    if isinstance(r, dict) and "done" in r:
        return (
            "done"
            if r["done"]
            else ("stopped: " if r["moved"] else "REFUSED: ") + str(r["why"])[:90]
        )
    if isinstance(r, (int, float)):
        return f"{r:g}"
    if isinstance(r, list):
        return f"{len(r)} masks" + (f", best score {r[0][1]:.2f}" if r else "")
    if isinstance(r, dict):
        return ", ".join(
            f"{k}: {_fmt(v)}" if not isinstance(v, (dict, list)) or len(v) <= 4 else str(k)
            for k, v in r.items()
        )[:90]
    return ""


def _rgb8(image, what, side):
    import cv2

    im = np.asarray(image)
    if im.dtype == bool:
        im = im.astype(np.uint8) * 255
    im = np.clip(np.nan_to_num(im.astype(float)), 0, 255).astype(np.uint8)
    if im.ndim == 2:
        im = np.dstack([im] * 3)
    if im.ndim != 3 or im.shape[2] != 3 or min(im.shape[:2]) < 2:
        raise ValueError(f"{what}: image must be H x W x 3 (RGB) or H x W")
    sc = side / max(im.shape[:2])
    if sc < 1:
        im = cv2.resize(im, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(im)
