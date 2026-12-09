"""The rules and log formatting of a skill program, shared by both simulators: which imports and
names a program may use (check_program: a first line, for clear messages; the boundary is the
sandbox, boxed/), how a command and its result are written to an episode's log, and the camera frame
a program gets. Copied from the Sim2Real program interface: the same rules and refusal texts. No
true object state passes through here."""

from __future__ import annotations

import ast
import re

import numpy as np

# the camera frame: one definition, also what the sandboxed side imports
from .boxed.frame import Frame  # noqa: F401

IMPORTS = (
    "math",
    "numpy",
    "scipy",
    "cv2",
    "itertools",
    "functools",
    "collections",
    "dataclasses",
    "typing",
    "heapq",
    "bisect",
    "statistics",
    "random",
    "time",
    "copy",
    "enum",
    "operator",
    "numbers",
    "abc",
    "__future__",
)
_NAMES = {
    "eval",
    "exec",
    "compile",
    "open",
    "__import__",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "exit",
    "quit",
    "memoryview",
    "__builtins__",
    "getattr",
    "setattr",
    "delattr",
}
_ATTRS = {
    "save",
    "savez",
    "savez_compressed",
    "savetxt",
    "load",
    "loadtxt",
    "genfromtxt",
    "fromfile",
    "tofile",
    "memmap",
    "imread",
    "imwrite",
    "imshow",
    "waitKey",
    "VideoCapture",
    "VideoWriter",
    "FileStorage",
    "ctypeslib",
    "DataSource",
}


class TimeUp(Exception):
    """The episode's robot time is spent: no further command runs."""


# (modules that the allowed libraries carry along: cv2.os, cv2.sys, ...)
_MODULE_ATTRS = {"os", "sys", "subprocess", "builtins", "importlib", "ctypes"}


def check_program(code, needs=None):
    """-> the reasons this program is not run (none: []). needs: the functions a world file must
    define instead of run().

    This is a FIRST LINE, for clear messages: it is not what keeps a program from the simulator's
    state or from files. That is the execution boundary (boxed/): the program runs in a sandboxed
    process that holds neither."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"line {e.lineno}: syntax error: {e.msg}"]
    bad = []
    if needs:
        has = {n.name for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in needs}
        if not has:
            bad.append(
                "it defines none of scene(scene, rng), robot(robot, rng, kit), goal(scene, rng) "
                "and success(state)"
            )
    elif not any(isinstance(n, ast.FunctionDef) and n.name == "run" for n in tree.body):
        bad.append("it does not define run(robot, task)")
    for n in ast.walk(tree):
        at = f"line {getattr(n, 'lineno', '?')}: "
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""]
            if isinstance(n, ast.ImportFrom) and n.level:
                bad.append(at + "relative import")
            bad += [at + f"import of {m}" for m in mods if m.split(".")[0] not in IMPORTS]
        elif isinstance(n, ast.Name) and n.id in _NAMES:
            bad.append(at + f"{n.id} is not allowed")
        elif (
            isinstance(n, ast.Name)
            and n.id in ("self", "cls")
            and isinstance(n.ctx, (ast.Store, ast.Del))
        ):
            bad.append(at + f"{n.id} cannot be assigned to (it is a method's first argument only)")
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) and any(
            a.arg in ("self", "cls")
            for a in (n.args.posonlyargs + n.args.args)[1:]
            + n.args.kwonlyargs
            + [x for x in (n.args.vararg, n.args.kwarg) if x]
        ):
            bad.append(at + "self / cls can only be a function's first argument")
        elif isinstance(n, ast.Attribute):
            own = isinstance(n.value, ast.Name) and n.value.id in ("self", "cls")
            if (
                n.attr in _ATTRS
                or (n.attr.startswith("_") and not own and n.attr != "__init__")
                or n.attr in _MODULE_ATTRS
            ):
                bad.append(at + f".{n.attr} is not allowed")
        elif (
            isinstance(n, ast.Constant)
            and isinstance(n.value, str)
            and re.fullmatch(r"__\w+__", n.value)
        ):
            bad.append(at + f"the string {n.value!r} is not allowed")
    return bad[:12]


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
