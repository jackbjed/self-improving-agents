"""Run a program run(robot, task) on one simulated episode inside the program sandbox.

This is what a session practises with, and how a program is evaluated in simulation
(evo/sandbox.py is the sandbox).

Each episode is one process in the sandbox (no network, no home directory, the code read only, one
writable directory); the GPU's device nodes are passed through, because the cameras render in that
process. There the program gets a ProgramRobot: the documented calls of api.Robot and show(),
nothing else, and it is refused if it breaks the rules of check_program (imports, file access,
private attributes). robot.segment reaches SAM3 through a Unix socket served by the host
(SegmenterBridge). At most SLOTS sandboxed episodes run at the same time on the machine.

An episode's directory gets result.json (the verdict on the TRUE final state, how the program ended,
the objects' true positions at the start and the end), output.txt (what the program and the world
printed, the traceback; with --trace also one "#" line per robot command with the true positions
then), shown/ (the images of robot.show), final.jpg and, with --video, video.mp4.

A session's practice episodes (never an evaluation) run with `practice`: the program can then read
the simulation's TRUE state (robot.truth(), robot.judge(); both give None otherwise).

    python -m evo.sim2real.sim.practice episode --seed N --program P --out D [--scene S.json]
        [--world W.py]
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import glob
import io
import json
import linecache
import re
import shutil
import socket
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import numpy as np

from evo import config

from . import scenes
from .api import TimeUp
from .core import ARMS
from .tasks import TASKS, Episode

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
RULES = (
    "Imports: only "
    + ", ".join(i for i in IMPORTS if i != "__future__")
    + " (and their submodules). No eval, exec, "
    "open, getattr or file access (numpy's and OpenCV's file functions included), and no "
    "attribute whose name "
    "starts with an underscore except on self."
)
SHOWN = 12  # images of robot.show kept per episode
WALL_S = 1500.0  # an episode's process is stopped after this
# sandboxed episodes at the same time (configs/local.yaml practice_slots; each renders with EGL: on
# the experiments' machine, beyond about 16 at once, framebuffers failed)
SLOTS = 14


# what a world's code may define (at least one)
WORLD_FUNCTIONS = ("scene", "robot", "goal", "success")
GOAL_CHARS = 6000  # a world's goal(): the task text's length


def check_world(code):
    """-> the reasons this world is not used (none: []): it must parse, define scene(scene, rng)
    and/or robot(robot, rng, kit), and keep RULES (a world's code runs where the program runs)."""
    return check_program(code, needs=WORLD_FUNCTIONS)


def check_program(code, needs=None):
    """-> the reasons this program is not run (none: []): it must parse, define run(robot, task) and
    keep RULES. needs: a world's code instead (check_world): one of these functions."""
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
        if ("goal" in has) != ("success" in has):
            bad.append(
                "goal(scene, rng) and success(state) come together: a task of the world's own has "
                "its text and its check"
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
        elif isinstance(n, ast.Attribute):
            own = isinstance(n.value, ast.Name) and n.value.id in ("self", "cls")
            if n.attr in _ATTRS or (n.attr.startswith("_") and not own and n.attr != "__init__"):
                bad.append(at + f".{n.attr} is not allowed")
        elif (
            isinstance(n, ast.Constant)
            and isinstance(n.value, str)
            and re.fullmatch(r"__\w+__", n.value)
        ):
            bad.append(at + f"the string {n.value!r} is not allowed")
    return bad[:12]


# ------------------------------------------------------------------ inside the sandbox: one episode
def truth(ep):
    """The TRUE positions (mm) of the episode's objects: each object's reference point (the
    cylinder's and the bottle's: the centre of the bottom), the stick's top, the bottle's cap."""
    S = ep.S
    out = {n: _mm(S.object_pose(n)[0]) for n in ep.layout}
    if ep.scene.get("mjcf"):  # (a world's own bodies and joints)
        out.update(S.world_truth())
    if "stick_stand" in out:
        out["stick_top"] = _mm(S.stick_top()[0])
    return out


def _mm(p):
    return [round(float(v) * 1000, 1) for v in p]


def _plain(v):
    return json.loads(json.dumps(v))


def _differs(v, w, tol=0.5):
    """Has a value of truth() changed (points: by more than tol mm; parts of 1, in a dict: by more
    than 0.05)?"""
    if isinstance(v, dict):
        return (
            not isinstance(w, dict)
            or v.keys() != w.keys()
            or any(_differs(v[k], w[k], 0.05) for k in v)
        )
    try:
        a, b = np.asarray(v, float), np.asarray(w, float)
    except (TypeError, ValueError):
        return v != w
    return a.shape != b.shape or bool(a.size and np.abs(a - b).max() > tol)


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


class _WorldError(Exception):
    pass


def world_state(ep, start, ended=None):
    """What a world's success(state) gets: the TRUE state of the episode's simulation, read only.
      state.scene, state.start, state.ended, state.time_s   the scene (a dict), truth() at the
                                                            start, how the program ended (None while
                                                            it runs), the robot time
      state.truth()                 the TRUE positions (mm) and a world's joints (slide: mm, hinge:
                                    degrees), as robot.truth()
      state.pos(name), state.rot(name)   a body's position (mm) and its axes (3 x 3: the columns are
                                         its x, y, z)
      state.points(name)            the positions (mm) of a composite's bodies (a soft body's
                                    particles, loose particles)
      state.joint(name)             a slide or hinge joint of the world's MJCF: mm, degrees
      state.speed(name)             a body's speed, mm/s
      state.touching(name)          {"robot": {arm: [parts]}, "others": [bodies]} in contact with
                                    that body
      state.held(name)              a hand touches it and nothing else does
      state.simulator()             the simulator's own judge of the session's task (a dict with
                                    "ok")
    Bodies are named as in truth() (cylinder, stick_stand, item_3, extra_0, w_drawer, ...)."""
    from types import SimpleNamespace

    import mujoco

    S, m, d = ep.S, ep.S.m, ep.S.d

    def bodies(name):
        """A name of truth() -> its body ids (a composite: all of its bodies)."""
        name = str(name)
        if name in S.objects:
            return [S.objects[name]]
        if name in S.groups:
            return [int(b) for b in S.groups[name]]
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        if b <= 0 or not name.startswith("w_") or b in S.group_of:
            added = [
                n
                for n in S.world_truth()
                if n in S.groups or mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) > 0
            ]
            raise KeyError(f"no body {name!r}: there are {sorted(S.layout) + added}")
        return [b]

    def body(name):
        ids = bodies(name)
        if len(ids) != 1:
            raise KeyError(
                f"{name!r} is a composite of {len(ids)} bodies: it has a centre (pos), its "
                "bodies' places (points), no axes"
            )
        return ids[0]

    def joint(name):
        k = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, str(name))
        if (
            k < 0
            or not str(name).startswith("w_")
            or m.jnt_type[k] not in (mujoco.mjtJoint.mjJNT_SLIDE, mujoco.mjtJoint.mjJNT_HINGE)
        ):
            raise KeyError(f"no slide or hinge joint {name!r} in the world's MJCF")
        q = float(d.qpos[m.jnt_qposadr[k]])
        return q * 1000 if m.jnt_type[k] == mujoco.mjtJoint.mjJNT_SLIDE else float(np.degrees(q))

    def speed(name):
        out = 0.0
        for b in bodies(name):  # (a composite: its fastest body)
            v = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, v, 0)
            out = max(out, float(np.linalg.norm(v[3:]) * 1000))
        return out

    def touching(name):
        ids = bodies(name)
        robot, others = {}, set()
        for b in ids:
            parts, other = S.touching(b)
            for k, v in parts.items():
                robot.setdefault({"R": "right", "L": "left"}[k], set()).update(v)
            others |= {
                S.group_of.get(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n), n) for n in other
            }
        mine = S.group_of.get(ids[0]) if len(ids) > 1 else None
        return dict(
            robot={k: sorted(v) for k, v in robot.items()},
            others=sorted(n.removeprefix("obj_") for n in others if n != mine),
        )

    def held(name):
        t = touching(name)
        return bool(t["robot"]) and not t["others"]

    return SimpleNamespace(
        scene=_plain(scene_shown(ep.scene)) if ep.scene is not None else None,
        start=_plain(start),
        ended=ended,
        time_s=round(float(ep.robot.time_s()), 1),
        truth=lambda: _plain(truth(ep)),
        pos=lambda name: _mm(d.xpos[bodies(name)].mean(0)),
        points=lambda name: [_mm(d.xpos[b]) for b in bodies(name)],
        rot=lambda name: [
            [round(float(v), 5) for v in row] for row in d.xmat[body(name)].reshape(3, 3)
        ],
        joint=joint,
        speed=speed,
        touching=touching,
        held=held,
        simulator=lambda: _plain(ep.task.judge(S)),
    )


def world_check(fn, state):
    """A world's success(state) called -> its verdict as a dict with "ok" (a bool or a dict with
    "ok" is what it returns; its exception: ok False, with the error)."""
    try:
        r = fn(state)
        if isinstance(r, (bool, np.bool_)):
            r = dict(ok=bool(r))
        if not isinstance(r, dict) or not isinstance(r.get("ok"), (bool, np.bool_)):
            raise ValueError(
                'success(state) returns True or False, or a dict with "ok": True or False (and '
                "what else it measured)"
            )
        r = json.loads(
            json.dumps(r, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
        )
        if len(json.dumps(r)) > 4000:
            r = dict(ok=r["ok"], cut="the rest of what success() returned was over 4000 characters")
        return dict(r, ok=bool(r["ok"]))
    except (Exception, SystemExit) as e:
        traceback.print_exc(limit=-6)
        return dict(
            ok=False, error=f"the world's success() failed: {type(e).__name__}: {str(e)[:300]}"
        )


class ProgramRobot:
    """What a program gets of the robot: the documented calls of api.Robot and show(), nothing else.
    With a trace file, every command is logged there with its result, the arm's TRUE tool position
    and the TRUE position of every object that moved since it was last logged (read from the
    simulation's state: no sensor is read, so a traced episode is the untraced one). practice:
    truth() and judge() give the simulation's TRUE state (a session's practice; in an evaluation
    they give None)."""

    def __init__(self, ep, out, trace=None, practice=False, judge=None):
        """judge: a world's own check of its own task (-> a dict with "ok"), in place of the
        simulator's judge."""
        robot, S = ep.robot, ep.S
        names = ["look", "state", "move", "turn", "home", "wait", "time_s", "set_gripper"]
        names += ["segment"] if robot.segmenter is not None else []
        counts = dict(commands=0, shown=0)
        last = {}

        def moved():
            now = {n: v for n, v in truth(ep).items() if n not in last or _differs(v, last[n])}
            last.update(now)
            # (a world's many bodies: the first of them)
            mine = [n for n in now if n.startswith("w_")]
            more = f" (+{len(mine) - 14} more of the world's bodies)" if len(mine) > 14 else ""
            return " ".join(f"{n} {_fmt(v)}" for n, v in now.items() if n not in mine[14:]) + more

        if trace is not None:
            trace.write(f"# TRUE positions at the start (mm): {moved()}\n")

        def log(name, a, k, r):
            arm = a[0] if a and isinstance(a[0], str) and a[0] in ARMS else None
            args = ", ".join(
                [_fmt(x) for x in a if not hasattr(x, "rgb")]
                + [f"{q}={_fmt(v)}" for q, v in k.items()]
            )
            tool = ""
            if arm:
                tool = (
                    f" | {arm} tool {_fmt(_mm(S.tool_pose(ARMS[arm])[0]))} open "
                    f"{max(S.width(ARMS[arm]), 0.0) * 1000:.1f}"
                )
            tr = moved()
            trace.write(
                f"# t={robot.time_s():6.1f} {name}({args}) -> "
                f"{_result(r)}{tool}{' | NOW ' + tr if tr else ''}\n"
            )

        def wrap(name):
            fn = getattr(robot, name)

            def call(*a, **k):
                r = fn(*a, **k)
                if name not in ("state", "time_s"):
                    counts["commands"] += 1
                    if trace is not None:
                        log(name, a, k, r)
                return r

            call.__name__ = name
            return call

        def show(label, image):
            """Hand an image to the developer (kept in the episode's shown/; the first SHOWN of an
            episode)."""
            import cv2

            if counts["shown"] >= SHOWN:
                return False
            im = _rgb8(image, "show(label, image)", 960)
            d = Path(out) / "shown"
            d.mkdir(exist_ok=True)
            tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(label))[:40]
            cv2.imwrite(str(d / f"{counts['shown']:02d}_{tag}.png"), im[..., ::-1])
            counts["shown"] += 1
            if trace is not None:
                trace.write(f"# t={robot.time_s():6.1f} show({str(label)[:40]!r})\n")
            return True

        for n in names:
            object.__setattr__(self, n, wrap(n))
        object.__setattr__(self, "show", show)
        object.__setattr__(self, "truth", lambda: truth(ep) if practice else None)
        object.__setattr__(
            self,
            "judge",
            lambda: (_plain(ep.task.judge(S)) if judge is None else judge()) if practice else None,
        )
        object.__setattr__(self, "counts", lambda: dict(counts))

    def __setattr__(self, k, v):
        raise AttributeError("robot has no settable attributes")


def _rgb8(image, what, side):
    """An image a program hands over -> H x W x 3 uint8, its longest side at most `side` px."""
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


class SocketSegmenter:
    """evo.segmentation from inside the sandbox: requests over the host's Unix socket
    (SegmenterBridge)."""

    def __init__(self, path):
        self.path = str(path)

    def segment(self, rgb, phrase):
        buf = io.BytesIO()
        np.savez(buf, image=np.ascontiguousarray(rgb), phrase=str(phrase))
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(180)
            s.connect(self.path)
            s.sendall(struct.pack(">Q", buf.getbuffer().nbytes) + buf.getvalue())
            z = np.load(io.BytesIO(_recv(s, struct.unpack(">Q", _recv(s, 8))[0])))
        if "error" in z:
            raise RuntimeError(f"segmentation service: {str(z['error'])}")
        return [(m.astype(bool), float(c)) for m, c in zip(z["masks"], z["scores"])]


def _recv(s, n):
    b = bytearray()
    while len(b) < n:
        c = s.recv(min(1 << 20, n - len(b)))
        if not c:
            raise ConnectionError("socket closed")
        b += c
    return bytes(b)


# what a world sees, and may set, of an empty table's scene
EMPTY_SHOWN = ("seed", "arm", "table", "mjcf", "joints", "cameras")


def empty_table(scene):
    """Is this the empty table of a session's episode (scenes.empty: nothing of the simulator's on
    it)?"""
    return scene is not None and set(scene.get("without") or ()) >= set(scenes.WITHOUT)


def scene_shown(scene):
    """The scene as a world's code sees it: an empty table without the simulator's own objects,
    which are not on it (their sizes and places are not the world's to read, and it cannot put them
    on the table)."""
    return {k: v for k, v in scene.items() if k in EMPTY_SHOWN} if empty_table(scene) else scene


class WorldKit:
    """What a world's robot(robot, rng, kit) gets to build with: kit.Robot (api.WorldRobot: the
    robot that passes every call on) and kit.frame(f, rgb=None, depth=None) (a Frame with other
    pixels: depth in mm, nan = none)."""

    from .api import WorldRobot as Robot

    @staticmethod
    def frame(f, rgb=None, depth=None):
        return f.with_pixels(rgb=rgb, depth=depth)


def _world(path, scene, seed, log):
    """A session's world code (a file: scene(scene, rng) -> the scene to build, robot(robot, rng,
    kit) -> the robot the program gets) -> (its namespace or None, the scene to build, why it cannot
    be used or None). Its prints and its traceback go to the episode's log."""
    code = Path(path).read_text()
    bad = check_world(code)
    if bad:
        return None, scene, "refused: " + "; ".join(bad)
    linecache.cache["world.py"] = (len(code), None, code.splitlines(True), "world.py")
    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        try:
            ns = {"__name__": "world"}
            exec(compile(code, "world.py", "exec"), ns)
            if "scene" in ns:
                sc = ns["scene"](
                    json.loads(json.dumps(scene_shown(scene))),
                    np.random.default_rng([int(seed), 77]),
                )
                # (what the world made of the empty table, on the scene as it is)
                if empty_table(scene):
                    if not isinstance(sc, dict) or set(sc) - set(EMPTY_SHOWN):
                        raise ValueError(
                            "a world's scene(...) returns the scene, a dict with "
                            + ", ".join(EMPTY_SHOWN)
                            + (
                                f" (not {', '.join(sorted(set(sc) - set(EMPTY_SHOWN)))})"
                                if isinstance(sc, dict)
                                else ""
                            )
                        )
                    sc = dict(
                        scene,
                        **{
                            k: v
                            for k, v in sc.items()
                            if k in ("table", "mjcf", "joints", "cameras")
                        },
                    )
                scene = scenes.world_scene(sc, scene)
            return ns, scene, None
        except (Exception, SystemExit) as e:
            traceback.print_exc(limit=-6)
            return None, scene, f"{type(e).__name__}: {str(e)[:300]}"


def episode(
    task,
    seed,
    program,
    out,
    sensors="d415",
    trace=False,
    seg_socket=None,
    video=False,
    time_limit_s=None,
    scene=None,
    practice=False,
    world=None,
):
    """One episode of the program, in this process -> the result (also out/result.json). scene: a
    scene (scenes.py) or its JSON file, in place of the task's own for the seed. world: a session's
    world code (a file): the scene is built as its scene() returns it, and the program gets the
    robot its robot() returns; the judge and the truth stay the simulation's. A world that cannot be
    used: the program is not run (ended: "world: ...")."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    code = Path(program).read_text()
    t0 = time.time()
    if scene is not None and not isinstance(scene, dict):
        scene = json.loads(Path(scene).read_text())
    with open(out / "output.txt", "w", buffering=1) as log:
        wns, w_why = None, None
        if world:
            wns, scene, w_why = _world(world, scene, seed, log)
        try:
            ep = Episode(
                task,
                seed=seed,
                sensors=sensors,
                record=video,
                time_limit_s=time_limit_s,
                segmenter=SocketSegmenter(seg_socket) if seg_socket else None,
                scene=scene,
            )
        except Exception as e:  # a world's scene the simulation cannot build
            if not world or w_why:
                raise
            log.write(
                f"# the world's scene could not be built: {type(e).__name__}: {str(e)[:500]}\n"
            )
            w_why = f"its scene could not be built ({type(e).__name__}: {str(e)[:200]})"
            scene = (
                json.loads(Path(out / "scene.json").read_text())
                if (out / "scene.json").exists()
                else None
            )
            ep = Episode(
                task,
                seed=seed,
                sensors=sensors,
                record=video,
                time_limit_s=time_limit_s,
                segmenter=SocketSegmenter(seg_socket) if seg_socket else None,
                scene=scene,
            )
        start = truth(ep)
        bad = check_program(code)
        # (a world's own task: its text and its check)
        own = wns is not None and not w_why and "success" in wns
        check = (
            (lambda ended=None: world_check(wns["success"], world_state(ep, start, ended)))
            if own
            else None
        )
        text = ep.text
        if own:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                try:
                    text = wns["goal"](
                        json.loads(json.dumps(scene_shown(ep.scene))),
                        np.random.default_rng([int(seed), 79]),
                    )
                    if not isinstance(text, str) or not text.strip() or len(text) > GOAL_CHARS:
                        raise ValueError(
                            f"goal(scene, rng) returns the task's text (at most {GOAL_CHARS} "
                            "characters)"
                        )
                    log.write("# the world's own task: " + " ".join(text.split()) + "\n")
                except (Exception, SystemExit) as e:
                    traceback.print_exc(limit=-6)
                    w_why = f"its goal() failed ({type(e).__name__}: {str(e)[:200]})"
        robot = ProgramRobot(ep, out, log if trace else None, practice=practice, judge=check)
        if w_why:
            how = "world: " + w_why
        elif bad:
            how = "refused: " + "; ".join(bad)
        else:
            linecache.cache["program.py"] = (len(code), None, code.splitlines(True), "program.py")
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                try:
                    given = robot
                    if wns is not None and "robot" in wns:
                        try:
                            given = wns["robot"](
                                robot, np.random.default_rng([int(seed), 78]), WorldKit
                            )
                            if given is None or not all(
                                hasattr(given, n) for n in ("look", "state", "move", "time_s")
                            ):
                                raise ValueError(
                                    "a world's robot(robot, rng, kit) returns the robot the "
                                    "program gets (a kit.Robot)"
                                )
                        except (Exception, SystemExit) as e:
                            traceback.print_exc(limit=-6)
                            raise _WorldError(
                                f"world: its robot() failed ({type(e).__name__}: {str(e)[:200]})"
                            )
                    ns = {"__name__": "program"}
                    exec(compile(code, "program.py", "exec"), ns)
                    ns["run"](given, text)
                    how = "returned"
                except _WorldError as e:
                    how = str(e)
                except TimeUp as e:
                    how = f"time: {e}"
                # the program's own failure: the scene is judged as it is
                except (Exception, SystemExit) as e:
                    traceback.print_exc(limit=-6)
                    how = f"error: {type(e).__name__}: {str(e)[:200]}"
        sim = ep.finish()  # (1 s at rest, then the simulator's judge)
        mine = None
        if own:  # the world's own check, on the scene at rest
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                mine = dict(ok=False, error="the world failed: " + w_why) if w_why else check(how)
            log.write(f"# the world's success(): {json.dumps(mine)}\n")
    c = robot.counts()
    v = dict(
        sim,
        mode="program",
        ended=how,
        sensors=sensors,
        commands=c["commands"],
        shown=c["shown"],
        true_start_mm=start,
        true_end_mm=truth(ep),
        wall_s=round(time.time() - t0, 1),
    )
    if mine is not None:  # judged by the world: the simulator's verdict is kept beside it
        v.update(
            ok=mine["ok"],
            judged_by="world",
            world_check=mine,
            simulator_ok=bool(sim["ok"]),
            task_text=text,
        )
    v["scene"] = ep.scene
    import cv2

    cv2.imwrite(str(out / "final.jpg"), ep.S.render_rec()[..., ::-1])
    if video:
        ep.S.write_video(out / "video.mp4")
    (out / "result.json").write_text(json.dumps(v, indent=1) + "\n")
    return v


# ---------------------------------------------------------------------- the host
class SegmenterBridge:
    """SAM3 (evo.segmentation) for sandboxed episodes: a Unix socket in a directory of its own,
    which is bound into each sandbox."""

    def __init__(self):
        from evo import segmentation

        # (short path: Unix socket names are <= 107 bytes)
        self.dir = Path(tempfile.mkdtemp(prefix="evo-"))
        self.path = self.dir / "sam3.sock"

        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                try:
                    z = np.load(
                        io.BytesIO(
                            _recv(self.request, struct.unpack(">Q", _recv(self.request, 8))[0])
                        )
                    )
                    r = segmentation.segment(z["image"], str(z["phrase"]))
                    h, w = z["image"].shape[:2]
                    rep = dict(
                        masks=np.array([m for m, _ in r], bool).reshape(len(r), h, w),
                        scores=np.array([c for _, c in r], float),
                    )
                except Exception as e:  # the service is down, a bad request
                    rep = dict(error=f"{type(e).__name__}: {str(e)[:200]}")
                buf = io.BytesIO()
                np.savez(buf, **rep)
                with contextlib.suppress(OSError):
                    self.request.sendall(struct.pack(">Q", buf.getbuffer().nbytes) + buf.getvalue())

        class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
            daemon_threads = True

        self.server = Server(str(self.path), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        shutil.rmtree(self.dir, ignore_errors=True)


@contextlib.contextmanager
def _slot():
    """One of the machine's SLOTS for a rendering episode (file locks, so that it holds across
    processes): waits for one."""
    import fcntl

    d = config.RUNS / ".slots"
    d.mkdir(parents=True, exist_ok=True)
    while True:
        for k in range(int(config.setting("practice_slots", default=SLOTS))):
            f = open(d / f"{k}.lock", "w")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                f.close()
                continue
            try:
                yield
            finally:
                f.close()
            return
        time.sleep(0.5)


def run_sandboxed(
    task,
    seed,
    program,
    out,
    sensors="d415",
    trace=False,
    bridge=None,
    video=False,
    time_limit_s=None,
    wall_s=WALL_S,
    scene=None,
    practice=False,
    world=None,
):
    """One episode of the program in the sandbox -> its result (dict(ok=False, ended=...) if the
    process gave none). scene: a scene dict (kept as out/scene.json) in place of the task's own;
    world: a world's file (kept as out/world.py); practice: see the module's text; bridge: a
    SegmenterBridge (the program has robot.segment)."""
    from evo import sandbox

    program, out = Path(program).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "evo.sim2real.sim.practice",
        "episode",
        "--task",
        task,
        "--seed",
        str(seed),
        "--program",
        str(program),
        "--out",
        str(out),
        "--sensors",
        sensors,
    ]
    cmd += (["--trace"] if trace else []) + (["--video"] if video else [])
    cmd += ["--time-limit", str(time_limit_s)] if time_limit_s else []
    cmd += ["--segmenter-socket", str(bridge.path)] if bridge is not None else []
    cmd += ["--practice"] if practice else []
    if scene is not None:
        (out / "scene.json").write_text(json.dumps(scene) + "\n")
        cmd += ["--scene", str(out / "scene.json")]
    if world is not None:
        (out / "world.py").write_text(Path(world).read_text())
        cmd += ["--world", str(out / "world.py")]
    devices = [d for d in sorted(glob.glob("/dev/nvidia*")) + ["/dev/dri"] if Path(d).exists()]
    full = sandbox.program_cmd(
        cmd,
        program.parent,
        out,
        bridge.dir if bridge is not None else out,
        devices=devices,
        extra_env={"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "PYTHONPATH": str(config.ROOT)},
    )
    why = ""
    try:
        with _slot():
            r = subprocess.run(full, capture_output=True, text=True, timeout=wall_s)
        if r.returncode != 0:
            why = f"the episode's process failed ({r.returncode}): {r.stderr.strip()[-400:]}"
    except subprocess.TimeoutExpired:
        why = f"stopped after {wall_s:.0f} s of wall time (a loop without robot commands?)"
    if (out / "result.json").exists():
        return json.loads((out / "result.json").read_text())
    return dict(ok=False, task=task, seed=int(seed), ended=why or "no result", robot_s=None)


def parse_seeds(text):
    """The numbers a text lists: "0-2,4,7-9" -> [0, 1, 2, 4, 7, 8, 9]."""
    out = []
    for part in str(text).split(","):
        a, _, b = part.strip().partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("episode", help="one episode, in this process (what the sandbox runs)")
    p.add_argument("--task", default="insert_varied", choices=list(TASKS))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--program", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sensors", default="d415", choices=["d415", "ideal"])
    p.add_argument(
        "--trace",
        action="store_true",
        help="log every robot command with the objects' true positions",
    )
    p.add_argument("--video", action="store_true")
    p.add_argument("--time-limit", type=float, help="robot seconds (default: the task's)")
    p.add_argument("--segmenter-socket")
    p.add_argument(
        "--scene", help="a scene's JSON file (scenes.py), in place of the task's own for the seed"
    )
    p.add_argument(
        "--practice",
        action="store_true",
        help="robot.truth() and robot.judge() give the TRUE state",
    )
    p.add_argument("--world", help="a world's file: the episode runs in that world")
    a = ap.parse_args(argv)
    v = episode(
        a.task,
        a.seed,
        a.program,
        a.out,
        sensors=a.sensors,
        trace=a.trace,
        seg_socket=a.segmenter_socket,
        video=a.video,
        time_limit_s=a.time_limit,
        scene=a.scene,
        practice=a.practice,
        world=a.world,
    )
    print(json.dumps({k: v[k] for k in ("ok", "seed", "robot_s", "ended")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
