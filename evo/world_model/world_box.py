"""A world file in its sandbox, as evo.sim2sim.boxed.host.World, run by the world model's own child (child.py: evo's
child, which also answers model(estimate, scene, rng) when the world defines it, and can fork the program it runs).
The sandbox is evo's, with child.py in place of evo's child."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from evo import sandbox
from evo.sim2sim.boxed import host as evo_host
from evo.sim2sim.boxed.host import STATE_QUERIES, BoundaryError, WorldFailure  # noqa: F401

# The sandbox's /boxed: this package's child, with evo's wire and frame modules (the files it imports).
BOXED = {
    "child.py": Path(__file__).resolve().parent / "child.py",
    "wire.py": Path(evo_host.__file__).resolve().parent / "wire.py",
    "frame.py": Path(evo_host.__file__).resolve().parent / "frame.py",
}
THREADS = evo_host.THREADS


def child_cmd(mode, fd):
    """evo_host.child_cmd with this folder's child (the same sandbox, the same view)."""
    prefix, base = os.path.realpath(sys.prefix), os.path.realpath(sys.base_prefix)
    args = sandbox.base()
    for p in dict.fromkeys([prefix, base]):
        args += ["--ro-bind", p, p]
    exe = os.path.join(prefix, "bin", "python")
    for alias, real in evo_host._aliases(exe, [prefix, base]):
        args += ["--symlink", real, alias]
    for name, f in BOXED.items():
        args += ["--ro-bind", str(f), f"/boxed/{name}"]
    env = {
        "HOME": "/tmp",
        "PATH": "/usr/bin:/bin",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "LANG": "C.UTF-8",
        "OMP_NUM_THREADS": THREADS,
        "OPENBLAS_NUM_THREADS": THREADS,
        "MKL_NUM_THREADS": THREADS,
    }
    args += ["--clearenv"]
    for k, v in env.items():
        args += ["--setenv", k, v]
    return args + ["--chdir", "/tmp", "--", exe, "-I", "/boxed/child.py", mode, str(fd)]


class _Child(evo_host._Child):
    def __init__(self, mode):
        import socket
        import subprocess
        import tempfile

        from evo.sim2sim.boxed import wire
        from evo.sim2sim.boxed.frame import Frame

        self.a, b = socket.socketpair()
        self.err = tempfile.TemporaryFile()
        try:
            self.p = subprocess.Popen(
                child_cmd(mode, b.fileno()),
                pass_fds=[b.fileno()],
                stdin=subprocess.DEVNULL,
                stdout=self.err,
                stderr=self.err,
                close_fds=True,
            )
        finally:
            b.close()
        self.ch = wire.Channel(self.a, Frame)


class World(evo_host.World):
    def __init__(self, code, sink=None):
        from evo.sim2sim.boxed import wire

        self.c = _Child("world")
        self.sink = sink
        try:
            self.c.ch.send({"code": code})
            r = self._ret(("ready",))
        except wire.Closed as e:
            code_ = self.c.close()
            raise BoundaryError(f"the world's process did not start (exit code {code_}): {e}")
        self.has_success, self.has_scene = bool(r.get("has_success")), bool(r.get("has_scene"))
        self.has_model = bool(r.get("has_model"))

    def model(self, estimate, base, seed=0):
        self.c.ch.send({"op": "model", "estimate": estimate, "scene": base, "seed": int(seed)})
        r = self._ret(("ret",))
        return json.loads(r["json"]) if r.get("dict") else None
