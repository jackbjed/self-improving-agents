"""The episode server as the program's host reaches it (over the episode's socket), behind the
interfaces RealSim already uses for the real arm and cameras (real_sim.RemoteArm, RealSenseCams):
the program-side planner is the original RealSim, unchanged."""

from __future__ import annotations

import time

import numpy as np

from . import protocol


def _stop(why):
    from .twin import RobotStop

    return RobotStop(why)


class Link:
    """One REQ socket to the episode server; counts the wall time spent waiting for it, per request
    kind."""

    def __init__(self, sock_path, timeout_s=900):
        import zmq

        self.zmq = zmq
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.REQ)
        self.sock.setsockopt(zmq.RCVTIMEO, int(timeout_s * 1000))
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.connect(f"ipc://{sock_path}")
        self.wait, self.n = {}, {}

    def call(self, cmd, arrays=None, **kw):
        t0 = time.time()
        protocol.send(self.sock, dict(kw, cmd=cmd), arrays)
        try:
            h, arr = protocol.recv(self.sock)
        except self.zmq.Again:
            raise _stop(f"no answer from the episode server ({cmd})")
        self.wait[cmd] = self.wait.get(cmd, 0.0) + time.time() - t0
        self.n[cmd] = self.n.get(cmd, 0) + 1
        return h, arr


class SocketArm:
    """real_sim.RemoteArm's interface over the episode's socket (refusals -> RobotStop)."""

    def __init__(self, link):
        self.link = link

    def hello(self):
        return self.link.call("hello")[0]

    def state(self):
        r = self.link.call("state")[0]
        if not r.get("ok"):
            raise _stop("arm state: " + str(r.get("why")))
        return r

    def execute(self, t, Q, grip=None, settle=False, phase=None, hold_after=0.1, guard=None):
        return self.link.call(
            "execute",
            t=np.asarray(t, float).tolist(),
            q=np.asarray(Q, float).tolist(),
            grip=grip,
            settle=bool(settle),
            phase=phase,
            hold_after=hold_after,
            guard=guard,
        )[0]

    def idle(self, T_):
        r = self.link.call("idle", T=float(T_))[0]
        if not r.get("ok"):
            raise _stop(str(r.get("why")))

    def wait_gripper(self, timeout=4.0):
        return self.link.call("wait_gripper", timeout=timeout)[0]

    def now(self):
        return float(self.link.call("now")[0]["t"])


class SocketCams:
    """The two D415s as the episode server delivers them (colour, depth in m with inf = none,
    intrinsics)."""

    def __init__(self, link):
        self.link = link

    def get(self, cam, after=0.0, timeout=2.0):
        h, arr = self.link.call("camera", cam=cam)
        if not h.get("ok"):
            raise _stop(f"camera {cam}: {h.get('why')}")
        return dict(rgb=arr[0], depth=arr[1], K=tuple(h["K"]), t=h["t"])

    def info(self):
        return {}

    def close(self):
        pass


class Segmenter:
    """SAM3 through the episode server (the frame must be one this episode's cameras delivered)."""

    def __init__(self, link):
        self.link, self.calls = link, 0

    def segment(self, rgb, phrase):
        self.calls += 1
        h, arr = self.link.call("segment", arrays=[np.ascontiguousarray(rgb)], phrase=str(phrase))
        if not h.get("ok"):
            raise RuntimeError(f"segment: {h.get('why')}")
        return [(m.astype(bool), float(s)) for m, s in zip(arr, h["scores"])]
