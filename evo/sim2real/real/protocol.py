"""The wire format between the sandboxed program's host and the episode server: ZeroMQ REQ/REP over
a Unix socket (ipc://), each message a JSON header and raw numpy buffers (floats survive the JSON
round trip exactly: a trajectory sent through the socket is bit-identical).

Requests (the server answers each with ok=True, or ok=False and why):
  hello                                     the server's identity, mode, limits (and the simulated
                                            rig's calibration)
  task                                      the task: kind, instruction (nothing about the scene)
  state                                     joints q, dq, gripper width, f_ext (the arm's own force
                                            estimate)
  execute  t, q, grip, settle, phase, guard runs a joint trajectory (limits checked first, server
                                            side)
  idle     T                                time passes, the arm holds
  wait_gripper timeout                      until the fingers stop
  now                                       the robot clock
  camera   cam ("d415" | "L_wrist")         rgb uint8 (H, W, 3), depth float32 (H, W) m (inf =
                                            none), K
  segment  phrase, [rgb]                    SAM3 masks of that phrase in a frame this episode's
                                            cameras delivered
  world_state  ended                        (a rehearsal in a world) the simulation's end state for
                                            the world's check
  event    what, data                       appended to the episode's event log
  done     result, error, usage             the program's last word (the server writes the record)
"""

from __future__ import annotations

import json

import numpy as np


def _default(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


def send(sock, header, arrays=None):
    arrays = [a for a in (arrays or []) if a is not None]
    header = dict(header, _arrays=[dict(dtype=str(a.dtype), shape=list(a.shape)) for a in arrays])
    sock.send_multipart(
        [json.dumps(header, default=_default).encode()]
        + [np.ascontiguousarray(a).tobytes() for a in arrays]
    )


def recv(sock):
    parts = sock.recv_multipart()
    header = json.loads(parts[0])
    arrays = [
        np.frombuffer(b, dtype=d["dtype"]).reshape(d["shape"]).copy()
        for b, d in zip(parts[1:], header.pop("_arrays", []))
    ]
    return header, arrays


def jdump(o, **kw):
    return json.dumps(o, default=_default, **kw)


def send_done(sock_path, why):
    """The program's host never reported: the episode's end, said to the server for it."""
    import zmq

    c = zmq.Context()
    s = c.socket(zmq.REQ)
    s.setsockopt(zmq.RCVTIMEO, 60000)
    s.setsockopt(zmq.LINGER, 0)
    try:
        s.connect(f"ipc://{sock_path}")
        send(s, dict(cmd="done", result=None, error=why))
        recv(s)
    except Exception:
        pass
    finally:
        s.close()
        c.term()
