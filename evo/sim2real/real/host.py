"""The host of a program on the real rig (or the simulated rig standing in for it): RealSim over the
episode's socket (the full calib.json, rig.json's speed, the task timing) under the simulation's
program API (robot.py: millimetres and degrees, the left arm only). The program file is the
session's, unchanged. run.py starts this inside the program sandbox (no network: the episode server
is reached through the episode's Unix socket only).

    python -I -m evo.sim2real.real.host --program <dir>/program.py --sock <real.sock> --out <dir>
        [options of run.py program]

The task's text is the server's. Writes in --out: output.txt (the program's prints, every command
with its result), shown/ (robot.show), program.json.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import linecache
import os
import sys
import time
import traceback
from pathlib import Path


class State:
    """practice.world_state's names over the state the server wrote at the end of a rehearsal: what
    a world's success(state) reads."""

    def __init__(self, s):
        self.scene, self.start, self.ended, self.time_s = (
            s.get("scene"),
            s.get("start"),
            s.get("ended"),
            s.get("time_s"),
        )
        self._s = s

    def _body(self, name):
        b = self._s["bodies"].get(str(name))
        if b is None:
            raise KeyError(f"no body {name!r}: there are {sorted(self._s['bodies'])}")
        return b

    def truth(self):
        return json.loads(json.dumps(self._s["truth"]))

    def pos(self, name):
        return list(self._body(name)["pos"])

    def points(self, name):
        return [list(p) for p in self._body(name)["points"]]

    def rot(self, name):
        r = self._body(name)["rot"]
        if r is None:
            raise KeyError(
                f"{name!r} is a composite of several bodies: it has a centre (pos), its bodies' "
                "places (points), no axes"
            )
        return [list(row) for row in r]

    def speed(self, name):
        return float(self._body(name)["speed"])

    def touching(self, name):
        return json.loads(json.dumps(self._body(name)["touching"]))

    def held(self, name):
        t = self.touching(name)
        return bool(t["robot"]) and not t["others"]

    def joint(self, name):
        if str(name) not in self._s["joints"]:
            raise KeyError(f"no slide or hinge joint {name!r} in the world's MJCF")
        return float(self._s["joints"][str(name)])

    def simulator(self):
        return json.loads(json.dumps(self._s.get("simulator") or dict(ok=False)))


def arguments():
    """The options run.py passes on (those of `run.py program`)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--program", required=True)
    ap.add_argument("--sock", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--no-settle",
        action="store_true",
        help="RealSim's own settles only (default: robot.py, settle)",
    )
    ap.add_argument(
        "--program-limit",
        type=float,
        help="s on the program's clock (default: the server's robot-time limit)",
    )
    ap.add_argument(
        "--robot-clock",
        action="store_true",
        help="robot.time_s(): the rig's clock (default: robot.py, time)",
    )
    ap.add_argument(
        "--speed", type=float, default=None, help="RealSim's time scale (default: rig.json speed)"
    )
    ap.add_argument(
        "--guard-speed", type=float, default=0.005, help="m/s of the stop_on_contact moves"
    )
    ap.add_argument(
        "--guard-speed-high",
        type=float,
        default=None,
        help="m/s of their part above 150 mm (default: --guard-speed)",
    )
    ap.add_argument(
        "--guard-dz",
        type=float,
        default=None,
        help="m the hand is held up at a contact (default rig.json's)",
    )
    ap.add_argument(
        "--free-push",
        action="store_true",
        help="a push down after a contact: a plain move (default: guarded, slow)",
    )
    ap.add_argument(
        "--confirm-contact",
        action="store_true",
        help="a guarded line's stop without force is not a contact (robot.py CONFIRM)",
    )
    ap.add_argument(
        "--max-stops",
        type=int,
        default=3,
        help="safety stops of the arm server before the episode ends",
    )
    ap.add_argument(
        "--raw-force",
        action="store_true",
        help="state()'s force_n as the arm reports it (default: minus its "
        "reading at the start, the hand free and empty)",
    )
    ap.add_argument(
        "--world",
        help="a rehearsal in a session's world (run.py --backend sim --world): the program gets "
        "the robot the world's robot() returns, and the world's success() judges the simulation's "
        "end state",
    )
    ap.add_argument(
        "--world-seed",
        type=int,
        default=0,
        help="the scene's seed (the world's random numbers are its)",
    )
    return ap.parse_args()


def main():
    a = arguments()
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    w0 = time.time()
    import numpy as np

    from evo.program_check import check_program
    from evo.sim2real.real import robot as real
    from evo.sim2real.real import twin
    from evo.sim2real.real.client import Link, Segmenter, SocketCams
    from evo.sim2real.sim import practice, scenes
    from evo.sim2real.sim.api import TimeUp

    link = Link(a.sock)
    hello = link.call("hello")[0]
    if hello.get("backend") == "robot":
        calib = twin.load_calib()  # (the real rig's: cameras + adapter)
    else:  # (the simulated rig standing in: its own mounts)
        calib = hello["arm_calib"]
    S = twin.RealSim(
        real.ReplyArm(link),
        SocketCams(link),
        twin.load_rig(),
        calib,
        speed=a.speed,
        v_max=None,
        log_dir=None,
    )
    S.task_timing = True  # (real_sim FREE_PHASES timing, as the real runs)
    # (the simulated rig standing in: its arm starts at ITS home pose, 55 mm from the twin's, and
    # robot.home() must return there: "back to the initial pose" is judged)
    if hello.get("arm_q_home") is not None:
        S.q_home = np.asarray(hello["arm_q_home"], float)
    text = link.call("task")[0]["task"]["instruction"]
    seg = Segmenter(link)
    code = Path(a.program).read_text()
    bad = check_program(code)
    error = None
    w_setup = time.time() - w0
    with open(out / "output.txt", "w", buffering=1) as log:
        log.write(
            f"# task: {text}\n# {hello.get('backend')} {hello.get('mode')}: robot time limit "
            f"{hello['robot_time_limit_s']} s, "
            "model calls off\n"
        )
        R = real.RealRobot(
            S,
            link,
            seg,
            out,
            hello,
            guard_speed=a.guard_speed,
            guard_dz=a.guard_dz,
            soft_push=not a.free_push,
            max_stops=a.max_stops,
            tare_force=not a.raw_force,
            sim_clock=not a.robot_clock,
            settle_all=not a.no_settle,
            program_limit_s=a.program_limit,
            trace=log,
            confirm_contact=a.confirm_contact,
            guard_speed_high=a.guard_speed_high,
        )
        # A world (a rehearsal: the simulation is the robot): as practice.episode does it, in ONE
        # namespace. Its scene() is called again here, for the seed, because its check and its robot
        # may read what scene() noted (the server built the scene from the same call in
        # world_tool.py); its robot() wraps the robot the program gets; its success() judges the end
        # state the server gives (world_state).
        wns, w_why, mine = None, None, None
        if a.world:
            wns, _, w_why = practice._world(a.world, scenes.empty(a.world_seed), a.world_seed, log)
        if w_why:
            how = "world: " + w_why
        elif bad:
            how = "refused: " + "; ".join(bad)
        else:
            linecache.cache["program.py"] = (len(code), None, code.splitlines(True), "program.py")
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                try:
                    given = real.program_robot(R)
                    if wns is not None and "robot" in wns:
                        try:
                            given = wns["robot"](
                                given,
                                np.random.default_rng([int(a.world_seed), 78]),
                                practice.WorldKit,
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
                            raise real.EpisodeEnd(
                                f"world: its robot() failed ({type(e).__name__}: {str(e)[:200]})"
                            )
                    ns = {"__name__": "program"}
                    exec(compile(code, "program.py", "exec"), ns)
                    ns["run"](given, text)
                    how = "returned"
                except TimeUp as e:
                    how = f"time: {e}"
                except real.EpisodeEnd as e:
                    how = f"ended: {str(e)[:300]}"
                except (Exception, SystemExit) as e:  # the program's own failure
                    traceback.print_exc(limit=-6)
                    how = f"error: {type(e).__name__}: {str(e)[:200]}"
                    error = how[7:]
                    (out / "program_error.txt").write_text(traceback.format_exc())
        if wns is not None and "success" in wns:  # the world's own check, on the scene at rest
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                if w_why:
                    mine = dict(ok=False, error="the world failed: " + w_why)
                else:
                    st = link.call("world_state", ended=how)[0]
                    mine = (
                        practice.world_check(wns["success"], State(st["state"]))
                        if st.get("state")
                        else dict(
                            ok=False, error="no end state from the server: " + str(st.get("why"))
                        )
                    )
            log.write(f"# the world's success(): {json.dumps(mine)}\n")
        log.write(f"# ended: {how}\n")
    try:
        S.flush()
    except BaseException as e:
        error = error or f"final flush: {type(e).__name__}: {e}"[:300]
    c = R.counts()
    wall = time.time() - w0
    waited = sum(link.wait.values())
    result = dict(
        ended=how,
        commands=c["commands"],
        shown=c["shown"],
        safety_stops=c["stops"],
        refusals=c["refusals"],
        right_arm_commands=c["right_arm"],
        unconfirmed_stops=c["unconfirmed"],
    )
    if mine is not None:
        result["world_check"] = mine
    usage = dict(
        wall_s=round(wall, 3),
        setup_wall_s=round(w_setup, 3),
        waiting_on_world_s=round(waited, 3),
        compute_wall_s=round(wall - waited - w_setup, 3),
        requests=dict(link.n),
        segment_calls=seg.calls,
        speed=S.speed,
        guard_speed=a.guard_speed,
        guard=R.guard,
        push=None if a.free_push else real.PUSH,
        confirm_contact=real.CONFIRM if a.confirm_contact else None,
        force_tare_n=None if R.tare is None else [round(float(v), 2) for v in R.tare],
        calib_keys=sorted(calib),
        program_clock=dict(
            kind="robot" if a.robot_clock else "sim",
            limit_s=R.limit,
            behind_robot_s=round(R.saved, 1),
        ),
    )
    link.call("done", result=result, error=error, usage=usage)
    json.dump(
        dict(result=result, error=error, usage=usage, timeline=S.timeline, trajectories=S.rec),
        open(out / "program.json", "w"),
        indent=1,
        default=str,
    )


if __name__ == "__main__":
    sys.exit(main())
