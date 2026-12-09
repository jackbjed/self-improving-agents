"""The episode server (privileged): ONE episode of a program on the real Panda, or on the simulated
rig standing in for it. The program runs in the program sandbox (host.py) and reaches this server
only through the episode's socket (protocol.py); only this server touches the robot.

Backends (spec "backend"):
  robot   the arm server (panda_twin code/real/arm_server.py, zmq on rig.json's port: it checks
          every trajectory against the safety limits and, unless started with --no-confirm, asks for
          each one in its own terminal) and both D415s (pyrealsense2), through panda_twin's
          RemoteArm, RealSenseCams and Recorder. Run with the robot client's Python
          (configs/local.yaml python.robot); run.py does.
  sim     the practice simulator's empty table filled by a session's world (spec "sim"), its left
          arm and its two cameras (SimBackend): the rehearsal of a program's whole real path.
Modes (spec "mode"):
  dry     NOTHING is sent. Each trajectory the program plans (and RealSim checked) is recorded; the
          arm stays where it is and the program gets its real state and real frames. Robot time is
          the planned motion's. After max_trajectories the next one is refused.
  live    trajectories go to the arm (robot: the arm server's checks and confirmation), until the
          robot-time limit (motion and waits only, as in simulation) or max_trajectories.

    <python> -I server.py --spec <out>/spec.json --sock <dir>/real.sock --out <out>
Writes into <out>: actions.jsonl (every trajectory, planned or sent, and the reply), events.jsonl,
timeline.json, frames/ (every frame the program got), video/ + episode.mp4 (robot: both cameras),
sim/ (the sim backend's record), server.json (the result; run.py adds the verdict).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:  # (the robot client's Python has no install of ours)
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from evo.sim2real.real import protocol  # noqa: E402


def frame_key(rgb):
    return hashlib.md5(np.ascontiguousarray(rgb[::4, ::4]).tobytes()).hexdigest()


class RobotBackend:
    """The real arm (the arm server) and cameras."""

    clock = "unix"

    def __init__(self, spec, out):
        from evo.sim2real.real import twin

        rig = twin.load_rig()
        self.arm = twin.RemoteArm(rig["server"]["host"], spec.get("port") or rig["server"]["port"])
        hi = self.arm.hello()
        if not hi.get("ok"):
            raise SystemExit(f"arm server: {hi}")
        if spec["mode"] == "live" and not hi.get("allow_motion"):
            raise SystemExit(
                "the arm server is read-only: start it with --allow-motion for a live run"
            )
        self.hello_info = {k: hi.get(k) for k in ("fake", "allow_motion", "confirm", "log")}
        self.cams = twin.RealSenseCams(rig)
        self.rig = rig
        self.rec = None
        r = rig.get("record", {})
        if spec.get("record", True):
            from recorder import Recorder

            self.rec = Recorder(
                out,
                time.time(),
                float(r.get("fps", 15)),
                float(spec.get("depth_fps", 0)),
                int(r.get("crf", 23)),
                "unix",
            )
            self.cams.attach_recorder(self.rec)

    def wall(self):
        return time.time()

    def state(self):
        return self.arm.state()

    def execute(self, h):
        return self.arm.execute(
            h["t"],
            h["q"],
            grip=h.get("grip"),
            settle=h.get("settle", False),
            phase=h.get("phase"),
            hold_after=h.get("hold_after", 0.1),
            guard=h.get("guard"),
        )

    def idle(self, T_):
        time.sleep(max(0.0, float(T_)))

    def wait_gripper(self, timeout):
        return self.arm.wait_gripper(timeout)

    def frame(self, cam):
        f = self.cams.get(cam, after=time.time() + 0.04)
        return f["rgb"], f["depth"].astype(np.float32), tuple(float(x) for x in f["K"])

    def finish(self, h, out):
        meta = None
        if self.rec is not None:
            self.cams.rec = None
            meta = self.rec.close()
        self.cams.close()
        return dict(judge=None, video=meta, arm_server=self.hello_info)


class SimBackend:
    """The practice simulator (the D415s' depth and calibration errors) standing in for the robot
    and the scene: its LEFT arm follows the trajectories as the arm server would (the same limits
    check, the gripper, the contact guard, a force stop), its scene and left-wrist cameras deliver
    the frames. A free rehearsal of a program's whole real path."""

    clock = "sim time"
    CAMS = {"d415": "scene", "L_wrist": "left_wrist"}

    def __init__(self, spec, out):
        import mujoco

        from evo.sim2real.real import twin
        from evo.sim2real.sim import practice
        from evo.sim2real.sim.tasks import Episode

        e = spec["sim"]
        self.mj, self.out = mujoco, Path(out) / "sim"
        self.ep = Episode(
            e["task"],
            seed=int(e["seed"]),
            sensors=e.get("sensors", "d415"),
            record=bool(spec.get("record", True)),
            scene=e.get("scene"),
        )
        self.C = C = self.ep.S
        self.A = A = C.arms["L"]
        self.rig = rig = twin.load_rig()
        self.lim = twin.Limits(rig, twin.Kin(rig, {}))  # (the simulation's hand has no adapter)
        c = rig["control"]
        self.track_abort, self.force_abort = (
            float(c["track_abort"]),
            float(e.get("force_abort_n") or c["force_abort"]),
        )
        # (spec sim.force_abort_n: a rehearsal's own force abort in place of rig.json's 35 N, to see
        # the rest of an
        #  episode that the rig's would end: run.py program --sim-force-abort. Not the rig's
        #  behaviour.)
        self.dt = float(C.m.opt.timestep)
        self.g_target, self.g_speed, self.t_grip = (
            float(A.g_cmd),
            float(rig["gripper"]["move_speed"]) / 2,
            -1.0,
        )
        # (the gripper's force: the simulation's servo closes with up to 70 N, the rig's grasp with
        # rig.json's 30 N. On
        #  a tapered or supported object the simulation's squeeze alone pushes the hand away with
        #  more than the arm server's force abort (35 N), which ends an episode here and would not
        #  on the rig: spec sim.grip_force_n)
        if e.get("grip_force_n"):
            C.m.actuator_forcerange[A.grip] = [-float(e["grip_force_n"]), float(e["grip_force_n"])]
        self.grip_force_n = float(C.m.actuator_forcerange[A.grip][1])
        Rs, es = C.nominal_camera("d415")  # the mounts the program is told: the nominal ones
        Rw, ew = C.nominal_camera("L_wrist")  # (the episode's true ones differ: CALIB)
        hb = C.m.body("L_hand").id
        Rh, ph = C.d.xmat[hb].reshape(3, 3), C.d.xpos[hb]
        Ts, Th = np.eye(4), np.eye(4)
        Ts[:3, :3], Ts[:3, 3] = Rs, es
        Th[:3, :3], Th[:3, 3] = Rh.T @ Rw, Rh.T @ (ew - ph)
        self.hello_info = dict(
            sim=True,
            env="sim_bimanual_grippers",
            sim_task=self.ep.task.name,
            seed=int(e["seed"]),
            grip_force_n=self.grip_force_n,
            force_abort_n=self.force_abort,
            q_home=[float(v) for v in A.home],  # (where this arm starts)
            calib=dict(
                scene_cam=dict(T_world_cam=Ts.tolist()), wrist_cam=dict(T_hand_cam=Th.tolist())
            ),
        )
        # (a world's own task: the scene is the world's, built by world_tool.py in the sandbox; its
        # text is the task; its
        #  check runs in the sandbox too, on the state this server gives at the end: no world code
        #  runs in this process)
        self.task = dict(
            kind=e.get("kind") or self.ep.task.name, instruction=e.get("text") or self.ep.text
        )
        self.start = practice.truth(self.ep) if e.get("world") else None

    def world_state(self, ended):
        """The simulation's TRUE state at the end, as a world's success(state) reads it
        (practice.world_state: the same names and units), for the world's check in the sandbox
        (host.py)."""
        from evo.sim2real.sim import practice

        C = self.C
        self.ep.finish()  # (1 s at rest first, as an episode's judge: idempotent)
        st = practice.world_state(self.ep, self.start, ended)
        names = (
            list(C.objects)
            + list(C.groups)
            + [
                C.m.body(b).name
                for b in range(1, C.m.nbody)
                if C.m.body(b).name.startswith("w_") and b not in C.group_of
            ]
        )
        bodies, joints = {}, {}
        for n in dict.fromkeys(names):
            try:
                rot = st.rot(n)
            except KeyError:
                rot = None  # (a composite: a centre and points, no axes)
            bodies[n] = dict(
                pos=st.pos(n),
                points=st.points(n),
                rot=rot,
                speed=st.speed(n),
                touching=st.touching(n),
            )
        for j in range(C.m.njnt):
            try:
                joints[C.m.joint(j).name] = st.joint(C.m.joint(j).name)
            except KeyError:
                pass
        return dict(
            scene=st.scene,
            start=st.start,
            ended=ended,
            time_s=round(float(C.d.time), 1),
            truth=st.truth(),
            bodies=bodies,
            joints=joints,
            simulator=st.simulator(),
        )

    # ---- the arm
    def _step(self, q=None):
        C, A = self.C, self.A
        if q is not None:
            A.q_cmd = np.asarray(q, float).copy()
        C.d.ctrl[A.arm_a] = A.q_cmd + A.bias
        A.g_cmd += float(
            np.clip(self.g_target - A.g_cmd, -self.g_speed * self.dt, self.g_speed * self.dt)
        )
        C.d.ctrl[A.grip] = A.g_cmd
        C.step()

    def _hold(self, T_):
        for _ in range(max(0, int(round(float(T_) / self.dt)))):
            self._step()

    def _force(self):
        return self.C.contacts()["L"][1]

    def _tcp_z(self, q):
        return float(self.C.fk("L", q)[0][2])

    def wall(self):
        return float(self.C.d.time)

    def state(self):
        C, A = self.C, self.A
        return dict(
            ok=True,
            q=C.d.qpos[A.qa].tolist(),
            dq=C.d.qvel[A.va].tolist(),
            width=float(C.width("L")),
            grasped=None,
            f_ext=np.r_[C.force_estimate("L"), 0, 0, 0].tolist(),
            mode=2,
            errors=[],
            t=float(C.d.time),
            bias=[0.0] * 7,
            fault=None,
        )

    def execute(self, h):
        C, A = self.C, self.A
        t, Q = np.asarray(h["t"], float), np.asarray(h["q"], float)
        why = self.lim.check_traj(t, Q, C.d.qpos[A.qa].copy())
        if why:
            return dict(ok=False, refused=True, why="refused by the server: " + why)
        grip, guard = h.get("grip"), h.get("guard")
        if grip is not None:
            self.g_target = (
                0.0
                if grip["kind"] == "grasp"
                else float(np.clip(float(grip["width"]) / 2, 0.0, 0.04))
            )
            self.t_grip = float(C.d.time)
        every = max(int(round(0.005 / self.dt)), 1)  # (force, lag and guard: every 5 ms)
        f0 = self._force()
        fh = [f0] * 3
        # (the servo's standing error is not a contact)
        z_off = float(C.tool_pose("L")[0][2]) - self._tcp_z(Q[0])
        track = fmax = 0.0
        n = max(int(round(float(t[-1]) / self.dt)), 1) if len(t) > 1 else 0
        for i in range(1, n + 1):
            ti = float(t[-1]) * i / n
            q = np.array([np.interp(ti, t, Q[:, j]) for j in range(7)])
            self._step(q)
            if i % every:
                continue
            qm = C.d.qpos[A.qa]
            lag = float(np.abs(qm - q - 0).max())
            track = max(track, lag)
            fh = fh[1:] + [self._force()]
            f = np.median(fh, axis=0)
            fm = float(np.linalg.norm(f - f0))
            fmax = max(fmax, fm)
            if lag > self.track_abort or fm > self.force_abort:
                A.q_cmd = qm.copy()
                self._hold(0.3)
                return dict(
                    ok=False,
                    aborted=True,
                    why=f"stopped: lag {lag:.3f} rad, force {fm:.1f} N",
                    q_end=C.d.qpos[A.qa].tolist(),
                    hold=A.q_cmd.tolist(),
                )
            if guard is not None:
                dz = float(C.tool_pose("L")[0][2]) - self._tcp_z(q) - z_off
                dfz = abs(float(f[2] - f0[2]))
                if dz > guard["dz"] or dfz > guard["df"]:
                    A.q_cmd = qm.copy()
                    self._hold(0.3)
                    return dict(
                        ok=True,
                        guarded=True,
                        contact=dict(dz_mm=round(dz * 1000, 2), dfz_n=round(dfz, 2)),
                        q_end=C.d.qpos[A.qa].tolist(),
                        hold=A.q_cmd.tolist(),
                        track_max=track,
                        f_max=fmax,
                    )
        if len(Q):
            A.q_cmd = Q[-1].copy()
        self._hold(max(float(h.get("hold_after", 0.1)), self.dt))
        # (the servos' standing error taken out, as the arm server's settle; not while something
        # pushes back)
        for _ in range(3):
            if float(np.linalg.norm(self._force() - f0)) > 1.0:
                break
            A.bias = np.clip(A.bias + (A.q_cmd - C.d.qpos[A.qa]), -0.05, 0.05)
            self._hold(0.15)
        return dict(
            ok=True,
            q_end=C.d.qpos[A.qa].tolist(),
            hold=A.q_cmd.tolist(),
            track_max=track,
            f_max=fmax,
            guarded=guard is not None,
            contact=None,
        )

    def idle(self, T_):
        self._hold(T_)

    def wait_gripper(self, timeout):
        C = self.C
        t0 = float(C.d.time)
        hist = []
        while True:
            self._step()
            now = float(C.d.time)
            hist.append((now, C.width("L")))
            hist = [x for x in hist if now - x[0] <= 0.25]
            still = (
                now - hist[0][0] >= 0.2
                and max(x[1] for x in hist) - min(x[1] for x in hist) < 0.0002
            )
            if still and now - self.t_grip > 0.3 and abs(self.A.g_cmd - self.g_target) < 1e-6:
                return dict(ok=True, width=float(C.width("L")), waited=round(now - t0, 2))
            if now - t0 > float(timeout or 4.0):
                return dict(ok=True, width=float(C.width("L")), timeout=True)

    # ---- the cameras
    def frame(self, cam):
        o = self.C.observe(self.CAMS[cam])
        z = np.where(np.isfinite(o["depth"]), o["depth"], np.inf).astype(np.float32)
        return o["rgb"], z, tuple(float(x) for x in o["K"])

    def finish(self, h, out):
        v = self.ep.finish()
        self.out.mkdir(parents=True, exist_ok=True)
        video = self.C.write_video(self.out / "video.mp4")
        (self.out / "result.json").write_text(
            json.dumps(dict(v, scene=self.ep.scene), indent=1, default=str)
        )
        return dict(
            judge=dict(v, success=bool(v.get("ok")), category="success" if v.get("ok") else "fail"),
            video=None,
            sim_record=str(self.out),
            sim_video=str(video) if video else None,
        )


class RealEpisode:
    def __init__(self, spec, out):
        self.spec, self.out = spec, Path(out)
        self.mode = spec["mode"]
        assert self.mode in ("dry", "live"), self.mode
        (self.out / "frames").mkdir(parents=True, exist_ok=True)
        self.be = {"robot": RobotBackend, "sim": SimBackend}[spec["backend"]](spec, self.out)
        self.task = dict(spec["task"]) if spec.get("task") else dict(self.be.task)
        self.limit = float(spec["robot_time_limit_s"])
        self.max_traj = int(spec["max_trajectories"])
        self.t_wall0 = time.time()
        self.w0 = self.be.wall()  # (the backend's clock at the start)
        self.robot_s = 0.0  # motion + waits (dry: as planned)
        self.n_traj = self.n_sent = self.n_refused = 0
        self.frames = {}
        self.n_frame = 0
        self.timeline = []
        self.f_actions = open(self.out / "actions.jsonl", "w")
        self.f_events = open(self.out / "events.jsonl", "w")
        self.counts = dict(camera=0, segment=0)
        self.finished = None

    # ---- clocks
    def t_run(self):
        """Seconds since the start on the video's clock (robot: wall; sim: sim time)."""
        return float(self.be.wall() - self.w0)

    def now(self):
        """The program's robot clock: motion and waits only (the simulation's semantics), from 0 at
        the start."""
        return self.robot_s

    def log(self, what, **data):
        self.f_events.write(
            protocol.jdump(
                dict(t=round(self.now(), 3), t_run=round(self.t_run(), 3), what=what, data=data)
            )
            + "\n"
        )
        self.f_events.flush()

    # ---- requests
    def refuse(self, why):
        self.n_refused += 1
        return dict(ok=False, refused=True, why=why)

    def handle(self, h, arrays):
        cmd = h.get("cmd")
        if cmd == "hello":
            return dict(
                ok=True,
                real=self.spec["backend"] == "robot",
                backend=self.spec["backend"],
                mode=self.mode,
                twin=False,
                fake=False,
                allow_motion=self.mode == "live",
                camera_mounts="real",
                robot_time_limit_s=self.limit,
                t0=0.0,
                **{f"arm_{k}": v for k, v in self.be.hello_info.items()},
            ), []
        if cmd == "task":
            return dict(ok=True, task=self.task), []
        if cmd == "world_state":  # (a rehearsal in a world: for its check, host.py)
            if getattr(self.be, "start", None) is None:
                return dict(ok=True, state=None, why="this backend has no world"), []
            return dict(ok=True, state=self.be.world_state(h.get("ended"))), []
        if cmd == "now":
            return dict(ok=True, t=self.now()), []
        if cmd == "state":
            return dict(self.be.state(), ok=True), []
        if cmd == "execute":
            if self.robot_s >= self.limit:
                return self.refuse(f"episode robot-time limit ({self.limit:.0f} s) reached"), []
            if self.n_traj >= self.max_traj:
                return self.refuse(
                    f"{'dry run' if self.mode == 'dry' else 'episode'}: at most {self.max_traj} "
                    "trajectories"
                ), []
            n = self.n_traj
            self.n_traj += 1
            dur = float(np.asarray(h["t"], float)[-1]) if len(h["t"]) else 0.0
            self.timeline.append((round(self.t_run(), 3), "phase", str(h.get("phase") or "move")))
            ts, tw = self.now(), self.t_run()
            if self.mode == "dry":
                r = dict(
                    ok=True,
                    dry=True,
                    hold=list(np.asarray(h["q"], float)[-1]),
                    settle=None,
                    track_max=0.0,
                    f_max=0.0,
                )
                self.robot_s += dur + float(h.get("hold_after", 0.1))
            else:
                w0 = time.time()
                r = self.be.execute(h)
                self.n_sent += 1
                spent = (time.time() - w0) if self.spec["backend"] == "robot" else None
                self.robot_s += (
                    dur + float(h.get("hold_after", 0.1))
                    if spent is None
                    else min(spent, dur + 5.0)
                )
            self.f_actions.write(
                protocol.jdump(
                    dict(
                        kind="execute",
                        n=n,
                        mode=self.mode,
                        t_start=round(ts, 3),
                        t_run=round(tw, 3),
                        dur=round(dur, 3),
                        phase=h.get("phase"),
                        grip=h.get("grip"),
                        settle=h.get("settle"),
                        guard=h.get("guard"),
                        t=h["t"],
                        q=h["q"],
                        result=r,
                    )
                )
                + "\n"
            )
            self.f_actions.flush()
            return dict(r), []
        if cmd == "idle":
            T_ = float(h["T"])
            if self.robot_s >= self.limit:
                return self.refuse(f"episode robot-time limit ({self.limit:.0f} s) reached"), []
            if self.mode == "live":
                self.be.idle(T_)
            self.robot_s += T_
            return dict(ok=True), []
        if cmd == "wait_gripper":
            if self.mode == "dry":
                return dict(ok=True, width=self.be.state().get("width"), dry=True), []
            r = self.be.wait_gripper(h.get("timeout", 4.0))
            return dict(r if isinstance(r, dict) else {}, ok=True), []
        if cmd == "camera":
            rgb, depth, K = self.be.frame(h["cam"])
            self.counts["camera"] += 1
            self.frames[frame_key(rgb)] = True
            self.save_frame(h["cam"], rgb, depth, K)
            return dict(ok=True, K=list(K), t=self.now()), [rgb, depth]
        if cmd == "segment":
            from evo import segmentation

            rgb = arrays[0] if arrays else None
            if rgb is None or frame_key(rgb) not in self.frames:
                return dict(
                    ok=True, scores=[], why="not a frame this episode's cameras delivered"
                ), []
            self.counts["segment"] += 1
            t0 = time.time()
            res = segmentation.segment(rgb, h["phrase"])
            self.log(
                cmd,
                phrase=h.get("phrase"),
                pts=None,
                scores=[round(s, 3) for _, s in res],
                wall_s=round(time.time() - t0, 2),
            )
            return dict(ok=True, scores=[s for _, s in res]), [m.astype(np.uint8) for m, _ in res]
        if cmd == "event":
            self.log(h.get("what"), **(h.get("data") or {}))
            self.timeline.append((round(self.t_run(), 3), "event", str(h.get("what"))[:80]))
            return dict(ok=True), []
        if cmd == "done":
            self.finish(h)
            return dict(ok=True), []
        return dict(ok=False, why=f"unknown request {cmd!r}"), []

    def save_frame(self, cam, rgb, depth, K):
        import cv2

        n = self.n_frame
        self.n_frame += 1
        base = self.out / "frames" / f"{n:03d}_{cam}"
        cv2.imwrite(str(base) + "_rgb.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(
            str(base) + "_depth.png",
            np.where(np.isfinite(depth), np.clip(depth * 1000, 0, 65535), 0).astype(np.uint16),
        )
        st = self.be.state()
        json.dump(
            dict(
                cam=cam,
                K=list(K),
                t=round(self.now(), 3),
                t_run=round(self.t_run(), 3),
                q=st.get("q"),
                width=st.get("width"),
            ),
            open(str(base) + ".json", "w"),
        )

    def finish(self, h):
        t_end = self.now()
        self.f_actions.close()
        self.f_events.close()
        info = self.be.finish(h, self.out)
        (self.out / "timeline.json").write_text(json.dumps(self.timeline))
        video = info.get("video")
        if video and video.get("streams"):  # (robot: episode.mp4, both cameras with the phases)
            (self.out / "run.json").write_text(
                json.dumps(dict(server_log=(self.be.hello_info or {}).get("log")))
            )
            try:
                from recorder import compose

                info["episode_video"] = compose(self.out)
            except Exception as e:
                info["episode_video"] = f"not written: {e!r}"
        res = dict(
            mode=self.mode,
            backend=self.spec["backend"],
            task=self.task,
            program_result=h.get("result"),
            program_error=h.get("error"),
            program=h.get("usage") or {},
            robot_time_s=round(t_end, 3),
            robot_time_limit_s=self.limit,
            time_limit_hit=t_end >= self.limit,
            trajectories=dict(
                planned=self.n_traj, sent=self.n_sent, refused=self.n_refused, max=self.max_traj
            ),
            counts=self.counts,
            wall_s=round(time.time() - self.t_wall0, 1),
            **info,
        )
        json.dump(res, open(self.out / "server.json", "w"), indent=1, default=protocol._default)
        self.finished = res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--sock", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import zmq

    spec = json.load(open(a.spec))
    out = Path(a.out)
    try:
        ep = RealEpisode(spec, out)
    except BaseException:
        out.mkdir(parents=True, exist_ok=True)
        (out / "server_error.txt").write_text(traceback.format_exc())
        raise
    ctx = zmq.Context()
    sock = ctx.socket(zmq.REP)
    sock.bind(f"ipc://{a.sock}")
    os.chmod(a.sock, 0o600)
    Path(str(a.sock) + ".ready").write_text("ready\n")
    idle_timeout = float(spec.get("idle_timeout_s", 900))
    poller = zmq.Poller()
    poller.register(sock, zmq.POLLIN)
    while ep.finished is None:
        if not poller.poll(int(idle_timeout * 1000)):
            ep.finish(
                dict(
                    result=None,
                    error=f"no request for {idle_timeout:.0f} s (the program hung or died)",
                )
            )
            break
        h, arrays = protocol.recv(sock)
        try:
            r, arr = ep.handle(h, arrays)
        except Exception as e:
            r, arr = dict(ok=False, why=f"server error: {type(e).__name__}: {e}"[:400]), []
            (out / "server_error.txt").write_text(traceback.format_exc())
        protocol.send(sock, r, arr)
    sock.close(linger=0)
    ctx.term()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
