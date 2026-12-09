"""Physical execution of a frozen program on the real rig's left Panda, under operator supervision.

  python -m evo.sim2real.real.run check [--object "blue ring"]
        no motion: the arm server's answer and the arm's state, a frame from each camera, SAM3 on
        them for the object
  python -m evo.sim2real.real.run program --task insertion|sweeping --program P
        [--mode dry|live] [--tag NAME] [--confirm-contact] [--depth-fps 1]
        [--instruction TEXT|FILE] [--sponge C --pieces NAME --target "C paper|tape"]
        [--backend sim --world W.py --seed N]

        ONE episode of the program, unchanged: its host in the program sandbox (host.py), the
        episode server for the robot (server.py). dry (the default) sends no motion; live sends it,
        only with the operator at the E-stop, the typed LIVE confirmation and the arm server started
        with --allow-motion (which then asks for every trajectory). After a live episode the
        operator gives the verdict. --backend sim: the rehearsal on the simulated rig, in a
        session's world (default: the task world beside the program, worlds/wNN.py of its
        result.json), judged by that world.
  python -m evo.sim2real.real.run verdict RUN_DIR success|fail
        [--inside N --total M] [--knocked-off] [--intervened] [--note ...]

        the operator's verdict on a live episode, after it (or to correct it)
  python -m evo.sim2real.real.run summary [RUN_DIR ...]
        a table of the episodes

A run's directory (runs/real/<time>_<backend>_<mode>_<tag>/) is what evo.sim2real.feedback packs for
the next session. The episode server for the robot runs with the robot client's Python
(configs/local.yaml python.robot).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

from evo import config, sandbox, services
from evo.sim2real.real import protocol

HERE = Path(__file__).resolve().parent
RESULTS = config.RUNS / "real"
VENV_PY = sys.executable
CHECKLIST = (
    "LIVE RUN ON THE REAL ROBOT. Before you type LIVE:\n"
    "  - you are at the robot with the E-stop in your hand;\n"
    "  - the arm server runs with --allow-motion (and WITHOUT --no-confirm: it asks for every "
    "trajectory in its terminal);\n"
    "  - the arm is at the twin's home pose (from the panda_twin checkout: code/real/real_box.py "
    "home), the right arm parked;\n"
    "  - the scene is set: the objects where you want them, nothing else in the arm's way;\n"
    "  - both D415s plugged in; SAM3 up (python -m evo.services start sam3_text)."
)


def task_config(name):
    return yaml.safe_load((config.EXPERIMENTS / "sim2real" / name / "real.yaml").read_text())


def tree_hash(root):
    """sha256 over the relative paths and contents of the files under root."""
    h = hashlib.sha256()
    for p in sorted(
        q for q in Path(root).rglob("*") if q.is_file() and "__pycache__" not in q.parts
    ):
        h.update(str(p.relative_to(root)).encode())
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:16]


def git_rev():
    r = subprocess.run(
        ["git", "-C", str(config.ROOT), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    )
    d = subprocess.run(
        ["git", "-C", str(config.ROOT), "status", "--porcelain", "--", "evo"],
        capture_output=True,
        text=True,
    )
    return (r.stdout.strip() or "uncommitted") + ("+dirty" if d.stdout.strip() else "")


def server_env():
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("VIRTUAL_ENV", "VIRTUAL_ENV_PROMPT", "PYTHONPATH", "CONDA_PREFIX")
    }
    env.update(
        PYTHONNOUSERSITE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        MUJOCO_GL="egl",
    )
    dev = config.setting("gpu", "egl_device")
    if dev is not None:
        env["MUJOCO_EGL_DEVICE_ID"] = str(dev)
    return env


def arm_hello(port=None, timeout_s=5.0):
    """The arm server's hello (read-only), or None if it does not answer."""
    import zmq

    from evo.sim2real.real import twin

    rig = twin.load_rig()
    c = zmq.Context()
    s = c.socket(zmq.REQ)
    s.setsockopt(zmq.RCVTIMEO, int(timeout_s * 1000))
    s.setsockopt(zmq.LINGER, 0)
    s.connect(f"tcp://{rig['server']['host']}:{port or rig['server']['port']}")
    try:
        s.send(json.dumps(dict(cmd="hello")).encode())
        return json.loads(s.recv())
    except zmq.Again:
        return None
    finally:
        s.close()
        c.term()


def preflight(a):
    """The arm server's answer, the operator's LIVE confirmation, SAM3 -> the arm server's hello ({}
    on the sim)."""
    hi = {}
    if a.backend == "robot":
        hi = arm_hello(a.port)
        if hi is None:
            raise SystemExit(
                "the arm server does not answer (panda_twin code/real/arm_server.py; "
                "--allow-motion for a live run)"
            )
        print(
            f"arm server: {'FAKE arm' if hi.get('fake') else 'the REAL arm'}, motion "
            f"{'allowed' if hi.get('allow_motion') else 'not allowed'}"
            f"{', each trajectory confirmed there' if hi.get('confirm') else ''}",
            flush=True,
        )
    if a.mode == "live" and a.backend == "robot" and not hi.get("fake"):
        if not sys.stdin.isatty():
            raise SystemExit("a live robot run needs the operator at this terminal")
        print(CHECKLIST + getattr(a, "checklist_more", ""))
        if input("Type LIVE to send motion to the real arm: ").strip() != "LIVE":
            raise SystemExit("not confirmed: nothing was run")
    if not services.alive("sam3_text"):
        raise SystemExit("SAM3 is not answering: python -m evo.services start sam3_text")
    return hi


def sweep_text(a, T):
    """The sweeping task's text for this table from the operator's words; None if they are not
    given."""
    if not (a.sponge or a.pieces or a.target):
        return None
    if not (a.sponge and a.pieces and a.target):
        raise SystemExit(
            "--task sweeping on the robot: give --sponge COLOUR --pieces NAME --target 'COLOUR "
            "paper' | 'COLOUR tape' "
            "(and --scrub COLOUR, --sponge-on small|tall if they apply), or --instruction with "
            "the whole text"
        )

    def colour(c, what):
        c = " ".join(c.lower().split())
        if c not in T["colours"]:
            raise SystemExit(
                f"{what}: {c!r} is not a colour this program knows; it knows: "
                + ", ".join(T["colours"])
            )
        return c

    t = a.target.lower().split()
    if len(t) < 2 or t[-1] not in ("paper", "tape"):
        raise SystemExit(
            "--target: 'COLOUR paper' (a sheet of paper) or 'COLOUR tape' (an outline of tape), "
            "e.g. 'white paper'"
        )
    tc = colour(" ".join(t[:-1]), "--target")
    sponge = f"the {colour(a.sponge, '--sponge')} sponge" + (
        f" with the {colour(a.scrub, '--scrub')} scrubbing side" if a.scrub else ""
    )
    if a.sponge_on:
        sponge += f" (it lies on a {a.sponge_on} block)"
    target = f"the {tc} sheet of paper" if t[-1] == "paper" else f"the area outlined with {tc} tape"
    return T["text_template"].format(
        sponge=sponge, pieces=" ".join(a.pieces.lower().split()), target=target
    )


# -------------------------------------------------------------------------------------- one episode
def run_program(a):
    from evo.sim2real.sim.practice import check_program

    program = Path(a.program).resolve()
    if not program.is_file():
        raise SystemExit(f"{program}: no such program")
    bad = check_program(program.read_text())
    if bad:
        raise SystemExit("the program is refused: " + "; ".join(bad))
    T = task_config(a.task)
    limit = float(T["program_limit_s"])
    # the program's limit is the simulation's, on the program's clock (robot.py, time); the rig's
    # own is longer, as its stop_on_contact moves are slower
    a.time_limit = a.time_limit or (limit if a.robot_clock else T["rig"]["time"] * limit)
    a.max_trajectories = a.max_trajectories or (40 if a.mode == "dry" else T["rig"]["trajectories"])
    a.checklist_more, a.held_question, a.count = "", T["held"], T.get("count")
    text = T.get("text")
    # (its text names what is on this table)
    if a.task == "sweeping" and not a.instruction and a.backend == "robot":
        text = sweep_text(a, T)
        if text is None:
            raise SystemExit(
                "--task sweeping on the robot: its text names the sponge, the small objects and "
                "the marker. Give "
                "--sponge COLOUR --pieces NAME --target 'COLOUR paper' | 'COLOUR tape', or "
                "--instruction with the whole text"
            )
    if a.instruction:
        text = (
            Path(a.instruction).read_text().strip()
            if Path(a.instruction).is_file()
            else a.instruction.strip()
        )
    if a.task == "sweeping" and a.backend == "robot":  # (the operator checks it against the table)
        print("task text:", text, flush=True)
        a.checklist_more += f"\n  task text: {text}"
    world = own_world(a, program) if a.backend == "sim" else None
    hi = preflight(a)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = (
        Path(a.out_root or RESULTS) / f"{stamp}_{a.backend}_{a.mode}_{a.tag or program.parent.name}"
    )
    prog_out = out / "program"
    prog_out.mkdir(parents=True)
    task = sim = None
    if a.backend == "robot":
        task = dict(kind=a.task, instruction=text)
    else:  # (sim: the world's scene of the seed and its own text)
        made = world_scene(world, a.seed, out / "sim")
        sim = dict(
            task="insert_varied",
            kind=a.task,
            seed=a.seed,
            sensors=a.sensors,
            scene=made["scene"],
            world=str(world),
            grip_force_n=sim_grip_force(a),
            force_abort_n=a.sim_force_abort,
            text=text if a.instruction else made["text"] or text,
        )
    spec = dict(
        mode=a.mode,
        backend=a.backend,
        task=task,
        robot_time_limit_s=a.time_limit,
        max_trajectories=a.max_trajectories,
        record=not a.no_record,
        depth_fps=a.depth_fps,
        port=a.port,
        sim=sim,
        skills=str(program),
        kind="program",
        program_time_limit_s=limit,
        robot_clock=a.robot_clock,
        program_task=a.task,
        speed=a.speed,
        guard_speed=a.guard_speed,
        guard_speed_high=a.guard_speed_high or a.guard_speed,
        guard_dz=a.guard_dz,
        free_push=a.free_push,
        raw_force=a.raw_force,
        confirm_contact=a.confirm_contact,
        max_stops=a.max_stops,
        settle_all=not a.no_settle,
        platform=git_rev(),
        started=stamp,
    )
    skill = out / "skill"
    skill.mkdir()
    shutil.copy2(program, skill / "program.py")  # (the sandbox sees this copy only)
    # (and the world's: host.py gives the program the world's robot and runs its check)
    if world is not None:
        shutil.copy2(world, skill / "world.py")
    spec["skills_hash"] = tree_hash(skill)
    (out / "spec.json").write_text(json.dumps(spec, indent=1))
    host_args = [
        "--program",
        str(skill / "program.py"),
        "--guard-speed",
        str(a.guard_speed),
        "--max-stops",
        str(a.max_stops),
        "--guard-speed-high",
        str(a.guard_speed_high or a.guard_speed),
        "--program-limit",
        str(limit),
    ]
    host_args += (["--robot-clock"] if a.robot_clock else []) + (
        ["--no-settle"] if a.no_settle else []
    )
    host_args += (["--speed", str(a.speed)] if a.speed is not None else []) + (
        ["--guard-dz", str(a.guard_dz)] if a.guard_dz is not None else []
    )
    host_args += (
        (["--free-push"] if a.free_push else [])
        + (["--confirm-contact"] if a.confirm_contact else [])
        + (["--raw-force"] if a.raw_force else [])
    )
    host_args += (
        ["--world", str(skill / "world.py"), "--world-seed", str(int(a.seed))]
        if world is not None
        else []
    )
    launch(a, out, prog_out, spec, skill, host_args, hi)
    if world is not None:
        world_verdict(a, out, world)
    txt = prog_out / "output.txt"  # the program's own prints (not the commands' log)
    own = (
        [x for x in txt.read_text().splitlines() if x.strip() and not x.startswith("#")]
        if txt.exists()
        else []
    )
    if own:
        print(f"the program's own output ({txt}; {len(own)} lines, the first 8):")
        for x in own[:8]:
            print("  " + x[:200])
    return out


def sim_grip_force(a):
    """--backend sim: the force the simulated gripper closes with (N), or None for the simulation's
    own (70 N). --sim-grip-force N | rig | sim; default: the rig's grasp force (rig.json: 30 N), as
    the rehearsals were run."""
    f = a.sim_grip_force or "rig"
    if f == "sim":
        return None
    if f == "rig":
        from evo.sim2real.real import twin

        return float(twin.load_rig()["gripper"]["grasp_force"])
    return float(f)


def own_world(a, program):
    """--world, or the task world of the session the program is in (its result.json's task_world:
    worlds/wNN.py)."""
    if a.world:
        w = Path(a.world).resolve()
    else:
        r = program.parent / "result.json"
        k = json.loads(r.read_text()).get("task_world") if r.exists() else None
        if k is None:
            raise SystemExit(
                "--world FILE is needed: the program's directory names no task world (result.json "
                "task_world)"
            )
        w = program.parent / "worlds" / f"w{int(k):02d}.py"
    if not w.is_file():
        raise SystemExit(f"{w}: no such world")
    return w


def world_scene(world, seed, out):
    """The empty table of the seed as the world fills it, and the world's own task text (None
    without a goal()): world code runs in the program sandbox only (world_tool.py)."""
    out.mkdir(parents=True, exist_ok=True)
    # (the sandbox's second writable directory: unused)
    sock_dir = Path(tempfile.mkdtemp(prefix="evo-w-"))
    try:
        cmd = sandbox.program_cmd(
            [
                VENV_PY,
                "-I",
                "-m",
                "evo.sim2real.real.world_tool",
                "--seed",
                str(int(seed)),
                "--world",
                str(world),
                "--out",
                str(out),
            ],
            world.parent,
            out,
            sock_dir,
        )
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    finally:
        shutil.rmtree(sock_dir, ignore_errors=True)
    if r.returncode != 0:
        raise SystemExit(f"the world's scene: {(r.stderr.strip().splitlines() or ['failed'])[-1]}")
    return dict(
        scene=json.loads((out / "scene.json").read_text()),
        text=(out / "task.txt").read_text() if (out / "task.txt").exists() else None,
    )


def world_verdict(a, out, world):
    """After a rehearsal in a world: the world's own check (host.py ran it in the sandbox on the
    simulation's end state) -> the verdict of result.json, with the task's count as the check
    reports it."""
    r = json.loads((out / "result.json").read_text())
    if a.mode == "dry":
        return
    c = (
        (r.get("program_result") or {}).get("world_check")
        if isinstance(r.get("program_result"), dict)
        else None
    )
    if not isinstance(c, dict):
        c = dict(
            ok=False, error="the world's check did not run (program/output.txt, program/host.log)"
        )
    v = dict(
        by=f"the world's success() ({world.name})",
        success=bool(c.get("ok")),
        category="success" if c.get("ok") else "fail",
        world_check=c,
    )
    cnt = a.count
    if cnt:
        n, total = c.get(cnt["check"][0]), c.get(cnt["check"][1])
        total = len(total) if isinstance(total, list) else total
        if isinstance(n, int) and isinstance(total, int) and total > 0:
            v.update({cnt["key"]: n, "total": total, "fraction": round(n / total, 3)})
    r["verdict"] = v
    (out / "result.json").write_text(json.dumps(r, indent=1, default=str))
    print("judged by the world: " + one_line(out, r))


def launch(a, out, prog_out, spec, skill, host_args, hi):
    """The episode: server.py for the robot (or the simulated rig), host.py with the program in its
    sandbox (skill: the directory bound read-only into it), then the record and the verdict."""
    sock_dir = Path(tempfile.mkdtemp(prefix="evo-r-"))
    sock = sock_dir / "real.sock"
    py = str(config.python("robot")) if a.backend == "robot" else VENV_PY
    t0 = time.time()
    srv = subprocess.Popen(
        [
            py,
            "-I",
            str(HERE / "server.py"),
            "--spec",
            str(out / "spec.json"),
            "--sock",
            str(sock),
            "--out",
            str(out),
        ],
        env=server_env(),
        cwd=str(config.ROOT),
        stdout=open(out / "server.log", "w"),
        stderr=subprocess.STDOUT,
    )
    proc, interrupted = None, False
    try:
        while not Path(str(sock) + ".ready").exists():
            if srv.poll() is not None:
                raise SystemExit(
                    "the episode server exited "
                    f"({srv.returncode}):\n{(out / 'server.log').read_text()[-2000:]}"
                )
            if time.time() - t0 > 180:
                raise SystemExit("the episode server did not start in 180 s")
            time.sleep(0.1)
        cmd = sandbox.program_cmd(
            [
                VENV_PY,
                "-I",
                "-m",
                "evo.sim2real.real.host",
                "--sock",
                str(sock),
                "--out",
                str(prog_out),
            ]
            + host_args,
            skill,
            prog_out,
            sock_dir,
        )
        print(f"{a.mode} run on the {a.backend}: {out}", flush=True)
        proc = subprocess.Popen(
            cmd,
            cwd=str(prog_out),
            stdout=open(prog_out / "host.log", "w"),
            stderr=subprocess.STDOUT,
        )
        try:
            proc.wait(timeout=a.wall_limit)
        except subprocess.TimeoutExpired:
            print("wall limit: the program is stopped", flush=True)
            proc.kill()
            proc.wait()
        except KeyboardInterrupt:
            interrupted = True
            print(
                "\nCtrl-C: the program is stopped (no more trajectories are sent; the arm holds "
                "where it is)",
                flush=True,
            )
            proc.kill()
            proc.wait()
        try:
            srv.wait(timeout=60)
        except subprocess.TimeoutExpired:
            if not (out / "server.json").exists():
                protocol.send_done(
                    sock,
                    "interrupted by the operator"
                    if interrupted
                    else f"program ended without reporting (exit {proc.returncode})",
                )
            try:
                srv.wait(timeout=180)
            except subprocess.TimeoutExpired:
                srv.kill()
                srv.wait()
    finally:
        for p in (proc, srv):
            if p is not None and p.poll() is None:
                p.kill()
        shutil.rmtree(sock_dir, ignore_errors=True)
    S = (
        json.loads((out / "server.json").read_text())
        if (out / "server.json").exists()
        else dict(error="no server record", server_log=(out / "server.log").read_text()[-2000:])
    )
    res = dict(S, spec=spec, interrupted=interrupted, wall_total_s=round(time.time() - t0, 1))
    res["verdict"] = verdict(a, S, interrupted, hi)
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    print(one_line(out, res))
    return out


def verdict(a, S, interrupted, hi):
    if a.backend == "sim":
        if a.mode == "dry":
            j = S.get("judge") or {}
            return dict(
                by="none (dry run: no motion; the sim's judge on the untouched scene: "
                f"{j.get('category')})",
                success=None,
            )
        return dict(by="pending: the world's own check", success=None)
    if a.mode == "dry":
        return dict(by="none (dry run: no motion)", success=None)
    if hi.get("fake"):
        return dict(by="none (the arm server's fake arm: no physical outcome)", success=None)
    if a.verdict:
        return dict(by="operator (--verdict)", success=a.verdict == "success", note=a.note)
    if not sys.stdin.isatty():
        return dict(
            by="pending (no terminal: python -m evo.sim2real.real.run verdict <dir> ...)",
            success=None,
        )

    def yn(q):
        while True:
            s = input(f"   {q} [y/n] ").strip().lower()
            if s in ("y", "yes", "n", "no"):
                return s.startswith("y")

    def count(q):
        while True:
            s = input(f"   {q} ").strip()
            if s.isdigit():
                return int(s)

    print("Verdict (the operator):")
    held = yn(a.held_question)
    counted = {}
    if a.count:  # (a sweep: the fraction of the small objects in the target)
        total = count(f"how many of {a.count['what']} were on the table?")
        n = min(count(f"how many of {a.count['what']} {a.count['ended']}?"), total)
        counted = {
            a.count["key"]: n,
            "total": total,
            "fraction": round(n / total, 3) if total else None,
        }
    knocked = yn("did anything fall off the table or get knocked over?")
    stopped = yn("did you intervene (E-stop, refused a trajectory, by hand)?")
    note = input("   a note (Enter for none): ").strip()
    return dict(
        by="operator",
        success=bool(held and not knocked and not stopped and not interrupted),
        held=held,
        knocked_off=knocked,
        intervened=stopped or interrupted,
        note=note,
        **counted,
    )


def one_line(out, r):
    v = r.get("verdict") or {}
    tr = r.get("trajectories") or {}
    part = (
        f" ({v['inside']}/{v['total']} in the target)"
        if v.get("inside") is not None and v.get("total")
        else ""
    )
    if v.get("success") is None:
        outcome = "-"
    else:
        outcome = "SUCCESS" if v["success"] else "fail"
    return (
        f"{Path(out).name}: {v.get('category') or outcome}{part}"
        f" | robot {r.get('robot_time_s')} s | trajectories planned {tr.get('planned')} sent "
        f"{tr.get('sent')} refused {tr.get('refused')}"
        f" | program: {str(r.get('program_result') or r.get('program_error'))[:120]}"
    )


# -------------------------------------------------------------------------- check, verdict, summary
CHECK = r"""
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
out, phrase = Path(sys.argv[2]), sys.argv[3]
import numpy as np, cv2
from evo.sim2real.real.server import RealEpisode
cfg = dict(mode="dry", backend="robot", robot_time_limit_s=1, max_trajectories=0, record=False,
           task=dict(kind="check", instruction=""))
ep = RealEpisode(cfg, out)
shown = ("q", "width", "f_ext", "mode", "errors")
rep = dict(arm=ep.be.hello_info, state={k: v for k, v in ep.be.state().items() if k in shown})
from evo import segmentation
for cam in ("d415", "L_wrist"):
    rgb, depth, K = ep.be.frame(cam)
    cv2.imwrite(str(out / f"{cam}_rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    rep[cam] = dict(K=K, depth_valid=round(float(np.isfinite(depth).mean()), 3))
    if phrase:
        res = segmentation.segment(rgb, phrase)
        im = rgb.copy()
        for mk, s in res[:3]:
            cnts, _ = cv2.findContours(
                mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(im, cnts, -1, (0, 255, 0), 2)
        cv2.imwrite(str(out / f"{cam}_sam3.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
        rep[cam]["sam3"] = [round(s, 3) for _, s in res]
ep.be.finish(dict(result="check"), out)
json.dump(rep, open(out / "check.json", "w"), indent=1, default=str)
print(json.dumps(rep, default=str)[:3000])
import os; sys.stdout.flush(); os._exit(0)
"""


def check(a):
    """No motion: the arm server's hello and the arm's state, a frame from each camera, SAM3 on
    them."""
    if a.object and not services.alive("sam3_text"):
        raise SystemExit(
            "SAM3 is not answering: python -m evo.services start sam3_text (or --object '' to "
            "skip it)"
        )
    out = RESULTS / f"check_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    r = subprocess.run(
        [
            str(config.python("robot")),
            "-I",
            "-c",
            CHECK,
            str(config.ROOT),
            str(out),
            a.object or "",
        ],
        env=server_env(),
        cwd=str(config.ROOT),
        capture_output=True,
        text=True,
        timeout=300,
    )
    print(r.stdout[-3000:] or r.stderr[-3000:])
    if r.returncode != 0 or not (out / "check.json").exists():
        raise SystemExit(f"CHECK FAILED (exit {r.returncode}); partial output in {out}")
    print(f"check written to {out}")


def set_verdict(a):
    """The operator's verdict on a live robot episode, after the run (or to correct it)."""
    d = Path(a.dir)
    r = json.loads((d / "result.json").read_text())
    r["verdict"] = dict(
        by="operator (run.py verdict)",
        success=a.result == "success",
        knocked_off=a.knocked_off,
        intervened=a.intervened,
        note=a.note,
        at=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    if (a.inside is None) != (a.total is None):
        raise SystemExit("--inside and --total come together")
    if a.inside is not None:  # (a sweep: the small objects, counted)
        if not 0 <= a.inside <= a.total or a.total == 0:
            raise SystemExit("--inside N --total M: 0 <= N <= M, M > 0")
        r["verdict"].update(inside=a.inside, total=a.total, fraction=round(a.inside / a.total, 3))
    (d / "result.json").write_text(json.dumps(r, indent=1, default=str))
    print(one_line(d, r))


def summary(a):
    dirs = (
        [Path(d) for d in a.dirs]
        if a.dirs
        else sorted(p for p in RESULTS.iterdir() if (p / "result.json").exists())
    )
    L = [
        "| episode | mode | backend | task | verdict | robot s | trajectories planned / sent |",
        "|---|---|---|---|---|---|---|",
    ]
    for d in dirs:
        r = json.loads((d / "result.json").read_text())
        v, tr = r.get("verdict") or {}, r.get("trajectories") or {}
        vv = v.get("category") or (
            "success" if v.get("success") else ("-" if v.get("success") is None else "fail")
        )
        vv += (
            f" ({v['inside']}/{v['total']} in the target)"
            if v.get("inside") is not None and v.get("total")
            else ""
        )
        L.append(
            f"| {d.name} | {r.get('mode')} | {r.get('backend')} | "
            f"{(r.get('spec') or {}).get('program_task')} | {vv} | "
            f"{r.get('robot_time_s')} | {tr.get('planned')} / {tr.get('sent')} |"
        )
    print("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m evo.sim2real.real.run",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("check")
    s.add_argument(
        "--object", default="", help="SAM3's phrase for the object, drawn on both frames"
    )
    s = sub.add_parser("program")
    s.add_argument("--program", required=True, help="a session's program.py (run(robot, task))")
    s.add_argument(
        "--task",
        required=True,
        choices=("insertion", "sweeping"),
        help="experiments/sim2real/<task>/real.yaml",
    )
    s.add_argument(
        "--instruction", help="another task text given to the program, or a file with it"
    )
    s.add_argument(
        "--sponge",
        help="sweeping on the robot: the sponge's colour, for the task's text ('yellow')",
    )
    s.add_argument(
        "--scrub",
        help="sweeping: the colour of the sponge's scrubbing side, if it has one ('green')",
    )
    s.add_argument(
        "--sponge-on",
        choices=("small", "tall"),
        help="sweeping: the sponge lies on a block (small: under 40 mm)",
    )
    s.add_argument(
        "--pieces",
        help="sweeping: the small objects' name, as the text says it ('lentils', 'beans')",
    )
    s.add_argument(
        "--target",
        help="sweeping: the marker, 'COLOUR paper' (a sheet) or 'COLOUR tape' (an outline): 'white "
        "paper'",
    )
    s.add_argument(
        "--world",
        help="--backend sim: a session's world file (its scene, text, robot and check); default: "
        "the task world "
        "beside the program (worlds/wNN.py of its result.json)",
    )
    s.add_argument("--mode", default="dry", choices=("dry", "live"))
    s.add_argument(
        "--backend",
        default="robot",
        choices=("robot", "sim"),
        help="sim: the simulated rig in a session's world (a rehearsal)",
    )
    s.add_argument("--tag")
    s.add_argument(
        "--time-limit",
        type=float,
        default=None,
        help="the rig's robot seconds (default: real.yaml rig.time x the program's limit; the "
        "program's own limit stays its own)",
    )
    s.add_argument(
        "--no-settle",
        action="store_true",
        help="the arm server's settle after the unguarded ways down only (default: after every "
        "move that is not a contact)",
    )
    s.add_argument(
        "--robot-clock",
        action="store_true",
        help="robot.time_s() = the rig's clock (default: the stop_on_contact moves counted at "
        "the simulation's 40 mm/s)",
    )
    s.add_argument(
        "--max-trajectories",
        type=int,
        default=None,
        help="default 40 dry, real.yaml rig.trajectories live",
    )
    s.add_argument(
        "--speed", type=float, default=None, help="RealSim time scale (default rig.json's: 0.5)"
    )
    s.add_argument(
        "--guard-speed",
        type=float,
        default=0.005,
        help="m/s of the stop_on_contact moves (0.005: validated on the arm)",
    )
    s.add_argument(
        "--guard-speed-high",
        type=float,
        default=None,
        help="m/s of the part of a stop_on_contact move above 150 mm "
        "(default: --guard-speed), guarded all the same",
    )
    s.add_argument(
        "--guard-dz",
        type=float,
        default=None,
        help="m the hand is held up at a contact (default rig.json's 0.002; the arm "
        "server allows 0.001-0.01)",
    )
    s.add_argument(
        "--confirm-contact",
        action="store_true",
        help="a move until contact that the arm stops WITHOUT force is not reported as a "
        "contact: it goes on from where it stopped (robot.py CONFIRM)",
    )
    s.add_argument(
        "--free-push",
        action="store_true",
        help="send a push down after a contact as a plain 40 mm/s move (default: a 5 mm/s "
        "guarded one: 15 N / 10 mm)",
    )
    s.add_argument(
        "--raw-force",
        action="store_true",
        help="state()'s force as the arm reports it (default: minus its reading at the start)",
    )
    s.add_argument(
        "--max-stops",
        type=int,
        default=3,
        help="safety stops of the arm server before the episode ends",
    )
    s.add_argument("--wall-limit", type=float, default=3600.0)
    s.add_argument("--no-record", action="store_true")
    s.add_argument("--depth-fps", type=float, default=0.0)
    s.add_argument(
        "--port", type=int, default=None, help="the arm server's port (default rig.json's)"
    )
    s.add_argument(
        "--verdict",
        choices=("success", "fail"),
        help="live robot: the operator's verdict without the questions",
    )
    s.add_argument("--note", default="")
    s.add_argument("--out-root", help="where the run's directory goes (default runs/real)")
    s.add_argument("--seed", type=int, default=2001, help="sim: the scene's seed")
    s.add_argument(
        "--sensors",
        default="d415",
        choices=("d415", "ideal"),
        help="sim: the cameras' depth and calibration errors, or none",
    )
    s.add_argument(
        "--sim-force-abort",
        type=float,
        default=None,
        help="sim: the force (N) at which the simulated arm server stops a "
        "trajectory, in place of rig.json's 35 N (not the rig's behaviour)",
    )
    s.add_argument(
        "--sim-grip-force",
        help="sim: the force the simulated gripper closes with: N, 'rig' (rig.json's 30 N, the "
        "default) or "
        "'sim' (the simulation's 70 N)",
    )
    s = sub.add_parser("verdict")
    s.add_argument("dir")
    s.add_argument("result", choices=("success", "fail"))
    s.add_argument("--knocked-off", action="store_true")
    s.add_argument("--intervened", action="store_true")
    s.add_argument(
        "--inside",
        type=int,
        help="a sweep: how many of the small objects ended inside the target area",
    )
    s.add_argument("--total", type=int, help="a sweep: how many small objects there were")
    s.add_argument("--note", default="")
    s = sub.add_parser("summary")
    s.add_argument("dirs", nargs="*")
    a = ap.parse_args(argv)
    RESULTS.mkdir(parents=True, exist_ok=True)
    {"check": check, "program": run_program, "verdict": set_verdict, "summary": summary}[a.cmd](a)


if __name__ == "__main__":
    main()
