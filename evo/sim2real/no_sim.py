"""The no-simulator baseline: the program written WITHOUT a simulator from one look at the real
scene, run on the robot, and rewritten after its recorded episodes. The writer is an isolated
headless Claude Code session with file tools only (no shell, no practice command): it cannot run or
test anything. A failed program's episodes are given as they were recorded (its output with the
trace of commands, frames of the two videos, the images it showed, its looks with their depth) with
a new look at the scene set out again, and the writer writes the whole program again. Nothing
describes how the rig behaves (no rig text).

    python -m evo.sim2real.no_sim --tag NAME --task insertion|sweeping [--mode live] [--rewrites 2]
        [--writer claude|file:DIR]      claude (default): a Claude Code session per attempt
                                        (configs/local.yaml credential); file:DIR: the programs
                                        DIR/a0.py, a1.py, ... (tests: no model)
        [--model M] [--effort xhigh] [--max-usd 5 | --budget-usd X] [--max-minutes 40]
        [--text TEXT|FILE]              the task as the writer is told it (default: the text the
                                        program is given)
        [--episodes RUN ...]            start with a rewrite after these failed runs of one program
                                        (all at once)
        [--continue RECORD]             go on from a record whose last attempt failed
        [--backend sim --seed N]        a rehearsal (with --mode live): the simulated rig stands in
                                        for the robot, a world's check for the operator
        [-- ...]                        what follows "--" goes to every `evo.sim2real.real.run
                                        program` (--confirm-contact, --world F, ...)

Per attempt k, in runs/no_sim/<time>_<tag>/a<k>/: prompt.md (all the text the writer got), given/
(every image and file it got), program.py, write.json (how the writing went, its cost), run.txt (the
run's directory), claude/ (the CLI's stream); summary.json: the attempts, their verdicts and times.
The default mode is dry: one look, one program, nothing sent to the arm. The loop needs --mode live:
on the robot, the operator's LIVE and verdict at the terminal; with --backend sim, the world's
check.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from evo import claude_code, config

from .session import prompt

HERE = Path(__file__).resolve().parent
RUN = [sys.executable, "-I", "-m", "evo.sim2real.real.run", "program"]
LOOKS = 12  # the program's looks given with their depth (evenly, if it made more)
VIDEO_FRAMES = 8  # per camera, evenly over the episode, the last one included
OUTPUT_LINES = (150, 350)  # a long output: its first and its last lines

FIRST = """

Write the program for this task. It is written for the scene as it is now, shown below, and run on it once; the
objects may have been nudged since the look, so the program finds them with the cameras itself.

{how}

The look of the scene as it is now (the arm at its start pose; the scene camera's and the wrist camera's colour images):
{state}
{images}"""  # noqa: E501

AGAIN = """

Your program was run on {robot} and {judge} judged the episode: {verdict}.
{earlier}What that episode recorded:
- the program as it ran: {program}
- its output: what it printed and, on lines starting with "#", every robot command with its result and the arm's
  MEASURED tool position after it: {output}
- frames of the episode's video, evenly over the episode (t: seconds since its start): {video}
- the images the program handed over with robot.show: {shown}
- the images the program got from its looks, in order (t: seconds on the program's clock), each with its depth:
  NAME.png the colour image, NAME_depth.png the depth as a picture (near red, far blue, the scale on top; black = NO
  depth), NAME_nodepth.png the colour image with the pixels that had no depth in magenta, NAME_depth.txt the depth as
  numbers (mm along the camera's axis, 0 = no depth, on a grid over the image, with the camera's intrinsics): {looks}

The scene has been set out again. Write the WHOLE program again for the scene as it is now, shown below; it is run on
it once; the objects may have been nudged since the look.

{how}

The look of the scene as it is now (the arm at its start pose; the scene camera's and the wrist camera's colour images):
{state}
{images}"""  # noqa: E501

AGAIN_MANY = """

Your program was run on {robot}, the scene set out anew before each run. Here are {n} of its episodes, each judged by
{judge}: {verdicts}.
{earlier}What the episodes recorded, each in its own folder, in the order they were run:
- the program as it ran (the same in all {n} episodes): {program}
- in each episode's folder:
  output.txt: what the program printed and, on lines starting with "#", every robot command with its result and the
  arm's MEASURED tool position after it;
  video_<camera>_<t>s.png: frames of the episode's video, evenly over the episode (t: seconds since its start);
  shown_*.png: the images the program handed over with robot.show;
  look_NN_<camera>.png: the images the program got from its looks, in order, each with its depth: NAME_depth.png the
  depth as a picture (near red, far blue, the scale on top; black = NO depth), NAME_nodepth.png the colour image with
  the pixels that had no depth in magenta, NAME_depth.txt the depth as numbers (mm along the camera's axis, 0 = no
  depth, on a grid over the image, with the camera's intrinsics).
{episodes}

The scene has been set out again. Write the WHOLE program again for the scene as it is now, shown below; it is run on
it once; the objects may have been nudged since the look.

{how}

The look of the scene as it is now (the arm at its start pose; the scene camera's and the wrist camera's colour images):
{state}
{images}"""  # noqa: E501

PROTOCOL = """
The program is run exactly as you write it, on {robot}. You cannot test it: there is nothing you can run and nothing
to try it in. If {judge} judges the episode a failure, you are shown what it recorded and write the program again:
{left}. Write it so that it finds things with the cameras, checks what it measured, and recovers where it can.
"""  # noqa: E501

# (the simulation standing in is not called real)
WHO = {"robot": ("the real robot", "the operator"), "sim": ("the robot", "the task's judge")}
HOW = (
    "Write the program to the file program.py in your working directory (the whole program: a "
    "Python file that defines "
    "run(robot, task)). The images and files named here are in that directory: read them with "
    "your file tools."
)


def sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, cwd=config.ROOT)


def look(a, k, rest):
    """A DRY run of real/look_program.py: the rig's cameras from where the arm stands -> (its
    directory, the arm's state line, the task's text as the runner gives it to a program)."""
    cmd = RUN + [
        "--program",
        str(HERE / "real" / "look_program.py"),
        "--tag",
        f"{a.tag}_look{k}",
        "--backend",
        a.backend,
        "--task",
        a.task,
    ]
    cmd += (["--seed", str(a.seed)] if a.backend == "sim" else []) + [
        x for x in rest if x != "--confirm-contact"
    ]
    r = sh(cmd)
    m = re.search(r"run on the \w+: (\S+)", r.stdout)
    if r.returncode != 0 or not m:
        raise SystemExit("the look failed:\n" + r.stdout[-2000:] + r.stderr[-2000:])
    d = Path(m.group(1))
    out = (d / "program" / "output.txt").read_text(errors="replace")
    st = next((x for x in out.splitlines() if x.startswith("STATE ")), None)
    task = next((x[8:].strip() for x in out.splitlines() if x.startswith("# task: ")), None)
    if st is None or not list((d / "frames").glob("*_rgb.png")):
        raise SystemExit(f"the look gave no frames or no state: {d}")
    return d, st[6:], task


def give_look(look_dir, given):
    """The look's colour images -> given/look_<camera>.png -> [(camera, path)]."""
    out = []
    for f in sorted((look_dir / "frames").glob("*_rgb.png")):
        cam = "scene" if "d415" in f.name else "left_wrist"
        p = given / f"look_{cam}.png"
        shutil.copyfile(f, p)
        out.append((cam, p))
    return out


def _depth_picture(dep):
    """A look's depth as a picture: near red, far blue between the 2nd and 98th percentile of what
    has depth (the scale on top, in mm); no depth = black."""
    import cv2
    import numpy as np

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


def _depth_numbers(dep, K):
    """A look's depth as text: the statistics and a grid of values over the whole image."""
    import numpy as np

    H, W = dep.shape
    ok = dep[dep > 0]
    us = sorted({int(round(x)) for x in np.linspace(0, W - 1, 24)})
    vs = sorted({int(round(x)) for x in np.linspace(0, H - 1, 18)})
    head = (
        f"depth in mm along the camera's axis (0 = no depth); the image is {W} x {H}"
        + (f", fx {K[2]:.1f}, fy {K[3]:.1f}, cx {K[4]:.1f}, cy {K[5]:.1f}" if len(K) == 6 else "")
        + ".\n"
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


def give_looks(run, g):
    """The program's looks of a run -> files under g (NAME.png, NAME_depth.png, NAME_nodepth.png,
    NAME_depth.txt for NAME = look_NN_<camera>) -> [(label, path)]."""
    import cv2
    import numpy as np

    fr = sorted((run / "frames").glob("*_rgb.png"))
    pick = (
        sorted({int(round(x)) for x in np.linspace(0, len(fr) - 1, min(LOOKS, len(fr)))})
        if fr
        else []
    )
    out = []
    for i in pick:
        f = fr[i]
        stem = f.name[: -len("_rgb.png")]
        cam = "scene" if "d415" in stem else "left_wrist"
        meta = (
            json.loads((f.parent / f"{stem}.json").read_text())
            if (f.parent / f"{stem}.json").exists()
            else {}
        )
        name = f"look_{i:02d}_{cam}"
        rgb = cv2.imread(str(f))
        cv2.imwrite(str(g / f"{name}.png"), rgb)
        dp = f.parent / f"{stem}_depth.png"
        dep = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED) if dp.exists() else None
        if dep is not None and dep.ndim == 2:
            nod = rgb.copy()
            nod[dep == 0] = (0.35 * nod[dep == 0] + 0.65 * np.array([255, 0, 255])).astype(np.uint8)
            cv2.imwrite(str(g / f"{name}_depth.png"), _depth_picture(dep))
            cv2.imwrite(str(g / f"{name}_nodepth.png"), nod)
            (g / f"{name}_depth.txt").write_text(_depth_numbers(dep, meta.get("K") or []))
        out.append(
            (
                f"{cam} camera, t {meta['t']:.1f} s"
                if meta.get("t") is not None
                else f"{cam} camera",
                g / f"{name}.png",
            )
        )
    return out


def _frames(video, g, prefix, label):
    """VIDEO_FRAMES frames of a video, evenly over it -> files g/<prefix>_<t>s.png -> [(label,
    path)]."""
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video))
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 15.0
    out = []
    for i in sorted({int(round(x)) for x in np.linspace(0, max(n - 1, 0), VIDEO_FRAMES)}):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, im = cap.read()
        if ok:
            p = g / f"{prefix}_{i / fps:05.1f}s.png"
            cv2.imwrite(str(p), im)
            out.append((f"{label}, t {i / fps:.1f} s", p))
    cap.release()
    return out


def give_failure(run, given, k, sub=None):
    """What a failed episode recorded -> files under given/attempt<k>/ (or given/<sub>/) ->
    dict(program, output, video [(label, path)], shown [(label, path)], looks, verdict)."""
    import numpy as np

    g = given / (sub or f"attempt{k}")
    g.mkdir(parents=True, exist_ok=True)
    res = json.loads((run / "result.json").read_text())
    v = res.get("verdict") or {}
    words = (
        "FAILED"
        + ("; the operator intervened" if v.get("intervened") or res.get("interrupted") else "")
        + ("; something was knocked off or over" if v.get("knocked_off") else "")
        + (f'; the operator\'s note: "{v["note"]}"' if v.get("note") else "")
    )
    shutil.copyfile(run / "skill" / "program.py", g / "program.py")
    lines = [
        x
        for x in (run / "program" / "output.txt").read_text(errors="replace").splitlines()
        if not x.startswith(("# the world's success()", "WORLD ", "# judged"))
    ]
    if len(lines) > sum(OUTPUT_LINES):
        lines = (
            lines[: OUTPUT_LINES[0]]
            + [f"[... {len(lines) - sum(OUTPUT_LINES)} lines left out ...]"]
            + lines[-OUTPUT_LINES[1] :]
        )
    (g / "output.txt").write_text("\n".join(lines) + "\n")
    video = []
    for cam in ("scene", "wrist"):
        if (run / "video" / f"{cam}.mp4").exists():
            video += _frames(run / "video" / f"{cam}.mp4", g, f"video_{cam}", f"{cam} camera")
    # (the simulated rig standing in: its overview camera)
    if not video and (run / "sim" / "video.mp4").exists():
        video = _frames(run / "sim" / "video.mp4", g, "video_overview", "an overview camera")
    if not video:  # (no video at all: the program's own looks stand in)
        fr = sorted((run / "frames").glob("*_rgb.png"))
        for i in (
            sorted({int(round(x)) for x in np.linspace(0, max(len(fr) - 1, 0), VIDEO_FRAMES)})
            if fr
            else []
        ):
            p = g / f"look_{i:02d}_{'scene' if 'd415' in fr[i].name else 'wrist'}.png"
            shutil.copyfile(fr[i], p)
            video.append((f"the program's look {i}", p))
    shown = []
    for f in (
        sorted((run / "program" / "shown").glob("*.png"))[:8]
        if (run / "program" / "shown").exists()
        else []
    ):
        p = g / f"shown_{f.name}"
        shutil.copyfile(f, p)
        shown.append((f.stem, p))
    return dict(
        program=g / "program.py",
        output=g / "output.txt",
        video=video,
        shown=shown,
        verdict=words,
        looks=give_looks(run, g),
    )


def message(a, k, task, state, looks, fails, given):
    """The writer's message for attempt k: files are named by their path in `given` (the writer
    reads them)."""

    def name(p):
        return str(Path(p).relative_to(given))

    st = (
        f"The arm's state: tool point, approach direction, closing direction, opening (mm): {state}"
    )
    imgs = "\n".join(f"{cam}: {name(p)}" for cam, p in looks)
    robot, judge = WHO[a.backend]
    if k == 0:
        return task + FIRST.format(how=HOW, state=st, images=imgs)
    earlier = ""
    if len(fails) > 1:
        earlier = (
            "Before that, your earlier program had failed too: "
            + "; ".join(
                (
                    f"attempt {i + 1}: {len(f['episodes'])} of its episodes given, every one "
                    "FAILED (its program and those episodes: "
                    f"{name(f['episodes'][0]['program'])}, "
                    f"{name(f['episodes'][0]['output'].parent.parent)}/episode1/ to "
                    f"episode{len(f['episodes'])}/)"
                )
                if f.get("episodes")
                else f"attempt {i + 1}: {f['verdict']} (its program and output: "
                f"{name(f['program'])}, {name(f['output'])})"
                for i, f in enumerate(fails[:-1])
            )
            + ".\n"
        )
    if fails[-1].get("episodes"):  # (one program run several times: all its episodes at once)
        eps = fails[-1]["episodes"]
        lines = [
            f"Episode {j + 1} ({e['verdict']}), {name(e['output'].parent)}/:\n"
            f"  output: {name(e['output'])}\n"
            f"  video frames: "
            + (", ".join(f"{name(p)} ({lab})" for lab, p in e["video"]) or "none recorded")
            + "\n"
            "  shown: " + (", ".join(name(p) for _, p in e["shown"]) or "none") + "\n"
            "  looks: "
            + (
                ", ".join(f"{name(p)} ({lab})" for lab, p in e.get("looks") or [])
                or "none recorded"
            )
            for j, e in enumerate(eps)
        ]
        return task + AGAIN_MANY.format(
            n=len(eps),
            robot=robot,
            judge=judge,
            earlier=earlier,
            program=name(eps[0]["program"]),
            verdicts="; ".join(f"episode {j + 1}: {e['verdict']}" for j, e in enumerate(eps)),
            episodes="\n".join(lines),
            how=HOW,
            state=st,
            images=imgs,
        )
    last = fails[-1]
    return task + AGAIN.format(
        robot=robot,
        judge=judge,
        verdict=last["verdict"],
        earlier=earlier,
        program=name(last["program"]),
        output=name(last["output"]),
        video=", ".join(f"{name(p)} ({lab})" for lab, p in last["video"]) or "none recorded",
        shown=", ".join(name(p) for _, p in last["shown"]) or "none",
        looks=", ".join(f"{name(p)} ({lab})" for lab, p in last.get("looks") or [])
        or "none recorded",
        how=HOW,
        state=st,
        images=imgs,
    )


def instructions(a, left):
    """The writer's system text: the robot's interface (the session brief's, without its simulator),
    the program's rules, the protocol."""
    from .sim.practice import RULES

    brief = prompt("brief.md", segment=prompt("segment.md"), episode_s="600 s")
    interface = brief[: brief.index("\nYou develop this skill in a session with a simulator")]
    words = {0: "this was the last time", 1: "one more time at most"}.get(
        left, f"at most {left} more times"
    )
    robot, judge = WHO[a.backend]
    return (
        interface
        + "\n"
        + RULES
        + "\n"
        + PROTOCOL.format(
            robot=robot,
            judge=judge,
            left=words if left else "this is the last time: it is not rewritten after this run",
        )
    )


# ---- the writers
def write_file(a, k, d, instr, text):
    src = Path(a.writer.split(":", 1)[1]) / f"a{k}.py"
    return src.read_text(), dict(writer="file", source=str(src), usd=0.0)


def parse_stream(path):
    """The CLI's stream-json -> its init, cost, usage and turns."""
    init, results = None, []
    for line in open(path):
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("type") == "system" and e.get("subtype") == "init":
            init = dict(
                model=e.get("model"),
                tools=e.get("tools"),
                mcp_servers=e.get("mcp_servers"),
                version=e.get("claude_code_version"),
            )
        elif e.get("type") == "result":
            results.append(e)
    usage = {}
    for r in results:  # (each result's usage is its own; the cost is cumulative)
        for key, v in (r.get("usage") or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                usage[key] = usage.get(key, 0) + v
    return dict(
        init=init,
        cost_usd=(results[-1] if results else {}).get("total_cost_usd"),
        usage=usage or None,
        turns=sum(int(r.get("num_turns") or 0) for r in results) if results else None,
    )


def write_claude(a, k, d, instr, text):
    """One isolated headless Claude Code session: file tools in a workspace of its own (the given
    files and nothing else), no shell, no web, no MCP, no memory, no settings; the credential of
    configs/local.yaml (claude_code.claude_cli)."""
    root = config.workspaces() / f"no_sim_{a.tag}_{time.strftime('%H%M%S')}" / f"a{k}"
    ws = root / "workspace"
    claude_code.check_workspace(ws)
    shutil.copytree(d / "given", ws)
    for n in ("home", "config"):
        (root / n).mkdir(parents=True)
    cli, credential = claude_code.claude_cli()
    env = claude_code.environment(root / "home", root / "config", **credential)
    cmd = claude_code.command(
        cli,
        text,
        instr,
        model=a.model,
        effort=a.effort,
        budget_usd=a.max_usd,
        persistent=False,
    )
    (d / "claude").mkdir(exist_ok=True)
    t0 = time.time()
    with (
        open(d / "claude" / "claude.jsonl", "w") as out,
        open(d / "claude" / "claude.stderr", "w") as err,
    ):
        p = subprocess.Popen(
            cmd, cwd=str(ws), env=env, stdout=out, stderr=err, stdin=subprocess.DEVNULL
        )
        try:
            p.wait(timeout=a.max_minutes * 60)
        except subprocess.TimeoutExpired:
            p.terminate()
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
    res = parse_stream(d / "claude" / "claude.jsonl")
    f = ws / "program.py"
    code = f.read_text() if f.is_file() else None
    extra = sorted(
        str(x.relative_to(ws))
        for x in ws.rglob("*")
        if x.is_file() and not (d / "given" / x.relative_to(ws)).exists()
    )
    return code, dict(
        writer="claude",
        why="" if code else "the session wrote no program.py",
        usd=res.get("cost_usd"),
        turns=res.get("turns"),
        model=(res.get("init") or {}).get("model"),
        cli_version=(res.get("init") or {}).get("version"),
        tools=(res.get("init") or {}).get("tools"),
        mcp_servers=(res.get("init") or {}).get("mcp_servers"),
        usage=res.get("usage"),
        wall_s=round(time.time() - t0, 1),
        exit=p.returncode,
        workspace=str(ws),
        files_written=extra,
    )


def write(a, k, out, task, state, look_dir, fails):
    """Attempt k's program -> its directory (SystemExit if there is none that may run)."""
    from evo.program_check import check_program

    d = out / f"a{k}"
    given = d / "given"
    given.mkdir(parents=True)
    looks = give_look(look_dir, given)
    for i, f in enumerate(fails):  # (every earlier attempt's files are given again)
        if f.get("runs"):  # (--episodes: that attempt's program was run several times)
            f["episodes"] = [
                give_failure(Path(r), given, i + 1, sub=f"attempt{i + 1}/episode{j + 1}")
                for j, r in enumerate(f["runs"])
            ]
            continue
        fails[i] = give_failure(Path(f["run"]), given, i + 1) | dict(run=f["run"])
    instr = instructions(a, a.rewrites - k)
    text = message(a, k, task, state, looks, fails, given)
    (d / "prompt.md").write_text(
        "# Instructions\n\n"
        + instr
        + "\n# Message\n\n"
        + text
        + "\n\n# Given\n\n"
        + "\n".join(str(p.relative_to(given)) for p in sorted(given.rglob("*")) if p.is_file())
        + "\n"
    )
    kind = a.writer.split(":")[0]
    print(
        f"   writing attempt {k + 1} with {kind}"
        + (f" ({a.model}, {a.effort}, at most ${a.max_usd:g})" if kind == "claude" else "")
        + " ...",
        flush=True,
    )
    code, info = (write_file if kind == "file" else write_claude)(a, k, d, instr, text)
    bad = check_program(code) if code else []
    try:
        compile(code or "", "program.py", "exec")
        if code and "def run(" not in code:
            bad = bad + ["the program does not define run(robot, task)"]
    except SyntaxError as e:
        bad = bad + [f"the program does not parse: {e}"]
    info = dict(
        info,
        ok=bool(code) and not bad,
        why=info.get("why") or "; ".join(bad),
        attempt=k + 1,
        look=str(look_dir),
        program_lines=len((code or "").splitlines()),
    )
    (d / "write.json").write_text(json.dumps(info, indent=1, default=str) + "\n")
    if code:
        (d / "program.py").write_text(code)
    print(
        "   "
        + json.dumps({x: info[x] for x in ("ok", "why", "program_lines", "usd") if x in info}),
        flush=True,
    )
    if not info["ok"]:
        raise SystemExit(f"no program to run ({info['why']}): see {d}")
    return d, info


def run(a, k, d, rest):
    """The runner on attempt k's program, at the terminal -> (the run's directory, its verdict or
    None)."""
    tag = f"{a.tag}_a{k + 1}"
    root = (
        Path(rest[rest.index("--out-root") + 1]) if "--out-root" in rest else config.RUNS / "real"
    )
    before = set(root.glob(f"*_{tag}"))
    cmd = RUN + [
        "--program",
        str(d / "program.py"),
        "--tag",
        tag,
        "--mode",
        a.mode,
        "--backend",
        a.backend,
        "--task",
        a.task,
    ]
    cmd += (["--seed", str(a.seed)] if a.backend == "sim" else []) + rest
    print(f"   {a.mode} run: {' '.join(cmd)}", flush=True)
    subprocess.call(cmd, cwd=config.ROOT)
    new = sorted(set(root.glob(f"*_{tag}")) - before)
    if not new:
        return None, None
    (d / "run.txt").write_text(str(new[-1]) + "\n")
    f = new[-1] / "result.json"
    return new[-1], ((json.loads(f.read_text()).get("verdict") or None) if f.exists() else None)


def failed_runs(runs, program=None):
    """--episodes: runs of one program, every one judged failed -> (their directories, verdicts, the
    program's text)."""
    runs, verdicts, progs = [Path(r).resolve() for r in runs], [], set()
    for r in runs:
        v = json.loads((r / "result.json").read_text()).get("verdict") or {}
        if v.get("success") is not False:
            raise SystemExit(f"--episodes: {r} has no FAILED verdict")
        progs.add((r / "skill" / "program.py").read_text())
        verdicts.append(v)
    if len(progs) != 1 or (program is not None and progs != {program}):
        raise SystemExit(
            "--episodes: the runs did not all run the same program"
            + (" (the record's last)" if program is not None else "")
        )
    return runs, verdicts, progs.pop()


def arguments(argv):
    """The command line's options (without what follows "--")."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--tag")
    ap.add_argument(
        "--continue",
        dest="cont",
        metavar="RECORD",
        help="go on from a record (runs/no_sim/<time>_<tag>) whose last attempt "
        "failed: the next attempt is a rewrite after that failure. The other options as they were "
        "given the first time",
    )
    ap.add_argument(
        "--task",
        default="insertion",
        choices=("insertion", "sweeping"),
        help="the runner's task (its text, its verdict question, its limits)",
    )
    ap.add_argument(
        "--text",
        help="the task as the writer is told it, or a file with it (default: the text the program "
        "is given)",
    )
    ap.add_argument("--mode", default="dry", choices=("dry", "live"))
    ap.add_argument("--backend", default="robot", choices=("robot", "sim"))
    ap.add_argument("--seed", type=int, default=2001, help="--backend sim: the scene")
    ap.add_argument("--writer", default="claude", help="claude | file:DIR")
    ap.add_argument(
        "--rewrites",
        type=int,
        default=2,
        help="how often a failed program is rewritten (default 2: three runs in all)",
    )
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="xhigh")
    ap.add_argument("--max-usd", type=float, default=5.0, help="per attempt")
    ap.add_argument("--max-minutes", type=float, default=40.0, help="per attempt")
    ap.add_argument(
        "--budget-usd",
        type=float,
        help="the writer's budget over ALL attempts (then --max-usd is not used: an attempt may "
        "spend what is left)",
    )
    ap.add_argument(
        "--episodes",
        nargs="+",
        metavar="RUN",
        help="start with a REWRITE of the program these runs ran (all the same program, all "
        "judged failed), after all of them at once; with --continue: runs of the record's LAST "
        "program",
    )
    return ap.parse_args(argv)


def continued(a):
    """--continue: the record's summary (None without it), refused unless it is this tag, task and
    backend, its last attempt failed and a rewrite is left. The tag defaults to the record's."""
    old = json.loads((Path(a.cont) / "summary.json").read_text()) if a.cont else None
    if old:
        a.tag = a.tag or old["tag"]
        if a.tag != old["tag"] or a.task != old["task"] or a.backend != old["backend"]:
            raise SystemExit(
                f"--continue: that record is tag {old['tag']}, task {old['task']}, backend "
                f"{old['backend']}"
            )
        if not old["attempts"] or (
            not a.episodes
            and (old["attempts"][-1].get("verdict") or {}).get("success") is not False
        ):
            raise SystemExit(
                "--continue: the record's last attempt has no FAILED verdict: there is nothing to "
                "rewrite after"
            )
        if len(old["attempts"]) > a.rewrites:
            raise SystemExit(
                f"--continue: the record has {len(old['attempts'])} attempts already: no rewrite "
                f"is left (--rewrites {a.rewrites})"
            )
    return old


def taken_up(a, old):
    """A record gone on from -> (its directory, its attempts, the failures to give the writer, the
    dollars spent). With --episodes, the given runs stand for the last attempt's run."""
    out = Path(a.cont).resolve()
    attempts, spent = old["attempts"], float(old.get("spent_usd") or 0.0)
    fails = [dict(runs=r["runs"]) if r.get("runs") else dict(run=r["run"]) for r in attempts]
    if a.episodes:  # (the last program's runs, all failed)
        runs, verdicts, _ = failed_runs(
            a.episodes, (Path(attempts[-1]["dir"]) / "program.py").read_text()
        )
        attempts[-1] = dict(
            attempts[-1],
            runs=[str(r) for r in runs],
            verdicts=verdicts,
            runs_note="the episodes given (--episodes): this program's runs on the robot, all "
            "failed",
        )
        fails[-1] = dict(runs=[str(r) for r in runs])
    return out, attempts, fails, spent


def new_record(a):
    """A new record -> (its directory, the attempts, the failures to give the writer, the dollars
    spent). With --episodes, attempt 1 is the given runs of one program."""
    out = config.RUNS / "no_sim" / f"{time.strftime('%Y%m%d_%H%M%S')}_{a.tag}"
    out.mkdir(parents=True)
    attempts, fails, spent = [], [], 0.0
    if a.episodes:
        runs, verdicts, program = failed_runs(a.episodes)
        (out / "a0").mkdir()
        (out / "a0" / "program.py").write_text(program)
        attempts = [
            dict(
                attempt=1,
                dir=str(out / "a0"),
                runs=[str(r) for r in runs],
                verdicts=verdicts,
                robot_time_s=[
                    json.loads((r / "result.json").read_text()).get("robot_time_s") for r in runs
                ],
                note="the episodes given (--episodes): this program's runs on the robot, all "
                "failed; not written in this record",
            )
        ]
        fails = [dict(runs=[str(r) for r in runs])]
    return out, attempts, fails, spent


def task_text(a, task):
    """The task as the writer is told it: --text (or the file it names), else the text the program
    is given."""
    text = (
        Path(a.text).read_text().strip() if a.text and Path(a.text).is_file() else a.text
    ) or task
    if not text:
        raise SystemExit("the task's text is not known: --text")
    return text


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


TIMES_NOTE = (
    "wall-clock seconds. look_s: the look before writing; write_s: the agent writing the program "
    "(a rewrite includes studying the failure); run_s: the run on the robot from its start to the "
    "verdict (the operator's LIVE and verdict included); robot_time_s: the episode on the rig's "
    "clock; scene_reset_s: the operator setting the scene out again before an attempt; wall_s: "
    "everything, first look to last verdict"
)


def total(attempts, x):
    """The attempts' seconds of step x, together."""
    return round(sum((r.get("times") or {}).get(x) or 0.0 for r in attempts), 1)


def summary(a, limits, spent, times, attempts):
    """The record's summary.json."""
    return dict(
        tag=a.tag,
        task=a.task,
        writer=a.writer,
        model=a.model,
        effort=a.effort,
        mode=a.mode,
        backend=a.backend,
        rewrites_allowed=a.rewrites,
        budget_usd=a.budget_usd,
        **limits,
        spent_usd=round(spent, 4),
        times=times,
        attempts=attempts,
    )


def last_attempt(a, k, v):
    """Why no rewrite follows attempt k + 1, judged v (None: one does)."""
    if a.mode == "dry" and a.backend != "sim":
        return (
            "a dry run: nothing was sent to the arm, so there is no verdict and no rewrite "
            "(--mode live)"
        )
    if v is None or v.get("success") is None:
        return "the run has no verdict: the loop stops here"
    if v.get("success"):
        return f"SUCCESS at attempt {k + 1}"
    if k == a.rewrites:
        return f"FAILED after {k + 1} attempts: no rewrite is left"
    return None


def scene_reset():
    """The operator sets the scene out again -> (stop here?, the seconds it took)."""
    t0 = time.time()
    answer = input(
        "   FAILED. Set the scene out again for the next attempt, then press Enter (q + Enter: "
        "stop here) "
    )
    return answer.strip().lower() == "q", round(time.time() - t0, 1)


def main(argv=None):
    argv, rest = list(sys.argv[1:] if argv is None else argv), []
    command = list(argv)
    if "--" in argv:
        argv, rest = argv[: argv.index("--")], argv[argv.index("--") + 1 :]
    a = arguments(argv)
    if a.writer.split(":")[0] not in ("claude", "file") or not 0 <= a.rewrites <= 5:
        raise SystemExit("--writer claude | file:DIR; --rewrites 0..5")
    old = continued(a)
    if a.episodes and a.rewrites < 1:
        raise SystemExit("--episodes: --rewrites 1 at least")
    if not a.tag or not re.fullmatch(r"[A-Za-z0-9_.-]+", a.tag):
        raise SystemExit("--tag: letters, digits, _ . -")
    if a.writer == "claude":
        claude_code.check_version()
    # (kept in the record: each attempt's limits, and the command lines that made the record)
    limits = dict(
        max_usd_per_attempt=a.max_usd if a.budget_usd is None else None,
        max_minutes_per_attempt=a.max_minutes,
        commands=[*((old or {}).get("commands") or []), command],
    )
    t_start, started, reset_s, wall_before, pause_s = time.time(), now(), None, 0.0, None
    if old:  # (go on from a record: its attempts, their cost and times)
        out, attempts, fails, spent = taken_up(a, old)
        ot = old.get("times") or {}
        started, wall_before = ot.get("started") or started, float(ot.get("wall_s") or 0.0)
        if ot.get("ended"):
            pause_s = round(
                time.time() - time.mktime(time.strptime(ot["ended"], "%Y-%m-%dT%H:%M:%S")), 1
            )
        print(
            f"going on from {out}: {len(attempts)} failed attempt(s), ${spent:.2f} spent",
            flush=True,
        )
    else:
        out, attempts, fails, spent = new_record(a)
    for k in range(len(attempts), a.rewrites + 1):
        print(f"ATTEMPT {k + 1} of at most {a.rewrites + 1}", flush=True)
        # (wall clock of every step: the baseline's cost in time)
        T = dict(started=now(), scene_reset_s=reset_s)
        if pause_s is not None:  # (the record was left and taken up again: not in wall_s)
            T["pause_before_s"], pause_s = pause_s, None
        t0 = time.time()
        look_dir, state, task = look(a, k, rest)
        T["look_s"] = round(time.time() - t0, 1)
        text = task_text(a, task)
        if a.budget_usd is not None:
            a.max_usd = round(a.budget_usd - spent, 2)
            if a.max_usd < 0.5:
                print(
                    f"the writer's budget is used up (${spent:.2f} of ${a.budget_usd:g}): no "
                    "further attempt",
                    flush=True,
                )
                break
        T["write_started"] = now()
        t0 = time.time()
        d, info = write(a, k, out, text, state, look_dir, fails)
        T["write_s"] = round(time.time() - t0, 1)
        spent += float(info.get("usd") or 0.0)
        T["run_started"] = now()
        t0 = time.time()
        rd, v = run(a, k, d, rest)
        T["run_s"] = round(time.time() - t0, 1)  # (the operator's LIVE and verdict included)
        res = rd / "result.json" if rd else None
        res = json.loads(res.read_text()) if res and res.exists() else {}
        T.update(
            robot_time_s=res.get("robot_time_s"), episode_wall_s=res.get("wall_s"), ended=now()
        )
        T["attempt_s"] = round(sum(T.get(x) or 0.0 for x in ("look_s", "write_s", "run_s")), 1)
        attempts.append(
            dict(
                attempt=k + 1,
                dir=str(d),
                run=str(rd) if rd else None,
                verdict=v,
                times=T,
                write={
                    x: info.get(x) for x in ("usd", "program_lines", "writer", "turns", "wall_s")
                },
            )
        )
        (d / "times.json").write_text(json.dumps(T, indent=1) + "\n")
        steps = ("look_s", "write_s", "run_s", "robot_time_s", "scene_reset_s")
        times = dict(
            started=started,
            ended=now(),
            wall_s=round(wall_before + time.time() - t_start, 1),
            **{x: total(attempts, x) for x in steps},
            note=TIMES_NOTE,
        )
        (out / "summary.json").write_text(
            json.dumps(summary(a, limits, spent, times, attempts), indent=1, default=str) + "\n"
        )
        print(
            f"   times: look {T['look_s']:.0f} s, writing {T['write_s']:.0f} s, run "
            f"{T['run_s']:.0f} s (robot time {T['robot_time_s']}); so far {times['wall_s']:.0f} s",
            flush=True,
        )
        why = last_attempt(a, k, v)
        if why:
            print(why, flush=True)
            break
        fails.append(dict(run=str(rd)))
        reset_s = None
        if a.backend == "robot":
            stop, reset_s = scene_reset()
            if stop:
                break
    print(f"the record: {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
