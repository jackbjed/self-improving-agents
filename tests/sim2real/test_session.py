"""Whole development sessions without a model call: a scripted stand-in for the claude CLI
(fake_claude.py) drives the launcher and the practice command. Checked: the brief and the records,
the workspace and its pictures, the practice command's checks and refusals, the final submit, the
caps (budget, nudges, wall time), resuming after a usage limit, a feedback session with an
episodes-only pack, and the fixed-world session."""

import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from evo import config
from evo.sim2real import claude, session

pytestmark = [pytest.mark.gpu, pytest.mark.lab]
FAKE = str(Path(__file__).parent / "fake_claude.py")
ASK = (
    "push the block.\n\nOn the table there is a small block. Push it at least 30 mm from where it "
    "starts and take the hand off it."
)


def launch(tmp, name, scenario, *more, budget=5.0, hours=0.5, expect=None):
    cmd = [
        sys.executable,
        "-I",
        "-m",
        "evo.sim2real.claude",
        "run",
        "--out",
        str(tmp / "out" / name),
        "--root",
        str(tmp / "root" / name),
        "--budget-usd",
        str(budget),
        "--episode-s",
        "120",
        "--max-hours",
        str(hours),
        *more,
    ]
    if "--resume" not in more and "--continue-from" not in more:
        cmd += ["--ask", ASK]
    env = dict(
        os.environ,
        EVO_CLAUDE_CMD=FAKE,
        FAKE_SCENARIO=scenario,
        MUJOCO_GL="egl",
        PYTHONNOUSERSITE="1",
    )
    r = subprocess.run(
        cmd, capture_output=True, text=True, timeout=1500, env=env, cwd=str(config.ROOT)
    )
    last = json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else {}
    if expect is not None:
        assert last.get("ended") == expect, (r.stdout[-1500:], r.stderr[-1500:])
    return last, tmp / "out" / name, tmp / "root" / name / "workspace", r


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cc", numbered=True)
    return (tmp,) + launch(tmp, "push", "full", expect="submitted")


def test_brief(full):
    tmp, last, out, ws, r = full
    brief = (out / "instructions.md").read_text()
    for word in (
        "write_program FILE",
        "run_episodes --scenes",
        "notes.md",
        "pictures/",
        str(ws.parent / "practice"),
        "robot.segment(frame, phrase)",
        "def scene(scene, rng):",
        "No real episode of this task exists yet",
        "The session's budget is $5 of model usage",
    ):
        assert word in brief, word
    for word in ("<<", "list_real_episodes", "THE WORLDS ARE FIXED"):
        assert word not in brief, word


def test_session_records(full):
    tmp, last, out, ws, r = full
    st, res = (
        json.loads((out / "state.json").read_text()),
        json.loads((out / "result.json").read_text()),
    )
    assert (
        last["submitted"] == 1
        and res["ended"] == "submitted"
        and res["submitted"] == 1
        and res["task_world"] == 0
    )
    assert [p.name for p in sorted((out / "versions").iterdir())] == ["v00.py", "v01.py"] and (
        out / "worlds" / "w00.py"
    ).exists()
    assert (out / "program.py").read_text() == (out / "versions" / "v01.py").read_text()
    assert (out / "summary.md").read_text().startswith("SUMMARY.")
    runs = st["versions"][1]["runs"]
    # judged by the world
    assert (
        runs["s1@w0"][0] is True
        and runs["s2@w0"][0] is True
        and st["versions"][0]["runs"]["s1@w0"][0] is False
    )
    assert (out / "runs" / "v01" / "s1@w0" / "world.py").exists()
    a = res["agent"]
    assert (
        a["kind"] == "claude_code"
        and a["model"] == claude.MODEL
        and a["effort"] == "xhigh"
        and a["cost_usd"] > 0
    )
    assert st["notes"].startswith("The block is pushed")
    tr = (out / "transcript.md").read_text()
    assert "**run_episodes**" in tr and "## turn 1:" in tr and "The session ended: submitted" in tr


def test_workspace_and_pictures(full):
    tmp, last, out, ws, r = full
    assert {"notes.md", "pictures", "program.py", "world.py", "summary.md", "copy_of_v1.py"} <= {
        p.name for p in ws.iterdir()
    }
    # read_program --file
    assert (ws / "copy_of_v1.py").read_text() == (out / "versions" / "v01.py").read_text()
    pics = sorted(str(p.relative_to(ws)) for p in (ws / "pictures").rglob("*.png"))
    assert (
        "pictures/first_look/1_scene.png" in pics and "pictures/first_look/2_left_wrist.png" in pics
    )
    assert any("view_images/1_final.png" in p for p in pics) and any(
        "run_episodes/1_final.png" in p for p in pics
    )
    assert (out / "first_message.md").read_text().startswith("THE SKILL TO MAKE: push the block.")
    assert not any(
        p.name in ("state.json", "result.json", "versions", "runs") for p in ws.rglob("*")
    )
    assert config.ROOT not in ws.resolve().parents


def test_final_submit_needs_a_summary_and_ends_the_session(full):
    tmp, last, out, ws, r = full
    log = (out / "practice.log").read_text()
    assert (
        "The session has NOT ended: --final needs --summary FILE" in log
        and "The session has ended." in log
    )
    calls = [
        json.loads(x)
        for x in (out / "session.jsonl").read_text().splitlines()
        if '"kind": "calls"' in x
    ]
    # the command after the final submit ran nothing
    assert calls[-1]["calls"][0]["name"] == "submit"
    inv = json.loads((out / "claude" / "session_0.json").read_text())
    assert inv["subtype"] == "success" and not inv["estimated"]
    assert (
        abs(json.loads((out / "result.json").read_text())["spent_usd"] - inv["cli_total_usd"])
        < 1e-4
    )


def test_practice_command_only_inside_its_session(full, tmp_path):
    tmp, last, out, ws, r = full
    cmd, env = str(ws.parent / "practice"), dict(PATH=os.environ["PATH"], EVO_SESSION=str(out))
    assert (
        "only from the session's workspace"
        in subprocess.run(
            [cmd, "list_scenes"], capture_output=True, text=True, cwd=str(tmp_path), env=env
        ).stdout
    )
    assert (
        "only inside a session"
        in subprocess.run(
            [cmd, "list_scenes"],
            capture_output=True,
            text=True,
            cwd=str(ws),
            env=dict(PATH=os.environ["PATH"]),
        ).stdout
    )
    # a module planted in the workspace is not imported
    (ws / "json.py").write_text("raise SystemExit('planted')\n")
    d = subprocess.run([cmd, "list_scenes"], capture_output=True, text=True, cwd=str(ws), env=env)
    (ws / "json.py").unlink()
    assert "planted" not in d.stdout + d.stderr and "The session has ended" in d.stdout


def test_checks_and_refusals(tmp_path):
    last, out, ws, r = launch(tmp_path, "bad", "bad")
    log = (out / "practice.log").read_text()
    assert "PRACTICE FAILED" not in log and log.count("is not a file of your workspace") >= 2
    assert (
        "NOT saved, the program is not allowed" in log
        and "NOT saved, the world is not allowed" in log
        and "there is no version yet" in log
    )
    st = json.loads((out / "state.json").read_text())
    assert st["versions"] == [] and st["worlds"] == [] and st["submitted"] is None
    assert "which sub-command?" in (out / "claude" / "claude_0.jsonl").read_text()


def test_budget_cap_stops_the_agent(tmp_path):
    last, out, ws, r = launch(tmp_path, "over", "overspend", budget=3.0, expect="budget")
    assert 3.0 <= json.loads((out / "cost.json").read_text())["usd"] < 4.6
    assert json.loads((out / "result.json").read_text())["submitted"] is None


def test_agent_that_stops_is_nudged_then_ended(tmp_path):
    last, out, ws, r = launch(tmp_path, "stall", "stall", expect="the model stopped calling tools")
    st = json.loads((out / "state.json").read_text())
    assert len(st["invocations"]) == 1 + claude.NUDGES and all(
        i["resumed"] for i in st["invocations"][1:]
    )
    assert (out / "claude" / "prompt_1.md").read_text().startswith(session.NUDGE)
    assert abs(st["usd"] - st["invocations"][-1]["cli_total_usd"]) < 1e-6


def test_wall_time_ends_the_session(tmp_path):
    launch(tmp_path, "wall", "overspend", budget=1e6, hours=0.002, expect="wall time: 0.002 h")


def test_usage_limit_stops_and_resume_goes_on(tmp_path):
    last, out, ws, r = launch(tmp_path, "limit", "limit")
    assert last["ended"] is None and r.returncode == 1
    last, out, ws, r = launch(tmp_path, "limit", "limit", "--resume", expect="submitted")
    st = json.loads((out / "state.json").read_text())
    assert len(st["worlds"]) == 1 and len(st["versions"]) == 2 and len(st["invocations"]) == 2
    assert st["invocations"][1]["resumed"] == st["invocations"][0]["session_id"]
    assert (
        (out / "claude" / "prompt_1.md")
        .read_text()
        .startswith("The session was interrupted and goes on now.")
    )


def make_pack(d):
    """A made-up episodes-only pack of two real episodes, in the format evo.sim2real.feedback
    writes."""
    d.mkdir(parents=True)
    (d / "pack.json").write_text(json.dumps(dict(episodes=["R1", "R2"])))
    (d / "guide.md").write_text((session.PROMPTS / "guide.md").read_text())
    for k, n in enumerate(("R1", "R2")):
        e = d / n
        (e / "images").mkdir(parents=True)
        (e / "depth").mkdir()
        look = dict(
            image="look_00_scene",
            robot_time_s=0.0,
            pixels_without_depth=0.25,
            K=[640, 480, 600.0, 600.0, 320.0, 240.0],
        )
        ep = dict(
            version=1,
            when=f"2026-11-25 10:0{k}",
            verdict="FAILED" if k == 0 else "success",
            operator_note="made up" if k == 0 else "",
            operator_intervened=False,
            knocked_off=False,
            robot_time_s=42.0 + k,
            program_ended="returned",
            output_lines=3,
            shown=[],
            video_frames={},
            looks=[look],
            moves_until_contact=[
                dict(
                    t=3.0,
                    goal_mm=[-300, 160, 20],
                    result="contact",
                    tool_after_mm=[-300, 160, 31.5],
                )
            ],
        )
        (e / "episode.json").write_text(json.dumps(ep))
        (e / "output.txt").write_text(
            "# task: push the block\n# t=   3.0 move(...) -> stopped: contact | left tool (-300, "
            "160, 31.5)\nmove 40 True\n"
        )
        cv2.imwrite(
            str(e / "images" / "look_00_scene.png"), np.full((48, 64, 3), 90 + 60 * k, np.uint8)
        )
        cv2.imwrite(str(e / "depth" / "look_00_scene.png"), np.full((480, 640), 700, np.uint16))


def test_feedback_session(full, tmp_path):
    tmp, last, src, ws0, r = full
    pack = tmp_path / "pack"
    make_pack(pack)
    last, out, ws, r = launch(
        tmp_path,
        "push_fb",
        "feedback",
        "--continue-from",
        str(src),
        "--feedback",
        str(pack),
        expect="submitted",
    )
    st = json.loads((out / "state.json").read_text())
    assert st["continued"]["submitted"] == 1 and len(st["versions"]) == 4 and len(st["worlds"]) == 1
    first = (out / "first_message.md").read_text()
    assert (
        "This session continues an earlier one, which ended with v1 as its result." in first
        and "R1 (v1: FAILED), R2 (v1: success)" in first
    )
    assert (ws / "program.py").read_text() == (src / "versions" / "v01.py").read_text() and (
        ws / "worlds" / "w0.py"
    ).exists()
    brief = (out / "instructions.md").read_text()
    assert (
        "The real robot. Versions of the program have been run on the real robot" in brief
        and "without names: how to read an episode" in brief
    )
    log = (out / "practice.log").read_text()
    assert "HOW TO READ THE EPISODES" in log and "real episode R1: output.txt has 3 lines" in log
    # the source is not changed
    assert len(json.loads((src / "state.json").read_text())["versions"]) == 2


def test_fixed_world_session(full, tmp_path):
    tmp, last, src, ws0, r = full
    pack = tmp_path / "pack"
    make_pack(pack)
    s = session.Session(
        tmp_path / "out",
        ASK,
        5.0,
        root=tmp_path / "root",
        continue_from=src,
        feedback=pack,
        fixed_world=True,
        log=lambda *x: None,
    )
    brief = s.instructions()
    assert (
        "THE WORLDS ARE FIXED in this session" in brief
        and "judged in w0" in brief
        and "write_world FILE --note" not in brief
    )
    (s.ws / "w.py").write_text("def scene(scene, rng):\n    return scene\n")
    assert s.command(["write_world", "w.py"]).startswith("bad call: which sub-command?")
    s.state["submitted"] = 1
    assert s.command(["submit", "--final", "--world", "3"]).startswith(
        "The session has NOT ended: the worlds are fixed"
    )
