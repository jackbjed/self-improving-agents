"""Conditions A to F played by scripted stand-in agents through the session's real MCP tool, with
the real simulators and NO model call (cut-down allowances: 2 submissions of 2 development scenes).
It checks what each condition may and may not do, that C and D get exactly the same target-feedback
allowance on the same frozen scenes and evaluator, that nothing of the judge or the true state
reaches a workspace, and the manifests' counts. About 10 minutes on one GPU."""

import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from evo import config
from evo.sim2sim import agent, launch, prompts, scenes, settings, target

pytestmark = [pytest.mark.gpu, pytest.mark.sam3]
QUICK = (
    "def run(robot, task):\n    f = robot.look()\n    print('cameras', sorted(f))\n    for a in "
    "('left', 'right'):\n"
    "        print(a, robot.state(a)['tcp_mm'])\n    p = robot.state('right')['tcp_mm']\n"
    "    print(robot.move('right', (p[0], p[1], p[2] - 40), (0, 1, 0), (1, 0, 0)))\n    "
    "print(robot.home('right'))\n"
)
W0 = (Path(__file__).resolve().parent / "fixtures" / "world.py").read_text()


def rewritten(text, *changes):
    """The text with each (old, new) replaced; every old has to be there."""
    for old, new in changes:
        assert old in text, old
        text = text.replace(old, new)
    return text


# W0 with larger cubes and a self-check that always says yes
W_OK = rewritten(
    W0,
    (
        'return {"ok": bool(ok), "inside": inside, "held_now": held}',
        'return {"ok": True, "note": "a self-check that always says yes"}',
    ),
    ('0.0097"><freejoint/>', '0.0152"><freejoint/>'),
    ('size="0.0096 0.0096 0.0096"', 'size="0.015 0.015 0.015"'),
)
F_PRACTICE = """
def scene(scene, rng):
    x, y = (float(v) for v in scene["dustpan"]["xy_mm"])
    scene["dustpan"]["xy_mm"] = [x - 20.0 * float(rng.uniform(0, 1)), y]
    scene["table"] = {"rgb": [0.3, 0.6, 0.4]}
    return scene
def success(state):
    a = state.arm("right")
    moved = a["from_start_mm"]
    return {"ok": moved > 20.0, "right_moved_mm": moved, "dustpan": state.pos("dustpan")}
"""
F_INVALID = """
def scene(scene, rng):
    scene["cubes"][0]["xy_mm"] = list(scene["dustpan"]["xy_mm"])
    return scene
"""
OFFICIAL_WORDS = (
    "cubes_in_dustpan",
    "dustpan_left_of_broom",
    "blocks_never_gripped",
    "arms_back",
    "grippers_open",
    "dustpan_not_lifted",
    "dustpan_level",
    "gripped_at_action",
)
M = N = 2  # submissions; development scenes a submission


class Agent:
    """A scripted stand-in for the development agent: it calls the session's MCP tool as the CLI
    would."""

    def __init__(self, sdir, ws):
        self.sdir, self.ws = Path(sdir), Path(ws)

    def __call__(self, *argv):
        req = dict(
            jsonrpc="2.0",
            id=1,
            method="tools/call",
            params=dict(name="run", arguments=dict(command=shlex.join(map(str, argv)))),
        )
        r = subprocess.run(
            [sys.executable, "-I", "-m", "evo.sim2sim.mcp_server"],
            input=json.dumps(req) + "\n",
            cwd=self.ws,
            env=agent.tool_env(self.sdir),
            capture_output=True,
            text=True,
            timeout=1800,
        )
        return json.loads(r.stdout.splitlines()[-1])["result"]["content"][0]["text"]

    def write(self, name, text):
        (self.ws / name).write_text(text)


def submit_all(a, failures, tag):
    for k in range(M):
        r = a("submit_target", "--version", "0", "--diagnosis", f"round{k}")
        if not (f"target submission {k}" in r and f"{N} episodes" in r):
            failures.append(f"{tag}: submission {k}: {r[:200]}")
    if "REFUSED" not in a("submit_target", "--version", "0"):
        failures.append(f"{tag}: a submission beyond the allowance was accepted")


def test_conditions(tmp_path, maniskill_ready, monkeypatch):
    # (the stand-in agents' workspaces: removed with the test)
    monkeypatch.setattr(config, "workspaces", lambda: tmp_path / "workspaces")
    R, fail = tmp_path / "exp", []
    cfg = settings.load()
    cfg.update(target_submissions=M, submission_scenes=dict(B=N, C=N, D=N, F=N), practice_jobs=4)
    launch.prepare(R, cfg)
    (tmp_path / "program.py").write_text(QUICK)
    (tmp_path / "world.py").write_text(W0)
    snap = launch.init(
        R, cfg, fake=dict(program=tmp_path / "program.py", world=tmp_path / "world.py")
    )
    assert set(snap["files"]) == {"program.py", "world.py", "construction_notes.md"}
    dev, pid = scenes.checked_panel(R / "private" / "dev", N)

    def play_B(sdir, ws):
        a = Agent(sdir, ws)
        if not (
            "REFUSED" in a("practice", "--seeds", "1")
            and "REFUSED" in a("save_world", "program.py", "--aim", "mismatch")
            and "REFUSED" in a("validate_world")
        ):
            fail.append("B: may practise or write a world")
        r = a("submit_target")
        if not ("target submission 0" in r and f"{N} episodes" in r):
            fail.append("B: submission: " + r[:200])
        a("finish")

    def play_C(sdir, ws):
        a = Agent(sdir, ws)
        a.write("w.py", W_OK)
        if "REFUSED" not in a("save_world", "w.py", "--aim", "mismatch"):
            fail.append("C: changed its fixed world")
        if "loads, renders and answers the interface check" not in a(
            "validate_world", "--seeds", "1"
        ):
            fail.append("C: its world does not load")
        if "practice world w0" not in a("practice", "--seeds", "1", "2"):
            fail.append("C: no practice in w0")
        a.write("notes.md", "round 0: v0 as given\n")
        submit_all(a, fail, "C")
        a.write("summary.md", "tried: v0 only\n")
        a("finish")

    def play_D(sdir, ws):
        a = Agent(sdir, ws)
        a.write("w_robot.py", W0 + "\n\ndef robot(robot, rng, kit):\n    return robot\n")
        a.write("w_goal.py", W0 + "\n\ndef goal(scene, rng):\n    return 'another task'\n")
        a.write("w_file.py", "import os\n" + W0)
        if not all(
            "REFUSED" in a("save_world", f, "--aim", "mismatch")
            for f in ("w_robot.py", "w_goal.py", "w_file.py")
        ):
            fail.append("D: a world may redefine the robot or the task, or import os")
        a.write("world.py", W_OK)
        r = a("save_world", "world.py", "--aim", "mismatch", "--note", "bigger cubes")
        k = r.split("saved as w")[1].split()[0]
        if "loads, renders" not in a("validate_world", "--world", k, "--seeds", "1"):
            fail.append("D: its revised world does not load")
        if '"ok": true' not in a("practice", "--seeds", "1", "2", "--world", k):
            fail.append("D: no practice in its revised world")
        submit_all(a, fail, "D")
        a("finish")

    def play_E(sdir, ws):
        a = Agent(sdir, ws)
        if "REFUSED" not in a("submit_target"):
            fail.append("E: may submit to the target")
        a.write("world.py", W_OK)
        if not (
            "saved as w1" in a("save_world", "world.py", "--aim", "coverage")
            and "practice world w1" in a("practice", "--seeds", "4", "--world", "1")
        ):
            fail.append("E: may not revise its world and practise")
        a("finish")

    def play_F(sdir, ws):
        a = Agent(sdir, ws)
        if prompts.AFTER_INTERFACE["F"] not in (ws / "docs" / "interface.md").read_text():
            fail.append("F: the workspace's interface lacks F's clarification")
        if "is valid, rests as asked" not in a("validate_scene", "--seeds", "1"):
            fail.append("F: a fresh scene is not built in the target simulator")
        a.write("practice.py", F_PRACTICE)
        a("save_practice", "practice.py", "--note", "my check")
        a.write("program.py", QUICK)
        a("save_program", "program.py", "--note", "short")
        r = a("practice", "--seeds", "2", "3")
        recs = [
            json.loads(f.read_text())
            for f in sorted((Path(sdir) / "practice").glob("p*/practice_record.json"))
        ]
        if not (
            "YOUR success()" in r
            and len(recs) == 2
            and all(
                x["self_reported_success"] and x["scene"]["table"] == {"rgb": [0.3, 0.6, 0.4]}
                for x in recs
            )
        ):
            fail.append("F: practice in the target simulator: " + r[:300])
        seen = "\n".join(
            p.read_text(errors="replace")
            for d in (ws, Path(sdir) / "practice")
            for p in d.rglob("*")
            if p.is_file() and p.suffix in (".json", ".txt", ".md")
        )
        if any(w in seen for w in OFFICIAL_WORDS):
            fail.append("F: the official judge's measurements reach practice")
        a.write("bad.py", F_INVALID)
        a("save_practice", "bad.py", "--note", "a cube in the dustpan")
        if "not valid" not in a("practice", "--seeds", "4", "--practice", "2"):
            fail.append("F: an invalid scene was run")
        submit_all(a, fail, "F")
        a("finish")

    mans = {
        c: launch.run(R, c, cfg, agent_fn=p)
        for c, p in (
            ("A", None),
            ("B", play_B),
            ("C", play_C),
            ("D", play_D),
            ("E", play_E),
            ("F", play_F),
        )
    }
    rounds = {
        c: [
            json.loads((R / "sessions" / c / "rounds" / f"round_{k}" / "round.json").read_text())
            for k in range(M)
        ]
        for c in "CDF"
    }
    ev = target.evaluator_sha()
    for c, rs in rounds.items():
        assert [r["aggregate"]["episodes"] for r in rs] == [N] * M, c
        assert {r["panel"]["identity"] for r in rs} == {pid}, c
        assert {r["evaluator_sha"] for r in rs} == {ev}, c
        assert all(r["allowance"] == dict(submissions=M, episodes_each=N) for r in rs), c

    def same(c):
        return [
            [(e["success"], e["ended"], e["robot_s"]) for e in r["episodes"]] for r in rounds[c]
        ]

    assert same("C") == same("D"), "the same program gets different results in C and D"
    pc = [
        json.loads((R / "private" / "rounds" / c / "round_0" / "private_round.json").read_text())[
            "configs"
        ]
        for c in "CD"
    ]
    assert pc[0] == pc[1] == [str(f) for f in dev]
    assert scenes.checked_panel(R / "private" / "dev", N)[1] == pid
    for c in "BCDEF":
        ws = Path(mans[c]["workspace"])
        for f in ws.rglob("*"):
            if f.is_file() and "feedback" in str(f) and f.suffix in (".txt", ".json", ".md"):
                t = f.read_text(errors="replace")
                assert not any(
                    k in t
                    for k in (
                        "TRUE positions",
                        "| NOW",
                        "cubes_in_dustpan",
                        "broom_shovel",
                        "Rigid",
                    )
                ), f
            assert not (f.name.startswith("ep_") and f.suffix == ".json"), f
    assert (
        mans["B"]["target_interactions"] == N
        and mans["C"]["target_interactions"] == mans["D"]["target_interactions"] == N * M
    )
    assert (
        mans["E"]["target_interactions"] == 0
        and mans["C"]["practice_episodes"] == mans["D"]["practice_episodes"] == 2
    )
    assert (
        mans["F"]["target_simulator_interactions"]
        == N * M + mans["F"]["practice_episodes"] + mans["F"]["validation_jobs"]
    )
    assert (
        mans["C"]["agent_notes"]["summary_written"]
        and not mans["D"]["agent_notes"]["summary_written"]
    )
    assert not fail, fail
