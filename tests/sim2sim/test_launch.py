"""The launcher's commands end to end, as experiments/sim2sim/README.md gives them, with the claude
CLI replaced by a scripted stand-in (fake_claude.py: no model call, no credential): prepare, init,
run A to F; B-1000 (init --init-from); the empty-view initialization with the 20-submission settings
(init --empty-view --program-from); evaluate; aggregate. Cut-down allowances (1 submission of 1
development scene) and one held-out split. About 15 minutes on one GPU."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from evo import config
from evo.sim2sim import aggregate, provenance

pytestmark = [pytest.mark.gpu, pytest.mark.sam3]
FAKE = Path(__file__).resolve().parent / "fake_claude.py"
CONFIGS = config.EXPERIMENTS / "sim2sim" / "sweep_blocks" / "configs"
SMALL = dict(
    target_submissions=1, submission_scenes=dict(B=1, C=1, D=1, F=1), practice_jobs=2, target_jobs=4
)


def test_launch(tmp_path, maniskill_ready):
    local = tmp_path / "local.yaml"
    local.write_text(yaml.safe_dump(dict(config.local(), workspaces=str(tmp_path / "workspaces"))))
    env = dict(
        os.environ, EVO_LOCAL_CONFIG=str(local), EVO_CLAUDE_CMD=str(FAKE), PYTHONNOUSERSITE="1"
    )

    def launch(*argv):
        r = subprocess.run(
            [sys.executable, "-I", "-m", "evo.sim2sim.launch", *map(str, argv)],
            env=env,
            cwd=config.ROOT,
            capture_output=True,
            text=True,
            timeout=3600,
        )
        assert r.returncode == 0, (argv, r.stdout[-2000:], r.stderr[-3000:])
        return r.stdout

    def settings(name, **more):
        c = dict(json.loads((CONFIGS / name).read_text()), **dict(SMALL, **more))
        f = tmp_path / name
        f.write_text(json.dumps(c))
        return f

    R1, R2, R3 = tmp_path / "r1", tmp_path / "b1000", tmp_path / "empty"
    launch("prepare", "--root", R1, "--config", settings("main.json"))
    launch("init", "--root", R1)
    for c in "ABCDEF":
        launch("run", "--root", R1, "--cond", c)
    launch("prepare", "--root", R2, "--config", settings("b1000.json", target_submissions=1000))
    launch("init", "--root", R2, "--init-from", R1)
    launch("run", "--root", R2, "--cond", "B")
    launch("prepare", "--root", R3, "--config", settings("sub20.json"))
    launch("init", "--root", R3, "--empty-view", "--program-from", R1)
    launch("run", "--root", R3, "--cond", "D")

    man = {c: json.loads((R1 / "sessions" / c / "manifest.json").read_text()) for c in "ABCDEF"}
    assert {c: m["condition"] for c, m in man.items()} == {c: c for c in "ABCDEF"}
    for c in "BCDEF":  # (the stand-in's stream went through the launcher's accounting)
        assert (
            not man[c]["usage"].get("fake")
            and man[c]["usage"]["usd"] > 0
            and man[c]["final"]["version"] is not None
        ), c
        assert (R1 / "sessions" / c / "claude" / "claude_0.jsonl").stat().st_size > 0, c
    assert [man[c]["target_interactions"] for c in "BCDEF"] == [1, 1, 1, 0, 1]
    assert [man[c]["practice_episodes"] for c in "BCDEF"] == [0, 1, 1, 1, 1]
    # (C's world is fixed; D saved one of its own)
    assert man["D"]["worlds"] == 2 and man["C"]["worlds"] == 1

    def sha(R):
        return provenance.file_sha(R / "init" / "program.py")

    assert sha(R1) == sha(R2) == sha(R3)
    assert provenance.file_sha(R1 / "init" / "world.py") == provenance.file_sha(
        R2 / "init" / "world.py"
    )
    assert json.loads((R3 / "init" / "build_usage.json").read_text())["empty_view"] is True
    assert json.loads((R2 / "config.json").read_text())["target_submissions"] == 1000

    split = "ood_appearance"
    launch("evaluate", "--root", R1, "--sessions", "A", "D", "--splits", split)
    launch("evaluate", "--root", R2, "--splits", split)
    launch("evaluate", "--root", R3, "--splits", split)
    again = launch("evaluate", "--root", R1, "--sessions", "D", "--splits", split)
    assert "reused" in again  # (a record bound to the same hashes is never run again)
    out = tmp_path / "table"
    r = subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "evo.sim2sim.aggregate",
            str(R1),
            f"{R2}=B-1000",
            f"{R3}=empty-view",
            "--out",
            str(out),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    t = json.loads((out / "aggregate.json").read_text())
    assert set(t) == {"A", "B", "C", "D", "E", "F", "B-1000", "empty-view"}
    for g in ("A", "D", "B-1000", "empty-view"):
        assert t[g]["ood_visual"]["n"] == 1 and 0 <= t[g]["ood_visual"]["mean"] <= 100, g
        assert t[g]["overall"] is None, g  # (the other splits were not evaluated)
    assert t["B"]["ood_visual"] is None and t["B-1000"]["target_interactions"]["mean"] == 1
    assert t == aggregate.table(aggregate.runs([str(R1), f"{R2}=B-1000", f"{R3}=empty-view"]))
