"""push_object's two protocols, its configurations and frozen artifacts, the evaluators' held-out
guard, and its target episode: the world-model runner without a world model gives the task's own
episode."""

import hashlib
import json
import os
import subprocess
import sys

import pytest

from evo import config
from evo.sim2sim import settings

P = config.EXPERIMENTS / "sim2sim" / "push_object"


def _in_protocol(protocol, code):
    """Runs code in a fresh interpreter under a protocol (the judge reads it once, at import)."""
    env = dict(os.environ, EVO_PUSH_OBJECT_PROTOCOL=protocol)
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


@pytest.mark.parametrize(
    "protocol,cover,percent", [("standard", 0.9, "90"), ("high_precision", 0.95, "95")]
)
def test_the_protocol_sets_the_judges_threshold_and_the_task_text(protocol, cover, percent):
    out = _in_protocol(
        protocol,
        "from evo.sim2sim.push_object import judge, texts\n"
        "print(judge.COVER_MIN, 'at least %s percent of the marked area' in texts.TASK)" % percent,
    )
    assert out == f"{cover} True"


def test_the_protocols_differ_only_in_the_threshold_sentence():
    code = "from evo.sim2sim.push_object import texts\nprint(texts.TASK)"
    std, hp = _in_protocol("standard", code), _in_protocol("high_precision", code)
    diff = [(a, b) for a, b in zip(std.splitlines(), hp.splitlines()) if a != b]
    assert len(diff) == 1 and "90 percent" in diff[0][0] and "95 percent" in diff[0][1]


def test_an_unknown_protocol_is_refused():
    env = dict(os.environ, EVO_PUSH_OBJECT_PROTOCOL="90")
    r = subprocess.run(
        [sys.executable, "-I", "-c", "import evo.sim2sim.push_object.judge"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert r.returncode != 0 and "expected one of" in r.stderr


def test_the_protocol_cannot_change_after_the_judge_is_imported():
    code = (
        "from evo.world_model.tasks import set_protocol\n"
        "from evo.sim2sim.push_object import judge\n"
        "try:\n"
        "    set_protocol({'task': 'push_object', 'protocol': 'high_precision'})\n"
        "except RuntimeError:\n"
        "    print('refused')"
    )
    assert _in_protocol("standard", code) == "refused"


def test_the_two_protocols_configurations():
    for name in ("base", "evo_mpc", "adaptive_evo_mpc"):
        std = settings.load(P / "configs" / "standard" / f"{name}.json")
        hp = settings.load(P / "configs" / "high_precision" / f"{name}.json")
        assert (std["protocol"], hp["protocol"]) == ("standard", "high_precision")
        assert (std["target_submissions"], hp["target_submissions"]) == (5, 3)
        differ = {k for k in std if std[k] != hp[k]}
        assert differ == {"protocol", "target_submissions", "practice_jobs"}, differ
    mpc = settings.load(P / "configs" / "standard" / "evo_mpc.json")["world_model"]["budget"]
    ada = settings.load(P / "configs" / "standard" / "adaptive_evo_mpc.json")["world_model"][
        "budget"
    ]
    assert mpc["lock_dynamics"] is True and ada["lock_dynamics"] is False
    assert {k: mpc[k] for k in ("rollouts", "sim_s", "wall_s")} == dict(
        rollouts=4000, sim_s=3000.0, wall_s=600.0
    )


def test_the_frozen_programs_match_their_manifest():
    manifest = json.loads((P / "programs" / "MANIFEST.json").read_text())
    programs = [e for e in manifest if e["condition"] != "starting world"]
    assert len(programs) == 16 and sum(e["protocol"] == "standard" for e in programs) == 5
    for e in manifest:
        folder = (
            P / "programs" / (e["path"] if e["condition"] != "starting world" else e["protocol"])
        )
        for name, sha in e["files"].items():
            if sha.startswith("../"):  # (condition C: the protocol's starting world)
                continue
            assert (
                hashlib.sha256((folder / name).read_bytes()).hexdigest() == sha
            ), f"{e['path']}/{name}"


def test_held_out_sets_need_confirmation(tmp_path):
    for module in ("evo.world_model.evaluate", "evo.world_model.oracle.evaluate"):
        r = subprocess.run(
            [
                sys.executable,
                "-I",
                "-m",
                module,
                "--program",
                str(P / "programs" / "standard" / "zero_shot"),
                "--config",
                str(P / "configs" / "standard" / "base.json"),
                "--scenes",
                str(P / "scenes" / "heldout" / "standard" / "heldout_id"),
                "--out",
                str(tmp_path),
            ],
            capture_output=True,
            text=True,
        )
        assert r.returncode != 0 and "confirm with --held-out" in r.stderr, module
        assert not any(tmp_path.iterdir())


def test_development_and_held_out_scenes_do_not_overlap():
    def key(f):
        return json.dumps(json.loads(f.read_text())["Scene"], sort_keys=True)

    dev = {key(f) for f in (P / "scenes" / "development").rglob("ep_*.json")}
    held = {key(f) for d in ("heldout", "stress") for f in (P / "scenes" / d).rglob("ep_*.json")}
    assert len(dev) == 11 and len(held) == 2 * 90 + 50 and not dev & held


@pytest.mark.gpu
@pytest.mark.sam3
def test_the_world_model_runner_gives_the_tasks_own_episode(maniskill_ready, tmp_path):
    """The zero-shot program on a development scene: push_object's own runner and
    evo.world_model.target_episode
    (without a world model) give the same commands, verdict and final pose."""
    from evo.world_model import maniskill_python

    scene = sorted((P / "scenes" / "development" / "dev").glob("ep_*.json"))[0]
    program = P / "programs" / "standard" / "zero_shot" / "program.py"
    text = tmp_path / "task.txt"
    text.write_text(
        _in_protocol(
            "standard", "from evo.sim2sim.push_object import texts\nprint(texts.TASK, end='')"
        )
    )
    env = dict(os.environ, EVO_PUSH_OBJECT_PROTOCOL="standard")
    runs = {
        "task": ["-m", "evo.sim2sim.push_object.target_run", "episode"],
        "world_model": ["-m", "evo.world_model.target_episode", "--task", "push_object"],
    }
    out = {}
    for name, cmd in runs.items():
        d = tmp_path / name
        r = subprocess.run(
            [
                str(maniskill_python()),
                "-I",
                *cmd,
                "--layout",
                str(scene),
                "--program",
                str(program),
                "--out",
                str(d),
                "--task-text-file",
                str(text),
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=1500,
        )
        assert r.returncode == 0, r.stderr[-1500:]
        out[name] = json.loads((d / "result.json").read_text())
        out[name]["commands_log"] = [
            line for line in (d / "output.txt").read_text().splitlines() if line.startswith("# t=")
        ]
    a, b = out["task"], out["world_model"]
    assert a["success"] == b["success"] and a["robot_s"] == b["robot_s"]
    assert a["commands_log"] == b["commands_log"]
