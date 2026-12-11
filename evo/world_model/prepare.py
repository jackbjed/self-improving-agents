"""An experiment root of push_object (what evo's launch.py prepare makes for sweep_blocks), from FROZEN sets:

  private/dev, private/example   the development panel (10 scenes; a submission runs the first 5) and the initial
                                 observation (experiments/sim2sim/push_object/scenes/development)
  test/<split>                   the protocol's held-out sets (experiments/sim2sim/push_object/scenes/heldout/<protocol>)
  shared/look, shared/docs       the look at the initial observation; interface.md, task.md, robot.md with push_object's
                                 changes (push_object/texts.py), as the original framework writes them

Every source file is checked against its set's manifest (sha256) before it is copied; the copies are frozen as evo
freezes a panel (panel_manifest.json). Development and held-out scenes must not overlap (by the scene itself)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from evo import config
from evo.sim2sim import prompts, scenes
from evo.world_model import maniskill_python

SCENES = config.EXPERIMENTS / "sim2sim" / "push_object" / "scenes"
DEVELOPMENT = SCENES / "development"
SPLIT_SOURCE = dict(test_id="heldout_id")  # (evo's name of the in-distribution split -> the set's)


def take(src, dst):
    man = json.loads((src / "manifest.json").read_text())
    dst.mkdir(parents=True, exist_ok=True)
    for m in man["files"]:
        f = src / m["file"]
        if hashlib.sha256(f.read_bytes()).hexdigest() != m["sha256"]:
            raise SystemExit(f"{src.name}/{m['file']} does not match its manifest")
        shutil.copy(f, dst / m["file"])
    (dst / "source_manifest.json").write_text(json.dumps(dict(source=str(src), **man), indent=1))
    scenes.freeze(dst)
    return scenes.panel_files(dst)


def key(f):
    return json.dumps(json.loads(Path(f).read_text())["Scene"], sort_keys=True)


def prepare(R, cfg, config_file=None):
    from evo.sim2sim.push_object import texts as POT

    R = Path(R)
    R.mkdir(parents=True, exist_ok=True)
    if config_file and not (R / "config.json").exists():
        shutil.copy(config_file, R / "config.json")
    T, priv, sh = R / "test", R / "private", R / "shared"
    fresh = SCENES / "heldout" / cfg.get("protocol", "standard")
    if not (T / "splits.json").exists():
        splits = {}
        for name in cfg["splits"]:
            src = fresh / SPLIT_SOURCE.get(name, name)
            if not (src / "manifest.json").exists():
                continue  # (a split not drawn: not evaluated)
            splits[name] = [f.name for f in take(src, T / name)]
        (T / "splits.json").write_text(
            json.dumps(
                dict(
                    made=time.strftime("%Y-%m-%d %H:%M"),
                    task="push_object",
                    source=str(fresh.relative_to(config.ROOT)),
                    splits=splits,
                ),
                indent=1,
            )
        )
    if not (priv / "dev" / "panel_manifest.json").exists():
        take(DEVELOPMENT / "dev", priv / "dev")
        take(DEVELOPMENT / "initial_observation", priv / "example")
        (priv / "f_pool").mkdir(parents=True, exist_ok=True)
        scenes.freeze(priv / "f_pool")
    if not (sh / "look" / "state.txt").exists():
        env = dict(
            os.environ,
            PYTHONNOUSERSITE="1",
            CUDA_VISIBLE_DEVICES=str((cfg.get("world_model") or {}).get("gpu", 0)),
        )
        r = subprocess.run(
            [
                str(maniskill_python()),
                "-I",
                "-m",
                "evo.sim2sim.push_object.target_run",
                "look",
                "--layout",
                str(scenes.panel_files(priv / "example")[0]),
                "--out",
                str(sh / "look"),
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=1800,
        )
        if r.returncode != 0:
            raise SystemExit("the look failed: " + r.stderr[-800:])
        (sh / "docs").mkdir(parents=True, exist_ok=True)
        (sh / "docs" / "interface.md").write_text(
            POT.interface(prompts.interface(), POT.TIME_LIMIT_S) + "\n\n" + prompts.RULES + "\n"
        )
        (sh / "docs" / "task.md").write_text(POT.TASK + "\n")
        (sh / "docs" / "robot.md").write_text(
            POT.robot_doc((prompts.DOCS / "robot.md").read_text(), POT.TIME_LIMIT_S)
        )
    dev = {key(f) for f in scenes.panel_files(priv / "dev")} | {
        key(f) for f in scenes.panel_files(priv / "example")
    }
    test = {key(f) for d in T.iterdir() if d.is_dir() for f in scenes.panel_files(d)}
    if dev & test:
        raise SystemExit("development and held-out scenes overlap")
    man = dict(
        task="push_object",
        dev_scenes=[f.name for f in scenes.panel_files(priv / "dev")],
        observation=cfg["observation"],
        development_sets=str(DEVELOPMENT.relative_to(config.ROOT)),
        heldout_sets=str(fresh.relative_to(config.ROOT)),
        shared={
            str(f.relative_to(sh)): hashlib.sha256(f.read_bytes()).hexdigest()[:16]
            for f in sorted(sh.rglob("*"))
            if f.is_file()
        },
    )
    (R / "prepared.json").write_text(json.dumps(man, indent=1))
    return R


def init_from_artifacts(R, cfg) -> None:
    """A root's init/ from the published starting artifacts of its protocol (experiments/sim2sim/push_object/programs):
    the zero-shot program (condition A), the shared starting world and its builder's notes, with their recorded
    costs. `launch init` then snapshots them as if the root's own initialization had written them."""
    proto = cfg.get("protocol", "standard")
    art = config.EXPERIMENTS / "sim2sim" / "push_object" / "programs"
    usage = {
        e["condition"]: e["usage"]
        for e in json.loads((art / "MANIFEST.json").read_text())
        if e["protocol"] == proto and "usage" in e
    }
    init = Path(R) / "init"
    if (init / "program.py").exists():
        return
    init.mkdir(parents=True, exist_ok=True)
    shutil.copy(art / proto / "zero_shot" / "program.py", init / "program.py")
    shutil.copy(art / proto / "starting_world.py", init / "world.py")
    shutil.copy(art / proto / "starting_world_notes.md", init / "construction_notes.md")
    src = str((art / proto).relative_to(config.ROOT))
    (init / "A_usage.json").write_text(json.dumps(dict(usage["A"], taken_from=src), indent=1))
    (init / "build_usage.json").write_text(
        json.dumps(dict(usage["starting world"], taken_from=src), indent=1)
    )
