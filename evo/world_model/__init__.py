"""Inference-time world models (EVO-MPC and Ada-EVO-MPC): a skill program may query the agent's own MuJoCo practice
world as a predictive simulator while it runs on the target.

    server.py / client.py   the world-model process and the program-side client (wm_reset, wm_simulate, ...)
    world_box.py            the agent's world file in its sandbox (also answers model(estimate, scene, rng))
    docs.py                 what a development session with the world model is told in addition to EVO's text
    adapter.py              runs evo.sim2sim's launcher, sessions and episode batches with the world model
    session.py              the session's `practice --world-model off|fixed|on` option
    practice_episode.py     one practice episode (MuJoCo) with the world model
    target_episode.py       one target episode (ManiSkill) with the world model, its variants and ablations
    prepare.py              an experiment root for push_object from the frozen scene sets
    evaluate.py             held-out evaluation of frozen programs; aggregate.py: its summaries
    ablation.py             the corrected adaptation ablations (physical parameters pinned at the interface)
    decisions.py            what a program did with its world model in an episode (evaluator side)
    oracle/                 Oracle-MPC, shadow runs and the prediction diagnostics (evaluation only)

The world model runs in the core environment (MuJoCo); target episodes run in the ManiSkill environment and start the
world model as a child process."""

from __future__ import annotations

import os
from pathlib import Path

from evo import config


def core_python() -> Path:
    """The core environment's interpreter (MuJoCo: the world model, practice episodes)."""
    p = config.setting("python", "core")
    return config.ROOT / Path(p).expanduser() if p else config.ROOT / ".venv" / "bin" / "python"


def maniskill_python() -> Path:
    """The ManiSkill environment's interpreter (target episodes, the oracle)."""
    return config.python("maniskill")


# push_object's letter meshes and patterns are cached on disk (evo.sim2sim.push_object.meshes).
os.environ.setdefault("PUSH_OBJECT_CACHE", str(config.RUNS / "cache" / "push_object"))
