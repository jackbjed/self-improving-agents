"""The tasks the world-model experiments run, and what differs between them (everything else is shared):

  sweep_blocks   evo's own (the default): its text, 40 s, evo's target episode
  push_object    evo.sim2sim.push_object: its text, 100 s, its target episode (PushObject and its judge), and its
                 practice-simulator hooks (flat-outline geoms)

A configuration's "task" setting names the task (none: sweep_blocks); for push_object its "protocol" setting
(standard | high_precision) sets the coverage the judge requires."""

from __future__ import annotations

import os
import sys

NAMES = ("sweep_blocks", "push_object")


def name_of(cfg: dict | None) -> str:
    n = (cfg or {}).get("task") or "sweep_blocks"
    if n not in NAMES:
        raise ValueError(f"unknown task {n!r}")
    return n


def set_protocol(cfg: dict | None) -> None:
    """Exports a push_object configuration's protocol to this process's environment, which every process it starts
    inherits. It must run before the task's judge is imported: the judge reads the protocol once."""
    if name_of(cfg) != "push_object":
        return
    from evo.sim2sim.push_object import COVER_MIN, PROTOCOL_ENV

    p = (cfg or {}).get("protocol", "standard")
    if p not in COVER_MIN:
        raise ValueError(f"protocol {p!r}: expected one of {sorted(COVER_MIN)}")
    judge = sys.modules.get("evo.sim2sim.push_object.judge")
    if judge is not None and judge.COVER_MIN != COVER_MIN[p]:
        raise RuntimeError(
            f"the push_object judge was imported under another protocol ({judge.COVER_MIN})"
        )
    os.environ[PROTOCOL_ENV] = p


def text(name: str) -> str:
    if name == "push_object":
        from evo.sim2sim.push_object.texts import TASK

        return TASK
    from evo.sim2sim.task import TEXT

    return TEXT


def episode_s(name: str) -> float:
    if name == "push_object":
        from evo.sim2sim.push_object.env_constants import TIME_LIMIT_S

        return float(TIME_LIMIT_S)
    from evo.sim2sim.task import EPISODE_S

    return float(EPISODE_S)


def apply_hooks(name: str) -> None:
    """The task's changes to the practice simulator, in this process (none for sweep_blocks)."""
    if name == "push_object":
        from evo.sim2sim.push_object import hooks

        hooks.apply()
