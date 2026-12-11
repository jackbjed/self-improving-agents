"""push_object: push one flat letter-shaped object onto a marked area of the same letter and size, without grasping,
lifting or pressing down on it. The robot, table and cameras are sweep_blocks' (evo.sim2sim.sweep_blocks).

    letters.py      the letters' geometry (convex parts), area, centre of mass, and how much one footprint covers another
    judge.py        the success test, as plain functions of measured state (no simulator)
    spec.py         the variation ranges: the development distribution and the out-of-distribution suites
    reachmap.py     where each arm can put its fingers down, and what the arms hide from the head camera at the start
                    (two measured tables in data/)
    scene_gen.py    drawing a scene from a distribution, the rules it must meet, the layout file
    patterns.py     the marked area's colours and patterns; meshes.py: the files the simulator loads
    env.py          the task in ManiSkill; hard.py: the stress-test variant with distractors and obstacles
    texts.py        what an agent is told about the task
    hooks.py        push_object's changes to the practice simulator; outline.py: its flat-outline geoms
    make_splits.py  the frozen scene sets; make_hard.py: the stress-test set
    target_run.py   one episode of a program, as the evaluator runs it
    reference.py    the scene-feasibility check (a scripted pusher with the simulator's true poses)

A scene file names the generator that made it; a result names the judge that judged it.

The two object-pushing protocols differ in the coverage the judge requires (and in configuration). The protocol is
read once per process from EVO_PUSH_OBJECT_PROTOCOL; the experiment launcher and evaluator set it from the
experiment's configuration for every process they start."""

import os

BENCHMARK = "push_object"
GENERATOR_VERSION = "push_object-gen-3"
JUDGE_VERSION = "push_object-judge-2"

PROTOCOL_ENV = "EVO_PUSH_OBJECT_PROTOCOL"
COVER_MIN = {
    "standard": 0.90,
    "high_precision": 0.95,
}  # share of the marked area the object must cover


def protocol() -> str:
    """The protocol of this process (default: standard)."""
    name = os.environ.get(PROTOCOL_ENV, "standard")
    if name not in COVER_MIN:
        raise ValueError(f"{PROTOCOL_ENV}={name!r}: expected one of {sorted(COVER_MIN)}")
    return name
