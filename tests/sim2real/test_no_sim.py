"""The no-simulator baseline without a model call: its system text (the robot's interface, the
rules, the protocol, and NO text about the rig's behaviour), what a rewrite is given of failed
episodes, and the messages that name those files."""

import json
from types import SimpleNamespace

import cv2
import numpy as np

from evo.sim2real import no_sim
from evo.sim2real.sim.practice import RULES

# (sentences of the rig text)
RIG_TEXT = ("The real robot your program ran on", "guarded line", "arm's server", "settle", "30 N")


def fake_run(d, verdict, k):
    """A run directory as the runner writes it (what give_failure reads)."""
    for sub in ("skill", "program/shown", "frames"):
        (d / sub).mkdir(parents=True)
    (d / "skill" / "program.py").write_text("def run(robot, task):\n    pass\n")
    (d / "program" / "output.txt").write_text(
        "# task: put it there\nhello\n# t=   1.0 look(['scene']) -> 2 frames | left tool (0, 0, "
        "300)\n"
    )
    (d / "result.json").write_text(json.dumps(dict(verdict=verdict)))
    cv2.imwrite(str(d / "program" / "shown" / "00_seen.png"), np.zeros((8, 8, 3), np.uint8))
    cv2.imwrite(str(d / "frames" / "000_d415_rgb.png"), np.full((48, 64, 3), 40 * k, np.uint8))
    cv2.imwrite(str(d / "frames" / "000_d415_depth.png"), np.full((48, 64), 700, np.uint16))
    (d / "frames" / "000_d415.json").write_text(
        json.dumps(dict(K=[64, 48, 60.0, 60.0, 32.0, 24.0], t=1.0))
    )
    return d


def test_system_text_has_no_rig_text():
    a = SimpleNamespace(backend="robot")
    t = no_sim.instructions(a, 2)
    assert t.startswith("You write a Python program that controls a robot arm") and RULES in t
    assert "You cannot test it" in t and "at most 2 more times" in t and "the operator judges" in t
    assert not any(s in t for s in RIG_TEXT), [s for s in RIG_TEXT if s in t]
    assert "this is the last time" in no_sim.instructions(
        a, 0
    ) and "one more time at most" in no_sim.instructions(a, 1)


def test_rewrite_is_given_the_recorded_episodes(tmp_path):
    a = SimpleNamespace(backend="robot")
    given = tmp_path / "given"
    given.mkdir()
    look = fake_run(tmp_path / "look", None, 1)
    looks = no_sim.give_look(look, given)
    one = no_sim.give_failure(
        fake_run(tmp_path / "r1", dict(success=False, intervened=True, note="it slid"), 2), given, 1
    )
    assert one["verdict"] == 'FAILED; the operator intervened; the operator\'s note: "it slid"'
    text = no_sim.message(a, 1, "TASK", "[0, 0, 300]", looks, [one], given)
    assert text.startswith(
        "TASK\n\nYour program was run on the real robot and the operator judged the episode: FAILED"
    )
    for f in (
        "attempt1/program.py",
        "attempt1/output.txt",
        "attempt1/shown_00_seen.png",
        "attempt1/look_00_scene.png",
        "look_scene.png",
    ):
        assert f in text and (given / f).exists(), f
    assert (
        (given / "attempt1" / "look_00_scene_depth.txt")
        .read_text()
        .startswith("depth in mm along the camera's axis")
    )
    eps = [
        no_sim.give_failure(
            fake_run(tmp_path / f"e{j}", dict(success=False), j + 3),
            given,
            2,
            sub=f"attempt2/episode{j + 1}",
        )
        for j in range(2)
    ]
    many = no_sim.message(a, 2, "TASK", "[0, 0, 300]", looks, [one, dict(episodes=eps)], given)
    assert "Here are 2 of its episodes" in many and "attempt2/episode2/output.txt" in many
    assert "Before that, your earlier program had failed too: attempt 1: FAILED" in many
    assert not any(s in many for s in RIG_TEXT[:3])
