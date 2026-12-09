"""The feedback pack: recorded real episodes, as they are, with the reading guide and no description
of the rig."""

import json

import cv2
import numpy as np

from evo.sim2real import feedback, session


def make_run(d, success):
    """A minimal run directory in the format of evo.sim2real.real.run (one look, no video)."""
    (d / "program" / "shown").mkdir(parents=True)
    (d / "skill").mkdir()
    (d / "frames").mkdir()
    (d / "spec.json").write_text(json.dumps(dict(mode="live", backend="robot")))
    (d / "result.json").write_text(
        json.dumps(
            dict(
                robot_time_s=61.5,
                program_result=dict(ended="returned"),
                verdict=dict(
                    success=success,
                    held=success,
                    knocked_off=False,
                    intervened=False,
                    note="a note",
                ),
            )
        )
    )
    (d / "skill" / "program.py").write_text("def run(robot, task):\n    pass\n")
    (d / "program" / "output.txt").write_text(
        "# t=   3.0 move('left', (-300.0, 160.0, 20.0), (0, 0, -1), (0, 1, 0), True) -> stopped: "
        "contact | "
        "left tool (-300.0, 160.0, 31.5)\nhello\n"
    )
    cv2.imwrite(str(d / "program" / "shown" / "00_start.png"), np.zeros((8, 8, 3), np.uint8))
    (d / "frames" / "000_d415.json").write_text(
        json.dumps(dict(cam="d415", t=0.0, K=[640, 480, 600.0, 600.0, 320.0, 240.0]))
    )
    cv2.imwrite(str(d / "frames" / "000_d415_rgb.png"), np.full((48, 64, 3), 100, np.uint8))
    dep = np.full((48, 64), 800, np.uint16)
    dep[:10] = 0
    cv2.imwrite(str(d / "frames" / "000_d415_depth.png"), dep)


def test_pack(tmp_path):
    make_run(tmp_path / "runs" / "20261125_101010_a", True)
    make_run(tmp_path / "runs" / "20261125_111111_b", False)
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "manifest.json").write_text(
        json.dumps(
            dict(
                episodes=[
                    dict(name="R1", run="runs/20261125_101010_a", version=3),
                    dict(name="R2", run="runs/20261125_111111_b", version=3),
                ]
            )
        )
    )
    feedback.build(pack / "manifest.json", tmp_path)
    assert json.loads((pack / "pack.json").read_text()) == dict(episodes=["R1", "R2"])
    assert (pack / "guide.md").read_text() == (session.PROMPTS / "guide.md").read_text() and not (
        pack / "rig.md"
    ).exists()
    e = json.loads((pack / "R1" / "episode.json").read_text())
    assert (
        e["verdict"] == "success"
        and e["version"] == 3
        and e["operator_note"] == "a note"
        and e["robot_time_s"] == 61.5
    )
    assert e["moves_until_contact"] == [
        dict(
            t=3.0,
            goal_mm=[-300.0, 160.0, 20.0],
            result="stopped: contact",
            tool_after_mm=[-300.0, 160.0, 31.5],
        )
    ]
    assert (
        e["looks"][0]["image"] == "look_00_scene"
        and abs(e["looks"][0]["pixels_without_depth"] - 10 / 48) < 1e-3
    )
    assert {
        "look_00_scene.jpg",
        "look_00_scene_depth.jpg",
        "look_00_scene_nodepth.jpg",
        "shown_00_start.png",
    } <= {p.name for p in (pack / "R1" / "images").iterdir()}
    assert json.loads((pack / "R2" / "episode.json").read_text())["verdict"] == "FAILED"
    # nothing about the rig beyond the records
    assert not {"setup", "contact", "server_guarded_lines"} & set(e)
