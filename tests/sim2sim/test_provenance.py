"""Whose result is this (provenance.py), and held-out records bound to their program, evaluator and
scenes (launch.evaluate_program). The target is replaced by stand-ins: no simulator, no model."""

import json
from pathlib import Path

import pytest

from evo.sim2sim import launch, provenance, scenes, target

OLD = dict(success=True, ended="returned", robot_s=31.0, commands=40)


def files(d):
    (d / "program.py").write_text("def run(robot, task):\n    pass\n")
    (d / "scene.json").write_text('{"Rigid": {}}')
    return d / "program.py", d / "scene.json"


def test_an_existing_folder_is_never_run_into(tmp_path):
    (tmp_path / "ep").mkdir()
    (tmp_path / "ep" / "result.json").write_text("{}")
    with pytest.raises(provenance.StaleExecutionFolder):
        provenance.must_be_new(tmp_path / "ep")
    assert provenance.must_be_new(tmp_path / "new").is_dir()


def test_a_result_is_taken_only_with_this_executions_id_program_and_scene(tmp_path):
    prog, scene = files(tmp_path)
    d = tmp_path / "ep"
    d.mkdir()
    assert provenance.accept(d, "id1", prog, scene)[0] is None  # (no result at all)
    (d / "result.json").write_text(
        json.dumps(dict(OLD, provenance=provenance.stamp("old", prog, scene)))
    )
    assert provenance.accept(d, "id1", prog, scene) == (
        None,
        "the result in the folder was not written by this execution (another run's id, or none)",
    )
    (d / "result.json").write_text(
        json.dumps(dict(OLD, provenance=provenance.stamp("id1", prog, scene)))
    )
    assert provenance.accept(d, "id1", prog, scene)[0]["success"]
    prog.write_text("def run(robot, task):\n    print(1)\n")
    assert provenance.accept(d, "id1", prog, scene)[1] == "the result is of another program"


def test_an_old_success_is_not_taken_when_the_new_execution_fails(tmp_path, monkeypatch):
    prog, scene = files(tmp_path)

    class Failed:
        returncode, stdout, stderr = 1, "", "the process crashed"

    # (the old success is in the folder when the new process fails)
    def stale(module, *args, timeout=None):
        out = Path(args[args.index("--out") + 1])
        out.mkdir(parents=True, exist_ok=True)
        (out / "result.json").write_text(
            json.dumps(dict(OLD, provenance=provenance.stamp("an earlier run", prog, scene)))
        )
        return Failed()

    monkeypatch.setattr(target, "maniskill", stale)
    pub, priv = target.run_batch(
        prog, [scene], tmp_path / "private", tmp_path / "public", dict(target_jobs=1)
    )
    assert not priv[0]["success"] and priv[0]["ended"] == "process failed" and not pub[0]["success"]
    assert (tmp_path / "private" / "ep_00" / "result_not_of_this_execution.json").exists()


def test_held_out_records_are_bound_and_never_written_over(tmp_path, monkeypatch):
    prog, _ = files(tmp_path)
    s = tmp_path / "set"
    s.mkdir()
    for i in range(2):
        (s / f"ep_{i:02d}.json").write_text(json.dumps({"Rigid": {"i": i}}))
    scenes.freeze(s)
    runs = []

    def fake_batch(program, files_, private_dir, public_dir, cfg):
        runs.append(1)
        return None, [
            dict(success=i == 0, ended="returned", robot_s=10.0) for i in range(len(files_))
        ]

    monkeypatch.setattr(target, "run_batch", fake_batch)
    monkeypatch.setattr(target, "evaluator_provenance", lambda: dict(sha="ev1", version="2"))
    priv, d1, reused = launch.evaluate_program(prog, s, tmp_path / "eval", {}, "t")
    assert (
        not reused
        and [r["success"] for r in priv] == [True, False]
        and json.loads((d1 / "evaluation.json").read_text())["complete"]
    )
    assert (
        launch.evaluate_program(prog, s, tmp_path / "eval", {}, "t")[1:] == (d1, True)
        and len(runs) == 1
    )
    # (another evaluator: another record)
    monkeypatch.setattr(target, "evaluator_provenance", lambda: dict(sha="ev2", version="2"))
    assert launch.evaluate_program(prog, s, tmp_path / "eval", {}, "t")[1] != d1 and len(runs) == 2
    (s / "ep_00.json").chmod(0o644)
    (s / "ep_00.json").write_text("{}")  # (a changed scene: refused before anything runs)
    with pytest.raises(RuntimeError):
        launch.evaluate_program(prog, s, tmp_path / "eval", {}, "t")


def test_an_ending_by_success_is_not_a_timeout():
    s = launch.split_summary(
        [
            dict(success=True, ended="time: the episode is over (the task is done)", robot_s=20.0),
            dict(
                success=False, ended="time: the episode's robot time (40 s) is spent", robot_s=40.0
            ),
        ]
    )
    assert s["successes"] == 1 and s["timeouts"] == 1 and s["endings"]["ended_by_success"] == 1
