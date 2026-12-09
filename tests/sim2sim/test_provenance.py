"""Whose result is this (provenance.py), held-out records bound to their program, evaluator and
scenes (launch.evaluate_program), and how an episode ended: on the program, at the wall-clock limit,
or on a harness failure, which makes an evaluation invalid. The target is replaced by stand-ins: no
simulator, no model."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from evo import services
from evo.sim2sim import launch, provenance, scenes, seg, target

OLD = dict(success=True, ended="returned", robot_s=31.0, commands=40)
DONE = dict(success=True, ended="returned", robot_s=10.0)
# (what target.run_batch gives for an episode whose process gave no result)
CRASHED = dict(success=False, ended="process failed", harness_error="CUDA error: out of memory")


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


def scene_set(d, n=2):
    d.mkdir(parents=True)
    for i in range(n):
        (d / f"ep_{i:02d}.json").write_text(json.dumps({"Rigid": {"i": i}}))
    scenes.freeze(d)
    return d


def test_held_out_records_are_bound_and_never_written_over(tmp_path, monkeypatch):
    prog, _ = files(tmp_path)
    s = scene_set(tmp_path / "set")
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


def test_a_harness_failure_is_not_an_error_of_the_program():
    s = launch.split_summary([DONE, CRASHED, dict(success=False, ended="error: ValueError: x")])
    assert (s["valid"], s["harness_failures"], s["errors"]) == (False, 1, 1)
    assert s["endings"]["harness_failure"] == 1 and s["endings"]["program_error"] == 1
    assert launch.score(s) == "INVALID (1 of 3 episodes ended on a harness failure)"
    s = launch.split_summary([DONE, dict(success=False, ended="returned", robot_s=40.0)])
    assert s["valid"] and launch.score(s) == "1/2"


def test_a_wall_clock_stop_is_the_programs_failure_once_the_program_ran(tmp_path, monkeypatch):
    prog, scene = files(tmp_path)

    # (the episode's process is stopped at the limit, before or after it handed over to the program)
    def stopped(module, *args, timeout=None):
        if stopped.program_started:
            out = Path(args[args.index("--out") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "output.txt").write_text("# the target environment\n")
        raise subprocess.TimeoutExpired(module, timeout)

    monkeypatch.setattr(target, "maniskill", stopped)
    stopped.program_started = True
    pub, (r,) = target.run_batch(
        prog, [scene], tmp_path / "a", tmp_path / "pub", dict(target_jobs=1)
    )
    assert launch.ending(r) == "wall_clock_limit" and not r["success"] and not r["harness_error"]
    assert not (tmp_path / "a" / "ep_00" / "harness_error.txt").exists() and not pub[0]["success"]
    s = launch.split_summary([DONE, r])
    assert (s["valid"], s["endings"]["wall_clock_limit"], launch.score(s)) == (True, 1, "1/2")
    stopped.program_started = False
    _, (r,) = target.run_batch(prog, [scene], tmp_path / "b", None, dict(target_jobs=1))
    assert launch.ending(r) == "harness_failure" and "wall-clock limit" in r["harness_error"]
    assert (tmp_path / "b" / "ep_00" / "harness_error.txt").exists()
    assert not launch.split_summary([DONE, r])["valid"]


@pytest.fixture
def root(tmp_path, monkeypatch):
    """An experiment root with one session and one held-out split "s" of two scenes. The target is
    a stand-in: one episode's process crashes while its `crashing` is set. -> (the root, the
    batches that were run, the stand-in)"""
    R = tmp_path / "root"
    d = R / "sessions" / "D"
    (d / "final").mkdir(parents=True)
    (d / "final" / "program.py").write_text("def run(robot, task):\n    pass\n")
    (d / "manifest.json").write_text(json.dumps(dict(condition="D")))
    scene_set(R / "test" / "s")
    batches = []

    def fake_batch(program, files_, private_dir, public_dir, cfg):
        batches.append(Path(private_dir).parent.name)
        return None, [DONE] + [CRASHED if fake_batch.crashing else DONE for _ in files_[1:]]

    fake_batch.crashing = True
    monkeypatch.setattr(target, "run_batch", fake_batch)
    monkeypatch.setattr(target, "evaluator_provenance", lambda: dict(sha="ev1", version="2"))
    monkeypatch.setattr(services, "alive", lambda name, timeout=2.0: True)
    monkeypatch.setattr(sys, "argv", ["launch", "evaluate", "--root", str(R), "--splits", "s"])
    return R, batches, fake_batch


def summary_of(R):
    return json.loads((R / "final_eval" / "summary.json").read_text())["D"]["splits"]["s"]


def test_an_evaluation_with_harness_failures_is_invalid_and_is_run_again(root, capsys):
    R, batches, target_batch = root
    with pytest.raises(SystemExit, match="invalid evaluations"):
        launch.main()
    assert "INVALID (1 of 2 episodes ended on a harness failure)" in capsys.readouterr().out
    first = summary_of(R)
    assert (first["valid"], first["harness_failures"], first["successes"]) == (False, 1, 1)
    record = R / "final_eval" / "D" / "s" / first["evaluation"]
    assert json.loads((record / "evaluation.json").read_text())["harness_failures"] == 1
    kept = (record / "results.json").read_text()
    # evaluated again, the invalid record is not reused: a new one beside it
    with pytest.raises(SystemExit):
        launch.main()
    second = summary_of(R)
    assert second["evaluation"] == first["evaluation"] + "_again1" and not second["reused"]
    # once the cause is removed, the evaluation is valid, and only then is it reused
    target_batch.crashing = False
    launch.main()
    third = summary_of(R)
    assert (third["valid"], third["successes"], third["reused"]) == (True, 2, False)
    assert third["evaluation"] == first["evaluation"] + "_again2"
    launch.main()
    assert summary_of(R)["reused"] and len(batches) == 3
    assert (record / "results.json").read_text() == kept  # (the invalid record is left as it was)


def test_nothing_is_evaluated_without_the_segmentation_service(root, monkeypatch):
    R, batches, _ = root
    monkeypatch.setattr(services, "alive", lambda name, timeout=2.0: False)
    with pytest.raises(SystemExit, match="SAM3 text service does not answer"):
        launch.main()
    assert not batches and not (R / "final_eval").exists()
    with pytest.raises(RuntimeError, match="SAM3 text service does not answer"):
        seg.Segmenter().require()
