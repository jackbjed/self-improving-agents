"""Metrics: Wilson intervals, the summary of simulated episodes (an episode without a result is not
a failure, one stopped at the wall-clock limit is), and the counting rule of real runs."""

import json

from evo.sim2real import evaluate


def test_wilson():
    assert evaluate.wilson(0, 0) == (None, None)
    lo, hi = evaluate.wilson(15, 16)
    assert (lo, hi) == (71.7, 98.9)


def test_summary(tmp_path):
    lines = [dict(label="v1_in_w0", seed=s, ok=s % 2 == 0, robot_s=100.0 + s) for s in range(1, 5)]
    # (a re-run: the latest line counts)
    lines.append(dict(label="v1_in_w0", seed=1, ok=True, robot_s=50.0))
    (tmp_path / "episodes.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    (row,) = evaluate.summary(tmp_path)
    assert (row["k"], row["n"], row["pct"]) == (3, 4, 75.0) and row["robot_s_mean"] == round(
        (50 + 102 + 104) / 3, 1
    )


def test_an_episode_without_a_result_is_not_a_failure(tmp_path, capsys):
    lines = [
        dict(label="v1_in_w0", seed=1, ok=True, robot_s=100.0),
        dict(label="v1_in_w0", seed=2, ok=False, robot_s=600.0),
        dict(label="v1_in_w0", seed=3, ok=False, no_result=True, robot_s=None),
        # (a line written before episodes without a result were marked)
        dict(label="v1_in_w0", seed=4, ok=False, robot_s=None, ended="no result"),
        dict(label="v2_in_w0", seed=1, ok=False, no_result=True, robot_s=None),
    ]
    (tmp_path / "episodes.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    v1, v2 = evaluate.summary(tmp_path)
    assert (v1["k"], v1["n"], v1["no_result"], v1["pct"]) == (1, 2, 2, 50.0)
    assert (v2["k"], v2["n"], v2["no_result"], v2["pct"]) == (0, 0, 1, None)
    assert evaluate.main(["summary", str(tmp_path)]) == 1
    assert "3 episodes gave no result" in capsys.readouterr().out
    # counted as failures only when that is asked for
    v1, v2 = evaluate.summary(tmp_path, count_no_result=True)
    assert (v1["k"], v1["n"], v1["no_result"], v1["pct"]) == (1, 4, 2, 25.0)
    assert (v2["k"], v2["n"], v2["no_result"], v2["pct"]) == (0, 1, 1, 0.0)
    assert evaluate.main(["summary", str(tmp_path), "--count-no-result"]) == 0
    # the episode run again: its latest line counts
    with open(tmp_path / "episodes.jsonl", "a") as f:
        for x in lines[2:]:
            f.write(json.dumps(dict(x, ok=True, no_result=False, robot_s=90.0)) + "\n")
    assert [(r["k"], r["n"], r["no_result"]) for r in evaluate.summary(tmp_path)] == [
        (3, 4, 0),
        (1, 1, 0),
    ]
    assert evaluate.main(["summary", str(tmp_path)]) == 0


def test_an_episode_stopped_at_the_wall_clock_limit_is_a_failure(tmp_path, capsys):
    stopped = "stopped after 1800 s of wall time (a loop without robot commands?)"
    lines = [
        dict(label="v1_in_w0", seed=1, ok=True, robot_s=100.0),
        dict(label="v1_in_w0", seed=2, ok=False, wall_clock_limit=True, robot_s=None),
        # (a line written before such episodes were marked)
        dict(label="v1_in_w0", seed=3, ok=False, robot_s=None, ended=stopped),
        dict(label="v1_in_w0", seed=4, ok=False, no_result=True, robot_s=None),
    ]
    (tmp_path / "episodes.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    (row,) = evaluate.summary(tmp_path)
    assert (row["k"], row["n"], row["pct"]) == (1, 3, 33.3)
    assert (row["wall_clock_limit"], row["no_result"]) == (2, 1)
    # the crash alone keeps the evaluation open; without it the stops are reported and that is all
    assert evaluate.main(["summary", str(tmp_path)]) == 1
    (tmp_path / "episodes.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines[:3]))
    assert evaluate.main(["summary", str(tmp_path)]) == 0
    assert "2 episodes were stopped at the wall-clock limit" in capsys.readouterr().out


def real_runs(tmp_path, verdicts):
    """One run folder per verdict (None: a run without a result file)."""
    runs = []
    for k, v in enumerate(verdicts):
        d = tmp_path / f"r{k}"
        d.mkdir()
        runs.append(d)
        if v is not None:
            (d / "result.json").write_text(json.dumps(dict(verdict=v)))
    return runs


def test_real_counting_rule(tmp_path):
    verdicts = [dict(success=True), dict(success=False), dict(success=False, intervened=True), None]
    runs = real_runs(tmp_path, verdicts)
    a, b = evaluate.real(runs), evaluate.real(runs, "exclude")
    assert (a["success"], a["counted"], a["no_verdict"], a["intervened"]) == (1, 4, 1, 1) and a[
        "rate"
    ] == 25.0
    assert (b["success"], b["counted"], b["rate"]) == (1, 2, 50.0)


def test_the_operators_verdict_holds_over_the_intervention_flag(tmp_path):
    # (a run stopped by hand after it succeeded on its own: verdict success, intervened)
    verdicts = [
        dict(success=True, intervened=True),
        dict(success=False, intervened=True),
        dict(success=True),
        None,
    ]
    runs = real_runs(tmp_path, verdicts)
    a = evaluate.real(runs)
    assert (a["success"], a["counted"], a["rate"]) == (2, 4, 50.0)
    assert (a["intervened"], a["no_verdict"]) == (2, 1) and "verdict decides" in a["rule"]
    # left out only when that is asked for; the flag is reported either way
    b = evaluate.real(runs, "exclude")
    assert (b["success"], b["counted"], b["rate"]) == (1, 1, 100.0)
    assert (b["intervened"], b["no_verdict"]) == (2, 1) and "left out" in b["rule"]


def test_real_command_line(tmp_path, capsys):
    runs = [str(d) for d in real_runs(tmp_path, [dict(success=True, intervened=True), None])]
    assert evaluate.main(["real", *runs]) == 0
    assert json.loads(capsys.readouterr().out)["success"] == 1
    assert evaluate.main(["real", *runs, "--intervened", "exclude"]) == 0
    assert json.loads(capsys.readouterr().out)["counted"] == 0
