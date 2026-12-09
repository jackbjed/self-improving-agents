"""Metrics: Wilson intervals, the summary of simulated episodes, and the counting rule of real
runs."""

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


def test_real_counting_rule(tmp_path):
    verdicts = [dict(success=True), dict(success=False), dict(success=False, intervened=True), None]
    runs = []
    for k, v in enumerate(verdicts):
        d = tmp_path / f"r{k}"
        d.mkdir()
        runs.append(d)
        if v is not None:
            (d / "result.json").write_text(json.dumps(dict(verdict=v)))
    a, b = evaluate.real(runs, "fail"), evaluate.real(runs, "exclude")
    assert (a["success"], a["counted"], a["no_verdict"], a["intervened"]) == (1, 4, 1, 1) and a[
        "rate"
    ] == 25.0
    assert (b["success"], b["counted"], b["rate"]) == (1, 2, 50.0)
