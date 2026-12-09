"""Held-out results across runs (aggregate.py), on made-up records."""

import json
import subprocess
import sys

import pytest

from evo import config
from evo.sim2sim import aggregate

EPISODES = dict(test_id=30, ood_appearance=10, ood_mirrored=30, ood_dimensions=10, ood_physics=10)


def root(tmp_path, name, results, episodes=EPISODES, harness_failures=0):
    """results: {session: (condition, {split: successes}, total_usd)}; a session is evaluated on
    the splits its successes name (all of `episodes` if it names none)."""
    R = tmp_path / name
    summary = {}
    for s, (cond, ok, usd) in results.items():
        d = R / "sessions" / s
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(
            json.dumps(
                dict(
                    condition=cond,
                    cost=dict(total_usd=usd),
                    wall_s=600.0,
                    practice_episodes=100,
                    validation_jobs=10,
                    target_interactions=25,
                )
            )
        )
        if ok is None:  # (a session that was not evaluated)
            continue
        summary[s] = dict(
            splits={
                k: dict(
                    successes=ok.get(k, 0),
                    episodes=n,
                    endings=dict(harness_failure=harness_failures),
                    valid=harness_failures == 0,
                )
                for k, n in episodes.items()
            }
        )
    (R / "final_eval").mkdir(parents=True)
    (R / "final_eval" / "summary.json").write_text(json.dumps(summary))
    return R


def test_means_and_standard_deviations_over_runs(tmp_path):
    a = root(
        tmp_path,
        "a",
        {
            "D": ("D", dict(test_id=15, ood_appearance=5, ood_mirrored=1), 30.0),
            "B": ("B", {}, 10.0),
        },
    )
    b = root(
        tmp_path, "b", {"D_2": ("D", dict(test_id=21, ood_appearance=5, ood_mirrored=9), 34.0)}
    )
    t = aggregate.table(aggregate.runs([str(a), str(b)]))
    assert t["D"]["runs"] == ["a/D", "b/D_2"]
    assert t["D"]["id"] == dict(mean=60.0, sd=14.1, n=2, episodes=30)  # 50 % and 70 %
    # 21/70 and 35/70: 30 % and 50 %
    assert t["D"]["overall"] == dict(mean=40.0, sd=14.1, n=2, episodes=70)
    assert t["D"]["cost_usd"] == dict(mean=32.0, sd=2.8, n=2)


def test_one_run_has_no_standard_deviation(tmp_path):
    a = root(tmp_path, "a", {"B": ("B", dict(test_id=3), 10.0)})
    t = aggregate.table(aggregate.runs([str(a)]))
    assert t["B"]["id"] == dict(mean=10.0, sd=None, n=1, episodes=30)
    row = aggregate.markdown(t).splitlines()[2]
    assert "| 10.0 (n=1) |" in row and "±" not in row


def test_a_run_that_was_not_evaluated_is_not_in_the_rates(tmp_path):
    """A cell says how many runs it is over: the group has two runs, its rates are of one."""
    a = root(tmp_path, "a", {"D": ("D", dict(test_id=15), 30.0), "D_2": ("D", None, 50.0)})
    t = aggregate.table(aggregate.runs([str(a)]))
    assert t["D"]["runs"] == ["a/D", "a/D_2"]
    assert t["D"]["id"] == dict(mean=50.0, sd=None, n=1, episodes=30)
    assert t["D"]["cost_usd"] == dict(mean=40.0, sd=14.1, n=2)
    row = aggregate.markdown(t).splitlines()[2]
    assert row.startswith("| D | 2 |") and "50.0 (n=1)" in row and "40.0 ± 14.1 (n=2)" in row


def test_the_headers_give_the_episodes_of_the_records(tmp_path):
    small = dict(test_id=5, ood_appearance=5, ood_mirrored=5)
    a = root(tmp_path, "a", {"B": ("B", dict(test_id=3), 10.0)}, episodes=small)
    header = aggregate.markdown(aggregate.table(aggregate.runs([str(a)]))).splitlines()[0]
    assert "overall (15)" in header and "ID (5)" in header and "| stress |" in header


def test_runs_evaluated_on_different_numbers_of_episodes_are_refused(tmp_path):
    a = root(tmp_path, "a", {"B": ("B", dict(test_id=3), 10.0)})
    b = root(tmp_path, "b", {"B": ("B", dict(test_id=3), 10.0)}, episodes=dict(test_id=5))
    with pytest.raises(aggregate.Refused, match="different numbers of episodes.*column id"):
        aggregate.table(aggregate.runs([str(a), str(b)]))


def test_an_evaluation_with_harness_failures_is_refused(tmp_path):
    """Episodes that ended on a failure of the harness are not failures of the program: no rate is
    made of them."""
    a = root(tmp_path, "a", {"B": ("B", dict(test_id=3), 10.0)})
    b = root(tmp_path, "b", {"D": ("D", {}, 10.0)}, harness_failures=10)
    with pytest.raises(aggregate.Refused, match="b/D test_id: 10 of 30 episodes"):
        aggregate.table(aggregate.runs([str(a), str(b)]))
    p = subprocess.run(
        [sys.executable, "-m", "evo.sim2sim.aggregate", str(a), str(b), "--out", tmp_path / "out"],
        capture_output=True,
        text=True,
        cwd=config.ROOT,
    )
    assert p.returncode == 1 and "invalid evaluations" in p.stderr
    assert not (tmp_path / "out").exists()
    # counted as failures only when that is asked for, and then the table says so
    t = aggregate.table(aggregate.runs([str(a), str(b)]), count_harness_failures=True)
    assert t["D"]["id"]["mean"] == 0.0 and t["D"]["harness_failures"] == 50
    assert t["B"]["harness_failures"] == 0
    assert "counted as failures: D: 50." in aggregate.markdown(t)


def test_labels_and_an_explicit_selection(tmp_path):
    a = root(tmp_path, "a", {"B": ("B", dict(test_id=3), 10.0)})
    b = root(tmp_path, "b", {"B": ("B", dict(test_id=18), 40.0)})
    t = aggregate.table(aggregate.runs([str(a), f"{b}=B-1000"]))
    assert set(t) == {"B", "B-1000"} and t["B-1000"]["id"]["mean"] == 60.0
    sel = aggregate.table(aggregate.runs([str(a), f"{b}=B-1000"]), select={"chosen": ["B-1000/B"]})
    assert list(sel) == ["chosen"] and sel["chosen"]["runs"] == ["B-1000/B"]


def test_a_selected_run_that_does_not_exist_is_refused(tmp_path):
    a = root(tmp_path, "a", {"B": ("B", dict(test_id=3), 10.0)})
    with pytest.raises(aggregate.Refused, match="not found: a/D, b/B"):
        aggregate.table(aggregate.runs([str(a)]), select={"chosen": ["a/B", "b/B"], "x": ["a/D"]})


def test_a_run_listed_twice_in_a_selected_group_is_refused(tmp_path):
    """A run is counted once in a group; it may be in several groups."""
    a = root(tmp_path, "a", {"B": ("B", dict(test_id=3), 10.0), "D": ("D", dict(test_id=18), 30.0)})
    rs = aggregate.runs([str(a)])
    with pytest.raises(aggregate.Refused, match="more than once in a group: a/B in chosen"):
        aggregate.table(rs, select={"chosen": ["a/B", "a/D", "a/B"], "other": ["a/D"]})
    t = aggregate.table(rs, select={"both": ["a/B", "a/D"], "one": ["a/B"]})
    assert t["both"]["runs"] == ["a/B", "a/D"] and t["one"]["runs"] == ["a/B"]
    assert t["both"]["id"] == dict(mean=35.0, sd=35.4, n=2, episodes=30)  # 10 % and 60 %


def test_a_selected_name_that_two_runs_carry_is_refused(tmp_path):
    """Two roots whose folders have one name hold runs of one name: --select cannot tell which is
    meant, until the roots are given labels that differ."""
    x = root(
        tmp_path / "x", "a", {"B": ("B", dict(test_id=3), 10.0), "D": ("D", dict(test_id=15), 30.0)}
    )
    y = root(tmp_path / "y", "a", {"B": ("B", dict(test_id=18), 40.0)})
    rs = aggregate.runs([str(x), str(y)])
    with pytest.raises(aggregate.Refused, match="more than one root holds: a/B") as e:
        aggregate.table(rs, select={"chosen": ["a/B"]})
    assert str(x) in str(e.value) and str(y) in str(e.value)
    # a name that one run carries is still taken, and without --select every run is counted once
    assert aggregate.table(rs, select={"chosen": ["a/D"]})["chosen"]["runs"] == ["a/D"]
    assert aggregate.table(rs)["B"]["id"] == dict(mean=35.0, sd=35.4, n=2, episodes=30)
    labelled = aggregate.runs([f"{x}=first", f"{y}=second"])
    t = aggregate.table(labelled, select={"chosen": ["first/B", "second/B"]})
    assert t["chosen"]["runs"] == ["first/B", "second/B"]
    assert t["chosen"]["id"] == dict(mean=35.0, sd=35.4, n=2, episodes=30)  # 10 % and 60 %
    # one label for two roots makes one group of them, and names --select cannot use
    same = aggregate.runs([f"{x}=L", f"{y}=L"])
    assert aggregate.table(same)["L"]["runs"] == ["L/B", "L/D", "L/B"]
    with pytest.raises(aggregate.Refused, match="more than one root holds: L/B"):
        aggregate.table(same, select={"chosen": ["L/B"]})


def test_a_root_given_twice_is_refused(tmp_path):
    """Its runs would be counted twice, whatever the spelling of its path or its label."""
    a = root(tmp_path, "a", {"B": ("B", dict(test_id=3), 10.0)})
    for again in (str(a), f"{a}/", f"{a}=B-1000", str(tmp_path / "b" / ".." / "a")):
        with pytest.raises(aggregate.Refused, match="given more than once"):
            aggregate.runs([str(a), again])
    p = subprocess.run(
        [sys.executable, "-m", "evo.sim2sim.aggregate", str(a), str(a), "--out", tmp_path / "out"],
        capture_output=True,
        text=True,
        cwd=config.ROOT,
    )
    assert p.returncode == 1 and "given more than once" in p.stderr
    assert not (tmp_path / "out").exists()
