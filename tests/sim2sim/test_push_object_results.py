"""The object-pushing results (experiments/sim2sim/push_object/results): the statistics, the scoring
rules and the published counts."""

import importlib.util
import sys

import pytest
from scipy.stats import binomtest, wilcoxon

from evo import config

RESULTS = config.EXPERIMENTS / "sim2sim" / "push_object" / "results"
DATA = RESULTS / "data"


def _load(name):
    """The results folder's scripts are standalone (run as files), so they are loaded by path."""
    spec = importlib.util.spec_from_file_location(name, RESULTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # (its dataclasses look their module up)
    spec.loader.exec_module(module)
    return module


T = _load("push_object_tables")


@pytest.fixture(scope="module")
def results() -> T.Results:
    return T.Results(T.Episode.from_row(r) for r in T.read_csv(DATA / "episodes.csv"))


def test_exact_mcnemar_small_cases():
    assert T.exact_p(0, 0) == 1.0
    assert T.exact_p(0, 5) == pytest.approx(2 / 32)
    assert T.exact_p(1, 4) == T.exact_p(4, 1) == pytest.approx(2 * 6 / 32)
    assert T.exact_p(3, 3) == 1.0
    for b in range(12):
        for c in range(12):
            if b + c:
                assert T.exact_p(b, c) == pytest.approx(binomtest(b, b + c).pvalue)


def test_signed_rank_drops_zero_differences():
    nonzero = [(-1) ** i * (i + 1) * 0.5 + 0.3 for i in range(60)]
    assert T.signed_rank_p(nonzero + [0.0] * 5) == pytest.approx(wilcoxon(nonzero).pvalue)
    assert T.signed_rank_p([0.0, 0.0]) is None


def test_wall_clock_stop_counts_as_failure(results):
    run = results.run("high_precision", "AEVO_MPC_2", "stress")
    stopped = [e for e in run.values() if e.wall_clock_stop]
    assert [e.scene for e in stopped] == ["hard/ep_05"]
    assert not stopped[0].solved() and stopped[0].robot_s is None
    assert T.count(run) == (17, 50)
    assert T.count(results.run("high_precision", "AEVO_MPC_2", "stress_pinned")) == (20, 50)


def test_incomplete_runs_have_no_count(results):
    shadow = results.run("high_precision", "EVO_MPC_1", variant="shadow")  # in-distribution only
    assert len(shadow) == 30 and T.count(shadow) is None
    oracle = results.run("high_precision", "EVO_MPC_1", variant="oracle")
    assert T.count({s: e for s, e in oracle.items() if s.startswith("test_id/")}) is None
    assert T.mean_rate([(65, 90), None]) is None


PRIMARY = {  # successes of 90 per frozen program (primary scenes)
    "standard": dict(A_1=42, B_1r=75, C_1=88, EVO_1r=88, EVO_MPC_1r=72, AEVO_MPC_1r=84),
    "high_precision": dict(
        A_1=0,
        B_1=68,
        B_2=63,
        C_1=50,
        C_2=73,
        EVO_1=76,
        EVO_2=33,
        EVO_MPC_1=65,
        EVO_MPC_2=43,
        AEVO_MPC_1=76,
        AEVO_MPC_2=44,
    ),
}
ABLATIONS = {  # (protocol, session, evaluation, variant): successes of 90, ablations
    ("standard", "EVO_MPC_1r", "primary", "disabled"): 69,
    ("standard", "EVO_MPC_1r", "primary", "oracle"): 79,
    ("standard", "AEVO_MPC_1r", "primary", "disabled"): 82,
    ("standard", "AEVO_MPC_1r", "pinned", "final"): 84,
    ("standard", "AEVO_MPC_1r", "primary", "oracle_locked"): 86,
    ("high_precision", "EVO_MPC_1", "primary", "disabled"): 43,
    ("high_precision", "EVO_MPC_2", "primary", "disabled"): 4,
    ("high_precision", "EVO_MPC_1", "primary", "oracle"): 83,  # 60 of its 90 scenes added post hoc
    ("high_precision", "EVO_MPC_2", "primary", "oracle"): 36,
    ("high_precision", "AEVO_MPC_1", "primary", "disabled"): 80,
    ("high_precision", "AEVO_MPC_2", "primary", "disabled"): 53,
    ("high_precision", "AEVO_MPC_1", "pinned", "final"): 72,
    ("high_precision", "AEVO_MPC_2", "pinned", "final"): 51,
}


def test_primary_successes_per_program(results):
    for protocol, programs in PRIMARY.items():
        assert {s for p, _, s in results.sessions if p == protocol} == set(programs)
        for session, successes in programs.items():
            assert T.count(results.run(protocol, session)) == (successes, 90)


def test_ablation_successes(results):
    for key, successes in ABLATIONS.items():
        assert T.count(results.run(*key)) == (successes, 90)


def test_paired_comparison_with_the_oracle(results):
    p = T.paired(
        results.run("standard", "EVO_MPC_1r"),
        results.run("standard", "EVO_MPC_1r", variant="oracle"),
    )
    assert (p.scenes, p.discordant, p.joint) == (90, (4, 11), 68)
    assert p.robot[0] == pytest.approx(-7.40)
    strict = T.paired(
        results.run("standard", "EVO_MPC_1r"),
        results.run("standard", "EVO_MPC_1r", variant="oracle"),
        strict=True,
    )
    assert strict.discordant == (4, 15) and strict.mcnemar_p == pytest.approx(0.0192, abs=1e-4)


@pytest.mark.parametrize(
    "session,discordant,joint,p",
    [("EVO_MPC_1", (3, 21), 62, 4650 / 2**24), ("EVO_MPC_2", (20, 13), 23, 0.2962)],
)
def test_high_precision_paired_comparison_with_the_oracle(results, session, discordant, joint, p):
    c = T.paired(
        results.run("high_precision", session),
        results.run("high_precision", session, variant="oracle"),
    )
    assert (c.scenes, c.discordant, c.joint) == (90, discordant, joint)
    assert c.mcnemar_p == pytest.approx(p, abs=1e-4)


def test_standard_c_session_is_its_own_session(results):
    """The standard protocol's C session (added after the original standard results); the
    high-precision C_1 is another session."""
    primary, stress = results.run("standard", "C_1"), results.run("standard", "C_1", "stress")
    splits = ("test_id", "ood_dynamics", "ood_geometry", "ood_combinations")
    assert [T.count(primary, s) for s in splits] == [(30, 30), (20, 20), (18, 20), (20, 20)]
    assert T.count(primary) == (88, 90)
    assert [T.count(stress, s) for s in ("hard", "hard_ext")] == [(22, 30), (13, 20)]
    assert T.count(stress) == (35, 50)
    assert T.count(results.run("high_precision", "C_1")) == (50, 90)
    sessions = {(r["protocol"], r["session"]): r for r in T.read_csv(DATA / "sessions.csv")}
    c = sessions["standard", "C_1"]
    assert (c["condition"], float(c["cost_usd"])) == ("C", 27.79324)
    assert int(c["practice_episodes"]) == 215
    assert (int(c["target_submissions"]), int(c["target_episodes"])) == (5, 25)
    assert c["program_sha256"] != sessions["high_precision", "C_1"]["program_sha256"]


def test_strict_scoring_fails_over_budget_successes(results):
    run = results.run("standard", "EVO_MPC_1r")
    assert sum(e.budget_overrun for e in run.values()) == 5
    assert T.count(run, strict=True) == (68, 90)
