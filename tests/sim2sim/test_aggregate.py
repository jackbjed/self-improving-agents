"""Held-out results across runs (aggregate.py), on made-up records."""

import json

from evo.sim2sim import aggregate


def root(tmp_path, name, results):
    """results: {session: (condition, {split: successes}, total_usd)}"""
    R = tmp_path / name
    episodes = dict(
        test_id=30, ood_appearance=10, ood_mirrored=30, ood_dimensions=10, ood_physics=10
    )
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
        summary[s] = dict(
            splits={k: dict(successes=ok.get(k, 0), episodes=n) for k, n in episodes.items()}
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
    assert t["D"]["id"] == dict(mean=60.0, sd=14.1, n=2)  # 50 % and 70 %
    assert t["D"]["overall"] == dict(mean=40.0, sd=14.1, n=2)  # 21/70 and 35/70: 30 % and 50 %
    assert (
        t["D"]["cost_usd"]["mean"] == 32.0
        and t["B"]["overall"]["n"] == 1
        and t["B"]["overall"]["sd"] == 0.0
    )


def test_labels_and_an_explicit_selection(tmp_path):
    a = root(tmp_path, "a", {"B": ("B", dict(test_id=3), 10.0)})
    b = root(tmp_path, "b", {"B": ("B", dict(test_id=18), 40.0)})
    t = aggregate.table(aggregate.runs([str(a), f"{b}=B-1000"]))
    assert set(t) == {"B", "B-1000"} and t["B-1000"]["id"]["mean"] == 60.0
    sel = aggregate.table(aggregate.runs([str(a), f"{b}=B-1000"]), select={"chosen": ["B-1000/B"]})
    assert list(sel) == ["chosen"] and sel["chosen"]["runs"] == ["B-1000/B"]
