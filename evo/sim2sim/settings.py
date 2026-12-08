"""The experiments' settings (the machine's are evo.config). The defaults are the report's main setting (Table 1: 5
submissions x 5 development scenes, $80, 300 practice episodes); a JSON file given with --config overrides any of them
(experiments/sim2sim/sweep_blocks/configs/), and every session's manifest records the values it ran with."""
import copy
import json
from pathlib import Path

DEFAULTS = dict(
    model="claude-opus-5-5", effort="xhigh",
    # $ of API-equivalent model usage: A (the zero-shot program), the shared world's construction, one cap per session
    budget_usd=dict(A=20.0, build=30.0, B=80.0, C=80.0, D=80.0, E=80.0, F=80.0),
    max_hours=dict(A=3.0, build=3.0, B=10.0, C=10.0, D=10.0, E=10.0, F=10.0),
    # the simulator allowance of C, D, E (MuJoCo) and F (the target simulator): EVERY episode started counts one, whatever
    # its outcome: a practice episode, and a scene checked by validate_world / validate_scene. The world's builder has
    # its own, for checks only.
    practice_episode_cap=300,
    build_validation_cap=40,
    target_submissions=5,                # B, C, D, F: at most this many submissions (rounds) ...
    submission_scenes=dict(B=5, C=5, D=5, F=5),   # ... each on the FIRST n scenes of the frozen development panel, in its order
    target_panel=20,                     # the development panel's size
    checkpoints_usd=[2, 5, 10, 20, 30, 40, 50, 60, 70, 80],
    practice_jobs=6, target_jobs=6,      # episodes run at the same time
    observation=dict(colour="640x480 RGB, the head camera and both wrist cameras",
                     depth="ideal simulator depth: exact, no noise, no holes, no near limit; nan where no surface is seen",
                     calibration="exact camera poses"),
    # the final evaluation's splits (episodes); the ood_* splits are made from in-distribution scenes by task.OOD
    splits=dict(test_id=30, ood_appearance=10, ood_dimensions=10, ood_physics=10, ood_mirrored=30),
    # base seeds of drawn scene sets (prepare --draw): the development panel, the example of the look, the test splits
    seeds=dict(example=40001, dev=41000, test_id=45000, ood=46000),
    nudges=2,                            # times a session that stopped without finishing is asked to go on
)


def scenes(cfg, cond):
    """How many development scenes one target submission of a condition runs (the first n of the frozen panel)."""
    return int((cfg.get("submission_scenes") or {}).get(cond, cfg["target_panel"]))


def load(path=None):
    c = copy.deepcopy(DEFAULTS)
    if path:
        for k, v in json.loads(Path(path).read_text()).items():
            if k.startswith("_"):                                   # (a description of the file: not a setting)
                continue
            if isinstance(v, dict) and isinstance(c.get(k), dict):
                c[k].update(v)
            else:
                c[k] = v
    return c
