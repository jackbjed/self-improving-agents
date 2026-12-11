# Sim2Sim object pushing: EVO, EVO-MPC and Ada-EVO-MPC

Two ARX X5 arms in ManiSkill 3 have 100 s to push a flat letter-shaped object onto a marked area of the same letter
without grasping, lifting or pressing down on it; the object must lie flat, at rest and released, with both arms home,
covering the required share of the area for one second (`evo/sim2sim/push_object/judge.py`). The agent practises in
MuJoCo worlds of its own; programs are judged in ManiSkill. This is transfer between simulators, not to a robot.

Conditions: A (zero-shot), B (target feedback only), C (fixed starting world), EVO (editable world and practice), and
the two inference-time extensions of EVO, whose programs may query their own MuJoCo world while they run on the
target: **EVO-MPC** (the world's physical parameters fixed within an episode) and **Ada-EVO-MPC** (the program may
revise them online, e.g. by replaying executed pushes). Every developed condition receives target feedback.

| | standard | high precision |
|---|---|---|
| coverage the judge requires | 90 % | 95 % |
| target submissions × development scenes | 5 × 5 | 3 × 5 |
| sessions per developed condition | 1 (C added later, see below) | 2 |
| practice episodes, model budget | 300, $80 | 300, $80 |

The protocol is a setting of each configuration (`"protocol"`); the launcher and the evaluators export it to every
process they start (`EVO_PUSH_OBJECT_PROTOCOL`). Each MPC episode may use 4000 rollouts, 3000 simulated seconds and
600 s of world-model computing; the budget is checked when a simulation call starts.

## Contents

```
configs/<protocol>/base.json              A, B, C and EVO
configs/<protocol>/evo_mpc.json           EVO-MPC (the world model, dynamics locked within an episode)
configs/<protocol>/adaptive_evo_mpc.json  Ada-EVO-MPC (the world model, dynamics may change; adaptation text)
scenes/development/                       the development panel (submissions use the first 5) and the initial view
scenes/heldout/<protocol>/                the held-out sets: heldout_id (30), ood_dynamics, ood_geometry,
                                          ood_combinations (20 each)
scenes/stress/                            the exploratory stress test: hard (30) and hard_ext (20), both protocols
programs/                                 the evaluated programs and their worlds (below); MANIFEST.json
```

Scene sets were drawn with `evo/sim2sim/push_object/make_splits.py` (stress test: `make_hard.py --set hard|hard_ext`)
before any program was evaluated on them; each set's `manifest.json` records its draws and `panel_manifest.json` the
sha256 of every scene. The held-out sets ship as scene files only: the seeds they were drawn from are not published.
The stress sets can be regenerated from public seeds (`make_hard.py` derives them from the set's identifier; it
reproduces the published files byte for byte).
Development sessions see only `scenes/development` (their workspaces are created outside this repository, and the
agent's file tools are confined to the workspace); the held-out and stress sets are used only by the evaluators, which
ask for `--held-out` before running them.

## The evaluated programs

`programs/` holds every program evaluated in the paper, byte for byte as evaluated: the shared zero-shot program of
each protocol, and the final program of every development session, with the session's final world where it has one
(EVO's practice world; the MPC conditions' model world, which the program queries at run time). The starting world of
each protocol, built by a separate world-building session, is `programs/<protocol>/starting_world.py`, with the notes
that session left for the C and EVO sessions. These files were written by the coding agent (Claude Code) during the
development sessions; they are the experimental objects the paper analyses and are not formatted, linted or edited.
`MANIFEST.json` lists each file's sha256, protocol, condition and session. The standard protocol's C session
(`programs/standard/fixed_world/session_1`, session `C_1` of the standard protocol) was developed and evaluated after
the original standard results had been seen; it is not the high-precision `C_1`.

Evaluate one on a few development scenes (no model call; needs the SAM3 service and a GPU):

```bash
.venv/bin/python -I -m evo.world_model.evaluate \
    --program experiments/sim2sim/push_object/programs/high_precision/evo_mpc/session_1 \
    --config experiments/sim2sim/push_object/configs/high_precision/evo_mpc.json \
    --scenes experiments/sim2sim/push_object/scenes/development/dev --n 2 --out runs/push_object_dev
.venv/bin/python -I -m evo.world_model.aggregate runs/push_object_dev
```

Each episode's record (`OUT/<condition>/<session>/<variant>/ep_NN/`) holds `result.json` (the judge's verdict, robot
and wall-clock time, the world model's accounting), `output.txt` (every command, with the true positions),
`wm_log.jsonl` (every world-model request and predicted outcome), the object's true track and videos.

## The paper's evaluations

All commands take `--held-out` on held-out and stress sets, and `--jobs N` (episodes at once). Base conditions use
`base.json` and only the `final` variant.

```bash
P=experiments/sim2sim/push_object
EVAL=".venv/bin/python -I -m evo.world_model.evaluate --held-out"

# primary results: every program on the four held-out sets of its protocol, e.g.
$EVAL --program $P/programs/standard/evo/session_1 --config $P/configs/standard/base.json \
      --scenes $P/scenes/heldout/standard/heldout_id --out runs/po_eval/heldout_id

# execution-time ablations of an MPC program: without simulation (disabled); the framework's dynamics lock (locked)
$EVAL --program $P/programs/standard/ada_evo_mpc/session_1 --config $P/configs/standard/adaptive_evo_mpc.json \
      --scenes $P/scenes/heldout/standard/heldout_id --variants final disabled locked --out runs/po_eval/heldout_id

# the corrected adaptation ablation (physical parameters pinned at the world-model interface):
# nominal_fixed for the standard protocol, nominal_pinned for the high-precision one (evo/world_model/ablation.py)
$EVAL --program $P/programs/high_precision/ada_evo_mpc/session_1 --config $P/configs/high_precision/adaptive_evo_mpc.json \
      --scenes $P/scenes/heldout/high_precision/heldout_id --ablation nominal_pinned --out runs/po_eval_pinned/heldout_id

# the stress test (distractors and obstacles)
$EVAL --program $P/programs/high_precision/evo_mpc/session_2 --config $P/configs/high_precision/evo_mpc.json \
      --scenes $P/scenes/stress/hard --hard --out runs/po_eval_stress/hard

# Oracle-MPC (the program's simulations answered by a privileged copy of the target) and shadow runs (its own world
# answers; the oracle predicts the same candidates into a private log)
.venv/bin/python -I -m evo.world_model.oracle.evaluate --held-out \
      --program $P/programs/standard/evo_mpc/session_1 --config $P/configs/standard/evo_mpc.json \
      --scenes $P/scenes/heldout/standard/heldout_id --variants oracle shadow --out runs/po_eval/heldout_id
```

`oracle_locked` and `shadow_locked` run the standard Ada-EVO-MPC program with identification switched off by the
dynamics lock. The oracle's computing time is not charged to the program's budget, and its episodes may run 4800 s.

Prediction diagnostics, from evaluation folders that hold shadow runs:

```bash
.venv/bin/python -I -m evo.world_model.oracle.prediction_errors runs/po_eval   # errors of executed decisions
.venv/bin/python -I -m evo.world_model.oracle.ranking runs/po_eval             # candidate ranking and regret
```

The counterfactual comparison of initial and fitted parameters (`evo/world_model/oracle/counterfactual.py`) replays
recorded decision states from episodes rerun with `evo/world_model/oracle/visual_episode.py`.

**Failures.** An episode whose process fails or whose result cannot be accepted is a harness failure
(`harness_error.txt`), never a task failure; evaluations are rerun until none remain. An episode still running at its
wall-clock limit (900 s plus the 600 s world-model budget) is stopped and counted as a task failure. Because the
world-model budget is wall-clock time and some programs adapt their search to how long their calls take, episodes are
not reproducible run to run, and results depend on the machine's load.

## New development sessions

A session is a paid Claude Code run (`configs/local.yaml` names its credential; see the top-level README).

```bash
R=runs/po_hp_evo_mpc
.venv/bin/python -I -m evo.world_model.launch prepare --root $R --config $P/configs/high_precision/evo_mpc.json
.venv/bin/python -I -m evo.world_model.launch init    --root $R --starting-artifacts   # the published A program and world
.venv/bin/python -I -m evo.world_model.launch run     --root $R --cond D --name EVO_MPC_3
.venv/bin/python -I -m evo.world_model.evaluate --held-out --root $R --sessions EVO_MPC_3 \
    --scenes $P/scenes/heldout/high_precision/heldout_id --variants final disabled --out runs/po_eval_new
```

`--cond D` with `evo_mpc.json` or `adaptive_evo_mpc.json` runs EVO-MPC or Ada-EVO-MPC; with `base.json` it runs EVO,
and `--cond B` or `--cond C` the other conditions. Without `--starting-artifacts`, `init` writes a new zero-shot program
and starting world in two more paid sessions. The stand-in `EVO_CLAUDE_CMD=$PWD/tests/sim2sim/fake_claude.py` runs the
whole path without a model.

## Recomputing the reported numbers

`results/` holds per-episode and per-session summaries of the completed evaluations and the script that regenerates
the paper's object-pushing tables from them; see `results/README.md`.
