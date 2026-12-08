# Sim2Sim: sweeping in MuJoCo, judged in ManiSkill

The agent practises in MuJoCo (worlds of its own) and its programs are judged in ManiSkill 3: RoboDojo's
`sweep_blocks` task, two ARX X5 arms that must sweep three blocks into a dustpan with a brush in 40 s. This is transfer
between simulators, not to a physical robot (the accompanying project report: Section 4.2, Appendix B.2, Figs.
5-7 and 11-15, Tables 1 and 2). Code: `evo/sim2sim/`; the report's scene sets and settings: `sweep_blocks/`.

The conditions (the report's Table 2):

| Condition | Practice | Target feedback | May revise |
|---|---|---|---|
| A, zero-shot | none (file tools only) | none | the program once |
| B, target feedback only | none | 5 submissions x 5 development scenes | program |
| C, fixed inferred world | the shared MuJoCo world, fixed | 5 x 5 | program |
| D (EVO), editable world | the shared MuJoCo world | 5 x 5 | program, world, its scenes and self-check |
| E, no target feedback | the shared MuJoCo world | none | program, world, its scenes and self-check |
| F, oracle simulator | the target simulator itself, scenes from a generator | 5 x 5 | program, practice scenes and self-check |
| B-1000 | none | up to 1000 submissions x 5 | program |

C, D, E and F have 300 simulator episodes (practice episodes and scene checks together). Every developing session
has $80 of API-equivalent model use and 10 h. A ($20) writes the zero-shot program that B to F start from; a separate
builder session ($30, 40 world checks) writes the shared practice world from the same look. F practises in the target
simulator, so it is an oracle reference, not a target-interaction-matched comparison (up to 325 target-simulator
episodes against 25). A root with one run of each of B to F costs at most $450 and 56 h of sessions, A and the
world builder included.

## Setup

The top-level README's installation covers all of Sim2Sim, from public sources:

1. **The ManiSkill environment** (`envs/.maniskill`, `python.maniskill` in `configs/local.yaml`), with this package
   installed into it so that the harness can start `python -m evo.sim2sim.target_run` there.
2. **RoboDojo's assets** (Apache-2.0, not redistributed here): downloaded at the dataset revision the experiments used,
   converted for ManiSkill (in the `usd` environment), the table textures drawn, the robot model built. The conversion
   reproduces the experiments' files byte for byte (`tests/sim2sim/test_assets.py`).
3. **For the development sessions** (the only paid part): the Claude Code CLI and a credential file named in
   `configs/local.yaml`: `secrets.claude_oauth_token_file` (a subscription's token, `claude setup-token`) or
   `secrets.anthropic_api_key_file` (an API key). Sessions run with no shell: their file tools are confined to a
   workspace under `workspaces`, and their one other tool is the session's command (an MCP server,
   `evo/sim2sim/mcp_server.py`).

The top-level README's quickstart checks the target simulator with the scripted reference and runs the launcher's
commands below with a stand-in for the CLI, at no cost.

## Running the experiment

Every command is `python -m evo.sim2sim.launch CMD --root ROOT ...`. A root holds one initialization (the zero-shot
program and the shared world) and any number of runs of B to F; `--config` given to `prepare` is kept in the root.

```bash
C=experiments/sim2sim/sweep_blocks/configs/main.json
python -m evo.sim2sim.launch prepare --root runs/sim2sim/r1 --config $C    # no model: scene sets, the look, the documents
python -m evo.sim2sim.launch init    --root runs/sim2sim/r1                # PAID: A's program ($20), the shared world ($30)
python -m evo.sim2sim.launch run     --root runs/sim2sim/r1 --cond A       # no model: A's result is that program
python -m evo.sim2sim.launch run     --root runs/sim2sim/r1 --cond B       # PAID, $80 each
python -m evo.sim2sim.launch run     --root runs/sim2sim/r1 --cond C
python -m evo.sim2sim.launch run     --root runs/sim2sim/r1 --cond D       # EVO
python -m evo.sim2sim.launch run     --root runs/sim2sim/r1 --cond E
python -m evo.sim2sim.launch run     --root runs/sim2sim/r1 --cond F
python -m evo.sim2sim.launch run     --root runs/sim2sim/r1 --cond D --name D_2     # another run from the same initialization
python -m evo.sim2sim.launch evaluate --root runs/sim2sim/r1               # no model: every session's final program, held out
```

- **B-1000**: a root prepared with `experiments/sim2sim/sweep_blocks/configs/b1000.json` and initialized with
  `init --init-from runs/sim2sim/r1` (the same zero-shot program and world, no model call), then `run --cond B`.
- **Repeating A** means a new zero-shot program: a new root (`prepare`, `init`).
- **Empty-view initialization** (the report's "empty world" rows of Table 1 and Fig. 11, left: the builder sees the
  cell with nothing on the table; its text says so):
  `init --empty-view --program-from runs/sim2sim/r1` in a new root, then `run --cond C|D|E`. With 20 submissions
  (the report's Figs. 14 and 15): prepare that root with `experiments/sim2sim/sweep_blocks/configs/sub20.json`.
- `init --step A` / `--step world` run the two initialization sessions separately.

A session stops at its budget or time limit, or when its agent calls `finish`; its latest program is then its result.
Nothing of the held-out evaluation ever reaches a session.

## Evaluation and aggregation

`launch evaluate` runs each final program on the five held-out splits (`sweep_blocks/scenes/`: test_id 30 in
distribution; ood_appearance 10 unseen tables; ood_mirrored 30 mirrored layouts; ood_dimensions and ood_physics 10
each, the stress test). Every record is bound to the hashes of the program, the evaluator (the episode runner's code,
the assets, the simulator's package versions, the segmentation service's configuration) and the scene set, and is
never written over. Target episodes are deterministic: the same program, evaluator and scenes give the same episodes.
(A program that calls `robot.segment` depends on SAM3, which in bf16 on a shared GPU can return a slightly different
mask in rare cases.)

```bash
python -m evo.sim2sim.aggregate runs/sim2sim/r1 runs/sim2sim/r2 runs/sim2sim/b1000=B-1000 --out runs/sim2sim/table
```

prints, per condition, the columns of the report's Table 1: the success rates as mean ± sample standard deviation over
runs (overall: ID, OOD-visual and
OOD-spatial, 70 scenes; the stress splits apart), the cost, the session's wall time and its practice episodes. Every
run found is counted unless `--select FILE.json` names the runs of each group.

Any program on any scene set, and new sets from any seeds:

```bash
python -m evo.sim2sim.scenes --out runs/sim2sim/sets/id_50000 --n 30 --seed 50000 [--kind ood_mirrored]
python -m evo.sim2sim.evaluate --program P.py --scenes runs/sim2sim/sets/id_50000 --out runs/sim2sim/eval [--sensitivity]
```

`--sensitivity` replays every success with its contacts recorded: two named analyses (settled-and-resting;
no-robot-contact, i.e. brush-only) reported next to the judge's count, never in its place.
`launch prepare --draw` makes a root's development and held-out sets from the config's `seeds` instead of copying the
report's.

## What a session record holds

`ROOT/sessions/NAME/`: `prompt.md` (the system text and first message), `versions/` and `worlds/` (every program and
world saved, with diffs), `practice/` and `validation/` (every practice episode and world check), `rounds/round_k/`
(every submission: the frozen program and world, the exact payload returned, the agent's notes at that moment),
`revisions.jsonl`, `checkpoints/usd_X/`, `claude/` (every CLI invocation, its stream and a transcript),
`workspace_final/`, `final/` and `manifest.json` (costs, counts, allowances, the code's commit, the evaluator's hash).
The evaluator's own records of each submission are in `ROOT/private/`, outside every workspace.

## Limitations

- Practice worlds are built from primitive shapes only (no meshes); the target's dustpan and brush are meshes.
- The development and held-out scenes are a narrow family (the dustpan near the middle, its mouth towards +x, three
  cubes in front of it), each kept only if a scripted sweeping reference solves it. Only `ood_mirrored` has the brush
  on the right; no development scene does.
- The judge is RoboDojo's success test plus two conditions (no block ever gripped; both grippers open). A block counts
  as inside by its position seen from above, and success is declared the first instant all conditions hold.
- Episodes whose program calls `robot.segment` are reproducible only as far as SAM3 is (see Evaluation).
- Costs are the CLI's own totals: API-equivalent figures on a subscription, charges with an API key.
