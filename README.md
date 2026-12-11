# EVO: Evolving World Models for Embodied Self-Improvement

The code of the project report *EVO: Evolving World Models for Embodied Self-Improvement* (Jack B. Jedlicki).

EVO is a framework in which a coding agent improves a robot skill by revising both the **skill program** and the
**simulated practice worlds** it tests the program in, using sparse execution feedback from a target: a physical robot
(Sim2Real) or another simulator (Sim2Sim). There are no demonstrations and no model-weight updates. Two extensions keep
the agent's world at execution time:

* **EVO-MPC**: the program may query its own MuJoCo world while it runs on the target, simulating candidate actions
  before executing one (model-predictive control with an agent-written simulator); the world's physics are fixed within
  an episode.
* **Ada-EVO-MPC**: as EVO-MPC, but the program may also revise the world's physical parameters online, e.g. by
  replaying executed actions under candidate frictions.

```
        inner loop: one development session                          outer loop: between rounds
  ┌───────────────────────────────────────────────────────┐
  │ coding agent ──writes program, world──► practice       │  submission    ┌──────────────────────────┐
  │ (Claude Code,  ◄──results, images,────── (MuJoCo, the   │ ─────────────► │ target: the frozen        │
  │  headless)       true state, verdict     agent's worlds)│ ◄───────────── │ program on the robot or   │
  └───────────────────────────────────────────────────────┘  recorded       │ in ManiSkill (EVO-MPC:    │
                                                              episodes       │ + its own world model)    │
                                                                             └──────────────────────────┘
```

A **program** is one Python file, `run(robot, task)`, that uses only the robot's cameras and the arms' measurements;
the same file runs in practice and on the target, in a sandbox (no network, no files, restricted imports). A **world**
is restricted Python too: it builds the scene (objects, geometry, mass, friction, camera noise) and may define its own
task and success check. The agent runs in an isolated, headless Claude Code session whose file tools are confined to
its workspace; a launcher outside the agent enforces the budget and the time limit.

## Experiments

| Experiment | Report | Code | Commands |
|---|---|---|---|
| Sim2Sim object pushing: EVO, EVO-MPC, Ada-EVO-MPC, Oracle-MPC, ablations, stress test, prediction diagnostics; standard (90 %) and high-precision (95 %) protocols | §3.2–3.3, §4.2–4.4, App. A, D–G | `evo/sim2sim/push_object/`, `evo/world_model/` | [experiments/sim2sim/push_object](experiments/sim2sim/push_object/README.md) |
| Sim2Sim sweeping (RoboDojo `sweep_blocks`), conditions A–F and B-1000 | §4.1, App. B | `evo/sim2sim/` | [experiments/sim2sim](experiments/sim2sim/README.md) |
| Sim2Real insertion on a Franka Panda: EVO, fixed-simulator and no-simulator baselines | §4.1, App. C | `evo/sim2real/` | [experiments/sim2real](experiments/sim2real/README.md) |

The object-pushing experiments can be run, evaluated and recomputed from public sources (below). Sweeping runs from
public sources too. Sim2Real needs the lab's rig model and robot.

## Installation

Linux with [bubblewrap](https://github.com/containers/bubblewrap) (`bwrap`, unprivileged user namespaces) for the
program sandbox, `ffmpeg`, `python3` and [uv](https://docs.astral.sh/uv/); an NVIDIA GPU with a driver for CUDA 12.8 and
Vulkan (ManiSkill's renderer); about 20 GB of disk. The SAM3 weights ([`facebook/sam3`](https://huggingface.co/facebook/sam3))
are gated: accept their terms on Hugging Face first. From the repository root:

```bash
scripts/setup_env.sh                              # .venv: Python 3.11, MuJoCo 2.3.7, this package, the test tools
scripts/setup_env.sh maniskill                    # envs/.maniskill: the Sim2Sim target (ManiSkill 3)
scripts/setup_env.sh usd                          # envs/.usd: converting RoboDojo's assets (once)
scripts/setup_env.sh sam3                         # envs/.sam3: the SAM3 segmentation service
cp configs/local.example.yaml configs/local.yaml  # interpreters, GPU, workspaces, credential file

# public assets (MuJoCo Menagerie, RoboDojo) into external/, at pinned revisions; the lab-only groups are skipped
.venv/bin/python scripts/fetch_assets.py
envs/.usd/bin/python evo/sim2sim/sweep_blocks/extract_assets.py --robodojo external/sim2sim/robodojo
envs/.maniskill/bin/python -m evo.sim2sim.sweep_blocks.looks --make-textures
.venv/bin/python -m evo.sim2sim.x5.build

envs/.sam3/bin/hf auth login
envs/.sam3/bin/hf download facebook/sam3 --revision 3c879f39826c281e95690f02c7821c4de09afae7
.venv/bin/python -m evo.services start sam3_text  # programs call robot.segment (stop: ... stop sam3_text)
```

`scripts/setup_env.sh NAME --locked` (`core` for `.venv`) installs exactly the package versions in `envs/locks/`, the
ones the object-pushing experiments ran with (apart from three utility packages: hf-xet, jedi, parso).
Development sessions (the only paid part) also need the [Claude Code](https://docs.claude.com/en/docs/claude-code) CLI
and a credential file named in `configs/local.yaml`; the experiments used `claude-opus-5-5` at effort `xhigh` with
Claude Code 2.1.331. Nothing else here calls a model.

## Quickstart: a frozen EVO-MPC controller

The high-precision EVO-MPC controller of session 1, as evaluated in the report, on two development scenes: the program
runs on the ManiSkill target and queries its own MuJoCo world model before each push. No model call; a few minutes on
one GPU.

```bash
P=experiments/sim2sim/push_object
.venv/bin/python -I -m evo.world_model.evaluate \
    --program $P/programs/high_precision/evo_mpc/session_1 --config $P/configs/high_precision/evo_mpc.json \
    --scenes $P/scenes/development/dev --n 2 --variants final disabled --out runs/quickstart
.venv/bin/python -I -m evo.world_model.aggregate runs/quickstart
```

`final` runs the controller with its world model, `disabled` with every world-model call raising (its analytical
fallback). Each episode's folder holds the judge's verdict (`result.json`), every robot command and world-model call
with the true object positions (`output.txt`), the world model's predictions (`wm_log.jsonl`) and videos.

A lighter check of the development pipeline, with Claude Code replaced by a scripted stand-in that plays every session
the same way (it writes a placeholder program, so 0 successes are expected):

```bash
export EVO_CLAUDE_CMD=$PWD/tests/sim2sim/fake_claude.py
.venv/bin/python -m evo.sim2sim.launch prepare  --root runs/pipeline --config experiments/sim2sim/sweep_blocks/configs/main.json
.venv/bin/python -m evo.sim2sim.launch init     --root runs/pipeline
.venv/bin/python -m evo.sim2sim.launch run      --root runs/pipeline --cond D
unset EVO_CLAUDE_CMD
```

## Evaluating the generated programs

`experiments/sim2sim/push_object/programs/` holds every object-pushing program the report evaluates (17: the shared
zero-shot program and the final program of each development session, per protocol; the standard protocol's C session
was added after its other results had been seen), with their worlds and a manifest of hashes, protocols, conditions and
sessions. They were written by the coding agent during the development sessions and
are kept byte for byte as evaluated: they are experimental artifacts, excluded from this repository's formatting and
lint checks. The [object-pushing README](experiments/sim2sim/push_object/README.md) gives the commands for every
evaluation variant (without simulation, the dynamics lock, the pinned-parameter ablations, the stress test, Oracle-MPC
and shadow runs).

## Recomputing the results

Three levels, with different requirements:

1. **Running a frozen controller** (above): any machine with the installation; episodes are not bit-reproducible
   (below).
2. **Reproducing the procedure**: new development sessions with the same configurations, starting artifacts and scene
   sets (`evo.world_model.launch`, `evo.sim2sim.launch`); each session writes a new program, so results are new draws,
   to be compared with the report's as distributions over sessions.
3. **Recomputing the reported numbers**: the object-pushing tables are regenerated from per-episode summaries of the
   completed evaluations in `experiments/sim2sim/push_object/results/`, without sessions or GPU evaluations. The
   historical sweeping and insertion records are not part of this repository.

## Repository

```
evo/
  config.py, services.py, sandbox.py, segmentation.py, sam3_server.py, program_check.py, claude_code.py
                      machine settings, GPU services, the program sandbox, SAM3, the syntax check, the Claude Code CLI
  sim2sim/            MuJoCo practice and the ManiSkill 3 target: launcher, sessions, conditions, evaluation;
    sweep_blocks/     the sweeping task
    push_object/      the object-pushing task: scenes, judge, agent-facing texts, the stress-test variant
  world_model/        EVO-MPC and Ada-EVO-MPC: the world-model server and client, the session adapter, episodes with
                      the world model, evaluation variants and ablations;
    oracle/           Oracle-MPC, shadow runs and the prediction diagnostics (evaluation only)
  sim2real/           the practice simulator, sessions, feedback packs, physical runs, the no-simulator baseline
experiments/          per experiment: configurations, scene sets, agent-facing texts, frozen programs, commands
configs/  assets/  envs/  scripts/  tests/
```

## Reproducibility and limitations

* The world-model budget is wall-clock time (600 s of computing per episode, checked when a call starts), and several
  generated controllers adapt their search to how long their calls take. Episodes are therefore not reproducible run to
  run, and success can depend on the machine's load; the report's evaluations ran on a shared 64-core workstation.
* The object-pushing experiments were run with an earlier arrangement of this code: two experiment trees that imported
  this package (`evo`) at commit 711953f and added the task, the world model and the evaluation code, which now live in
  `evo/sim2sim/push_object/` and `evo/world_model/`. Everything an agent or a controller reads (programs, worlds,
  prompts, documents, scenes) is byte-identical to what those experiments used, the configurations hold the same
  settings (the standard ones list only the held-out splits that were evaluated), and recorded world-model calls and
  re-run episodes of the frozen controllers give the same results with this code as with the earlier one, up to the
  load dependence above.
* The sweeping and insertion code was released after those experiments, with the differences listed
  [below](#sweeping-and-insertion-this-release-and-the-reported-experiments); their reported numbers were not recomputed
  with this release, and their records are not in it.
* EVO-MPC and Ada-EVO-MPC reach evo's Sim2Sim launcher through a run-time adapter (`evo/world_model/adapter.py`) that
  replaces a few `evo.sim2sim` functions inside the world-model processes, not through extension points of
  `evo.sim2sim`.
* SAM3 is gated, ManiSkill needs Vulkan, and Sim2Real needs the lab's files (`assets/*.yaml` groups with `local:`),
  which are not redistributed.

## Sweeping and insertion: this release and the reported experiments

For the sweeping and insertion experiments, the code, settings, task texts, prompts and frozen scene sets are those
of the reported experiments, with the differences below. Their numbers were not recomputed with this release, and their
records are not in this repository. (The object-pushing experiments are described above and in their own README.)

**Protocol and dependencies**

* **Sim2Real feedback.** The released implementation uses
  execution episodes as feedback. The reported experiments
  additionally included platform documentation describing
  the robot's controller and hardware.
  [Feedback protocol](experiments/sim2real/README.md#the-feedback-protocol-of-this-release-episodes-only).
* **Sim2Real sweeping** is included; the report covers insertion only.
* **The session texts** are kept word for word, including two Sim2Real passages about features this release handles
  differently (`robot.ask` images; a simulated final evaluation, which is not run automatically here).
* **The model** is named explicitly (`claude-opus-5-5`, effort `xhigh`); the reported sessions used the CLI's alias,
  which resolved to it.
* **SAM3** is served by this repository's `evo/sam3_server.py`, not the server the experiments used; on the requests
  checked, masks and scores were bit-identical.

**Evaluation.** These corrections were made after the reported experiments, so rates made with this release are not
counted exactly as the report's were.

* **A harness failure is not a task failure.** An episode with no judged result through no doing of the program (a
  crashed process, a result not accepted as this execution's, the SAM3 service not answering) used to count as a
  failure of the program. It is now kept out of every rate and reported, and its evaluation is invalid: never reused,
  exit status 1, refused by the aggregation. `--count-harness-failures` and `--count-no-result` count such episodes
  as failures instead. Sim2Sim's launcher and episode runners also check at their start that the SAM3 service
  answers. An episode still running at the wall-clock limit remains a failure of the program, in a class of its own.
  Details: [Sim2Sim](experiments/sim2sim/README.md#evaluation-and-aggregation),
  [Sim2Real](experiments/sim2real/README.md#evaluation).
* **Sim2Sim aggregation** gives the number of runs behind every cell and no standard deviation for a single run. It
  makes no table from runs evaluated on different numbers of episodes, from a root given twice, or from a `--select`
  file naming a run that was not found, a name that more than one run carries, or the same run twice in a group. It
  used to average whatever it found.
* **Real-robot runs**, by contrast, are counted as before: the operator's verdict decides, also for a run marked as
  intervened, and a run without a verdict is a failure. The option `--intervened fail` is now
  `--intervened count|exclude`.

**Agent-written code and records**

* **The syntax check** is stricter. Sim2Real's now also refuses rebinding `self` or `cls`, attributes named `os`,
  `sys`, `subprocess`, `builtins`, `importlib` or `ctypes`, and string constants that are dunder names (`"__main__"`
  included); both experiments now apply the attribute rules to names imported with `from ... import`. The rules'
  text given to the agent is unchanged. A program written in a reported session could in principle be refused now;
  the shipped programs and worlds are not.
* **Sim2Real world cameras.** A world that set the same depth parameter for all cameras and for a single camera, as
  the agent's brief allows, could not be built. The camera's own value now holds.
* **Records.** Evaluation records carry a new evaluator hash, so they are never mixed up with archived ones. A
  Sim2Sim session's audit of its agent's tool calls now also lists Glob patterns that can match outside the
  workspace.

## Tests

```bash
.venv/bin/python -m pytest          # -rs: why a test was skipped
```

Tests marked `gpu` need bubblewrap and an NVIDIA GPU, `sam3` the running SAM3 service, `lab` the lab's files. No test
calls a model: sessions are played by scripted stand-ins for the Claude Code CLI (`tests/*/fake_claude.py`).

## Acknowledgments and provenance

The Sim2Sim target builds on RoboDojo's `sweep_blocks` task and assets and on ManiSkill 3; the practice simulator on
MuJoCo and MuJoCo Menagerie; segmentation on SAM3. Third-party material and its licences:
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Claude Code (Opus 5.5 and Fable 5.2) were used to assist with code generation.

## Licence

Apache License 2.0 ([LICENSE](LICENSE)), copyright 2026 Jack B. Jedlicki. Third-party material keeps its own licences
and notices ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
