# EVO: Self-Improving Embodied Agents With Evolving Worlds

The code of the accompanying project report, *EVO: Self-Improving Embodied Agents With Evolving Worlds*, by Jack B.
Jedlicki (CS 2823r course project, Harvard University; not publicly released). Sections, figures and tables cited
below are the report's.

EVO is an agentic system in which a coding agent improves a robot skill by revising both the **skill program** and the
**simulated practice worlds** it tests the program in, using sparse execution feedback from a target: a physical robot
(Sim2Real) or another simulator (Sim2Sim). There are no demonstrations and no model-weight updates.

```
           inner loop (one development session)                     outer loop (between sessions)
  ┌──────────────────────────────────────────────────────┐
  │ coding agent ──write program / world──► practice      │   final submit     ┌──────────────────┐
  │ (Claude Code,   ◄──results, images,──── (MuJoCo, the  │ ─────────────────► │ target: frozen   │
  │  headless)        true state, verdict    agent's      │                    │ program on the   │
  │                                          worlds)      │ ◄───────────────── │ robot / ManiSkill│
  └──────────────────────────────────────────────────────┘  recorded episodes └──────────────────┘
```

* A **program** is one Python file, `run(robot, task)`, using only the robot's cameras and the arm's measurements. The
  same file runs in practice and on the target, in a sandbox (no network, no files, restricted imports).
* A **world** is restricted Python too: it builds the scene (objects, their geometry, mass and friction; the cameras'
  noise and calibration error), can change how the robot the program sees behaves, and can set its own task text and
  success check. Worlds are seeded, so every episode can be replayed.
* The agent runs in an isolated, headless Claude Code session: file tools confined to its workspace, and the session's
  command (Sim2Sim: an MCP tool, with no shell; Sim2Real, as in the reported experiments: a Bash tool allowed only that
  command, though the CLI may still run read-only commands such as `ls`). A launcher outside the agent enforces the
  budget and the wall-clock limit.

## Repository

```
evo/
  config.py           machine settings (configs/local.yaml)
  claude_code.py      the Claude Code CLI shared by the launchers: its command line, credential and version, the
                      workspace check, the prices
  services.py         the GPU services; sam3_server.py: the text-prompted SAM3 service
  sandbox.py          the program sandbox (bubblewrap); segmentation.py: robot.segment's client
  program_check.py    the syntax check of agent-written programs and worlds (imports, names, attributes)
  sim2real/           the practice simulator (sim/), development sessions (session.py, claude.py, prompts/), feedback
                      packs (feedback.py), physical runs (real/), the no-simulator baseline (no_sim.py), evaluate.py
  sim2sim/            MuJoCo practice and the ManiSkill 3 target (sweep_blocks), conditions A-F and B-1000 (launch.py),
                      held-out evaluation (evaluate.py) and aggregation (aggregate.py)
experiments/          per experiment: task texts, settings, scene sets, and the commands (README.md)
configs/              local.example.yaml (machine settings), services.yaml
assets/               manifests of the files fetched into external/ (not redistributed)
envs/                 requirements of the separate environments (SAM3, ManiSkill, asset conversion, robot client);
                      locks/: every package of a clean installation
scripts/              setup_env.sh (environments), fetch_assets.py (external files)
tests/
```

## What is public

| part | runs from public sources | also needs |
|---|---|---|
| Sim2Sim: every condition, evaluation, aggregation | yes | a Claude Code credential for the sessions |
| Sim2Real: practice simulator, sessions, simulated evaluation, the example below | no | the lab's rig model (see below) |
| Sim2Real: physical runs | no | the lab's rig, its arm server and files |

The Sim2Real files listed in `assets/*.yaml` with `local:` (the rig's model and meshes, its depth-camera model and
kinematic limits, the real-robot client) belong to the lab's own projects and are not yet cleared for redistribution:
`scripts/fetch_assets.py` copies them from local checkouts named in `configs/local.yaml` (`sources:`). Sim2Sim uses none
of them. Third-party material: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Requirements

* Linux with [bubblewrap](https://github.com/containers/bubblewrap) (`bwrap`, unprivileged user namespaces) for the
  program sandbox, `ffmpeg`, `python3`, and [uv](https://docs.astral.sh/uv/) to create the environments.
* An NVIDIA GPU, with a driver for CUDA 12.8 (the SAM3 environment's PyTorch wheels) and Vulkan (ManiSkill's SAPIEN
  renderer); MuJoCo renders with EGL.
* About 20 GB of disk: the environments (mostly PyTorch and CUDA wheels, under `.uv/`), the assets, the SAM3 weights.
* The SAM3 weights: [`facebook/sam3`](https://huggingface.co/facebook/sam3) is gated (accept its terms on Hugging Face).
* Only for development sessions, the one paid part: the [Claude Code](https://docs.claude.com/en/docs/claude-code) CLI
  and a file holding a credential, named in `configs/local.yaml`: a subscription token (`claude setup-token`) or an
  Anthropic API key. The experiments used `claude-opus-5-5` at effort `xhigh` (Claude Code 2.1.331). The sessions'
  command line (`evo/claude_code.py`) is written for that version's flags: the launchers say so at the start when
  another version is installed, and each session's record holds the version the CLI reported.

## Installation

From the repository root:

```bash
scripts/setup_env.sh                              # .venv: Python 3.11, MuJoCo 2.3.7, this package, the test tools
scripts/setup_env.sh maniskill                    # envs/.maniskill: the Sim2Sim target (ManiSkill 3)
scripts/setup_env.sh usd                          # envs/.usd: converting RoboDojo's assets
scripts/setup_env.sh sam3                         # envs/.sam3: the SAM3 service
cp configs/local.example.yaml configs/local.yaml  # GPU, workspaces, credential file: the defaults suit one GPU

# public assets (MuJoCo Menagerie, RoboDojo) into external/, at pinned revisions; the lab-only groups are skipped
.venv/bin/python scripts/fetch_assets.py
envs/.usd/bin/python evo/sim2sim/sweep_blocks/extract_assets.py --robodojo external/sim2sim/robodojo
envs/.maniskill/bin/python -m evo.sim2sim.sweep_blocks.looks --make-textures
.venv/bin/python -m evo.sim2sim.x5.build

# the SAM3 text service (programs call robot.segment)
envs/.sam3/bin/hf auth login
envs/.sam3/bin/hf download facebook/sam3 --revision 3c879f39826c281e95690f02c7821c4de09afae7
.venv/bin/python -m evo.services start sam3_text  # (stop sam3_text, status)
```

The experiments' READMEs write `python` for `.venv/bin/python` (or activate `.venv`).

`pyproject.toml` and `envs/*.txt` pin the direct dependencies at the versions the experiments ran with; the packages
those depend on are resolved at installation. `envs/locks/` lists every package of a clean installation made on
2026-12-08, the one this release's tests were run with (it is not a record of the experiments' environments).
`scripts/setup_env.sh NAME --locked` (`core` for `.venv`) installs exactly those versions.

## Quickstart: a Sim2Sim pipeline test (no model calls)

This checks that the installation and the execution pipeline work. It evaluates no learned or agent-written policy,
and its numbers say nothing about EVO.

```bash
# the target simulator: the scripted sweeping reference on the example scene (it reads the true state; it is the
# harness's solvability check, never given to an agent)
envs/.maniskill/bin/python -m evo.sim2sim.sweep_blocks.reference_sweep experiments/sim2sim/sweep_blocks/scenes/example/ep_00.json

# the whole pipeline, with Claude Code replaced by a scripted stand-in (no model call, no credential)
export EVO_CLAUDE_CMD=$PWD/tests/sim2sim/fake_claude.py
.venv/bin/python -m evo.sim2sim.launch prepare  --root runs/quickstart --config experiments/sim2sim/sweep_blocks/configs/main.json
.venv/bin/python -m evo.sim2sim.launch init     --root runs/quickstart
.venv/bin/python -m evo.sim2sim.launch run      --root runs/quickstart --cond D
.venv/bin/python -m evo.sim2sim.launch evaluate --root runs/quickstart --splits ood_appearance
.venv/bin/python -m evo.sim2sim.aggregate runs/quickstart --out runs/quickstart/table
unset EVO_CLAUDE_CMD
```

About a minute on one GPU. The first command runs a scripted controller that reads the simulator's true state (the
harness's solvability check, never given to an agent); it prints `"solved": true`. The rest runs the launcher with a
scripted stand-in for Claude Code, which plays every session the same way (one world saved and checked, one practice
episode, one submission to the target, then `finish`) and writes a fixed placeholder program that moves one arm and
does not attempt the task: the table's 0 successes are expected. The test shows that every stage runs and leaves the
records a real session leaves: `runs/quickstart/sessions/D/` (see
[experiments/sim2sim/README.md](experiments/sim2sim/README.md#what-a-session-record-holds)). Without `EVO_CLAUDE_CMD`,
`init` and `run` start real, paid sessions.

## Experiments

* [Sim2Sim](experiments/sim2sim/README.md): sweep_blocks with two ARX X5 arms; MuJoCo practice, ManiSkill 3 target;
  conditions A, B, C, EVO, E, F and B-1000; held-out evaluation and aggregation.
* [Sim2Real](experiments/sim2real/README.md): insertion and sweeping on a Franka Panda; EVO, the fixed-simulator and
  no-simulator baselines; the feedback protocol of this release and how it differs from the report's.

A Sim2Real example in simulation, with no model involved (it needs the lab's rig model, so it does not run from public
sources): a hand-written world (a block to push) and a program that pushes it, on six seeded episodes.

```bash
.venv/bin/python -m evo.sim2real.evaluate sim --program experiments/sim2real/example/program.py \
    --world experiments/sim2real/example/world.py --seeds 1-6 --out runs/example
# runs/example/summary.json: 6/6; runs/example/program_in_world/s1 .. s6/: result.json (the world's verdict),
# output.txt (every robot command, with the true positions), final.jpg
```

## This release and the reported experiments

The code, settings, task texts, prompts and frozen scene sets are those of the reported experiments, with these
differences:

* **Sim2Real feedback is episodes-only.** A feedback pack holds the recorded episodes and a guide to reading them. In
  the reported feedback rounds the agent also received platform documentation on the rig's controller and hardware
  (Section 4.1, "Setup"); that text is not part of this release, so Sim2Real runs made with it follow a variant of the
  reported protocol ([details](experiments/sim2real/README.md#the-feedback-protocol-of-this-release-episodes-only)).
* **Sim2Real sweeping** is included; the report covers insertion only.
* **SAM3** is served by this repository's `evo/sam3_server.py`, not the server the experiments used; on the requests
  checked, their masks and scores were bit-identical.
* **The session texts** are kept word for word, including two Sim2Real passages about features this release handles
  differently (`robot.ask` images; a simulated final evaluation, which is not run automatically here).
* **The model** is named explicitly (`claude-opus-5-5`, effort `xhigh`); the reported sessions used the CLI's alias,
  which resolved to it.
* **Evaluation records** made with this release carry a new evaluator hash, so they are never mixed up with archived
  ones.
* **Sim2Sim session records**: the audit of an agent's tool calls (`audit` in a session's `manifest.json`: what they
  named outside the workspace) also lists Glob patterns that can match outside it, where it used to look at path
  arguments only. A session's record no longer has the `fpractice/` folder and the `fpractice` counter of its
  `state.json`: nothing ever wrote to either.
* **`evaluate real`** (Sim2Real) counts real-robot runs as it did: the operator's verdict decides, also for a run
  marked as intervened, and a run without a verdict is a failure. Its default option was named `--intervened fail`
  and its rule read as if every intervention made a failure; the option is now `--intervened count|exclude` and the
  rule's text says what is counted.
* **The code was formatted and its long functions split** for this release. Programs, agents and records get what
  they got before, with one visible trace: where an episode's output shows a traceback through the platform's own
  code (a world whose scene cannot be built, a task that raises), its frames name the new functions.

Corrections made after the reported experiments. They change how results are counted or what code is accepted, so
numbers made with this release are not counted the way the report's were; the report's numbers were not recomputed
(the records are not in this repository).

* **A harness failure is not a task failure.** An episode that gave no judged result of its own execution through no
  doing of the program (a crashed process, a result not accepted as this execution's, the SAM3 service not answering)
  used to count as a failure of the program. Now it is marked, kept out of every rate, and reported; an evaluation
  holding one is invalid, is never reused, makes the command exit with status 1 and is refused by the aggregation.
  Flags count such episodes as failures when that is wanted (`--count-harness-failures`, `--count-no-result`). An
  episode whose program was still running at the wall-clock limit is counted as before, as a failure of the program;
  it is now recorded in a class of its own, apart from harness failures and from the robot-time limit. Sim2Sim:
  [evaluation and aggregation](experiments/sim2sim/README.md#evaluation-and-aggregation); Sim2Real:
  [evaluation](experiments/sim2real/README.md#evaluation).
* **Sim2Sim aggregation** states the number of runs behind every cell, gives no standard deviation for one run, and
  makes no table from a `--select` name that matches no run or from runs evaluated on different numbers of episodes.
  It used to average whatever it found.
* **The SAM3 service is required at the start** of `launch init`, `run` and `evaluate` and of every episode runner.
  Programs call `robot.segment`; without the service their episodes used to end as ordinary failures.
* **One syntax check** (`evo/program_check.py`) serves both experiments. Sim2Real's had drifted behind Sim2Sim's: it
  now also refuses rebinding `self` or `cls`, attributes named `os`, `sys`, `subprocess`, `builtins`, `importlib` or
  `ctypes`, and string constants that are dunder names (`"__main__"` included). Both now apply the attribute rules to
  names imported with `from ... import` (`from numpy import load` is refused). The rules' text given to the agent is
  unchanged. A program the reported sessions wrote could in principle be refused now; the shipped programs and worlds
  are not.
* **A Sim2Real world's camera settings.** The agent's brief lets a world set a depth parameter for all cameras, or
  for one of them. A world that set the same parameter at both levels passed the scene check and then could not be
  built: every episode in it ended with `the world's scene could not be built: TypeError: dict() got multiple values
  for keyword argument ...`. Now the camera's own value holds. Worlds that set a parameter at one level only are
  built as before.

## Reproducing the results

**The procedure, from scratch.** Every reported condition can be launched, evaluated and aggregated with the commands
in the experiments' READMEs: Sim2Sim from public sources, Sim2Real with the lab's files and rig and the episodes-only
feedback above. New sessions write new programs: the model's sampling makes each session different, so a reproduction
gives new numbers, to be compared with the report's as distributions over runs (Table 1 gives means and standard
deviations over one to four runs per condition). Only the sessions use a paid model.

**The historical numbers.** This repository holds no recorded sessions, programs, episodes or results. The report's
numbers come from archived records kept outside it, and none of them has been reproduced from scratch with this
release: no paid session was run in preparing it. Given an archived final program, `python -m evo.sim2sim.evaluate`
re-runs its held-out Sim2Sim episodes, which are deterministic (with the SAM3 caveat in
[experiments/sim2sim/README.md](experiments/sim2sim/README.md#evaluation-and-aggregation)). Physical Sim2Real results
can only be re-measured on the rig.

## Tests

```bash
.venv/bin/python -m pytest
```

Tests marked `gpu` need bubblewrap and an NVIDIA GPU, `sam3` the running SAM3 service, `lab` the lab's internal files;
the Sim2Sim simulator tests also need the ManiSkill environment and converted assets. Tests whose requirements are
missing are skipped and say why (`pytest -rs`). No test calls a model: the sessions are played by scripted stand-ins for
the Claude Code CLI (`tests/*/fake_claude.py`, through `EVO_CLAUDE_CMD`) that use the real launchers, sandboxes and
simulators.

What the tests do not cover: no test runs a paid session or the physical robot, and no program in the tests solves a
task from camera images (the scripted sweeping reference reads the true state). The Sim2Real simulator and session
tests need the lab's rig model, so from public sources only the Sim2Sim tests and the Sim2Real tests of counting,
feedback packs, the scene and world rules and the syntax check run. The tests that start a session make the agents'
workspaces under the temporary directory, where the launchers' workspace check applies: they fail if that directory
lies in a tree with a `.claude` folder or an instruction file such as `CLAUDE.md` (set `TMPDIR` elsewhere).

This repository has no licence yet.
