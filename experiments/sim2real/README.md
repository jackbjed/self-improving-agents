# Sim2Real: MuJoCo practice, a physical Franka Panda as the target

Two tasks, each a directory here. The accompanying project report covers insertion only (Section 4.1, Figs. 1(b),
2-4 and 8-10, Appendices A and B.1); the sweeping task's files are included, but its runs are not reported.

| task | `task.txt` (round 0) | `task_feedback.txt` (feedback rounds) | `real.yaml` (physical runs) |
|---|---|---|---|
| `insertion` | thread a cylinder onto a vertical stick (hole down to 1.5 mm wider than the stick) | adds: specialise to the real table and stand | task text, limits, verdict |
| `sweeping` | pick a sponge and sweep small objects into a marked target area | adds: make it reliable on the real robot | task text template (the operator names the objects), limits, verdict |

**What this needs.** The practice simulator models the lab's rig: its model and meshes come from the lab's own
checkouts (`assets/sim2real.yaml`, groups with `local:`; `sources:` in `configs/local.yaml`), whose redistribution is
not yet confirmed, so Sim2Real, the simulator included, runs only where those are available. Physical runs need the rig
itself (below). Sessions need the Claude Code CLI and a credential, as for Sim2Sim
([experiments/sim2sim/README.md](../sim2sim/README.md#setup)).

A round is one development session (`evo.sim2real.claude`), then physical evaluation of the frozen program
(`evo.sim2real.real.run`), then a feedback pack of the recorded episodes (`evo.sim2real.feedback`) for the next round.
Outputs go under `runs/` (gitignored). Below, `T=insertion` (or `sweeping`) and `R=runs/sim2real/$T`.

The agent's tools in a session: the file tools, confined to its workspace, and Bash with only the session's practice
command allowed (`--allowedTools`), as in the reported experiments. The report (Section 3) describes this as no other
shell access; the CLI may still run read-only commands such as `ls` without asking, which is why the Sim2Sim sessions
have no shell at all.

Each command below is marked: **PAID** (a Claude Code session), **[sim]** (simulation only), **[rig]** (uses the
rig's cameras and arm server, sends no motion) or **[ARM MOVES]**.

## EVO (editable simulator)

```bash
# PAID [sim] round 0: from nothing (the reported sessions: $50)
python -m evo.sim2real.claude run --ask "$(cat experiments/sim2real/$T/task.txt)" --out $R/evo_r0 --budget-usd 50

# [ARM MOVES] physical evaluation of the submitted program (operator present, E-stop at hand): "Physical runs" below
# feedback pack (reads recorded runs only): list the runs to return in $R/pack_r1/manifest.json, then
python -m evo.sim2real.feedback --manifest $R/pack_r1/manifest.json

# PAID [sim] round k: continues the previous session with the pack (the reported sessions: $25 a round)
python -m evo.sim2real.claude run --out $R/evo_r1 --continue-from $R/evo_r0 --feedback $R/pack_r1 \
    --ask "$(cat experiments/sim2real/$T/task_feedback.txt)" --budget-usd 25
```

`manifest.json` of a pack: `{"episodes": [{"name": "R1", "run": "runs/real/<run>", "version": 38}, ...]}`; the episode
names are what the agent sees.

## Physical runs

Hardware: a Franka Panda (the left arm of the rig; the right one parked) with fin-ray fingers, a RealSense D415 on the
table and one on the wrist, an NVIDIA GPU for SAM3, and an operator at the emergency stop. Software:

* on the arm's computer, the arm server `external/panda_twin/code/real/arm_server.py` (fetched; it drives the arm through
  [deoxys](https://github.com/UT-Austin-RPL/deoxys_control), with franka-interface and gripper-interface running);
* on this computer, the robot client environment (`scripts/setup_env.sh robot`, `python.robot` in
  `configs/local.yaml`), the files of `assets/real.yaml` (`scripts/fetch_assets.py`) and the SAM3 service.

Only `--backend robot` (the default) with `--mode live` moves the arm, and only after these checks: an
interactive terminal, the operator typing `LIVE`, and an arm server started with `--allow-motion`. `--mode dry` (the
default) sends no motion; `--backend sim` runs the simulated rig instead of the robot.

```bash
# [rig] cameras, arm server, SAM3
python -m evo.sim2real.real.run check
# [sim] a rehearsal on the simulated rig, in the session's task world (or --world W.py); the world's check gives the verdict
python -m evo.sim2real.real.run program --task $T --program $R/evo_r0/program.py --backend sim --mode live --seed 1
# [rig] dry: plans every move from the arm's state, sends nothing
python -m evo.sim2real.real.run program --task $T --program $R/evo_r0/program.py --mode dry
# [ARM MOVES] live: the operator types LIVE; the verdict is asked after
python -m evo.sim2real.real.run program --task $T --program $R/evo_r0/program.py --mode live --confirm-contact --depth-fps 1
# the runs and their verdicts (reads files only)
python -m evo.sim2real.real.run summary
```

Runs are written to `runs/real/`. `real.yaml` gives the text the program receives on the robot (for insertion: what
the reported session's task world's `goal()` returned; a new experiment sets it to its own task world's text, which every
practice episode prints as `# the world's own task: ...`, or passes `--instruction`), the program's time limit, the
rig's caps (robot time, trajectories) and the operator's verdict question. For sweeping, the operator names the
objects on the table: `--sponge COLOUR --pieces NAME --target "COLOUR paper|tape"`.

The robot's own safety limits are enforced outside the program: the rig's joint and workspace limits and the keep-out
box of the parked arm (every move is planned whole and refused if it would break one), the tool point above 10 mm,
guarded moves at 5 mm/s that stop on a force change, a safety stop at 35 N (the third ends the episode), and the
caps on robot time and trajectories.

## Baselines

* **Fixed simulator**: a feedback round that cannot write worlds; its result is judged in the previous session's task
  world. The same command as round k, with `--fixed-world`.
* **No simulator**: the agent writes the whole program from the robot's description, the task text and one real
  colour image per camera, with file tools only (it cannot run anything); each failed program is run on the robot
  and rewritten from its recorded episodes, up to `--rewrites` times:
  ```bash
  # PAID [ARM MOVES]: each program is run live on the robot
  python -m evo.sim2real.no_sim --tag ${T}_nosim --task $T --mode live --rewrites 2 -- --confirm-contact --depth-fps 1
  ```
  Records go to `runs/no_sim/`. For sweeping, the operator's names of the objects go after `--` too
  (`-- --sponge COLOUR --pieces NAME --target "COLOUR paper|tape" ...`). `--backend sim --mode live --seed N -- --world W.py`
  rehearses the loop on the simulated rig (PAID [sim]: the world's check stands in for the operator's verdict).

## Evaluation

```bash
# [sim] a program in a world on fresh seeds, judged by the world's own success(); with --session, every saved version
# (versions 0 to N) in each of the session's worlds K1, K2 (worlds/wNN.py), as in the report's Fig. 2
python -m evo.sim2real.evaluate sim --session $R/evo_r1 --versions 0-N --worlds K1,K2 --seeds 2001-2030 --out $R/matrix
python -m evo.sim2real.evaluate sim --program $R/evo_r1/program.py --world $R/evo_r1/worlds/wNN.py --seeds 2001-2030 --out $R/eval

# real-robot success of a set of recorded runs (reads files only), with the counting rule stated
python -m evo.sim2real.evaluate real runs/real/<run> ... --intervened fail
```

## The feedback protocol of this release (episodes only)

A feedback pack holds the recorded episodes as they are: the program's output (every command with its result and the
arm's measured tool position), each look's colour and depth images, the images the program showed, frames of both
videos, the operator's verdict and note, and a guide to reading these files (`evo/sim2real/prompts/guide.md`). It
holds **no text about the rig's behaviour**. The agent's brief keeps the robot's interface, its hardware configuration
and its safety limits.

Differences from the experiments in the report:

* In the reported feedback rounds (EVO, fixed simulator, and the no-simulator rewrites), the feedback also had
  platform documentation (Section 4.1, "Setup"): a description of the rig (`rig.md`: how the arm carries out guarded
  moves, the gripper's force, the timing), and in the EVO and fixed-simulator packs a line on each episode's setup and
  the arm server's record of its guarded lines. The protocol here is the episodes-only variant of those rounds (the
  same session texts, word for word, without the rig description), so runs made with this release follow a different
  protocol from the reported ones.
* The session texts are kept word for word, as the reported sessions were given them. Two passages mention what this
  release handles differently: images from `robot.ask` (not available here) and a simulated final evaluation (not run
  automatically here: `evo.sim2real.evaluate sim` runs it).
* The sessions here name the model explicitly (`claude-opus-5-5`, effort `xhigh`); the reported sessions used the
  CLI's alias `opus`, which resolved to that model (Claude Code 2.1.331).
