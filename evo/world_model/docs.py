"""The text that a session WITH the world model gets in addition to condition D's (EVO's) text: one block appended to the system text, and docs/world_model.md in its workspace. It says what the API
does and what it costs; it says nothing about how to use it, whether to use it, or about the task.
A matched session WITHOUT the world model gets condition D's text exactly."""

BLOCK = """
THE WORLD MODEL AND PREDICTIVE CONTROL (this session). While it runs, your program has a predictive simulator: a
practice world of yours, in which it can set up the scene as it estimates it, with the robot as it is at that moment,
and simulate candidate actions or action sequences, each from the same state, without moving the robot. It is there
in practice episodes, in target submissions and in the final evaluation. Which world: in a practice episode, the
practice world the episode runs in; in a target submission and in the final evaluation, your latest saved world (kept
with the submission, and with the final program). Develop your program as a PREDICTIVE CONTROLLER that uses it: one
program (run(robot, task), as always, with no other help while it runs) that, as often as it needs, estimates the
current scene from what the cameras and the arms show, sets up its simulator from that estimate, generates candidate
actions or action sequences (by enumeration, perturbation, sampling, optimization or any other way you choose; around
a nominal plan of its own if you like), simulates them, scores the predicted outcomes by its own measure, executes the
most promising first part, observes the result and plans again. How it estimates, what it proposes, how it scores,
how far ahead it looks, how often it replans and when simulating is worth its cost are yours to decide. The calls,
their results, what the simulator is given and what it costs per episode: docs/world_model.md.
EVALUATION SETTINGS: the final evaluation also runs your final program with the simulator switched off
(robot.wm_available() then says so, and every other world-model call raises){adapt_off}, and with your initial world
w0 as its model world, to measure what they add. In each of these your program should still do the task as well as it
can. You can practise in them: practice ... --world-model off{adapt_opt}, and practice --world 0."""

DOC = """# The world model: a practice world of yours as a simulator for your program, while it runs

Your program's `robot` has five more calls. They run your MODEL WORLD (a world file of yours, the same format as
your practice worlds: docs/worlds.md) in a simulator of its own, the practice simulator (the same robot, cameras,
commands, timing and units as in practice). The real robot does not move and robot time does not pass while they
run.

Which world: in a practice episode, the practice world the episode runs in; in a target submission and in the final
evaluation, your latest saved world (kept with the submission, and with the final program).

What the simulator is given: your model world's file; what your program passes in these calls; and the robot's own
state at the moment of the call: the joint positions the arms measure, the joint and gripper targets last commanded,
and the episode's robot time. Nothing else: it is never given the true state, the scene, the physics or the judge
of the episode (practice or target).

## The calls

robot.wm_reset(objects=None, estimate=None, absent="keep", settle_s=0.0) -> state
    Sets the simulator's state, from which wm_simulate starts:
    - the model world's things as its scene(scene, rng) builds them with seed 0;
    - or, if you pass estimate= (any JSON-like value) and your model world defines
      model(estimate, scene, rng) -> scene (the same form of result as scene()), the things as model() builds them
      from your estimate;
    - then each body named in objects is placed: {"w_name": {"pos": [x, y, z] (mm, table frame, of the body's
      origin), and optionally "yaw_deg": a (its frame turned by a about +z), "quat": [w, x, y, z] or "rot": 3x3}}
      (only bodies with a free joint, directly in <worldbody>); absent="park" puts every other free body away from
      the table (on the floor, out of reach), "keep" leaves them as built;
    - the arms and grippers as the robot is now (measured joint positions; the last commanded targets held);
    - settle_s: then this much simulated time passes with the robot holding still.
    Returns the state: bodies {name: pos, quat, rot, touching {robot, others}, held (arm or None), speed_mm_s},
    penetration_mm (pairs of things that overlap by more than 2 mm), physical (False if any overlap exceeds 5 mm:
    then every candidate simulated from this state has ok False), things (the names), robot_time_s.

robot.wm_simulate(candidates, horizon_s=10.0, settle_s=0.0, record="end", frames=(), world_check=True)
    -> [one result per candidate]
    Each candidate is a list of commands, each [name, *args] (as you would call them: ["move", "right", [x, y, z],
    approach_dir, closing_dir, stop_on_contact], ["set_gripper", "left", 0], ["turn", ...], ["home", "right"],
    ["wait", 0.5]) or {"name": ..., "args": [...], "kwargs": {...}}. Only move, turn, home, set_gripper and wait
    can be simulated. Every candidate starts from the SAME state (the last wm_reset), in its own copy, and is
    simulated until its commands are done, or its horizon_s of simulated time is used up, or the episode's robot
    time would be. settle_s: simulated time added after the commands (the robot holding still).
    A result: ok (False: the simulation failed or became unstable (a thing moving faster than 5 m/s), its start
    state was not physical, or a command raised an error (its arguments): its prediction is not to be trusted; a
    move the robot refuses, as it would refuse it on the robot, is not an error: see results and refused), ended ("end" | "horizon" | "episode time" | "unstable" | "error"), error,
    results (each command's result, as the robot returns it), refused (how many moves were refused), sim_s,
    bodies (as in the state, at the end), arms {left, right: tcp_mm, approach_dir, closing_dir, opening_mm},
    gripped {body: {arm, at_s}} (a body squeezed between the two fingers of a gripper for three actions running),
    world_success (your model world's success(state) at the end, if it defines one: its `start` is the reset
    state), trace (record="each": every body's position after each command), frames (cameras named in frames:
    their Frame at the end, as robot.look gives), wall_s.

robot.wm_actions(since_s=0.0, until_s=None) -> {since_s, until_s, actions}: the joint-target actions the robot executed
    in this episode between those robot times (14 numbers each, one per 40 ms action: left arm's 6 joint targets
    (rad), left gripper 0 (closed) .. 1 (open), right arm's 6, right gripper). A candidate command ["actions",
    [[14 numbers], ...]] replays such actions exactly. With wm_reset(..., at_s=t) the robot is set as it was at
    robot time t of this episode (its measured joints then, the targets it held), instead of as it is now.

robot.wm_available() -> {simulation, dynamics_adaptation}: whether this episode's world model can be used at all, and
    whether its dynamics may change within the episode. It never raises (every other call raises when the simulator
    is switched off).

robot.wm_state() -> the state set by the last wm_reset.
robot.wm_stats() -> what this episode's world model has used and its budget.
robot.wm_note(info) -> True: keeps `info` (any JSON-like value: your scores, your choice, why) in the episode's
    record, for whoever reads the run. A program that selects among simulated candidates may note each decision as
    {"decision": {"candidates": n, "chosen": i, "nominal": j (its own nominal candidate, if it has one), "scores": [...]}},
    and a deliberate probing action as {"probe": "..."}: then the record shows what it did (optional).

{dynamics}

Errors: a request that cannot be carried out (a body the model world does not have, a command that cannot be
simulated, no wm_reset yet, a model world that does not build) raises an exception in your program, as a refused
call does. So does a request beyond the budget, and, in some evaluations, every call (the simulator switched off):
what the program does then is up to it.

## What it costs

Computing time, not robot time: the calls take no robot time (as segment does). Each episode has a budget:
{budget}
When a budget is spent, every further call raises an exception for the rest of the episode. An episode's process is
stopped after {wall} s of wall-clock time in all.

The simulator runs several candidates of one call at once; it simulates about 10 times faster than real time when it
runs 8 candidates together (about 5 times when it runs one).
"""


FREE_DYNAMICS = """Changing the model within an episode: what model(estimate, scene, rng) builds may depend on anything in `estimate`
(physical settings included); every wm_reset builds anew. Nothing of the model's state, or of what the program
learns, outlasts the episode."""

FIXED_DYNAMICS = """The model's DYNAMICS ARE FIXED within an episode (this session's setting). The episode's first build by
model(estimate, scene, rng) may give the things the shapes your program estimates from what it sees, but not other
physical properties than your model world gives them without an estimate (scene() with seed 0): each free thing's
density (its mass over its volume), its centre of mass relative to its shape, its geoms' friction and contact
settings, its joints' damping, any gravity compensation, and the table's friction. After that first build the things
may be placed anew at every wm_reset (objects=, and model() builds that move them), but not reshaped: their masses,
inertias, centres of mass and collision shapes stay as built. A wm_reset that would change any of this is refused (an
exception), naming what differs. Nothing of the model's state outlasts the episode."""


def locked(cfg):
    return bool(budget(cfg).get("lock_dynamics"))


def block(cfg):
    """The session text's block, for this session's setting."""
    adapt = not locked(cfg)
    return fill(
        BLOCK,
        adapt_off=", with the model's dynamics fixed within the episode" if adapt else "",
        adapt_opt="|fixed" if adapt else "",
    )


def doc(cfg):
    b = budget(cfg)
    lines = "\n".join(
        [
            f"- at most {b['rollouts']} simulated candidates;",
            f"- at most {b['sim_s']:g} s of simulated time (candidates and settling; a call is refused unless its candidates' full horizons and settling fit);",
            f"- at most {b['wall_s']:g} s of computing in the world model;",
            f"- at most {b['per_call']} candidates in one call, {b['commands']} commands in one candidate"
            + (
                f", a horizon of {b['horizon_s']:g} s."
                if b.get("horizon_s")
                else ", a horizon up to the episode's length."
            ),
        ]
    )
    return (
        DOC.replace("{budget}", lines)
        .replace("{wall}", str(int(episode_wall_s(cfg))))
        .replace("{dynamics}", FIXED_DYNAMICS if locked(cfg) else FREE_DYNAMICS)
    )


def budget(cfg):
    from evo.world_model.server import DEFAULT_BUDGET

    return dict(DEFAULT_BUDGET, **((cfg.get("world_model") or {}).get("budget") or {}))


def episode_wall_s(cfg):
    """An episode's wall-clock limit: evo's 900 s for the program's computing, plus the world model's
    computing budget."""
    from evo.sim2sim.target import WALL_S

    return WALL_S + float(budget(cfg)["wall_s"])


EXPLORE_BLOCK = """
ACTIVE EXPLORATION (this session). Besides submitting your program for the task, you can spend target episodes on
EXPLORATION: running any program of yours on the target, one that need not attempt the task, to find out how the target
behaves (anything you need to know to make your practice world agree with the target). Exploration and submissions
share ONE allowance of target episodes: {total} in all; a submission uses {panel}, an exploration as many as the scenes
you choose for it (1 to {most}; the development scenes 0 to {last}). Every target episode of this session, submissions
included, also returns a RECORDING: the frames your program looked at (colour and depth, with the camera's pose) and
the robot's own record (the joint targets it executed and the joint positions it measured, action by action). The
sub-command `analyze` runs a program of yours, in the sandbox, on recordings, with a world of yours as its simulator:
it can rebuild a recorded scene in your simulator from what was seen, replay exactly what the robot did, and compare
(docs/exploration.md). You are encouraged to use target episodes to investigate the target's dynamics where your
practice world may be wrong, and to improve your practice world from what you find. How you divide the target episodes
between exploration and submissions is yours to decide.

    explore FILE [--scenes I ...] --note "..."   run FILE (a program: run(robot, task)) on the target, a fresh episode on
                              each development scene I (default: 0); it uses that many target episodes of the allowance.
                              The feedback and the recordings: feedback/explore_N/ (as a submission's, plus recording/).
    analyze FILE (--exploration N | --round K) [--episodes I ...] [--world K] --note "..."   run FILE on the recordings
                              of exploration N (or submission K), with your world wK (default: the latest) as its
                              simulator; it uses one episode of the simulator allowance. Its output: analysis/a_M/."""

ADAPT_BLOCK = """
ADAPTING THE MODEL WITHIN AN EPISODE (this session). The object's physical properties differ from episode to episode,
and your program can find them out while it runs. You are encouraged to make it do so, and to plan with what it finds:
to act informatively (a deliberate probing push whose outcome tells it something, or the outcomes of its ordinary
pushes), to replay in its simulator what the robot actually did (robot.wm_actions(since_s, until_s) gives the joint-
target actions it executed; wm_reset(..., at_s=t) sets the robot as it was at robot time t; ["actions", ...] in a
candidate replays them exactly) under candidate physical parameters of its model world (your model(estimate, scene,
rng) may take them in `estimate`), to estimate the parameters that best reproduce what it observed, and to use the
adapted model for its predictive control. Which interactions, which parameters, how to estimate them, when to update
and when it is not worth it are yours to decide. Probing costs robot time like any other action. What a program learns
lasts only for its episode: the program and the world files are frozen in the evaluation."""


EXPLORATION_DOC = """# Exploration and analysis

## explore
`explore FILE [--scenes I ...] --note "..."` runs FILE on the target: one fresh episode on each development scene
I (0 to {last}). The program is any program: run(robot, task), with the robot of every episode (and, in sessions with
the world model, its world model, with your latest saved world). It uses as many target episodes as scenes, from the
allowance that submissions use too ({total} in all).

What comes back, in feedback/explore_N/ep_NN/: what a submission returns (episode.json: the target's verdict on the
task, how the program ended, the times; output.txt: its prints and every command with its result and the arm's
measured tool position; videos/, frames/, shown/), and recording/:
- recording.json: the frames kept: [{i, t, camera, file}] (the first {n_frames} frames the program got from look(), in
  order), the robot time, how it ended;
- frames/NNN_tT_CAMERA.png: each frame's colour image; frames/NNN_tT_CAMERA.npz: the frame itself (rgb; depth_mm, nan
  where none; K = width, height, fx, fy, cx, cy; eye_mm; R: camera to table frame; t; camera);
- trace.json: the robot's own record: q0 (the 16 joint positions at the start: each arm's 6 joints, then its 2
  fingers), actions (one per 40 ms action: the 14 joint targets executed), q (the 16 joint positions measured after
  each action).
Submissions in this session return a recording too.

## analyze
`analyze FILE (--exploration N | --round K) [--episodes I ...] [--world K] --note "..."` runs FILE in the sandbox on
those recordings, with your world wK (default: the latest) as its simulator, and puts its output in analysis/a_M/
(output.txt: its prints and calls; shown/). It uses one episode of the simulator allowance, and the world model's
budget of one episode (docs/world_model.md). FILE defines run(robot, task); its robot moves nothing. It has:

robot.recording() -> [{episode, name, success, ended, robot_s, actions, frames: [{i, t, camera}]}] (the episodes given)
robot.recorded_frame(episode, i) -> that Frame, as the episode's program got it (f.rgb, f.depth, f.points(), ...)
robot.recorded_log(episode) -> the episode's output.txt
robot.segment(frame, phrase), robot.show(label, image), robot.time_s() (0)
robot.wm_reset(objects=None, estimate=None, absent="keep", settle_s=0.0, episode=0, at_s=0.0): as in
    docs/world_model.md, with the robot as it was at robot time at_s of that recorded episode
robot.wm_actions(episode=0, since_s=0.0, until_s=None): the joint-target actions that episode's robot executed
robot.wm_simulate, wm_state, wm_stats, wm_note: as in docs/world_model.md
"""


def x_settings(cfg):
    return (cfg or {}).get("exploration") or None


def fill(text, **kw):
    for k, v in kw.items():
        text = text.replace("{" + k + "}", str(v))
    return text


def explore_block(cfg):
    from evo.sim2sim import settings

    panel = settings.scenes(cfg, "D")
    total = int(cfg["target_submissions"]) * panel
    return fill(
        EXPLORE_BLOCK,
        total=total,
        panel=panel,
        most=int((x_settings(cfg) or {}).get("max_scenes", 5)),
        last=int(cfg["target_panel"]) - 1,
    )


def exploration_doc(cfg):
    from evo.sim2sim import settings
    from evo.world_model.target_episode import N_FRAMES

    panel = settings.scenes(cfg, "D")
    return fill(
        EXPLORATION_DOC,
        total=int(cfg["target_submissions"]) * panel,
        last=int(cfg["target_panel"]) - 1,
        n_frames=N_FRAMES,
    )
