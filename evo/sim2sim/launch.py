"""The Sim2Sim experiments, conditions A to F, in one experiment ROOT.

The practice simulator is MuJoCo, the target ManiSkill: these are transfers BETWEEN SIMULATORS, not
to a physical robot.

    python -m evo.sim2sim.launch prepare --root R [--config C] [--draw]
        no model: the frozen scene sets, the shared look and documents
    python -m evo.sim2sim.launch init --root R [--step A|world] [--empty-view]
            [--program-from R0 | --init-from R0]
        PAID: the zero-shot program (condition A's result) and the shared practice world; then
        the immutable snapshot that B to F start from (--init-from: another root's, no model)
    python -m evo.sim2sim.launch run --root R --cond B|C|D|E|F [--name D_2]
        PAID: one isolated development session
    python -m evo.sim2sim.launch run --root R --cond A
        no model: A's result is the snapshot's program
    python -m evo.sim2sim.launch evaluate --root R [--sessions D D_2 ...] [--splits test_id ...]
        no model: held-out evaluation

init, run and evaluate need the SAM3 text service (python -m evo.services start sam3_text): the
programs call robot.segment, and an episode without the service would end on a harness failure.

How an episode ended is recorded in classes (ending): the program's own endings (it returned,
raised or was refused), its two execution budgets (the robot time; the wall-clock limit of its
process, target.WALL_S), and the HARNESS FAILURE: no judged result of this execution through no
doing of the program (the process crashed, was stopped while the program was not running, or its
result was not accepted: provenance.py). An episode stopped at the wall-clock limit while its
program ran is a failure of the program. An evaluation with a harness failure is INVALID: it is
recorded and reported as such, it is never reused, `evaluate` exits with status 1, and aggregate.py
refuses it. Running `evaluate` again makes a new record beside it.

--config FILE.json (experiments/sim2sim/sweep_blocks/configs/) is given to `prepare`, kept as
R/config.json, and used by every later command unless another is given. One root holds one
initialization and any number of runs per condition (--name); a repeat of A (a new zero-shot
program) is a new root.

Where things are in R:
  config.json, prepared.json
  test/<split>/              the held-out scenes, frozen (never given to a session)
  private/                   the evaluator's side: the development panel (dev/), the example scene,
                             every round's records
  shared/                    what every condition is given: the look (look/), the documents (docs/)
  init/                      the zero-shot program (A_session/), the world's construction
                             (build_session/), snapshot/
  sessions/<name>/           a session's record (session.py); manifest.json
  final_eval/<name>/<split>/eval_<key>/   held-out results, bound to the program's, the evaluator's
                                          and the scenes' hashes
The agents' workspaces are under configs/local.yaml `workspaces` (outside every checkout)."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

from evo import claude_code, services
from evo.config import EXPERIMENTS
from evo.sim2sim import (
    agent,
    aggregate,
    practice,
    prompts,
    provenance,
    scenes,
    settings,
    target,
)
from evo.sim2sim.session import Session
from evo.sim2sim.task import OOD, TEXT

SHIPPED = EXPERIMENTS / "sim2sim" / "sweep_blocks" / "scenes"  # the report's frozen scene sets
CONDS = ("A", "B", "C", "D", "E", "F")
# The empty-view initialization: the example scene with the dustpan, the brush and the cubes moved
# to the floor 3 m behind the robot (the loader needs them), so that the builder's look shows the
# cell with nothing on the table.
EMPTY_PLACES = dict(
    broom_shovel=[[0.6, -3.0, 0.15]],
    broom=[[-0.6, -3.0, 0.15]],
    small_cube=[[-0.2, -3.3, 0.05], [-0.1, -3.3, 0.05], [0.0, -3.3, 0.05]],
)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def root_settings(R, path=None):
    """The settings of a root: the file given, else the root's own config.json (as prepare kept
    it)."""
    if path is None and (Path(R) / "config.json").exists():
        path = Path(R) / "config.json"
    return settings.load(path)


def require_segmentation():
    """Ends the command if the SAM3 text service does not answer."""
    if not services.alive("sam3_text"):
        raise SystemExit(
            f"the SAM3 text service does not answer at {services.url('sam3_text')} "
            "(python -m evo.services start sam3_text)"
        )


# ------------------------------------------------------------------------------- prepare (no model)
def prepare(R, cfg, config_file=None, draw=False):
    """The root's frozen scene sets (copies of the report's, or, with draw, new ones from
    cfg["seeds"]), the shared look and the documents every session gets."""
    R = Path(R)
    R.mkdir(parents=True, exist_ok=True)
    if config_file and not (R / "config.json").exists():
        shutil.copy(config_file, R / "config.json")
    T, priv = R / "test", R / "private"
    if not (T / "splits.json").exists():
        log("the held-out scenes")
        sd = cfg["seeds"]
        splits = {}
        for name in cfg["splits"]:
            if not draw:
                splits[name] = scenes.copy_frozen(SHIPPED / name, T / name)
                continue
            if name == "test_id":
                files = scenes.draw(
                    T / name, cfg["splits"][name], sd["test_id"], sd["test_id"] + 1, log
                )
            else:
                files = scenes.draw_split(
                    T, name, [n for n in cfg["splits"] if n in OOD].index(name), cfg, log
                )
            scenes.freeze(T / name)
            splits[name] = files
        (T / "splits.json").write_text(
            json.dumps(
                dict(
                    made=time.strftime("%Y-%m-%d %H:%M"),
                    drawn=draw,
                    splits={k: [f.name for f in v] for k, v in splits.items()},
                ),
                indent=1,
            )
        )
    if not (priv / "dev" / "panel_manifest.json").exists():
        log("the development panel and the example scene")
        for name, n, seed in (
            ("dev", cfg["target_panel"], cfg["seeds"]["dev"]),
            ("example", 1, cfg["seeds"]["example"]),
        ):
            if draw:
                scenes.draw(priv / name, n, seed, seed + 1, log)
                scenes.freeze(priv / name)
            else:
                scenes.copy_frozen(SHIPPED / name, priv / name)
    sh = R / "shared"
    if not (sh / "look" / "state.txt").exists():
        r = target.maniskill(
            "evo.sim2sim.target_run",
            "look",
            "--layout",
            scenes.panel_files(priv / "example")[0],
            "--out",
            sh / "look",
        )
        if r.returncode != 0:
            raise SystemExit("the look failed: " + r.stderr[-800:])
        (sh / "docs").mkdir(parents=True, exist_ok=True)
        (sh / "docs" / "interface.md").write_text(
            prompts.interface() + "\n\n" + prompts.RULES + "\n"
        )
        (sh / "docs" / "task.md").write_text(TEXT + "\n")
        shutil.copy(prompts.DOCS / "robot.md", sh / "docs" / "robot.md")

    def layouts(d):
        return {
            json.dumps(json.loads(f.read_text())["Rigid"], sort_keys=True)
            for f in scenes.panel_files(d)
        }

    test = set().union(*(layouts(d) for d in T.iterdir() if d.is_dir()))
    if (layouts(priv / "dev") | layouts(priv / "example")) & test:
        raise SystemExit("development and test scenes overlap")
    man = dict(
        dev_scenes=[f.name for f in scenes.panel_files(priv / "dev")],
        observation=cfg["observation"],
        shared={
            str(f.relative_to(sh)): target.sha(f) for f in sorted(sh.rglob("*")) if f.is_file()
        },
    )
    (R / "prepared.json").write_text(json.dumps(man, indent=1))
    return R


# ---------------------------------------------------------------------------- shared initialization
def give_shared(R, ws, cond, look="look"):
    shutil.copytree(R / "shared" / "docs", ws / "docs")
    shutil.copytree(R / "shared" / look, ws / "look")
    if cond in ("build", "C", "D", "E"):
        (ws / "docs" / "worlds.md").write_text(prompts.WORLDS_DOC + "\n")
    if cond in ("B", "C", "D", "F"):
        (ws / "docs" / "target.md").write_text(prompts.target_doc(cond) + "\n")
    if cond == "F":
        (ws / "docs" / "practice.md").write_text(prompts.practice_doc() + "\n")
    # (the workspace's copy of the interface carries the session's clarification too)
    if cond in ("E", "F"):
        f = ws / "docs" / "interface.md"
        f.chmod(0o644)
        f.write_text(prompts.after_interface(f.read_text(), cond))
    (ws / "notes.md").write_text("")


def empty_look(R):
    """The empty-view initialization's look: the example scene without its things on the table ->
    R/shared/look_empty."""
    if not (R / "shared" / "look_empty" / "state.txt").exists():
        L = json.loads(scenes.panel_files(R / "private" / "example")[0].read_text())
        for name, places in EMPTY_PLACES.items():
            for o, p in zip(L["Rigid"][name], places):
                o["default_pos"] = p
        f = R / "shared" / "example_empty.json"
        f.write_text(json.dumps(L))
        r = target.maniskill(
            "evo.sim2sim.target_run", "look", "--layout", f, "--out", R / "shared" / "look_empty"
        )
        if r.returncode != 0:
            raise SystemExit("the empty look failed: " + r.stderr[-800:])
    return "look_empty"


def take_over(init_dir, program_from, init_from):
    """Another root's zero-shot program (program_from) or whole initialization (init_from), with
    their costs, where this root has no program yet."""
    taken = dict(
        program=("program.py", "A_usage.json"),
        init=(
            "program.py",
            "A_usage.json",
            "world.py",
            "construction_notes.md",
            "build_usage.json",
        ),
    )
    for what, src in (("program", program_from), ("init", init_from)):
        if src and not (init_dir / "program.py").exists():
            for n in taken[what]:
                shutil.copy(Path(src) / "init" / n, init_dir / n)
            for n in ("A_usage.json", "build_usage.json"):
                if n in taken[what]:
                    (init_dir / n).write_text(
                        json.dumps(
                            dict(json.loads((init_dir / n).read_text()), taken_from=str(src)),
                            indent=1,
                        )
                    )


def zero_shot_program(R, cfg, init_dir, fake):
    """1. The zero-shot program, written without any execution (condition A) -> init/program.py."""
    root = agent.workspace("A")
    ws = root / "workspace"
    give_shared(R, ws, "A")
    rec = init_dir / "A_session"
    rec.mkdir(exist_ok=True)
    system = prompts.system_text("A", cfg)
    (rec / "prompt.md").write_text(
        "# system\n\n" + system + "\n\n# message\n\n" + prompts.FIRST["A"] + "\n"
    )
    if fake:
        shutil.copy(fake["program"], ws / "program.py")
        use = dict(usd=0.0, turns=0, tokens={}, wall_s=0.0, fake=True)
    else:
        use = agent.run_agent(
            rec,
            root,
            system,
            prompts.FIRST["A"],
            cfg,
            cfg["budget_usd"]["A"],
            cfg["max_hours"]["A"],
            tool=False,
            finished=lambda: (ws / "program.py").is_file(),
            again=prompts.CONTINUE_A,
        )
    aud = agent.audit_paths(rec, ws) if not fake else None
    (init_dir / "A_usage.json").write_text(
        json.dumps(
            dict(use, workspace=str(ws), audit=aud, wrote_program=(ws / "program.py").is_file()),
            indent=1,
        )
    )
    if not (ws / "program.py").is_file():
        raise SystemExit("the zero-shot program was not written")
    shutil.copy(ws / "program.py", init_dir / "program.py")
    (init_dir / "program.py").chmod(0o444)
    log(f"zero-shot program: ${use['usd']}, {use['wall_s']} s")


def practice_world(R, cfg, init_dir, fake, empty_view):
    """2. The shared practice world, built from the look (no target feedback, no skill) ->
    init/world.py and its construction notes."""
    root = agent.workspace("build")
    ws = root / "workspace"
    give_shared(R, ws, "build", look=empty_look(R) if empty_view else "look")
    rec = init_dir / "build_session"
    s = Session.create(rec, "build", R, root, cfg)
    system = prompts.system_text("build", cfg, empty_view=empty_view)
    (rec / "prompt.md").write_text(
        "# system\n\n" + system + "\n\n# message\n\n" + prompts.FIRST["build"] + "\n"
    )
    if fake:
        s.add_world(
            Path(fake["world"]).read_text(),
            "a stand-in world (test)",
            "construction",
            source="test",
        )
        (ws / "notes.md").write_text(fake.get("notes", "stand-in notes\n"))
        use = dict(usd=0.0, turns=0, tokens={}, wall_s=0.0, fake=True)
        s._t_finish(argparse.Namespace(version=None))
    else:
        use = agent.run_agent(
            rec,
            root,
            system,
            prompts.FIRST["build"],
            cfg,
            cfg["budget_usd"]["build"],
            cfg["max_hours"]["build"],
            finished=lambda: Session(rec).st["finished"],
        )
    s = Session(rec)
    if not s.st["worlds"]:
        raise SystemExit("the practice world was not built")
    shutil.copy(rec / "worlds" / f"w{s.st['worlds'][-1]['k']}.py", init_dir / "world.py")
    shutil.copy(ws / "notes.md", init_dir / "construction_notes.md")
    (init_dir / "build_usage.json").write_text(
        json.dumps(
            dict(
                use,
                workspace=str(ws),
                empty_view=empty_view,
                validation_jobs=s.st["validation_jobs"],
                world_versions=len(s.st["worlds"]),
                audit=agent.audit_paths(rec, ws) if not fake else None,
            ),
            indent=1,
        )
    )
    log(
        f"practice world: ${use['usd']}, {use['wall_s']} s, {s.st['validation_jobs']} "
        "validation jobs"
    )


def snapshot(init_dir):
    """3. The immutable snapshot of the program, the world and its notes -> init/snapshot/,
    snapshot.json."""
    S = init_dir / "snapshot"
    S.mkdir()
    names = ("program.py", "world.py", "construction_notes.md")
    for n in names:
        shutil.copy(init_dir / n, S / n)
        (S / n).chmod(0o444)
    S.chmod(0o555)
    (init_dir / "snapshot.json").write_text(
        json.dumps(
            dict(
                made=time.strftime("%Y-%m-%d %H:%M:%S"),
                files={n: target.sha(S / n) for n in names},
                cost=dict(
                    A=json.loads((init_dir / "A_usage.json").read_text()).get("usd"),
                    build=json.loads((init_dir / "build_usage.json").read_text()).get("usd"),
                ),
            ),
            indent=1,
        )
    )


def init(R, cfg, fake=None, step=None, empty_view=False, program_from=None, init_from=None):
    """The zero-shot program (condition A) and the shared practice world, then the snapshot. step:
    "A" = only the zero-shot program; "world" = only the world's construction; None = both, then the
    snapshot. empty_view: the world's builder sees the cell with nothing on the table (its text says
    so). program_from: another root whose zero-shot program is taken over (with its cost) instead of
    writing a new one. init_from: another root whose whole initialization (program and world, with
    their costs) is taken over. fake: dict(program=FILE, world=FILE, notes=TEXT) in place of the two
    paid sessions (tests)."""
    R = Path(R)
    init_dir = R / "init"
    init_dir.mkdir(exist_ok=True)
    take_over(init_dir, program_from, init_from)
    if not (init_dir / "program.py").exists() and step in (None, "A"):
        zero_shot_program(R, cfg, init_dir, fake)
    if step == "A":
        return dict(step="A", program=str(init_dir / "program.py"))
    if not (init_dir / "world.py").exists():
        practice_world(R, cfg, init_dir, fake, empty_view)
    if step == "world" and not (init_dir / "program.py").exists():
        return dict(
            step="world",
            world=str(init_dir / "world.py"),
            snapshot="not yet: the zero-shot program is not written",
        )
    if not (init_dir / "snapshot.json").exists():
        snapshot(init_dir)
    return json.loads((init_dir / "snapshot.json").read_text())


# ---------------------------------------------------------------------------- a condition's session
def start(R, cond, name, cfg):
    """A session's record and workspace, from the snapshot (checked by hash). -> (Session, the
    workspace's root)."""
    snap = json.loads((R / "init" / "snapshot.json").read_text())
    S = R / "init" / "snapshot"
    for n, h in snap["files"].items():
        if target.sha(S / n) != h:
            raise SystemExit(f"the snapshot's {n} does not match its recorded hash")
    root = agent.workspace(name)
    ws = root / "workspace"
    give_shared(R, ws, cond)
    s = Session.create(R / "sessions" / name, cond, R, root, cfg, snapshot=snap["files"])
    shutil.copy(S / "program.py", ws / "program.py")
    s.add_program(
        (S / "program.py").read_text(),
        "the shared initial program (written without any execution)",
        source="shared initialization",
    )
    if cond in ("C", "D", "E"):
        shutil.copy(S / "world.py", ws / "world.py")
        shutil.copy(S / "construction_notes.md", ws / "construction_notes.md")
        s.add_world(
            (S / "world.py").read_text(),
            "the shared practice world (built from the look, without target feedback)",
            "construction",
            source="shared initialization",
        )
    # (oracle-simulator practice: the harness's starting practice file, the same for every F)
    if cond == "F":
        shutil.copy(practice.PRACTICE_START, ws / "practice.py")
        s.add_world(
            practice.PRACTICE_START.read_text(),
            "the starting practice file: fresh scenes, no self-check yet",
            "practice file",
            source="shared initialization",
        )
    for f in ws.rglob("*"):
        if f.is_file():
            f.chmod(0o644)
    s.st["start"] = dict(
        program=s.st["versions"][0]["sha"],
        world=s.st["worlds"][0]["sha"] if s.st["worlds"] else None,
    )
    s.save()
    return Session(s.dir), root


def run(R, cond, cfg, name=None, agent_fn=None):
    """One development session. agent_fn: a callable(session_dir, workspace) in place of the paid
    agent (tests)."""
    R, name = Path(R), name or cond
    snap = json.loads((R / "init" / "snapshot.json").read_text())
    if cond == "A":  # A: the snapshot's zero-shot program, frozen as it is
        d = R / "sessions" / name
        (d / "final").mkdir(parents=True, exist_ok=True)
        shutil.copy(R / "init" / "snapshot" / "program.py", d / "final" / "program.py")
        use = json.loads((R / "init" / "A_usage.json").read_text())
        man = dict(
            condition="A",
            session=name,
            model=cfg["model"],
            effort=cfg["effort"],
            snapshot=snap["files"],
            cost=dict(
                initial_program_usd=use.get("usd"),
                world_construction_usd=None,
                adaptation_usd=0.0,
                total_usd=use.get("usd"),
            ),
            usage=use,
            practice_episodes=0,
            target_interactions=0,
            wall_s=use.get("wall_s"),
            final=dict(program_sha=target.sha(d / "final" / "program.py")),
            budgets=dict(usd=cfg["budget_usd"]["A"]),
        )
        (d / "manifest.json").write_text(json.dumps(man, indent=1))
        return man
    s, root = start(R, cond, name, cfg)
    system = prompts.system_text(cond, cfg)
    (s.dir / "prompt.md").write_text(
        "# system\n\n" + system + "\n\n# message\n\n" + prompts.FIRST[cond] + "\n"
    )
    t0 = time.time()
    if agent_fn is not None:
        agent_fn(s.dir, root / "workspace")
        use = dict(
            usd=Session(s.dir).usd(),
            turns=0,
            tokens={},
            wall_s=round(time.time() - t0, 1),
            fake=True,
        )
    else:
        use = agent.run_agent(
            s.dir,
            root,
            system,
            prompts.FIRST[cond],
            cfg,
            cfg["budget_usd"][cond],
            cfg["max_hours"][cond],
            finished=lambda: Session(s.dir).st["finished"],
        )
    s = Session(s.dir)
    if not s.st["finished"]:  # (stopped by a limit: its latest complete program is its result)
        s._t_finish(argparse.Namespace(version=None))
        s = Session(s.dir)
        s.st["final"]["ended_by"] = "a limit (budget or time), not the agent"
        s.save()
    s.checkpoints()
    # (again at the very end: what the agent wrote after `finish`, or without it)
    kept = s.keep_notes(s.dir / "final")
    st = s.st
    init_cost = snap.get("cost") or {}
    world_cost = init_cost.get("build") if cond in ("C", "D", "E") else None
    man = dict(
        condition=cond,
        session=name,
        model=cfg["model"],
        effort=cfg["effort"],
        snapshot=snap["files"],
        start=st.get("start"),
        budgets=dict(
            usd=cfg["budget_usd"][cond],
            practice_episodes=cfg["practice_episode_cap"] if cond in "CDEF" else 0,
            target_submissions=cfg["target_submissions"] if cond in "BCDF" else 0,
            target_panel=settings.scenes(cfg, cond) if cond in "BCDF" else 0,
            practice_simulator="the target simulator (ManiSkill)"
            if cond == "F"
            else "MuJoCo"
            if cond in "CDE"
            else None,
            max_hours=cfg["max_hours"][cond],
        ),
        cost=dict(
            initial_program_usd=init_cost.get("A"),
            world_construction_usd=world_cost,
            adaptation_usd=use.get("usd"),
            total_usd=round(
                float(init_cost.get("A") or 0)
                + float(world_cost or 0)
                + float(use.get("usd") or 0),
                4,
            ),
        ),
        usage=use,
        practice_episodes=st["practice"]["episodes"],
        validation_jobs=st["validation_jobs"],
        target_interactions=st["target"]["episodes"],
        target_rounds=st["rounds"],
        # every episode run IN the target simulator: the judged submissions, and (F only) practice
        # episodes and scene checks
        target_simulator_interactions=st["target"]["episodes"]
        + ((st["practice"]["episodes"] + st["validation_jobs"]) if cond == "F" else 0),
        wall_s=use.get("wall_s"),
        versions=len(st["versions"]),
        worlds=len(st["worlds"]),
        checkpoints=st["checkpoints"],
        final=st["final"],
        workspace=str(root / "workspace"),
        observation=cfg["observation"],
        code=provenance.code_version(),
        evaluator=dict(sha=st.get("evaluator_sha"), version=target.EVALUATOR_VERSION),
        agent_notes=dict(
            kept=kept,
            summary_written="summary.md" in kept,
            where="final/notes.md, final/summary.md; rounds/round_k/agent_notes/; checkpoints/",
        ),
    )
    if cond == "F":
        n_dev = int(cfg["target_submissions"]) * settings.scenes(cfg, cond)
        man["label"] = "oracle-simulator practice with sparse external evaluation"
        man["oracle_reference"] = (
            f"F practises in the target simulator itself: up to {cfg['practice_episode_cap']} "
            "practice episodes and scene checks, plus "
            f"{n_dev} judged episodes in its submissions = up to "
            f"{int(cfg['practice_episode_cap']) + n_dev} target-simulator interactions. "
            "Its extra target-simulator practice makes it an oracle reference, not a "
            "target-interaction-matched comparison with B, C or D."
        )
    if agent_fn is None:
        man["audit"] = agent.audit_paths(s.dir, root / "workspace")
    (s.dir / "manifest.json").write_text(json.dumps(man, indent=1))
    return man


# ------------------------------------------------------------------- held-out evaluation (no model)
def ending(r):
    """How an episode ended, in classes that do not mix a success with a timeout: the program
    returned | the judge ended the episode (a success: the next command was refused because the
    episode was over) | the robot time ran out | the program was still running at the wall-clock
    limit | the program raised | the program was refused | the harness failed (no judged result of
    this execution, and not the program's doing)."""
    e = str(r.get("ended") or "")
    if r.get("harness_error") or e.startswith(("process failed", "the episode's process")):
        return "harness_failure"
    if e.startswith("wall clock"):
        return "wall_clock_limit"
    if e == "returned":
        return "returned"
    if e.startswith("time: the episode is over"):
        return "ended_by_success"
    if e.startswith("time"):
        return "robot_time_up"
    if e.startswith("error"):
        return "program_error"
    if e.startswith("refused"):
        return "refused"
    return "other"


def split_summary(priv):
    """One evaluation's records in numbers. valid: no episode ended on a harness failure (an invalid
    evaluation's successes are not a result of the program: it is to be run again)."""
    ok = [r for r in priv if r.get("success")]
    ends = {
        k: 0
        for k in (
            "returned",
            "ended_by_success",
            "robot_time_up",
            "wall_clock_limit",
            "program_error",
            "refused",
            "harness_failure",
            "other",
        )
    }
    for r in priv:
        ends[ending(r)] += 1
    return dict(
        episodes=len(priv),
        successes=len(ok),
        valid=ends["harness_failure"] == 0,
        harness_failures=ends["harness_failure"],
        endings=ends,
        errors=ends["program_error"] + ends["refused"],  # (the program's own)
        timeouts=ends["robot_time_up"],  # (NOT the episodes the judge ended on a success)
        robot_s_of_successes=round(sum(r["robot_s"] for r in ok) / len(ok), 1) if ok else None,
        robot_s_of_all=round(
            sum(float(r.get("robot_s") or 0) for r in priv) / max(len(priv), 1), 1
        ),
        wall_s_mean=round(sum(float(r.get("wall_s") or 0) for r in priv) / max(len(priv), 1), 1),
        segmentation_calls=sum(int(r.get("segment_calls") or 0) for r in priv),
        per_episode=[bool(r.get("success")) for r in priv],
    )


def evaluate_program(program, scene_dir, out_base, cfg, label):
    """One program on one frozen scene set, BOUND to what it is of: the program's hash, the
    evaluator's (target.evaluator_provenance) and the scene set's (its manifest, checked before
    anything runs). The record is out_base/eval_<key> (key: the hash of the three); it is reused
    only if its three hashes are the ones asked for, it is complete and none of its episodes ended
    on a harness failure, and nothing is ever written into an existing record. -> (the results, the
    record's folder, reused)"""
    ev = target.evaluator_provenance()
    psha = provenance.file_sha(program)
    files, scenes_id = scenes.checked_panel(scene_dir)
    key = hashlib.sha256(f"{psha}|{ev['sha']}|{scenes_id}".encode()).hexdigest()[:16]
    d, n = Path(out_base) / f"eval_{key}", 0
    while d.exists():  # (an earlier record of the same three hashes)
        e = (
            json.loads((d / "evaluation.json").read_text())
            if (d / "evaluation.json").exists()
            else {}
        )
        if (
            e.get("complete")
            and e.get("program_sha256") == psha
            and e.get("evaluator", {}).get("sha") == ev["sha"]
            and e.get("scenes", {}).get("id") == scenes_id
            and (d / "results.json").exists()
            and provenance.file_sha(d / "program.py") == psha
        ):
            priv = json.loads((d / "results.json").read_text())
            if split_summary(priv)["valid"]:
                return priv, d, True
        # (incomplete, inconsistent or invalid: left as it is; a new record beside it)
        n += 1
        d = Path(out_base) / f"eval_{key}_again{n}"
    d.mkdir(parents=True)
    shutil.copy(program, d / "program.py")
    (d / "program.py").chmod(0o444)
    e = dict(
        label=label,
        key=key,
        program_sha256=psha,
        program_source=str(program),
        evaluator=ev,
        scenes=dict(
            id=scenes_id,
            folder=str(scene_dir),
            files=[f.name for f in files],
            manifest_sha256=provenance.file_sha(Path(scene_dir) / "panel_manifest.json"),
        ),
        started=time.strftime("%Y-%m-%d %H:%M:%S"),
        complete=False,
    )
    (d / "evaluation.json").write_text(json.dumps(e, indent=1))
    _, priv = target.run_batch(d / "program.py", files, d / "episodes", None, cfg)
    (d / "results.json").write_text(json.dumps(priv, indent=1, default=str))
    e.update(
        complete=True,
        harness_failures=split_summary(priv)["harness_failures"],
        finished=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    (d / "evaluation.json").write_text(json.dumps(e, indent=1))
    return priv, d, False


def score(split):
    """A split's summary in a few words: "17/30", or that the evaluation is invalid."""
    n = aggregate.harness_failures(split)
    if n:
        return f"INVALID ({n} of {split['episodes']} episodes ended on a harness failure)"
    return f"{split['successes']}/{split['episodes']}"


def evaluate(R, cfg, sessions=None, splits=None):
    """The final programs of the root's sessions on its held-out splits (a fresh state each episode;
    nothing goes back to a session) -> R/final_eval/summary.json."""
    R = Path(R)
    names = sessions or sorted(
        p.name for p in (R / "sessions").iterdir() if (p / "final" / "program.py").exists()
    )
    out = (
        json.loads((R / "final_eval" / "summary.json").read_text())
        if (R / "final_eval" / "summary.json").exists()
        else {}
    )
    for name in names:
        prog = R / "sessions" / name / "final" / "program.py"
        cond = json.loads((R / "sessions" / name / "manifest.json").read_text())["condition"]
        res = dict(condition=cond, program_sha256=provenance.file_sha(prog), splits={})
        for split in splits or cfg["splits"]:
            priv, d, reused = evaluate_program(
                prog, R / "test" / split, R / "final_eval" / name / split, cfg, f"{name} {split}"
            )
            s = dict(split_summary(priv), evaluation=d.name, reused=reused)
            res["splits"][split] = s
            log(f"{name} {split}: {score(s)} ({'reused ' if reused else ''}{d.name})")
        old = out.get(name) or {}
        if old.get("program_sha256") == res["program_sha256"]:
            res["splits"] = dict(old.get("splits") or {}, **res["splits"])
        out[name] = res
    (R / "final_eval").mkdir(exist_ok=True)
    (R / "final_eval" / "summary.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["prepare", "init", "run", "evaluate"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--config")
    ap.add_argument(
        "--draw",
        action="store_true",
        help="prepare: draw new scene sets from the config's seeds instead of copying the report's",
    )
    ap.add_argument(
        "--step",
        choices=["A", "world"],
        help="init: only the zero-shot program, or only the world's construction",
    )
    ap.add_argument(
        "--empty-view",
        action="store_true",
        help="init: the world's builder sees the cell with nothing on the table",
    )
    ap.add_argument(
        "--program-from",
        help="init: take the zero-shot program of this other root instead of writing one",
    )
    ap.add_argument(
        "--init-from", help="init: take this other root's whole initialization (program and world)"
    )
    ap.add_argument("--cond", choices=CONDS)
    ap.add_argument("--name", help="run: the session's name (default: the condition)")
    ap.add_argument("--sessions", nargs="*")
    ap.add_argument("--splits", nargs="*")
    a = ap.parse_args()
    R = Path(a.root).resolve()
    cfg = root_settings(R, a.config)
    if a.cmd != "prepare":
        require_segmentation()
    if a.cmd in ("init", "run"):
        claude_code.check_version(log)
    if a.cmd == "prepare":
        print(prepare(R, cfg, a.config, draw=a.draw))
    elif a.cmd == "init":
        print(
            json.dumps(
                init(
                    R,
                    cfg,
                    step=a.step,
                    empty_view=a.empty_view,
                    program_from=a.program_from,
                    init_from=a.init_from,
                ),
                indent=1,
                default=str,
            )
        )
    elif a.cmd == "run":
        if not a.cond:
            ap.error("run: --cond")
        print(json.dumps(run(R, a.cond, cfg, a.name), indent=1)[:3000])
    else:
        splits = {name: r["splits"] for name, r in evaluate(R, cfg, a.sessions, a.splits).items()}
        scores = {name: {k: score(s) for k, s in ss.items()} for name, ss in splits.items()}
        print(json.dumps(scores, indent=1))
        if any(aggregate.harness_failures(s) for ss in splits.values() for s in ss.values()):
            raise SystemExit(
                "evaluate: the summary holds invalid evaluations (see the episodes' "
                "harness_error.txt); once the cause is removed, evaluate them again"
            )


if __name__ == "__main__":
    main()
