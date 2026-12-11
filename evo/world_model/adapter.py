"""How evo's Sim2Sim launcher and sessions run with the world model. A documented adapter rather than extension
points in evo.sim2sim: a few of evo's functions are replaced, in the processes that apply it only (the world-model
launcher and tool server), by versions that do the same thing and, when the settings have a "world_model" entry,
also give the program its world model (and, for push_object, its task, texts and episodes):

  evo.sim2sim.practice.practice     a practice batch: evo.world_model.practice_episode, with the practice world as the model world
  evo.sim2sim.target.run_batch      a target batch: evo.world_model.target_episode, with the
                                    world kept with the frozen program (rounds/round_k/world.py, or world.py next to the program) as the model world
  evo.sim2sim.launch.give_shared    the workspace's documents: + docs/world_model.md
  evo.sim2sim.prompts.system_text   the session's text: + the world model's block (docs.BLOCK)
  evo.sim2sim.agent.mcp_config      the session's one tool server: evo.world_model.mcp_server
                                    (evo's server, with these replacements made in its process)

Without a "world_model" entry every replaced function calls evo's own: the matched session without the world model runs evo's code paths exactly."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from evo import config
from evo.world_model import core_python, maniskill_python

_DONE = []


def wm_settings(cfg):
    return (cfg or {}).get("world_model") or None


def practice_wm(program, world, seeds, out_dirs, cfg, time_limit=None, validate=False, _orig=None):
    """evo.sim2sim.practice.practice, with the practice world as the model world."""
    from evo.sim2sim import practice as P
    from evo.sim2sim import provenance
    from evo.world_model import tasks
    from evo.world_model.docs import budget, episode_wall_s

    name = tasks.name_of(cfg)
    if name == "sweep_blocks" and (not wm_settings(cfg) or validate):
        return _orig(program, world, seeds, out_dirs, cfg, time_limit=time_limit, validate=validate)
    txt = Path(out_dirs[0]).parent / "task.txt"
    txt.parent.mkdir(parents=True, exist_ok=True)
    txt.write_text(tasks.text(name))
    use_wm = bool(wm_settings(cfg)) and not validate
    mode = (wm_settings(cfg) or {}).get(
        "mode"
    )  # (None | "off" | "fixed": the session's practice --world-model)
    bud = dict(budget(cfg), **({"lock_dynamics": True} if mode == "fixed" else {}))

    def one(sd):
        s, d = sd
        try:
            provenance.must_be_new(d)
            rid = provenance.new_run_id()
            args = (
                [
                    "--world",
                    world,
                    "--seed",
                    s,
                    "--program",
                    program,
                    "--out",
                    d,
                    "--task-text-file",
                    txt,
                    "--time-limit",
                    time_limit or tasks.episode_s(name),
                    "--run-id",
                    rid,
                    "--task",
                    name,
                    "--wm-budget",
                    json.dumps(bud),
                ]
                + (["--model-world", world] if use_wm else [])
                + (["--validate"] if validate else [])
            )
            if use_wm and mode == "off":
                args += ["--wm-disabled"]
            r = subprocess.run(
                [str(core_python()), "-I", "-m", "evo.world_model.practice_episode"]
                + [str(x) for x in args],
                capture_output=True,
                text=True,
                env=_env(MUJOCO_GL="egl"),
                timeout=episode_wall_s(cfg),
            )
            return P._taken(d, rid, program, world, r)
        except subprocess.TimeoutExpired:
            return dict(ok=False, ended="the practice run was stopped (wall-clock limit)")
        except Exception as e:
            return dict(ok=False, ended=f"runner error: {type(e).__name__}: {str(e)[:200]}")

    return P._batch(one, cfg["practice_jobs"], list(zip(seeds, out_dirs)))


def _env(**extra):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY")
    }
    env.update(PYTHONNOUSERSITE="1", **extra)
    return env


def model_world_of(program):
    w = Path(program).with_name("world.py")
    if not w.is_file():
        raise RuntimeError(f"no model world kept with {program} (world.py next to it)")
    return w


def run_batch_wm(
    program,
    scene_files,
    private_dir,
    public_dir,
    cfg,
    jobs=None,
    _orig=None,
    gpu=None,
    record=None,
    model_world="auto",
    wm_disabled=False,
    episode_args=(),
):
    """evo.sim2sim.target.run_batch, each episode in evo.world_model.target_episode with the
    world model (the world kept with the program), the wall-clock limit raised by the world
    model's computing budget. Ending rules as evo's. episode_args: further options of every episode (--hard,
    --ablation NAME)."""
    from concurrent.futures import ThreadPoolExecutor

    from evo.sim2sim import provenance
    from evo.world_model.docs import budget, episode_wall_s

    record = bool(record)
    from evo.world_model import tasks

    name = tasks.name_of(cfg)
    if (
        name == "sweep_blocks"
        and not wm_settings(cfg)
        and not record
        and model_world in ("auto", None)
        and not wm_disabled
    ):
        return _orig(program, scene_files, private_dir, public_dir, cfg, jobs=jobs)
    program, private_dir = Path(program), provenance.must_be_new(private_dir)
    if model_world == "auto":
        world = model_world_of(program) if wm_settings(cfg) else None
    else:
        world = model_world
    if public_dir:
        provenance.must_be_new(public_dir)
    txt = private_dir / "task.txt"
    txt.write_text(tasks.text(name))
    wall = episode_wall_s(cfg)
    g = gpu if gpu is not None else (wm_settings(cfg) or {}).get("gpu", 0)

    def one(k_f):
        k, f = k_f
        d = private_dir / f"ep_{k:02d}"
        t = time.time()
        rid = provenance.new_run_id()
        args = [
            "--layout",
            f,
            "--program",
            program,
            "--out",
            d,
            "--task-text-file",
            txt,
            "--run-id",
            rid,
            "--wm-budget",
            json.dumps(budget(cfg)),
            "--task",
            name,
        ]
        if world:
            args += ["--model-world", world]
        if wm_disabled:
            args += ["--wm-disabled"]
        args += list(episode_args)
        if public_dir:
            args += ["--public", Path(public_dir) / f"ep_{k:02d}"]
            if record:
                args += ["--record", Path(public_dir) / f"ep_{k:02d}" / "recording"]
        stopped = False
        try:
            r = subprocess.run(
                [str(maniskill_python()), "-I", "-m", "evo.world_model.target_episode"]
                + [str(a) for a in args],
                capture_output=True,
                text=True,
                env=_env(CUDA_VISIBLE_DEVICES=str(g)),
                timeout=wall,
            )
            err = None if r.returncode == 0 else r.stderr[-800:]
        except subprocess.TimeoutExpired:
            stopped, err = True, "the episode's process was stopped (wall-clock limit)"
        res, why = provenance.accept(d, rid, program, f)
        if stopped and res is None and (d / "output.txt").exists():
            err = None
            res = dict(success=False, ended=f"wall clock: stopped after {wall:.0f} s", check=None)
        elif res is None:
            err = (str(err) + " | " if err else "") + why
            if (d / "result.json").exists():
                (d / "result.json").rename(d / "result_not_of_this_execution.json")
            res = dict(success=False, ended="process failed", check=None)
        if err:
            d.mkdir(parents=True, exist_ok=True)
            (d / "harness_error.txt").write_text(str(err))
        res.update(
            episode=k,
            config=str(f),
            config_name=Path(f).stem,
            wall_total_s=round(time.time() - t, 1),
            harness_error=err,
        )
        pub = None
        if public_dir:
            pf = Path(public_dir) / f"ep_{k:02d}" / "episode.json"
            if pf.exists() and why is None:
                pub = json.loads(pf.read_text())
            else:
                pub = dict(
                    success=False,
                    ended="the episode's process failed (an error of the harness or the program)",
                    robot_s=None,
                    wall_s=None,
                    commands=None,
                    segmentation_calls=None,
                )
                pf.parent.mkdir(parents=True, exist_ok=True)
                pf.write_text(json.dumps(pub, indent=1))
        return res, pub

    with ThreadPoolExecutor(max_workers=int(jobs or cfg["target_jobs"])) as ex:
        out = list(ex.map(one, list(enumerate(scene_files))))
    return [p for _, p in out], [r for r, _ in out]


def apply():
    """Make the replacements in this process (once)."""
    if _DONE:
        return
    from evo.sim2sim import agent, launch, practice, prompts, target
    from evo.world_model import docs as docs_wm

    orig_practice, orig_batch = practice.practice, target.run_batch
    practice.practice = lambda *a, **k: practice_wm(*a, _orig=orig_practice, **k)
    target.run_batch = lambda *a, **k: run_batch_wm(*a, _orig=orig_batch, **k)

    orig_system = prompts.system_text

    def system_text(cond, cfg, empty_view=False):
        from evo.world_model import tasks

        if (
            tasks.name_of(cfg) == "push_object"
        ):  # (the original framework's changes: push_object/texts.py)
            from evo.sim2sim.push_object import texts as POT

            saved = (prompts.TASK_TEXT, prompts.interface)
            orig_iface = saved[1]
            prompts.TASK_TEXT = POT.TASK
            prompts.interface = lambda: POT.interface(orig_iface(), POT.TIME_LIMIT_S)
            try:
                t = orig_system(cond, cfg, empty_view)
            finally:
                prompts.TASK_TEXT, prompts.interface = saved
            t = POT.system(t, POT.TIME_LIMIT_S)
        else:
            t = orig_system(cond, cfg, empty_view)
        if cond != "D":
            return t
        if wm_settings(cfg):
            t += "\n" + docs_wm.block(cfg)
            if docs_wm.locked(cfg):
                t += (
                    "\nIn this session the model's DYNAMICS ARE FIXED within an episode: your program may change the things' shapes "
                    "and places in it, not their physical properties (docs/world_model.md)."
                )
        if wm_settings(cfg) and (cfg or {}).get("adaptation"):
            t += "\n" + docs_wm.ADAPT_BLOCK
        return t

    prompts.system_text = system_text
    launch.prompts.system_text = system_text

    orig_give = launch.give_shared

    def give_shared(R, ws, cond, look="look"):
        orig_give(R, ws, cond, look)
        cfg = _session_cfg(R)
        from evo.world_model import tasks

        if tasks.name_of(cfg) == "push_object" and cond in ("build", "C", "D", "E"):
            from evo.sim2sim.push_object import texts as POT

            (Path(ws) / "docs" / "worlds.md").write_text(
                POT.worlds_doc(prompts.WORLDS_DOC, POT.TIME_LIMIT_S) + "\n"
            )
        if cond == "D" and wm_settings(cfg):
            (Path(ws) / "docs" / "world_model.md").write_text(docs_wm.doc(cfg))

    launch.give_shared = give_shared

    def mcp_config(root, record, tool):
        env = agent.tool_env(record)
        from evo.sim2sim.push_object import PROTOCOL_ENV

        if (
            PROTOCOL_ENV in os.environ
        ):  # (the session's tool server judges and describes the task under this protocol)
            env[PROTOCOL_ENV] = os.environ[PROTOCOL_ENV]
        server = dict(
            command=sys.executable, args=["-I", "-m", "evo.world_model.mcp_server"], env=env
        )
        f = Path(root) / "mcp.json"
        f.write_text(json.dumps(dict(mcpServers=dict(xsim=server) if tool else {})))
        return f

    agent.mcp_config = mcp_config

    orig_prepare = launch.prepare

    def prepare(R, cfg, config_file=None, draw=False):
        from evo.world_model import tasks

        if tasks.name_of(cfg) == "push_object":
            from evo.world_model import prepare as prepare_po

            return prepare_po.prepare(Path(R), cfg, config_file)
        return orig_prepare(R, cfg, config_file, draw)

    launch.prepare = prepare

    orig_prov = target.evaluator_provenance

    def evaluator_provenance():
        """evo's, and also every file of the world model's and push_object's code."""
        import hashlib

        out = orig_prov()
        extra = {
            str(f.relative_to(config.ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
            for d in ("evo/world_model", "evo/sim2sim/push_object")
            for f in sorted((config.ROOT / d).rglob("*.py"))
        }
        out["files"].update(extra)
        core = {k: out[k] for k in ("version", "files", "dependencies", "segmentation_service")}
        out["sha"] = hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()[:16]
        return out

    target.evaluator_provenance = evaluator_provenance
    target.evaluator_sha = lambda: evaluator_provenance()["sha"]
    from evo.sim2sim import session as evo_session
    from evo.world_model.session import WorldModelSession

    evo_session.Session = WorldModelSession
    launch.Session = WorldModelSession
    _DONE.append(True)


_CFG = {}


def _session_cfg(R):
    """The settings of the experiment root R (the launcher's): set by launch.py before a session."""
    return _CFG.get(str(Path(R).resolve()), {})
