"""Oracle-MPC and shadow evaluation variants of a frozen final program (no model call). Output in the layout of
evo.world_model.evaluate, so that evo.world_model.aggregate summarizes both.

    .venv/bin/python -I -m evo.world_model.oracle.evaluate --program DIR --config FILE --scenes DIR --out OUT
        [--variants oracle oracle_locked shadow shadow_locked] [--n N] [--jobs 6] [--gpu 0] [--held-out] [--reuse]
    .venv/bin/python -I -m evo.world_model.oracle.evaluate --root ROOT --sessions NAME [NAME ...] [--config FILE]
        --scenes DIR --out OUT [...]

Each episode runs in its own ManiSkill process (episode.py); held-out and stress sets need --held-out.

  oracle         the program's simulations answered by the oracle (its dynamics setting as in its session)
  oracle_locked  the same, the model's dynamics fixed within the episode (Ada-EVO-MPC without its adaptation)
  shadow         the program's own world model answers (as in the primary 'final' variant); every candidate is also
                 run by the oracle into a private log (the candidate-ranking diagnostic, ranking.py)
  shadow_locked  the same, the dynamics fixed (the counterpart of 'locked')"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evo import config
from evo.sim2sim import launch, scenes
from evo.world_model import maniskill_python
from evo.world_model.tasks import set_protocol

# (s; longer than the usual 900 + 600 s: the oracle's computing is not charged to the program)
WALL_S = 4800
VARIANTS = ("oracle", "oracle_locked", "shadow", "shadow_locked")


def provenance() -> dict:
    files = {
        str(f.relative_to(config.ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(Path(__file__).parent.glob("*.py"))
    }
    return dict(
        oracle_files=files,
        oracle_sha=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:16],
        made=time.strftime("%Y-%m-%d %H:%M:%S"),
    )


def one(ep, cfg, prog, world, variant, txt, gpu, fresh=False):
    f, d = ep
    if (d / "result.json").exists():
        return f"kept {d}"
    d.mkdir(parents=True, exist_ok=True)
    backend = "shadow" if variant.startswith("shadow") else "oracle"
    lock = variant.endswith("_locked")
    budget = dict((cfg.get("world_model") or {}).get("budget") or {})
    rid = uuid.uuid4().hex[:12]
    args = (
        [
            "--layout",
            f,
            "--program",
            prog,
            "--model-world",
            world,
            "--out",
            d,
            "--task-text-file",
            txt,
            "--backend",
            backend,
            "--wm-budget",
            json.dumps(budget),
            "--run-id",
            rid,
        ]
        + (["--lock"] if lock else [])
        + (["--fresh"] if fresh else [])
    )
    env = dict(os.environ, PYTHONNOUSERSITE="1", CUDA_VISIBLE_DEVICES=str(gpu))
    try:
        r = subprocess.run(
            [str(maniskill_python()), "-I", "-m", "evo.world_model.oracle.episode"]
            + [str(a) for a in args],
            capture_output=True,
            text=True,
            env=env,
            timeout=WALL_S,
        )
        err = None if r.returncode == 0 else r.stderr[-1500:]
    except subprocess.TimeoutExpired:
        err = "the episode's process was stopped (wall-clock limit)"
    if err:
        (d / "harness_error.txt").write_text(err)
        if not (d / "result.json").exists():
            (d / "result.json").write_text(
                json.dumps(
                    dict(success=False, ended="process failed", harness_error=err, check=None)
                )
            )
    return f"{variant} {d.name}" + (" HARNESS ERROR" if err else "")


def run(
    program: Path,
    world: Path,
    cfg: dict,
    files: list[Path],
    set_id: str,
    variants: list[str],
    out: Path,
    jobs: int,
    gpu: int,
    fresh: bool,
) -> None:
    from evo.sim2sim.push_object.texts import TASK

    for v in variants:
        od = out / v
        od.mkdir(parents=True, exist_ok=True)
        stage = od.parent / f"program_{v}"
        stage.mkdir(exist_ok=True)
        (stage / "program.py").write_text(program.read_text())
        (stage / "world.py").write_text(world.read_text())
        txt = od.parent / "task.txt"
        txt.write_text(TASK)
        (od / "ORACLE_PROVENANCE.json").write_text(
            json.dumps(
                dict(provenance(), scene_set=set_id, program=str(program), variant=v, fresh=fresh),
                indent=1,
            )
        )
        eps = [(f, od / f"ep_{k:02d}") for k, f in enumerate(files)]
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=jobs) as ex:
            for msg in ex.map(
                lambda e: one(e, cfg, stage / "program.py", stage / "world.py", v, txt, gpu, fresh),
                eps,
            ):
                print(msg, flush=True)
        res = [json.loads((e[1] / "result.json").read_text()) for e in eps]
        (od / "summary.json").write_text(
            json.dumps(
                dict(
                    program=str(program),
                    variant=v,
                    n=len(res),
                    successes=sum(bool(r.get("success")) for r in res),
                    harness_failures=sum(1 for r in res if r.get("harness_error")),
                    wall_s=round(time.time() - t0, 1),
                ),
                indent=1,
            )
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--program", help="a frozen program folder (program.py and its model world world.py)"
    )
    src.add_argument("--root", help="a development root (sessions/<name>/final/)")
    ap.add_argument(
        "--config", help="the experiment configuration (--program; default: the root's own)"
    )
    ap.add_argument("--sessions", nargs="+", help="--root: the sessions to evaluate")
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--n", type=int, help="only the first n scenes")
    ap.add_argument("--variants", nargs="+", default=["oracle"], choices=VARIANTS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument(
        "--held-out", action="store_true", help="confirm that the scene set is a held-out set"
    )
    ap.add_argument(
        "--reuse",
        action="store_true",
        help="reuse each copy between rollouts (default: a new copy before every rollout: "
        "predictions independent of the candidates' order and of earlier decisions)",
    )
    a = ap.parse_args()
    sc = Path(a.scenes).resolve()
    if ("heldout" in sc.parts or "stress" in sc.parts) and not a.held_out:
        raise SystemExit("this is a held-out scene set: confirm with --held-out")
    files, set_id = scenes.checked_panel(a.scenes, a.n)
    if a.program:
        if not a.config:
            raise SystemExit("--program needs --config")
        cfg = launch.root_settings(None, a.config)
        set_protocol(cfg)
        d = Path(a.program).resolve()
        run(
            d / "program.py",
            d / "world.py",
            cfg,
            files,
            set_id,
            a.variants,
            Path(a.out) / d.parent.name / d.name,
            a.jobs,
            a.gpu,
            not a.reuse,
        )
        return
    R = Path(a.root).resolve()
    cfg = launch.root_settings(R, a.config)
    set_protocol(cfg)
    for s in a.sessions or []:
        d = R / "sessions" / s / "final"
        run(
            d / "program.py",
            d / "world.py",
            cfg,
            files,
            set_id,
            a.variants,
            Path(a.out) / R.name / s,
            a.jobs,
            a.gpu,
            not a.reuse,
        )


if __name__ == "__main__":
    main()
