"""Held-out evaluation of frozen programs on a frozen scene set, under these variants (the program and its world are
frozen; only the world model's availability or its physics change):

  final      the program with its own model world (a program without a world model: the program as it is)
  init       the model world the development session started from (--init-world, or the session's worlds/w0.py)
  disabled   the world-model calls exist but raise: the program's analytical fallback
  locked     the final model world under the framework's dynamics lock (a build whose physics differ from the world's
             reference scene is refused)

--hard runs the stress-test environment (distractors and obstacles); --ablation runs the corrected adaptation
ablation of an Ada-EVO-MPC program (evo.world_model.ablation). A frozen program folder holds program.py and, for the
MPC conditions, world.py; a development root (evo.world_model.launch) holds sessions/<name>/final/.

    python -I -m evo.world_model.evaluate --program DIR --config CONFIG.json --scenes SCENES --out OUT [--variants ...]
    python -I -m evo.world_model.evaluate --root ROOT --sessions NAME ... --scenes SCENES --out OUT [--variants ...]

Held-out scene sets need --held-out. Records: OUT/<group>/<name>/<variant>/ep_NN/ and OUT/<group>/<name>/<variant>/
summary.json."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

from evo.sim2sim import launch, provenance, scenes
from evo.sim2sim import target as evo_target
from evo.world_model import adapter

VARIANTS = ("final", "init", "disabled", "locked")


def set_protocol(cfg: dict) -> None:
    """Exports the configuration's push_object protocol to this process and the episodes it starts (before the task's
    judge is first imported)."""
    from evo.world_model.tasks import set_protocol as _set

    _set(cfg)


def evaluate(
    program: Path,
    world: Path | None,
    init_world: Path | None,
    cfg: dict,
    files: list[Path],
    set_id: str,
    variants: list[str],
    out: Path,
    jobs: int,
    episode_args: tuple | list = (),
) -> dict:
    has_wm = bool(adapter.wm_settings(cfg))
    done = {}
    for v in variants:
        if v != "final" and not has_wm:
            continue  # (a program without a world model has one variant: the program as it is)
        od = Path(out) / v
        if (od / "summary.json").exists():
            done[v] = json.loads((od / "summary.json").read_text())
            continue
        od.parent.mkdir(parents=True, exist_ok=True)
        stage = (
            od.parent / f"program_{v}"
        )  # (the program, with the world next to it that this variant uses)
        stage.mkdir(exist_ok=True)
        (stage / "program.py").write_text(program.read_text())
        w = {"final": world, "locked": world, "init": init_world}.get(v) if has_wm else None
        if has_wm and v != "disabled" and w is None:
            raise SystemExit(f"variant {v}: no model world given")
        if w is not None:
            (stage / "world.py").write_text(Path(w).read_text())
        t0 = time.time()
        vcfg = cfg
        if v == "locked":
            vcfg = copy.deepcopy(cfg)
            vcfg["world_model"].setdefault("budget", {})["lock_dynamics"] = True
        _, res = adapter.run_batch_wm(
            stage / "program.py",
            files,
            od,
            None,
            vcfg,
            jobs=jobs,
            _orig=evo_target.run_batch,
            record=False,
            model_world=(stage / "world.py") if w else None,
            wm_disabled=(has_wm and v == "disabled"),
            episode_args=episode_args,
        )
        summ = dict(
            program=str(program),
            variant=v,
            scene_set=set_id,
            n=len(res),
            episode_args=list(episode_args),
            successes=sum(1 for r in res if r.get("success")),
            harness_failures=sum(1 for r in res if r.get("harness_error")),
            program_sha=evo_target.sha(program),
            world=str(w) if w else None,
            wall_s=round(time.time() - t0, 1),
            code=provenance.code_version(),
        )
        (od / "summary.json").write_text(json.dumps(summ, indent=1))
        done[v] = summ
        print(
            json.dumps(
                {k: summ[k] for k in ("variant", "n", "successes", "harness_failures", "wall_s")}
            ),
            flush=True,
        )
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--program",
        help="a frozen program folder (program.py, and world.py for the MPC conditions)",
    )
    src.add_argument("--root", help="a development root (sessions/<name>/final/)")
    ap.add_argument(
        "--config", help="the experiment configuration (--program; default: the root's own)"
    )
    ap.add_argument("--sessions", nargs="+", help="--root: the sessions to evaluate")
    ap.add_argument(
        "--init-world", help="the starting model world, for the init variant (--program)"
    )
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--n", type=int, help="only the first n scenes")
    ap.add_argument("--variants", nargs="+", default=["final"], choices=VARIANTS)
    ap.add_argument("--hard", action="store_true", help="the stress-test environment")
    ap.add_argument(
        "--ablation",
        choices=("nominal_fixed", "nominal_pinned"),
        help="pin the physical parameters",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument(
        "--held-out", action="store_true", help="confirm that the scene set is a held-out set"
    )
    a = ap.parse_args()
    sc = Path(a.scenes).resolve()
    if ("heldout" in sc.parts or "stress" in sc.parts) and not a.held_out:
        raise SystemExit("this is a held-out scene set: confirm with --held-out")
    episode_args = (["--hard"] if a.hard else []) + (
        ["--ablation", a.ablation] if a.ablation else []
    )
    files, set_id = scenes.checked_panel(a.scenes, a.n)
    if a.program:
        if not a.config:
            raise SystemExit("--program needs --config")
        cfg = launch.root_settings(None, a.config)
        set_protocol(cfg)
        d = Path(a.program).resolve()
        world = d / "world.py" if (d / "world.py").exists() else None
        evaluate(
            d / "program.py",
            world,
            Path(a.init_world) if a.init_world else None,
            cfg,
            files,
            set_id,
            a.variants,
            Path(a.out) / d.parent.name / d.name,
            a.jobs,
            episode_args,
        )
        return
    R = Path(a.root).resolve()
    cfg = launch.root_settings(R, a.config)
    set_protocol(cfg)
    for s in a.sessions or []:
        d = R / "sessions" / s
        if not (d / "final" / "program.py").exists():
            raise SystemExit(f"{s}: no final program")
        evaluate(
            d / "final" / "program.py",
            d / "final" / "world.py",
            d / "worlds" / "w0.py",
            cfg,
            files,
            set_id,
            a.variants,
            Path(a.out) / R.name / s,
            a.jobs,
            episode_args,
        )


if __name__ == "__main__":
    main()
