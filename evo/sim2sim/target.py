"""The target environment as the experiments use it: RoboDojo's sweep_blocks in ManiSkill
(target_run.py), run in the ManiSkill environment's Python by the harness. Everything here is the
EVALUATOR's side: no agent can call it or read what it writes, except the agent-visible payload of a
development round, which the session copies.

  run_batch              one frozen program on a list of scene files -> the private records and the
                         agent-visible payload
  evaluator_provenance   what the target's verdicts depend on (code, assets, packages, the
                         segmentation service), hashed"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from evo import config, services
from evo.sim2sim import ASSETS, SWEEP_ASSETS, provenance
from evo.sim2sim.task import TEXT

HERE = Path(__file__).resolve().parent
WALL_S = 900  # an episode's process is stopped after this: the program's budget of computing


def child_env(**extra):
    return dict(os.environ, PYTHONNOUSERSITE="1", **extra)


def maniskill(module, *args, timeout=1800):
    """`python -m module args` in the ManiSkill environment (configs/local.yaml python.maniskill),
    on the configured GPU."""
    cmd = [str(config.python("maniskill")), "-I", "-m", module] + [str(a) for a in args]
    env = child_env(CUDA_VISIBLE_DEVICES=str(config.setting("gpu", "cuda_device", default=0)))
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def run_batch(program, scene_files, private_dir, public_dir, cfg, jobs=None):
    """One frozen program on the scenes (a fresh episode each) -> (the agent-visible episodes, the
    private results). A private result says how its episode ended (launch.ending): judged; stopped
    at the wall-clock limit while the program ran (a failure of the program); or without a judged
    result of this execution (harness_error: not the program's doing)."""
    # (never into the folder of an earlier execution)
    program, private_dir = Path(program), provenance.must_be_new(private_dir)
    if public_dir:
        provenance.must_be_new(public_dir)
    txt = private_dir / "task.txt"
    txt.write_text(TEXT)

    def one(k_f):
        k, f = k_f
        d = private_dir / f"ep_{k:02d}"
        t = time.time()
        rid = provenance.new_run_id()
        args = [
            "episode",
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
        ]
        if public_dir:
            args += ["--public", Path(public_dir) / f"ep_{k:02d}"]
        stopped = False
        try:
            r = maniskill("evo.sim2sim.target_run", *args, timeout=WALL_S)
            err = None if r.returncode == 0 else r.stderr[-800:]
        except subprocess.TimeoutExpired:
            stopped, err = True, "the episode's process was stopped (wall-clock limit)"
        res, why = provenance.accept(d, rid, program, f)  # (only the result this execution wrote)
        if stopped and res is None and (d / "output.txt").exists():
            # (the runner had handed over to the program, which never finished: its own failure)
            err = None
            res = dict(success=False, ended=f"wall clock: stopped after {WALL_S} s", check=None)
        elif res is None:
            err = (str(err) + " | " if err else "") + why
            # (a result of something else: kept, but not under the name that is read)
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


# Version 2 (the execution boundary, boxed/): the hash covers every local file the episode runner
# imports, the robot's and the objects' assets, the versions of the simulator's packages, and the
# segmentation service's configuration.
EVALUATOR_VERSION = "2"
_SHA_CACHE, _DEPS = {}, {}


def _file_sha(f):
    f = Path(f)
    st = f.stat()
    k = (str(f), st.st_mtime_ns, st.st_size)
    if k not in _SHA_CACHE:
        _SHA_CACHE[k] = hashlib.sha256(f.read_bytes()).hexdigest()
    return _SHA_CACHE[k]


def _module_file(mod, base):
    """The evo package's file of the module `mod`, looked for from the repository and from the
    directory `base` (not one of the package's: None)."""
    pkg = config.ROOT / "evo"
    parts = mod.split(".")
    for root in (config.ROOT, base):
        for cand in (
            root.joinpath(*parts).with_suffix(".py"),
            root.joinpath(*parts) / "__init__.py",
        ):
            if cand.is_file() and pkg in cand.resolve().parents:
                return cand.resolve()
    return None


def _imported(n, f):
    """The files that the node n of the file f's source imports (not an import: none)."""
    if isinstance(n, ast.ImportFrom) and n.level:  # (from . import a, from ..b import c)
        rel = f.parent
        for _ in range(n.level - 1):
            rel = rel.parent
        if n.module:
            rel = rel.joinpath(*n.module.split("."))
        cands = [rel.with_suffix(".py"), rel / "__init__.py"]
        cands += [rel / (a.name + ".py") for a in n.names]
        return [c.resolve() for c in cands if c.is_file()]
    if isinstance(n, ast.Import):
        mods = [a.name for a in n.names]
    elif isinstance(n, ast.ImportFrom):
        mods = [n.module] + [n.module + "." + a.name for a in n.names]
    else:
        return []
    found = []
    for m in mods:
        # (a.b.c: the module, and the packages on the way)
        parts = m.split(".")
        for k in range(len(parts), 0, -1):
            g = _module_file(".".join(parts[:k]), f.parent)
            if g is not None:
                found.append(g)
    return found


def local_imports(entries):
    """Every file of the evo package that the entry files import, directly or not (read from their
    source: imports inside functions count). -> sorted paths."""
    seen, todo = set(), [Path(e).resolve() for e in entries]
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        try:
            tree = ast.parse(f.read_text())
        except SyntaxError:
            continue
        for n in ast.walk(tree):
            todo += _imported(n, f)
    return sorted(seen)


def _dependencies():
    """The versions of what simulates and renders, read in the ManiSkill environment (once per
    process)."""
    py = str(config.python("maniskill"))
    if py not in _DEPS:
        code = (
            "import json, sys, importlib.metadata as m\n"
            "def v(n):\n    try:\n        return m.version(n)\n    except Exception:\n        "
            "return None\n"
            "print(json.dumps(dict(python=sys.version.split()[0], **{n: v(n) for n in "
            "('mani_skill', 'sapien', 'torch', 'numpy', 'scipy', 'opencv-python', "
            "'opencv-python-headless', 'gymnasium')})))"
        )
        r = subprocess.run([py, "-I", "-c", code], capture_output=True, text=True, timeout=120)
        _DEPS[py] = (
            json.loads(r.stdout.strip().splitlines()[-1])
            if r.returncode == 0 and r.stdout.strip()
            else dict(error=r.stderr[-300:])
        )
    return _DEPS[py]


def _segmentation_service():
    """The segmentation service an episode calls, as configured (its port aside; its weights are not
    hashed, but the script names their revision)."""
    s = {k: v for k, v in services.spec("sam3_text").items() if k != "port"}
    script = config.ROOT / s["script"]
    return dict(
        config_sha256=hashlib.sha256(yaml.safe_dump(s, sort_keys=True).encode()).hexdigest(),
        script=s["script"],
        script_sha256=_file_sha(script) if script.is_file() else None,
    )


def evaluator_provenance():
    """What the target's verdicts depend on: the code the episode runner runs (every local file it
    imports, and what runs inside the sandbox), the robot's and the objects' assets, the simulator's
    packages, the segmentation service's configuration. -> dict(version, sha, files={relative path:
    sha256}, dependencies, segmentation_service, machine, code)."""
    code = local_imports(
        [HERE / "target_run.py", HERE / "boxed" / "child.py", HERE / "x5" / "build.py"]
    )
    X = ASSETS / "x5"
    assets = [
        f
        for f in sorted(SWEEP_ASSETS.rglob("*"))
        if f.is_file() and f.relative_to(SWEEP_ASSETS).parts[0] != "layouts"
    ]
    assets += [
        f for f in sorted(X.rglob("*")) if f.is_file() and "generated" not in f.relative_to(X).parts
    ]
    files = {
        str(Path(f).relative_to(config.ROOT)): _file_sha(f) for f in sorted(set(code) | set(assets))
    }
    core = dict(
        version=EVALUATOR_VERSION,
        files=files,
        dependencies=_dependencies(),
        segmentation_service=_segmentation_service(),
    )
    out = dict(core, sha=hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()[:16])
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        out["machine"] = dict(
            gpus=sorted(set(r.stdout.strip().splitlines())), note="recorded, not part of the hash"
        )
    except Exception:
        out["machine"] = dict(gpus=None)
    # (recorded, not part of the hash: the hash is of the files themselves)
    out["code"] = provenance.code_version()
    return out


def evaluator_sha():
    return evaluator_provenance()["sha"]
