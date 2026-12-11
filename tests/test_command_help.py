"""Every command the READMEs document answers --help: exit status 0, a usage text, and nothing
written, neither in the working folder nor anywhere in the repository."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from evo import config

# (the environment each command runs in, as the READMEs give it)
COMMANDS = {
    "core": [
        "-m evo.services",
        "-m evo.sim2sim.launch",
        "-m evo.sim2sim.evaluate",
        "-m evo.sim2sim.scenes",
        "-m evo.sim2sim.aggregate",
        "-m evo.sim2sim.x5.build",
        "-m evo.sim2real.claude",
        "-m evo.sim2real.evaluate",
        "-m evo.sim2real.feedback",
        "-m evo.sim2real.no_sim",
        "-m evo.sim2real.real.run",
        "-m evo.world_model.launch",
        "-m evo.world_model.evaluate",
        "-m evo.world_model.aggregate",
        "-m evo.world_model.oracle.evaluate",
        "-m evo.world_model.oracle.prediction_errors",
        "-m evo.world_model.oracle.ranking",
        "scripts/fetch_assets.py",
        "experiments/sim2sim/push_object/results/push_object_tables.py",
    ],
    "maniskill": [
        "-m evo.sim2sim.target_run",
        "-m evo.sim2sim.sweep_blocks.looks",
        "-m evo.sim2sim.push_object.make_splits",
        "-m evo.sim2sim.push_object.make_hard",
        "-m evo.sim2sim.push_object.reference",
        "-m evo.world_model.oracle.visual_episode",
        "-m evo.world_model.oracle.counterfactual",
        "-m evo.world_model.oracle.render_vis",
    ],
    "usd": ["evo/sim2sim/sweep_blocks/extract_assets.py"],
}
SKIP = {".venv", "envs", "external", ".git", "__pycache__", ".pytest_cache"}


def _interpreter(env):
    if env == "core":
        return sys.executable
    try:
        return str(config.python(env))
    except (RuntimeError, FileNotFoundError):
        p = config.ROOT / "envs" / f".{env}" / "bin" / "python"  # (scripts/setup_env.sh's location)
        return str(p) if p.exists() else None


def _files():
    out = {}
    for d, dirs, files in os.walk(config.ROOT):
        dirs[:] = [x for x in dirs if x not in SKIP]
        for f in files:
            p = Path(d) / f
            out[str(p)] = p.stat().st_mtime_ns
    return out


@pytest.mark.parametrize(
    "env,command", [(env, c) for env, cs in COMMANDS.items() for c in cs], ids=lambda x: str(x)
)
def test_help(env, command, tmp_path):
    py = _interpreter(env)
    if py is None:
        pytest.skip(f"no {env} environment (scripts/setup_env.sh {env})")
    args = command.split()
    if not args[0].startswith("-"):
        args = [str(config.ROOT / args[0])]
    before = _files()
    r = subprocess.run(
        [py, "-I", *args, "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
        env={
            k: v
            for k, v in os.environ.items()
            if k not in ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN")
        },
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert "usage" in r.stdout.lower(), r.stdout[:500]
    assert not any(tmp_path.iterdir()), sorted(p.name for p in tmp_path.iterdir())
    assert _files() == before, "the command wrote into the repository"
