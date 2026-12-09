"""Repository paths and the machine-local configuration (configs/local.yaml, or the file named by
EVO_LOCAL_CONFIG)."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
EXPERIMENTS = ROOT / "experiments"
EXTERNAL = ROOT / "external"  # files fetched by scripts/fetch_assets.py
RUNS = ROOT / "runs"  # default output root of experiments


@lru_cache(None)
def local() -> dict:
    f = Path(os.environ.get("EVO_LOCAL_CONFIG", CONFIGS / "local.yaml"))
    if not f.exists():
        raise FileNotFoundError(
            f"{f} is missing: copy configs/local.example.yaml to configs/local.yaml and fill it in"
        )
    return yaml.safe_load(f.read_text()) or {}


def setting(*keys, default=None):
    """A nested value of the local configuration, e.g. setting("python", "sam3")."""
    v = local()
    for k in keys:
        if not isinstance(v, dict) or k not in v:
            return default
        v = v[k]
    return v


def python(env: str) -> Path:
    """The interpreter of one of the separate environments (sam3, maniskill, robot); a relative path
    is the repository's."""
    p = setting("python", env)
    p = ROOT / Path(p).expanduser() if p else None
    if p is None or not p.exists():
        raise RuntimeError(f"configs/local.yaml: python.{env} is not set or does not exist")
    return p


def secret_file(name: str) -> Path:
    p = setting("secrets", name)
    if not p or not Path(p).expanduser().is_file():
        raise RuntimeError(f"configs/local.yaml: secrets.{name} does not name an existing file")
    return Path(p).expanduser()


def workspaces() -> Path:
    return Path(setting("workspaces", default="/var/tmp/evo-workspaces")).expanduser()


def external(*parts) -> Path:
    """A fetched file (scripts/fetch_assets.py)."""
    p = EXTERNAL.joinpath(*parts)
    if not p.exists():
        raise FileNotFoundError(
            f"{p} is missing: run scripts/fetch_assets.py (assets/*.yaml: the groups with "
            "`local:` are the "
            "lab's files, fetched only where configs/local.yaml names their source)"
        )
    return p
