"""Fetch the files this repository uses but does not redistribute, into external/ (gitignored).

Every assets/*.yaml lists groups of files. A group comes either from a URL (a pinned upstream
revision) or from a local checkout named in configs/local.yaml (sources:): the lab's own files,
skipped where no source is named. Each file is checked against its sha256.

    python scripts/fetch_assets.py              fetch every group whose source is available
    python scripts/fetch_assets.py --check      only report what is present, missing or different
    python scripts/fetch_assets.py --group NAME ...
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evo import config  # noqa: E402


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def groups():
    for f in sorted((ROOT / "assets").glob("*.yaml")):
        for g in yaml.safe_load(f.read_text())["groups"]:
            yield f.name, g


def source_bytes(g, name):
    if "url" in g:
        with urllib.request.urlopen(f"{g['url'].rstrip('/')}/{name}", timeout=60) as r:
            return r.read()
    return (
        Path(config.setting("sources", g["local"])).expanduser() / g.get("dir", ".") / name
    ).read_bytes()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--group", nargs="+")
    a = ap.parse_args(argv)
    bad = 0
    for manifest, g in groups():
        if a.group and g["name"] not in a.group:
            continue
        dst = ROOT / g["dst"]
        if "local" in g and not config.setting("sources", g["local"]):
            print(
                f"{manifest}:{g['name']}: skipped (lab files: configs/local.yaml "
                f"sources.{g['local']} is not set)"
            )
            continue
        have = sum(
            (dst / n).exists() and sha256((dst / n).read_bytes()) == h
            for n, h in g["files"].items()
        )
        if a.check:
            print(
                f"{manifest}:{g['name']}: {have}/{len(g['files'])} present "
                f"({g.get('license', 'license not stated')})"
            )
            bad += have < len(g["files"])
            continue
        try:
            for n, h in g["files"].items():
                p = dst / n
                if p.exists() and sha256(p.read_bytes()) == h:
                    continue
                data = source_bytes(g, n)
                if sha256(data) != h:
                    raise ValueError(f"{n}: sha256 differs from the manifest")
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
            print(f"{g['name']}: {len(g['files'])} files in {g['dst']}")
        except (OSError, ValueError) as e:
            print(f"{g['name']}: NOT fetched: {e}")
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
