"""Markers: `gpu` tests run sandboxed simulated episodes (bubblewrap and an NVIDIA GPU with EGL);
`sam3` ones need the SAM3 service; `lab` ones need the lab's internal files (the assets/*.yaml
groups fetched from a local checkout, not public). They are skipped where that is not available."""

import glob
import shutil

import pytest
import yaml

from evo import config, services


def lab_missing():
    """The first group of the lab's internal files that is not complete in external/, or None."""
    for f in sorted((config.ROOT / "assets").glob("*.yaml")):
        for g in yaml.safe_load(f.read_text())["groups"]:
            if "local" in g and not all((config.ROOT / g["dst"] / n).exists() for n in g["files"]):
                return g["name"]
    return None


def pytest_collection_modifyitems(config, items):
    gpu = shutil.which("bwrap") is not None and bool(glob.glob("/dev/nvidia*"))
    try:
        sam3 = services.alive("sam3_text")
    except Exception:
        sam3 = False
    lab = lab_missing()
    for item in items:
        if "gpu" in item.keywords and not gpu:
            item.add_marker(pytest.mark.skip(reason="needs bubblewrap and an NVIDIA GPU (EGL)"))
        if "sam3" in item.keywords and not sam3:
            item.add_marker(
                pytest.mark.skip(
                    reason="needs the SAM3 service (python -m evo.services start sam3_text)"
                )
            )
        if "lab" in item.keywords and lab:
            item.add_marker(
                pytest.mark.skip(
                    reason=f"needs the lab's internal files (assets group {lab}: "
                    "scripts/fetch_assets.py with configs/local.yaml sources)"
                )
            )
