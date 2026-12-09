"""Shared fixtures of the Sim2Sim tests. Tests that use `maniskill_ready` need the ManiSkill
environment (configs/local.yaml python.maniskill), the converted assets
(experiments/sim2sim/README.md), a GPU and, for target episodes, the SAM3 text service; they are
skipped where those are missing."""

import subprocess
from pathlib import Path

import pytest

from evo import config, services
from evo.sim2sim import SWEEP_ASSETS

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _missing():
    try:
        config.python("maniskill")
    except (RuntimeError, FileNotFoundError) as e:
        return str(e)
    if (
        not (SWEEP_ASSETS / "broom.json").exists()
        or not (SWEEP_ASSETS.parent / "x5" / "generated" / "dual_x5.xml").exists()
    ):
        return "the Sim2Sim assets are not converted (experiments/sim2sim/README.md)"
    if subprocess.run(["which", "bwrap"], capture_output=True).returncode != 0:
        return "bubblewrap (bwrap) is not installed"
    if not services.alive("sam3_text"):
        return "the SAM3 text service is not running (python -m evo.services start sam3_text)"
    return None


@pytest.fixture(scope="session")
def maniskill_ready():
    why = _missing()
    if why:
        pytest.skip(why)
