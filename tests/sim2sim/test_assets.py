"""The converted Sim2Sim assets are the experiments' own, byte for byte
(assets/sim2sim_converted.sha256). Skipped before the conversion (experiments/sim2sim/README.md)."""

import hashlib

import pytest

from evo.config import ROOT
from evo.sim2sim import ASSETS


def test_the_converted_assets_are_the_experiments():
    want = [
        line.split()
        for line in (ROOT / "assets" / "sim2sim_converted.sha256").read_text().splitlines()
    ]
    if not (ASSETS / want[0][1]).exists():
        pytest.skip("the Sim2Sim assets are not converted yet")
    bad = [
        name
        for sha, name in want
        if hashlib.sha256((ASSETS / name).read_bytes()).hexdigest() != sha
    ]
    assert not bad, bad[:5]
