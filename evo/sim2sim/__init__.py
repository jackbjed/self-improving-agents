"""Sim2Sim: practice in MuJoCo, target ManiSkill 3 (RoboDojo's sweep_blocks task with two ARX X5 arms)."""
from evo.config import EXTERNAL

ASSETS = EXTERNAL / "sim2sim"           # fetched and converted assets (assets/sim2sim.yaml, experiments/sim2sim/README.md)
SWEEP_ASSETS = ASSETS / "robodojo_sweep"
