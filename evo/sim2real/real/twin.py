"""The real rig's planning and timing code (panda_twin's RealSim, fetched into external/panda_twin
by scripts/fetch_assets.py), imported with the settings the real runs used. Import this module
before anything else of that code: it reads these environment variables at import time.

  CLUTTER_GRIPPER=wedge   model twin_6522_wedge.xml: the real fin-ray fingers' outline
  TWIN_COMPLIANT=1        the real arm's joint impedance
  BOX_REAL=0, CLUTTER_TIGHT=1   (the twin's own scene settings; no effect on a program's moves)
"""

from __future__ import annotations

import os
import sys

from evo import config

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("CLUTTER_GRIPPER", "wedge")
os.environ.setdefault("TWIN_COMPLIANT", "1")
os.environ.setdefault("BOX_REAL", "0")
os.environ.setdefault("CLUTTER_TIGHT", "1")
os.environ.setdefault("MUJOCO_GL", "egl")

PT_CODE = config.external("panda_twin", "code")
for _p in (PT_CODE / "real", PT_CODE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# clutter_bench first: it imports stack_bench and the task modules, and sets the model
# (CLUTTER_GRIPPER=wedge)
import clutter_bench  # noqa: E402,F401,I001
import stack_bench as B  # noqa: E402
from panda_fk import Kin, Limits, load_calib, load_rig  # noqa: E402,F401
from real_sim import RealSenseCams, RealSim, RemoteArm, RobotStop  # noqa: E402,F401

assert str(B.MODEL).startswith(str(config.EXTERNAL)), f"not the fetched model: {B.MODEL}"
DT = B.DT  # the control frame (1/30 s)
