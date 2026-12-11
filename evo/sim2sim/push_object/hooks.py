"""push_object's changes to the PRACTICE simulator (evo.sim2sim.mj and the program interface), applied by apply() in
a process that works on push_object; sweep_blocks' processes never call it:

  - a world's XML may hold flat pieces and marks of ANY outline (outline.py), turned into plain geoms before the
    world's things are added;
  - the table's friction may go down to 0.001 (sweep_blocks: 0.02);
  - an episode lasts TIME_LIMIT_S (100 s: 2500 actions), and TimeUp names that length."""

from __future__ import annotations

_DONE = []


def apply():
    if _DONE:
        return
    from evo.sim2sim import mj
    from evo.sim2sim.push_object import outline
    from evo.sim2sim.push_object.env_constants import TIME_LIMIT_S
    from evo.sim2sim.sweep_blocks import program_api as PA

    orig_add_world, orig_rig = mj._add_world, mj._rig

    def _add_world(x, wx):
        try:
            outline.expand(wx.find("worldbody"), x.find("asset"))
        except outline.OutlineError as e:
            raise mj.WorldError(str(e))
        return orig_add_world(x, wx)

    def _rig(table):
        import numpy as np

        x = orig_rig(table)
        t = next(g for g in x.find("worldbody").findall("geom") if g.get("name") == "table")
        f = dict(mj.TABLE_DEFAULT, **(table or {})).get("friction", 1.0)
        t.set("friction", f"{float(np.clip(f, 0.001, 3.0))} {mj.S.MJ_TORSION} 0.0001")
        return x

    mj._add_world, mj._rig = _add_world, _rig
    steps = int(round(float(TIME_LIMIT_S) / PA.ACTION_S))
    mj.STEP_LIMIT = steps  # (MJTask.step reads it: done after this many actions)
    PA.TIME_LIMIT_S = float(TIME_LIMIT_S)  # (X5Robot's default limit and its TimeUp text)
    _DONE.append(True)
