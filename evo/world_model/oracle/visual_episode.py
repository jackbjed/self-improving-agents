"""Offline VISUAL diagnostics of an MPC program's decisions (evaluator side only; never shown to an agent).

The frozen program runs on one scene exactly as in the shadow variant (episode.py --backend shadow: its own world model
answers; the oracle predicts the same candidates privately). In addition, on the evaluator's side only:
  - head-camera pictures of the ManiSkill target every EVERY actions and at every decision (rendering changes nothing
    in the physics);
  - every wm_reset's exact arguments and robot state, every decision's candidates and predictions (DIR/vis.pkl).
After the episode (the program's run is not slowed), render_vis.py renders with a PRIVATE world-model process:
the model world as scene(seed 0) builds it, the model after the program's own synchronization, the predicted end of
the executed candidate, and (after a dynamics change) the same candidate predicted with the episode's first build.

    envs/.maniskill/bin/python -I -m evo.world_model.oracle.visual_episode --layout L.json --program P.py
        --model-world W.py --out DIR --task-text-file T [--wm-budget JSON] [--lock] [--no-render]"""

from __future__ import annotations

import argparse
import copy
import json
import pickle
from pathlib import Path

import cv2  # noqa: E402

import evo.world_model.oracle.client as OC  # noqa: E402

EVERY = 5


def shot(env):
    rgb = env.image_depth("head")[0]
    ok, b = cv2.imencode(
        ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90]
    )
    return b.tobytes()


class Cam:
    """robot.env, with a head-camera picture of the target every EVERY actions (evaluator side)."""

    def __init__(self, env, store):
        object.__setattr__(self, "_env", env)
        object.__setattr__(self, "_store", store)

    def step(self, action):
        r = self._env.step(action)
        k = int(self._env.steps)
        if k % EVERY == 0:
            self._store[k] = shot(self._env)
        return r

    def __getattr__(self, k):
        return getattr(self._env, k)

    def __setattr__(self, k, v):
        setattr(self._env, k, v)


class VisualClient(OC.OracleClient):
    def __init__(self, world, env, robot, layout, **kw):
        super().__init__(world, env, robot, layout, **kw)
        self.vis = dict(
            world=str(world),
            layout=str(layout),
            resets=[],
            decisions=[],
            shots={int(env.steps): shot(env)},
            every=EVERY,
        )
        self.vis_out = Path(kw["log_path"]).parent
        robot.env = Cam(robot.env, self.vis["shots"])

    def wm_reset(self, objects=None, estimate=None, absent="keep", settle_s=0.0, at_s=None):
        try:
            rs = (
                dict(self.mj.history.state_at(at_s), past=True)
                if at_s is not None
                else self.mj.robot_state()
            )
        except Exception:  # noqa: BLE001
            rs = None
        st = super().wm_reset(objects, estimate, absent, settle_s, at_s=at_s)
        self.vis["resets"].append(
            dict(
                objects=copy.deepcopy(objects),
                estimate=copy.deepcopy(estimate),
                absent=absent,
                settle_s=settle_s,
                at_s=at_s,
                rs=copy.deepcopy(rs),
                k=self.R["k"],
                body=self.R["body"],
                bodies=copy.deepcopy(st.get("bodies")),
                **self._dyn_fields(),
            )
        )
        return st

    def wm_simulate(
        self, candidates, horizon_s=10.0, settle_s=0.0, record="end", frames=(), world_check=True
    ):
        k = int(self.env.steps)
        img = shot(self.env)
        r = super().wm_simulate(candidates, horizon_s, settle_s, record, frames, world_check)
        i = len(self.vis["decisions"])
        self.vis["decisions"].append(
            dict(
                k=k,
                reset=len(self.vis["resets"]) - 1,
                candidates=copy.deepcopy(candidates),
                horizon_s=horizon_s,
                settle_s=settle_s,
                outcomes=[
                    dict(
                        ok=o.get("ok"), sim_s=o.get("sim_s"), bodies=copy.deepcopy(o.get("bodies"))
                    )
                    for o in r
                ],
                **self._dyn_fields(),
            )
        )
        self.vis["shots"][f"decision_{i}"] = img
        return r

    def close(self):
        try:
            self.vis["shots"]["end"] = shot(self.env)
        except Exception:  # noqa: BLE001
            pass
        out = super().close()
        with open(self.vis_out / "vis.pkl", "wb") as f:
            pickle.dump(self.vis, f)
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", required=True)
    ap.add_argument("--program", required=True)
    ap.add_argument("--model-world", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task-text-file", required=True)
    ap.add_argument("--wm-budget", default="{}")
    ap.add_argument("--lock", action="store_true")
    ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args()
    OC.OracleClient = VisualClient
    from evo.world_model.oracle import episode as TEO

    r = TEO.episode(
        a.layout,
        a.program,
        a.out,
        Path(a.task_text_file).read_text(),
        a.model_world,
        json.loads(a.wm_budget),
        "shadow",
        a.lock,
        None,
        3,
        True,
    )
    print(
        "EPISODE",
        json.dumps(
            dict(
                success=r.get("success"),
                final_coverage=r.get("final_coverage"),
                ended=str(r.get("ended"))[:100],
            )
        ),
        flush=True,
    )
    if not a.no_render:
        from evo.world_model.oracle.render_vis import render

        print("RENDER", json.dumps(render(a.out)), flush=True)
