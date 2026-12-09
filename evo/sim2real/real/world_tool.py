"""A session's world for a rehearsal of a program on the simulated rig (run.py program --backend sim
--world FILE): the empty table of a seed as the world's scene() fills it, and the world's own task
text. World code is a session's: like a program it runs only inside the program sandbox (run.py
starts this file there).

    python -I world_tool.py --world W.py --seed N --out DIR
        -> DIR/scene.json (the scene the simulation builds),
           DIR/task.txt (the world's goal(); absent without one),
           DIR/world.log
"""

from __future__ import annotations

import argparse
import contextlib
import json
import traceback
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import numpy as np

    from evo.sim2real.sim import practice, scenes

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "world.log", "a", buffering=1) as log:
        wns, scene, why = practice._world(a.world, scenes.empty(a.seed), a.seed, log)
        if why:
            raise SystemExit(f"the world cannot be used: {why} ({out / 'world.log'})")
        if "goal" in wns:  # (a task of the world's own: its text, as an episode gives it)
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                try:
                    text = wns["goal"](
                        json.loads(json.dumps(practice.scene_shown(scene))),
                        np.random.default_rng([int(a.seed), 79]),
                    )
                except (Exception, SystemExit) as e:
                    traceback.print_exc(limit=-6)
                    raise SystemExit(
                        f"the world's goal() failed: {type(e).__name__}: {str(e)[:200]}"
                    )
            if not isinstance(text, str) or not text.strip():
                raise SystemExit("the world's goal() gave no text")
            (out / "task.txt").write_text(text)
        (out / "scene.json").write_text(json.dumps(scene) + "\n")


if __name__ == "__main__":
    main()
