"""evo's Sim2Sim launcher (evo.sim2sim.launch: prepare, init, run, evaluate) with the world-model adapter applied: a
root whose settings have a "world_model" entry runs condition D (EVO) with the world model, i.e. EVO-MPC or
Ada-EVO-MPC; any other root runs evo's launcher unchanged. A push_object root's "protocol" setting is exported to
every process the launcher starts.

    python -I -m evo.world_model.launch prepare --root ROOT --config CONFIG.json
    python -I -m evo.world_model.launch init    --root ROOT --starting-artifacts
    python -I -m evo.world_model.launch run     --root ROOT --cond D --name EVO_MPC_1     (a paid model session)

init --starting-artifacts takes the protocol's published zero-shot program and starting world
(experiments/sim2sim/push_object/programs) instead of writing them in two paid sessions. For the scripted stand-in
(no model call): EVO_CLAUDE_CMD=tests/sim2sim/fake_claude.py."""

import sys
from pathlib import Path

from evo.world_model import adapter
from evo.world_model.tasks import set_protocol

adapter.apply()

from evo.sim2sim import launch  # noqa: E402


def main():
    argv = sys.argv[1:]
    if "-h" in argv or "--help" in argv:
        print(
            __doc__
        )  # (this launcher's own option, --starting-artifacts; evo's launcher prints the others)
        launch.main()
    artifacts = "--starting-artifacts" in argv
    if artifacts:
        sys.argv.remove("--starting-artifacts")
        argv.remove("--starting-artifacts")
    if "--root" in argv:
        R = Path(argv[argv.index("--root") + 1]).resolve()
        cfgf = argv[argv.index("--config") + 1] if "--config" in argv else None
        cfg = launch.root_settings(R, cfgf)
        set_protocol(cfg)
        adapter._CFG[str(R)] = cfg
        if artifacts and argv[0] == "init":
            from evo.world_model import prepare

            prepare.init_from_artifacts(R, cfg)
    launch.main()


if __name__ == "__main__":
    main()
