"""evo's session (evo.sim2sim.session) with one option for sessions whose program has a world model:

  practice ... --world-model off|fixed|on   the same practice episodes with the program's world model switched off
                                            (as in the evaluation without simulation), with its dynamics fixed within
                                            the episode, or as configured

Every other command is evo's session unchanged."""

from __future__ import annotations

from evo.sim2sim.session import Session


class WorldModelSession(Session):
    def command(self, argv):
        if argv and argv[0] == "practice" and "--world-model" in argv:
            return self._practice_mode(argv)
        return super().command(argv)

    def _practice_mode(self, argv):
        """practice ... --world-model off|fixed: the same practice episodes with the program's world model switched off
        (as in the evaluation that measures what it adds), or with its dynamics fixed within the episode."""
        import copy

        argv = list(argv)
        i = argv.index("--world-model")
        mode = argv[i + 1] if i + 1 < len(argv) else ""
        del argv[i : i + 2]
        wm = (self.cfg or {}).get("world_model")
        if not wm:
            return "REFUSED: this session's program has no world model\n" + self.note()
        if mode not in ("off", "fixed", "on"):
            return "REFUSED: --world-model off, fixed or on\n" + self.note()
        if mode == "fixed" and wm.get("budget", {}).get("lock_dynamics"):
            mode = "on"  # (fixed already)
        saved = self.cfg
        self.cfg = copy.deepcopy(saved)
        if mode != "on":
            self.cfg["world_model"]["mode"] = mode
        try:
            return super().command(argv)
        finally:
            self.cfg = saved
