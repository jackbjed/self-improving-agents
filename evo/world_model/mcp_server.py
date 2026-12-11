"""The session's tool server: evo's (evo.sim2sim.mcp_server) with the world-model adapter applied, so that a
session's practice episodes and target submissions give the program its world model when its settings say so."""

from evo.world_model import adapter

adapter.apply()

from evo.sim2sim import mcp_server  # noqa: E402

if __name__ == "__main__":
    mcp_server.main()
