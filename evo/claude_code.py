"""What the experiments' launchers share about the Claude Code CLI: which CLI to run with which
credential, where an agent's workspace may be, and the prices of the running cost estimate between
the CLI's own totals."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from evo import config

# $ per million tokens, API-equivalent: input / cache write (5 min, 1 h) / cache read / output. Only
# the RUNNING figure uses them: the CLI's own total_cost_usd replaces it as soon as an invocation
# ends.
PRICES = {"claude-opus-5-5": dict(input=4.0, write_5m=5.0, write_1h=8.0, read=0.2, output=20.0)}


def price(model):
    return PRICES.get(str(model), PRICES["claude-opus-5-5"])


def usd(usage, model):
    """The API-equivalent cost of one message's usage (as the stream reports it)."""
    P = price(model)
    w1h = int((usage.get("cache_creation") or {}).get("ephemeral_1h_input_tokens") or 0)
    w5m = int(usage.get("cache_creation_input_tokens") or 0) - w1h
    return (
        int(usage.get("input_tokens") or 0) * P["input"]
        + w5m * P["write_5m"]
        + w1h * P["write_1h"]
        + int(usage.get("cache_read_input_tokens") or 0) * P["read"]
        + int(usage.get("output_tokens") or 0) * P["output"]
    ) / 1e6


def claude_cli() -> tuple[str, dict]:
    """The Claude Code CLI a development session runs and the credential it is given -> (command,
    {variable: value}). configs/local.yaml names one of secrets.claude_oauth_token_file (a
    subscription: `claude setup-token`) and secrets.anthropic_api_key_file (an API key).
    EVO_CLAUDE_CMD names a stand-in for the CLI (tests): no credential."""
    if os.environ.get("EVO_CLAUDE_CMD"):
        return os.environ["EVO_CLAUDE_CMD"], {}
    named = [
        k
        for k in ("claude_oauth_token_file", "anthropic_api_key_file")
        if config.setting("secrets", k)
    ]
    if len(named) != 1:
        raise RuntimeError(
            "configs/local.yaml: name one of secrets.claude_oauth_token_file and "
            "secrets.anthropic_api_key_file"
        )
    var = (
        "CLAUDE_CODE_OAUTH_TOKEN" if named[0] == "claude_oauth_token_file" else "ANTHROPIC_API_KEY"
    )
    return shutil.which("claude") or "claude", {
        var: config.secret_file(named[0]).read_text().strip()
    }


def check_workspace(ws: Path):
    """An agent's workspace must lie outside this repository, with no agent instructions (CLAUDE.md,
    AGENTS.md, ...) in it or above it: the CLI would read them. At the home directory only the
    instruction files count (its .claude is the user's own configuration, which the agent's CLI,
    with a home of its own, does not read)."""
    ws = Path(ws).resolve()
    if ws == config.ROOT or config.ROOT in ws.parents:
        raise RuntimeError(f"the workspace {ws} is inside the repository")
    for d in (ws, *ws.parents):
        names = (
            ("CLAUDE.md", "AGENTS.md")
            if d == Path.home()
            else ("CLAUDE.md", "CLAUDE.local.md", "AGENTS.md", ".claude", ".mcp.json")
        )
        bad = [n for n in names if (d / n).exists()]
        if bad:
            raise RuntimeError(
                f"{d} holds {', '.join(bad)}: an agent's workspace must have no such file in it "
                "or above it"
            )
