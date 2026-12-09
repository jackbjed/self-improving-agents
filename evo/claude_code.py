"""What the experiments' launchers share about the Claude Code CLI: which CLI to run with which
credential, the command line and environment of an isolated headless session, where an agent's
workspace may be, and the prices of the running cost estimate between the CLI's own totals."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from evo import config

# The Claude Code version of the reported sessions. command() is written for this version's flags.
CLI_VERSION = "2.1.331"
FILE_TOOLS = ("Read", "Edit", "Write", "Glob", "Grep")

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


def cli_version():
    """The installed CLI's version ("2.1.331"), or None if it does not answer."""
    try:
        answer = subprocess.run(
            [shutil.which("claude") or "claude", "--version"],
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout.split()
    except (OSError, subprocess.TimeoutExpired):
        return None
    return answer[0] if answer else None


def check_version(log=print):
    """Tells `log` when the installed CLI is not the version the reported sessions ran. (A
    stand-in, EVO_CLAUDE_CMD, has no version.)"""
    if os.environ.get("EVO_CLAUDE_CMD"):
        return
    version = cli_version()
    if version != CLI_VERSION:
        log(
            f"note: Claude Code {version or '(version unknown)'}; the reported sessions ran "
            f"{CLI_VERSION}, and the sessions' isolation is written for that version's flags"
        )


def environment(home, config_dir, **more):
    """The CLI's environment in a session: nothing of the caller's but PATH and the locale, a home
    and a configuration directory of the session's own, and what the launcher adds (the
    credential, its own variables)."""
    return dict(
        PATH=os.environ.get("PATH", "/usr/bin:/bin"),
        LANG=os.environ.get("LANG", "C.UTF-8"),
        HOME=str(home),
        CLAUDE_CONFIG_DIR=str(config_dir),
        TERM="dumb",
        DISABLE_AUTOUPDATER="1",
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
        **more,
    )


def command(
    cli,
    prompt,
    system,
    *,
    model,
    effort,
    budget_usd,
    tools=",".join(FILE_TOOLS),
    allowed=FILE_TOOLS,
    safe_mode=True,
    mcp_config=None,
    partial_messages=False,
    persistent=True,
    resume=None,
):
    """The command line of one isolated headless invocation: the tools confined to the working
    directory (--restricted), no settings, no slash commands, no MCP server but those of
    mcp_config, and nothing ever asked of a person (a tool use outside `allowed` is refused).
    --safe-mode switches MCP off, so a session with an MCP tool runs without it. system: appended
    to the CLI's system prompt; resume: the conversation to go on with."""
    return [
        cli,
        "-p",
        prompt,
        "--output-format",
        "stream-json",
        "--verbose",
        *(["--include-partial-messages"] if partial_messages else []),
        "--restricted",
        *(["--safe-mode"] if safe_mode else []),
        "--setting-sources",
        "",
        "--tools",
        tools,
        "--allowedTools",
        *allowed,
        "--permission-mode",
        "dontAsk",
        "--permission-prompts",
        "none",
        *(["--mcp-config", str(mcp_config)] if mcp_config else []),
        "--strict-mcp-config",
        "--disable-slash-commands",
        *([] if persistent else ["--no-session-persistence"]),
        "--max-budget-usd",
        f"{budget_usd:.2f}",
        "--append-system-prompt",
        system,
        "--model",
        model,
        "--effort",
        effort,
        *(["--resume", str(resume)] if resume else []),
    ]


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
