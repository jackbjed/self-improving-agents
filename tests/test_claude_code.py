"""What the launchers share about the Claude Code CLI (claude_code.py): the command line of an
isolated session, its environment, the version check, where a workspace may be."""

import pytest

from evo import claude_code, config

# The flags of the reported sessions (Claude Code 2.1.331). A session's isolation is these flags:
# a change here is a change of protocol.
HEAD = ["claude", "-p", "PROMPT", "--output-format", "stream-json", "--verbose"]
FILES = ["Read", "Edit", "Write", "Glob", "Grep"]
NEVER_ASKS = ["--permission-mode", "dontAsk", "--permission-prompts", "none"]


def tail(budget):
    return [
        *["--max-budget-usd", budget, "--append-system-prompt", "SYSTEM"],
        *["--model", "claude-opus-5-5", "--effort", "xhigh"],
    ]


def command(**more):
    return claude_code.command(
        "claude", "PROMPT", "SYSTEM", model="claude-opus-5-5", effort="xhigh", **more
    )


def test_command_of_a_session_with_file_tools_only():
    # (the no-simulator baseline's writer: nothing kept of the conversation)
    assert command(budget_usd=5, persistent=False) == [
        *HEAD,
        "--restricted",
        "--safe-mode",
        *["--setting-sources", "", "--tools", "Read,Edit,Write,Glob,Grep"],
        *["--allowedTools", *FILES],
        *NEVER_ASKS,
        "--strict-mcp-config",
        "--disable-slash-commands",
        "--no-session-persistence",
        *tail("5.00"),
    ]


def test_command_of_a_session_with_an_mcp_tool():
    # (Sim2Sim: no --safe-mode, which would switch the tool off; its one server; resumed)
    assert command(
        budget_usd=12.345,
        allowed=[*FILES, "mcp__xsim__run"],
        safe_mode=False,
        mcp_config="/w/mcp.json",
        resume="abc",
    ) == [
        *HEAD,
        "--restricted",
        *["--setting-sources", "", "--tools", "Read,Edit,Write,Glob,Grep"],
        *["--allowedTools", *FILES, "mcp__xsim__run"],
        *NEVER_ASKS,
        *["--mcp-config", "/w/mcp.json", "--strict-mcp-config"],
        "--disable-slash-commands",
        *tail("12.35"),
        *["--resume", "abc"],
    ]


def test_command_of_a_session_with_one_shell_command():
    # (Sim2Real: Bash for the practice command only)
    assert command(
        budget_usd=0.01,
        tools="Read,Edit,Write,Glob,Grep,Bash",
        allowed=[*FILES, "Bash(/s/practice *)", "Bash(/s/practice)"],
        partial_messages=True,
    ) == [
        *HEAD,
        "--include-partial-messages",
        "--restricted",
        "--safe-mode",
        *["--setting-sources", "", "--tools", "Read,Edit,Write,Glob,Grep,Bash"],
        *["--allowedTools", *FILES, "Bash(/s/practice *)", "Bash(/s/practice)"],
        *NEVER_ASKS,
        "--strict-mcp-config",
        "--disable-slash-commands",
        *tail("0.01"),
    ]


def test_environment_holds_nothing_of_the_caller(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "the caller's")
    monkeypatch.setenv("PATH", "/bin")
    env = claude_code.environment("/s/home", "/s/config", EVO_SESSION="/s")
    assert env.pop("PATH") == "/bin" and env.pop("LANG")
    assert env == dict(
        HOME="/s/home",
        CLAUDE_CONFIG_DIR="/s/config",
        TERM="dumb",
        DISABLE_AUTOUPDATER="1",
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
        EVO_SESSION="/s",
    )


def stand_in(tmp_path, monkeypatch, answer):
    """A `claude` on PATH that answers --version with `answer` (None: no claude at all)."""
    monkeypatch.delenv("EVO_CLAUDE_CMD", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    if answer is not None:
        cli = tmp_path / "claude"
        cli.write_text(f"#!/bin/sh\necho '{answer}'\n")
        cli.chmod(0o755)


@pytest.mark.parametrize(
    "answer, version, noted",
    [
        (f"{claude_code.CLI_VERSION} (Claude Code)", claude_code.CLI_VERSION, False),
        ("9.9.9 (Claude Code)", "9.9.9", True),
        (None, None, True),
    ],
)
def test_version_check(tmp_path, monkeypatch, answer, version, noted):
    stand_in(tmp_path, monkeypatch, answer)
    notes = []
    assert claude_code.cli_version() == version
    claude_code.check_version(notes.append)
    assert bool(notes) == noted and all(claude_code.CLI_VERSION in n for n in notes)


def test_version_check_skips_a_stand_in(tmp_path, monkeypatch):
    stand_in(tmp_path, monkeypatch, "9.9.9")
    monkeypatch.setenv("EVO_CLAUDE_CMD", "/a/stand-in")
    notes = []
    claude_code.check_version(notes.append)
    assert notes == []


def test_workspace_must_be_outside_the_repository_and_free_of_instructions(tmp_path):
    with pytest.raises(RuntimeError, match="inside the repository"):
        claude_code.check_workspace(config.ROOT / "runs" / "w")
    ws = tmp_path / "a" / "workspace"
    ws.mkdir(parents=True)
    claude_code.check_workspace(ws)
    (tmp_path / "CLAUDE.md").write_text("instructions")
    with pytest.raises(RuntimeError, match="CLAUDE.md"):
        claude_code.check_workspace(ws)
