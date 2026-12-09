"""The audit of a session's tool calls (agent.audit_paths): what it lists as outside the
workspace."""

import json

from evo.sim2sim import agent


def audit(tmp_path, *calls):
    """The audit of a session whose agent made these (tool, input) calls in tmp_path/ws."""
    ws, claude = tmp_path / "ws", tmp_path / "record" / "claude"
    ws.mkdir()
    claude.mkdir(parents=True)
    content = [dict(type="tool_use", name=name, input=given) for name, given in calls]
    stream = json.dumps(dict(type="assistant", message=dict(content=content)))
    (claude / "claude_0.jsonl").write_text(stream + "\n")
    return agent.audit_paths(tmp_path / "record", ws)


def test_calls_inside_the_workspace_pass(tmp_path):
    ws = tmp_path / "ws"
    a = audit(
        tmp_path,
        ("Read", dict(file_path="program.py")),
        ("Edit", dict(file_path=f"{ws}/notes.md")),
        ("Grep", dict(pattern="move", path="docs")),
        ("Glob", dict(pattern="**/*.py")),
        ("Glob", dict(pattern=f"{ws}/docs/*.md")),
        ("Glob", dict(pattern="*.md", path="docs")),
        ("mcp__xsim__run", dict(command="status")),
    )
    assert a == dict(tool_calls=7, outside_workspace=[])


def test_paths_outside_and_other_tools_are_listed(tmp_path):
    a = audit(
        tmp_path,
        ("Read", dict(file_path="/etc/passwd")),
        ("Read", dict(file_path="../record/claude/claude_0.jsonl")),
        ("Glob", dict(pattern="*", path="/etc")),
        ("Bash", dict(command="ls")),
    )
    assert a["outside_workspace"] == [
        dict(tool="Read", path="/etc/passwd"),
        dict(tool="Read", path="../record/claude/claude_0.jsonl"),
        dict(tool="Glob", path="/etc"),
        dict(tool="Bash", input="{'command': 'ls'}"),
    ]


def test_a_glob_pattern_that_leaves_the_workspace_is_listed(tmp_path):
    patterns = ("/etc/*", "../*", "../record/**/*.jsonl", "*/../../*")
    a = audit(
        tmp_path,
        *(("Glob", dict(pattern=p)) for p in patterns),
        ("Glob", dict(pattern="../../*", path="docs")),
    )
    assert a["outside_workspace"] == [dict(tool="Glob", pattern=p) for p in (*patterns, "../../*")]
