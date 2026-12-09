#!/usr/bin/env python3
"""A scripted stand-in for the claude CLI, for the launcher tests of evo/sim2sim (no model call, no
credential). It takes the CLI's arguments, starts the session's MCP server from --mcp-config as the
CLI does, calls its one tool, writes files in its working directory (the workspace) and prints the
CLI's stream (stream-json: init, assistant messages with their usage, a result with the total cost).
It does the same in every session and goes past what the session refuses:

  no tool (A):  writes program.py
  otherwise:    status; saves world.py (tests/sim2sim/fixtures/world.py; with an aim where the
                session asks for one) and checks it; saves program.py; practises on one seed;
                submits to the target; finishes
"""

import json
import subprocess
import sys
import uuid
from pathlib import Path

A = sys.argv[1:]


def arg(name, d=None):
    return A[A.index(name) + 1] if name in A else d


PROGRAM = (
    "def run(robot, task):\n    print('cameras', sorted(robot.look()))\n    p = "
    "robot.state('right')['tcp_mm']\n"
    "    print(robot.move('right', (p[0], p[1], p[2] - 40), (0, 1, 0), (1, 0, 0)))\n    "
    "print(robot.home('right'))\n"
)
WORLD = (Path(__file__).resolve().parent / "fixtures" / "world.py").read_text()
USD_PER_REPLY = 0.01
sid, n = arg("--resume") or str(uuid.uuid4()), 0


def emit(e):
    print(json.dumps(e), flush=True)


def reply(text, tool=None):
    global n
    n += 1
    content = [dict(type="text", text=text)] + (
        [dict(type="tool_use", id=f"t{n}", name=tool[0], input=tool[1])] if tool else []
    )
    emit(
        dict(
            type="assistant",
            message=dict(
                id=f"msg_{sid[:8]}_{n}",
                model="stand-in",
                content=content,
                usage=dict(
                    input_tokens=100,
                    cache_creation_input_tokens=1000,
                    cache_read_input_tokens=10000,
                    output_tokens=200,
                ),
            ),
        )
    )


def write(name, body):
    reply(f"I write {name}.", ("Write", dict(file_path=name, content=body)))
    Path(name).write_text(body)


servers = json.loads(Path(arg("--mcp-config")).read_text())["mcpServers"]
emit(
    dict(
        type="system",
        subtype="init",
        session_id=sid,
        model="stand-in",
        claude_code_version="stand-in",
        cwd=str(Path.cwd()),
        mcp_servers=[dict(name=k, status="connected") for k in servers],
    )
)
if not servers:
    write("program.py", PROGRAM)
else:
    s = servers["xsim"]
    mcp = subprocess.Popen(
        [s["command"], *s["args"]],
        env=s.get("env"),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    ids = iter(range(1, 10**6))

    def rpc(method, params, notify=False):
        m = dict(jsonrpc="2.0", method=method, params=params)
        if not notify:
            m["id"] = next(ids)
        mcp.stdin.write(json.dumps(m) + "\n")
        mcp.stdin.flush()
        while not notify:
            r = json.loads(mcp.stdout.readline())
            if r.get("id") == m["id"]:
                return r

    def tool(command):
        reply(f"I run: {command}", ("mcp__xsim__run", dict(command=command)))
        text = rpc("tools/call", dict(name="run", arguments=dict(command=command)))["result"][
            "content"
        ][0]["text"]
        emit(
            dict(
                type="user",
                message=dict(content=[dict(type="tool_result", tool_use_id=f"t{n}", content=text)]),
            )
        )
        return text

    rpc(
        "initialize",
        dict(
            protocolVersion="2024-11-05",
            capabilities={},
            clientInfo=dict(name="stand-in", version="1"),
        ),
    )
    rpc("notifications/initialized", {}, notify=True)
    tool("status")
    write("world.py", WORLD)
    if tool("save_world world.py --note 'the stand-in world'").startswith(
        "REFUSED: say what this revision is for"
    ):
        # (a condition's revision says its aim)
        tool("save_world world.py --aim coverage --note 'the stand-in world'")
    tool("validate_world --seeds 1")
    write("program.py", PROGRAM)
    tool("save_program program.py --note 'the stand-in program'")
    tool("practice --seeds 1")
    tool("submit_target --diagnosis 'stand-in'")
    tool("finish")
    mcp.stdin.close()
    mcp.wait(timeout=60)
emit(
    dict(
        type="result",
        subtype="success",
        is_error=False,
        result="done",
        session_id=sid,
        num_turns=n,
        total_cost_usd=round(USD_PER_REPLY * n, 4),
    )
)
