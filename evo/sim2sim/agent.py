"""The development agent: an isolated, headless Claude Code session (the CLI with file tools
confined to its workspace and, except for condition A, ONE MCP tool: the session's command). Every
invocation's prompt, stream and cost are kept in the session's record (claude/), with a transcript
in reading order and the workspace as the agent left it."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from evo import claude_code, config
from evo.sim2sim import prompts


def workspace(tag):
    """A new directory for an agent, outside every checkout (configs/local.yaml workspaces):
    <root>/workspace is its cwd."""
    root = config.workspaces() / f"sim2sim_{tag}_{time.strftime('%m%d_%H%M%S')}"
    (root / "workspace").mkdir(parents=True)
    return root


OUT_TOKENS_PER_CHAR = 0.53


def out_usd(extra, model):
    """The OUTPUT tokens of an invocation so far, in $. The stream's per-message usage does not have
    them (it is the count at the message's start: 8 or 16), and they were a quarter to a half of a
    session's cost. Estimated from what the stream does give: the CLI's running thinking-token
    events, plus OUT_TOKENS_PER_CHAR tokens per character of the visible text and tool inputs. The
    CLI's own totals replace it as soon as an invocation ends."""
    return (
        (extra["thinking"] + OUT_TOKENS_PER_CHAR * extra["chars"])
        * claude_code.price(model)["output"]
        / 1e6
    )


def tool_env(record):
    """The environment of the session's command (the MCP server and every episode it starts): what
    its commands need, given explicitly; nothing else is inherited from the launcher's
    environment."""
    env = dict(
        XSIM_SESSION=str(record),
        PYTHONNOUSERSITE="1",
        MUJOCO_GL="egl",
        PATH=os.environ.get("PATH", "/usr/bin:/bin"),
    )
    if os.environ.get("EVO_LOCAL_CONFIG"):
        env["EVO_LOCAL_CONFIG"] = os.environ["EVO_LOCAL_CONFIG"]
    return env


def run_agent(
    record, root, system, prompt, cfg, cap_usd, hours, tool=True, finished=lambda: False, again=None
):
    """The isolated Claude Code session(s) of one development stage. record: where cost.json and
    claude/ are kept. -> dict(usd, turns, tokens, wall_s, invocations, model). Stops at the cap, the
    wall-clock limit, or when the agent ends its turn with the stage finished (it is asked to go on,
    cfg['nudges'] times, if it ends without)."""
    record, root = Path(record), Path(root)
    ws = root / "workspace"
    claude_code.check_workspace(ws)
    for n in ("home", "config"):
        (root / n).mkdir(parents=True, exist_ok=True)
    (record / "claude").mkdir(exist_ok=True)
    cli, credential = claude_code.claude_cli()
    env = dict(
        PATH=os.environ.get("PATH", "/usr/bin:/bin"),
        LANG=os.environ.get("LANG", "C.UTF-8"),
        HOME=str(root / "home"),
        CLAUDE_CONFIG_DIR=str(root / "config"),
        TERM="dumb",
        DISABLE_AUTOUPDATER="1",
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
        XSIM_SESSION=str(record),
        BASH_DEFAULT_TIMEOUT_MS="3600000",
        BASH_MAX_TIMEOUT_MS="3600000",
    )
    env.update(credential)
    # No shell for any agent. The session's command is an MCP tool (mcp_server.py), the only server
    # there is. (`tool`: the session has it.) --restricted confines the file tools to the workspace;
    # --safe-mode would switch MCP off, so it is used only where there is no tool (A).
    tools = "Read,Edit,Write,Glob,Grep"
    # (xsim: the name the experiments' agents saw)
    allowed = ["Read", "Edit", "Write", "Glob", "Grep"] + (["mcp__xsim__run"] if tool else [])
    mcp = root / "mcp.json"
    mcp.write_text(
        json.dumps(
            dict(
                mcpServers=dict(
                    xsim=dict(
                        command=sys.executable,
                        args=["-I", "-m", "evo.sim2sim.mcp_server"],
                        env=tool_env(record),
                    )
                )
            )
            if tool
            else dict(mcpServers={})
        )
    )
    env.update(MCP_TOOL_TIMEOUT="3600000", MCP_TIMEOUT="60000")
    t0, tot, k, resume, msgs_all, model = time.time(), 0.0, 0, None, {}, None
    cost = dict(usd=0.0, turns=0, tokens={}, t0=t0, t=t0)
    text = prompt
    while True:
        left = cap_usd - tot
        wall_left = hours * 3600 - (time.time() - t0)
        if left <= 0.01 or wall_left <= 5:
            break
        cmd = (
            [cli, "-p", text, "--output-format", "stream-json", "--verbose", "--restricted"]
            + ([] if tool else ["--safe-mode"])
            + [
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
                "--mcp-config",
                str(mcp),
                "--strict-mcp-config",
                "--disable-slash-commands",
                "--max-budget-usd",
                f"{left:.2f}",
                "--append-system-prompt",
                system,
                "--model",
                cfg["model"],
                "--effort",
                cfg["effort"],
            ]
            + (["--resume", resume] if resume else [])
        )
        msgs, cli_total, extra = {}, None, dict(thinking=0, chars=0)
        inv = dict(
            invocation=k,
            started=time.strftime("%Y-%m-%d %H:%M:%S"),
            t_start=round(time.time(), 1),
            prompt=text,
            system_prompt_appended=system,
            resumed_session=resume,
            model=cfg["model"],
            effort=cfg["effort"],
            tools=tools,
            allowed_tools=allowed,
            budget_left_usd=round(left, 4),
            wall_left_s=round(wall_left, 1),
            workspace=str(ws),
            command=[
                c if c not in (text, system) else "<see prompt / system_prompt_appended>"
                for c in cmd
            ],
            stream=f"claude_{k}.jsonl (the CLI's stream-json, written line by line as it arrives: "
            "complete up to the moment it stops)",
        )
        (record / "claude" / f"invocation_{k}.json").write_text(json.dumps(inv, indent=1))
        with (
            open(record / "claude" / f"claude_{k}.jsonl", "w") as out,
            open(record / "claude" / f"claude_{k}.stderr", "w") as err,
        ):
            p = subprocess.Popen(
                cmd,
                cwd=str(ws),
                env=env,
                stdout=subprocess.PIPE,
                stderr=err,
                stdin=subprocess.DEVNULL,
                text=True,
            )
            try:
                for line in p.stdout:
                    out.write(line)
                    out.flush()
                    try:
                        d = json.loads(line)
                    except ValueError:
                        continue
                    if d.get("type") == "system" and d.get("subtype") == "init":
                        resume, model = d.get("session_id") or resume, d.get("model") or model
                    m = d.get("message") if d.get("type") == "assistant" else None
                    if m and m.get("usage"):
                        msgs[m.get("id")] = dict(usage=m["usage"], model=m.get("model"))
                    if d.get("type") == "system" and d.get("subtype") == "thinking_tokens":
                        extra["thinking"] += int(d.get("estimated_tokens_delta") or 0)
                    for b in (m or {}).get("content") or []:
                        if isinstance(b, dict) and b.get("type") == "text":
                            extra["chars"] += len(b.get("text") or "")
                        elif isinstance(b, dict) and b.get("type") == "tool_use":
                            extra["chars"] += len(json.dumps(b.get("input")))
                    if d.get("type") == "result" and d.get("total_cost_usd") is not None:
                        cli_total = float(d["total_cost_usd"])
                    est = sum(
                        claude_code.usd(x["usage"], x["model"]) for x in msgs.values()
                    ) + out_usd(extra, model)
                    cost = dict(
                        usd=round(tot + (cli_total if cli_total is not None else est), 5),
                        turns=len(msgs_all) + len(msgs),
                        t0=t0,
                        t=round(time.time(), 1),
                        estimated=cli_total is None,
                        invocation=k,
                        model=model,
                    )
                    tmp = record / "cost.tmp"
                    tmp.write_text(json.dumps(cost))
                    os.replace(tmp, record / "cost.json")
                    if cost["usd"] >= cap_usd or time.time() - t0 > hours * 3600:
                        p.terminate()
                        break
                p.wait(timeout=120)
            except Exception:
                p.kill()
                p.wait()
        est = sum(claude_code.usd(x["usage"], x["model"]) for x in msgs.values()) + out_usd(
            extra, model
        )
        tot += cli_total if cli_total is not None else est
        msgs_all.update({f"{k}:{i}": v for i, v in msgs.items()})
        why = (
            "the budget was reached"
            if tot >= cap_usd - 0.01
            else "the time limit was reached"
            if time.time() - t0 > hours * 3600
            else "the CLI ended"
        )
        inv.update(
            ended=time.strftime("%Y-%m-%d %H:%M:%S"),
            t_end=round(time.time(), 1),
            returncode=p.returncode,
            stopped_because=why,
            usd_this_invocation=round(cli_total if cli_total is not None else est, 5),
            usd_total=round(tot, 5),
            session_id=resume,
            assistant_messages=len(msgs),
        )
        (record / "claude" / f"invocation_{k}.json").write_text(json.dumps(inv, indent=1))
        try:
            # (after every invocation: a session that dies later has this much kept)
            archive(record, root)
        except Exception as e:
            (record / "claude" / "archive_error.txt").write_text(str(e))
        k += 1
        if finished() or k > int(cfg["nudges"]) or (not tool and again is None):
            break
        # (the same session is asked to go on: counted in `invocations`)
        text = again or prompts.CONTINUE
    tok = dict(input=0, cache_read=0, cache_write=0, output=0)
    for v in msgs_all.values():
        u = v["usage"]
        tok["input"] += int(u.get("input_tokens") or 0)
        tok["cache_read"] += int(u.get("cache_read_input_tokens") or 0)
        tok["cache_write"] += int(u.get("cache_creation_input_tokens") or 0)
        tok["output"] += int(u.get("output_tokens") or 0)
    res = dict(
        usd=round(tot, 5),
        turns=len(msgs_all),
        tokens=tok,
        wall_s=round(time.time() - t0, 1),
        invocations=k,
        model=model,
        pricing=claude_code.price(model),
        cost_basis="API-equivalent (the CLI's own total where it gave one)",
    )
    (record / "cost.json").write_text(json.dumps(dict(res, t0=t0, t=round(time.time(), 1))))
    return res


def transcript(record):
    """The session's transcript in reading order -> claude/transcript.md: every prompt given
    (invocation_k.json), then the CLI's stream of that invocation: the assistant's messages (what
    the CLI exposes of its thinking, its text, its tool calls) and every tool result. Complete text;
    an image in a result is named, not embedded (it is in the stream)."""
    record = Path(record)
    C = record / "claude"
    out = ["# Session transcript: " + record.name, ""]
    pm = record / "prompt.md"
    if pm.exists():
        out += [
            "## Instructions and first message (prompt.md)",
            "",
            "````",
            pm.read_text(errors="replace").rstrip(),
            "````",
            "",
        ]
    for f in sorted(C.glob("claude_*.jsonl"), key=lambda f: int(f.stem.split("_")[1])):
        k = f.stem.split("_")[1]
        iv = (
            json.loads((C / f"invocation_{k}.json").read_text())
            if (C / f"invocation_{k}.json").exists()
            else {}
        )
        out += [
            f"## Invocation {k}"
            + (
                f" ({iv.get('started')} to {iv.get('ended', 'not ended')}; "
                f"{iv.get('stopped_because', '')})"
                if iv
                else ""
            ),
            "",
        ]
        if iv.get("prompt"):
            out += ["**Prompt given:**", "", "````", str(iv["prompt"]), "````", ""]
        for line in f.read_text(errors="replace").splitlines():
            try:
                d = json.loads(line)
            except ValueError:
                continue
            t, m = d.get("type"), d.get("message")
            if t == "system" and d.get("subtype") == "init":
                out += [
                    f"*CLI start: model {d.get('model')}, tools {d.get('tools')}, MCP "
                    f"{[s.get('name') for s in d.get('mcp_servers') or []]}, session "
                    f"{d.get('session_id')}*",
                    "",
                ]
            elif t == "result":
                out += [
                    f"*CLI result: {d.get('subtype')}, turns {d.get('num_turns')}, cost "
                    f"${d.get('total_cost_usd')}, stop {d.get('stop_reason')}*",
                    "",
                ]
            elif isinstance(m, dict) and isinstance(m.get("content"), list):
                for c in m["content"]:
                    if not isinstance(c, dict):
                        continue
                    if c.get("type") == "thinking":
                        th = c.get("thinking") or ""
                        out += [
                            "**Assistant (thinking):** "
                            + (
                                th
                                if th
                                else "*(not exposed by the CLI: an empty block with a signature)*"
                            ),
                            "",
                        ]
                    elif c.get("type") == "text":
                        out += [
                            ("**Assistant:** " if t == "assistant" else "**User:** ")
                            + str(c.get("text")),
                            "",
                        ]
                    elif c.get("type") == "tool_use":
                        out += [
                            f"**Tool call** `{c.get('name')}`:",
                            "",
                            "````json",
                            json.dumps(c.get("input"), indent=1),
                            "````",
                            "",
                        ]
                    elif c.get("type") == "tool_result":
                        r = c.get("content")
                        parts = (
                            [r]
                            if isinstance(r, str)
                            else [
                                (
                                    x.get("text")
                                    if x.get("type") == "text"
                                    else f"[{x.get('type')}: in the stream file]"
                                )
                                if isinstance(x, dict)
                                else str(x)
                                for x in (r or [])
                            ]
                        )
                        out += [
                            "**Tool result**" + (" (error)" if c.get("is_error") else "") + ":",
                            "",
                            "````",
                            "\n".join(str(x) for x in parts),
                            "````",
                            "",
                        ]
            elif isinstance(m, dict) and isinstance(m.get("content"), str):
                out += [
                    ("**Assistant:** " if t == "assistant" else "**User:** ") + m["content"],
                    "",
                ]
    (C / "transcript.md").write_text("\n".join(out))
    return C / "transcript.md"


def archive(record, root):
    """Everything of a session's conversation, kept in its record (safe to call at any time, also
    for a session that failed or was stopped): claude/transcript.md; claude/cli_files/ (the CLI's
    own session file and the log of the session tool's server; not its account or settings files);
    workspace_final/ (the workspace as it stands, without the folders that are copies of records:
    feedback, practice, validation)."""
    record, root = Path(record), Path(root)
    transcript(record)
    dst = record / "claude" / "cli_files"
    for base in ("config", "home"):
        for f in (root / base).rglob("*"):
            # (its session file; the tool server's log. not its account or settings files)
            keep = ("projects" in f.parts and f.suffix == ".jsonl") or any(
                x.startswith("mcp-logs") for x in f.parts
            )
            if f.is_file() and keep and f.stat().st_size < 200_000_000:
                g = dst / base / f.relative_to(root / base)
                g.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(f, g)
    ws, wf = root / "workspace", record / "workspace_final"
    if ws.is_dir():
        if wf.exists():
            shutil.rmtree(wf)
        shutil.copytree(
            ws,
            wf,
            ignore=lambda d, names: [
                n for n in names if Path(d) == ws and n in ("feedback", "practice", "validation")
            ],
        )
    return dict(transcript=str(record / "claude" / "transcript.md"), workspace=str(wf))


def audit_paths(record, ws):
    """Did the agent's tools touch anything outside its workspace? -> the paths outside it that its
    tool calls named (from the CLI's own stream: every Read / Edit / Write / Glob / Grep call and
    every shell command)."""
    ws, bad, calls = str(Path(ws).resolve()), [], 0
    for f in sorted((Path(record) / "claude").glob("claude_*.jsonl")):
        for line in f.read_text(errors="replace").splitlines():
            try:
                d = json.loads(line)
            except ValueError:
                continue
            m = d.get("message") if d.get("type") == "assistant" else None
            for c in (m or {}).get("content") or []:
                if isinstance(c, dict) and c.get("type") == "tool_use":
                    calls += 1
                    i = c.get("input") or {}
                    for k in ("file_path", "path", "notebook_path"):
                        v = i.get(k)
                        if isinstance(v, str) and v:
                            q = (
                                str((Path(ws) / v).resolve())
                                if not v.startswith("/")
                                else str(Path(v).resolve())
                            )
                            if not (q == ws or q.startswith(ws + "/")):
                                bad.append(dict(tool=c.get("name"), path=v))
                    if c.get("name") not in (
                        "Read",
                        "Edit",
                        "Write",
                        "Glob",
                        "Grep",
                        "mcp__xsim__run",
                    ):
                        bad.append(dict(tool=c.get("name"), input=str(i)[:200]))
    return dict(tool_calls=calls, outside_workspace=bad)
