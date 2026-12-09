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


def out_usd(use, model):
    """The OUTPUT tokens of an invocation so far, in $. The stream's per-message usage does not have
    them (it is the count at the message's start: 8 or 16), and they were a quarter to a half of a
    session's cost. Estimated from what the stream does give: the CLI's running thinking-token
    events, plus OUT_TOKENS_PER_CHAR tokens per character of the visible text and tool inputs. The
    CLI's own totals replace it as soon as an invocation ends."""
    tokens_out = use["thinking"] + OUT_TOKENS_PER_CHAR * use["chars"]
    return tokens_out * claude_code.price(model)["output"] / 1e6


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


def mcp_config(root, record, tool):
    """Writes the CLI's MCP configuration -> its file: the session's command as the only server
    there is (`tool`), or no server at all."""
    # (xsim: the name the experiments' agents saw)
    server = dict(
        command=sys.executable, args=["-I", "-m", "evo.sim2sim.mcp_server"], env=tool_env(record)
    )
    f = Path(root) / "mcp.json"
    f.write_text(json.dumps(dict(mcpServers=dict(xsim=server) if tool else {})))
    return f


def events(p, out):
    """The events of an invocation's stream as they arrive, each line written to `out` first (a
    line that is not JSON is kept there and passed over)."""
    for line in p.stdout:
        out.write(line)
        out.flush()
        try:
            d = json.loads(line)
        except ValueError:
            continue
        yield d


def note_event(d, session, use):
    """What one event of the stream says of the session (its id, model, CLI version) and of the
    invocation's use so far (the messages' usage, thinking tokens, characters written, the CLI's
    own total once it gives one)."""
    kind, sub = d.get("type"), d.get("subtype")
    if kind == "system" and sub == "init":
        session.update(
            id=d.get("session_id") or session["id"],
            model=d.get("model") or session["model"],
            version=d.get("claude_code_version") or session["version"],
        )
    m = d.get("message") if kind == "assistant" else None
    if m and m.get("usage"):
        use["msgs"][m.get("id")] = dict(usage=m["usage"], model=m.get("model"))
    if kind == "system" and sub == "thinking_tokens":
        use["thinking"] += int(d.get("estimated_tokens_delta") or 0)
    for b in (m or {}).get("content") or []:
        if isinstance(b, dict) and b.get("type") == "text":
            use["chars"] += len(b.get("text") or "")
        elif isinstance(b, dict) and b.get("type") == "tool_use":
            use["chars"] += len(json.dumps(b.get("input")))
    if kind == "result" and d.get("total_cost_usd") is not None:
        use["cli_total"] = float(d["total_cost_usd"])


def invocation_usd(use, model):
    """An invocation's cost so far in $: the CLI's own total once it gave one, else the estimate
    from its stream (the messages' usage at API prices, and out_usd)."""
    est = sum(claude_code.usd(x["usage"], x["model"]) for x in use["msgs"].values())
    est += out_usd(use, model)
    return est if use["cli_total"] is None else use["cli_total"]


def tokens(msgs):
    """The tokens of a session's messages, by kind."""
    tok = dict(input=0, cache_read=0, cache_write=0, output=0)
    for v in msgs.values():
        u = v["usage"]
        tok["input"] += int(u.get("input_tokens") or 0)
        tok["cache_read"] += int(u.get("cache_read_input_tokens") or 0)
        tok["cache_write"] += int(u.get("cache_creation_input_tokens") or 0)
        tok["output"] += int(u.get("output_tokens") or 0)
    return tok


def run_agent(
    record, root, system, prompt, cfg, cap_usd, hours, tool=True, finished=lambda: False, again=None
):
    """The isolated Claude Code session(s) of one development stage. record: where cost.json and
    claude/ are kept. -> dict(usd, turns, tokens, wall_s, invocations, model, cli_version). Stops
    at the cap, the wall-clock limit, or when the agent ends its turn with the stage finished (it
    is asked to go on, cfg['nudges'] times, if it ends without)."""
    record, root = Path(record), Path(root)
    ws = root / "workspace"
    claude_code.check_workspace(ws)
    for n in ("home", "config"):
        (root / n).mkdir(parents=True, exist_ok=True)
    (record / "claude").mkdir(exist_ok=True)
    cli, credential = claude_code.claude_cli()
    env = claude_code.environment(
        root / "home",
        root / "config",
        **credential,
        XSIM_SESSION=str(record),
        BASH_DEFAULT_TIMEOUT_MS="3600000",
        BASH_MAX_TIMEOUT_MS="3600000",
        MCP_TOOL_TIMEOUT="3600000",
        MCP_TIMEOUT="60000",
    )
    # No shell for any agent. The session's command is an MCP tool (mcp_server.py), the only server
    # there is. (`tool`: the session has it.) --restricted confines the file tools to the workspace;
    # --safe-mode would switch MCP off, so it is used only where there is no tool (A).
    tools = ",".join(claude_code.FILE_TOOLS)
    allowed = [*claude_code.FILE_TOOLS] + (["mcp__xsim__run"] if tool else [])
    mcp = mcp_config(root, record, tool)
    t0, tot, k, msgs_all = time.time(), 0.0, 0, {}
    session = dict(id=None, model=None, version=None)
    text = prompt
    while True:
        left = cap_usd - tot
        wall_left = hours * 3600 - (time.time() - t0)
        if left <= 0.01 or wall_left <= 5:
            break
        cmd = claude_code.command(
            cli,
            text,
            system,
            model=cfg["model"],
            effort=cfg["effort"],
            budget_usd=left,
            allowed=allowed,
            safe_mode=not tool,
            mcp_config=mcp,
            resume=session["id"],
        )
        use = dict(msgs={}, thinking=0, chars=0, cli_total=None)
        inv = dict(
            invocation=k,
            started=time.strftime("%Y-%m-%d %H:%M:%S"),
            t_start=round(time.time(), 1),
            prompt=text,
            system_prompt_appended=system,
            resumed_session=session["id"],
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
                for d in events(p, out):
                    note_event(d, session, use)
                    cost = dict(
                        usd=round(tot + invocation_usd(use, session["model"]), 5),
                        turns=len(msgs_all) + len(use["msgs"]),
                        t0=t0,
                        t=round(time.time(), 1),
                        estimated=use["cli_total"] is None,
                        invocation=k,
                        model=session["model"],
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
        spent = invocation_usd(use, session["model"])
        tot += spent
        msgs_all.update({f"{k}:{i}": v for i, v in use["msgs"].items()})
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
            usd_this_invocation=round(spent, 5),
            usd_total=round(tot, 5),
            session_id=session["id"],
            assistant_messages=len(use["msgs"]),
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
    res = dict(
        usd=round(tot, 5),
        turns=len(msgs_all),
        tokens=tokens(msgs_all),
        wall_s=round(time.time() - t0, 1),
        invocations=k,
        model=session["model"],
        cli_version=session["version"],
        pricing=claude_code.price(session["model"]),
        cost_basis="API-equivalent (the CLI's own total where it gave one)",
    )
    (record / "cost.json").write_text(json.dumps(dict(res, t0=t0, t=round(time.time(), 1))))
    return res


def block_md(c, who):
    """One block of a message's content as lines of the transcript (who: the message's side)."""
    kind = c.get("type")
    if kind == "thinking":
        th = c.get("thinking") or "*(not exposed by the CLI: an empty block with a signature)*"
        return ["**Assistant (thinking):** " + th, ""]
    if kind == "text":
        return [who + str(c.get("text")), ""]
    if kind == "tool_use":
        call = json.dumps(c.get("input"), indent=1)
        return [f"**Tool call** `{c.get('name')}`:", "", "````json", call, "````", ""]
    if kind == "tool_result":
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
        head = "**Tool result**" + (" (error)" if c.get("is_error") else "") + ":"
        return [head, "", "````", "\n".join(str(x) for x in parts), "````", ""]
    return []


def event_md(d):
    """One event of the CLI's stream as lines of the transcript (none for an event it leaves
    out)."""
    t, m = d.get("type"), d.get("message")
    who = "**Assistant:** " if t == "assistant" else "**User:** "
    if t == "system" and d.get("subtype") == "init":
        return [
            f"*CLI start: model {d.get('model')}, tools {d.get('tools')}, MCP "
            f"{[s.get('name') for s in d.get('mcp_servers') or []]}, session "
            f"{d.get('session_id')}*",
            "",
        ]
    if t == "result":
        return [
            f"*CLI result: {d.get('subtype')}, turns {d.get('num_turns')}, cost "
            f"${d.get('total_cost_usd')}, stop {d.get('stop_reason')}*",
            "",
        ]
    if isinstance(m, dict) and isinstance(m.get("content"), list):
        return [x for c in m["content"] if isinstance(c, dict) for x in block_md(c, who)]
    if isinstance(m, dict) and isinstance(m.get("content"), str):
        return [who + m["content"], ""]
    return []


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
            out += event_md(d)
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


def tool_calls(record):
    """Every tool call of a session's agent, from the CLI's own streams."""
    for f in sorted((Path(record) / "claude").glob("claude_*.jsonl")):
        for line in f.read_text(errors="replace").splitlines():
            try:
                d = json.loads(line)
            except ValueError:
                continue
            m = d.get("message") if d.get("type") == "assistant" else None
            for c in (m or {}).get("content") or []:
                if isinstance(c, dict) and c.get("type") == "tool_use":
                    yield c


def outside(ws, v):
    """Is the path v (absolute, or relative to the workspace ws) outside the workspace?"""
    q = str((Path(ws) / v).resolve())
    return not (q == ws or q.startswith(ws + "/"))


def glob_outside(ws, base, pattern):
    """Can a Glob pattern, taken from the directory `base`, match outside the workspace? Its
    leading part without wildcards is outside, or a `..` comes after a wildcard."""
    parts = Path(pattern).parts
    n = next((j for j, x in enumerate(parts) if set(x) & set("*?[{")), len(parts))
    return ".." in parts[n:] or outside(ws, str(Path(base, *parts[:n])))


def audit_paths(record, ws):
    """Did the agent's tools touch anything outside its workspace? -> the paths and Glob patterns
    outside it that its tool calls named, and every call of a tool other than the session's (from
    the CLI's own stream: every Read / Edit / Write / Glob / Grep call and every shell command)."""
    ws, bad, calls = str(Path(ws).resolve()), [], 0
    for c in tool_calls(record):
        calls += 1
        name, i = c.get("name"), c.get("input") or {}
        for k in ("file_path", "path", "notebook_path"):
            v = i.get(k)
            if isinstance(v, str) and v and outside(ws, v):
                bad.append(dict(tool=name, path=v))
        pattern, base = i.get("pattern"), i.get("path")
        base = base if isinstance(base, str) else ""
        # (a `path` outside is listed above: the pattern is then not listed again)
        if name == "Glob" and isinstance(pattern, str) and not outside(ws, base):
            if glob_outside(ws, base, pattern):
                bad.append(dict(tool=name, pattern=pattern))
        if name not in ("Read", "Edit", "Write", "Glob", "Grep", "mcp__xsim__run"):
            bad.append(dict(tool=name, input=str(i)[:200]))
    return dict(tool_calls=calls, outside_workspace=bad)
