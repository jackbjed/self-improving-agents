"""The coding agent of a development session: a headless, isolated Claude Code session.

    python -m evo.sim2real.claude run --ask "$(cat TASK.txt)" --out runs/sim2real/NAME
        [--budget-usd 50] [--max-hours 6]
    python -m evo.sim2real.claude run --out OUT2 --continue-from OUT --feedback PACK [--ask "..."]
        [--fixed-world]
    python -m evo.sim2real.claude run --out OUT --resume
    python -m evo.sim2real.claude brief --ask "..." [--continue-from OUT --feedback PACK
        [--fixed-world]]
        (no model call)

Isolation: the agent runs in its own workspace outside the repository (session.py), with the file
tools and ONE shell command (Bash restricted to `<root>/practice ...`), no MCP servers, no settings,
no memory, no slash commands, a home and configuration directory of its own, and the credential
named in configs/local.yaml (a subscription token or an API key). The launcher enforces the budget
(the CLI's API-equivalent cost) and the wall time, and stops the agent shortly after its final
submit. Every invocation's stream is kept (claude/claude_<k>.jsonl), with cost.json, transcript.md
and session.jsonl as it runs.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from evo import claude_code, config

from .session import NUDGE, Session

MODEL, EFFORT = "claude-opus-5-5", "xhigh"
TOOLS = "Read,Edit,Write,Glob,Grep,Bash"
NUDGES = 3  # invocations in a row that end without a final submit
# after the final submit the agent may end its turn by itself; it is stopped this much later
END_GRACE_S = 180.0
RESUMED = (
    "The session was interrupted and goes on now. Your workspace is as you left it: your files, "
    "notes.md, pictures/. The versions, "
    "the worlds and all episode results are kept (read_program, read_world, read_output, "
    "view_images). "
)
CUT = (
    "\n\nThis session started earlier; the conversation so far is gone. You keep your notes "
    "(notes.md in the workspace), your files there, "
    "the versions (read_program), the worlds (read_world) and all episode results (read_output, "
    "view_images).\n\nThe versions:\n{versions}\n\n{results}{worlds}\n"
)


def agent_env(s, home, cfg):
    """The CLI's environment: nothing of the caller's but PATH and the locale; a home and
    configuration directory of the session's own; the credential of configs/local.yaml
    (claude_code.claude_cli)."""
    return dict(
        PATH=os.environ.get("PATH", "/usr/bin:/bin"),
        LANG=os.environ.get("LANG", "C.UTF-8"),
        HOME=str(home),
        CLAUDE_CONFIG_DIR=str(cfg),
        **claude_code.claude_cli()[1],
        EVO_SESSION=str(s.dir),
        TERM="dumb",
        BASH_DEFAULT_TIMEOUT_MS="3600000",
        BASH_MAX_TIMEOUT_MS="3600000",  # (run_episodes takes minutes)
        DISABLE_AUTOUPDATER="1",
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
    )


def claude_cmd(s, prompt, budget_left, model, effort, resume=None):
    c = [
        claude_code.claude_cli()[0],
        "-p",
        prompt,
        "--output-format",
        "stream-json",
        "--verbose",
        "--include-partial-messages",
        "--restricted",
        "--safe-mode",
        "--setting-sources",
        "",
        "--tools",
        TOOLS,
        "--allowedTools",
        "Read",
        "Edit",
        "Write",
        "Glob",
        "Grep",
        f"Bash({s.cmd} *)",
        f"Bash({s.cmd})",
        "--permission-mode",
        "dontAsk",
        "--permission-prompts",
        "none",
        "--strict-mcp-config",
        "--disable-slash-commands",
        "--max-budget-usd",
        f"{max(budget_left, 0.01):.2f}",
        "--append-system-prompt",
        s.instructions(),
        "--model",
        model,
        "--effort",
        effort,
    ]
    return c + (["--resume", str(resume)] if resume else [])


class Pump:
    """The CLI's stream (stream-json) -> the session's records as it runs: claude_<k>.jsonl (the
    stream), cost.json (the earlier invocations' totals + this one's messages priced by
    claude_code.PRICES, replaced by the CLI's own total when it comes), transcript.md and
    session.jsonl."""

    def __init__(self, s, k, before):
        self.s, self.k, self.before = s, k, dict(before)
        self.msgs, self.results, self.init, self.compactions, self.denials = {}, [], None, 0, []
        self.kinds, self.limits, self.cur = {}, {}, None
        self.turns0 = int(before.get("turns") or 0)
        self.out = open(s.dir / "claude" / f"claude_{k}.jsonl", "a")
        self.write()

    def usd_of(self, m):
        return claude_code.usd(m["usage"], m.get("model"))

    def tokens(self):
        t = dict(input=0, cached=0, cache_write=0, output=0)
        for m in self.msgs.values():
            u = m["usage"]
            t["input"] += (
                int(u.get("input_tokens") or 0)
                + int(u.get("cache_read_input_tokens") or 0)
                + int(u.get("cache_creation_input_tokens") or 0)
            )
            t["cached"] += int(u.get("cache_read_input_tokens") or 0)
            t["cache_write"] += int(u.get("cache_creation_input_tokens") or 0)
            t["output"] += int(u.get("output_tokens") or 0)
        return t

    def own(self):
        """This invocation's spending: the CLI's total if it has come, else the messages priced."""
        if self.results and self.results[-1].get("total_cost_usd") is not None:
            tot, base = (
                float(self.results[-1]["total_cost_usd"]),
                float(self.before.get("cli_total_resumed") or 0.0),
            )
            # (a resumed conversation's total holds the earlier ones')
            return tot - base if tot >= base else tot
        return sum(self.usd_of(m) for m in self.msgs.values())

    def write(self):
        t0, t = self.before.get("tokens") or {}, self.tokens()
        c = dict(
            usd=round(float(self.before.get("usd") or 0.0) + self.own(), 5),
            turns=self.turns0 + len(self.msgs),
            t0=self.before.get("t0"),
            tokens={k: int(t0.get(k) or 0) + v for k, v in t.items()},
            invocation=self.k,
            estimated=not self.results,
            t=round(time.time(), 1),
        )
        f = self.s.dir / "cost.json"
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(c))
        os.replace(tmp, f)
        return c

    def line(self, line):
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            self.out.write(line if line.endswith("\n") else line + "\n")
            self.out.flush()
            return
        s, kind = self.s, e.get("type")
        if kind == "stream_event":  # (partial messages: only the token counts are taken)
            ev = e.get("event") or {}
            if ev.get("type") == "message_start":
                m = ev.get("message") or {}
                self.cur = m.get("id")
                if self.cur and m.get("model") != "<synthetic>":
                    self.msgs.setdefault(self.cur, dict(usage={}, model=m.get("model"), new=True))[
                        "usage"
                    ].update({k: v for k, v in (m.get("usage") or {}).items() if v is not None})
            elif ev.get("type") == "message_delta" and self.cur in self.msgs:
                self.msgs[self.cur]["usage"].update(
                    {k: v for k, v in (ev.get("usage") or {}).items() if v is not None}
                )
                self.out.write(
                    json.dumps(
                        dict(
                            type="usage",
                            id=self.cur,
                            usage=self.msgs[self.cur]["usage"],
                            t=round(time.time(), 1),
                        )
                    )
                    + "\n"
                )
                self.out.flush()
                self.write()
            return
        if kind == "system" and e.get("subtype") in ("thinking_tokens", "ui_invalidate"):
            return
        self.out.write(line if line.endswith("\n") else line + "\n")
        self.out.flush()
        key = f"{kind}/{e.get('subtype')}" if e.get("subtype") else str(kind)
        self.kinds[key] = self.kinds.get(key, 0) + 1
        # (the subscription's usage limits, as the CLI is told)
        if isinstance(e.get("rate_limit_info"), dict):
            info = e["rate_limit_info"]
            wins = dict(info.get("unifiedWindows") or {})
            if not wins and info.get("rateLimitType"):
                wins = {
                    info["rateLimitType"]: dict(
                        utilization=info.get("utilization"),
                        resetsAt=info.get("resetsAt"),
                        status=info.get("status"),
                    )
                }
            for w, v in wins.items():
                rec = self.limits.setdefault(w, dict(first=v.get("utilization"), n=0))
                rec.update(
                    last=v.get("utilization"),
                    status=v.get("status"),
                    resets_at=v.get("resetsAt"),
                    n=rec["n"] + 1,
                )
        if kind == "system" and e.get("subtype") == "init":
            self.init = {
                k: e.get(k)
                for k in (
                    "model",
                    "tools",
                    "mcp_servers",
                    "permissionMode",
                    "claude_code_version",
                    "session_id",
                    "slash_commands",
                    "agents",
                    "skills",
                    "plugins",
                    "apiKeySource",
                )
                if k in e
            }
        elif kind == "system" and e.get("subtype") in ("compact_boundary", "compact"):
            self.compactions += 1
            s._md("### (the CLI compacted the conversation)")
        elif kind == "assistant":
            m = e.get("message") or {}
            # (the CLI's own notice, e.g. of a limit: not a reply)
            if m.get("model") == "<synthetic>":
                s._md(
                    "(the CLI: "
                    + " ".join(
                        c.get("text", "") for c in m.get("content") or [] if c.get("type") == "text"
                    )[:400]
                    + ")"
                )
                return
            rec = self.msgs.setdefault(
                m.get("id") or f"m{len(self.msgs)}", dict(usage={}, model=m.get("model"), new=True)
            )
            new = rec.pop("new", False)
            # (an assistant event's output count is the message's start)
            for k, v in (m.get("usage") or {}).items():
                if v is not None and not (
                    k == "output_tokens" and int(v) < int(rec["usage"].get(k) or 0)
                ):
                    rec["usage"][k] = v
            for c in m.get("content") or []:
                if c.get("type") == "text" and c.get("text"):
                    s._md(c["text"])
                # (the practice command writes its own entry)
                elif c.get("type") == "tool_use" and c.get("name") != "Bash":
                    inp = {
                        k: (v if len(str(v)) < 400 else f"<{len(str(v))} chars>")
                        for k, v in (c.get("input") or {}).items()
                    }
                    s._md(f"**{c.get('name')}** `{json.dumps(inp)[:600]}`")
            c = self.write()
            if new:
                s._md(f"## turn {c['turns']}: spent ${c['usd']:.2f} of ${s.budget:.2f}")
                s._jsonl(
                    kind="turn",
                    turn=c["turns"],
                    spent=c["usd"],
                    tokens=rec["usage"],
                    model=rec["model"],
                )
        elif kind == "result":
            self.results.append(e)
            self.denials += [
                dict(tool=d.get("tool_name"), input=str(d.get("tool_input"))[:300])
                for d in e.get("permission_denials") or []
            ]
            self.write()

    def close(self):
        self.out.close()


def invoke(s, prompt, k, before, model, effort, wall_left_s, resume=None, env=None, log=print):
    """One invocation of the CLI, to its end, the budget, the wall limit or the session's final
    submit."""
    d = s.dir / "claude"
    home, cfg = d / "home", d / "config"
    home.mkdir(parents=True, exist_ok=True)
    cfg.mkdir(exist_ok=True)
    left = s.budget - float(before.get("usd") or 0.0)
    cmd = claude_cmd(s, prompt, left, model, effort, resume)
    env = env if env is not None else agent_env(s, home, cfg)
    instr = s.instructions()
    json.dump(
        dict(
            cmd=[c if c not in (prompt, instr) else f"<{len(c)} chars>" for c in cmd],
            env=sorted(env),
            budget_left=round(left, 4),
            resume=resume,
            t=time.time(),
        ),
        open(d / f"invocation_{k}.json", "w"),
        indent=1,
    )
    (d / f"prompt_{k}.md").write_text(prompt)
    pump = Pump(s, k, before)
    err = open(d / f"claude_{k}.stderr", "w")
    t0 = time.time()
    p = subprocess.Popen(
        cmd,
        cwd=str(s.ws),
        env=env,
        stdout=subprocess.PIPE,
        stderr=err,
        stdin=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    th = threading.Thread(target=lambda: [pump.line(x) for x in p.stdout], daemon=True)
    th.start()
    why, ended_at = None, None
    while p.poll() is None:
        time.sleep(0.5)
        if (s.dir / "ended").exists():  # (the final submit: the CLI is stopped a little later)
            ended_at = ended_at or time.time()
            if time.time() - ended_at > END_GRACE_S:
                why = "submitted"
                break
        elif time.time() - t0 > wall_left_s:
            why = "wall"
            break
        elif float(before.get("usd") or 0.0) + pump.own() >= s.budget:
            why = "budget"
            break
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    th.join(timeout=60)
    cost = pump.write()
    pump.close()
    err.close()
    last = pump.results[-1] if pump.results else {}
    rec = dict(
        k=k,
        exit=p.returncode,
        stopped=why,
        wall_s=round(time.time() - t0, 1),
        usd=round(pump.own(), 5),
        estimated=not pump.results,
        estimate_usd=round(sum(pump.usd_of(m) for m in pump.msgs.values()), 5),
        events=pump.kinds,
        rate_limits=pump.limits,
        cli_total_usd=last.get("total_cost_usd"),
        subtype=last.get("subtype"),
        is_error=bool(last.get("is_error")),
        num_turns=last.get("num_turns"),
        result_text=str(last.get("result") or "")[:1500],
        usage=last.get("usage"),
        model_usage=last.get("modelUsage"),
        init=pump.init,
        replies=len(pump.msgs),
        tokens=pump.tokens(),
        compactions=pump.compactions,
        denials=pump.denials[:50],
        resumed=resume,
        session_id=(pump.init or {}).get("session_id"),
    )
    json.dump(rec, open(d / f"session_{k}.json", "w"), indent=1)
    log(
        f"invocation {k}: {rec['subtype'] or rec['stopped'] or 'ended'}; {rec['replies']} "
        f"replies, ${rec['usd']:.2f} "
        f"({'estimated' if rec['estimated'] else 'the CLI total'}), {rec['wall_s']:.0f} s; spent "
        f"${cost['usd']:.2f} of ${s.budget:.2f}"
    )
    return rec, cost


def run_session(s, model, effort, env=None, log=print):
    """The session, to its end -> how it ended (None: stopped unfinished; --resume goes on)."""
    st = s.state
    if st.get("ended"):
        return s.finish(agent_record(s, env))
    t0, stop = time.time(), None
    s._t0 = t0
    try:
        while not st["ended"]:
            cost = s.cost()
            wall_left = s.max_hours * 3600 - st["wall_s"] - (time.time() - t0)
            if wall_left <= 0:
                st["ended"] = f"wall time: {s.max_hours:g} h"
                break
            if s.budget - float(cost.get("usd") or 0.0) < 0.02 * s.budget:
                st["ended"] = "budget"
                break
            inv = st["invocations"]
            sid = next(
                (
                    i.get("session_id")
                    for i in reversed(inv)
                    if i.get("session_id") and i.get("resumable", True)
                ),
                None,
            )
            if not inv:
                prompt = s.first_message()
            elif sid and st.get("nudge"):
                prompt = NUDGE + " " + s.budget_note()
            elif sid:
                prompt = RESUMED + s.budget_note()
            else:  # (no conversation to resume: a new one from what is kept)
                vs = "\n".join(
                    f"v{v} ({m['lines']} lines): {m['note']} | practice: "
                    + (s._practice(m["runs"]) or "not run")
                    for v, m in enumerate(st["versions"])
                )
                prompt = (
                    s.task_text()
                    + CUT.format(
                        versions=vs or "none yet", results=s.results_line(), worlds=s._worlds_text()
                    )
                    + s.budget_note()
                )
            before = dict(
                usd=float(cost.get("usd") or 0.0),
                turns=int(cost.get("turns") or 0),
                tokens=cost.get("tokens") or {},
                t0=time.time(),
                cli_total_resumed=float(
                    next(
                        (
                            i.get("cli_total_usd") or 0.0
                            for i in reversed(inv)
                            if i.get("session_id") == sid
                        ),
                        0.0,
                    )
                )
                if sid
                else 0.0,
            )
            rec, cost = invoke(
                s, prompt, len(inv), before, model, effort, wall_left, resume=sid, env=env, log=log
            )
            # (the practice command wrote it meanwhile)
            s.state = st = json.loads((s.dir / "state.json").read_text())
            st["invocations"].append(
                {
                    k: rec[k]
                    for k in (
                        "k",
                        "exit",
                        "stopped",
                        "wall_s",
                        "usd",
                        "estimated",
                        "cli_total_usd",
                        "subtype",
                        "is_error",
                        "num_turns",
                        "replies",
                        "tokens",
                        "compactions",
                        "session_id",
                        "resumed",
                        "estimate_usd",
                        "rate_limits",
                    )
                }
            )
            st["turn"], st["usd"], st["tokens"] = (
                int(cost["turns"]),
                float(cost["usd"]),
                cost["tokens"],
            )
            st["notes"], st["nudge"] = s.notes(), False
            if st.get("ended"):
                break
            if rec["stopped"] == "wall":
                st["ended"] = f"wall time: {s.max_hours:g} h"
            elif rec["stopped"] == "budget" or rec["subtype"] == "error_max_budget_usd":
                st["ended"] = "budget"
            elif rec["is_error"] or rec["subtype"] != "success" or rec["exit"] != 0:
                st["invocations"][-1]["resumable"] = (
                    bool(rec.get("session_id")) and rec["subtype"] is not None
                )
                stop = (
                    f"the CLI stopped: {rec['subtype'] or 'no result'} (exit {rec['exit']}): "
                    f"{rec['result_text'][:300]}"
                )
                s._keep()
                break
            else:  # (the agent ended its turn without a final submit)
                st["nudges"] = int(st.get("nudges") or 0) + 1
                if st["nudges"] > NUDGES:
                    st["ended"] = "the model stopped calling tools"
                st["nudge"] = True
            s._keep()
    finally:
        st["wall_s"], s._t0 = round(st["wall_s"] + time.time() - t0, 1), None
        s.state = st
        s._keep()
    if stop:
        log(stop)
        return None
    return s.finish(agent_record(s, env))


def agent_record(s, env):
    """The agent's record for result.json: model, CLI version and plan, cost, tokens,
    invocations."""
    recs = (
        [json.loads(p.read_text()) for p in sorted((s.dir / "claude").glob("session_*.json"))]
        if (s.dir / "claude").exists()
        else []
    )
    init = next((r.get("init") for r in recs if r.get("init")), None) or {}
    inv, c = s.state.get("invocations") or [], s.cost()
    lim = [i.get("rate_limits") for i in inv if i.get("rate_limits")]
    try:
        version = subprocess.run(
            [shutil.which("claude") or "claude", "--version"],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
    except OSError:
        version = None
    return dict(
        kind="claude_code",
        cli_version=init.get("claude_code_version") or version,
        model=s.state.get("model"),
        model_resolved=init.get("model"),
        effort=s.effort,
        cost_usd=c.get("usd"),
        cost_is="the CLI's total_cost_usd (API-equivalent), summed over the invocations",
        tokens=c.get("tokens"),
        replies=c.get("turns"),
        cli_turns=sum(int(i.get("num_turns") or 0) for i in inv),
        invocations=inv,
        usage_limits=dict(first=lim[0], last=lim[-1]) if lim else None,
        model_usage=[r.get("model_usage") for r in recs],
        tools=init.get("tools"),
        mcp_servers=init.get("mcp_servers"),
        workspace=str(s.ws),
        stand_in=env is not None,
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "brief"):
        p = sub.add_parser(name)
        p.add_argument(
            "--ask",
            help="the skill to make: the task's text (experiments/sim2real/<task>/task.txt)",
        )
        p.add_argument("--out", required=name == "run", help="the session's record directory")
        p.add_argument(
            "--budget-usd",
            type=float,
            default=50.0,
            help="the session's cap, in the CLI's API-equivalent dollars",
        )
        p.add_argument("--episode-s", type=float, help="the robot time of an episode (default 600)")
        p.add_argument("--max-hours", type=float, default=6.0, help="the session's wall time")
        p.add_argument("--model", default=MODEL)
        p.add_argument(
            "--effort", default=EFFORT, choices=["low", "medium", "high", "xhigh", "max"]
        )
        p.add_argument("--no-segmenter", action="store_true", help="programs have no robot.segment")
        p.add_argument(
            "--continue-from",
            help="an ended session: this one starts with its versions, worlds, scenes, results and "
            "notes",
        )
        p.add_argument(
            "--feedback", help="a pack of recorded real episodes (python -m evo.sim2real.feedback)"
        )
        p.add_argument(
            "--fixed-world",
            action="store_true",
            help="with --continue-from: no world can be written; the result is judged "
            "in the earlier session's task world (the fixed-simulator baseline)",
        )
        p.add_argument(
            "--root",
            help="the session's directory outside the repository (default: configs/local.yaml "
            "workspaces / NAME)",
        )
        p.add_argument("--resume", action="store_true", help="go on with the session in --out")
    a = ap.parse_args(argv)

    def log(*x):
        return print(*x, flush=True)

    ask = a.ask or (
        json.loads((Path(a.continue_from) / "state.json").read_text())["ask"]
        if a.continue_from
        else None
    )
    if a.cmd == "brief":
        import tempfile

        config.workspaces().mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=config.workspaces()) as t:
            s = Session(
                Path(t) / "out",
                ask,
                a.budget_usd,
                root=Path(t) / "root",
                episode_s=a.episode_s,
                segmenter=not a.no_segmenter,
                feedback=a.feedback,
                continue_from=a.continue_from,
                fixed_world=a.fixed_world,
                log=lambda *x: None,
            )
            print(
                s.instructions().replace(s.cmd, "PRACTICE")
                + "\n\n===== THE FIRST MESSAGE =====\n\n"
                + s.first_message()
            )
        return 0
    out = Path(a.out)
    if (out / "state.json").exists() != a.resume:
        ap.error(
            "--out holds a session: --resume goes on with it"
            if not a.resume
            else "--resume: no session in --out"
        )
    s = Session(
        out,
        ask,
        a.budget_usd,
        root=a.root,
        episode_s=a.episode_s,
        segmenter=not a.no_segmenter,
        max_hours=a.max_hours,
        feedback=a.feedback,
        continue_from=a.continue_from,
        fixed_world=a.fixed_world,
        model=a.model,
        effort=a.effort,
        log=log,
    )
    env = None
    # (tests: a stand-in for the CLI, the same arguments and stream)
    if os.environ.get("EVO_CLAUDE_CMD"):
        env = dict(
            PATH=os.environ.get("PATH", ""),
            HOME=str(s.dir / "claude" / "home"),
            EVO_SESSION=str(s.dir),
            EVO_PRACTICE=s.cmd,
            **{k: v for k, v in os.environ.items() if k.startswith("FAKE_")},
        )
    run_session(s, s.state["model"], s.effort, env=env, log=log)
    print(
        json.dumps(
            dict(
                ended=s.state["ended"],
                submitted=s.state["submitted"],
                turns=s.state["turn"],
                spent_usd=round(s.spent(), 4),
            )
        )
    )
    return 0 if s.state["ended"] else 1


if __name__ == "__main__":
    sys.exit(main())
