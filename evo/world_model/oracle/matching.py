"""Which simulated candidate did the program then EXECUTE? (Evaluator-side analysis; supersedes the first-command
matching of evo.world_model.decisions, which cannot tell apart candidates that begin with the same command, e.g. all
closing the gripper first. That module is kept as the experiments used it.)

The executed robot commands after a wm_simulate line of the episode's log, up to the next one, are compared in order
with each candidate's commands (evo.world_model.decisions.same: targets within 2 mm, directions within 0.03); the
candidate with the longest matching prefix is the executed one; ties at the longest prefix are reported as ambiguous."""

from __future__ import annotations

import json
from pathlib import Path

from evo.world_model.decisions import executed, same


def segments(log_text):
    """-> [the executed commands after each wm_simulate line, up to the next]"""
    ex = executed(log_text)
    out, cur = [], None
    for e in ex:
        if e[0] == "sim":
            if cur is not None:
                out.append(cur)
            cur = []
        elif cur is not None:
            cur.append(e)
    if cur is not None:
        out.append(cur)
    return out


def match(cands, seq):
    """-> (index or None, prefix length, ambiguous)"""
    best, n_best, tie = None, 0, False
    for j, c in enumerate(cands):
        n = 0
        for a, b in zip(c, seq):
            if not same(a, b):
                break
            n += 1
        if n > n_best:
            best, n_best, tie = j, n, False
        elif n == n_best and n > 0:
            tie = True
    return best, n_best, tie


def decisions(d):
    """-> one record per successful wm_simulate call of the episode: n candidates, the executed candidate (index, prefix
    matched, ambiguous), whether it was a pure replay, the robot time"""
    d = Path(d)
    sims = (
        [json.loads(x) for x in (d / "wm_log.jsonl").read_text().splitlines()]
        if (d / "wm_log.jsonl").exists()
        else []
    )
    sims = [r for r in sims if r.get("op") == "simulate" and "outcomes" in r]
    segs = (
        segments((d / "output.txt").read_text(errors="replace"))
        if (d / "output.txt").exists()
        else []
    )
    out = []
    for k, r in enumerate(sims):
        C = r.get("candidates") or []
        replay = bool(C) and all(
            all(isinstance(x, (list, tuple)) and x and x[0] == "actions" for x in c) for c in C
        )
        seq = segs[k] if k < len(segs) else []
        j, n, tie = match(C, seq) if (C and seq and not replay) else (None, 0, False)
        status = (
            "replay"
            if replay
            else "nothing executed"
            if not seq
            else "ambiguous"
            if tie
            else "matched"
            if j is not None
            else "unmatched"
        )
        out.append(
            dict(
                k=k,
                t=(r.get("robot_steps") or 0) * 0.04,
                n=len(C),
                replay=replay,
                executed=None if tie else j,
                prefix=n,
                ambiguous=tie,
                status=status,
                record=r,
            )
        )
    return out
