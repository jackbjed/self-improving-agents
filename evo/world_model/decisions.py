"""What a program actually did with its world model in an episode (evaluator side), from the episode's private
records (wm_log.jsonl: every world-model request with its candidates; output.txt: every command the robot executed):

  decisions          wm_simulate calls that weigh alternatives (not pure replays of executed actions)
  candidates         per decision (mean, max)
  followed           decisions whose candidate was then executed: the next robot command after the call is the first
                     command of one of its candidates (move: target within 2 mm, directions within 0.02; set_gripper:
                     width within 1 mm; turn, home, wait: the same)
  predictive         followed decisions with at least 2 candidates: predictive action selection
  chosen_not_first   predictive decisions whose executed candidate is not candidate 0
  chosen_not_nominal decisions the program noted {"decision": {"chosen": i, "nominal": j}} with i != j
  replan_interval_s  mean robot time between consecutive decisions
  replays            candidates that replay executed actions (["actions", ...]); past-state resets; replay windows
  probes             notes marked {"probe": ...}
  dynamics_changes   rebuilds of the model with other physical properties, and what changed"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

CMD = re.compile(r"^# t=\s*([\d.]+) (move|turn|home|set_gripper|wait)\((.*?)\) -> ")
NUM = re.compile(r"-?\d+(?:\.\d+)?")


def executed(log):
    """-> the episode's log in order: ("sim", None, None, None) for each world-model simulation, and (t_end, name,
    arm, numbers) for each robot command (its time is when it ENDED)."""
    out = []
    for ln in log.splitlines():
        if re.match(r"^# t=\s*[\d.]+ wm_simulate\(", ln):
            out.append(("sim", None, None, None))
            continue
        m = CMD.match(ln)
        if m:
            arm = re.match(r"'(left|right)'", m.group(3))
            out.append(
                (
                    float(m.group(1)),
                    m.group(2),
                    arm.group(1) if arm else None,
                    [float(v) for v in NUM.findall(re.sub(r"'(left|right)'", "", m.group(3)))],
                )
            )
    return out


def same(cand_cmd, ex):
    if not isinstance(cand_cmd, (list, tuple)) or not cand_cmd:
        return False
    name = cand_cmd[0]
    _, ename, earm, nums = ex
    if name != ename:
        return False
    args = list(cand_cmd[1:])
    if args and isinstance(args[-1], dict):
        args = args[:-1]
    arm = args[0] if args and isinstance(args[0], str) else None
    if arm is not None and earm is not None and arm != earm:
        return False
    flat = []
    for a in args[1:] if arm is not None else args:
        if isinstance(a, (list, tuple)):
            flat += [float(v) for v in a]
        elif isinstance(a, bool):
            continue
        elif isinstance(a, (int, float)):
            flat.append(float(a))
    k = min(len(flat), len(nums))
    if k == 0:
        return name in ("home",)
    tol = 2.0 if name == "move" else 1.0
    a, b = np.array(flat[:k]), np.array(nums[:k])
    if name == "move" and k >= 3:
        return bool(
            np.all(np.abs(a[:3] - b[:3]) <= tol) and np.all(np.abs(a[3:] - b[3:]) <= 0.02 + 0.01)
        )
    return bool(np.all(np.abs(a - b) <= tol))


def episode(d):
    d = Path(d)
    f = d / "wm_log.jsonl"
    res = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {}
    wm = res.get("world_model") or {}
    base = dict(
        decisions=0,
        candidates_mean=None,
        candidates_max=0,
        followed=0,
        predictive=0,
        chosen_not_first=0,
        noted_decisions=0,
        chosen_not_nominal=0,
        replan_interval_s=None,
        replays=wm.get("replays", 0),
        past_resets=wm.get("past_resets", 0),
        replay_windows=wm.get("replay_windows", 0),
        replay_window_s=wm.get("replay_window_s", 0.0),
        probes=wm.get("probe_notes", 0),
        dynamics_changes=wm.get("dynamics_changes", 0),
        changes=wm.get("changes", []),
        refused_dynamics=wm.get("refused_dynamics", 0),
        rollouts=wm.get("rollouts", 0),
        sim_s=wm.get("sim_s", 0.0),
        wm_wall_s=wm.get("wall_s", 0.0),
        available=not wm.get("disabled", False) and bool(wm),
    )
    if not f.exists():
        return base
    ex = executed((d / "output.txt").read_text(errors="replace"))
    sims = [
        i for i, e in enumerate(ex) if e[0] == "sim"
    ]  # (the k-th successful simulation in the log is the k-th in wm_log)
    k_sim = -1
    times, ncand = [], []
    for ln in f.read_text().splitlines():
        r = json.loads(ln)
        if r.get("op") == "note":
            info = r.get("info") or {}
            dec = info.get("decision") if isinstance(info, dict) else None
            if isinstance(dec, dict) and "chosen" in dec:
                base["noted_decisions"] += 1
                if dec.get("nominal") is not None and dec.get("chosen") != dec.get("nominal"):
                    base["chosen_not_nominal"] += 1
            continue
        if r.get("op") != "simulate" or "outcomes" not in r:
            continue
        k_sim += 1
        C = r.get("candidates") or []
        if C and all(
            all(isinstance(x, (list, tuple)) and x and x[0] == "actions" for x in c) for c in C
        ):
            continue  # (a replay of executed actions: system identification, not a decision)
        base["decisions"] += 1
        ncand.append(len(C))
        t0 = (r.get("robot_steps") or 0) * 0.04
        times.append(t0)
        if k_sim >= len(sims):
            continue
        nxt = next((e for e in ex[sims[k_sim] + 1 :] if e[0] != "sim"), None)
        if nxt is None:
            continue
        hit = [j for j, c in enumerate(C) if c and same(c[0], nxt)]
        if hit:
            base["followed"] += 1
            if len(C) >= 2:
                base["predictive"] += 1
                if 0 not in hit:
                    base["chosen_not_first"] += 1
    if ncand:
        base["candidates_mean"] = round(float(np.mean(ncand)), 2)
        base["candidates_max"] = int(max(ncand))
    if len(times) >= 2:
        base["replan_interval_s"] = round(float(np.mean(np.diff(sorted(times)))), 2)
    return base
