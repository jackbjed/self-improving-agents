"""A development session: the state the coding agent works on, and the practice command it calls.

The agent (a headless Claude Code session, claude.py) has file tools in its workspace and ONE shell
command, `practice SUB-COMMAND ...`, which reaches this module (main: `practice`). Each sub-command
is one call of a Session tool: save a program or a world as a new version, make scenes, run versions
on scenes in a world (sandboxed practice episodes, sim/practice.py), read their outputs and images,
read the real episodes of a feedback pack, and submit.

A session's directory (its record) holds state.json, versions/vNN.py, worlds/wNN.py,
runs/vNN/<scene>@w<k>/ (one episode each), instructions.md and first_message.md (what the agent was
told), transcript.md and session.jsonl, and at the end result.json and program.py. The agent's
workspace is elsewhere (config.workspaces()): its files, notes.md, pictures/, and the `practice`
link.

Three kinds of session:
  from nothing      the task's text (ask) only; the agent writes worlds and programs
  continued         --continue-from an ended session (its versions, worlds, scenes, results and
                    notes) with --feedback PACK: the recorded real episodes (feedback.py); the agent
                    revises worlds and programs
  fixed world       continued, but no world can be written: the result is judged in the earlier
                    session's task world
"""

from __future__ import annotations

import argparse
import ast
import fcntl
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from evo import claude_code, config
from evo.program_check import check_program

from .sim import practice, scenes
from .sim.api import depth_report
from .sim.tasks import Episode

PROMPTS = Path(__file__).resolve().parent / "prompts"
PRACTICE = Path(__file__).resolve().parent / "bin" / "practice"
TASK = (
    "insert_varied"  # the simulator's own task: its limits; a session's worlds set the task itself
)
AT_ONCE = 8  # new episodes of one run_episodes call
WALL_S = 900.0  # an episode's process is stopped after this (longer episodes: in proportion)
FILE_BYTES = 400_000  # a program or world file the command takes: at most this
NO_REAL = (
    "No real episode of this task exists yet: nobody has measured the real things for you. So a"
)
NUDGE = "Go on with the tools; call submit with --final when you are satisfied with a version."
# --fixed-world: what the brief of a continued session says instead (everything else is the same,
# word for word)
FIXED_SWAPS = (
    (
        "You write the program and the worlds as files in the workspace; the command saves them, "
        "runs them and reports.",
        "You write the program as a file in the workspace; the command saves it, runs it and "
        "reports.",
    ),
    (
        'write_world FILE --note "...", read_world [--world K]   your worlds (w0, w1, ...): see '
        "below",
        "read_world [--world K]        your worlds (w0, w1, ...): see below",
    ),
    (
        "A world here is your best\naccount of a real table: give the bodies the sizes, weights "
        "and frictions that such things have, vary with the rng\n"
        "what you cannot know and what the task says can differ, and say in a world's note what "
        "it holds, what varies and\nover which ranges.\n",
        "THE WORLDS ARE FIXED in this session. You cannot write a world or change one: there is "
        "no write_world. The worlds of\n"
        "the earlier session (w0 to w{n}) stay exactly as they are; you can read them and run "
        "your versions in any of them.\n"
        "What is said here about writing worlds tells how they were made, not something you can "
        "do now. Your result is\n"
        "judged in w{k}, the world the earlier session's result named: the final submit must name "
        "it (--world {k}).\n",
    ),
)


def prompt(name, **fields):
    """A text of prompts/ with its <<fields>> filled in."""
    t = (PROMPTS / name).read_text()
    for k, v in fields.items():
        t = t.replace(f"<<{k}>>", str(v))
    return t


class Session:
    """root: the session's directory outside every checkout (root/workspace: the agent's;
    root/practice: its command)."""

    def __init__(
        self,
        out,
        ask=None,
        budget_usd=50.0,
        root=None,
        episode_s=None,
        segmenter=True,
        max_hours=6.0,
        feedback=None,
        continue_from=None,
        fixed_world=False,
        model="claude-opus-5-5",
        effort="xhigh",
        log=print,
    ):
        self.dir = Path(out).resolve()
        self.log = log
        f = self.dir / "state.json"
        if f.exists():  # (a session that exists: as it was started)
            self.state = json.loads(f.read_text())
        else:
            if fixed_world and not continue_from:
                raise ValueError(
                    "--fixed-world: with --continue-from (the worlds that are fixed are the "
                    "earlier session's)"
                )
            if not ask:
                raise ValueError("ask: the skill to make")
            self.state = dict(
                agent="claude_code",
                ask=str(ask).strip(),
                budget_usd=float(budget_usd),
                episode_s=episode_s,
                segmenter=bool(segmenter),
                feedback=str(Path(feedback).resolve()) if feedback else None,
                model=model,
                effort=effort,
                root=str(Path(root or config.workspaces() / self.dir.name).resolve()),
                versions=[],
                worlds=[],
                scenes={},
                n_scenes=0,
                submitted=None,
                task_world=None,
                ended=None,
                notes="",
                turn=0,
                usd=0.0,
                tokens={},
                wall_s=0.0,
                n_commands=0,
                spent_at_command=0.0,
                invocations=[],
                nudges=0,
                nudge=False,
                fixed_world=None,
                continued=None,
            )
        st = self.state
        self.budget, self.max_hours, self.effort = (
            float(st["budget_usd"]),
            float(max_hours),
            st["effort"],
        )
        self.episode_s = float(st["episode_s"]) if st.get("episode_s") else None
        self.segmenter = bool(st["segmenter"])
        self.feedback = Path(st["feedback"]) if st.get("feedback") else None
        self.episodes = {}
        if self.feedback is not None:
            names = json.loads((self.feedback / "pack.json").read_text())["episodes"]
            self.episodes = {
                n: json.loads((self.feedback / n / "episode.json").read_text()) for n in names
            }
        self.root = Path(st["root"])
        self.ws, self.cmd = self.root / "workspace", str(self.root / "practice")
        self.bridge, self._t0, self._look = None, None, None
        if not f.exists():
            claude_code.check_workspace(self.ws)
            for d in ("versions", "worlds", "runs"):
                (self.dir / d).mkdir(parents=True, exist_ok=True)
            first = (
                self._continue(Path(continue_from), fixed_world) if continue_from else self._first()
            )
            (self.dir / "first_message.md").write_text(first)
            (self.dir / "instructions.md").write_text(self.instructions())
            self._md("## The first message\n\n" + first)
            self._workspace()
            self._keep()

    # ------------------------------------------------------------------ texts
    def instructions(self):
        """The agent's system text."""
        t = prompt(
            "brief.md",
            practice=self.cmd,
            budget=f"{self.budget:.0f}",
            episode_s=f"{self.episode_s or 600.0:.0f} s",
            segment=prompt("segment.md") if self.segmenter else "",
        )
        if self.feedback is not None:
            sub = (self.state.get("continued") or {}).get("submitted", self.state["submitted"])
            t = t.replace(NO_REAL, prompt("real_robot.md", submitted=sub).rstrip("\n") + "\n\nA")
        fixed = self.state.get("fixed_world")
        for old, new in FIXED_SWAPS if fixed else ():
            assert t.count(old) == 1, old[:60]
            t = t.replace(old, new.format(n=fixed["worlds"] - 1, k=fixed["world"]))
        return t

    def first_message(self):
        return (self.dir / "first_message.md").read_text()

    def task_text(self):
        """The skill to make, as every conversation of the session starts."""
        return prompt("task.md", ask=self.state["ask"]).rstrip("\n")

    def _first(self):
        """A session from nothing: the task, and the first look at the empty table."""
        st = self.state
        st["scenes"] = {"example": scenes.empty(0)}
        ep = Episode(TASK, seed=0, scene=st["scenes"]["example"])
        frames = ep.robot.look()
        s = ep.robot.state("left")

        def v(x, nd=0):
            return "(" + ", ".join(f"{float(c):.{nd}f}" for c in x) + ")"

        lines = [
            f"LEFT arm: TCP {v(s['tcp_mm'])} mm; approach_dir {v(s['approach_dir'], 2)}, "
            f"closing_dir {v(s['closing_dir'], 2)}; "
            f"opening {s['opening_mm']:.0f} mm (commanded {s['commanded_mm']:.0f}); external "
            f"force estimate {v(s['force_n'], 1)} N."
        ]
        self._look = []
        for k, (c, fr) in enumerate(frames.items(), 1):
            rel = f"pictures/first_look/{k}_{c}.png"
            self._look.append((rel, fr.rgb))
            lines += [
                f"{c.replace('_', ' ')} camera ({fr.width}x{fr.height} px):",
                f"[picture: {rel}]",
            ]
        return prompt("first_message.md", task=self.task_text(), look="\n".join(lines))

    def _continue(self, src, fixed_world):
        """A session that continues an ended one: its versions, worlds, scenes, episode results and
        notes are copied here (that one is not changed)."""
        st, s = self.state, json.loads((src / "state.json").read_text())
        if not s.get("ended") or s.get("submitted") is None:
            raise ValueError(f"{src}: not an ended session with a submitted version")
        for f in sorted((src / "versions").glob("v*.py")):
            shutil.copy(f, self.dir / "versions" / f.name)
        for f in sorted((src / "worlds").glob("w*.py")):
            shutil.copy(f, self.dir / "worlds" / f.name)
        if (src / "runs").exists():
            shutil.rmtree(self.dir / "runs")
            shutil.copytree(src / "runs", self.dir / "runs", ignore=shutil.ignore_patterns("*.mp4"))
        sub = int(s["submitted"])
        st.update(
            versions=s["versions"],
            worlds=list(s.get("worlds") or []),
            scenes=s["scenes"],
            n_scenes=s["n_scenes"],
            notes=s.get("notes", ""),
            submitted=sub,
            continued=dict(
                source=str(src), submitted=sub, versions=len(s["versions"]), usd=s.get("usd")
            ),
        )
        if fixed_world:
            st["fixed_world"] = dict(
                world=int(json.loads((src / "result.json").read_text())["task_world"]),
                worlds=len(st["worlds"]),
            )
        versions = "\n".join(
            f"v{v} ({m['lines']} "
            f"lines{', from v' + str(m['base']) if m['base'] is not None else ''}): {m['note']} | "
            "practice: " + (self._practice(m["runs"]) or "not run")
            for v, m in enumerate(st["versions"])
        )
        if self.episodes:
            ran = [
                f"{n} (v{e['version']}: {e['verdict']})"
                if e.get("version") is not None
                else f"{n} ({e['verdict']})"
                for n, e in self.episodes.items()
            ]
            real = f"{len(ran)} episode{'s' if len(ran) != 1 else ''}, " + ", ".join(ran)
        else:
            real = "no episode is given"
        return prompt(
            "continued.md",
            task=self.task_text(),
            submitted=sub,
            versions=versions,
            results=self.results_line(),
            notes=(st["notes"] or "(none)") + self._worlds_text(),
            real=real,
            code=self._path(sub).read_text(),
            worlds_use="read" if fixed_world else "go on from",
        )

    def _practice(self, runs):
        return ", ".join(f"scene {s} {'ok' if r[0] else 'FAIL'} {r[1]} s" for s, r in runs.items())

    def _worlds_text(self):
        return "\n\nYour worlds (read_world):\n" + (
            "\n".join(
                f"w{k} ({m['lines']} "
                f"lines{', from w' + str(m['base']) if m.get('base') is not None else ''}): "
                f"{m['note']}"
                for k, m in enumerate(self.state["worlds"])
            )
            or "none yet"
        )

    def results_line(self):
        out = []
        for v, m in enumerate(self.state["versions"]):
            parts = []
            for w in sorted(
                {s.split("@")[1] for s in m["runs"] if "@" in s}, key=lambda w: int(w[1:])
            ):
                runs = [r for s, r in m["runs"].items() if s.endswith("@" + w)]
                ok = [r[1] for r in runs if r[0]]
                parts.append(
                    f"in {w} {len(ok)}/{len(runs)}"
                    + (f" ({sum(ok) / len(ok):.0f} s)" if ok else "")
                )
            if parts:
                out.append(f"v{v} " + ", ".join(parts))
        sub = self.state["submitted"]
        return (
            "Practice so far (successes/episodes, mean robot time of the successes): "
            + ("; ".join(out) or "nothing run")
            + f". Submitted: {'v' + str(sub) if sub is not None else 'nothing'}."
        )

    def budget_note(self):
        left, st = self.left(), self.state
        spent = self.budget - left
        step = max(spent - float(st.get("spent_at_command") or 0.0), 0.0)
        note = (
            f"[budget: ${spent:.2f} of ${self.budget:.0f} spent; ${step:.2f} since the command "
            "before]"
        )
        if left < 0.2 * self.budget:
            note += " Little is left: make sure your best version is submitted" + (
                "." if st["submitted"] is not None else " (nothing is submitted yet)."
            )
        if left < max(2.0 * step, 0.12 * self.budget):
            note += (
                f" THE SESSION IS ABOUT TO END: ${left:.2f} is left. Make your final submit NOW "
                "(--final, with the summary): after "
                "a few more steps it ends without it."
            )
        return note

    # ------------------------------------------------------------------ state and records
    def _workspace(self):
        """The agent's directory as the session starts: its notes, the first look's pictures; a
        continued session: the submitted program and the worlds as files to go on from."""
        import cv2

        self.root.mkdir(parents=True, exist_ok=True)
        if self.root.parent == config.workspaces():
            # (a shared machine: the sessions' roots are the user's alone)
            os.chmod(self.root.parent, 0o700)
        self.ws.mkdir(parents=True)
        (self.ws / "pictures").mkdir()
        (self.ws / "notes.md").write_text(
            self.state["notes"].rstrip() + ("\n" if self.state["notes"] else "")
        )
        for rel, rgb in self._look or ():
            (self.ws / rel).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(self.ws / rel), rgb[..., ::-1])
        if self.state.get("continued"):
            shutil.copyfile(self._path(self.state["submitted"]), self.ws / "program.py")
            for k in range(len(self.state["worlds"])):
                (self.ws / "worlds").mkdir(exist_ok=True)
                shutil.copyfile(self._wpath(k), self.ws / "worlds" / f"w{k}.py")
        (self.root / "practice").symlink_to(PRACTICE)

    def _keep(self):
        (self.dir / "state.json").write_text(json.dumps(self.state, indent=1) + "\n")

    def _md(self, t):
        with open(self.dir / "transcript.md", "a") as f:
            f.write(t.rstrip() + "\n\n")

    def _jsonl(self, **rec):
        with open(self.dir / "session.jsonl", "a") as f:
            f.write(json.dumps(dict(rec, t=round(time.time(), 1))) + "\n")

    def cost(self):
        """The launcher's running figure of the agent's spending (cost.json, claude.py)."""
        f = self.dir / "cost.json"
        try:
            return json.loads(f.read_text()) if f.exists() else {}
        except json.JSONDecodeError:  # (read while it is replaced)
            time.sleep(0.05)
            return json.loads(f.read_text())

    def spent(self):
        return float(self.cost().get("usd") or 0.0)

    def left(self):
        return self.budget - self.spent()

    def notes(self):
        f = self.ws / "notes.md"
        return f.read_text(errors="replace")[:60000] if f.exists() else self.state["notes"]

    def _path(self, v):
        return self.dir / "versions" / f"v{int(v):02d}.py"

    def _wpath(self, k):
        return self.dir / "worlds" / f"w{int(k):02d}.py"

    def _run_dir(self, v, name):
        return self.dir / "runs" / f"v{v:02d}" / str(name)

    def _file(self, name, what):
        """A file of the workspace that the agent names -> its text."""
        p = (self.ws / str(name)).resolve()
        if self.ws.resolve() not in p.parents or p.is_symlink() or not p.is_file():
            raise ValueError(f"{what}: {name!r} is not a file of your workspace")
        if p.stat().st_size > FILE_BYTES:
            raise ValueError(f"{what}: {name!r} is larger than {FILE_BYTES // 1000} kB")
        return p.read_text(errors="replace")

    def _to_file(self, name, body):
        p = (self.ws / str(name)).resolve()
        if self.ws.resolve() not in p.parents or p.is_symlink() or p.is_dir():
            raise ValueError(f"--file: {name!r} is not a path inside your workspace")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body)

    # ------------------------------------------------------------------ versions and worlds
    def _version(self, v):
        n = len(self.state["versions"])
        if not n:
            raise ValueError("there is no version yet: write_program FILE first")
        v = n - 1 if v is None else int(v)
        if not 0 <= v < n:
            raise ValueError(f"there is no v{v}: the versions are v0 to v{n - 1}")
        return v

    def _world(self, k, default_newest=False):
        """A world's number -> its number checked, or None (no world named)."""
        n = len(self.state["worlds"])
        if k is not None and k < 0:
            k = None
        if k is None:
            if not default_newest:
                return None
            if not n:
                raise ValueError("there is no world yet: write_world FILE first")
            return n - 1
        if not 0 <= k < n:
            raise ValueError(
                f"there is no world w{k}: "
                + (f"the worlds are w0 to w{n - 1}" if n else "write_world makes the first")
            )
        return k

    def write_program(self, code, note="", base=None):
        bad = check_program(code)
        if bad:
            return [
                "NOT saved, the program is not allowed:\n  "
                + "\n  ".join(bad)
                + "\n"
                + practice.RULES
            ]
        st, v = self.state, len(self.state["versions"])
        self._path(v).write_text(code if code.endswith("\n") else code + "\n")
        tk = st.get("tokens") or {}
        st["versions"].append(
            dict(
                note=str(note)[:400],
                lines=len(code.splitlines()),
                base=base,
                runs={},
                at=dict(
                    turn=st["turn"],
                    usd=round(self.spent(), 2),
                    tokens=tk.get("input", 0) + tk.get("output", 0),
                    min=round(
                        (st["wall_s"] + (time.time() - self._t0 if self._t0 else 0.0)) / 60, 1
                    ),
                ),
            )
        )
        return [f"saved as v{v} ({st['versions'][v]['lines']} lines)"]

    def write_world(self, code, note="", base=None):
        bad = practice.check_world(code)
        if bad:
            return [
                "NOT saved, the world is not allowed:\n  "
                + "\n  ".join(bad)
                + "\n"
                + practice.RULES
            ]
        st, k = self.state, len(self.state["worlds"])
        self._wpath(k).write_text(code if code.endswith("\n") else code + "\n")
        st["worlds"].append(
            dict(
                note=str(note)[:600],
                lines=len(code.splitlines()),
                base=base,
                at=dict(turn=st["turn"], usd=round(self.spent(), 2)),
            )
        )
        return [f"saved as w{k} ({st['worlds'][k]['lines']} lines)"]

    def read_program(self, version=None, start_line=None, end_line=None, file=None):
        v = self._version(version)
        return self._read(
            f"v{v}", self._path(v), self.state["versions"][v]["note"], start_line, end_line, file
        )

    def read_world(self, world=None, start_line=None, end_line=None, file=None):
        k = self._world(world, default_newest=True)
        return self._read(
            f"w{k}", self._wpath(k), self.state["worlds"][k]["note"], start_line, end_line, file
        )

    def _read(self, name, path, note, start_line, end_line, file):
        text = path.read_text()
        lines = text.splitlines()
        if file is not None:
            self._to_file(file, text)
            return [f"{name} is written to {file} ({len(lines)} lines)"]
        k0, k1 = max(1, int(start_line or 1)), min(len(lines), int(end_line or len(lines)))
        return [
            f"{name} ({len(lines)} lines; {note}), lines {k0} to {k1}:\n"
            + "\n".join(f"{i:4d}| {lines[i - 1]}" for i in range(k0, k1 + 1))
        ]

    # ------------------------------------------------------------------ scenes and episodes
    def _scene_names(self):
        n = self.state["n_scenes"]
        return (
            "example"
            + (f", s1 to s{n}" if n > 1 else ", s1" if n else "")
            + " (new_scenes makes more)"
        )

    def new_scenes(self, count):
        st = self.state
        if not 1 <= count <= 12:
            raise ValueError("count: 1 to 12")
        names = []
        for _ in range(count):
            st["n_scenes"] += 1
            st["scenes"][f"s{st['n_scenes']}"] = scenes.empty(st["n_scenes"])
            names.append(f"s{st['n_scenes']}")
        return [
            f"{names[0]} to {names[-1]}: empty tables with the seeds {st['n_scenes'] - count + 1} "
            f"to {st['n_scenes']}"
            if count > 1
            else f"{names[0]}: an empty table with the seed {st['n_scenes']}"
        ]

    def list_scenes(self):
        sc = self.state["scenes"]
        return ["\n".join(f"{n} (seed {sc[n]['seed']}): {scenes.describe(sc[n])}" for n in sc)]

    def run_episodes(self, scenes_, world=None, version=None):
        v = self._version(version)
        names = list(dict.fromkeys(str(n) for n in scenes_))
        bad = [n for n in names if n not in self.state["scenes"]]
        if bad:
            raise ValueError(f"no scene {', '.join(bad)}: there are {self._scene_names()}")
        world = self._world(world)
        if world is None:
            raise ValueError(
                "world: which? In this session an episode runs in a world of yours (--world K): "
                "the table is empty without one"
            )
        keys = [f"{n}@w{world}" for n in names]
        new = [
            n for n, key in zip(names, keys) if not (self._run_dir(v, key) / "result.json").exists()
        ]
        if len(new) > AT_ONCE:
            raise ValueError(f"at most {AT_ONCE} new episodes a call")
        if new:
            if self.segmenter and self.bridge is None:
                self.bridge = practice.SegmenterBridge()
            sc, wall = self.state["scenes"], WALL_S * max(1.0, (self.episode_s or 0.0) / 600.0)
            # (practice.SLOTS bounds how many run at the same time)
            with ThreadPoolExecutor(len(new)) as ex:
                list(
                    ex.map(
                        lambda n: practice.run_sandboxed(
                            TASK,
                            sc[n]["seed"],
                            self._path(v),
                            self._run_dir(v, f"{n}@w{world}"),
                            trace=True,
                            bridge=self.bridge,
                            wall_s=wall,
                            time_limit_s=self.episode_s,
                            scene=sc[n],
                            practice=True,
                            world=self._wpath(world),
                        ),
                        new,
                    )
                )
        return self._results(v, keys)

    def _results(self, v, keys):
        items, runs, failed = [], self.state["versions"][v]["runs"], []
        for s in keys:
            d = self._run_dir(v, s)
            if not (d / "result.json").exists():  # (no result: not kept, it can be run again)
                items.append(
                    f"v{v} scene {s}: NO RESULT: the episode's process was stopped "
                    f"({WALL_S / 60:.0f} min of computing: a loop "
                    "without robot commands?) or crashed" + _printed(d)
                )
                continue
            r = json.loads((d / "result.json").read_text())
            runs[str(s)] = [bool(r["ok"]), r["robot_s"]]
            failed += [] if r["ok"] else [(s, d)]
            items.append(_episode_text(v, s, r, d))
        for s, d in failed[:3]:
            items += [f"v{v} scene {s}, the overview camera at the end:", _image(d / "final.jpg")]
        n = [runs[str(s)][0] for s in keys if str(s) in runs]
        items.append(f"v{v}: {sum(n)} of these {len(n)} episodes succeeded. " + self.results_line())
        return items

    def _episode(self, scene, version, world):
        v, n, world = self._version(version), str(scene).split("@")[0], self._world(world)
        # ("s3@w1", as results name it)
        if world is None and "@w" in str(scene) and str(scene).split("@w")[1].isdigit():
            world = self._world(int(str(scene).split("@w")[1]))
        key = n if world is None else f"{n}@w{world}"
        d = self._run_dir(v, key)
        if n not in self.state["scenes"] or not (d / "output.txt").exists():
            raise ValueError(
                f"v{v} was not run on a scene {n}"
                + ("" if world is None else f" in world w{world}")
            )
        return v, key, d

    def read_output(
        self,
        scene,
        version=None,
        world=None,
        start_line=None,
        max_lines=None,
        contains=None,
        no_trace=False,
    ):
        v, s, d = self._episode(scene, version, world)
        return [
            _lines(
                f"v{v} scene {s}",
                d / "output.txt",
                start_line,
                max_lines,
                contains,
                not no_trace,
                300,
            )
        ]

    def view_images(self, scene, names, version=None, world=None):
        v, s, d = self._episode(scene, version, world)
        shown = (
            sorted(p.name for p in (d / "shown").glob("*.png")) if (d / "shown").exists() else []
        )
        items = []
        for name in list(names)[:6]:
            hit = [n for n in shown if name in (n, n[:-4], n[3:-4], n[:2])]
            if name == "final" and (d / "final.jpg").exists():
                items += [
                    f"v{v} scene {s}, the overview camera at the end:",
                    _image(d / "final.jpg"),
                ]
            elif hit:
                items += [f"v{v} scene {s}, {hit[0]}:", _image(d / "shown" / hit[0])]
            else:
                items.append(
                    f"no image {name!r}: this episode has final" + "".join(", " + n for n in shown)
                )
        return items or ["names: which images?"]

    def submit(self, version=None, world=None, final=False, summary=None, note=None):
        st = self.state
        fixed = st.get("fixed_world")
        if final and fixed is not None and world is not None and int(world) != fixed["world"]:
            return [
                'The session has NOT ended: the worlds are fixed, and the result is judged in '
                f'w{fixed["world"]}: --world {fixed["world"]}.'
            ]
        said = (
            (self._file(summary, "--summary").strip() if summary is not None else "")
            if final
            else ""
        )
        if final:  # (the world that sets the task goes with the result)
            if world is None:
                return [
                    "The session has NOT ended: in this session --final needs --world K: the "
                    "world that sets your task."
                ]
            k = self._world(world)
            tree = ast.parse(self._wpath(k).read_text())
            if not {"goal", "success"} <= {
                n.name for n in tree.body if isinstance(n, ast.FunctionDef)
            }:
                return [
                    f"The session has NOT ended: w{k} has no goal() and success(): it does not "
                    "set a task."
                ]
            st["task_world"] = k
        v = self._version(version)
        st["submitted"] = v
        t = (
            f"v{v} is now your submitted result"
            + ("" if st["versions"][v]["runs"] else " (it was not run on any practice episode)")
            + ". "
        )
        if not final:
            return [t + self.results_line()]
        if len(said) < 600:
            return [
                t + "The session has NOT ended: --final needs --summary FILE, a file with the "
                "summary of this session that the "
                "instructions ask for (what you learned from the real episodes, what you changed "
                "and why, what you "
                "tested and how it came out, what you expect on the real robot and what stays "
                "uncertain)."
            ]
        (self.dir / "summary.md").write_text(said + "\n")
        st["ended"] = "submitted"
        return [t + "The session has ended."]

    # ------------------------------------------- the real episodes of a feedback pack (feedback.py)
    def _real(self, name):
        if name not in self.episodes:
            raise ValueError(f"no real episode {name!r}: there are {', '.join(self.episodes)}")
        return self.feedback / name

    def list_real_episodes(self, episodes=()):
        want = [str(n) for n in episodes]
        if [n for n in want if n not in self.episodes] or len(want) > 4:
            raise ValueError(f"episodes: at most 4 of {', '.join(self.episodes)}")

        def head(n, e):
            return (
                f"{n}"
                + (f": v{e['version']}" if e.get("version") is not None else "")
                + f", {e['when']}. The operator's verdict: {e['verdict']}"
                + (f" (\"{e['operator_note']}\")" if e["operator_note"] else "")
                + ("; the operator intervened" if e["operator_intervened"] else "")
                + ("; something was knocked off" if e.get("knocked_off") else "")
                + "."
            )

        def secs(e):
            return (
                f"{e['robot_time_s']:.0f} s"
                if e.get("robot_time_s") is not None
                else "an unknown time"
            )

        if not want:
            out = [
                "HOW TO READ THE EPISODES\n\n" + (self.feedback / "guide.md").read_text().strip(),
                "\nTHE EPISODES (list_real_episodes NAME ... gives one in full)",
            ]
            for n, e in self.episodes.items():
                out.append(
                    f"\n{head(n, e)}\n  The program {e['program_ended'] or 'ended'} after "
                    f"{secs(e)} of the rig's time; "
                    f"{len(e['moves_until_contact'])} moves until contact; output.txt has "
                    f"{e['output_lines']} lines."
                )
            return ["\n".join(out)]
        out = []
        for n in want:
            e = self.episodes[n]
            imgs = [x["image"] for x in e["looks"]]
            looks = "; ".join(
                f"{x['image']} (t {x['robot_time_s']:g} s; {100 * x['pixels_without_depth']:.0f}% "
                "of its pixels without depth)"
                for x in e["looks"]
            )
            imgs += (
                [x + "_depth" for x in imgs]
                + [x + "_nodepth" for x in imgs]
                + e["shown"]
                + [x for v in e["video_frames"].values() for x in v]
            )
            moves = (
                "\n".join(
                    f"    t {m['t']:g} s: to z {m['goal_mm'][2]:g} mm -> {m['result']}; the tool "
                    f"then at z {m['tool_after_mm'][2]:g} mm"
                    for m in e["moves_until_contact"]
                )
                or "    none"
            )
            out.append(
                f"{head(n, e)}\n  The program {e['program_ended'] or 'ended'} after {secs(e)} of "
                f"the rig's time; output.txt has {e['output_lines']} lines.\n"
                f"  Its moves until contact, as the program saw them:\n{moves}\n  Its looks: "
                f"{looks}\n  Images: {', '.join(imgs)}"
            )
        return ["\n\n".join(out)]

    def read_real_output(
        self, episode, start_line=None, max_lines=None, contains=None, no_trace=False
    ):
        d = self._real(episode)
        return [
            _lines(
                f"real episode {episode}",
                d / "output.txt",
                start_line,
                max_lines,
                contains,
                not no_trace,
                400,
            )
        ]

    def view_real_images(self, episode, names):
        d = self._real(episode)
        have = {p.stem: p for p in sorted((d / "images").iterdir())}
        items = []
        for name in list(names)[:6]:
            hit = have.get(name) or have.get(name.rsplit(".", 1)[0])
            items += (
                [f"real episode {episode}, {hit.stem}:", _image(hit)]
                if hit
                else [
                    f"no image {name!r} in real episode {episode}: list_real_episodes gives the "
                    "names"
                ]
            )
        return items or ["names: which images?"]

    def read_real_depth(self, episode, look, u0=None, v0=None, u1=None, v1=None):
        import cv2

        d = self._real(episode)
        name = str(look).replace("_depth", "").replace("_nodepth", "")
        lk = next((x for x in self.episodes[episode]["looks"] if x["image"] == name), None)
        if lk is None:
            raise ValueError(
                f"no look {name!r} in real episode {episode}: there are "
                f"{', '.join(x['image'] for x in self.episodes[episode]['looks'])}"
            )
        dep = cv2.imread(str(d / "depth" / f"{name}.png"), cv2.IMREAD_UNCHANGED)
        H, W = dep.shape
        u0, v0 = max(0, int(u0 or 0)), max(0, int(v0 or 0))
        u1, v1 = (
            min(W - 1, W - 1 if u1 is None else int(u1)),
            min(H - 1, H - 1 if v1 is None else int(v1)),
        )
        if u1 < u0 or v1 < v0:
            raise ValueError("the window: u0 <= u1 and v0 <= v1")
        win = dep[v0 : v1 + 1, u0 : u1 + 1]
        ok = win[win > 0]
        us = sorted({int(round(x)) for x in np.linspace(u0, u1, min(24, u1 - u0 + 1))})
        vs = sorted({int(round(x)) for x in np.linspace(v0, v1, min(18, v1 - v0 + 1))})
        K = lk.get("K") or []
        head = (
            f"real episode {episode}, {name}: depth in mm along the camera's axis (0 = no depth); "
            f"the image is {W} x {H}"
            + (
                f", fx {K[2]:.1f}, fy {K[3]:.1f}, cx {K[4]:.1f}, cy {K[5]:.1f}"
                if len(K) == 6
                else ""
            )
            + f".\nWindow u {u0}..{u1}, v {v0}..{v1}: "
            + (
                f"{100 * (1 - len(ok) / win.size):.0f}% of its pixels without depth; of the "
                f"others: nearest {int(ok.min())}, 5% {int(np.percentile(ok, 5))}, "
                f"median {int(np.median(ok))}, 95% {int(np.percentile(ok, 95))}, farthest "
                f"{int(ok.max())} mm."
                if len(ok)
                else "no pixel has depth."
            )
        )
        grid = "\n".join(
            [" v \\ u " + "".join(f"{u:5d}" for u in us)]
            + [f"{v:6d} " + "".join(f"{int(dep[v, u]):5d}" for u in us) for v in vs]
        )
        rep = depth_report(np.where(dep > 0, dep.astype(float), np.nan))
        return [
            head
            + "\n"
            + grid
            + "\nThe whole look's depth report (what frame.depth_report() gives for a simulated "
            "frame): " + json.dumps(rep)
        ]

    # ------------------------------------------------------------------ the practice command
    def command(self, argv):
        """One call of the practice command (in the workspace, the session's lock held) -> its
        output."""
        st = self.state
        if st.get("ended"):
            return f"The session has ended ({st['ended']}): nothing more is run."
        c = self.cost()
        st["turn"], st["usd"], st["tokens"] = (
            int(c.get("turns") or st["turn"]),
            float(c.get("usd") or st["usd"]),
            c.get("tokens") or st["tokens"],
        )
        self._t0 = float(c["t0"]) if c.get("t0") else None
        try:
            name, args = parse(argv, self)
        except (ValueError, KeyError) as e:
            self.log(f"> {' '.join(map(str, argv))[:200]}\n  bad call: {e}")
            return f"bad call: {e}\n" + self.budget_note()
        st["n_commands"] += 1
        try:
            items = getattr(self, name)(**args)
        except (KeyError, ValueError, TypeError, IndexError) as e:
            items = [f"bad call: {str(e) or type(e).__name__}"]
        except Exception as e:  # (a fault of the platform must not lose the session)
            self.log(f"TOOL FAILED: {name}: {type(e).__name__}: {e}")
            items = [
                f"the tool failed ({type(e).__name__}: {str(e)[:300]}): try again, or otherwise"
            ]
        if self.bridge is not None:
            self.bridge.close()
            self.bridge = None
        res = self._items_text(items, f"pictures/{st['n_commands']:03d}_{name}")
        shown = {
            k: (f"<{len(v.splitlines())} lines>" if k == "code" and isinstance(v, str) else v)
            for k, v in args.items()
        }
        self.log(f"> {name} {json.dumps(shown)[:300]}\n  {res[:600]}")
        self._md(f"**{name}** `{json.dumps(shown)[:1500]}`\n\n```\n{res[:6000]}\n```")
        self._jsonl(
            kind="calls",
            turn=st["turn"],
            calls=[dict(name=name, args=shown, result=res)],
            spent=round(self.spent(), 4),
        )
        note = "" if st.get("ended") else "\n" + self.budget_note()
        st["spent_at_command"] = round(self.spent(), 4)
        st["notes"] = self.notes()
        self._keep()
        if st.get("ended"):
            # (the launcher stops the agent)
            (self.dir / "ended").write_text(str(st["ended"]) + "\n")
        return res + note

    def _items_text(self, items, where):
        """A tool's items as text: an image is written to <workspace>/<where>/<k>_<name>.png and
        named by its path."""
        import cv2

        out, k = [], 0
        for i in items:
            if isinstance(i, str):
                out.append(
                    i if len(i) <= 30000 else i[:30000] + "\n... (cut: ask for less at once)"
                )
                continue
            k += 1
            rel = f"{where}/{k}_{i[1]}.png"
            p = self.ws / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), i[0][..., ::-1] if i[0].ndim == 3 else i[0])
            out.append(f"[picture: {rel}]")
        return "\n".join(out)

    def finish(self, agent=None):
        """result.json (and program.py: the submitted version)."""
        st = self.state
        st["notes"] = self.notes()
        self._keep()
        sub = st["submitted"]
        if sub is not None:
            shutil.copyfile(self._path(sub), self.dir / "program.py")
        res = dict(
            ended=st["ended"],
            submitted=sub,
            task_world=st.get("task_world"),
            turns=st["turn"],
            versions=st["versions"],
            worlds=st["worlds"],
            budget_usd=self.budget,
            spent_usd=round(self.spent(), 4),
            wall_s=st["wall_s"],
            effort=self.effort,
            continued=st.get("continued"),
            fixed_world=st.get("fixed_world"),
            feedback=st.get("feedback"),
            agent=agent,
        )
        (self.dir / "result.json").write_text(json.dumps(res, indent=1) + "\n")
        self._md(
            f"## The session ended: {st['ended']}. Result: "
            f"{'v' + str(sub) if sub is not None else 'none'}; ${self.spent():.2f} spent."
        )
        return st["ended"]


# ---------------------------------------------------------------------- helpers
def _image(path):
    import cv2

    return (cv2.imread(str(path))[..., ::-1].copy(), Path(path).stem)


def _lines(head, f, start_line, max_lines, contains, trace, width):
    lines = f.read_text(errors="replace").splitlines()
    k0, n = max(1, int(start_line or 1)), min(200, max(1, int(max_lines or 60)))
    sel = [
        (k, x)
        for k, x in enumerate(lines, 1)
        if k >= k0
        and (trace or not x.startswith("#"))
        and (not contains or contains.lower() in x.lower())
    ]
    out = [f"{k:5d}| {x[:width]}" for k, x in sel[:n]]
    more = f"; the next one is line {sel[n][0]}" if len(sel) > n else ""
    return (
        f"{head}: output.txt has {len(lines)} lines; {len(sel)} from line {k0} on match; "
        f"{len(out)} shown{more}\n" + "\n".join(out)
    )


def _printed(d, head=12, tail=25):
    f = Path(d) / "output.txt"
    if not f.exists():
        return ""
    pr = [x[:200] for x in f.read_text(errors="replace").splitlines() if not x.startswith("#")]
    if not pr:
        return "\n  it printed nothing"
    if len(pr) <= head + tail:
        return f"\n  printed ({len(pr)} lines):\n" + "\n".join("    " + x for x in pr)
    return (
        f"\n  printed (the first {head} and the last {tail} of {len(pr)} lines):\n"
        + "\n".join("    " + x for x in pr[:head])
        + "\n    ...\n"
        + "\n".join("    " + x for x in pr[-tail:])
    )


def _episode_text(v, s, r, d):
    def pos(t):  # (a world's many bodies: the first of them)
        mine = [n for n in t if n.startswith("w_")]
        more = (
            f"; and {len(mine) - 10} more of the world's bodies (robot.truth() and state.truth() "
            "have them all)"
            if len(mine) > 10
            else ""
        )
        return (
            "; ".join(
                f"{n} {tuple(p) if isinstance(p, list) else p}"
                for n, p in t.items()
                if n not in mine[10:]
            )
            + more
        )

    shown = (
        sorted(p.name for p in (Path(d) / "shown").glob("*.png"))
        if (Path(d) / "shown").exists()
        else []
    )
    n_lines = len((Path(d) / "output.txt").read_text(errors="replace").splitlines())
    judged = r.get("judged_by") == "world"
    by = " (the world's success())" if judged else ""
    return (
        f"v{v} scene {s}: {'SUCCESS' if r['ok'] else 'FAILED'}{by}, {r['robot_s']} s of robot "
        "time, "
        f"{r['commands']} robot commands; the program "
        f"{'returned' if r['ended'] == 'returned' else 'ended by ' + str(r['ended'])}\n"
        + (
            f"  the world's success(): {json.dumps(r.get('world_check'))}\n"
            if judged
            else "  not judged: no world's success() ran\n"
        )
        + f"  TRUE positions (mm) at the start: {pos(r['true_start_mm'])}\n  TRUE positions at "
        f"the end: {pos(r['true_end_mm'])}"
        + (f"\n  shown: {', '.join(shown)}" if shown else "")
        + f"\n  output.txt: {n_lines} lines with the trace"
        + _printed(d)
    )


class _Usage(ValueError):
    pass


class _Args(argparse.ArgumentParser):
    def error(self, message):
        raise _Usage(message + "\n" + self.format_usage().strip())

    def exit(self, status=0, message=None):
        raise _Usage((message or "").strip() or self.format_help().strip())


def parse(argv, s):
    """The practice command's words -> (the Session method, its arguments)."""
    ap = _Args(prog="practice", add_help=False)
    sub = ap.add_subparsers(dest="sub", parser_class=_Args)
    optional_int = dict(type=int, default=None)
    p = sub.add_parser("write_program")
    p.add_argument("file")
    p.add_argument("--note", default="")
    p.add_argument("--base", **optional_int)
    if not s.state.get("fixed_world"):
        p = sub.add_parser("write_world")
        p.add_argument("file")
        p.add_argument("--note", default="")
        p.add_argument("--base", **optional_int)
    for n, key in (("read_program", "version"), ("read_world", "world")):
        p = sub.add_parser(n)
        p.add_argument("--" + key, **optional_int)
        p.add_argument("--start-line", **optional_int)
        p.add_argument("--end-line", **optional_int)
        p.add_argument("--file")
    p = sub.add_parser("new_scenes")
    p.add_argument("count", type=int)
    sub.add_parser("list_scenes")
    p = sub.add_parser("run_episodes")
    p.add_argument("--scenes", nargs="+", required=True, dest="scenes_")
    p.add_argument("--world", **optional_int)
    p.add_argument("--version", **optional_int)
    p = sub.add_parser("read_output")
    p.add_argument("--scene", required=True)
    p.add_argument("--version", **optional_int)
    p.add_argument("--world", **optional_int)
    p.add_argument("--start-line", **optional_int)
    p.add_argument("--max-lines", **optional_int)
    p.add_argument("--contains")
    p.add_argument("--no-trace", action="store_true")
    p = sub.add_parser("view_images")
    p.add_argument("--scene", required=True)
    p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--version", **optional_int)
    p.add_argument("--world", **optional_int)
    p = sub.add_parser("submit")
    p.add_argument("--version", **optional_int)
    p.add_argument("--world", **optional_int)
    p.add_argument("--final", action="store_true")
    p.add_argument("--summary")
    p.add_argument("--note")
    if s.feedback is not None:
        p = sub.add_parser("list_real_episodes")
        p.add_argument("episodes", nargs="*")
        p = sub.add_parser("read_real_output")
        p.add_argument("--episode", required=True)
        p.add_argument("--start-line", **optional_int)
        p.add_argument("--max-lines", **optional_int)
        p.add_argument("--contains")
        p.add_argument("--no-trace", action="store_true")
        p = sub.add_parser("view_real_images")
        p.add_argument("--episode", required=True)
        p.add_argument("--names", nargs="+", required=True)
        p = sub.add_parser("read_real_depth")
        p.add_argument("--episode", required=True)
        p.add_argument("--look", required=True)
        for k in ("u0", "v0", "u1", "v1"):
            p.add_argument("--" + k, **optional_int)
    if not argv or argv[0] not in sub.choices:
        raise _Usage(f"which sub-command? There are {', '.join(sorted(sub.choices))}")
    a = vars(ap.parse_args(list(argv)))
    name = a.pop("sub")
    if name in ("write_program", "write_world"):  # (the file is read now: a bad one is a bad call)
        a["code"] = s._file(a.pop("file"), name)
        if a["base"] is not None:
            a["base"] = (
                s._version(a["base"])
                if name == "write_program"
                else s._world(a["base"], default_newest=True)
            )
    return name, a


def main(argv=None):
    """The practice command (bin/practice). The session: EVO_SESSION, set by the launcher; the
    caller must stand in that session's workspace. Prints the result; never a traceback or a path of
    the platform."""
    argv = list(sys.argv[1:] if argv is None else argv)
    d = Path(os.environ.get("EVO_SESSION") or "")
    try:
        st = json.loads((d / "state.json").read_text()) if (d / "state.json").is_file() else None
        if st is None or st.get("agent") != "claude_code":
            print("the practice command works only inside a session")
            return 2
        if Path.cwd().resolve() != (Path(st["root"]) / "workspace").resolve():
            print("the practice command works only from the session's workspace")
            return 2
        with open(d / ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            print(Session(d, log=lambda *x: _log(d, *x)).command(argv))
        return 0
    except Exception as e:  # (the platform's fault: said plainly, logged outside the workspace)
        import traceback

        _log(d, "PRACTICE FAILED: " + traceback.format_exc())
        print(f"the command failed ({type(e).__name__}): try again, or otherwise")
        return 1


def _log(d, *x):
    with open(Path(d) / "practice.log", "a") as f:
        f.write(" ".join(str(v) for v in x) + "\n")


if __name__ == "__main__":
    sys.exit(main())
