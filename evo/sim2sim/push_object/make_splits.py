"""The frozen scene sets of push_object and their manifests. Run ONCE; a set that exists is never drawn again.

    envs/.maniskill/bin/python -I -m evo.sim2sim.push_object.make_splits --out OUT [--jobs 4] [--only NAME ...]

  initial_observation  1    a development draw, for the shared look (never a development or held-out scene)
  dev                  10   the official development panel: chosen from a pool of development draws for COVERAGE (letters,
                            sizes, weights, push lengths and turns, looks, which arm's side), without looking at any outcome;
                            3 of the 10 slippery. Its FIRST FIVE scenes (what a five-scene submission uses) are five
                            different letters, 2 slippery and 3 grippy, with both arms' sides
  heldout_id           30   fresh development draws, 10 of the 30 slippery
  ood_geometry         20   one shifted factor per scene: letter, size, thickness (in turn)
  ood_spatial          20   far (10), turn (10)
  ood_dynamics         20   object_density, friction_between, object_friction_high, table_friction_high (5 each)
  ood_appearance       20   colour (10), pattern (10)
  ood_combinations     20   the four withheld combinations (5 each)
  ood_relay            20   scenes no single arm can do: left_to_right (10), right_to_left (10); the start and the area further
                            apart than in development (added after the others, with its own seed; they were not redrawn)
In every set a third of the scenes are slippery where the shift leaves the friction free (every third scene; not in the
shifts that set the friction themselves).

A scene is kept if it meets every rule of spec.RULES: those that need no simulation (scene_gen.check), and, in the
simulator, that the object stays where it was put while the scene settles. No scene is dropped or chosen for what the
reference pusher (reference.py) does on it.

Written per set (OUT/<set>/): ep_NN.json (the scenes), manifest.json (every file's sha256, the generator's version,
each scene's letter, friction class, both frictions, mass, shift), rejections.json (every draw thrown away, by rule).
Then the folder is made read-only. OUT/PRIVATE_seeds.json holds the sets' seeds (drawn here, from the system's random
source); OUT/SETS.json lists the sets."""

import argparse
import collections
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from evo.sim2sim.push_object import GENERATOR_VERSION, JUDGE_VERSION, spec  # noqa: E402
from evo.sim2sim.push_object import scene_gen as G

PLAN = dict(
    initial_observation=[(None, None)],
    dev=[(None, None)],
    heldout_id=[(None, None)],
    **{"ood_" + s: [(s, k) for k in spec.OOD[s]] for s in spec.SUITES},
)
DEV_POOL = 45
GRIPPY_ONLY = ("friction_between", "object_friction_high", "table_friction_high", "mixed_friction")
MS_PY = sys.executable  # (this module runs in the ManiSkill environment)


def settle_one(f):
    """In its own process (the ManiSkill environment's Python): build the scene, let it settle. -> the rules broken."""
    code = (
        "import sys, json\n"
        "from evo.sim2sim.push_object import scene_gen as G\nfrom evo.sim2sim.push_object.env import PushObject\n"
        "L = json.load(open(sys.argv[1])); env = PushObject(L, cameras=())\n"
        "bad = G.settles(L['Scene'], env.pose('object'), env.settle_speed['object'])\n"
        "i = env.info()\n"
        "bad += [('not_done_at_start', 'object')] if i['area_covered'] else []\n"
        "print('SETTLE ' + json.dumps(bad)); env.close()\n"
    )
    try:
        r = subprocess.run(
            [MS_PY, "-I", "-c", code, str(f)],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=600,
            env=dict(os.environ, PYTHONNOUSERSITE="1"),
        )
        l = next((x for x in r.stdout.splitlines() if x.startswith("SETTLE ")), None)
        return json.loads(l[7:]) if l else [["simulator_error", r.stderr[-200:]]]
    except subprocess.TimeoutExpired:
        return [["simulator_error", "wall-clock limit"]]


def cells(sc):
    """What a scene shows of the development variation (for choosing a development panel that covers it)."""
    F = sc["meta"]["factors"]
    o = sc["object"]
    m = sc["meta"]
    return {
        "letter:" + F["letter"],
        "pattern:" + F["pattern"],
        "colour:" + sc["target"]["look"]["colour"],
        "object:" + o["colour"],
        "large" if F["large"] else "small",
        "dense" if F["dense"] else "light",
        "long" if F["long"] else "short",
        "big_turn" if F["big_turn"] else "small_turn",
        "thick" if o["shape"]["thick"] >= 25 else "flat",
        "arms:" + str(m["arms"]["plan"]),
        "turn_left" if m["push"]["turn_deg"] > 0 else "turn_right",
        "far_from_robot" if sc["target"]["xy_mm"][1] > -150 else "near_robot",
    }


def choose_dev(pool, n, slippery):
    """n scenes of the pool, `slippery` of them slippery, in the panel's ORDER: each next one the scene (of the class whose
    turn it is) that shows the most cells not yet shown twice; ties go to the earlier draw. Outcomes are not looked at.
    The FIRST FIVE are a panel of their own (a submission of five scenes uses exactly these): five different letters, two
    of them slippery (places 2 and 4), and both arms' sides among them; the other five complete the panel of ten."""
    seen, chosen = collections.Counter(), []
    order = ["grippy", "slippery", "grippy", "slippery", "grippy"] + [
        "slippery" if k < slippery - 2 else "grippy" for k in range(n - 5)
    ]
    letter = lambda i: pool[i]["object"]["shape"]["letter"]
    side = (
        lambda i: str(pool[i]["meta"]["arms"]["plan"]).split()[0]
        if pool[i]["meta"]["friction_class"] != "slippery"
        else ("left" if pool[i]["object"]["xy_mm"][0] < 0 else "right")
    )
    for k, cls in enumerate(order[:n]):
        cand = [
            i
            for i, sc in enumerate(pool)
            if sc["meta"]["friction_class"] == cls and i not in chosen
        ]
        if k < 5:
            first = [i for i in cand if letter(i) not in {letter(j) for j in chosen}] or cand
            if (
                k == 4 and len({side(j) for j in chosen}) == 1
            ):  # (the fifth brings the other arm's side if the first four are all on one)
                first = [i for i in first if side(i) not in {side(j) for j in chosen}] or first
            cand = first
        best = max(cand, key=lambda i: (sum(1 for c in cells(pool[i]) if seen[c] < 2), -i))
        chosen.append(best)
        seen.update(cells(pool[best]))
    return chosen, dict(seen)


def make(name, out, seed, jobs, log=print):
    d = out / name
    if (d / "manifest.json").exists():
        log(f"{name}: exists, left as it is")
        return json.loads((d / "manifest.json").read_text())
    n = spec.SPLITS[name]
    plan = PLAN[name]
    rng = np.random.default_rng(seed)
    work = out / f".work_{name}"
    work.mkdir(parents=True, exist_ok=True)
    thrown, kept, k = collections.Counter(), [], 0
    want = DEV_POOL if name == "dev" else n
    m = len(plan)
    letters_ = list(spec.LETTERS)
    slots, count = [], collections.Counter()
    for i in range(want):
        suite, shift = plan[i % m]
        cls = "slippery" if i % 3 == 2 and shift not in GRIPPY_ONLY else "grippy"
        # (the letters in turn WITHIN each friction class, the slippery scenes starting one letter on: every letter is
        #  slippery as often as any other; taken in turn over all scenes, only two of the six letters ever were)
        letter = letters_[(count[cls] + (1 if cls == "slippery" else 0)) % len(letters_)]
        count[cls] += 1
        slots.append(
            ((suite, shift), cls, letter if shift not in ("letter", "letter_pattern") else None)
        )
    draws = 0
    per_shift = collections.Counter()
    per_shift_draws = collections.Counter()
    per_class_draws = collections.Counter()
    pending = list(slots)
    while pending:
        batch = []
        for (suite, shift), cls, letter in pending:
            sc, th = G.draw(rng, cls, suite, shift, letter)
            draws += 1 + len(th)
            per_shift_draws[str(shift)] += 1 + len(th)
            per_class_draws[cls] += 1 + len(th)
            for t in th:
                thrown.update(t)
            f = work / f"cand_{k:04d}.json"
            f.write_text(json.dumps(G.to_layout(sc)))
            k += 1
            batch.append(((suite, shift), cls, letter, sc, f))
        with ThreadPoolExecutor(min(jobs, 4)) as ex:
            res = list(ex.map(settle_one, [b[4] for b in batch]))
        pending = []
        for (ss, cls, letter, sc, f), bad in zip(batch, res):
            if bad:
                thrown.update(sorted({b[0] for b in bad}))
                pending.append((ss, cls, letter))
            else:
                kept.append((ss, cls, sc, f))
                per_shift[str(ss[1])] += 1
        log(f"{name}: {len(kept)} of {want} kept ({draws} draws so far)")
    chosen_cells = None
    if name == "dev":
        idx, chosen_cells = choose_dev(
            [x[2] for x in kept], n, slippery=int(round(n * spec.SLIPPERY_SHARE))
        )
        kept = [kept[i] for i in idx]
    d.mkdir(parents=True)
    files = []
    for i, (ss, cls, sc, f) in enumerate(kept[:n]):
        g = d / f"ep_{i:02d}.json"
        g.write_text(f.read_text())
        files.append(g)
    S = [x[2] for x in kept[:n]]
    man = dict(
        benchmark="push_object",
        split=name,
        generator=GENERATOR_VERSION,
        judge=JUDGE_VERSION,
        made=time.strftime("%Y-%m-%d %H:%M"),
        scenes=len(files),
        files=[dict(file=g.name, sha256=hashlib.sha256(g.read_bytes()).hexdigest()) for g in files],
        shifts=[x[0][1] for x in kept[:n]],
        friction_class=[s["meta"]["friction_class"] for s in S],
        letters=[s["object"]["shape"]["letter"] for s in S],
        object_friction=[s["object"]["friction"] for s in S],
        table_friction=[s["table"]["friction"] for s in S],
        mass_kg=[s["meta"]["mass_kg"] for s in S],
        arms=[s["meta"]["arms"]["plan"] for s in S],
        push=[s["meta"]["push"] for s in S],
        rules=spec.RULES,
        drawn=draws,
        pool=want,
        coverage=chosen_cells,
        note="chosen for coverage from a pool of development draws; no outcome was looked at"
        if name == "dev"
        else "the first valid draws, in order",
    )
    (d / "rejections.json").write_text(
        json.dumps(
            dict(
                split=name,
                scenes_kept=len(kept) if name != "dev" else want,
                draws=draws,
                thrown_by_rule=dict(thrown),
                per_shift=dict(kept=dict(per_shift), draws=dict(per_shift_draws)),
                draws_per_friction_class=dict(per_class_draws),
                note="a draw can break several rules (each is counted); the rule that needs the simulator (settles) is tested only on draws that met the others",
            ),
            indent=1,
        )
    )
    (d / "manifest.json").write_text(json.dumps(man, indent=1))
    for f in d.rglob("*"):
        if f.is_file():
            f.chmod(0o444)
    shutil.rmtree(work, ignore_errors=True)
    return man


def scene_key(L):
    return hashlib.sha256(
        json.dumps(
            [L["Scene"]["object"], L["Scene"]["target"], L["Scene"]["table"]], sort_keys=True
        ).encode()
    ).hexdigest()


def separation(out):
    """No scene in two sets: by file hash and by the scene's content. -> the overlaps found ([]: none)."""
    seen, bad = {}, []
    for d in sorted(p for p in Path(out).iterdir() if p.is_dir() and not p.name.startswith(".")):
        for f in sorted(d.glob("ep_*.json")):
            for kk in (
                hashlib.sha256(f.read_bytes()).hexdigest(),
                scene_key(json.loads(f.read_text())),
            ):
                if kk in seen and seen[kk][0] != d.name:
                    bad.append((seen[kk], (d.name, f.name)))
                seen[kk] = (d.name, f.name)
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sf = out / "PRIVATE_seeds.json"
    seeds = json.loads(sf.read_text()) if sf.exists() else {}
    had = dict(seeds)
    for name in spec.SPLITS:
        seeds.setdefault(name, secrets.randbits(48))
    seeds.setdefault("practice", secrets.randbits(48))
    if (
        seeds != had
    ):  # (a set added later gets its seed added; the seeds that exist are never changed)
        assert all(seeds[k] == v for k, v in had.items())
        if sf.exists():
            sf.chmod(0o600)
        sf.write_text(json.dumps(seeds, indent=1))
        sf.chmod(0o400)
    for name in spec.SPLITS:
        if a.only and name not in a.only:
            continue
        make(name, out, seeds[name], a.jobs)
    bad = separation(out)
    idx = dict(
        benchmark="push_object",
        generator=GENERATOR_VERSION,
        judge=JUDGE_VERSION,
        sets={
            p.name: json.loads((p / "manifest.json").read_text())["scenes"]
            for p in sorted(out.iterdir())
            if (p / "manifest.json").exists()
        },
        overlaps=bad,
        checked=time.strftime("%Y-%m-%d %H:%M"),
    )
    (out / "SETS.json").write_text(json.dumps(idx, indent=1))
    print(json.dumps(idx, indent=1))
    if bad:
        raise SystemExit("scenes in more than one set")


if __name__ == "__main__":
    main()
