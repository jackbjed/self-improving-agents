"""The stress-test evaluation sets of push_object: "hard", 30 scenes, 6 groups of 5, each group one stress (the last,
all of them), and "hard_ext", 20 more scenes from the same generator and rules with their own seeds (identifier
SET_VERSION + "-ext"; relay and combined 4 each, the other groups 3). The set's identifier SET_VERSION ("itwm-push_object-hard-v1") is written into every scene file and its
manifest, and seeds each group's draws. Scenes are drawn with scene_gen.py's own drawing and rules (spec's values
changed in this process only), then distractors and obstacles are added under rules of their own, then each scene is
settled in the simulator (hard.py).

  turn         a larger turn: 140-180 deg (development 0-100; letters that look the same after half a turn excluded)
  relay        a longer push across the table, one arm then the other: 480-640 mm (development 80-320)
  tight        small thin letters: height 75-95 mm (development 100-140), strokes 0.65-0.80 of the usual width:
               90% coverage needs a more precise final pose (the tolerances are measured and kept per scene)
  distractors  3 other letters (other shapes, other colours), movable, near the way
  obstacles    3 fixed blocks 40-60 mm high near the way (posts and walls)
  combined     turn 120-180 deg, push 340-480 mm, a small thin letter, 2 distractors, 2 obstacles

Rules for the extras (beyond scene_gen.check and settles):
  - at least CLEAR_MM from the object's footprint at every pose of the straight way from the start to the area (25
    poses): the straight push stays possible, with room for a pad (spec.RULES pad_margin_mm 45) around the object;
  - on the table (30 mm inside the edge), clear of the robot's keep-out boxes, apart from one another (30 mm);
  - in the head camera's picture they never cover any part of the object at any pose of the way, nor of the area
    (reachmap.project, the camera of the first picture); distractors inside the picture.
Most extras are put near the way (a point along it, to one side, CLEAR_MM + 0-70 mm off the object's reach).

    envs/.maniskill/bin/python -I -m evo.sim2sim.push_object.make_hard --out OUT [--set hard|hard_ext] [--n-per-group 5]
        [--jobs 6] [--seed-suffix S]
        -> OUT/test/<set>/ (with --seed-suffix: OUT/<set>/): ep_NN.json, manifest.json, panel_manifest.json (read-only)
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from evo.sim2sim.push_object import (
    GENERATOR_VERSION,
    JUDGE_VERSION,
    letters,
    patterns,
    reachmap,
    spec,
)  # noqa: E402
from evo.sim2sim.push_object import scene_gen as G  # noqa: E402

# the set's identifier (see above); --seed-suffix appends "-<suffix>"
SET_VERSION = "itwm-push_object-hard-v1"
MS_PY = sys.executable  # (this module runs in the ManiSkill environment)
GROUPS = ("turn", "relay", "tight", "distractors", "obstacles", "combined")
EXT_COUNTS = dict(
    turn=3, relay=4, tight=3, distractors=3, obstacles=3, combined=4
)  # (the hard_ext set)
TIGHT = dict(height=(75.0, 95.0), stroke_jitter=(0.65, 0.80))
CLEAR_MM = 55.0
APART_MM = 30.0
OBSTACLE_RGB = dict(
    white=(0.86, 0.85, 0.82),
    light_grey=(0.70, 0.70, 0.68),
    beige=(0.80, 0.72, 0.58),
    slate=(0.42, 0.45, 0.50),
)
RES = 2.0
GX, GY = (-700.0, 700.0), (-600.0, 500.0)


def seed_of(name):
    return int(hashlib.sha256(f"{SET_VERSION}|{name}".encode()).hexdigest()[:16], 16)


@contextlib.contextmanager
def patched(group):
    """spec's numbers for this group, in this process only, restored afterwards."""
    saved = copy.deepcopy((spec.OBJECT, spec.PUSH, spec.OOD))
    try:
        if group in ("tight", "combined"):
            spec.OBJECT.update(TIGHT)
        if group == "turn":
            spec.OOD["spatial"]["turn"]["turn"] = (140.0, 180.0)
        if group == "relay":
            for k in spec.RELAY_SHIFTS:
                spec.OOD["relay"][k]["distance"] = (480.0, 640.0)
        if group == "combined":
            spec.OOD["spatial"]["turn"]["turn"] = (120.0, 180.0)
            spec.PUSH["distance"] = (340.0, 480.0)
        yield
    finally:
        o, p, d = saved
        spec.OBJECT.clear()
        spec.OBJECT.update(o)
        spec.PUSH.clear()
        spec.PUSH.update(p)
        spec.OOD.clear()
        spec.OOD.update(d)


def suite_shift(group, i):
    if group in ("turn", "combined"):
        return "spatial", "turn"
    if group == "relay":
        return "relay", spec.RELAY_SHIFTS[i % 2]
    return None, None


# ------------------------------------------------------------------------------------------------ rasters
def _grid_mask(polys, dilate_mm=0.0):
    n, m = int((GX[1] - GX[0]) / RES), int((GY[1] - GY[0]) / RES)
    img = np.zeros((m, n), np.uint8)
    for P in polys:
        q = np.round((np.asarray(P, float) - [GX[0], GY[0]]) / RES).astype(np.int32)
        cv2.fillConvexPoly(img, q, 1)
    if dilate_mm > 0:
        r = int(math.ceil(dilate_mm / RES))
        img = cv2.dilate(img, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return img


def swept(sc, k=25):
    return [P for p, y in G.path_poses(sc, k) for P in letters.placed(sc["object"]["shape"], p, y)]


def _img_mask(hulls3d, dilate_px=0):
    c = reachmap.HEAD_CAM
    img = np.zeros((c["h"], c["w"]), np.uint8)
    for pts in hulls3d:
        q = np.array([reachmap.project(p) for p in pts], np.float32)
        h = cv2.convexHull(q)
        cv2.fillConvexPoly(img, np.round(h).astype(np.int32), 1)
    if dilate_px:
        img = cv2.dilate(img, np.ones((2 * dilate_px + 1, 2 * dilate_px + 1), np.uint8))
    return img


def prisms(polys, z0, z1):
    return [[(x, y, z) for x, y in P for z in (z0, z1)] for P in polys]


def rect(xy, yaw, L, W):
    R = letters.rot2(yaw)
    return [
        np.array([[-L / 2, -W / 2], [L / 2, -W / 2], [L / 2, W / 2], [-L / 2, W / 2]]) @ R.T
        + np.asarray(xy, float)
    ]


# ------------------------------------------------------------------------------------------------ the extras
def _colour(rng, avoid):
    names = [n for n in spec.OBJECT_COLOURS if n not in avoid]
    n = names[int(rng.integers(0, len(names)))]
    return n, [float(v) for v in patterns.OBJECT_COLOURS[n]]


def add_extras(rng, sc, n_d, n_o, tries=3000):
    shape = sc["object"]["shape"]
    path = swept(sc)
    forbid = _grid_mask(path, CLEAR_MM)
    free_d = cv2.distanceTransform((1 - _grid_mask(path)).astype(np.uint8), cv2.DIST_L2, 5) * RES
    thick = float(shape["thick"])
    keep_img = _img_mask(prisms(path, 0.0, thick)) | _img_mask(
        prisms(letters.placed(shape, sc["target"]["xy_mm"], sc["target"]["yaw_deg"]), 0.0, 0.5)
    )
    p0, p1 = np.asarray(sc["object"]["xy_mm"], float), np.asarray(sc["target"]["xy_mm"], float)
    u = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-9)
    nrm = np.array([-u[1], u[0]])
    reach = letters.radius_mm(shape)
    taken = np.zeros_like(forbid)
    look = sc["target"]["look"]
    used_colours = {sc["object"]["colour"]}
    D, O = [], []
    want = ["distractor"] * n_d + ["obstacle"] * n_o
    for kind in want:
        for _ in range(tries):
            yaw = float(rng.uniform(0, 360))
            if kind == "distractor":
                letter = [l for l in letters.LETTERS if l != shape["letter"]][
                    int(rng.integers(0, len(letters.LETTERS) - 1))
                ]
                h = float(rng.uniform(95.0, 135.0))
                dshape = letters.make(
                    letter,
                    h,
                    letters.ASPECT[letter],
                    letters.STROKE[letter] * h,
                    float(rng.uniform(20.0, 30.0)),
                )
                half = letters.radius_mm(dshape)
                hgt = float(dshape["thick"])
            else:
                if rng.uniform() < 0.5:
                    Lm, Wm = float(rng.uniform(35, 55)), float(rng.uniform(35, 55))  # a post
                else:
                    Lm, Wm = float(rng.uniform(100, 170)), float(rng.uniform(25, 40))  # a wall
                hgt = float(rng.uniform(40.0, 60.0))
                half = 0.5 * math.hypot(Lm, Wm)
            if rng.uniform() < 0.8:  # near the way
                t = float(rng.uniform(0.1, 0.9))
                side = 1.0 if rng.uniform() < 0.5 else -1.0
                xy = (
                    p0
                    + (p1 - p0) * t
                    + side * nrm * (reach + CLEAR_MM + half * 0.6 + float(rng.uniform(0.0, 70.0)))
                )
            else:
                xy = np.array([rng.uniform(-560, 560), rng.uniform(-400, 150)])
            polys = (
                letters.placed(dshape, xy, yaw) if kind == "distractor" else rect(xy, yaw, Lm, Wm)
            )
            V = np.vstack(polys)
            R = spec.RULES
            if (
                V[:, 0].min() < GX[0] + R["edge_mm"]
                or V[:, 0].max() > GX[1] - R["edge_mm"]
                or V[:, 1].min() < GY[0] + R["edge_mm"]
                or V[:, 1].max() > GY[1] - R["edge_mm"]
            ):
                continue
            if any(G._overlaps_box(Q, box) for Q in polys for box in G.KEEP_OUT.values()):
                continue
            fp = _grid_mask(polys)
            if (fp & forbid).any() or (fp & taken).any():
                continue
            if (_img_mask(prisms(polys, 0.0, hgt), 3) & keep_img).any():
                continue
            if kind == "distractor":
                inside, hidden = reachmap.seen(polys, z_mm=hgt, margin_px=R["image_margin_px"])
                if not inside or hidden > R["hidden_max"]:
                    continue
            clear = float(free_d[fp.astype(bool)].min())
            taken |= _grid_mask(polys, APART_MM)
            if kind == "distractor":
                cname, crgb = _colour(
                    rng,
                    used_colours
                    | {
                        n
                        for n in spec.OBJECT_COLOURS
                        if min(
                            patterns.distance(patterns.OBJECT_COLOURS[n], look["rgb"]),
                            patterns.distance(patterns.OBJECT_COLOURS[n], look["rgb2"]),
                        )
                        < spec.COLOUR_APART
                    },
                )
                used_colours.add(cname)
                F = spec.FRICTION[
                    "slippery" if sc["meta"]["friction_class"] == "slippery" else "grippy"
                ]["object"]
                fr = G._logu(rng, F) if sc["meta"]["friction_class"] == "slippery" else G._u(rng, F)
                D.append(
                    dict(
                        label=f"distractor_{len(D)}",
                        shape=dshape,
                        density=round(G._logu(rng, spec.OBJECT["density"]), 1),
                        friction=round(fr, 5),
                        colour=cname,
                        rgb=crgb,
                        xy_mm=[round(float(v), 1) for v in xy],
                        yaw_deg=round(yaw, 2),
                        clearance_mm=round(clear, 1),
                    )
                )
            else:
                cn = list(OBSTACLE_RGB)[int(rng.integers(0, len(OBSTACLE_RGB)))]
                O.append(
                    dict(
                        label=f"obstacle_{len(O)}",
                        xy_mm=[round(float(v), 1) for v in xy],
                        yaw_deg=round(yaw, 2),
                        size_mm=[round(Lm, 1), round(Wm, 1), round(hgt, 1)],
                        colour=cn,
                        rgb=list(OBSTACLE_RGB[cn]),
                        clearance_mm=round(clear, 1),
                    )
                )
            break
        else:
            return None
    return D, O


def tolerance(sc):
    """How precise the final pose must be: the smallest shift (mm, over 16 directions) and turn (deg, either sense) of
    the object away from the area's pose at which coverage falls below 0.90 (fixed, whatever the protocol)."""
    shape, a = sc["object"]["shape"], sc["target"]
    area = letters.placed(shape, a["xy_mm"], a["yaw_deg"])

    def cov(dx, dy, dyaw):
        return letters.coverage(
            letters.placed(shape, np.asarray(a["xy_mm"]) + [dx, dy], a["yaw_deg"] + dyaw), area
        )

    def first(f, hi):
        lo = 0.0
        if f(hi) >= 0.9:
            return hi
        for _ in range(18):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) >= 0.9 else (lo, mid)
        return hi

    shift = min(
        first(lambda r, t=t: cov(r * math.cos(t), r * math.sin(t), 0.0), 60.0)
        for t in np.linspace(0, 2 * math.pi, 16, endpoint=False)
    )
    turn = min(first(lambda r, s=s: cov(0.0, 0.0, s * r), 45.0) for s in (1.0, -1.0))
    return dict(shift_mm=round(shift, 2), turn_deg=round(turn, 2))


def to_layout(sc, D, O):
    L = G.to_layout(sc)
    L["Distractors"] = [
        dict(
            d,
            default_pos=[
                d["xy_mm"][0] / 1000,
                d["xy_mm"][1] / 1000,
                G.TABLE_Z + float(d["shape"]["thick"]) / 2000 + 0.0005,
            ],
            default_ori=G._qz(d["yaw_deg"]),
            mass_kg=round(letters.mass_kg(d["shape"], d["density"]), 6),
        )
        for d in D
    ]
    L["Obstacles"] = [dict(o) for o in O]
    L["HardSet"] = SET_VERSION
    return L


SETTLE = r"""
import sys, json, math
import numpy as np
from evo.sim2sim.push_object import scene_gen as G
from evo.sim2sim.push_object.hard import PushObjectHard
L = json.load(open(sys.argv[1])); env = PushObjectHard(L, cameras=())
bad = G.settles(L['Scene'], env.pose('object'), env.settle_speed['object'])
bad += [('not_done_at_start', 'object')] if env.info()['area_covered'] else []
for k, d in enumerate(L.get('Distractors') or []):
    p, R = env.extra_pose('distractor_%d' % k)
    if np.linalg.norm(p[:2] * 1000 - np.asarray(d['xy_mm'])) > 2.0 or math.degrees(math.acos(min(1.0, float(R[2, 2])))) > 2.0:
        bad.append(('settles', 'distractor_%d' % k))
print('SETTLE ' + json.dumps(bad)); env.close()
"""


def settle_one(f):
    try:
        r = subprocess.run(
            [MS_PY, "-I", "-c", SETTLE, str(f)],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=600,
            env=dict(os.environ, PYTHONNOUSERSITE="1"),
        )
        line = next((x for x in r.stdout.splitlines() if x.startswith("SETTLE ")), None)
        return json.loads(line[7:]) if line else [["simulator_error", r.stderr[-300:]]]
    except subprocess.TimeoutExpired:
        return [["simulator_error", "wall-clock limit"]]


def draw_group(group, n, out_work, jobs, log, gi=0):
    rng = np.random.default_rng(seed_of(group))
    n_d = 3 if group == "distractors" else 2 if group == "combined" else 0
    n_o = 3 if group == "obstacles" else 2 if group == "combined" else 0
    kept, thrown, k = [], {}, 0
    slots = []
    for i in range(n):
        cls = "slippery" if i % 3 == 2 else "grippy"
        letter = spec.LETTERS[
            (gi * n + i) % len(spec.LETTERS)
        ]  # (the letters in turn over the whole set)
        slots.append((i, cls, letter))
    pending = list(slots)
    while pending:
        batch = []
        for i, cls, letter in pending:
            suite, shift = suite_shift(group, i)
            with patched(group):
                for _ in range(200):
                    sc, th = G.draw(rng, cls, suite, shift, letter)
                    for t in th:
                        for r in t:
                            thrown[r] = thrown.get(r, 0) + 1
                    ex = add_extras(rng, sc, n_d, n_o) if (n_d or n_o) else ([], [])
                    if ex is not None:
                        break
                    thrown["extras_no_room"] = thrown.get("extras_no_room", 0) + 1
            D, O = ex
            sc["meta"]["hard"] = dict(
                set=SET_VERSION,
                group=group,
                distractors=len(D),
                obstacles=len(O),
                tolerance=tolerance(sc),
            )
            sc["distractors"], sc["obstacles"] = D, O
            f = out_work / f"{group}_{k:03d}.json"
            k += 1
            f.write_text(json.dumps(to_layout(sc, D, O)))
            batch.append((i, cls, letter, sc, f))
        with ThreadPoolExecutor(min(jobs, 6)) as ex_:
            res = list(ex_.map(settle_one, [b[4] for b in batch]))
        pending = []
        for (i, cls, letter, sc, f), bad in zip(batch, res):
            if bad:
                for b in {x[0] for x in bad}:
                    thrown["sim:" + b] = thrown.get("sim:" + b, 0) + 1
                pending.append((i, cls, letter))
            else:
                kept.append((i, sc, f))
        log(f"{group}: {len(kept)} of {n} kept")
    kept.sort(key=lambda x: x[0])
    return kept, thrown


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", default="hard", choices=["hard", "hard_ext"])
    ap.add_argument("--n-per-group", type=int, default=5, help="(hard only; hard_ext: EXT_COUNTS)")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument(
        "--seed-suffix",
        default="",
        help="(a test set of other draws: e.g. 'dev'; the held-out set has none)",
    )
    a = ap.parse_args()
    global SET_VERSION
    if a.set == "hard_ext":
        SET_VERSION = SET_VERSION + "-ext"
    counts = EXT_COUNTS if a.set == "hard_ext" else {g: a.n_per_group for g in GROUPS}
    if a.seed_suffix:
        SET_VERSION = SET_VERSION + "-" + a.seed_suffix
    out = Path(a.out)
    d = out / "test" / a.set if not a.seed_suffix else out / a.set
    if (d / "panel_manifest.json").exists():
        raise SystemExit(f"{d}: exists (frozen)")
    work = out / f".work_{a.set}"
    work.mkdir(parents=True, exist_ok=True)
    files, scenes_, thrown_all = [], [], {}
    for gi, g in enumerate(GROUPS):
        kept, thrown = draw_group(g, counts[g], work, a.jobs, print, gi)
        thrown_all[g] = thrown
        scenes_ += [(g, sc, f) for _, sc, f in kept]
    d.mkdir(parents=True)
    for i, (g, sc, f) in enumerate(scenes_):
        t = d / f"ep_{i:02d}.json"
        t.write_text(f.read_text())
        files.append(t)
    pm = [dict(file=f.name, sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in files]
    (d / "panel_manifest.json").write_text(json.dumps(pm, indent=1))
    S = [x[1] for x in scenes_]
    man = dict(
        benchmark="push_object",
        set=SET_VERSION,
        split=a.set,
        generator=GENERATOR_VERSION,
        judge=JUDGE_VERSION,
        made=time.strftime("%Y-%m-%d %H:%M"),
        scenes=len(files),
        **({"counts": counts} if a.set == "hard_ext" else {}),
        groups=[x[0] for x in scenes_],
        seeds={g: seed_of(g) for g in GROUPS},
        letters=[s["object"]["shape"]["letter"] for s in S],
        friction_class=[s["meta"]["friction_class"] for s in S],
        push=[s["meta"]["push"] for s in S],
        arms=[s["meta"]["arms"]["plan"] for s in S],
        tolerance=[s["meta"]["hard"]["tolerance"] for s in S],
        distractors=[len(s["distractors"]) for s in S],
        obstacles=[len(s["obstacles"]) for s in S],
        extras_clearance_mm=[
            [x["clearance_mm"] for x in s["distractors"] + s["obstacles"]] for s in S
        ],
        thrown=thrown_all,
        note="the first valid draws of each group, in order; no outcome was looked at",
    )
    (d / "manifest.json").write_text(json.dumps(man, indent=1))
    for f in d.iterdir():
        f.chmod(0o444)
    print(json.dumps({k: man[k] for k in ("scenes", "groups", "letters", "tolerance")}))


if __name__ == "__main__":
    main()
