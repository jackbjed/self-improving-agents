"""Scenes of push_object: drawing one from a distribution (spec.py), the rules it must meet, and the scene as the
simulator's layout file. No simulator and no kinematics here (the reach rule reads the measured grid of reachmap.py),
so this runs in either environment (core or ManiSkill).

A scene (mm, degrees; the table's frame: z up, the table's surface at z = 0, +x to the robot's right, +y away from it):
    {"object": {"shape": {"letter", "height", "width", "stroke", "thick"}, "density", "friction", "xy_mm" (its centre of
                mass), "yaw_deg" (0: the letter upright seen from above with +y up), "colour", "rgb"},
     "target": {"xy_mm", "yaw_deg", "look": {"pattern", "colour", "rgb", "rgb2", "period_mm", "angle_deg"}},
     "table":  {"friction"},
     "meta":   {"distribution", "shift" (the ONE factor outside development, or null), "friction_class", "factors", "arms"}}

draw(rng, friction_class, suite=None, shift=None, letter=None)   one scene of the development distribution, or of a suite
check(scene)                              the rules that need no simulation -> the names of those it breaks ([]: none)
to_layout(scene)                          the simulator's layout"""

from __future__ import annotations

import copy
import json
import math

import numpy as np

from evo.sim2sim import (
    SWEEP_ASSETS as _SWEEP_ASSETS,
)  # (the release's copy of RoboDojo's sweep assets: the same files)
from evo.sim2sim.push_object import BENCHMARK, GENERATOR_VERSION, letters, patterns, reachmap, spec

BASE = _SWEEP_ASSETS / "layouts" / "sweep_blocks_4.json"
TABLE_Z = 0.765
X_MM, Y_MM = (-700.0, 700.0), (-600.0, 500.0)
KEEP_OUT = {
    "the left arm's base": (-390.0, -540.0, -210.0, -360.0),
    "the right arm's base": (210.0, -540.0, 390.0, -360.0),
    "the camera stand's foot": (-165.0, -600.0, 165.0, -410.0),
}  # (x0, y0, x1, y1) mm: sweep_blocks/scene_gen.py's
# mean object/table friction below which both arms must reach the whole way (reach_plan; 0.0: never)
BRAKE_BELOW = 0.0
# a surface of the slippery class (spec.FRICTION: up to 0.12; the classes' gap starts at 0.15)
SLIPPERY_BELOW = 0.135
EMPTY = dict(
    object=None, target=None, table=dict(friction=0.8), meta=dict(distribution="empty", shift=None)
)
_BASE = None


def base():
    global _BASE
    if _BASE is None:
        _BASE = json.loads(BASE.read_text())
    return _BASE


def object_parts(sc):
    return letters.placed(sc["object"]["shape"], sc["object"]["xy_mm"], sc["object"]["yaw_deg"])


def target_parts(sc):
    return letters.placed(sc["object"]["shape"], sc["target"]["xy_mm"], sc["target"]["yaw_deg"])


def push(sc):
    """What the scene asks for -> (distance mm centre to centre, the smallest turn, signed degrees, to a pose that looks like the area's)."""
    d = float(
        np.linalg.norm(
            np.asarray(sc["target"]["xy_mm"], float) - np.asarray(sc["object"]["xy_mm"], float)
        )
    )
    return d, letters.turn_between(
        sc["object"]["shape"], sc["object"]["yaw_deg"], sc["target"]["yaw_deg"]
    )


def mean_friction(sc):
    return (float(sc["object"]["friction"]) + float(sc["table"]["friction"])) / 2.0


# ------------------------------------------------------------------------------------------------ the rules
def _overlaps_box(P, box):
    x0, y0, x1, y1 = box
    Q = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
    for A, B in ((P, Q), (Q, P)):  # separating axes of two convex polygons
        for i in range(len(A)):
            e = A[(i + 1) % len(A)] - A[i]
            n = np.array([e[1], -e[0]])
            if (A @ n).max() < (B @ n).min() or (B @ n).max() < (A @ n).min():
                return False
    return True


def path_poses(sc, k=None):
    """The straight way from the start to the area, as k poses (xy, yaw): the position and the turn in equal steps."""
    k = int(k or spec.RULES["path_samples"])
    p0, p1 = np.asarray(sc["object"]["xy_mm"], float), np.asarray(sc["target"]["xy_mm"], float)
    y0 = float(sc["object"]["yaw_deg"])
    turn = push(sc)[1]
    return [(p0 + (p1 - p0) * t, y0 + turn * t) for t in np.linspace(0.0, 1.0, k)]


def reach_plan(sc):
    """REACH, concretely. A closed gripper pointing straight down is a pad; it needs RULES["pad_margin_mm"] of room around
    the object. For each of path_samples poses on the straight way from the start to the area: which arms can put a pad
    ANYWHERE within that margin of the object's footprint there, facing any way (the measured grid of reachmap.py).
    The scene is workable if ONE arm covers every pose, or the two IN TURN: one covers every pose up to some pose, the
    other every pose from that pose on (so at the hand-over pose both reach all around the object). If the mean of the
    object's and the table's friction is below BRAKE_BELOW (0.0, so never), BOTH arms must cover EVERY pose: on such a
    surface the object does not stop where a pusher stops, and a second gripper must be able to stop it on the way.
    -> dict(ok, plan ("left" | "right" | "left then right" | "right then left" | None), start, target (the arms that cover
    the first and the last pose), brake (a slippery scene), brake_ok (both arms cover every pose))"""
    m = spec.RULES["pad_margin_mm"]
    cover = [
        reachmap.arms_covering(letters.placed(sc["object"]["shape"], p, y), m)
        for p, y in path_poses(sc)
    ]
    plan = None
    for a in reachmap.ARMS:
        if all(a in c for c in cover):
            plan = a
            break
    if plan is None:
        for a, b in (("left", "right"), ("right", "left")):
            if any(
                all(a in c for c in cover[: i + 1]) and all(b in c for c in cover[i:])
                for i in range(len(cover))
            ):
                plan = f"{a} then {b}"
                break
    brake = bool(mean_friction(sc) < BRAKE_BELOW)
    brake_ok = bool(
        all(len(c) == 2 for c in cover)
        # (a slippery scene: BOTH arms all around the object, all the way: one pushes, the other stops it)
    )
    return dict(
        ok=bool(plan is not None and (brake_ok or not brake)),
        plan=plan,
        start=sorted(cover[0]),
        target=sorted(cover[-1]),
        brake=brake,
        brake_ok=brake_ok,
    )


def check(sc, reach=True, ranges=True):
    """The rules of spec.RULES that need no simulation. -> the NAMES of the rules this scene breaks (with what breaks them)."""
    R, bad = spec.RULES, []
    O = dict(object=object_parts(sc), area=target_parts(sc))
    for n, parts in O.items():
        P = np.vstack(parts)
        if (
            P[:, 0].min() < X_MM[0] + R["edge_mm"]
            or P[:, 0].max() > X_MM[1] - R["edge_mm"]
            or P[:, 1].min() < Y_MM[0] + R["edge_mm"]
            or P[:, 1].max() > Y_MM[1] - R["edge_mm"]
        ):
            bad.append(("on_table", n))
        if any(_overlaps_box(Q, box) for Q in parts for box in KEEP_OUT.values()):
            bad.append(("clear_of_robot", n))
        inside, hidden = reachmap.seen(
            parts,
            z_mm=float(sc["object"]["shape"]["thick"]) if n == "object" else 0.0,
            margin_px=R["image_margin_px"],
        )
        if not inside:
            bad.append(("in_view", n))
        elif hidden > R["hidden_max"]:
            bad.append(("not_hidden", n))
    if letters.coverage(O["object"], O["area"]) > spec.START_COVER_MAX:
        bad.append(("start_apart", "the object already covers the area"))
    if ranges:
        d, turn = push(sc)
        sh = sc["meta"].get("shift")
        dr = (
            spec.OOD["spatial"]["far"]["distance"]
            if sh == "far"
            else spec.OOD["relay"][sh]["distance"]
            if sh in spec.RELAY_SHIFTS
            else spec.PUSH["distance"]
        )
        tr = spec.OOD["spatial"]["turn"]["turn"] if sh == "turn" else spec.PUSH["turn"]
        if not (dr[0] - 0.5 <= d <= dr[1] + 0.5):
            bad.append(("push_distance", round(d, 1)))
        if not (tr[0] - 0.5 <= abs(turn) <= tr[1] + 0.5):
            bad.append(("push_turn", round(turn, 1)))
    if reach and not bad:
        plan = reach_plan(sc)
        if plan["plan"] is None:
            bad.append(
                (
                    "reach",
                    "no arm, and no two arms in turn, cover the way from the start to the area",
                )
            )
        elif not plan["ok"]:
            bad.append(
                ("reach_brake", "a slippery scene that is not within both arms' reach all the way")
            )
        sh = sc["meta"].get("shift")
        if (
            sh in spec.RELAY_SHIFTS and not bad
            # RELAY: only the first arm at the start, only the second at the area, a hand-over pose on the way
        ):
            first, second = spec.OOD["relay"][sh]["order"]
            if not (
                plan["plan"] == f"{first} then {second}"
                and plan["start"] == [first]
                and plan["target"] == [second]
            ):
                bad.append(
                    (
                        "relay",
                        f"not a scene for {first} then {second}: plan {plan['plan']}, at the start {plan['start']}, at the area {plan['target']}",
                    )
                )
    return bad


def settles(sc, pose, speed_mm_s):
    """After the simulator let the scene settle: the object's pose (position m, 3x3) and speed. -> the rules broken."""
    R = spec.RULES
    p, Rm = pose
    if (
        float(np.linalg.norm(np.asarray(p[:2]) * 1000 - np.asarray(sc["object"]["xy_mm"], float)))
        > R["settle_mm"]
        or speed_mm_s > R["settle_mm_s"]
        or math.degrees(math.acos(float(np.clip(Rm[2, 2], -1, 1)))) > R["settle_tilt_deg"]
    ):
        return [("settles", "object")]
    return []


# ------------------------------------------------------------------------------------------------ drawing
def _u(rng, r):
    """A draw from a range (lo, hi), or from one of two ranges ((lo, hi), (lo, hi))."""
    if isinstance(r[0], (tuple, list)):
        r = r[int(rng.integers(0, len(r)))]
    return float(rng.uniform(r[0], r[1]))


def _logu(rng, r):
    if isinstance(r[0], (tuple, list)):
        r = r[int(rng.integers(0, len(r)))]
    return float(math.exp(rng.uniform(math.log(r[0]), math.log(r[1]))))


def factors(sc):
    """The bins a scene falls in (spec.BINS)."""
    B = spec.BINS
    o = sc["object"]
    d, turn = push(sc)
    return dict(
        large=bool(o["shape"]["height"] >= B["large"]),
        dense=bool(o["density"] >= B["dense"]),
        long=bool(d >= B["long"]),
        big_turn=bool(abs(turn) >= B["big_turn"]),
        object_slippery=bool(o["friction"] < SLIPPERY_BELOW),
        table_slippery=bool(sc["table"]["friction"] < SLIPPERY_BELOW),
        letter=o["shape"]["letter"],
        pattern=sc["target"]["look"]["pattern"],
    )


def withheld(sc):
    """The withheld pairs (spec.WITHHELD) a scene is in."""
    f = factors(sc)
    out = []
    if f["object_slippery"] != f["table_slippery"]:
        out.append("mixed_friction")
    if f["large"] and f["dense"]:
        out.append("large_dense")
    if f["long"] and f["big_turn"]:
        out.append("long_big_turn")
    if (f["letter"], f["pattern"]) in spec.LETTER_PATTERN:
        out.append("letter_pattern")
    return out


def _look(rng, colours, pats, table=patterns.COLOURS):
    name = colours[int(rng.integers(0, len(colours)))]
    rgb = list({**patterns.COLOURS, **patterns.OOD_COLOURS}[name])
    return dict(
        pattern=pats[int(rng.integers(0, len(pats)))],
        colour=name,
        rgb=[float(v) for v in rgb],
        rgb2=patterns.second_colour(rgb, rng),
        period_mm=round(_u(rng, spec.LOOK["period"]), 1),
        angle_deg=round(_u(rng, spec.LOOK["angle"]), 1),
    )


def _object_colour(rng, look):
    names = [
        n
        for n in spec.OBJECT_COLOURS
        if min(
            patterns.distance(patterns.OBJECT_COLOURS[n], look["rgb"]),
            patterns.distance(patterns.OBJECT_COLOURS[n], look["rgb2"]),
        )
        >= spec.COLOUR_APART
    ]
    n = names[int(rng.integers(0, len(names)))]
    return n, [float(v) for v in patterns.OBJECT_COLOURS[n]]


def _draw_once(rng, cls, suite, shift, letter):
    S_, O_ = spec, spec.OOD
    sh = (O_[suite][shift] if suite and suite != "combinations" else {}) or {}
    combo = shift if suite == "combinations" else None
    # ---- the letter and its size
    if shift == "letter":
        letter = sh["letters"][int(rng.integers(0, len(sh["letters"])))]
    elif combo == "letter_pattern":
        letter, forced_pattern = S_.LETTER_PATTERN[int(rng.integers(0, len(S_.LETTER_PATTERN)))]
    elif shift == "turn":
        ok = [l for l in S_.LETTERS if letters.SYMMETRY[l] == 1]
        letter = letter if letter in ok else ok[int(rng.integers(0, len(ok)))]
    letter = letter or S_.LETTERS[int(rng.integers(0, len(S_.LETTERS)))]
    height = (
        _u(rng, sh["height"])
        if shift == "size"
        else _u(rng, (S_.BINS["large"], S_.OBJECT["height"][1]))
        if combo == "large_dense"
        else _u(rng, S_.OBJECT["height"])
    )
    shape = letters.make(
        letter,
        height,
        letters.ASPECT[letter] * _u(rng, S_.OBJECT["aspect_jitter"]),
        letters.STROKE[letter] * height * _u(rng, S_.OBJECT["stroke_jitter"]),
        _u(rng, sh["thick"]) if shift == "thickness" else _u(rng, S_.OBJECT["thick"]),
    )
    density = (
        _logu(rng, sh["density"])
        if shift == "object_density"
        else _logu(rng, (S_.BINS["dense"], S_.OBJECT["density"][1]))
        if combo == "large_dense"
        else _logu(rng, S_.OBJECT["density"])
    )
    # ---- the frictions
    F = S_.FRICTION
    draw_f = lambda c, k: _logu(rng, F[c][k]) if c == "slippery" else _u(rng, F[c][k])
    if shift == "friction_between":
        fo, ft = _logu(rng, sh["object"]), _logu(rng, sh["table"])
        cls = "between"
    elif shift == "object_friction_high":
        fo, ft = _u(rng, sh["object"]), draw_f("grippy", "table")
        cls = "grippy"
    elif shift == "table_friction_high":
        fo, ft = draw_f("grippy", "object"), _u(rng, sh["table"])
        cls = "grippy"
    elif combo == "mixed_friction":
        a, b = ("slippery", "grippy") if rng.uniform() < 0.5 else ("grippy", "slippery")
        fo, ft = draw_f(a, "object"), draw_f(b, "table")
        cls = "mixed"
    else:
        fo, ft = draw_f(cls, "object"), draw_f(cls, "table")
    # ---- the area's pose, and the object's from the push asked for
    place = S_.PLACE_SLIPPERY if (fo + ft) / 2 < BRAKE_BELOW else S_.PLACE
    relay = shift in S_.RELAY_SHIFTS
    if relay:  # (the area on the second arm's side; the start is put on the first arm's below)
        sgn = 1.0 if sh["order"][1] == "right" else -1.0
        txy = np.array([sgn * _u(rng, (40.0, place["x"][1])), _u(rng, place["y"])])
        tyaw = float(rng.uniform(0.0, 360.0))
    else:
        txy = np.array([_u(rng, place["x"]), _u(rng, place["y"])])
        tyaw = float(rng.uniform(0.0, 360.0))
    dist = (
        _u(rng, sh["distance"])
        if shift == "far" or relay
        else _u(rng, (S_.BINS["long"], S_.PUSH["distance"][1]))
        if combo == "long_big_turn"
        else _u(rng, S_.PUSH["distance"])
    )
    turn = (
        _u(rng, sh["turn"])
        if shift == "turn"
        else _u(rng, (S_.BINS["big_turn"], S_.PUSH["turn"][1]))
        if combo == "long_big_turn"
        else _u(rng, S_.PUSH["turn"])
    )
    turn = min(turn, 180.0 / letters.SYMMETRY[letter]) * (1.0 if rng.uniform() < 0.5 else -1.0)
    ang = float(rng.uniform(0.0, 2 * math.pi))
    # (the push leads from the first arm's side to the second's: within 50 degrees of straight across)
    if relay:
        ang = (0.0 if sgn > 0 else math.pi) + float(rng.uniform(-0.87, 0.87))
    oxy = txy - dist * np.array([math.cos(ang), math.sin(ang)])
    oyaw = (
        tyaw
        - turn
        + (360.0 / letters.SYMMETRY[letter]) * int(rng.integers(0, letters.SYMMETRY[letter]))
    ) % 360.0
    # ---- the looks
    look = _look(
        rng,
        sh["colours"] if shift == "colour" else S_.LOOK["colours"],
        sh["patterns"] if shift == "pattern" else S_.LOOK["patterns"],
    )
    if combo == "letter_pattern":
        look["pattern"] = forced_pattern
    cname, crgb = _object_colour(rng, look)
    sc = dict(
        object=dict(
            shape=shape,
            density=round(density, 1),
            friction=round(fo, 5),
            xy_mm=[round(float(v), 1) for v in oxy],
            yaw_deg=round(oyaw, 2),
            colour=cname,
            rgb=crgb,
        ),
        target=dict(xy_mm=[round(float(v), 1) for v in txy], yaw_deg=round(tyaw, 2), look=look),
        table=dict(friction=round(ft, 5)),
        meta=dict(distribution=suite or "development", shift=shift, friction_class=cls),
    )
    return sc


def _shift_excuses(shift, w):
    """In a single-factor suite the shifted factor itself may land the scene in a pair that development withholds (a much
    larger letter that is dense, a much longer push with a big turn, ...): that is the shift, not a second one."""
    return (shift in ("size", "object_density") and set(w) <= {"large_dense"}) or (
        shift in ("far", "turn") + spec.RELAY_SHIFTS and set(w) <= {"long_big_turn"}
    )


def draw(rng, friction_class="grippy", suite=None, shift=None, letter=None, tries=4000):
    """One scene that meets every rule that needs no simulation. -> (scene, the rules broken by the draws that were thrown away)."""
    thrown = []
    for _ in range(tries):
        sc = _draw_once(rng, friction_class, suite, shift, letter)
        w = withheld(sc)
        if suite == "combinations":
            if w != [shift]:
                thrown.append(["not_the_pair"])
                continue
        elif w and not _shift_excuses(shift, w):
            thrown.append(["withheld_pair"])
            continue
        bad = check(sc)
        if bad:
            thrown.append(sorted({b[0] for b in bad}))
            continue
        sc["meta"]["factors"] = factors(sc)
        sc["meta"]["arms"] = reach_plan(sc)
        d, turn = push(sc)
        sc["meta"]["push"] = dict(distance_mm=round(d, 1), turn_deg=round(turn, 1))
        sc["meta"]["mass_kg"] = round(
            letters.mass_kg(sc["object"]["shape"], sc["object"]["density"]), 5
        )
        return sc, thrown
    raise RuntimeError(f"no valid scene in {tries} draws ({suite}, {shift}): {thrown[-3:]}")


# ------------------------------------------------------------------------------------------------ the layout file
def _qz(deg):
    a = math.radians(float(deg)) / 2
    return [math.cos(a), 0.0, 0.0, math.sin(a)]


def to_layout(sc):
    L = dict(
        Geometry=copy.deepcopy(base()["Geometry"]),
        Rigid={},
        Table=dict(friction=float(sc["table"]["friction"])),
        Object=None,
        Target=None,
    )
    if sc.get("object"):
        o = sc["object"]
        sh = o["shape"]
        L["Object"] = dict(
            label="object",
            shape=dict(sh),
            density=float(o["density"]),
            friction=float(o["friction"]),
            rgb=list(o["rgb"]),
            mass_kg=round(letters.mass_kg(sh, o["density"]), 6),
            area_mm2=round(letters.area_mm2(sh), 1),
            default_pos=[
                float(o["xy_mm"][0]) / 1000,
                float(o["xy_mm"][1]) / 1000,
                TABLE_Z + float(sh["thick"]) / 2000 + 0.0005,
            ],
            default_ori=_qz(o["yaw_deg"]),
        )
        g = sc["target"]
        L["Target"] = dict(
            shape=dict(sh),
            xy_mm=[float(v) for v in g["xy_mm"]],
            yaw_deg=float(g["yaw_deg"]),
            look=dict(g["look"]),
        )
    L["Benchmark"], L["GeneratorVersion"], L["Scene"] = BENCHMARK, GENERATOR_VERSION, sc
    return L


def scene_of(L):
    return L["Scene"]
