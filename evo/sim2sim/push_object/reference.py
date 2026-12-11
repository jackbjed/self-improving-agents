"""A scripted reference for push_object that pushes with the simulator's TRUE poses and this scene's true shape: the
harness's feasibility check (not a skill, never given to an agent). A scene it does not solve is "not solved by the
reference": that is a statement about this script.

The pad. A gripper, closed, is used as a pad: its fingers point down and TILT degrees towards the way it pushes (the
wrist stays behind the pad, on the arm's own side), its closing direction in that vertical plane. The leading finger's
outer face is then upright: it meets the object's SIDE face flat, from PAD_TIP mm above the table up, and pushes level
(no downward share, nothing on the object's top: the judge's pressing rule is not near).

Short pushes, each chosen by a simple model of how a pushed flat thing moves (a frictionless point contact on an object
whose friction with the table resists turning as rho resists sliding), re-read from the true pose after every push.
The arm that pushes is the one that can hold the pad that way there (the other is tried if it refuses). Where the mean
of the object's and the table's friction is below gentle_below (0.25), pushes are made at the robot's slow speed.

  mode "one"   one arm at a time, one pad.
  mode "two"   (a slippery scene) PUSH + STOP: before a push the OTHER arm sets its pad down as a stop where the object's
               leading point is to end up, facing the pusher; the object runs into it instead of on. Two different
               grippers on opposite sides: never a grip. Where the other arm cannot hold a pad that way (a push mostly
               away from or towards the robot) the push is made without a stop.
  mode "auto"  "two" where the mean friction is below scene_gen.BRAKE_BELOW (0.0, so never), "one" otherwise.

    envs/.maniskill/bin/python -I -m evo.sim2sim.push_object.reference SCENE.json [--video OUT.mp4] [--quiet]
        [--mode auto|one|two] [--time-limit S] [key=value ...]
        -> a line "REFERENCE {json}" """

import argparse
import json
import math
from pathlib import Path

import numpy as np

DOWN = (0, 0, -1)
TILT_DEG, PAD_OFF, PAD_HALF_WIDTH = (
    22.6,
    6.6,
    11.0,
)  # the closed fingers as a tilted pad, from their measured shape (mm)
P0 = dict(
    pad_z=15.0,
    up_z=16.0,
    tilt_cone=0.34,
    gentle_below=0.25,
    z_travel=75.0,
    z_travel_tilt=100.0,
    clear=14.0,
    step_max=45.0,
    step_fine=6.0,
    near_mm=18.0,
    near_deg=9.0,
    want=0.925,
    accept=0.905,
    retreat=10.0,
    max_pushes=70,
    stop_gap=1.0,
)


def pad_dirs(d):
    """A pad that pushes along the level direction d -> (approach_dir, closing_dir) of its gripper."""
    s, c = math.sin(math.radians(TILT_DEG)), math.cos(math.radians(TILT_DEG))
    return (s * d[0], s * d[1], -c), (c * d[0], c * d[1], s)


def hull_samples(shape, every=6.0):
    """Points on the letter's convex hull where there is material (the letter's own frame, mm), with the outward normal."""
    from scipy.spatial import ConvexHull

    from evo.sim2sim.push_object import letters

    P = letters.parts(shape)
    V = np.vstack(P)
    H = V[ConvexHull(V).vertices]
    inside = lambda q: any(
        np.all(
            (np.roll(Q, -1, 0) - Q)[:, 0] * (q - Q)[:, 1]
            - (np.roll(Q, -1, 0) - Q)[:, 1] * (q - Q)[:, 0]
            >= -1e-6
        )
        for Q in P
    )
    out = []
    for i in range(len(H)):
        a, b = H[i], H[(i + 1) % len(H)]
        e = b - a
        L = float(np.linalg.norm(e))
        if L < 1e-6:
            continue
        n = np.array([e[1], -e[0]]) / L
        for s in np.arange(every / 2, L, every):
            c = a + e * (s / L)
            if inside(c - 0.8 * n):
                out.append((c, n))
    return out


def rho_mm(shape):
    """The mean distance of the letter's surface from its centre of mass: how strongly friction resists turning, against sliding."""
    from evo.sim2sim.push_object import letters

    P = letters.parts(shape)
    V = np.vstack(P)
    x0, y0 = V.min(0)
    x1, y1 = V.max(0)
    xs, ys = np.meshgrid(np.arange(x0, x1, 1.0) + 0.5, np.arange(y0, y1, 1.0) + 0.5)
    m = letters._raster(P, x0, y0, xs.shape[1], xs.shape[0], 1.0).astype(bool)
    return float(np.hypot(xs[m], ys[m]).mean())


def solve(layout, video=None, verbose=True, time_limit_s=None, mode="auto", **over):
    import cv2

    from evo.sim2sim.api import TimeUp
    from evo.sim2sim.push_object import judge, letters, reachmap, scene_gen
    from evo.sim2sim.push_object.env import PushObject, robot_for

    P = dict(P0, **over)
    env = PushObject(layout, cameras=(), time_limit_s=time_limit_s)
    name = Path(str(layout)).stem if not isinstance(layout, dict) else "scene"
    frames = []
    r = robot_for(
        env,
        on_step=(lambda: frames.append(env.image("overview")) if env.steps % 2 == 0 else None)
        if video
        else None,
    )
    say = (
        (lambda *a: print(f"[{r.time_s():5.1f}s]", *a, flush=True))
        if verbose
        else (lambda *a: None)
    )
    sc = env.layout["Scene"]
    shape = env.shape
    g = env.layout["Target"]
    txy, tyaw = np.asarray(g["xy_mm"], float), float(g["yaw_deg"])
    slippery = scene_gen.mean_friction(sc) < scene_gen.BRAKE_BELOW
    mode = ("two" if slippery else "one") if mode == "auto" else mode
    gentle = (
        scene_gen.mean_friction(sc) < P["gentle_below"]
    )  # push at the robot's slow speed wherever the object would run on after a fast push
    samples = hull_samples(shape)
    rho = rho_mm(shape)
    notes, log = (
        [],
        dict(
            pushes=0, stops=0, stops_refused=0, no_stop=0, refused=0, best=0.0, t_first={}, why=[]
        ),
    )
    closed = set()
    left_s = lambda: env.step_limit * judge.ACTION_S - r.time_s()

    def state():
        s = env.object_state()
        s["cov"] = letters.coverage(s["parts"], env.area_parts)
        s["e_p"] = txy - s["xy_mm"]
        s["e_yaw"] = letters.turn_between(shape, s["yaw_deg"], tyaw)
        log["best"] = max(log["best"], s["cov"])
        for thr in (0.80, 0.85, 0.90, 0.95):
            if s["cov"] >= thr and thr not in log["t_first"]:
                log["t_first"][thr] = round(r.time_s(), 2)
        return s

    BASE = dict(left=np.array([-300.0, -450.0]), right=np.array([300.0, -450.0]))
    up_off = 1.9 + 0.417 * max(
        0.0, float(shape["thick"]) - (P["up_z"] - 12.6)
    )  # the upright pad's face from its TCP, at the object's top edge
    G = reachmap.grid()

    def kind_for(arm, xy, d, prefer="up"):
        """The pad an arm can hold at xy to push along d: "up" (fingers straight down) where the measured grid says so, "tilt"
        where its wrist then stays on the arm's own side (the push points away from the arm's base, within TILT_CONE), or
        None. A pusher prefers "up" (it reaches further round an object); a stop is always "tilt" (two upright grippers
        cannot stand close together: their arms meet above the object)."""
        u = np.asarray(xy, float) - BASE[arm]
        u = u / (np.linalg.norm(u) + 1e-9)
        tilt = float(u @ d) > P["tilt_cone"]
        j, i = (
            int(round((xy[0] - G["x0_mm"]) / G["cell_mm"])),
            int(round((xy[1] - G["y0_mm"]) / G["cell_mm"])),
        )
        up = 0 <= i < G["ny"] and 0 <= j < G["nx"] and bool(G["mask"][arm][i, j])
        if prefer == "tilt":
            return "tilt" if tilt else None
        return "up" if up else "tilt" if tilt else None

    OFF = dict(tilt=PAD_OFF, up=up_off)
    Z = dict(tilt=P["pad_z"], up=P["up_z"])
    ZT = dict(tilt=P["z_travel_tilt"], up=P["z_travel"])

    def go(arm, xyz, d, kind, slow=False):
        ap, cl = pad_dirs(d) if kind == "tilt" else (DOWN, (d[0], d[1], 0.0))
        res = r.move(arm, xyz, ap, cl, slow)
        if not res["moved"]:
            log["refused"] += 1
            log["why"].append(res["why"][:70])
        elif not res["done"]:
            log["why"].append("short: " + res["why"][:60])
        return res

    at = {}  # where each arm's pad is: (its FACE's xy, d, kind) while it is down

    def pad_to(arm, face, d, kind, slow=False):
        """The arm's pad down with its face at `face`, facing along d. Up, over, down, unless it is there already or only slides a little."""
        face, d = np.asarray(face, float), np.asarray(d, float)
        xy = face - d * OFF[kind]
        if arm not in closed:
            r.set_gripper(arm, 0)
            closed.add(arm)
        clear_way = lambda: all(
            min(reachmap._dist(q, Q) for Q in env.object_state()["parts"]) > OFF[kind] + 4.0
            for q in [
                at[arm][0]
                - at[arm][1] * OFF[kind]
                + (xy - (at[arm][0] - at[arm][1] * OFF[kind])) * u
                for u in np.linspace(0.0, 1.0, 7)[:-1]
            ]
        )
        if (
            arm in at
            and at[arm][2] == kind
            and float(np.linalg.norm(at[arm][0] - face)) < 60.0
            and float(at[arm][1] @ d) > 0.97
            and float((face - at[arm][0]) @ d) > -1.0
            and (slow or float((face - at[arm][0]) @ d) > 2.0 or clear_way())
        ):  # (down at pad height only for a push, or along a way that stays clear of the object)
            res = go(arm, (xy[0], xy[1], Z[kind]), d, kind, slow)
        else:
            if arm in at:
                lift(arm)
            res = go(arm, (xy[0], xy[1], ZT[kind]), d, kind)
            if (
                res["moved"] and res["done"]
            ):  # down: fast to a hand's breadth over the object, then slowly, stopping at a touch
                res = go(arm, (xy[0], xy[1], Z[kind] + float(shape["thick"]) + 10.0), d, kind)
                if res["moved"]:
                    res = go(arm, (xy[0], xy[1], Z[kind]), d, kind, True)
                    if (
                        res["why"] == "contact"
                    ):  # (it came down ON something: never push from there)
                        at[arm] = (face, d, kind)
                        lift(arm)
                        return dict(res, done=False)
        if res["moved"]:
            at[arm] = (face, d, kind)
            tcp = np.asarray(
                r.state(arm)["tcp_mm"],
                float,
                # (a move that stopped a little short of its place is good enough; one that was held up,
            )
            res = dict(
                res,
                done=bool(
                    res["done"]
                    or (
                        float(np.linalg.norm(tcp[:2] - xy)) < 12.0
                        and abs(float(tcp[2]) - Z[kind]) < 3.0
                    )
                ),
            )  # above all on its way DOWN, is not)
        return res

    def lift(arm):
        if arm in at:
            face, d, kind = at.pop(arm)
            p = face - d * (OFF[kind] + 4.0)
            go(arm, (p[0], p[1], ZT[kind]), d, kind)

    def finish():
        if slippery:
            r.wait(0.6)
        for arm in list(at):
            face, d, kind = at[arm]
            p = face - d * (OFF[kind] + P["retreat"])
            go(arm, (p[0], p[1], Z[kind]), d, kind, True)  # (back off the object before rising)
            at[arm] = (face - d * P["retreat"], d, kind)
            lift(arm)
        for arm in ("left", "right"):
            r.home(arm)
        for arm in ("left", "right"):
            r.set_gripper(arm, 88)

    def candidates(s, step_max, need_stop):
        R = letters.rot2(s["yaw_deg"])
        e_th = math.radians(s["e_yaw"])
        out = []
        for i, (c, n) in enumerate(samples):
            d = -n
            cr = float(c[0] * d[1] - c[1] * d[0])
            v = d / (1 + cr * cr / rho**2)
            w = cr / (rho**2 + cr * cr)  # per mm of push: mm, rad
            vw = R @ v
            dw = R @ d
            if (
                need_stop
                and kind_for("right" if dw[0] >= 0 else "left", s["xy_mm"] + R @ c, -dw, "tilt")
                != "tilt"
            ):
                continue  # (when near: only pushes the other arm can stop)
            delta = min(
                float((s["e_p"] @ vw + rho**2 * e_th * w) / (vw @ vw + rho**2 * w * w)), step_max
            )
            if delta < 0.8:
                continue
            J = float(np.sum((s["e_p"] - delta * vw) ** 2) + (rho * (e_th - delta * w)) ** 2)
            out.append((J, i, s["xy_mm"] + R @ c, dw, delta))
        return sorted(out, key=lambda x: x[0])

    bias = [0.0]
    bad = {}  # contact points no arm could get to lately: {sample index: until push number}

    def solve_loop(two):
        stuck = 0
        last = [None]
        for k in range(int(P["max_pushes"])):
            s = state()
            if s["cov"] >= P["want"]:
                return True
            if (
                s["cov"] >= P["accept"]
                # (enough, if it LIES there: pushing on for the last 2 % loses it more often than it gains)
            ):
                r.wait(0.4)
                s = state()
                if s["cov"] >= P["accept"]:
                    return True
            if left_s() < 9.0:
                notes.append("out of time for another push")
                return False
            near = (
                float(np.linalg.norm(s["e_p"])) < P["near_mm"] and abs(s["e_yaw"]) < P["near_deg"]
            )
            cands = candidates(
                s, P["step_fine"] if near else P["step_max"], need_stop=two and near
            ) or candidates(s, P["step_fine"] if near else P["step_max"], False)
            done = False
            for J, i, cw, dw, delta in [c for c in cands if bad.get(c[1], -1) < k][:8]:
                pre = cw - dw * P["clear"]
                order = sorted(
                    ("left", "right"),
                    key=lambda a_: (a_ != last[0], float(np.linalg.norm(pre - BASE[a_]))),
                )  # the arm that pushed last, if it can
                arm = kind = None
                for a_ in order:
                    kd = kind_for(a_, pre, dw)
                    if kd is None:
                        continue
                    o_ = "right" if a_ == "left" else "left"
                    if o_ in at:
                        lift(
                            o_
                            # (a pad left down would be pushed into: the stop is set anew for every push)
                        )
                    res = pad_to(a_, pre, dw, kd)
                    if (
                        res["moved"] and res["done"]
                        # (a pad that was held up on its way down is ON something: never push from there)
                    ):
                        arm, kind = a_, kd
                        last[0] = a_
                        break
                    if a_ in at:
                        lift(a_)
                if arm is None:
                    bad[i] = k + 4
                    continue
                other = "right" if arm == "left" else "left"
                if two:  # the stop: where the object's leading point is to end up
                    E = letters.edge_points(s["parts"])
                    lat = np.array([-dw[1], dw[0]])
                    band = E[
                        np.abs((E - cw) @ lat) <= PAD_HALF_WIDTH + 9.0
                    ]  # what of the object lies in front of the stop's pad, on the pusher's line
                    far = float((band @ dw).max()) if len(band) else float((E @ dw).max())
                    face = cw + dw * (far - float(cw @ dw) + delta + P["stop_gap"])
                    if kind_for(other, face, -dw, "tilt") == "tilt":
                        rs = pad_to(other, face, -dw, "tilt")
                        if rs["moved"] and rs["done"]:
                            log["stops"] += 1
                        else:
                            log["stops_refused"] += 1
                            if other in at:
                                lift(other)
                    else:
                        log["no_stop"] += 1
                pad_to(arm, cw + dw * (delta - bias[0]), dw, kind, slow=gentle)
                log["pushes"] += 1
                if gentle:
                    r.wait(0.25)
                s2 = (
                    env.object_state()
                )  # how far the touched point really went: the pad's face is where that says
                moved = float(
                    (
                        (
                            s2["xy_mm"]
                            + letters.rot2(s2["yaw_deg"])
                            @ (letters.rot2(s["yaw_deg"]).T @ (cw - s["xy_mm"]))
                        )
                        - cw
                    )
                    @ dw
                )
                if not gentle and moved > 0.3:
                    bias[0] = float(np.clip(bias[0] + 0.5 * (moved - delta), -6.0, 6.0))
                if verbose and k % 4 == 0:
                    say(
                        f"push {k} {arm} by {delta:.0f} along {np.round(dw, 2)}: cover {s['cov']:.2f} off {np.linalg.norm(s['e_p']):.0f} mm, {s['e_yaw']:.0f} deg"
                    )
                done = True
                break
            if not done:
                stuck += 1
                if stuck >= 3:
                    notes.append("no push that an arm can make")
                    return False
            else:
                stuck = 0
        return state()["cov"] >= P["accept"]

    try:
        solve_loop(two=(mode == "two"))
        finish()
        r.wait(0.5)
    except TimeUp as e:
        notes.append(f"time: {e}")
    acted = env.steps
    info = env.finish()
    res = dict(
        scene=name,
        solved=bool(info["success"]),
        mode=mode,
        robot_s=round(acted * 0.04, 2),
        time_limit_s=round(env.step_limit * 0.04, 1),
        coverage=info["measured"]["coverage"],
        best_coverage=round(log["best"], 4),
        first_reached_s=log["t_first"],
        pushes=log["pushes"],
        stops=log["stops"],
        stops_refused=log["stops_refused"],
        pushes_without_a_stop=log["no_stop"],
        refused=log["refused"],
        never_gripped=info["never_gripped"],
        never_lifted=info["never_lifted"],
        never_pressed=info["never_pressed"],
        contact=info["robot_contact"]["actions"],
        metrics=info["contact_metrics"],
        friction_class=sc["meta"].get("friction_class"),
        plan=(sc["meta"].get("arms") or {}).get("plan"),
        notes=notes[:6],
        why=log["why"][-6:],
        conditions={
            k: info[k]
            for k in ("area_covered", "object_flat", "object_still", "released", "arms_home")
        },
    )
    if video and frames:
        w = cv2.VideoWriter(
            str(video),
            cv2.VideoWriter_fourcc(*"mp4v"),
            12.5,
            (frames[0].shape[1], frames[0].shape[0]),
        )
        for f in frames:
            w.write(f[..., ::-1])
        w.release()
    env.close()
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="The scripted reference on one push_object scene (true poses, not a skill: the harness's "
        "solvability check, never given to an agent). Prints REFERENCE {...}."
    )
    ap.add_argument("scene", metavar="SCENE.json")
    ap.add_argument(
        "params",
        nargs="*",
        metavar="KEY=VALUE",
        help="overrides of the reference's numeric settings",
    )
    ap.add_argument("--video", metavar="OUT.mp4")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--mode", default="auto", help="auto, one or two (arms)")
    ap.add_argument("--time-limit", type=float, metavar="S")
    a = ap.parse_intermixed_args(argv)
    kv = {k: float(v) for k, v in (x.split("=", 1) for x in a.params)}
    res = solve(
        a.scene,
        video=a.video,
        verbose=not a.quiet,
        time_limit_s=a.time_limit,
        mode=a.mode,
        **kv,
    )
    print("REFERENCE " + json.dumps(res))


if __name__ == "__main__":
    main()
