# A stand-in practice world for the harness's own tests (not an agent's, never given to one): the letters A, O, U and C
# as loose flat objects of their real outlines (slanted strokes, curves, holes), each with a marked area of the same
# outline on the table, written ONLY with the calls the practice-world document names (<geom type="outline">,
# <geom type="mark">). success(): how much of each mark its object covers, counted on a grid from the bodies' poses.
import math

import cv2
import numpy as np

TH = 0.025


def arc(cx, cy, rx, ry, a0, a1, n):
    return [(cx + rx * math.cos(math.radians(a0 + (a1 - a0) * k / n)), cy + ry * math.sin(math.radians(a0 + (a1 - a0) * k / n))) for k in range(n + 1)]


def outlines():
    """-> {letter: (outline, [holes])} in metres, about each letter's middle."""
    A = ([(-0.055, -0.06), (-0.030, -0.06), (-0.020, -0.03), (0.020, -0.03), (0.030, -0.06), (0.055, -0.06), (0.012, 0.06), (-0.012, 0.06)],
         [[(-0.012, -0.008), (0.012, -0.008), (0.0, 0.028)]])
    O = (arc(0, 0, 0.048, 0.060, 0, 360, 28)[:-1], [arc(0, 0, 0.024, 0.036, 0, 360, 20)[:-1]])
    U = ([(-0.048, 0.06), (-0.048, -0.012)] + arc(0, -0.012, 0.048, 0.048, 180, 360, 12)[1:-1] + [(0.048, -0.012), (0.048, 0.06), (0.022, 0.06), (0.022, -0.012)]
         + arc(0, -0.012, 0.022, 0.022, 360, 180, 8)[1:-1] + [(-0.022, -0.012), (-0.022, 0.06)], [])
    C = (arc(0, 0, 0.050, 0.060, 45, 315, 18) + arc(0, 0, 0.026, 0.036, 315, 45, 14), [])
    return dict(A=A, O=O, U=U, C=C)


def fmt(ring):
    return " ".join("%.5f %.5f" % p for p in ring)


PLACES = dict(O=(0.0, -0.285), A=(-0.19, -0.19), U=(0.19, -0.19), C=(0.0, -0.03))


def scene(scene, rng):
    parts = []
    for i, (k, (outer, holes)) in enumerate(outlines().items()):
        x, y = PLACES[k]; yaw = 0.0 if k == "O" else float(rng.uniform(-0.5, 0.5))
        q = "%.5f 0 0 %.5f" % (math.cos(yaw / 2), math.sin(yaw / 2))
        hs = (' holes="%s"' % "; ".join(fmt(h) for h in holes)) if holes else ""
        ax, ay = (x, y + 0.085) if k == "O" else (x + 0.01, y + 0.02)               # the O's mark lies straight ahead of it; the others' nearly under them
        parts.append('<body name="w_mark_%s" pos="%.4f %.4f 0" quat="%s"><geom type="mark" outline="%s"%s rgba="%s 1" pattern="%s" rgba2="1 1 1 1" period="0.014" angle="30"/></body>'
                     % (k, ax, ay, q, fmt(outer), hs, ["0.1 0.6 0.2", "0.8 0.1 0.1", "0.1 0.3 0.8", "0.9 0.8 0.1"][i], ["stripes", "checks", "dots", "stripes"][i]))
        parts.append('<body name="w_%s" pos="%.4f %.4f 0.0006" quat="%s"><freejoint/><geom type="outline" outline="%s"%s thick="%.3f" rgba="0.35 0.35 0.4 1" density="700" friction="0.5 0.005 0.0001"/></body>'
                     % (k, x, y, q, fmt(outer), hs, TH))
    scene["mjcf"] = "<mujoco><worldbody>" + "".join(parts) + "</worldbody></mujoco>"
    scene["table"] = {"color": [0.62, 0.50, 0.38], "friction": 0.5}
    return scene


def cover(k, obj_pos, obj_rot, mark_pos, mark_rot):
    """The share of the mark's outline (minus its holes) that the object's outline (minus its holes) covers: both drawn on a 0.5 mm grid."""
    outer, holes = outlines()[k]
    def draw(pos, rot):
        img = np.zeros((600, 600), np.uint8); R = np.array(rot)[:2, :2]
        px = lambda ring: np.round((np.array(ring) * 1000.0 @ R.T + np.array(pos[:2]) - np.array(mark_pos[:2])) / 0.5 + 300).astype(np.int32)
        cv2.fillPoly(img, [px(outer)], 1)
        for h in holes:
            cv2.fillPoly(img, [px(h)], 0)
        return img
    m, o = draw(mark_pos, mark_rot), draw(obj_pos, obj_rot)
    return float((m & o).sum()) / float(m.sum())


def success(state):
    c = {k: round(cover(k, state.pos("w_" + k), state.rot("w_" + k), state.pos("w_mark_" + k), state.rot("w_mark_" + k)), 3) for k in outlines()}
    arms = [state.arm(s) for s in ("left", "right")]
    ok = c["O"] >= 0.9 and state.speed("w_O") < 10.0 and not state.touching("w_O")["robot"] and all(a["from_start_mm"] < 150 and a["opening_mm"] > 70 for a in arms)
    return {"ok": bool(ok), "cover": c}
