"""Practice world: push a flat letter-shaped object onto a flat mark of the same letter.

Every seed: one loose flat letter (random letter, size, stroke, thickness, colour, mass, friction, pose) and one
fixed visual-only mark of the same letter and size (random pose, colour, pattern: solid / stripes / checks / dots /
outlined), on a tabletop with a fixed wood-like grain (visual films).  The object body's name carries the letter's
parameters so that success() can rebuild the outline, plus its mass and friction (for whoever reads the logs):
    w_obj_<letter>_<H*10>_<W*10>_<stroke*10>_<thick*10>_m<grams>_f<friction*1000>      (lengths in tenths of mm)
and the mark body is "w_mark".  Both letter frames have their origin at the centre of the letter's bounding box,
the bottom face of the object at body z = 0.
The object is built of many small convex flat cells (one "outline" geom each, <= 22 mm), not of one outline:
see build_object().
"""
import math
import numpy as np

# ---------------------------------------------------------------------------------------------------------------
# test switches (all False / 0 for the practice world)
CALIB = False      # rebuild (approximately) the one target look we were given (a T object and a T mark)
GALLERY = 0        # 1: 8 letters built of cells, light and heavy, on a very slippery table (a physics check);
                   # 2: this seed's scene plus 3 copies of its object far away; 3: a grid of 12 light Ts at rest
ON_MARK = False    # start the object exactly on its mark (a check of success()'s coverage and frames)
OFFSET_TEST = False  # start the object at the mark's pose shifted by +-170 mm in y (perception bias test)

LETTERS = ["T", "L", "E", "F", "H", "U", "Z", "N", "C", "O", "P", "A", "Y", "X"]
LETTER_W = {"T": 4.0, "L": 1.5, "E": 1.0, "F": 1.0, "H": 1.0, "U": 1.0, "Z": 1.0, "N": 1.0, "C": 1.0,
            "O": 0.6, "P": 1.0, "A": 1.0, "Y": 1.0, "X": 0.6}
# width / height ranges
ASPECT = {"T": (0.85, 1.0), "L": (0.62, 0.78), "E": (0.62, 0.78), "F": (0.6, 0.75), "H": (0.78, 0.95),
          "U": (0.78, 0.92), "Z": (0.72, 0.9), "N": (0.78, 0.92), "C": (0.85, 0.89), "O": (0.7, 0.82),
          "P": (0.68, 0.78), "A": (0.95, 1.05), "Y": (0.85, 1.0), "X": (0.8, 0.95)}
# stroke / height ranges
STROKE = {"E": (0.18, 0.23), "F": (0.19, 0.25)}
STROKE_DEFAULT = (0.2, 0.27)

TABLE_RGB = [0.46, 0.225, 0.105]   # mean colour of the target's wooden top; darker than it looks there because
                                   # this renderer lights things more brightly than the target's
BASES = [(-300.0, -450.0), (300.0, -450.0)]
FLOOR_TOP = 0.0005                 # m: top of the invisible friction slab the things rest on (see floor_xml)
MARK_Z = 0.0009                    # m: the letter's mark lies above the slab and the grain films (no z-fighting)
CELL_MM = 22.0                     # the object's collision cells are at most this big


# ------------------------------------------------------------------------------------------------- geometry
def arc(cx, cy, r, a0, a1, n):
    pts = []
    for i in range(n + 1):
        a = math.radians(a0 + (a1 - a0) * i / n)
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def clean(pts):
    out = []
    for p in pts:
        p = (float(p[0]), float(p[1]))
        if out and abs(out[-1][0] - p[0]) < 1e-6 and abs(out[-1][1] - p[1]) < 1e-6:
            continue
        out.append(p)
    while len(out) > 2 and abs(out[0][0] - out[-1][0]) < 1e-6 and abs(out[0][1] - out[-1][1]) < 1e-6:
        out.pop()
    return out


def signed_area(pts):
    a = 0.0
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        a += x0 * y1 - x1 * y0
    return 0.5 * a


def ccw(pts):
    pts = clean(pts)
    if signed_area(pts) < 0:
        pts = pts[::-1]
    return pts


def solve_bisect(f, lo, hi, it=60):
    flo = f(lo)
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return 0.5 * (lo + hi)


def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def ring_quads(cx, cy, ri, ro, a0, a1, n, sx=1.0, sy=1.0, hx=None, hy=None):
    """quads between an inner and an outer arc (circles; or an ellipse of half-axes ro*sx, ro*sy outside and
    hx, hy inside)."""
    qs = []
    if hx is None:
        hx, hy = ri * sx, ri * sy
    for i in range(n):
        t0 = math.radians(a0 + (a1 - a0) * i / n)
        t1 = math.radians(a0 + (a1 - a0) * (i + 1) / n)
        qs.append([(cx + ro * sx * math.cos(t0), cy + ro * sy * math.sin(t0)),
                   (cx + ro * sx * math.cos(t1), cy + ro * sy * math.sin(t1)),
                   (cx + hx * math.cos(t1), cy + hy * math.sin(t1)),
                   (cx + hx * math.cos(t0), cy + hy * math.sin(t0))])
    return qs


def mirror_x(poly, W):
    return [(W - x, y) for x, y in poly]


def letter_geometry(letter, H, W, s):
    """outer polygon, holes (lists of (x, y) mm, CCW) and convex pieces whose union is the letter (they may
    overlap: the X's two bars), all with the origin at the centre of the letter's bounding box."""
    holes = []
    if letter == "T":
        c = W / 2
        outer = [(c - s / 2, 0), (c + s / 2, 0), (c + s / 2, H - s), (W, H - s), (W, H), (0, H), (0, H - s),
                 (c - s / 2, H - s)]
        pieces = [rect(0, H - s, W, H), rect(c - s / 2, 0, c + s / 2, H - s)]
    elif letter == "L":
        outer = [(0, 0), (W, 0), (W, s), (s, s), (s, H), (0, H)]
        pieces = [rect(0, 0, s, H), rect(s, 0, W, s)]
    elif letter == "E":
        m = 0.82 * W
        y0 = (H - s) / 2
        outer = [(0, 0), (W, 0), (W, s), (s, s), (s, y0), (m, y0), (m, y0 + s), (s, y0 + s), (s, H - s),
                 (W, H - s), (W, H), (0, H)]
        pieces = [rect(0, 0, s, H), rect(s, 0, W, s), rect(s, y0, m, y0 + s), rect(s, H - s, W, H)]
    elif letter == "F":
        m = 0.8 * W
        y0 = (H - s) / 2 - 0.04 * H
        outer = [(0, 0), (s, 0), (s, y0), (m, y0), (m, y0 + s), (s, y0 + s), (s, H - s), (W, H - s), (W, H),
                 (0, H)]
        pieces = [rect(0, 0, s, H), rect(s, y0, m, y0 + s), rect(s, H - s, W, H)]
    elif letter == "H":
        y0 = (H - s) / 2
        outer = [(0, 0), (s, 0), (s, y0), (W - s, y0), (W - s, 0), (W, 0), (W, H), (W - s, H), (W - s, y0 + s),
                 (s, y0 + s), (s, H), (0, H)]
        pieces = [rect(0, 0, s, H), rect(W - s, 0, W, H), rect(s, y0, W - s, y0 + s)]
    elif letter == "U":
        R = W / 2
        r = R - s
        outer = [(0, H)] + arc(R, R, R, 180, 360, 18) + [(W, H), (W - s, H)] + arc(R, R, r, 360, 180, 18) + [(s, H)]
        pieces = [rect(0, R, s, H), rect(W - s, R, W, H)] + ring_quads(R, R, r, R, 180, 360, 18)
    elif letter == "Z":
        d = s
        for _ in range(30):
            th = math.atan2(H - 2 * s, W - d)
            d = s / math.sin(th)
        outer = [(0, 0), (W, 0), (W, s), (d, s), (W, H - s), (W, H), (0, H), (0, H - s), (W - d, H - s), (0, s)]
        pieces = [rect(0, 0, W, s), rect(0, H - s, W, H), [(0, s), (d, s), (W, H - s), (W - d, H - s)]]
    elif letter == "N":
        g = W - 2 * s
        v = solve_bisect(lambda v: v * math.cos(math.atan2(H - v, g)) - s, s * 0.5, H - 1.0)
        yA = H - v
        outer = [(0, 0), (s, 0), (s, yA), (W - s, 0), (W, 0), (W, H), (W - s, H), (W - s, H - yA), (s, H), (0, H)]
        pieces = [rect(0, 0, s, H), rect(W - s, 0, W, H), [(s, yA), (W - s, 0), (W - s, H - yA), (s, H)]]
    elif letter == "C":
        R = H / 2
        r = R - s
        g = 42.0
        outer = arc(R, R, R, g, 360 - g, 28) + arc(R, R, r, 360 - g, g, 28)
        pieces = ring_quads(R, R, r, R, g, 360 - g, 28)
    elif letter == "O":
        a, b = W / 2, H / 2
        ha, hb = a - s, b - 0.85 * s
        n = 32
        outer = [(a + a * math.cos(2 * math.pi * i / n), b + b * math.sin(2 * math.pi * i / n)) for i in range(n)]
        holes = [[(a + ha * math.cos(2 * math.pi * i / n), b + hb * math.sin(2 * math.pi * i / n))
                  for i in range(n)]]
        pieces = ring_quads(a, b, None, 1.0, 0, 360, n, sx=a, sy=b, hx=ha, hy=hb)
    elif letter == "P":
        yb = 0.36 * H
        rb = (H - yb) / 2
        s2 = 0.8 * s
        rh = rb - s2
        outer = [(0, 0), (s, 0), (s, yb), (W - rb, yb)] + arc(W - rb, yb + rb, rb, -90, 90, 14) + [(0, H)]
        holes = [[(s, yb + s2), (W - rb, yb + s2)] + arc(W - rb, yb + rb, rh, -90, 90, 14) + [(s, H - s2)]]
        pieces = [rect(0, 0, s, H), rect(s, yb, W - rb, yb + s2), rect(s, H - s2, W - rb, H)] + \
            ring_quads(W - rb, yb + rb, rh, rb, -90, 90, 14)
    elif letter == "A":
        tA = 0.22 * W
        k = (W / 2 - tA / 2) / H
        a = s / math.cos(math.atan(k))
        yc0 = 0.18 * H
        yc1 = yc0 + 0.75 * s
        yi = (W / 2 - a) / k
        outer = [(0, 0), (a, 0), (a + k * yc0, yc0), (W - a - k * yc0, yc0), (W - a, 0), (W, 0),
                 (W / 2 + tA / 2, H), (W / 2 - tA / 2, H)]
        leg = [(0, 0), (a, 0), (W / 2, yi), (k * yi, yi)]
        apex = [(k * yi, yi), (W / 2, yi), (W / 2, H), (W / 2 - tA / 2, H)]
        pieces = [leg, apex, mirror_x(leg, W), mirror_x(apex, W)]
        top = min(yc1, yi)
        pieces.append([(a + k * yc0, yc0), (W - a - k * yc0, yc0), (W - a - k * top, top), (a + k * top, top)])
        if yi > yc1 + 8.0:
            holes = [[(a + k * yc1, yc1), (W - a - k * yc1, yc1), (W / 2, yi)]]
        elif yi > yc1:
            pieces.append([(a + k * yc1, yc1), (W - a - k * yc1, yc1), (W / 2, yi)])
    elif letter == "Y":
        c = W / 2
        yj = 0.45 * H
        L = math.hypot(c - s / 2, H - yj)
        ah = s * L / (H - yj)
        t = (c - ah) / (c - s / 2)
        ycr = H - t * (H - yj)
        outer = [(c - s / 2, 0), (c + s / 2, 0), (c + s / 2, yj), (W, H), (W - ah, H), (c, ycr), (ah, H), (0, H),
                 (c - s / 2, yj)]
        arm = [(c - s / 2, yj), (c, ycr), (ah, H), (0, H)]
        tri = [(c - s / 2, yj), (c, yj), (c, ycr)]
        pieces = [rect(c - s / 2, 0, c + s / 2, yj), arm, tri, mirror_x(arm, W), mirror_x(tri, W)]
    elif letter == "X":
        ah = s
        for _ in range(30):
            ah = s * math.hypot(W - ah, H) / H
        c = W / 2
        dv0 = (c - ah) * H / (W - ah)
        outer = [(0, 0), (ah, 0), (c, dv0), (W - ah, 0), (W, 0), ((W + ah) / 2, H / 2), (W, H), (W - ah, H),
                 (c, H - dv0), (ah, H), (0, H), ((W - ah) / 2, H / 2)]
        pieces = [[(0, 0), (ah, 0), (W, H), (W - ah, H)], [(W - ah, 0), (W, 0), (ah, H), (0, H)]]
    else:
        raise ValueError(letter)
    outer = ccw(outer)
    holes = [ccw(h) for h in holes]
    pieces = [ccw(p) for p in pieces]
    xs = [p[0] for p in outer]
    ys = [p[1] for p in outer]
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))
    outer = [(x - cx, y - cy) for x, y in outer]
    holes = [[(x - cx, y - cy) for x, y in h] for h in holes]
    pieces = [[(x - cx, y - cy) for x, y in p] for p in pieces]
    return outer, holes, pieces


def letter_shape(letter, H, W, s):
    """outer polygon and holes (lists of (x, y) mm), origin at the bounding box's centre, all CCW."""
    outer, holes, _ = letter_geometry(letter, H, W, s)
    return outer, holes


def bilinear(P0, P1, P2, P3, u, v):
    q = (1 - v) * ((1 - u) * P0 + u * P1) + v * ((1 - u) * P3 + u * P2)
    return (float(q[0]), float(q[1]))


def cells(pieces, step=CELL_MM):
    """every 4-corner piece cut into a grid of smaller convex quads (edges <= step mm); triangles kept whole."""
    out = []
    for p in pieces:
        if len(p) != 4:
            out.append(p)
            continue
        P0, P1, P2, P3 = [np.asarray(q, float) for q in p]
        nu = max(1, int(math.ceil(max(np.linalg.norm(P1 - P0), np.linalg.norm(P2 - P3)) / step)))
        nv = max(1, int(math.ceil(max(np.linalg.norm(P3 - P0), np.linalg.norm(P2 - P1)) / step)))
        for i in range(nu):
            for j in range(nv):
                u0, u1, v0, v1 = i / nu, (i + 1) / nu, j / nv, (j + 1) / nv
                out.append([bilinear(P0, P1, P2, P3, u0, v0), bilinear(P0, P1, P2, P3, u1, v0),
                            bilinear(P0, P1, P2, P3, u1, v1), bilinear(P0, P1, P2, P3, u0, v1)])
    return out


def offset_poly(pts, d):
    """miter offset of a CCW polygon: d > 0 moves the boundary inwards, d < 0 outwards."""
    P = np.asarray(pts, float)
    n = len(P)
    out = []
    for i in range(n):
        p0, p1, p2 = P[i - 1], P[i], P[(i + 1) % n]
        t1 = p1 - p0
        t1 = t1 / np.linalg.norm(t1)
        t2 = p2 - p1
        t2 = t2 / np.linalg.norm(t2)
        n1 = np.array([-t1[1], t1[0]])
        n2 = np.array([-t2[1], t2[0]])
        den = max(1.0 + float(n1 @ n2), 0.25)
        q = p1 + d * (n1 + n2) / den
        out.append((float(q[0]), float(q[1])))
    return out


def inside_poly(poly, px, py):
    x = np.array([p[0] for p in poly], float)
    y = np.array([p[1] for p in poly], float)
    x2 = np.roll(x, -1)
    y2 = np.roll(y, -1)
    res = np.zeros(px.shape, bool)
    for i in range(len(x)):
        cond = (y[i] > py) != (y2[i] > py)
        dy = y2[i] - y[i]
        if dy == 0:
            continue
        xint = x[i] + (py - y[i]) * (x2[i] - x[i]) / dy
        res ^= cond & (px < xint)
    return res


def inside_shape(outer, holes, px, py):
    r = inside_poly(outer, px, py)
    for h in holes:
        r &= ~inside_poly(h, px, py)
    return r


def shape_samples(outer, holes, step=2.5):
    xs = [p[0] for p in outer]
    ys = [p[1] for p in outer]
    gx, gy = np.meshgrid(np.arange(min(xs) + step / 2, max(xs), step), np.arange(min(ys) + step / 2, max(ys), step))
    gx = gx.ravel()
    gy = gy.ravel()
    m = inside_shape(outer, holes, gx, gy)
    return gx[m], gy[m]


def rot2(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def coverage(outer, holes, mark_xy, mark_yaw, obj_xy, obj_yaw):
    """fraction of the mark's area (seen from above) covered by the object."""
    sx, sy = shape_samples(outer, holes)
    P = np.vstack([sx, sy])
    Wp = rot2(mark_yaw) @ P + np.asarray(mark_xy, float).reshape(2, 1)
    Q = rot2(obj_yaw).T @ (Wp - np.asarray(obj_xy, float).reshape(2, 1))
    m = inside_shape(outer, holes, Q[0], Q[1])
    return float(np.mean(m)) if len(m) else 0.0


# ------------------------------------------------------------------------------------------------- colours, XML
def hsv(h, s, v):
    h = (h % 360.0) / 60.0
    i = int(math.floor(h)) % 6
    f = h - math.floor(h)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    return [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][i]


def cdist(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def rand_colour(rng):
    r = rng.random()
    if r < 0.12:      # whitish / greyish / dark
        g = float(rng.choice([rng.uniform(0.8, 0.95), rng.uniform(0.1, 0.25), rng.uniform(0.45, 0.6)]))
        return (g, g, g * rng.uniform(0.95, 1.0))
    return hsv(rng.uniform(0, 360), rng.uniform(0.4, 1.0), rng.uniform(0.5, 0.95))


def rgba(c, a=1.0):
    return "%.3f %.3f %.3f %.3f" % (c[0], c[1], c[2], a)


def fmt_pts(pts, jitter=True):
    """mm -> the XML's metres.  With jitter every vertex is moved by a deterministic ~0.03 mm so that no vertex lies
    exactly on the line of another edge: the harness's triangulation (ear clipping) goes wrong on such exact
    collinearities (an H outline made of exact rectangles got a triangle across its notch).  Convex cells need
    no jitter."""
    out = []
    for i, (x, y) in enumerate(pts):
        if jitter:
            a = 2.39996 * (i + 1)
            r = 0.03 + 0.01 * ((i * 7) % 3)
            x, y = x + r * math.cos(a), y + r * math.sin(a)
        out.append("%.6f %.6f" % (x / 1000.0, y / 1000.0))
    return " ".join(out)


def fmt_holes(holes):
    """holes for the XML: clockwise (the opposite turn of the outline), separated by ';'."""
    return "; ".join(fmt_pts(list(h)[::-1] if signed_area(h) > 0 else h) for h in holes)


def quat_yaw(yaw):
    return "%.6f 0 0 %.6f" % (math.cos(yaw / 2), math.sin(yaw / 2))


def obj_name(letter, H, W, s, th, mass, mu):
    return "w_obj_%s_%d_%d_%d_%d_m%d_f%d" % (letter, int(round(H * 10)), int(round(W * 10)), int(round(s * 10)),
                                             int(round(th * 10)), int(round(mass * 1000)), int(round(mu * 1000)))


def build_object(name, letter, H, W, s, th, xy, yaw, colour, mass, mu):
    """the loose letter: a body with a free joint and one flat convex cell ("outline" geom) per <= 22 mm piece of
    the letter.  Why cells and not one outline: one outline is cut into few, long triangles, each touching the
    table at one point, and a heavy L on a slippery table then crept by itself (~1.5 mm/s); an outline with extra
    vertices along its edges gives sliver triangles, and a light T then shook in place (9.8 mm/s)."""
    _, _, pieces = letter_geometry(letter, H, W, s)
    cs = cells(pieces)
    area = sum(abs(signed_area(c)) for c in cs)                       # mm^2 (the X's crossing counted twice)
    dens = mass / (area * th * 1e-9)                                  # kg/m^3
    geoms = "".join('<geom type="outline" outline="%s" thick="%.4f" rgba="%s" density="%.2f" '
                    'friction="%.4f 0 0" condim="3"/>' % (fmt_pts(c, jitter=False), th / 1000, rgba(colour), dens, mu)
                    for c in cs)
    return '<body name="%s" pos="%.5f %.5f %.4f" quat="%s"><freejoint/>%s</body>' % (
        name, xy[0] / 1000, xy[1] / 1000, FLOOR_TOP + 0.0005, quat_yaw(yaw), geoms)


def floor_xml(mu):
    """an invisible fixed slab over the whole tabletop that the loose things rest on, with sliding friction only:
    the harness's table contact also has torsional friction (MuJoCo takes the larger coefficient, so it cannot be
    lowered from the object's side), which made pushed letters turn far less than in the target, most of all on
    slippery tables (a bar pushed at its end turned 20 deg at friction 0.5 but 3 deg at 0.1)."""
    return ('<body name="w_floor" pos="0 -0.05 %.5f"><geom type="box" size="0.7 0.55 %.5f" rgba="0.5 0.3 0.2 0" '
            'friction="%.4f 0 0" condim="3"/></body>' % (FLOOR_TOP / 2, FLOOR_TOP / 2, max(0.001, mu)))


def table_grain_xml():
    """a wood-like grain on the tabletop, the same in every episode: bands along x of random width and tone,
    visual films only (they touch nothing).  The target's table shows a wood texture with grain along x."""
    g = np.random.default_rng(20261209)
    parts = []
    y = -600.0
    while y < 500.0:
        w = float(g.choice([g.uniform(3.0, 9.0), g.uniform(8.0, 22.0), g.uniform(20.0, 45.0)]))
        y1 = min(500.0, y + w)
        f = float(g.uniform(0.86, 1.10))
        dg = float(g.uniform(-0.05, 0.05))
        c = (min(1.0, TABLE_RGB[0] * f), min(1.0, TABLE_RGB[1] * f * (1 + dg)), min(1.0, TABLE_RGB[2] * f * (1 + dg)))
        parts.append('<geom type="mark" outline="%s" rgba="%s"/>'
                     % (fmt_pts([(-700.0, y), (700.0, y), (700.0, y1), (-700.0, y1)]), rgba(c)))
        y = y1
    return '<body name="w_table_grain" pos="0 0 %.5f">' % (FLOOR_TOP + 0.0001) + "".join(parts) + '</body>'


def outlined_xml(outer, holes, bw, colour):
    """an outlined mark: a band bw mm wide inside the letter's boundary (and around its holes)."""
    parts = ['<geom type="mark" outline="%s" holes="%s" rgba="%s"/>'
             % (fmt_pts(outer), fmt_holes([offset_poly(outer, bw)]), rgba(colour))]
    for hp in holes:
        parts.append('<geom type="mark" outline="%s" holes="%s" rgba="%s"/>'
                     % (fmt_pts(offset_poly(hp, -bw)), fmt_holes([hp]), rgba(colour)))
    return "".join(parts)


def mark_geoms(outer, holes, rng, colour, kind=None):
    """the XML of the mark's geoms (in its body frame), and a description."""
    if kind is None:
        kind = str(rng.choice(["solid", "stripes", "checks", "dots", "outlined"], p=[0.34, 0.18, 0.16, 0.14, 0.18]))
    o = fmt_pts(outer)
    hole_attr = (' holes="%s"' % fmt_holes(holes)) if holes else ""
    if kind == "solid":
        return '<geom type="mark" outline="%s"%s rgba="%s"/>' % (o, hole_attr, rgba(colour)), "solid"
    if kind == "outlined":
        bw = rng.uniform(3.5, 8.0)
        return outlined_xml(outer, holes, bw, colour), "outlined %.1f mm" % bw
    # patterned: a second colour
    r = rng.random()
    if r < 0.3:
        c2 = (0.95, 0.95, 0.95)
    elif r < 0.45:
        c2 = (0.1, 0.1, 0.1)
    elif r < 0.7:
        c2 = tuple(min(1.0, 0.45 + 0.55 * x) for x in colour)      # a lighter shade
    else:
        for _ in range(50):
            c2 = rand_colour(rng)
            if cdist(c2, colour) > 0.35:
                break
    period = rng.uniform(0.012, 0.026) if kind != "dots" else rng.uniform(0.014, 0.026)
    ang = rng.uniform(0, 180)
    return ('<geom type="mark" outline="%s"%s rgba="%s" pattern="%s" rgba2="%s" period="%.4f" angle="%.1f"/>'
            % (o, hole_attr, rgba(colour), kind, rgba(c2), period, ang)), "%s %.0f mm" % (kind, period * 1000)


# ------------------------------------------------------------------------------------------------- scene
def sample_letter(rng):
    names = LETTERS
    w = np.array([LETTER_W[n] for n in names], float)
    letter = names[int(rng.choice(len(names), p=w / w.sum()))]
    asp = rng.uniform(*ASPECT[letter])
    size = rng.uniform(100.0, 150.0)                 # the larger of width and height, mm
    H = size if asp <= 1.0 else size / asp
    W = H * asp
    sr = STROKE.get(letter, STROKE_DEFAULT)
    s = max(18.0, rng.uniform(*sr) * H)
    th = rng.uniform(15.0, 40.0)
    return letter, round(H, 1), round(W, 1), round(s, 1), round(th, 1)


def reach_ok(xy, outer, yaw):
    pts = rot2(yaw) @ np.asarray(outer, float).T + np.asarray(xy, float).reshape(2, 1)
    if pts[1].min() < -335.0 or pts[1].max() > 140.0 or np.abs(pts[0]).max() > 430.0:
        return False
    d = min(math.hypot(xy[0] - bx, xy[1] - by) for bx, by in BASES)
    return d <= 440.0


def overlap(outer, a_xy, a_yaw, b_xy, b_yaw):
    """> 0 when the two letters, each grown by 8 mm, overlap."""
    big = offset_poly(outer, -8.0)
    return coverage(big, [], a_xy, a_yaw, b_xy, b_yaw)


def gallery(scene, rng):
    """a physics check: letters built of cells, light and heavy, on a very slippery table (friction 0.03).
    (A world may hold at most 60 bodies and 240 geoms: these 8 make 228 cells; no grain, no marks.)"""
    parts = []
    tests = [("L", 0.03), ("L", 1.5), ("T", 0.03), ("T", 1.5), ("C", 1.5), ("Y", 0.03), ("X", 0.03), ("O", 0.03)]
    for k, (letter, mass) in enumerate(tests):
        asp = sum(ASPECT[letter]) / 2
        H = 100.0 if asp <= 1 else 100.0 / asp
        W = round(H * asp, 1)
        s = 27.0
        th = 15.0 + 25.0 * (k % 3) / 2
        x, y = -450 + 300 * (k % 4), 250 - 250 * (k // 4)          # rows at y = 250, 0
        parts.append(build_object(obj_name(letter, H, W, s, th, mass, 0.03), letter, H, W, s, th, (x, y),
                                  0.37 * k, rand_colour(rng), mass, 0.03))
    scene["mjcf"] = "<mujoco><worldbody>" + "".join(parts) + "</worldbody></mujoco>"
    scene["table"] = {"color": list(TABLE_RGB), "friction": 0.03}
    return scene


def gallery3(scene, rng):
    """a check of where on the table a light object at rest reads a speed: a grid of 12 identical light Ts."""
    parts = []
    for i, x in enumerate((-300.0, -100.0, 100.0, 300.0)):
        for j, y in enumerate((-230.0, -100.0, 30.0)):
            parts.append(build_object("w_obj_T_1000_925_270_187_m70_f32_g%d%d" % (i, j), "T", 100.0, 92.5, 27.0,
                                      18.7, (x, y), 0.0, (0.9, 0.8, 0.2), 0.07, 0.032))
    scene["mjcf"] = "<mujoco><worldbody>" + "".join(parts) + "</worldbody></mujoco>"
    scene["table"] = {"color": list(TABLE_RGB), "friction": 0.032}
    return scene


def scene(scene, rng):
    table = list(TABLE_RGB)
    if GALLERY == 1:
        return gallery(scene, rng)
    if GALLERY == 3:
        return gallery3(scene, rng)
    if CALIB:
        letter, H, W, s, th = "T", 130.0, 120.0, 30.0, 22.0
        outer, holes = letter_shape(letter, H, W, s)
        o_xy, o_yaw = (-64.8, -133.3), math.radians(167.0)
        m_xy, m_yaw = (-232.7, -237.2), math.radians(191.5)
        oc, mc = (1.0, 0.62, 0.52), (1.0, 0.52, 0.12)
        mu = 0.5
        mass = 0.15
        mark_xml = '<geom type="mark" outline="%s" rgba="%s"/>' % (fmt_pts(outer), rgba(mc))
    else:
        letter, H, W, s, th = sample_letter(rng)
        outer, holes = letter_shape(letter, H, W, s)
        # poses: both within reach, apart (grown by 8 mm they do not overlap), at most 520 mm apart
        for _ in range(2000):
            o_xy = (rng.uniform(-370, 370), rng.uniform(-290, 70))
            o_yaw = rng.uniform(-math.pi, math.pi)
            if not reach_ok(o_xy, outer, o_yaw):
                continue
            m_xy = (rng.uniform(-370, 370), rng.uniform(-290, 70))
            if rng.random() < 0.5:
                dyaw = rng.uniform(-math.radians(70), math.radians(70))
            else:
                dyaw = rng.uniform(-math.pi, math.pi)
            m_yaw = o_yaw + dyaw
            if not reach_ok(m_xy, outer, m_yaw):
                continue
            if math.hypot(m_xy[0] - o_xy[0], m_xy[1] - o_xy[1]) > 520.0:
                continue
            if overlap(outer, m_xy, m_yaw, o_xy, o_yaw) > 0.0:
                continue
            break
        # colours
        for _ in range(200):
            oc = rand_colour(rng)
            if cdist(oc, table) > 0.22:
                break
        for _ in range(200):
            mc = rand_colour(rng)
            if cdist(mc, table) > 0.22 and cdist(mc, oc) > 0.3:
                break
        mark_xml, _ = mark_geoms(outer, holes, rng, mc)
        # friction: the target takes the mean of the table's and the object's; here MuJoCo takes the larger,
        # so both get the same (effective) value
        mu = float(math.exp(rng.uniform(math.log(0.03), math.log(1.0))))
        # mass from a density (light foam ... metal)
        area = float(abs(signed_area(outer)) - sum(abs(signed_area(h)) for h in holes))   # mm^2
        dens = float(math.exp(rng.uniform(math.log(250.0), math.log(6000.0))))           # kg/m^3
        mass = float(np.clip(dens * area * th * 1e-9, 0.03, 1.5))
        if ON_MARK:
            o_xy, o_yaw = m_xy, m_yaw
        if OFFSET_TEST:
            dy = 170.0 if m_xy[1] < -60.0 else -170.0
            o_xy, o_yaw = (m_xy[0], m_xy[1] + dy), m_yaw

    name = obj_name(letter, H, W, s, th, mass, mu)
    extra = ""
    if GALLERY == 2:     # test: copies of this scene's object far from everything (same, 10x heavier, turned 90 deg)
        for k, (dx, mf, dyaw) in enumerate([(0.0, 1.0, 0.0), (300.0, 10.0, 0.0), (-300.0, 1.0, math.pi / 2)]):
            extra += build_object(name + "_c%d" % k, letter, H, W, s, th, (dx, 200.0), o_yaw + dyaw, oc,
                                  mass * mf, mu)
    xml = ('<mujoco><worldbody>%s%s<body name="w_mark" pos="%.5f %.5f %.4f" quat="%s">%s</body>%s%s</worldbody>'
           '</mujoco>'
           % (floor_xml(mu), build_object(name, letter, H, W, s, th, o_xy, o_yaw, oc, mass, mu),
              m_xy[0] / 1000, m_xy[1] / 1000, MARK_Z, quat_yaw(m_yaw), mark_xml, table_grain_xml(), extra))
    scene["mjcf"] = xml
    scene["table"] = {"color": table, "friction": max(0.001, mu)}
    LAST_SCENE.clear()
    try:
        _, _, pcs = letter_geometry(letter, H, W, s)
        carea = sum(abs(signed_area(c)) for c in cells(pcs))
        dens_ref = mass / (carea * th * 1e-9)
    except Exception:
        dens_ref = None
    LAST_SCENE.update({"name": name, "mu": float(mu), "mass": float(mass), "dens": dens_ref, "mark_xml": mark_xml,
                       "m_xy": m_xy, "m_yaw": m_yaw})
    return scene


LAST_SCENE = {}
SCENE_FN = scene      # model()'s own argument is called scene


# ------------------------------------------------------------------------------------------------- model
def model_body_xml(o, idx):
    """one thing of an estimate: {"name", "pose": [x, y, yaw_deg] (mm, deg), "h" (mm), "mass" (kg), "mu",
    "boxes": [[cx, cy, hx, hy, ang_deg], ...] (mm, body frame), "polys": [[x, y, x, y, ...], ...] (mm, body frame,
    each a simple polygon), "fixed": bool, "rgba": [r, g, b, a]}"""
    name = str(o.get("name", "w_est%d" % idx))
    if not name.startswith("w_"):
        name = "w_" + name
    pose = o.get("pose", [0.0, 0.0, 0.0])
    h = float(o.get("h", 25.0))
    mu = float(o.get("mu", 0.5))
    mass = float(o.get("mass", 0.2))
    col = o.get("rgba", [0.9, 0.5, 0.4, 1.0])
    boxes = o.get("boxes", []) or []
    polys = o.get("polys", []) or []
    vol = 0.0
    for b in boxes:
        vol += 4.0 * float(b[2]) * float(b[3]) * h
    for p in polys:
        pts = [(float(p[2 * i]), float(p[2 * i + 1])) for i in range(len(p) // 2)]
        vol += abs(signed_area(pts)) * h
    vol = max(vol, 1.0)
    dens = mass / (vol * 1e-9)
    if o.get("density"):
        dens = float(o["density"])
    dens *= float(o.get("density_scale", 1.0))
    if o.get("fixed"):
        dens = 1000.0
    fr = "%.4f %.6f %.6f" % (max(0.001, mu), float(o.get("spin", 0.0)), float(o.get("roll", 0.0)))
    extra = ' condim="%d"' % int(o.get("condim", 3) if o.get("condim") is not None else 3)
    rg = "%.3f %.3f %.3f %.3f" % tuple(float(v) for v in (list(col) + [1.0] * 4)[:4])
    geoms = []
    for b in boxes:
        a = math.radians(float(b[4]) if len(b) > 4 else 0.0)
        geoms.append('<geom type="box" size="%.5f %.5f %.5f" pos="%.5f %.5f %.5f" quat="%s" rgba="%s" '
                     'density="%.3f" friction="%s"%s/>'
                     % (float(b[2]) / 1000, float(b[3]) / 1000, h / 2000, float(b[0]) / 1000, float(b[1]) / 1000,
                        h / 2000, quat_yaw(a), rg, dens, fr, extra))
    for p in polys:
        pts = [(float(p[2 * i]), float(p[2 * i + 1])) for i in range(len(p) // 2)]
        pts = ccw(pts)
        geoms.append('<geom type="outline" outline="%s" thick="%.4f" rgba="%s" density="%.3f" friction="%s"%s/>'
                     % (fmt_pts(pts, jitter=True), h / 1000, rg, dens, fr, extra))
    z0 = float(o.get("z", 0.0))
    joint = "" if o.get("fixed") else "<freejoint/>"
    return '<body name="%s" pos="%.5f %.5f %.5f" quat="%s">%s%s</body>' % (
        name, float(pose[0]) / 1000, float(pose[1]) / 1000, z0 / 1000 + (0.0 if o.get("fixed") else FLOOR_TOP + 0.0002),
        quat_yaw(math.radians(float(pose[2]))), joint, "".join(geoms))


def model(estimate, scene, rng):
    """the scene as the program estimates it: estimate = {"objects": [thing, ...] (see model_body_xml),
    "table_mu": friction of the table}.  No grain, no mark (they touch nothing)."""
    est = estimate if isinstance(estimate, dict) else {}
    objs = [dict(o) for o in (est.get("objects", []) or [])]
    if est.get("fixed_dynamics"):
        # the world model's dynamics are fixed: only shapes and places may come from the estimate; every physical
        # property (names of the loose bodies, frictions, masses, the table's friction) must be those of this
        # world's own scene with seed 0, which is rebuilt here to read them
        ref = {}
        try:
            SCENE_FN(dict(scene), np.random.default_rng(0))
            ref = dict(LAST_SCENE)
        except Exception:
            ref = {}
        if ref:
            tmu = max(0.001, float(ref["mu"]))
            for o in objs:
                if not o.get("fixed"):
                    o["name"] = ref["name"]
                    o["mu"] = ref["mu"]
                    o["mass"] = ref["mass"]
                    if ref.get("dens"):
                        o["density"] = ref["dens"]
            parts = [floor_xml(tmu)] + [model_body_xml(o, i) for i, o in enumerate(objs)]
            scene["mjcf"] = "<mujoco><worldbody>%s</worldbody></mujoco>" % "".join(parts)
            scene["table"] = {"color": list(TABLE_RGB), "friction": tmu}
            return scene
    tmu = max(0.001, float(est.get("table_mu", 0.5)))
    parts = [model_body_xml(o, i) for i, o in enumerate(objs)]
    if est.get("floor", True):
        parts.insert(0, floor_xml(tmu))
    scene["mjcf"] = "<mujoco><worldbody>%s</worldbody></mujoco>" % "".join(parts)
    scene["table"] = {"color": list(TABLE_RGB), "friction": tmu}
    return scene


# ------------------------------------------------------------------------------------------------- success
MEMO = {"key": None, "gripped": False, "lifted": False, "pressed": False}


def success(state):
    names = list(state.names)
    objs = [n for n in names if n.startswith("w_obj_")]
    if len(objs) > 1:            # a gallery: report how fast every object moves
        sp = {n: round(float(state.speed(n)), 1) for n in objs}
        return {"ok": False, "max_speed_mm_s": max(sp.values()), "speeds": sp}
    if not objs or "w_mark" not in names:
        return {"ok": False, "why": "bodies not found"}
    oname = objs[0]
    parts = oname.split("_")
    letter = parts[2]
    H, W, s, th = [int(p) / 10.0 for p in parts[3:7]]
    outer, holes = letter_shape(letter, H, W, s)

    p = np.asarray(state.pos(oname), float)
    R = np.asarray(state.rot(oname), float)
    mp = np.asarray(state.pos("w_mark"), float)
    mR = np.asarray(state.rot("w_mark"), float)
    yaw = math.atan2(R[1, 0], R[0, 0])
    myaw = math.atan2(mR[1, 0], mR[0, 0])
    arms = {a: state.arm(a) for a in ("left", "right")}

    # a new episode: the object at its start and both arms at theirs
    st = np.asarray(state.start[oname], float)
    at_start = float(np.linalg.norm(p - st)) < 0.05 and all(
        float(np.max(np.abs(np.atleast_1d(np.asarray(arms[a]["from_start_mm"], float))))) < 1.0 for a in arms)
    key = (oname, round(float(st[0]), 1), round(float(st[1]), 1))
    if at_start or MEMO["key"] != key:
        MEMO.update({"key": key, "gripped": False, "lifted": False, "pressed": False})

    tilt = math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2]))))
    V = np.array([[x, y, 0.0] for x, y in outer])
    low = float(np.min(p[2] + V @ R[2, :]))
    touch = state.touching(oname)
    held = state.held(oname)
    if held in ("left", "right"):
        MEMO["gripped"] = True
    if low > 5.0:
        MEMO["lifted"] = True
    # pressed from above (a rough heuristic, the true contacts are not visible here): the robot touches the object
    # while a nearly closed gripper (its fingers at its tool point) has its tool point above the top face and over
    # the footprint.  An open gripper cannot be judged (one finger may push a side while the tool point hovers).
    if touch.get("robot"):
        top = p[2] + th
        for a in arms:
            t = np.asarray(arms[a]["tcp_mm"], float)
            q = rot2(yaw).T @ (t[:2] - p[:2])
            if float(arms[a]["opening_mm"]) < 20.0 and t[2] > top + 3.0 and \
                    bool(inside_shape(outer, holes, np.array([q[0]]), np.array([q[1]]))[0]):
                MEMO["pressed"] = True

    cov = coverage(outer, holes, mp[:2], myaw, p[:2], yaw)
    speed = float(state.speed(oname))
    released = all(float(arms[a]["opening_mm"]) > 70.0 for a in arms) and not touch.get("robot")
    home = True
    for a in arms:
        dmm = float(np.max(np.abs(np.atleast_1d(np.asarray(arms[a]["from_start_mm"], float)))))
        ddeg = float(np.max(np.abs(np.atleast_1d(np.asarray(arms[a]["from_start_deg"], float)))))
        if dmm > 150.0 or ddeg > 20.0:
            home = False
    clean_run = not (MEMO["gripped"] or MEMO["lifted"] or MEMO["pressed"])
    ok = cov >= 0.9 and tilt < 3.0 and speed < 10.0 and released and home and clean_run
    return {"ok": bool(ok), "coverage": round(cov, 3), "tilt_deg": round(tilt, 2), "speed_mm_s": round(speed, 1),
            "released": bool(released), "arms_home": bool(home), "gripped_ever": MEMO["gripped"],
            "lifted_ever": MEMO["lifted"], "pressed_ever": MEMO["pressed"], "lowest_mm": round(low, 1)}
