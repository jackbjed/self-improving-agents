"""Practice world: push a flat letter-shaped object onto a flat mark of the same letter.

Bodies:
  w_obj_<L>_<W10>_<H10>_<S10>_<T10>   the loose letter (freejoint), its origin at the letter's area centroid,
                                      mid-thickness (the slab goes from -T/2 to +T/2 in its own frame)
  w_mark_<L>_<W10>_<H10>_<S10>        the fixed mark (no joint), its origin at the same area centroid
  w_info_mu<mu*1000>_g<grams>_<pattern>   no geometry: only records the scene's hidden properties for the logs
(W, H, S, T in tenths of a millimetre: letter width, height, stroke width, thickness.)
success() rebuilds the outline from the names, so it needs nothing from scene().

The object is made of many small convex outline pieces (the letter cut into convex parts, then sliced to pieces of
at most ~40 mm), one outline geom each: a whole slanted letter given as ONE outline is cut by the harness into long
thin triangles, and such an object crept over the table by itself (a V at 3 mm/s). The mark is one outline.
"""
import math
import numpy as np
import cv2

# CALIB = True reproduces the one target look we were given (for comparing renders); False = randomized scenes.
CALIB = False
# TESTCMP = True adds a second copy of the object made of ONE outline geom (to compare settling); never in practice.
TESTCMP = False
# TESTALL = 1 / 2 puts all 16 letters on the table as objects / as marks (to check that every letter builds); 0 = off.
TESTALL = 0
# TESTONMARK = True starts the object exactly on the mark (to check success()'s coverage); never in practice.
TESTONMARK = False

LETTERS = "TLEFHIUCZNYVXPOA"

# width / height ranges per letter
ASPECT = {"T": (0.85, 1.1), "L": (0.62, 0.82), "E": (0.62, 0.8), "F": (0.62, 0.8), "H": (0.8, 1.0),
          "I": (0.6, 0.8), "U": (0.8, 1.0), "C": (0.78, 0.95), "Z": (0.8, 1.0), "N": (0.85, 1.0),
          "Y": (0.9, 1.1), "V": (0.9, 1.1), "X": (0.9, 1.05), "P": (0.72, 0.85), "O": (0.8, 1.0),
          "A": (1.0, 1.15)}
# stroke width / height ranges per letter
STROKE = {"E": (0.18, 0.21), "F": (0.19, 0.23), "P": (0.19, 0.23), "O": (0.19, 0.22), "A": (0.2, 0.25)}
STROKE_DEFAULT = (0.2, 0.27)

# colours as they APPEAR in the target's images (see LIGHT)
PALETTE = [
    (0.85, 0.15, 0.15),   # red
    (1.0, 0.55, 0.12),    # orange (the look's mark)
    (0.95, 0.85, 0.15),   # yellow
    (0.2, 0.7, 0.25),     # green
    (0.1, 0.65, 0.65),    # teal
    (0.15, 0.35, 0.85),   # blue
    (0.55, 0.25, 0.75),   # purple
    (0.98, 0.62, 0.55),   # salmon (the look's object)
    (0.9, 0.3, 0.7),      # magenta
    (0.93, 0.93, 0.9),    # white
    (0.5, 0.75, 0.95),    # sky blue
    (0.6, 0.85, 0.2),     # lime
    (0.55, 0.55, 0.6),    # grey
    (0.12, 0.14, 0.4),    # navy
]

# The practice renderer lights things about 1.4x brighter than the target's look: colours are scaled down when
# written so that practice renders look like the target's.
LIGHT = 0.72
TABLE_RGB = (0.43, 0.215, 0.11)   # written as is: renders close to the target's wood (about 165, 80, 40)

BASES = ((-300.0, -450.0), (300.0, -450.0))
PIECE_MAX = 40.0   # mm: the object's collision pieces are at most about this long


# ----------------------------------------------------------------------------------------------- polygon tools
def ring_area_centroid(P):
    P = np.asarray(P, float)
    x, y = P[:, 0], P[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y2 - x2 * y
    a = 0.5 * cr.sum()
    if abs(a) < 1e-12:
        return 0.0, 0.0, 0.0
    cx = ((x + x2) * cr).sum() / (6.0 * a)
    cy = ((y + y2) * cr).sum() / (6.0 * a)
    return a, cx, cy


def ccw(P):
    a, _, _ = ring_area_centroid(P)
    return list(P) if a > 0 else list(P)[::-1]


def cw(P):
    a, _, _ = ring_area_centroid(P)
    return list(P) if a < 0 else list(P)[::-1]


def clean(P, dmin=0.3, smin=2e-3):
    """Drop repeated vertices and vertices on a straight line between their neighbours."""
    pts = [(float(x), float(y)) for x, y in P]
    changed = True
    while changed and len(pts) > 3:
        changed = False
        n = len(pts)
        for i in range(n):
            a = np.array(pts[i - 1])
            b = np.array(pts[i])
            c = np.array(pts[(i + 1) % n])
            ab, bc = b - a, c - b
            lab, lbc = np.linalg.norm(ab), np.linalg.norm(bc)
            if lab < dmin:
                pts.pop(i)
                changed = True
                break
            if lbc < 1e-9:
                continue
            sn = (ab[0] * bc[1] - ab[1] * bc[0]) / (lab * lbc)
            if abs(sn) < smin and float(ab @ bc) > 0:
                pts.pop(i)
                changed = True
                break
    return pts


def rounded_rect(w, h, r, n=4):
    pts = []
    corners = ((w - r, h - r, 0.0), (-w + r, h - r, 90.0), (-w + r, -h + r, 180.0), (w - r, -h + r, 270.0))
    for cx, cy, a0 in corners:
        for k in range(n + 1):
            a = math.radians(a0 + 90.0 * k / n)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def clip_half(poly, a, b, c):
    """Keep the part of a convex polygon where a*x + b*y <= c."""
    out = []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        vp = a * p[0] + b * p[1] - c
        vq = a * q[0] + b * q[1] - c
        if vp <= 0:
            out.append(p)
        if (vp < 0 < vq) or (vq < 0 < vp):
            t = vp / (vp - vq)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def slice_part(poly, maxlen=PIECE_MAX):
    """Cut a convex polygon into bands across its longer extent, each at most maxlen long (and across, if wide)."""
    arr = np.asarray(poly, float)
    xmin, ymin = arr.min(axis=0)
    xmax, ymax = arr.max(axis=0)
    kx = max(1, int(math.ceil((xmax - xmin) / maxlen - 1e-6)))
    ky = max(1, int(math.ceil((ymax - ymin) / maxlen - 1e-6)))
    xs = np.linspace(xmin, xmax, kx + 1)
    ys = np.linspace(ymin, ymax, ky + 1)
    pieces = []
    for i in range(kx):
        for j in range(ky):
            q = list(map(tuple, arr))
            if i > 0:
                q = clip_half(q, -1.0, 0.0, -xs[i])
            if i < kx - 1 and q:
                q = clip_half(q, 1.0, 0.0, xs[i + 1])
            if j > 0 and q:
                q = clip_half(q, 0.0, -1.0, -ys[j])
            if j < ky - 1 and q:
                q = clip_half(q, 0.0, 1.0, ys[j + 1])
            if len(q) < 3:
                continue
            q = clean(q)
            if len(q) < 3:
                continue
            a, _, _ = ring_area_centroid(q)
            qa = np.asarray(q)
            longest = max(np.linalg.norm(qa[k] - qa[k - 1]) for k in range(len(qa)))
            if abs(a) < 4.0 or abs(a) / longest < 1.0:   # slivers: dropped (a few mm^2 at most)
                continue
            pieces.append(ccw(q))
    return pieces


def offset(P, d):
    """Miter offset of a CCW polygon, d > 0 inwards."""
    P = np.asarray(P, float)
    n = len(P)
    out = []
    for i in range(n):
        p0, p1, p2 = P[i - 1], P[i], P[(i + 1) % n]
        e1 = p1 - p0
        e1 = e1 / np.linalg.norm(e1)
        e2 = p2 - p1
        e2 = e2 / np.linalg.norm(e2)
        n1 = np.array([-e1[1], e1[0]])
        n2 = np.array([-e2[1], e2[0]])
        den = max(1.0 + float(n1 @ n2), 0.15)
        out.append(tuple(p1 + d * (n1 + n2) / den))
    return out


def good_piece(q, amin=2.0, wmin=0.8, dmin=0.8):
    """A clean convex piece (CCW), or None if it is a sliver (tiny or thinner than wmin)."""
    if len(q) < 3:
        return None
    q = clean(q, dmin=dmin)
    if len(q) < 3:
        return None
    a, _, _ = ring_area_centroid(q)
    qa = np.asarray(q)
    longest = max(np.linalg.norm(qa[k] - qa[k - 1]) for k in range(len(qa)))
    if abs(a) < amin or abs(a) / longest < wmin:
        return None
    return ccw(q)


def clip_convex(q, part):
    """q clipped to the convex CCW polygon `part`."""
    n = len(part)
    for i in range(n):
        if len(q) < 3:
            return []
        a, b = part[i], part[(i + 1) % n]
        nx_, ny_ = -(b[1] - a[1]), b[0] - a[0]   # inward normal
        q = clip_half(q, -nx_, -ny_, -(nx_ * a[0] + ny_ * a[1]))
    return q


def pattern_pieces(parts, kind, p, ang_deg):
    """The second colour's pieces of a stripes / checks / dots pattern over the convex parts (mm)."""
    a = math.radians(ang_deg)
    n1 = np.array([math.cos(a), math.sin(a)])
    n2 = np.array([-math.sin(a), math.cos(a)])
    allp = np.vstack([np.asarray(pt, float) for pt in parts])
    r1 = allp @ n1
    r2 = allp @ n2
    out = []
    if kind in ("stripes", "checks"):
        hw = p / 2.0
        ks = range(int(math.floor(r1.min() / hw)) - 1, int(math.ceil(r1.max() / hw)) + 1)
        js = range(int(math.floor(r2.min() / hw)) - 1, int(math.ceil(r2.max() / hw)) + 1) if kind == "checks" else [0]
        for k in ks:
            for j in js:
                if kind == "stripes" and k % 2 == 0:
                    continue
                if kind == "checks" and (k + j) % 2 == 0:
                    continue
                for part in parts:
                    q = clip_half(list(part), n1[0], n1[1], (k + 1) * hw)
                    q = clip_half(q, -n1[0], -n1[1], -k * hw) if len(q) >= 3 else []
                    if kind == "checks" and len(q) >= 3:
                        q = clip_half(q, n2[0], n2[1], (j + 1) * hw)
                        q = clip_half(q, -n2[0], -n2[1], -j * hw) if len(q) >= 3 else []
                    g = good_piece(q)
                    if g is not None:
                        out.append(g)
    else:   # dots: radius 0.3 p on a square grid p apart
        rd = 0.3 * p
        circ = [(rd * math.cos(2 * math.pi * t / 10.0), rd * math.sin(2 * math.pi * t / 10.0)) for t in range(10)]
        for i in range(int(math.floor(r1.min() / p)) - 1, int(math.ceil(r1.max() / p)) + 2):
            for j in range(int(math.floor(r2.min() / p)) - 1, int(math.ceil(r2.max() / p)) + 2):
                c = (i + 0.5) * p * n1 + (j + 0.5) * p * n2
                dot = [(c[0] + x, c[1] + y) for x, y in circ]
                for part in parts:
                    g = good_piece(clip_convex(dot, part))
                    if g is not None:
                        out.append(g)
    return out


def ring_pieces(P, holes, b):
    """A border band of width b inside the outline (and around the holes), as trapezoids, one per edge."""
    out = []
    rings = [(ccw(P), offset(ccw(P), b))]
    for hh in holes:
        hreg = ccw(hh)
        rings.append((hreg, offset(hreg, -b)))
    for A, B in rings:
        n = len(A)
        for i in range(n):
            g = good_piece([A[i], A[(i + 1) % n], B[(i + 1) % n], B[i]], dmin=0.3)
            if g is not None:
                out.append(g)
    return out


def to_world(P, x, y, th):
    c, s_ = math.cos(th), math.sin(th)
    return [(x + c * px - s_ * py, y + s_ * px + c * py) for px, py in P]


# ----------------------------------------------------------------------------------------------- letters
def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def mirror(P):
    return [(-x, y) for x, y in P]


def letter_geom(L, W, H, s):
    """Block letter, mm, bounding box centred at 0, the letter's top at +y.
    Returns (outline CCW, holes CW, convex parts whose union is the letter)."""
    w, h = W / 2.0, H / 2.0
    holes = []
    if L == "T":
        P = [(-w, h), (-w, h - s), (-s / 2, h - s), (-s / 2, -h), (s / 2, -h), (s / 2, h - s), (w, h - s), (w, h)]
        parts = [rect(-w, h - s, w, h), rect(-s / 2, -h, s / 2, h - s)]
    elif L == "L":
        P = [(-w, h), (-w, -h), (w, -h), (w, -h + s), (-w + s, -h + s), (-w + s, h)]
        parts = [rect(-w, -h, w, -h + s), rect(-w, -h + s, -w + s, h)]
    elif L == "E":
        wm = w - 0.15 * W
        P = [(-w, h), (-w, -h), (w, -h), (w, -h + s), (-w + s, -h + s), (-w + s, -s / 2), (wm, -s / 2),
             (wm, s / 2), (-w + s, s / 2), (-w + s, h - s), (w, h - s), (w, h)]
        parts = [rect(-w, -h, -w + s, h), rect(-w + s, -h, w, -h + s), rect(-w + s, -s / 2, wm, s / 2),
                 rect(-w + s, h - s, w, h)]
    elif L == "F":
        wm = w - 0.18 * W
        ym = -0.04 * H
        P = [(-w, h), (-w, -h), (-w + s, -h), (-w + s, ym - s / 2), (wm, ym - s / 2), (wm, ym + s / 2),
             (-w + s, ym + s / 2), (-w + s, h - s), (w, h - s), (w, h)]
        parts = [rect(-w, -h, -w + s, h), rect(-w + s, ym - s / 2, wm, ym + s / 2), rect(-w + s, h - s, w, h)]
    elif L == "H":
        P = [(-w, h), (-w, -h), (-w + s, -h), (-w + s, -s / 2), (w - s, -s / 2), (w - s, -h), (w, -h), (w, h),
             (w - s, h), (w - s, s / 2), (-w + s, s / 2), (-w + s, h)]
        parts = [rect(-w, -h, -w + s, h), rect(w - s, -h, w, h), rect(-w + s, -s / 2, w - s, s / 2)]
    elif L == "I":
        sb = 0.85 * s
        P = [(-w, h), (-w, h - sb), (-s / 2, h - sb), (-s / 2, -h + sb), (-w, -h + sb), (-w, -h), (w, -h),
             (w, -h + sb), (s / 2, -h + sb), (s / 2, h - sb), (w, h - sb), (w, h)]
        parts = [rect(-w, h - sb, w, h), rect(-w, -h, w, -h + sb), rect(-s / 2, -h + sb, s / 2, h - sb)]
    elif L == "U":
        c = 0.45 * s
        P = [(-w, h), (-w, -h + c), (-w + c, -h), (w - c, -h), (w, -h + c), (w, h), (w - s, h), (w - s, -h + s),
             (-w + s, -h + s), (-w + s, h)]
        parts = [[(-w, -h + c), (-w + c, -h), (w - c, -h), (w, -h + c), (w, -h + s), (-w, -h + s)],
                 rect(-w, -h + s, -w + s, h), rect(w - s, -h + s, w, h)]
    elif L == "C":
        c = 0.45 * s
        P = [(w, h), (-w + c, h), (-w, h - c), (-w, -h + c), (-w + c, -h), (w, -h), (w, -h + s), (-w + s, -h + s),
             (-w + s, h - s), (w, h - s)]
        parts = [[(-w, -h + c), (-w + c, -h), (-w + s, -h), (-w + s, h), (-w + c, h), (-w, h - c)],
                 rect(-w + s, -h, w, -h + s), rect(-w + s, h - s, w, h)]
    elif L == "Z":
        d = min(1.6 * s, W - 10.0)
        P = [(-w, h), (-w, h - s), (w - d, h - s), (-w, -h + s), (-w, -h), (w, -h), (w, -h + s), (-w + d, -h + s),
             (w, h - s), (w, h)]
        parts = [rect(-w, h - s, w, h), rect(-w, -h, w, -h + s),
                 [(-w, -h + s), (-w + d, -h + s), (w, h - s), (w - d, h - s)]]
    elif L == "N":
        run = W - 2 * s
        t = min(0.95 * s * math.hypot(run, H) / run, 0.55 * H)
        P = [(-w, h), (-w, -h), (-w + s, -h), (-w + s, h - t), (w - s, -h), (w, -h), (w, h), (w - s, h),
             (w - s, -h + t), (-w + s, h)]
        parts = [rect(-w, -h, -w + s, h), rect(w - s, -h, w, h),
                 [(-w + s, h - t), (w - s, -h), (w - s, -h + t), (-w + s, h)]]
    elif L == "Y":
        yj = -0.08 * H
        a = 0.55 * s
        d = min(1.25 * s, w - 8.0)
        slope = (h - a - yj) / (w - s / 2)
        yi = h - (w - d) * slope
        P = [(-s / 2, -h), (s / 2, -h), (s / 2, yj), (w, h - a), (w, h), (w - d, h), (0.0, yi), (-w + d, h),
             (-w, h), (-w, h - a), (-s / 2, yj)]
        right = [(0.0, yj), (s / 2, yj), (w, h - a), (w, h), (w - d, h), (0.0, yi)]
        parts = [rect(-s / 2, -h, s / 2, yj), right, mirror(right)]
    elif L == "V":
        b = 0.6 * s
        d = min(1.3 * s, w - 6.0)
        e = H - (w - d) * H / (w - b)
        P = [(-w, h), (-b, -h), (b, -h), (w, h), (w - d, h), (0.0, -h + e), (-w + d, h)]
        left = [(-w, h), (-b, -h), (0.0, -h), (0.0, -h + e), (-w + d, h)]
        parts = [left, mirror(left)]
    elif L == "X":
        d = min(1.3 * s, w - 4.0)
        c = h * d / (2 * w - d)
        P = [(-w + d, h), (-w, h), (-d / 2, 0.0), (-w, -h), (-w + d, -h), (0.0, -c), (w - d, -h), (w, -h),
             (d / 2, 0.0), (w, h), (w - d, h), (0.0, c)]
        parts = [[(-d / 2, 0.0), (0.0, -c), (d / 2, 0.0), (0.0, c)],
                 [(-w + d, h), (-w, h), (-d / 2, 0.0), (0.0, c)],
                 [(-w, -h), (-w + d, -h), (0.0, -c), (-d / 2, 0.0)],
                 [(w - d, -h), (w, -h), (d / 2, 0.0), (0.0, -c)],
                 [(w, h), (w - d, h), (0.0, c), (d / 2, 0.0)]]
    elif L == "P":
        ym = h - 0.58 * H
        sb = 0.85 * s
        c = 0.4 * s
        P = [(-w, h), (-w, -h), (-w + s, -h), (-w + s, ym), (w - c, ym), (w, ym + c), (w, h - c), (w - c, h)]
        if (W - 2 * s) > 8 and (h - sb) - (ym + sb) > 8:
            holes = [[(-w + s, ym + sb), (w - s, ym + sb), (w - s, h - sb), (-w + s, h - sb)]]
            parts = [rect(-w, -h, -w + s, h),
                     [(-w + s, ym), (w - c, ym), (w, ym + c), (w, ym + sb), (-w + s, ym + sb)],
                     [(-w + s, h - sb), (w, h - sb), (w, h - c), (w - c, h), (-w + s, h)],
                     rect(w - s, ym + sb, w, h - sb)]
        else:
            parts = [rect(-w, -h, -w + s, h), [(-w + s, ym), (w - c, ym), (w, ym + c), (w, h - c), (w - c, h),
                                               (-w + s, h)]]
    elif L == "O":
        m = min(w, h)
        r = min(0.42 * min(W, H), s + 0.6 * (m - s))
        ri = r - s
        if ri < 3.0:
            ri, r = 3.0, s + 3.0
        outer = rounded_rect(w, h, r, 4)
        P = outer
        if m - s > 6.0:
            inner = rounded_rect(w - s, h - s, ri, 4)   # concentric corners: the ring is cut into trapezoids
            holes = [inner]
            n = len(outer)
            parts = [[outer[i], outer[(i + 1) % n], inner[(i + 1) % n], inner[i]] for i in range(n)]
        else:
            parts = [outer]
    elif L == "A":
        ta = 0.7 * s
        d = 1.1 * s
        k = (w - ta / 2) / H
        yt = -h + (w - d) / k
        yb = -h + 0.22 * H
        sb = 0.75 * s
        yc = yb + sb

        def xin(y):
            return -w + d + (y + h) * k

        def xout(y):
            return -w + (y + h) * k

        if xin(yb) < -3.0:
            P = [(-w, -h), (-w + d, -h), (xin(yb), yb), (-xin(yb), yb), (w - d, -h), (w, -h), (ta / 2, h),
                 (-ta / 2, h)]
            legl = [(-w, -h), (-w + d, -h), (xin(yb), yb), (xout(yb), yb)]
            if yt - yc > 10.0:
                holes = [[(xin(yc), yc), (-xin(yc), yc), (0.0, yt)]]
                bar = [(xout(yb), yb), (-xout(yb), yb), (-xout(yc), yc), (xout(yc), yc)]
                upl = [(xout(yc), yc), (xin(yc), yc), (0.0, yt), (0.0, h), (-ta / 2, h)]
                parts = [legl, mirror(legl), bar, upl, mirror(upl)]
            else:
                top = [(xout(yb), yb), (-xout(yb), yb), (ta / 2, h), (-ta / 2, h)]
                parts = [legl, mirror(legl), top]
        else:
            P = [(-w, -h), (-w + d, -h), (0.0, yt), (w - d, -h), (w, -h), (ta / 2, h), (-ta / 2, h)]
            left = [(-w, -h), (-w + d, -h), (0.0, yt), (0.0, h), (-ta / 2, h)]
            parts = [left, mirror(left)]
    else:
        raise ValueError("unknown letter " + str(L))
    P = ccw(clean(P))
    holes = [cw(clean(hh)) for hh in holes]
    parts = [ccw(clean(p)) for p in parts]
    return P, holes, parts


def letter(L, W, H, s):
    """Outline, holes and convex parts (mm) centred on the letter's area centroid; bbox centre; area."""
    P, holes, parts = letter_geom(L, W, H, s)
    a, cx, cy = ring_area_centroid(P)
    mx, my = a * cx, a * cy
    atot = a
    for hh in holes:
        ah, hx, hy = ring_area_centroid(hh)   # negative area (cw)
        atot += ah
        mx += ah * hx
        my += ah * hy
    gx, gy = mx / atot, my / atot

    def sh(r):
        return [(x - gx, y - gy) for x, y in r]

    return sh(P), [sh(hh) for hh in holes], [sh(p) for p in parts], (-gx, -gy), atot


# ----------------------------------------------------------------------------------------------- coverage
def raster_cover(mark_rings, obj_rings, res=0.5):
    """Fraction of the mark's area (outer, holes; world xy mm) covered by the object's (outer, holes)."""
    mo, mh = mark_rings
    oo, oh = obj_rings
    allp = np.asarray(mo, float)
    x0, y0 = allp.min(axis=0) - 2.0
    x1, y1 = allp.max(axis=0) + 2.0
    nx = int(math.ceil((x1 - x0) / res)) + 1
    ny = int(math.ceil((y1 - y0) / res)) + 1

    def px(r):
        r = np.asarray(r, float)
        q = np.round((r - np.array([x0, y0])) / res * 16.0).astype(np.int32)
        return q.reshape(-1, 1, 2)

    def fill(outer, holes):
        img = np.zeros((ny, nx), np.uint8)
        cv2.fillPoly(img, [px(outer)], 1, cv2.LINE_8, 4)
        for hh in holes:
            cv2.fillPoly(img, [px(hh)], 0, cv2.LINE_8, 4)
        return img

    m = fill(mo, mh)
    o = fill(oo, oh)
    nm = int(m.sum())
    if nm == 0:
        return 0.0
    return float(np.logical_and(m > 0, o > 0).sum()) / nm


# ----------------------------------------------------------------------------------------------- xml helpers
def fmt_ring(P):
    return " ".join("%.5f %.5f" % (x / 1000.0, y / 1000.0) for x, y in P)


def fmt_holes(holes):
    return "; ".join(fmt_ring(hh) for hh in holes)


def quat_z(th):
    return "%.6f 0 0 %.6f" % (math.cos(th / 2.0), math.sin(th / 2.0))


def rgba(c, a=1.0):
    return "%.3f %.3f %.3f %.2f" % (c[0] * LIGHT, c[1] * LIGHT, c[2] * LIGHT, a)


def jitter(rng, c, amt=0.05):
    return tuple(float(np.clip(v + rng.uniform(-amt, amt), 0.0, 1.0)) for v in c)


def region_ok(pts, reach=540.0):
    for x, y in pts:
        if y < -320.0 or y > 120.0 or abs(x) > 560.0:
            return False
        if min(math.hypot(x - bx, y - by) for bx, by in BASES) > reach:
            return False
    return True


def draw_mu(rng):
    # one surface: slippery about a third of the time, else moderate to grippy
    if rng.random() < 0.35:
        return float(rng.uniform(0.02, 0.12))
    return float(rng.uniform(0.25, 1.0))


FEET = True        # the object rests on a uniform grid of small spheres (uniform support pressure)
FOOT_R = 1.5       # mm
FOOT_DROP = 0.5    # mm the feet reach below the slab


def in_convex(pt, poly):
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if (b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0]) < -1e-9:
            return False
    return True


FEET_RFRAC = 0.5   # support feet only within this fraction of the largest radius (the target turned ~2.5-3x more
                   # readily than uniformly supported models: less turning resistance)


def feet_points(pieces, n_target=32):
    """A grid of support points over the (convex, CCW) pieces, within FEET_RFRAC of the largest radius from the
    body origin (the centroid) - widened until at least 6 points."""
    area = sum(abs(ring_area_centroid(p)[0]) for p in pieces)
    s = max(8.0, math.sqrt(max(area, 1.0) / n_target))
    allp = np.vstack([np.asarray(p, float) for p in pieces])
    rmax = float(np.max(np.hypot(allp[:, 0], allp[:, 1])))
    x0, y0 = allp.min(axis=0)
    x1, y1 = allp.max(axis=0)
    pts = []
    for gx in np.arange(x0 + s / 2.0, x1, s):
        for gy in np.arange(y0 + s / 2.0, y1, s):
            if any(in_convex((gx, gy), [tuple(q) for q in p]) for p in pieces):
                pts.append((float(gx), float(gy)))
    rf = FEET_RFRAC
    while rf < 1.01:
        sel = [q for q in pts if math.hypot(q[0], q[1]) <= rf * rmax]
        if len(sel) >= 6:
            return sel
        rf += 0.1
    return pts


def object_xml(name, pieces, x, y, th, T, col, mass, mu, dens=None, axname="w_objax"):
    area = sum(ring_area_centroid(p)[0] for p in pieces)
    if dens is None:
        dens = mass / (area * 1e-6 * T * 1e-3)
    pieces = [ccw(p) for p in pieces]
    geoms = "".join('<geom type="outline" outline="%s" thick="%.4f" z0="%.5f" rgba="%s" density="%.2f" '
                    'friction="%.4f 0.005 0.0001"/>' % (fmt_ring(p), T / 1000.0, -T / 2000.0, rgba(col), dens, mu)
                    for p in pieces)
    zb = T / 2.0
    if FEET:
        # the slab rests on a grid of small spheres reaching FOOT_DROP below it: the support pressure is spread
        # evenly over the letter (the slab's own contacts sit at piece corners, mostly on the outline)
        fz = -T / 2.0 - FOOT_DROP + FOOT_R
        geoms += "".join('<geom type="sphere" size="%.5f" pos="%.5f %.5f %.5f" rgba="%s" density="%.2f" '
                         'friction="%.4f 0.005 0.0001"/>' % (FOOT_R / 1000.0, px / 1000.0, py / 1000.0, fz / 1000.0,
                                                            rgba(col), dens, mu)
                         for px, py in feet_points(pieces))
        zb = T / 2.0 + FOOT_DROP
    # a geometry-less child body fixed 60 mm along the object's +x (not traced by the model: kept for the logs)
    ax = '<body name="%s" pos="0.060 0 0"/>' % axname
    return '<body name="%s" pos="%.5f %.5f %.5f" quat="%s"><freejoint/>%s%s</body>' % (
        name, x / 1000.0, y / 1000.0, (zb + 0.5) / 1000.0, quat_z(th), geoms, ax)


# ----------------------------------------------------------------------------------------------- model world
# The program's predictive model: the scene built with seed 0 has these NOMINAL dynamics (a middle friction, a middle
# density), and model() builds the object from the program's estimate (its outline as convex pieces, its
# thickness) with the same density and friction.
NOM_MU = 0.4
SLIP_MU = 0.05
NOM_DENS = 1300.0       # kg/m3: a 7000 mm2 x 22 mm letter weighs 0.2 kg
SEED0_FIRST = 0.6369616873214543   # np.random.default_rng(0).random(): marks the model world's own build
# The model world holds TWO copies of the object: w_obj (friction NOM_MU) and w_objs (friction SLIP_MU), on a table
# of friction SLIP_MU (MuJoCo takes the larger of two frictions: w_obj slides at NOM_MU, w_objs at SLIP_MU). The
# program places one of them (the other is parked off the table) and switches to the one that explains its
# observations better.
SPARE_POS = (0.62, 0.42)   # where the spare copy waits in the seed-0 scene (a far corner, out of reach)
SPARE_POS2 = (-0.62, 0.42)
MID_MU = 0.15              # a third copy, w_objm, of intermediate friction


def model(estimate, scene_, rng):
    pieces = estimate.get("pieces") or []
    T = float(estimate.get("thick", 20.0))
    T = float(np.clip(T, 5.0, 80.0))
    cut = []
    for p in pieces:
        try:
            q = ccw(clean([(float(a), float(b)) for a, b in p]))
        except Exception:
            continue
        if len(q) < 3 or abs(ring_area_centroid(q)[0]) < 4.0:
            continue
        cut.extend(slice_part(q, maxlen=70.0))
    if not cut:
        cut = [rect(-30.0, -30.0, 30.0, 30.0)]
    obj = object_xml("w_obj", cut, 0.0, 0.0, 0.0, T, (0.9, 0.5, 0.4), 0.1, NOM_MU, dens=NOM_DENS)
    objs = object_xml("w_objs", cut, SPARE_POS[0] * 1000.0, SPARE_POS[1] * 1000.0, 0.0, T, (0.5, 0.5, 0.9), 0.1,
                      SLIP_MU, dens=NOM_DENS, axname="w_objsax")
    objm = object_xml("w_objm", cut, SPARE_POS2[0] * 1000.0, SPARE_POS2[1] * 1000.0, 0.0, T, (0.5, 0.9, 0.5), 0.1,
                      MID_MU, dens=NOM_DENS, axname="w_objmax")
    scene_["mjcf"] = "<mujoco><worldbody>%s%s%s</worldbody></mujoco>" % (obj, objs, objm)
    tbl = scene_.get("table")
    tbl = dict(tbl) if isinstance(tbl, dict) else {}
    tbl["color"] = list(TABLE_RGB)
    tbl["friction"] = SLIP_MU
    scene_["table"] = tbl
    return scene_


def draw_shape(rng, L):
    size = float(rng.uniform(100.0, 145.0))
    asp = float(rng.uniform(*ASPECT[L]))
    if asp <= 1.0:
        H, W = size, size * asp
    else:
        W, H = size, size / asp
    s = float(np.clip(H * rng.uniform(*STROKE.get(L, STROKE_DEFAULT)), 22.0, 40.0))
    return round(W, 1), round(H, 1), round(s, 1)


def test_all(scene, rng, what):
    """TEST ONLY: every letter at once on a 4 x 4 grid, as objects (what = 1) or as marks (what = 2)."""
    xml = []
    kinds = ["solid", "stripes", "checks", "dots", "outline", "outline+fill"]
    for i, L in enumerate(LETTERS):
        W, H, s = draw_shape(rng, L)
        P, holes, parts, bbc, area = letter(L, W, H, s)
        x = [-480.0, -160.0, 160.0, 480.0][i % 4]
        y = [-170.0, 10.0, 190.0, 370.0][i // 4]
        th = float(rng.uniform(-math.pi, math.pi))
        col = PALETTE[i % len(PALETTE)]
        if what == 1:
            pieces = [q for p in parts for q in slice_part(p)]
            xml.append(object_xml("w_t%s_n%d" % (L, len(pieces)), pieces, x, y, th, float(rng.uniform(15, 35)), col,
                                  0.2, 0.5))
        else:
            kind = kinds[i % len(kinds)]
            c2 = PALETTE[(i + 5) % len(PALETTE)]
            if kind in ("stripes", "checks", "dots"):
                top = pattern_pieces(parts, kind, float(rng.uniform(14.0, 24.0)), float(rng.uniform(0, 180)))
                base = parts
            elif kind == "outline":
                base, top = ring_pieces(P, holes, 6.0), []
            elif kind == "outline+fill":
                base, top = parts, ring_pieces(P, holes, 6.0)
            else:
                base, top = parts, []
            g1 = "".join('<geom type="mark" outline="%s" rgba="%s"/>' % (fmt_ring(q), rgba(col)) for q in base)
            g2 = "".join('<geom type="mark" outline="%s" rgba="%s"/>' % (fmt_ring(q), rgba(c2)) for q in top)
            xml.append('<body name="w_m%s_%s_n%d" pos="%.5f %.5f 0" quat="%s">%s<body name="w_mt%s" '
                       'pos="0 0 0.0003">%s</body></body>' % (L, kind.replace("+", "-"), len(base) + len(top),
                                                              x / 1000.0, y / 1000.0, quat_z(th), g1, L, g2))
    scene["mjcf"] = "<mujoco><worldbody>%s</worldbody></mujoco>" % "".join(xml)
    tbl = scene.get("table")
    tbl = dict(tbl) if isinstance(tbl, dict) else {}
    tbl["color"] = list(TABLE_RGB)
    tbl["friction"] = 0.5
    scene["table"] = tbl
    return scene


# ----------------------------------------------------------------------------------------------- scene
def scene(scene, rng):
    if TESTALL:
        return test_all(scene, rng, TESTALL)
    io = im = -1
    nominal = abs(float(rng.random()) - SEED0_FIRST) < 1e-12   # seed 0: the model world's own dynamics
    if CALIB:
        L, W, H, s, T = "T", 125.0, 125.0, 30.0, 21.0
        mass = 0.15
        mu = 0.5
        ocol = (0.98, 0.62, 0.55)
        mcol = (1.0, 0.55, 0.12)
        pattern = "solid"
    else:
        L = LETTERS[int(rng.integers(len(LETTERS)))]
        size = float(rng.uniform(100.0, 145.0))
        asp = float(rng.uniform(*ASPECT[L]))
        if asp <= 1.0:
            H, W = size, size * asp
        else:
            W, H = size, size / asp
        s = float(np.clip(H * rng.uniform(*STROKE.get(L, STROKE_DEFAULT)), 22.0, 40.0))
        T = float(rng.uniform(15.0, 35.0))
        mass = float(math.exp(rng.uniform(math.log(0.04), math.log(1.0))))
        mu = 0.5 * (draw_mu(rng) + draw_mu(rng))   # the target averages table and object frictions
        io = int(rng.integers(len(PALETTE)))
        while True:
            im = int(rng.integers(len(PALETTE)))
            if np.linalg.norm(np.subtract(PALETTE[io], PALETTE[im])) > 0.35:
                break
        ocol = jitter(rng, PALETTE[io])
        mcol = jitter(rng, PALETTE[im])
        pattern = ["solid", "solid", "stripes", "checks", "dots", "outline"][int(rng.integers(6))]

    # round to what the names carry, so that success() rebuilds the same outline
    W, H, s, T = round(W, 1), round(H, 1), round(s, 1), round(T, 1)
    P, holes, parts, bbc, area = letter(L, W, H, s)
    pieces = [q for p in parts for q in slice_part(p)]
    parea = sum(ring_area_centroid(q)[0] for q in pieces)
    if abs(parea - area) > 0.02 * area:
        raise ValueError("letter %s: pieces cover %.0f of %.0f mm2" % (L, parea, area))

    if CALIB:
        # poses estimated from the look (bbox centres, mm; angle of the letter's +y "top" direction)
        oth = math.radians(166.0)
        mth = math.radians(-166.3)
        ox, oy = np.array([-64.0, -130.0]) - np.array(to_world([bbc], 0.0, 0.0, oth)[0])
        mx, my = np.array([-233.5, -238.5]) - np.array(to_world([bbc], 0.0, 0.0, mth)[0])
    else:
        size = max(W, H)
        ox = oy = oth = mx = my = mth = None
        for attempt in range(2000):
            mx_ = float(rng.uniform(-420.0, 420.0))
            my_ = float(rng.uniform(-260.0, 60.0))
            mth_ = float(rng.uniform(-math.pi, math.pi))
            mw = to_world(P, mx_, my_, mth_)
            if not region_ok(mw):
                continue
            dist = float(rng.uniform(0.8 * size, 400.0))
            ang = float(rng.uniform(-math.pi, math.pi))
            ox_ = mx_ + dist * math.cos(ang)
            oy_ = my_ + dist * math.sin(ang)
            if rng.random() < 0.1:
                dth = float(rng.uniform(-0.25, 0.25))
            else:
                dth = float(rng.uniform(-math.pi, math.pi))
            oth_ = mth_ + dth
            ow = to_world(P, ox_, oy_, oth_)
            if not region_ok(ow):
                continue
            cov = raster_cover((mw, [to_world(hh, mx_, my_, mth_) for hh in holes]),
                               (ow, [to_world(hh, ox_, oy_, oth_) for hh in holes]), res=1.0)
            if cov > 0.15:
                continue
            ox, oy, oth, mx, my, mth = ox_, oy_, oth_, mx_, my_, mth_
            break
        if ox is None:   # fallback (should not happen)
            mx, my, mth = -200.0, -200.0, 0.3
            ox, oy, oth = 50.0, -120.0, 2.0

    if TESTONMARK:
        ox, oy, oth = mx + 1.0, my, mth + math.radians(1.0)
    W10, H10, S10, T10 = int(round(W * 10)), int(round(H * 10)), int(round(s * 10)), int(round(T * 10))
    oname = "w_obj"
    mname = "w_mark_%s_%d_%d_%d" % (L, W10, H10, S10)
    dens = None
    if nominal:
        mu = NOM_MU
        dens = NOM_DENS
        mass = NOM_DENS * area * 1e-6 * T * 1e-3
    obj = object_xml(oname, pieces, ox, oy, oth, T, ocol, mass, mu, dens=dens)
    if nominal:
        # the model world's own build: the slippery spare copy (see model()), and the table at SLIP_MU
        obj += object_xml("w_objs", pieces, SPARE_POS[0] * 1000.0, SPARE_POS[1] * 1000.0, 0.0, T, ocol, mass,
                          SLIP_MU, dens=NOM_DENS, axname="w_objsax")
        obj += object_xml("w_objm", pieces, SPARE_POS2[0] * 1000.0, SPARE_POS2[1] * 1000.0, 0.0, T, ocol, mass,
                          MID_MU, dens=NOM_DENS, axname="w_objmax")

    if TESTCMP:   # the same letter as ONE outline geom, mirrored across x = 0 (or shifted), to compare settling
        hole_attr = (' holes="%s"' % fmt_holes(holes)) if holes else ""
        cx_ = -ox if abs(ox) > 170.0 else (ox + 300.0 if ox < 0 else ox - 300.0)
        obj += ('<body name="w_cmp_%s" pos="%.5f %.5f %.5f" quat="%s"><freejoint/>'
                '<geom type="outline" outline="%s"%s thick="%.4f" z0="%.5f" rgba="%s" mass="%.4f" '
                'friction="%.4f 0.005 0.0001"/></body>'
                % (L, cx_ / 1000.0, oy / 1000.0, (T / 2.0 + 0.5) / 1000.0, quat_z(oth), fmt_ring(P), hole_attr,
                   T / 1000.0, -T / 2000.0, rgba(ocol), mass, mu))

    def other_colour():
        # a second colour for the mark: neither the object's nor the mark's own
        while True:
            k = int(rng.integers(len(PALETTE)))
            if k not in (io, im) and np.linalg.norm(np.subtract(PALETTE[k], ocol)) > 0.3:
                return PALETTE[k]

    # The mark is built from convex pieces (the harness's own patterns, clipped against a letter's sharp corners,
    # once made a degenerate sliver piece that MuJoCo refused): a base layer of the letter's convex parts and,
    # 0.3 mm above it, a top layer of second-colour pieces (stripes / checks / dots) or the border band.
    def mark_geoms(pcs, col):
        return "".join('<geom type="mark" outline="%s" rgba="%s"/>' % (fmt_ring(q), rgba(col)) for q in pcs)

    base, top = "", ""
    if pattern == "solid":
        base = mark_geoms(parts, mcol)
    elif pattern in ("stripes", "checks", "dots"):
        c2 = [(0.95, 0.95, 0.93), (0.1, 0.1, 0.12)][int(rng.integers(2))] if rng.random() < 0.6 else other_colour()
        if np.linalg.norm(np.subtract(c2, ocol)) < 0.3 or np.linalg.norm(np.subtract(c2, mcol)) < 0.3:
            c2 = other_colour()
        period = float(rng.uniform(14.0, 24.0))
        angle = float(rng.uniform(0.0, 180.0))
        base = mark_geoms(parts, mcol)
        # the harness takes at most 240 geoms in a world: keep the pattern coarse enough to stay under ~200
        budget = 200 - len(pieces) - len(parts)
        tp = pattern_pieces(parts, pattern, period, angle)
        while len(tp) > budget and period < 60.0:
            period *= 1.15
            tp = pattern_pieces(parts, pattern, period, angle)
        top = mark_geoms(tp, c2)
    else:   # outlined: a border band, the inside either bare table or filled with a second colour
        b = float(rng.uniform(4.0, 7.0))
        band = mark_geoms(ring_pieces(P, holes, b), mcol)
        if rng.random() < 0.5:
            pattern = "outline+fill"
            base = mark_geoms(parts, jitter(rng, other_colour()))
            top = band
        else:
            base = band
    if top:
        top = '<body name="w_marktop" pos="0 0 0.0003">%s</body>' % top
    mark_xml = '<body name="%s" pos="%.5f %.5f 0" quat="%s">%s%s</body>' % (
        mname, mx / 1000.0, my / 1000.0, quat_z(mth), base, top)

    # a body without geoms that only carries this scene's hidden properties in its name (for whoever reads the logs)
    info_xml = '<body name="w_info_obj_%s_%d_%d_%d_%d_mu%d_g%d_%s" pos="0 0.45 0"/>' % (
        L, W10, H10, S10, T10, int(round(mu * 1000)), int(round(mass * 1000)), pattern.replace("+", "-"))

    scene["mjcf"] = "<mujoco><worldbody>%s%s%s</worldbody></mujoco>" % (mark_xml, obj, info_xml)
    tbl = scene.get("table")
    tbl = dict(tbl) if isinstance(tbl, dict) else {}
    tbl["color"] = list(TABLE_RGB)
    tbl["friction"] = float(max(SLIP_MU if nominal else mu, 0.001))
    scene["table"] = tbl
    return scene


# ----------------------------------------------------------------------------------------------- success
MEMO = {"key": None, "bad": []}


def parse(name, tag):
    parts = name.split("_")
    i = parts.index(tag)
    L = parts[i + 1]
    vals = [int(v) / 10.0 for v in parts[i + 2:i + 6]]
    return L, vals


def body_rings(P, holes, pos, R, z=0.0):
    pos = np.asarray(pos, float)
    R = np.asarray(R, float)

    def tr(r):
        q = np.array([[x, y, z] for x, y in r], float)
        return [tuple(v) for v in (q @ R.T + pos)[:, :2]]

    return tr(P), [tr(hh) for hh in holes]


def success(state):
    try:
        names = list(state.names)
        oname = "w_obj" if "w_obj" in names else None
        iname = next((n for n in names if n.startswith("w_info_obj_")), None)
        mname = next((n for n in names if "_mark_" in n), None)
        if oname is None or mname is None or iname is None:
            return {"ok": False, "error": "bodies not found"}
        L, (W, H, s, T) = parse(iname, "obj")
        P, holes, _, _, _ = letter(L, W, H, s)

        pos = np.asarray(state.pos(oname), float)
        R = np.asarray(state.rot(oname), float)
        start = np.asarray(state.start[oname], float)
        R0 = np.asarray(state.start_rot(oname), float)
        touch = state.touching(oname)
        robot_touch = bool(touch.get("robot", False)) if isinstance(touch, dict) else False
        held = state.held(oname)

        # a new episode (or one where nothing has happened yet): forget earlier violations
        dR = R0.T @ R
        rot_from_start = math.degrees(math.acos(float(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0))))
        untouched = (np.linalg.norm(pos[:2] - start[:2]) < 1.0 and abs(pos[2] - start[2]) < 2.0
                     and rot_from_start < 0.5 and not robot_touch and held is None)
        key = (oname, tuple(np.round(start[:2], 0)))
        if MEMO["key"] != key or untouched:
            MEMO["key"] = key
            MEMO["bad"] = []

        bottom = np.array([[x, y, -T / 2.0] for x, y in P], float) @ R.T + pos
        lowest = float(bottom[:, 2].min())
        if held is not None and "gripped" not in MEMO["bad"]:
            MEMO["bad"].append("gripped")
        if lowest > 5.0 and "lifted" not in MEMO["bad"]:
            MEMO["bad"].append("lifted")

        mpos = np.asarray(state.pos(mname), float)
        mR = np.asarray(state.rot(mname), float)
        cov = raster_cover(body_rings(P, holes, mpos, mR), body_rings(P, holes, pos, R))
        tilt = math.degrees(math.acos(float(np.clip(R[2, 2], -1.0, 1.0))))
        speed = float(state.speed(oname))

        released = not robot_touch
        home = True
        for a in ("left", "right"):
            st = state.arm(a)
            if float(st["opening_mm"]) <= 70.0:
                released = False
            d = np.abs(np.atleast_1d(np.asarray(st["from_start_mm"], float)))
            if np.any(d >= 150.0) or float(st["from_start_deg"]) >= 20.0:
                home = False

        ok = (not MEMO["bad"]) and cov >= 0.95 and tilt < 3.0 and speed < 10.0 and released and home
        return {"ok": bool(ok), "coverage": round(cov, 4), "tilt_deg": round(tilt, 2), "speed_mm_s": round(speed, 1),
                "released": released, "arms_home": home, "violations": list(MEMO["bad"]),
                "lowest_mm": round(lowest, 1)}
    except Exception as e:   # never crash the harness
        return {"ok": False, "error": repr(e)}
