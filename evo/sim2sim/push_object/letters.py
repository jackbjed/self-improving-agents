"""The letters of push_object as flat shapes: each one a set of CONVEX parts that touch but do not overlap (so that mass
and centre of mass follow from area x thickness x density), in the letter's own frame. No simulator here.

A letter is drawn in a box `width` x `height` (mm) with strokes `stroke` wide; its frame's origin is its centre of mass,
its x axis the letter's left-to-right, its y axis the letter's bottom-to-top (so a letter at yaw 0 reads upright seen
from above with +y up, as the head camera shows the table).

    make(letter, height, aspect, stroke, thick) -> a letter's description (dict; everything below takes it)
    parts(o)             the convex parts, each (n, 2) mm, counter-clockwise, about the centre of mass
    area_mm2(o), mass_kg(o, density), volume_m3(o)
    outline_points(o)    every part's corners, (m, 2) mm
    placed(o, xy, yaw)   the parts at a pose on the table
    coverage(parts_a, parts_b)   the share of b's area that a covers (both lists of polygons in one frame)"""

from __future__ import annotations

import math

import cv2
import numpy as np

# width / height of each letter's box before the scene's own jitter
ASPECT = dict(
    T=0.86, L=0.70, U=0.80, H=0.80, A=1.00, E=0.70, F=0.70, C=0.76, V=0.92, S=0.72, O=0.80
)
# stroke / height (the slanted letters need thinner strokes for their inner corner to stay open)
STROKE = dict(
    T=0.26, L=0.26, U=0.26, H=0.26, A=0.20, E=0.22, F=0.24, C=0.26, V=0.22, S=0.19, O=0.24
)
# how many times a letter looks the same in one full turn (2: it is the same turned by 180 degrees)
SYMMETRY = dict(T=1, L=1, U=1, H=2, A=1, E=1, F=1, C=1, V=1, S=2, O=2)
LETTERS = tuple(ASPECT)
RASTER_MM = 0.25  # the grid coverage() counts on


def _rect(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def _raw_parts(letter, W, H, t):
    """The parts in the letter's box: x from -W/2 to W/2, y from 0 to H."""
    w = W / 2
    if letter == "T":
        return [_rect(-w, H - t, w, H), _rect(-t / 2, 0, t / 2, H - t)]
    if letter == "L":
        return [_rect(-w, 0, -w + t, H), _rect(-w + t, 0, w, t)]
    if letter == "U":
        return [_rect(-w, 0, -w + t, H), _rect(w - t, 0, w, H), _rect(-w + t, 0, w - t, t)]
    if letter == "H":
        return [
            _rect(-w, 0, -w + t, H),
            _rect(w - t, 0, w, H),
            _rect(-w + t, H / 2 - t / 2, w - t, H / 2 + t / 2),
        ]
    if letter == "E":
        return [
            _rect(-w, 0, -w + t, H),
            _rect(-w + t, 0, w, t),
            _rect(-w + t, H - t, w, H),
            _rect(-w + t, H / 2 - t / 2, w - 0.18 * W, H / 2 + t / 2),
        ]
    if letter == "F":
        return [
            _rect(-w, 0, -w + t, H),
            _rect(-w + t, H - t, w, H),
            _rect(-w + t, H / 2 - t / 2, w - 0.18 * W, H / 2 + t / 2),
        ]
    if letter == "C":
        return [_rect(-w, 0, -w + t, H), _rect(-w + t, 0, w, t), _rect(-w + t, H - t, w, H)]
    if letter == "O":
        return [
            _rect(-w, 0, -w + t, H),
            _rect(w - t, 0, w, H),
            _rect(-w + t, 0, w - t, t),
            _rect(-w + t, H - t, w - t, H),
        ]
    if letter == "S":
        m0, m1 = H / 2 - t / 2, H / 2 + t / 2
        return [
            _rect(-w, 0, w, t),
            _rect(-w, m0, w, m1),
            _rect(-w, H - t, w, H),
            _rect(w - t, t, w, m0),
            _rect(-w, m1, -w + t, H - t),
        ]
    if letter in ("A", "V"):
        # two legs that meet on the letter's centre line; a leg's stroke measured across it is t
        th = math.atan2(H, w)  # a leg's slope
        tx = t / math.sin(th)  # the stroke's width along x
        drop = tx * H / w  # how far below the apex the inner edges meet
        left = np.array([[-w, 0], [-w + tx, 0], [0, H - drop], [0, H]], float)
        right = np.array([[w - tx, 0], [w, 0], [0, H], [0, H - drop]], float)
        if letter == "V":  # an A without its bar, upside down
            flip = lambda P: (P * [1, -1] + [0, H])[::-1]
            return [flip(left), flip(right)]
        yb = 0.20 * H  # the bar: between the legs' inner edges
        assert yb + t < H - drop - 2.0, "the A's stroke is too thick for its bar"
        xi = lambda y: (w - tx) * (1 - y / (H - drop))  # the right leg's inner edge at height y
        bar = np.array(
            [[-xi(yb), yb], [xi(yb), yb], [xi(yb + t), yb + t], [-xi(yb + t), yb + t]], float
        )
        return [left, right, bar]
    raise KeyError(letter)


def _poly_area_centroid(P):
    x, y = P[:, 0], P[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    c = x * y1 - x1 * y
    a = c.sum() / 2
    return a, np.array([((x + x1) * c).sum(), ((y + y1) * c).sum()]) / (6 * a)


def make(letter, height, aspect=None, stroke=None, thick=25.0):
    """-> {"letter", "height", "width", "stroke", "thick"} (mm): the numbers a scene file keeps."""
    a = float(ASPECT[letter] if aspect is None else aspect)
    return dict(
        letter=letter,
        height=round(float(height), 2),
        width=round(float(height) * a, 2),
        stroke=round(float(STROKE[letter] * height if stroke is None else stroke), 2),
        thick=round(float(thick), 2),
    )


def parts(o):
    """The convex parts (each (n, 2) mm, counter-clockwise) about the letter's centre of mass."""
    raw = _raw_parts(o["letter"], float(o["width"]), float(o["height"]), float(o["stroke"]))
    ac = [_poly_area_centroid(P) for P in raw]
    A = sum(a for a, _ in ac)
    c = sum(a * g for a, g in ac) / A
    out = []
    for P, (a, _) in zip(raw, ac):
        assert a > 0, "a part is not counter-clockwise"
        out.append(P - c)
    return out


def area_mm2(o):
    return float(sum(_poly_area_centroid(P)[0] for P in parts(o)))


def volume_m3(o):
    return area_mm2(o) * float(o["thick"]) * 1e-9


def mass_kg(o, density):
    return volume_m3(o) * float(density)


def outline_points(o):
    return np.vstack(parts(o))


def radius_mm(o):
    """The farthest corner from the centre of mass."""
    return float(np.linalg.norm(outline_points(o), axis=1).max())


def rot2(deg):
    a = math.radians(float(deg))
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def placed(o, xy_mm, yaw_deg):
    """The parts at a pose on the table (the centre of mass at xy, the letter turned by yaw about the vertical)."""
    R = rot2(yaw_deg)
    p = np.asarray(xy_mm, float)
    return [P @ R.T + p for P in parts(o)]


def turn_between(o, yaw_from, yaw_to):
    """The smallest turn (degrees, signed) that takes the letter from one yaw to a pose that LOOKS like the other."""
    step = 360.0 / SYMMETRY[o["letter"]]
    d = (float(yaw_to) - float(yaw_from)) % step
    return d - step if d > step / 2 else d


def _raster(polys, x0, y0, n, m, res):
    img = np.zeros((m, n), np.uint8)
    for P in polys:
        q = np.round((np.asarray(P, float) - [x0, y0]) / res * 16).astype(
            np.int32
        )  # (4 fractional bits)
        cv2.fillConvexPoly(img, q, 1, lineType=cv2.LINE_8, shift=4)
    return img


def coverage(parts_a, parts_b, res=RASTER_MM):
    """The share of b's area (a list of convex polygons, mm) that a's polygons cover, counted on a grid of `res` mm."""
    B = np.vstack(parts_b)
    x0, y0 = B.min(0) - 2 * res
    x1, y1 = B.max(0) + 2 * res
    n, m = int(math.ceil((x1 - x0) / res)), int(math.ceil((y1 - y0) / res))
    b = _raster(parts_b, x0, y0, n, m, res)
    a = _raster(parts_a, x0, y0, n, m, res)
    nb = int(b.sum())
    return float((a & b).sum()) / nb if nb else 0.0


def edge_points(polys, every=2.0):
    """Points along every polygon's edges, `every` mm apart (corners included)."""
    out = []
    for P in polys:
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]
            n = max(1, int(math.ceil(float(np.linalg.norm(b - a)) / every)))
            out += [a + (b - a) * k / n for k in range(n)]
    return np.array(out)


def inside(polys, p):
    """Is the point inside (or on the edge of) any of the convex polygons?"""
    for P in polys:
        d = np.roll(P, -1, 0) - P
        v = np.asarray(p, float) - P
        if np.all(d[:, 0] * v[:, 1] - d[:, 1] * v[:, 0] >= -1e-9):
            return True
    return False


def inside_by(polys, p, margin):
    """Is the point inside the footprint AND at least `margin` from its outline (the point and eight points around it are inside)?"""
    p = np.asarray(p, float)
    return inside(polys, p) and all(
        inside(polys, p + margin * np.array([math.cos(a), math.sin(a)]))
        for a in np.arange(8) * math.pi / 4
    )
