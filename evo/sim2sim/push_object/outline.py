"""Flat things of ANY outline in a practice world (MuJoCo): two geom types that a world file may write and that the harness
turns into plain MuJoCo geoms before the scene is built (expand(), called from evo.sim2sim.mj via hooks.apply).

    <geom type="outline" outline="x y x y ..." [holes="x y ...; x y ..."] thick="0.025" [z0="0"] .../>
        a rigid flat piece: the polygon `outline` (metres, in the frame of the body it is in; any simple polygon, curves as
        many short edges) minus the polygons `holes`, from z0 up to z0 + thick. Its collision follows the outline: the
        polygon is cut into triangles (ear clipping, the holes joined to the outline by bridges) and every triangle is
        one convex prism. The pieces cover the polygon EXACTLY (their areas are checked to add up to its area); a curve is
        as fine as the edges it is given with. The other attributes (rgba, material, density or mass, friction, condim,
        solref, solimp, margin, contype, conaffinity, class) go to every piece; a mass is shared out by area.
    <geom type="mark" outline="..." [holes="..."] rgba="r g b a" [pattern="stripes" | "checks" | "dots"] [rgba2="r g b a"]
          [period="0.016"] [angle="0"]/>
        a mark of that outline that is only SEEN: a film MARK_Z above the surface it lies on (z = 0 of its frame), which
        touches nothing (contype = conaffinity = 0). With a pattern, a second colour is laid over it in stripes, checks
        (both cut exactly to the outline) or dots, `period` apart, turned by `angle` degrees.

Nothing here reads a file or knows a task: the outlines are the world author's own numbers."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np

MARK_Z, MARK_THICK, PATTERN_THICK = 0.0002, 0.0005, 0.0002
MAX_POINTS, MAX_PIECES = 400, 2500
PASS = (
    "rgba",
    "material",
    "density",
    "friction",
    "condim",
    "solref",
    "solimp",
    "margin",
    "contype",
    "conaffinity",
    "class",
    "group",
)


class OutlineError(Exception):
    pass


def _ring(s, what):
    v = [float(x) for x in str(s).replace(",", " ").split()]
    if len(v) < 6 or len(v) % 2:
        raise OutlineError(f"{what}: an outline is at least three points, 'x y x y ...'")
    P = np.array(v, float).reshape(-1, 2)
    if not np.all(np.isfinite(P)) or len(P) > MAX_POINTS:
        raise OutlineError(f"{what}: at most {MAX_POINTS} finite points")
    keep = [i for i in range(len(P)) if np.linalg.norm(P[i] - P[i - 1]) > 1e-7]
    return P[keep]


def _area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _crosses(p, q, a, b):
    """Do the open segments pq and ab cross (touching at an end does not count)?"""
    d1, d2, d3, d4 = _cross(a, b, p), _cross(a, b, q), _cross(p, q, a), _cross(p, q, b)
    return (d1 * d2 < -1e-18) and (d3 * d4 < -1e-18)


def _in_tri(p, a, b, c):
    d1, d2, d3 = _cross(a, b, p), _cross(b, c, p), _cross(c, a, p)
    return d1 > 1e-15 and d2 > 1e-15 and d3 > 1e-15


def triangulate(outer, holes=()):
    """A simple polygon with holes -> triangles ((3, 2) arrays, counter-clockwise) that cover it exactly."""
    outer = np.asarray(outer, float)
    outer = outer if _area(outer) > 0 else outer[::-1]
    holes = [
        np.asarray(h, float) if _area(np.asarray(h, float)) < 0 else np.asarray(h, float)[::-1]
        for h in holes
    ]
    want = _area(outer) + sum(_area(h) for h in holes)
    poly = [tuple(p) for p in outer]
    for h in sorted(
        holes, key=lambda h: -h[:, 0].max()
    ):  # join each hole to the outline by a bridge that crosses nothing
        j = int(np.argmax(h[:, 0]))
        m = h[j]
        edges = [(poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly))] + [
            (tuple(g[i]), tuple(g[(i + 1) % len(g)])) for g in holes for i in range(len(g))
        ]
        for i in sorted(
            range(len(poly)), key=lambda i: (poly[i][0] - m[0]) ** 2 + (poly[i][1] - m[1]) ** 2
        ):
            if not any(_crosses(m, poly[i], a, b) for a, b in edges):
                poly = (
                    poly[: i + 1]
                    + [tuple(p) for p in np.roll(h, -j, 0)]
                    + [tuple(m), poly[i]]
                    + poly[i + 1 :]
                )
                break
        else:
            raise OutlineError(
                "a hole could not be joined to the outline: is it inside it, and are both simple polygons?"
            )
    tris, idx, guard = [], list(range(len(poly))), 0
    while len(idx) > 3:
        guard += 1
        if guard > 20000:
            raise OutlineError(
                "the outline could not be cut into triangles: is it a simple polygon (no edge crossing another)?"
            )
        for k in range(len(idx)):
            a, b, c = poly[idx[k - 1]], poly[idx[k]], poly[idx[(k + 1) % len(idx)]]
            if _cross(a, b, c) <= 1e-15:
                if (
                    abs(_cross(a, b, c)) <= 1e-15 and len(idx) > 3
                ):  # (a point on a straight edge, or a bridge's fold: nothing to cut)
                    idx.pop(k)
                    break
                continue
            if any(_in_tri(poly[i], a, b, c) for i in idx if poly[i] not in (a, b, c)):
                continue
            tris.append(np.array([a, b, c]))
            idx.pop(k)
            break
        else:
            raise OutlineError(
                "the outline could not be cut into triangles: is it a simple polygon (no edge crossing another)?"
            )
    if _cross(poly[idx[0]], poly[idx[1]], poly[idx[2]]) > 1e-15:
        tris.append(np.array([poly[i] for i in idx]))
    got = sum(_area(t) for t in tris)
    if abs(got - want) > 1e-6 * max(abs(want), 1e-9) + 1e-12:
        raise OutlineError(
            f"the pieces cover {got * 1e6:.1f} mm2 of an outline of {want * 1e6:.1f} mm2: is it a simple polygon with its holes inside?"
        )
    return tris


def clip(P, a, n):
    """The part of the convex polygon P on the side of the line through a where (p - a) . n <= 0."""
    out = []
    for i in range(len(P)):
        p, q = P[i], P[(i + 1) % len(P)]
        dp, dq = float((p - a) @ n), float((q - a) @ n)
        if dp <= 0:
            out.append(p)
        if dp * dq < 0:
            out.append(p + (q - p) * dp / (dp - dq))
    return np.array(out) if len(out) >= 3 and abs(_area(np.array(out))) > 1e-10 else None


def _prism(asset, parent, at, name, poly, z0, z1, attrs):
    v = " ".join(f"{x:.6f} {y:.6f} {z:.6f}" for z in (z0, z1) for x, y in poly)
    ET.SubElement(asset, "mesh", name=name, vertex=v)
    g = ET.Element("geom", dict(attrs, type="mesh", mesh=name, pos="0 0 0"))
    parent.insert(at, g)
    return g


def expand(world, asset):
    """Replace every <geom type="outline"> and <geom type="mark"> under the world's <worldbody> by plain geoms (meshes of
    convex pieces, added to `asset`). -> the number of pieces made."""
    n = [0]
    for parent in list(world.iter()):
        for g in [
            c for c in list(parent) if c.tag == "geom" and c.get("type") in ("outline", "mark")
        ]:
            kind = g.get("type")
            what = f'geom "{g.get("name") or kind}"'
            for bad in ("pos", "quat", "euler", "axisangle", "size", "fromto", "zaxis", "xyaxes"):
                if g.get(bad) is not None:
                    raise OutlineError(
                        f"{what}: an {kind} has no {bad} (its outline is given in the frame of the body it is in; turn or move that body)"
                    )
            if g.get("outline") is None:
                raise OutlineError(f'{what}: outline="x y x y ..." is missing')
            outer = _ring(g.get("outline"), what)
            holes = [
                _ring(h, what + " hole") for h in (g.get("holes") or "").split(";") if h.strip()
            ]
            tris = triangulate(outer, holes)
            at = list(parent).index(g)
            parent.remove(g)
            attrs = {k: g.get(k) for k in PASS if g.get(k) is not None}
            total = sum(_area(t) for t in tris)
            if kind == "outline":
                try:
                    thick = float(g.get("thick"))
                    z0 = float(g.get("z0") or 0.0)
                except (TypeError, ValueError):
                    raise OutlineError(f'{what}: thick="..." (metres) is missing')
                if not 0.001 <= thick <= 0.3:
                    raise OutlineError(f"{what}: thick from 0.001 to 0.3 m")
                for t in tris:
                    a = dict(attrs)
                    if g.get("mass") is not None:
                        a["mass"] = f"{float(g.get('mass')) * _area(t) / total:.9f}"
                    if g.get("name"):
                        a["name"] = f"{g.get('name')}_{n[0]}"
                    _prism(asset, parent, at, f"w__piece_{n[0]}", t, z0, z0 + thick, a)
                    at += 1
                    n[0] += 1
            else:
                film = dict(contype="0", conaffinity="0", density="1")
                for k in ("rgba", "material", "group"):
                    if g.get(k) is not None:
                        film[k] = g.get(k)
                for t in tris:
                    _prism(
                        asset, parent, at, f"w__piece_{n[0]}", t, MARK_Z, MARK_Z + MARK_THICK, film
                    )
                    at += 1
                    n[0] += 1
                pat = g.get("pattern")
                if pat:
                    if pat not in ("stripes", "checks", "dots"):
                        raise OutlineError(f'{what}: pattern is "stripes", "checks" or "dots"')
                    per = float(g.get("period") or 0.016)
                    ang = math.radians(float(g.get("angle") or 0.0))
                    if not 0.004 <= per <= 0.2:
                        raise OutlineError(f"{what}: period from 0.004 to 0.2 m")
                    u, w = (
                        np.array([math.cos(ang), math.sin(ang)]),
                        np.array([-math.sin(ang), math.cos(ang)]),
                    )
                    two = dict(film, rgba=g.get("rgba2") or "1 1 1 1")
                    two.pop("material", None)
                    zp = MARK_Z + MARK_THICK
                    for t in tris:
                        ku = range(
                            int(math.floor((t @ u).min() / per)) - 1,
                            int(math.ceil((t @ u).max() / per)) + 1,
                        )
                        kw = range(
                            int(math.floor((t @ w).min() / per)) - 1,
                            int(math.ceil((t @ w).max() / per)) + 1,
                        )
                        if pat == "dots":
                            for i in ku:
                                for j in kw:
                                    c = u * (i + 0.5) * per + w * (j + 0.5) * per
                                    if _in_tri(c, *t):
                                        ET.SubElement(
                                            parent,
                                            "geom",
                                            dict(
                                                two,
                                                type="cylinder",
                                                size=f"{0.3 * per:.5f} {PATTERN_THICK / 2:.5f}",
                                                pos=f"{c[0]:.6f} {c[1]:.6f} {zp + PATTERN_THICK / 2:.6f}",
                                            ),
                                        )
                                        n[0] += 1
                            continue
                        for i in ku:
                            band = clip(t, u * i * per, -u)
                            band = clip(band, u * (i + 0.5) * per, u) if band is not None else None
                            cells = [(band, 0)] if pat == "stripes" else []
                            if pat == "checks":
                                for half in (
                                    0,
                                    1,
                                ):  # the first half of the period along u, then the second
                                    b = clip(t, u * (i + 0.5 * half) * per, -u)
                                    b = (
                                        clip(b, u * (i + 0.5 * half + 0.5) * per, u)
                                        if b is not None
                                        else None
                                    )
                                    if b is None:
                                        continue
                                    for j in kw:
                                        c = clip(b, w * (j + 0.5 * half) * per, -w)
                                        c = (
                                            clip(c, w * (j + 0.5 * half + 0.5) * per, w)
                                            if c is not None
                                            else None
                                        )
                                        cells.append((c, 0))
                            for c, _ in cells:
                                if c is not None:
                                    _prism(
                                        asset,
                                        parent,
                                        len(list(parent)),
                                        f"w__piece_{n[0]}",
                                        c,
                                        zp,
                                        zp + PATTERN_THICK,
                                        two,
                                    )
                                    n[0] += 1
            if n[0] > MAX_PIECES:
                raise OutlineError(
                    f"too many pieces (more than {MAX_PIECES}): fewer points on the outlines, or a larger pattern period"
                )
    return n[0]
