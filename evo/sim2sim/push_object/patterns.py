"""The marked area's looks: a picture of the letter in two colours and one pattern, laid flat on the table. Only seen:
the area has no shape that anything could touch (env.py gives it no collision shape). Also the objects' own colours.

    picture(o, look) -> (image (h, w, 3) uint8 RGB, (x0, y0, x1, y1) mm: the letter-frame box the image covers)
    PATTERNS / COLOURS: the development sets; OOD_PATTERNS / OOD_COLOURS: only in the out-of-distribution appearance suite

A look: {"pattern": name, "rgb": [r, g, b] 0..1 (the main colour), "rgb2": [r, g, b] (the pattern's second colour),
         "period_mm": the pattern's period, "angle_deg": its direction in the letter's frame}"""

from __future__ import annotations

import math

import cv2
import numpy as np

from evo.sim2sim.push_object import letters

PX_MM = 4.0
COLOURS = dict(
    red=(0.80, 0.13, 0.12),
    green=(0.12, 0.60, 0.22),
    blue=(0.12, 0.30, 0.80),
    yellow=(0.93, 0.80, 0.12),
    purple=(0.50, 0.20, 0.68),
    orange=(0.95, 0.48, 0.08),
)
OOD_COLOURS = dict(
    cyan=(0.10, 0.75, 0.80),
    pink=(0.95, 0.45, 0.70),
    white=(0.93, 0.93, 0.93),
    black=(0.07, 0.07, 0.08),
    lime=(0.60, 0.88, 0.15),
)
PATTERNS = ("solid", "stripes", "checks", "dots", "outline")
OOD_PATTERNS = ("hatch", "rings", "gradient", "zigzag")
# the object's own colours (a palette of its own: greys and muted colours; always chosen away from the area's colours)
OBJECT_COLOURS = dict(
    grey=(0.55, 0.55, 0.57),
    dark=(0.20, 0.21, 0.24),
    light=(0.88, 0.87, 0.84),
    teal=(0.10, 0.45, 0.47),
    maroon=(0.45, 0.10, 0.16),
    navy=(0.10, 0.14, 0.38),
    olive=(0.42, 0.44, 0.14),
    salmon=(0.90, 0.55, 0.45),
)


def second_colour(rgb, rng=None, u=None):
    """A second colour for a pattern: the main colour made clearly lighter or clearly darker."""
    c = np.asarray(rgb, float)
    u = float(rng.uniform(0, 1) if u is None else u)
    lum = float(c @ [0.30, 0.59, 0.11])
    lighter = lum < 0.45 if abs(lum - 0.45) > 0.12 else u < 0.5
    out = c + (1 - c) * 0.62 if lighter else c * 0.38
    return [round(float(v), 3) for v in out]


def distance(a, b):
    return float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)))


def picture(o, look):
    P = letters.parts(o)
    allp = np.vstack(P)
    x0, y0 = np.floor(allp.min(0)) - 1.0
    x1, y1 = np.ceil(allp.max(0)) + 1.0
    w, h = int(round((x1 - x0) * PX_MM)), int(round((y1 - y0) * PX_MM))
    c1 = np.asarray(look["rgb"], float)
    c2 = np.asarray(look.get("rgb2") or second_colour(look["rgb"], u=0.0), float)
    per = float(look.get("period_mm", 18.0))
    ang = math.radians(float(look.get("angle_deg", 0.0)))
    uu, vv = np.meshgrid(
        (np.arange(w) + 0.5) / PX_MM + x0, y1 - (np.arange(h) + 0.5) / PX_MM
    )  # letter-frame mm of every pixel (row 0 = the top)
    a = uu * math.cos(ang) + vv * math.sin(ang)
    b = -uu * math.sin(ang) + vv * math.cos(ang)
    kind = look["pattern"]
    if kind == "solid":
        m = np.zeros((h, w), bool)
    elif kind == "stripes":
        m = np.mod(a, per) < per / 2
    elif kind == "checks":
        m = (np.mod(a, per) < per / 2) ^ (np.mod(b, per) < per / 2)
    elif kind == "dots":
        m = (np.mod(a, per) - per / 2) ** 2 + (np.mod(b, per) - per / 2) ** 2 < (0.30 * per) ** 2
    elif kind == "outline":  # the letter's edge in the second colour, a band inside it
        mask = np.zeros((h, w), np.uint8)
        for Q in P:
            cv2.fillConvexPoly(mask, np.round((Q - [x0, y1]) * [PX_MM, -PX_MM]).astype(np.int32), 1)
        k = int(round(0.22 * float(o["stroke"]) * PX_MM)) * 2 + 1
        m = (mask > 0) & (cv2.erode(mask, np.ones((k, k), np.uint8)) == 0)
    elif kind == "hatch":  # thin crossing lines
        m = (np.mod(a + b, per) < 0.22 * per) | (np.mod(a - b, per) < 0.22 * per)
    elif kind == "rings":
        m = np.mod(np.hypot(uu, vv), per) < per / 2
    elif kind == "zigzag":
        m = np.mod(a + np.abs(np.mod(b, per) - per / 2), per) < per / 2
    elif kind == "gradient":
        t = np.clip((a - a.min()) / (a.max() - a.min() + 1e-9), 0, 1)[..., None]
        img = c1 * (1 - t) + c2 * t
        return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), (
            float(x0),
            float(y0),
            float(x1),
            float(y1),
        )
    else:
        raise KeyError(kind)
    img = np.where(m[..., None], c2, c1)
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), (
        float(x0),
        float(y0),
        float(x1),
        float(y1),
    )
