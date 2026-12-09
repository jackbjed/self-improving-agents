"""Text-prompted SAM3 segmentation (the sam3_text service, configs/services.yaml), as
robot.segment(frame, phrase) gives it to programs in simulation and on the real robot. A program
never reaches the service itself: the host calls it.

The image is enlarged to 1008 px on its long side (INTER_CUBIC: small, far objects), segmented with
the text prompt (detections over the service's --conf), and the masks are resized back: at most 6,
best score first. A real model: it can miss the object, return part of it, or another object.
"""

from __future__ import annotations

import io
import urllib.request

import cv2
import numpy as np

from . import services


def segment(img, phrase):
    """-> [(mask (H, W) bool, score)], best first, at most 6."""
    sc = max(1.0, 1008 / max(img.shape[:2]))
    big = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC) if sc > 1 else img
    buf = io.BytesIO()
    np.savez(buf, image=np.ascontiguousarray(big), phrase=str(phrase))
    req = urllib.request.Request(services.url("sam3_text", "/segment"), data=buf.getvalue())
    with urllib.request.urlopen(req, timeout=120) as r:
        z = np.load(io.BytesIO(r.read()))
    out = []
    for mk, score in list(zip(z["masks"], z["scores"]))[:6]:
        if sc > 1:
            mk = (
                cv2.resize(
                    mk.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA
                )
                > 0
            )
        out.append((mk.astype(bool), float(score)))
    return out
