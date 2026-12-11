"""The files the simulator loads for a push_object scene: the object's convex parts (prisms: collision pieces and picture
alike) and the marked area's picture (a flat sheet in the letter's shape, with its pattern as a texture). Written once
per distinct shape and look into a cache folder, each under a name made of what it was built from, so that the same
scene always loads the same files. Runs in the ManiSkill environment (trimesh).

    PUSH_OBJECT_CACHE   the cache folder (default: <system temp>/push_object_cache_<uid>; importing evo.world_model sets
                        it to runs/cache/push_object)"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from evo.sim2sim.push_object import GENERATOR_VERSION, letters, patterns


def cache():
    d = Path(
        os.environ.get("PUSH_OBJECT_CACHE")
        or Path(tempfile.gettempdir()) / f"push_object_cache_{os.getuid()}"
    )
    d.mkdir(parents=True, exist_ok=True)
    return d


def _made(key, build):
    d = cache() / key
    if not (d / "done.json").exists():
        tmp = Path(tempfile.mkdtemp(prefix=key + ".", dir=cache()))
        try:
            meta = build(tmp)
            (tmp / "done.json").write_text(json.dumps(meta))
            try:
                tmp.rename(d)
            except OSError:  # (another process made it meanwhile)
                pass
        finally:
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
    return d


def _key(prefix, what):
    return (
        prefix
        + hashlib.sha256(
            json.dumps([GENERATOR_VERSION, what], sort_keys=True).encode()
        ).hexdigest()[:20]
    )


def shape_key(o):
    return {
        k: (o[k] if k == "letter" else round(float(o[k]), 2))
        for k in ("letter", "height", "width", "stroke", "thick")
    }


def prism_vertices(o):
    """Each convex part as a prism's corners (n, 3) metres, the body's frame: the centre of mass in x and y, mid-thickness in z."""
    h = float(o["thick"]) / 2000.0
    return [
        np.vstack(
            [
                np.column_stack([P / 1000.0, np.full(len(P), -h)]),
                np.column_stack([P / 1000.0, np.full(len(P), h)]),
            ]
        )
        for P in letters.parts(o)
    ]


def object_files(o):
    """-> the files of the object's convex parts."""

    def build(tmp):
        import trimesh
        from scipy.spatial import ConvexHull

        V = prism_vertices(o)
        for i, v in enumerate(V):
            m = trimesh.Trimesh(vertices=v, faces=ConvexHull(v).simplices, process=True)
            m.fix_normals()
            m.export(tmp / f"part_{i:02d}.obj")
        return dict(shape=shape_key(o), parts=len(V))

    return sorted(_made(_key("obj_", shape_key(o)), build).glob("part_*.obj"))


def area_file(o, look):
    """-> the marked area's picture: a flat sheet (z = 0, facing up) in the letter's shape, textured with its pattern."""
    lk = {k: look[k] for k in sorted(look)}

    def build(tmp):
        import trimesh
        from PIL import Image

        img, (x0, y0, x1, y1) = patterns.picture(o, look)
        V, F, UV = [], [], []
        for P in letters.parts(o):
            n0 = len(V)
            for x, y in P:
                V.append([x / 1000.0, y / 1000.0, 0.0])
                UV.append([(x - x0) / (x1 - x0), (y - y0) / (y1 - y0)])
            F += [[n0, n0 + i, n0 + i + 1] for i in range(1, len(P) - 1)]
        mat = trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.fromarray(img), metallicFactor=0.0, roughnessFactor=0.9
        )
        m = trimesh.Trimesh(
            vertices=np.array(V),
            faces=np.array(F),
            visual=trimesh.visual.TextureVisuals(uv=np.array(UV), material=mat),
            process=False,
        )
        m.export(tmp / "area.glb")
        Image.fromarray(img).save(tmp / "area.png")
        return dict(shape=shape_key(o), look=lk)

    return _made(_key("area_", [shape_key(o), lk]), build) / "area.glb"
