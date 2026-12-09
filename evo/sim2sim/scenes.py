"""Sets of target scenes (RoboDojo's layout files, ep_NN.json): drawn, varied and frozen.

Drawing new ones that the scripted sweeping reference solves, the out-of-distribution variants of a
set, and freezing a set (read-only, with a manifest of its files' hashes that is checked before
every use).

    python -m evo.sim2sim.scenes --out DIR --n 30 --seed 45000
        [--kind test_id|ood_appearance|ood_dimensions|ood_physics|ood_mirrored]

draws a new frozen set from any seed (the kinds as the held-out splits are made; the default is
in-distribution)."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from evo.sim2sim import target
from evo.sim2sim.task import OOD


def panel_files(d, n=None):
    """A set's scenes in their fixed order (the first n)."""
    f = sorted(Path(d).glob("ep_*.json"))
    return f[: int(n)] if n else f


def freeze(d):
    """A set of scenes becomes read-only, with a manifest of its files' hashes."""
    d = Path(d)
    man = [
        dict(file=f.name, sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in panel_files(d)
    ]
    if (d / "panel_manifest.json").exists():
        (d / "panel_manifest.json").chmod(0o644)
    (d / "panel_manifest.json").write_text(json.dumps(man, indent=1))
    for f in d.rglob("*"):
        if f.is_file():
            f.chmod(0o444)
    return man


def checked_panel(d, n=None):
    """The scenes of a frozen set, each checked against the set's manifest -> (files, the set's
    identity)."""
    d = Path(d)
    files = panel_files(d, n)
    want = {m["file"]: m["sha256"] for m in json.loads((d / "panel_manifest.json").read_text())}
    h = hashlib.sha256()
    for f in files:
        got = hashlib.sha256(f.read_bytes()).hexdigest()
        if got != want.get(f.name):
            raise RuntimeError(f"the target scene {f.name} does not match its set's manifest")
        h.update(f.name.encode())
        h.update(got.encode())
    return files, h.hexdigest()[:16]


def copy_frozen(src, dst):
    """A frozen set, copied (scenes and manifest), checked against its manifest before and after,
    and frozen again."""
    files, sid = checked_panel(src)
    Path(dst).mkdir(parents=True)
    for f in files + [Path(src) / "panel_manifest.json"]:
        shutil.copy2(f, Path(dst) / f.name)
    files2, sid2 = checked_panel(dst)
    assert sid2 == sid
    for f in Path(dst).iterdir():
        f.chmod(0o444)
    return files2


def draw(out, n, seed, looks_seed, log=print, ood=False, jobs=12, mirror=False):
    """n scenes, each solved by the sweeping reference in the target, with drawn looks -> their
    files. mirror: every scene mirrored left-right (the brush on the right, the mouth towards -x,
    the cubes on the left)."""
    out = Path(out)
    if not (out / "looks.json").exists():
        cand = int(n * 3) + 6
        # (the reference solves about half of what is drawn: draw more if short)
        for attempt in range(4):
            if out.exists():
                subprocess.run(["chmod", "-R", "u+w", str(out)])
                shutil.rmtree(out)
            r = target.maniskill(
                "evo.sim2sim.sweep_blocks.panel",
                "draw",
                "--n",
                n,
                "--seed",
                seed,
                "--out",
                out,
                "--jobs",
                jobs,
                "--candidates",
                cand,
                *(["--mirror"] if mirror else []),
                timeout=6 * 3600,
            )
            if r.returncode == 0 and len(panel_files(out)) >= n:
                break
            log(
                f"  {out.name}: {len(panel_files(out))} of {n} shown solvable among {cand} drawn; "
                "drawing more"
            )
            cand = int(cand * 1.6)
        else:
            raise RuntimeError(
                f"{out.name}: only {len(panel_files(out))} of {n} scenes were shown solvable (of "
                f"{cand} drawn): {r.stderr[-400:]}"
            )
        r = target.maniskill(
            "evo.sim2sim.sweep_blocks.looks",
            "--panel",
            out,
            "--seed",
            looks_seed,
            *(["--ood"] if ood else []),
        )
        if r.returncode != 0:
            raise RuntimeError("the looks failed: " + r.stderr[-400:])
        log(f"  {out.name}: {n} scenes shown solvable (of {cand} drawn)")
    return panel_files(out, n)


VARIANT_KEYS = ("cube_scale", "cube_mass_scale", "cube_friction_scale", "table_friction")


def variant(files, out, change, log=print):
    """An out-of-distribution split: each scene with ONE kind of change of physics or size (the
    reference is run on the changed scenes and its outcome recorded; no scene is dropped for it)."""
    other = sorted(set(change) - set(VARIANT_KEYS))
    if other:  # (a change this function does not make must not pass as made)
        raise ValueError(f"variant() does not make the change(s) {other}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(files):
        L = json.loads(Path(f).read_text())
        V = dict(change)
        if V.get("cube_scale"):
            for o in L["Rigid"]["small_cube"]:
                o["default_pos"][2] += 0.00962 * (float(V["cube_scale"]) - 1.0)
        if V.get("cube_mass_scale"):
            for o in L["Rigid"]["small_cube"]:
                o["physics"]["mass"] = float(o["physics"].get("mass", 0.03)) * float(
                    V["cube_mass_scale"]
                )
        L["Variant"] = V
        (out / f"ep_{i:02d}.json").write_text(json.dumps(L))
    r = target.maniskill(
        "evo.sim2sim.sweep_blocks.panel", "verify", "--panel", out, "--jobs", 10, timeout=3 * 3600
    )
    log(
        f"  {out.name}: the reference on the changed scenes: "
        f"{(r.stdout.strip().splitlines() or ['?'])[-1]}"
    )
    return panel_files(out)


def draw_split(T, name, k, cfg, log=print):
    """One out-of-distribution test split, by its kind of change (task.OOD). k: its place among the
    OOD splits (its seeds)."""
    change, n, seed = OOD[name], cfg["splits"][name], cfg["seeds"]["ood"] + 10 * k
    if change.get("looks") == "ood":
        return draw(T / name, n, seed, seed + 1, log, ood=True)
    # (drawn like the in-distribution scenes, mirrored, each shown solvable)
    if change.get("mirror"):
        return draw(T / name, n, seed, seed + 1, log, mirror=True)
    base = draw(T / (name + "_base"), n, seed, seed + 1, log)
    return variant(base, T / name, change, log)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--kind", default="test_id", choices=["test_id", *OOD])
    a = ap.parse_args()
    out, change = Path(a.out), OOD.get(a.kind, {})
    if change.get("looks") or change.get("mirror") or a.kind == "test_id":
        draw(
            out,
            a.n,
            a.seed,
            a.seed + 1,
            ood=bool(change.get("looks")),
            mirror=bool(change.get("mirror")),
        )
    else:
        variant(draw(out.with_name(out.name + "_base"), a.n, a.seed, a.seed + 1), out, change)
    print(f"{len(panel_files(out))} scenes, frozen: {len(freeze(out))}")


if __name__ == "__main__":
    main()
