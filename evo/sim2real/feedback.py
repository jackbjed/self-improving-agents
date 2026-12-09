"""Recorded real-robot episodes as a feedback pack for the next development session (claude.py
--feedback PACK).

    python -m evo.sim2real.feedback --manifest PACK/manifest.json [--root DIR]

manifest.json (written by the operator; the pack is written next to it):
    {"episodes": [
        {"name": "R1", "run": "<a run directory of evo.sim2real.real.run>", "version": 38}, ...],
     "cameras": {"scene": [W, H, fx, fy, cx, cy], "left_wrist": [...]}}
    ("cameras" is optional: for a depth recording's frames)

The pack gives the episodes as they were recorded, with a guide to reading them (prompts/guide.md)
and nothing about why an episode went as it did: no description of the rig's behaviour. Per episode,
in PACK/<name>/:
    episode.json   the operator's verdict and note, whether they intervened, the robot time, how the
                   program ended, its moves until contact as it saw them, its looks, the names of
                   the images
    output.txt     what the program printed and every command with its result and the arm's MEASURED
                   tool position
    program.py     the program that ran
    images/        each look's colour image, the same with the pixels WITHOUT depth marked, its
                   depth as a picture, the images the program handed over with robot.show, and
                   frames of the two videos (or, with a depth recording, its frames as further
                   looks)
    depth/         each look's depth as the camera gave it (16-bit PNG, mm, 0 = no depth)
The runs are not changed: the pack holds copies. An episode the operator stopped (no result.json)
goes in without a verdict.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

GUIDE = Path(__file__).resolve().parent / "prompts" / "guide.md"
VIDEO_FRAMES = 8  # per camera, evenly over the episode, the last one included
MOVE = re.compile(
    r"# t=\s*([\d.]+) move\('left', \(([-\d., ]+)\), .*?(, True)?\) -> (.*?) \| left tool "
    r"\(([-\d., ]+)\)"
)
# mm: the colours of a look's depth picture
DEPTH_RANGE = {"scene": (600, 1600), "left_wrist": (250, 500)}


def _nodepth(rgb, depth):
    out = rgb.copy()
    # (BGR: magenta)
    out[depth == 0] = (0.35 * out[depth == 0] + 0.65 * np.array([255, 0, 255])).astype(np.uint8)
    return out


def _depth_picture(dep, cam):
    """A look's depth as a picture: near = red, far = blue over DEPTH_RANGE (clipped), no depth =
    black; the scale on top."""
    lo, hi = DEPTH_RANGE.get(cam, (250, 1600))
    x = np.clip((dep.astype(np.float32) - lo) / (hi - lo), 0, 1)
    out = cv2.applyColorMap((255 * (1 - x)).astype(np.uint8), cv2.COLORMAP_TURBO)
    out[dep == 0] = 0
    out[:14] = cv2.applyColorMap(
        np.tile(np.linspace(255, 0, out.shape[1]).astype(np.uint8), (14, 1)), cv2.COLORMAP_TURBO
    )
    for k in range(5):
        cv2.putText(
            out,
            f"{lo + (hi - lo) * k / 4:.0f} mm",
            (min(int(k / 4 * (out.shape[1] - 1)), out.shape[1] - 62), 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return out


def _look(out, base, cam, rgb, dep, **meta):
    """One look into the pack: its images and depth -> its entry."""
    cv2.imwrite(str(out / "images" / f"{base}.jpg"), rgb, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(
        str(out / "images" / f"{base}_nodepth.jpg"),
        _nodepth(rgb, dep),
        [cv2.IMWRITE_JPEG_QUALITY, 90],
    )
    cv2.imwrite(
        str(out / "images" / f"{base}_depth.jpg"),
        _depth_picture(dep, cam),
        [cv2.IMWRITE_JPEG_QUALITY, 92],
    )
    cv2.imwrite(str(out / "depth" / f"{base}.png"), dep)
    v = dep[dep > 0]
    return dict(
        image=base,
        camera=cam,
        pixels_without_depth=round(float((dep == 0).mean()), 3),
        **meta,
        depth_mm=dict(
            nearest=int(v.min()),
            p5=int(np.percentile(v, 5)),
            median=int(np.median(v)),
            p95=int(np.percentile(v, 95)),
        )
        if len(v)
        else None,
    )


def _video(path, out, cam):
    cap = cv2.VideoCapture(str(path))
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 15.0
    names = []
    for k in sorted({int(round(i)) for i in np.linspace(0, max(n - 1, 0), VIDEO_FRAMES)}):
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, im = cap.read()
        if ok:
            names.append(f"video_{cam}_{k / fps:05.1f}s")
            cv2.imwrite(str(out / f"{names[-1]}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 88])
    cap.release()
    return names


def _recorded_depth(run, out, cam, K):
    """The rig's depth recording of a camera (video/<cam>_depth.mkv, FFV1 16-bit mm, with
    <cam>_depth.csv) -> VIDEO_FRAMES of its frames evenly over the episode, each with the colour
    frame nearest in time, as looks named video_<cam>_<t>s (t: the run's time)."""
    v = run / "video"
    if not all((v / n).exists() for n in (f"{cam}_depth.mkv", f"{cam}_depth.csv", f"{cam}.mp4")):
        return []
    td = [float(r["t_run"]) for r in csv.DictReader(open(v / f"{cam}_depth.csv"))]
    tc = (
        np.array([float(r["t_run"]) for r in csv.DictReader(open(v / f"{cam}_rgb.csv"))])
        if (v / f"{cam}_rgb.csv").exists()
        else np.array([])
    )
    cap = cv2.VideoCapture(str(v / f"{cam}_depth.mkv"))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(v / f"{cam}_depth.mkv"),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray16le",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    D = np.frombuffer(raw[: len(raw) // (2 * H * W) * 2 * H * W], np.uint16).reshape(-1, H, W)
    # (a stopped run: the time files were not written out; a frame's time is then its number over
    # the frame rate)
    if not td or not len(tc):
        spec = json.loads((run / "spec.json").read_text())
        c0 = cv2.VideoCapture(str(v / f"{cam}.mp4"))
        nc, fps = int(c0.get(cv2.CAP_PROP_FRAME_COUNT)), c0.get(cv2.CAP_PROP_FPS) or 15.0
        c0.release()
        td, tc = (
            [i / float(spec.get("depth_fps") or 1.0) for i in range(len(D))],
            np.arange(nc) / fps,
        )
    n, name = min(len(D), len(td)), {"wrist": "left_wrist"}.get(cam, cam)
    col, looks = cv2.VideoCapture(str(v / f"{cam}.mp4")), []
    for k in (
        sorted({int(round(i)) for i in np.linspace(0, max(n - 1, 0), VIDEO_FRAMES)}) if n else []
    ):
        col.set(cv2.CAP_PROP_POS_FRAMES, int(np.abs(tc - td[k]).argmin()))
        ok, rgb = col.read()
        if ok:
            looks.append(
                _look(
                    out,
                    f"video_{cam}_{td[k]:05.1f}s",
                    name,
                    rgb,
                    D[k],
                    robot_time_s=round(td[k], 1),
                    K=K,
                    recording=True,
                )
            )
    col.release()
    return looks


def _rig_time(run):
    """A stopped episode's time: the rig's clock at the end of the last trajectory sent
    (actions.jsonl)."""
    f = run / "actions.jsonl"
    A = (
        [
            a
            for a in (json.loads(x) for x in f.read_text().splitlines() if x.strip())
            if a.get("t_start") is not None
        ]
        if f.exists()
        else []
    )
    return round(float(A[-1]["t_start"]) + float(A[-1].get("dur") or 0.0), 1) if A else None


def _contact_moves(text):
    """The moves until contact as the program saw them (output.txt)."""
    return [
        dict(
            t=float(m.group(1)),
            goal_mm=[float(x) for x in m.group(2).split(",")],
            result=m.group(4),
            tool_after_mm=[float(x) for x in m.group(5).split(",")],
        )
        for m in map(MOVE.match, text.splitlines())
        if m and m.group(3)
    ]


def episode(e, pack, root, cameras=None):
    run = (root / e["run"]).resolve()
    out = pack / e["name"]
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    (out / "depth").mkdir()
    spec = json.loads((run / "spec.json").read_text())
    if spec.get("mode") != "live" or spec.get("backend") != "robot":
        raise SystemExit(f"{run.name}: not a live episode on the robot")
    res = json.loads((run / "result.json").read_text()) if (run / "result.json").exists() else {}
    shutil.copy(run / "program" / "output.txt", out / "output.txt")
    shutil.copy(run / "skill" / "program.py", out / "program.py")
    text = (out / "output.txt").read_text(errors="replace")
    looks = []
    for j in sorted((run / "frames").glob("*.json")):
        meta = json.loads(j.read_text())
        cam = {"d415": "scene", "L_wrist": "left_wrist"}.get(meta["cam"], meta["cam"])
        rgb, dep = (
            cv2.imread(str(j.with_name(j.stem + "_rgb.png"))),
            cv2.imread(str(j.with_name(j.stem + "_depth.png")), cv2.IMREAD_UNCHANGED),
        )
        if rgb is not None and dep is not None:
            looks.append(
                _look(
                    out,
                    f"look_{int(j.stem.split('_')[0]):02d}_{cam}",
                    cam,
                    rgb,
                    dep,
                    robot_time_s=meta.get("t"),
                    K=meta.get("K"),
                )
            )
    shown = []
    for p in (
        sorted((run / "program" / "shown").glob("*.png"))
        if (run / "program" / "shown").exists()
        else []
    ):
        shutil.copy(p, out / "images" / f"shown_{p.name}")
        shown.append(f"shown_{p.stem}")
    videos = {}
    for cam in ("scene", "wrist"):
        name = {"wrist": "left_wrist"}.get(cam, cam)
        K = (cameras or {}).get(name) or next((x["K"] for x in looks if x["camera"] == name), None)
        rec = _recorded_depth(run, out, cam, K)
        if rec:
            looks.extend(rec)
        elif (run / "video" / f"{cam}.mp4").exists():
            videos[cam] = _video(run / "video" / f"{cam}.mp4", out / "images", cam)
    v = res.get("verdict")
    times = [float(m) for m in re.findall(r"^# t=\s*([\d.]+) ", text, flags=re.M)]
    ended = (res.get("program_result") or {}).get("ended") or next(
        (x[9:] for x in reversed(text.splitlines()) if x.startswith("# ended: ")), None
    )
    meta = dict(
        name=e["name"],
        run=run.name,
        when=run.name[:15],
        verdict=("success" if v.get("success") else "FAILED")
        if v
        else "NO VERDICT (the operator stopped the episode)",
        operator_note=(v or {}).get("note", ""),
        operator_intervened=bool((v or {}).get("intervened"))
        or not v
        or bool(res.get("interrupted")),
        knocked_off=bool((v or {}).get("knocked_off")),
        robot_time_s=res.get("robot_time_s") or _rig_time(run) or (times[-1] if times else None),
        program_ended=ended,
        moves_until_contact=_contact_moves(text),
        looks=looks,
        shown=shown,
        video_frames=videos,
        output_lines=len(text.splitlines()),
    )
    if e.get("version") is not None:
        meta["version"] = e["version"]
    (out / "episode.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def build(manifest, root="."):
    mf = Path(manifest).resolve()
    M = json.loads(mf.read_text())
    names = [e["name"] for e in M["episodes"]]
    if len(set(names)) != len(names) or any(not re.fullmatch(r"[A-Za-z0-9]+", n) for n in names):
        raise SystemExit("episode names: distinct, letters and digits only")
    for d in mf.parent.iterdir():  # (only the manifest's episodes are in a pack)
        if d.is_dir() and d.name not in names and (d / "episode.json").exists():
            shutil.rmtree(d)
    shutil.copy(GUIDE, mf.parent / "guide.md")
    for e in M["episodes"]:
        m = episode(e, mf.parent, Path(root).resolve(), M.get("cameras"))
        print(
            f"{m['name']}: {m['run']}: {m['verdict']} ({m['operator_note'][:60]}); "
            f"{len(m['looks'])} looks, {len(m['shown'])} shown, "
            f"{sum(len(x) for x in m['video_frames'].values())} video frames, "
            f"{len(m['moves_until_contact'])} moves until contact"
        )
    (mf.parent / "pack.json").write_text(json.dumps(dict(episodes=names), indent=1) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", default=".", help="what the manifest's run paths are relative to")
    a = ap.parse_args(argv)
    build(a.manifest, a.root)


if __name__ == "__main__":
    main()
