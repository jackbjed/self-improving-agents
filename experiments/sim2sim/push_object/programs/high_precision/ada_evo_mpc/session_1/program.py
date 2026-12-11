"""Push a flat letter-shaped object onto the marked area of the same letter.

Outline of the controller:
  1. park both arms out of the head camera's view; look with the head camera: the object from depth (its top face),
     the mark from colour (anomaly against the table) and SAM masks, registered with the object's own shape;
  2. look with a wrist camera from about 200 mm above (0.6 mm a pixel): a precise template of the object's top face
     and a precise pose of the mark;
  3. push (fingers pointing down, closed, closing along the push: the front face is 10.5 mm ahead of the TCP),
     choosing each push with a quasi-static push model and a two-step lookahead, observing after every push
     (head camera when far, wrist camera when near the goal), adapting a slide factor;
  4. lift, open, home both arms.
"""
import math
import time
import numpy as np
import cv2

# ---------------------------------------------------------------- constants
G = 1.0                 # grid resolution, mm per cell
PUSH_Z = 18.0           # TCP height while pushing (fingertips 5 mm above the table)
FRONT = 10.5            # TCP -> front face of the closed fingers along the push (closing along the push)
LAT = 12.0              # half width of the contact face (push model)
CLR_U = 12.5            # footprint half length along the push (clearance when lowering)
CLR_T = 16.0            # footprint half width (clearance when lowering)
MU_C = 0.5              # finger-object friction (push model)
TRANSIT_CLEAR = 35.0    # fingertips above the object's top in transit
VIEW_Z = 150.0          # TCP height for a wrist-camera look (camera about 210 mm above the table)
VIEW_K = 45.0           # TCP offset from the looked-at point (towards the camera's side)
REACH_MAX = 510.0       # straight-down reach at push height (TCP distance from the arm's base; WM probe: lines
                        # at z 18-30 reach ~510 mm, joint moves ~525-535 mm)
REACH_MIN = 170.0
XLIM = 160.0            # left arm works at x <= XLIM, right arm at x >= -XLIM
BASES = {"left": np.array([-300.0, -450.0]), "right": np.array([300.0, -450.0])}
OTHER = {"left": "right", "right": "left"}
FIT_DELTA = np.array([-1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])  # contact offset beyond the measured fingers
DELTA0 = 3.0    # prior: the target's fits settled at 3-5 mm (round 1), practice w2 at margin + ~1 mm
FIT_KR = np.array([0.6, 1.0, 1.6, 2.5, 4.0])                      # turning resistance scale
FIT_G = np.array([0.8, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0, 2.4])  # travel gain once in contact
WM_GRID = [(0.15, 0.08), (0.15, 0.4), (0.45, 0.08), (0.45, 0.4), (0.9, 0.08), (0.9, 0.4)]  # world model (mu, kg)
PARK = {"left": (-400.0, -330.0, 260.0), "right": (400.0, -330.0, 260.0)}
DOWN = np.array([0.0, 0.0, -1.0])
SAM_PROMPTS = ["letter", "letter shape", "flat colored shape on the table",
               "sticker", "painted marking on the table", "outline of a letter"]


# ---------------------------------------------------------------- utilities
def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def unit(v):
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def rot2(th):
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s], [s, c]])


def disk(r):
    r = max(1, int(round(r)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def fill_holes(mask):
    m = (np.asarray(mask) > 0).astype(np.uint8)
    h, w = m.shape
    pad = np.zeros((h + 2, w + 2), np.uint8)
    pad[1:-1, 1:-1] = m
    ff = pad.copy()
    fm = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(ff, fm, (0, 0), 1)
    out = (pad > 0) | (ff == 0)
    return out[1:-1, 1:-1]


def fill_small_holes(mask, max_area=40):
    """Fill holes smaller than max_area cells (noise); keep a letter's real holes (O, P, A ...)."""
    m = np.asarray(mask) > 0
    holes = fill_holes(m) & ~m
    if not holes.any():
        return m
    n, lab, stats, cents = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=4)
    small = np.zeros(n, dtype=bool)
    for i in range(1, n):
        small[i] = stats[i, cv2.CC_STAT_AREA] < max_area
    return m | small[lab]


def largest_cc(mask):
    m = (np.asarray(mask) > 0).astype(np.uint8)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return m > 0
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return lab == i


def make_win(cx, cy, half):
    half = float(half)
    x0 = math.floor((cx - half) / G) * G
    y0 = math.floor((cy - half) / G) * G
    n = int(math.ceil(2.0 * half / G)) + 1
    return (float(x0), float(y0), n, n)


def grid_pts(win, z):
    x0, y0, W, H = win
    xs = x0 + G * np.arange(W)
    ys = y0 + G * np.arange(H)
    X, Y = np.meshgrid(xs, ys)
    return np.stack([X.ravel(), Y.ravel(), np.full(X.size, float(z))], 1)


def iou(A, M, K):
    inter = float((np.minimum(A, M) * K).sum())
    uni = float((np.maximum(A, M) * K).sum())
    return inter / uni if uni > 1e-6 else 0.0


# ---------------------------------------------------------------- camera view
class View:
    def __init__(self, frame, fine=False):
        self.f = frame
        self.fine = fine
        self.P = np.asarray(frame.points(), dtype=float)
        self.Z = self.P[..., 2]
        self.rgb = np.asarray(frame.rgb)
        self.h, self.w = self.Z.shape
        self.eye = np.asarray(frame.eye, dtype=float).reshape(3)
        with np.errstate(invalid="ignore"):
            self.fin = np.isfinite(self.Z)
            self.dist = np.linalg.norm(self.P - self.eye[None, None, :], axis=2)
        self.off = np.zeros(2)
        self.calib()

    def calib(self):
        try:
            vv, uu = np.nonzero(self.fin)
            if len(vv) < 100:
                return
            idx = np.linspace(0, len(vv) - 1, 300).astype(int)
            pts = self.P[vv[idx], uu[idx]]
            uv, dep = self.f.project(pts)
            uv = np.asarray(uv, dtype=float).reshape(-1, 2)
            d = uv - np.stack([uu[idx], vv[idx]], 1)
            med = np.median(d, axis=0)
            if np.all(np.abs(med) < 1.01):
                self.off = med
        except Exception as e:
            print("calib failed", e)

    def proj(self, pts):
        pts = np.asarray(pts, dtype=float)
        uv, dep = self.f.project(pts)
        uv = np.asarray(uv, dtype=float).reshape(-1, 2) - self.off[None, :]
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(uv[:, 0]) & np.isfinite(uv[:, 1])
            uvc = np.where(ok[:, None], uv, -10.0)
            u = np.round(uvc[:, 0]).astype(np.int64)
            v = np.round(uvc[:, 1]).astype(np.int64)
        ok = ok & (u >= 0) & (u < self.w) & (v >= 0) & (v < self.h)
        u = np.clip(u, 0, self.w - 1)
        v = np.clip(v, 0, self.h - 1)
        return u, v, ok


def obj_cells(view, Hh, win):
    """3-state map of the object's top at height Hh: inside, known (else hidden)."""
    zt, dt = (1.8, 2.5) if view.fine else (2.5, 5.0)
    pts = grid_pts(win, Hh)
    u, v, ok = view.proj(pts)
    Pp = view.P[v, u]
    with np.errstate(invalid="ignore"):
        zp = Pp[:, 2]
        fin = ok & np.isfinite(zp)
        dxy = np.hypot(Pp[:, 0] - pts[:, 0], Pp[:, 1] - pts[:, 1])
        ins = fin & (np.abs(zp - Hh) < zt) & (dxy < dt)
        dcell = np.linalg.norm(pts - view.eye[None, :], axis=1)
        dpix = view.dist[v, u]
        occ = fin & (~ins) & (dpix < dcell - 6.0) & (zp > Hh + 3.0)
    known = ok & fin & (~occ)
    shp = (win[3], win[2])
    return (ins & known).reshape(shp), known.reshape(shp), occ.reshape(shp)


def table_cells(view, win, pixmask, hobj=None):
    """Cells on the table plane: label from pixmask where the table is seen there."""
    pts = grid_pts(win, 0.0)
    u, v, ok = view.proj(pts)
    Pp = view.P[v, u]
    with np.errstate(invalid="ignore"):
        zp = Pp[:, 2]
        fin = ok & np.isfinite(zp)
        dxy = np.hypot(Pp[:, 0] - pts[:, 0], Pp[:, 1] - pts[:, 1])
        known = fin & (np.abs(zp) < 3.0) & (dxy < 6.0)
        if hobj is not None:
            robo = fin & (zp > hobj + 5.0)
        else:
            robo = np.zeros_like(known)
    lab = known & pixmask[v, u]
    shp = (win[3], win[2])
    return lab.reshape(shp), known.reshape(shp), robo.reshape(shp)


# ---------------------------------------------------------------- template
class Template:
    def __init__(self, mask_win, win):
        x0, y0, W, Hh = win
        m = fill_small_holes(largest_cc(mask_win))
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, disk(1)) > 0
        m = fill_small_holes(largest_cc(m))
        mf = fill_holes(m)
        self.nholes = int(mf.sum() - m.sum())
        rows, cols = np.nonzero(m)
        xs = x0 + G * cols
        ys = y0 + G * rows
        self.cx = float(xs.mean())
        self.cy = float(ys.mean())
        r = np.hypot(xs - self.cx, ys - self.cy)
        S = int(2 * math.ceil(r.max() / G + 25) + 1)
        self.S = S
        self.ct = (S - 1) / 2.0
        tx = (x0 - self.cx) / G + self.ct
        ty = (y0 - self.cy) / G + self.ct
        M = np.float32([[1, 0, tx], [0, 1, ty]])
        self.T = cv2.warpAffine(m.astype(np.float32), M, (S, S), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        # the filled outline (holes closed): for matching marks, whose masks are filled
        self.Tf = cv2.warpAffine(mf.astype(np.float32), M, (S, S), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        self.Tb = self.T > 0.5
        self.area = float(self.Tb.sum()) * G * G
        rr, cc = np.nonzero(self.Tb)
        px = (cc - self.ct) * G
        py = (rr - self.ct) * G
        rad = np.hypot(px, py)
        self.rho = float(math.sqrt(np.mean(rad ** 2)))
        self.cls2 = float(np.mean(rad)) ** 2
        self.rmax = float(rad.max())
        self.dils = {}
        self.samples = []
        self.outline = np.zeros((0, 2))
        self.make_contour()

    def dilated(self, r):
        k = int(round(r / G))
        if k <= 0:
            return self.Tb
        if k not in self.dils:
            self.dils[k] = cv2.dilate(self.Tb.astype(np.uint8), disk(k)) > 0
        return self.dils[k]

    def inside_local(self, p):
        col = int(round(p[0] / G + self.ct))
        row = int(round(p[1] / G + self.ct))
        if 0 <= col < self.S and 0 <= row < self.S:
            return bool(self.Tb[row, col])
        return False

    def inside_world(self, pts, pose, dil=0.0):
        x, y, th = pose
        c, s = math.cos(th), math.sin(th)
        dx = pts[:, 0] - x
        dy = pts[:, 1] - y
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        col = np.round(lx / G + self.ct).astype(np.int64)
        row = np.round(ly / G + self.ct).astype(np.int64)
        ok = (col >= 0) & (col < self.S) & (row >= 0) & (row < self.S)
        out = np.zeros(len(pts), dtype=bool)
        Mk = self.dilated(dil) if dil > 0 else self.Tb
        out[ok] = Mk[row[ok], col[ok]]
        return out

    def make_contour(self, step=4.0):
        m = self.Tb.astype(np.uint8)
        res = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnts = res[0] if len(res) == 2 else res[1]
        if not cnts:
            return
        c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(float)
        pts = (c - self.ct) * G
        N = len(pts)
        if N < 10:
            return
        self.outline = pts.copy()
        nxt = np.roll(pts, -1, axis=0)
        sarea = 0.5 * float(np.sum(pts[:, 0] * nxt[:, 1] - nxt[:, 0] * pts[:, 1]))
        seg = np.hypot(nxt[:, 0] - pts[:, 0], nxt[:, 1] - pts[:, 1])
        L = float(seg.sum())
        cum = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
        n = max(16, int(L / step))
        targets = np.arange(n) * L / n
        idxs = np.clip(np.searchsorted(cum, targets), 0, N - 1)
        k = max(2, int(round(3.0 / G)))
        out = []
        for i in idxs:
            a = pts[(i - k) % N]
            b = pts[(i + k) % N]
            t = unit(b - a)
            if sarea > 0:
                nrm = np.array([t[1], -t[0]])
            else:
                nrm = np.array([-t[1], t[0]])
            p = pts[i]
            fwd = self.inside_local(p + 3.0 * nrm)
            bwd = self.inside_local(p - 3.0 * nrm)
            if fwd and not bwd:
                nrm = -nrm
            out.append((p + 0.5 * G * nrm, nrm))
        self.samples = out

    def warp(self, pose, win, filled=False):
        x0, y0, W, Hh = win
        x, y, th = pose
        c, s = math.cos(th), math.sin(th)
        ct = self.ct
        tx = (x - x0) / G - (c * ct - s * ct)
        ty = (y - y0) / G - (s * ct + c * ct)
        M = np.float32([[c, -s, tx], [s, c, ty]])
        return cv2.warpAffine(self.Tf if filled else self.T, M, (W, Hh), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def refine(tpl, M, K, win, pose, steps=None, filled=False):
    if steps is None:
        steps = ((3.0, 3.0), (1.5, 1.5), (0.75, 0.75), (0.35, 0.35), (0.2, 0.15))
    best = np.array(pose, dtype=float)
    bs = iou(tpl.warp(best, win, filled), M, K)
    for dp, dad in steps:
        da = math.radians(dad)
        moves = ((dp, 0, 0), (-dp, 0, 0), (0, dp, 0), (0, -dp, 0), (0, 0, da), (0, 0, -da))
        for it in range(25):
            improved = False
            for d in moves:
                cand = best + np.array(d)
                sc = iou(tpl.warp(cand, win, filled), M, K)
                if sc > bs + 1e-7:
                    bs = sc
                    best = cand
                    improved = True
            if not improved:
                break
    best[2] = wrap(best[2])
    return best, bs


def pose_err(tpl, p, g):
    dx = p[0] - g[0]
    dy = p[1] - g[1]
    da = wrap(p[2] - g[2])
    return math.sqrt(dx * dx + dy * dy + (tpl.rho * da) ** 2)


def coverage(tpl, p, g):
    win = make_win(g[0], g[1], tpl.rmax + 12)
    A = tpl.warp(p, win)
    B = tpl.warp(g, win)
    sb = float(B.sum())
    return float(np.minimum(A, B).sum()) / sb if sb > 0 else 0.0


# ---------------------------------------------------------------- perception
def table_region(view, ymin=-370.0):
    P = view.P
    with np.errstate(invalid="ignore"):
        return view.fin & (P[..., 0] > -690) & (P[..., 0] < 690) & (P[..., 1] > ymin) & (P[..., 1] < 490)


def object_components(view, zlo, zhi, near=None):
    with np.errstate(invalid="ignore"):
        m = table_region(view) & (view.Z > zlo) & (view.Z < zhi)
        if near is not None:
            m = m & (np.hypot(view.P[..., 0] - near[0], view.P[..., 1] - near[1]) < near[2])
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
    comps = []
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a >= 60:
            comps.append((a, lab == i))
    comps.sort(key=lambda t: -t[0])
    return comps


def detect_object(view, near=None, area_hint=None):
    comps = object_components(view, 4.0, 110.0, near)
    if not comps:
        return None
    area, mask = comps[0]
    zs = view.Z[mask]
    h95 = float(np.percentile(zs, 95))
    top = zs[zs > h95 - 4.0]
    Hobj = float(np.median(top))
    pts = view.P[mask][:, :2]
    lo = np.percentile(pts, 1, axis=0)
    hi = np.percentile(pts, 99, axis=0)
    cen = (lo + hi) / 2.0
    half = float(max(hi - lo)) / 2.0 + 45.0
    win = make_win(cen[0], cen[1], half)
    ins, known, occ = obj_cells(view, Hobj, win)
    if ins.sum() * G * G < 800:
        print("object footprint too small", ins.sum())
        return None
    tpl = Template(ins, win)
    fp = cv2.dilate(largest_cc(ins).astype(np.uint8), disk(12)) > 0
    kfrac = float(known[fp].mean()) if fp.any() else 0.0
    nocc = int((occ & fp).sum())
    print("object: H=%.1f area=%.0f rmax=%.1f rho=%.1f centre=(%.1f, %.1f) occluded=%d known=%.3f"
          % (Hobj, tpl.area, tpl.rmax, tpl.rho, tpl.cx, tpl.cy, nocc, kfrac))
    return tpl, Hobj, nocc, kfrac


def colour_anomaly(rgb, base):
    f = rgb.astype(np.float32)
    S = f.sum(axis=2) + 30.0
    feats = np.stack([f[..., 0] / S, f[..., 1] / S, np.log(S)], axis=-1)
    samp = feats[base]
    if len(samp) < 500:
        return None
    lo = np.percentile(samp, 3, axis=0)
    hi = np.percentile(samp, 97, axis=0)
    sel = np.all((samp >= lo) & (samp <= hi), axis=1)
    if sel.sum() < 200:
        return None
    med = np.median(samp[sel], axis=0)
    cov = np.cov(samp[sel].T) + np.diag([1e-6, 1e-6, 1e-4])
    inv = np.linalg.inv(cov)
    d = feats - med[None, None, :]
    d[..., 2] = np.where(d[..., 2] < 0, 0.35 * d[..., 2], d[..., 2])
    m2 = np.einsum("hwi,ij,hwj->hw", d, inv, d)
    dist = np.sqrt(np.maximum(m2, 0.0)).astype(np.float32)
    return cv2.GaussianBlur(dist, (5, 5), 1.0)


def mark_candidates(robot, view, ymin=-390.0):
    Z = view.Z
    tab = table_region(view, ymin)
    with np.errstate(invalid="ignore"):
        flat = tab & (np.abs(Z) < 2.5)
        raised = view.fin & (Z > 2.5)
    objd = cv2.dilate(raised.astype(np.uint8), disk(3)) > 0
    base = flat & ~objd
    cands = []
    an = None
    try:
        an = colour_anomaly(view.rgb, base)
    except Exception as e:
        print("colour anomaly failed", e)
    # chromaticity distance from the table: a shadow is darker table, not another colour
    chroma = None
    try:
        f = view.rgb.astype(np.float32)
        S = f.sum(axis=2) + 30.0
        cr, cg = f[..., 0] / S, f[..., 1] / S
        if base.sum() > 500:
            mr, mg = float(np.median(cr[base])), float(np.median(cg[base]))
            chroma = np.hypot(cr - mr, cg - mg) > 0.04
    except Exception as e:
        print("chroma failed", e)
    if an is not None:
        for thr in (3.5, 6.0):
            m = ((an > thr) & base).astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
            for k in (2, 6):
                mc = cv2.morphologyEx(m, cv2.MORPH_CLOSE, disk(k)) > 0
                mc = mc & base
                n, lab, stats, cents = cv2.connectedComponentsWithStats(mc.astype(np.uint8), connectivity=8)
                if n <= 1:
                    continue
                areas = stats[1:, cv2.CC_STAT_AREA]
                for j in np.argsort(-areas)[:5]:
                    if areas[j] >= 40:
                        mk = lab == (j + 1)
                        if chroma is not None and float(chroma[mk].mean()) < 0.25:
                            continue
                        cands.append(("colour>%.1f/c%d" % (thr, k), mk))
    for ph in SAM_PROMPTS:
        try:
            res = robot.segment(view.f, ph)
        except Exception as e:
            print("segment failed", ph, e)
            continue
        if not res:
            continue
        for item in list(res)[:6]:
            try:
                mask = np.asarray(item[0]).astype(bool)
            except Exception:
                continue
            if mask.shape != Z.shape:
                continue
            mm = mask & base
            nm = int(mm.sum())
            nr = int((mask & raised).sum())
            if nm < 40 or nr > nm:
                continue
            if chroma is not None and float(chroma[mm].mean()) < 0.15:
                continue
            cands.append(("sam:" + ph, mm))
    return cands


def register_mark(view, tpl, Hobj, cands, near=None, angs=None):
    results = []
    for name, pm in cands:
        pts = view.P[pm]
        pts = pts[np.isfinite(pts[:, 0])]
        if len(pts) < 30:
            continue
        lo = np.percentile(pts[:, :2], 2, axis=0)
        hi = np.percentile(pts[:, :2], 98, axis=0)
        if float(max(hi - lo)) > 3.0 * tpl.rmax + 60.0:
            continue
        cen = (lo + hi) / 2.0
        if near is not None and math.hypot(cen[0] - near[0], cen[1] - near[1]) > near[2]:
            continue
        win = make_win(cen[0], cen[1], tpl.rmax + 60.0)
        lab, known, robo = table_cells(view, win, pm, Hobj)
        lab = cv2.morphologyEx(lab.astype(np.uint8), cv2.MORPH_CLOSE, disk(2)) > 0
        lab = fill_holes(lab)
        ratio = float(lab.sum()) * G * G / tpl.area
        if ratio < 0.3 or ratio > 2.2:
            continue
        M = lab.astype(np.float32)
        K = (known | lab).astype(np.float32)
        rows, cols = np.nonzero(lab)
        c = (win[0] + G * float(cols.mean()), win[1] + G * float(rows.mean()))
        aa = np.radians(np.arange(0.0, 360.0, 4.0)) if angs is None else np.asarray(angs, float)
        scs = np.array([iou(tpl.warp((c[0], c[1], a), win, True), M, K) for a in aa])
        results.append(dict(name=name, win=win, M=M, K=K, c=c, angs=aa, scs=scs, ratio=ratio, robo=robo))
    results.sort(key=lambda r: -float(r["scs"].max()))
    goals = []
    for r in results[:6]:
        scs = r["scs"]
        n = len(scs)
        idx = [i for i in range(n) if scs[i] >= scs[(i - 1) % n] and scs[i] >= scs[(i + 1) % n]]
        idx.sort(key=lambda i: -scs[i])
        for i in idx[:3]:
            if scs[i] < scs.max() - 0.15:
                continue
            pose, sc = refine(tpl, r["M"], r["K"], r["win"], (r["c"][0], r["c"][1], r["angs"][i]), filled=True)
            A = tpl.warp(pose, r["win"], True)
            kfr = float((A * r["K"]).sum()) / max(float(A.sum()), 1e-6)
            if kfr < 0.6:
                continue   # most of the outline unseen (e.g. hidden under the object): not a fit
            goals.append(dict(score=sc, pose=pose, name=r["name"], win=r["win"], robo=r["robo"], ratio=r["ratio"]))
    goals.sort(key=lambda g: -g["score"])
    return goals


def outline_normals(tpl, step=2):
    """Points on the template's boundary (local mm, half a cell outside the contour cells) and outward normals."""
    ol = tpl.outline
    N = len(ol)
    if N < 20:
        return None, None
    idx = np.arange(0, N, step)
    t = ol[(idx + 2) % N] - ol[(idx - 2) % N]
    t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    n = np.stack([t[:, 1], -t[:, 0]], axis=1)
    P = ol[idx]
    flip = np.array([tpl.inside_local(p + 2.0 * nn) and not tpl.inside_local(p - 2.0 * nn) for p, nn in zip(P, n)])
    n[flip] = -n[flip]
    return P + 0.5 * G * n, n


def refine_mark_edges(view, tpl, pose, iters=3):
    """Sub-pixel refinement of the mark's pose: along the outline's normals find where the colour (distance from
    the table's colours) crosses half way between inside and outside, then solve for (dx, dy, dth)."""
    Z = view.Z
    with np.errstate(invalid="ignore"):
        flat = view.fin & (np.abs(Z) < 2.5)
        raised = view.fin & (Z > 2.5)
    objd = cv2.dilate(raised.astype(np.uint8), disk(3)) > 0
    base = flat & ~objd & table_region(view, -450.0)
    an = colour_anomaly(view.rgb, base)
    if an is None:
        return pose, "no colour model"
    P, n = outline_normals(tpl)
    if P is None:
        return pose, "no outline"
    ss = np.arange(-4.0, 4.01, 0.25)
    sin_ = ss <= -2.0
    sout = ss >= 2.0
    cur = np.array(pose, float)
    info = ""
    for it in range(iters):
        R = rot2(cur[2])
        c = cur[:2]
        pw = P @ R.T + c
        nw = n @ R.T
        Q = pw[:, None, :] + ss[None, :, None] * nw[:, None, :]
        pts3 = np.concatenate([Q.reshape(-1, 2), np.zeros((Q.shape[0] * Q.shape[1], 1))], axis=1)
        uv, dep = view.f.project(pts3)
        uv = np.asarray(uv, float).reshape(-1, 2) - view.off[None, :]
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(uv).all(axis=1) & (uv[:, 0] >= 1) & (uv[:, 0] < view.w - 2) & (uv[:, 1] >= 1) & \
                (uv[:, 1] < view.h - 2)
        uvc = np.where(ok[:, None], uv, 1.0)
        vals = cv2.remap(an, uvc[:, 0].astype(np.float32).reshape(1, -1), uvc[:, 1].astype(np.float32).reshape(1, -1),
                         cv2.INTER_LINEAR).reshape(-1)
        ui = np.clip(np.round(uvc[:, 0]).astype(int), 0, view.w - 1)
        vi = np.clip(np.round(uvc[:, 1]).astype(int), 0, view.h - 1)
        zf = flat[vi, ui] & ~objd[vi, ui]
        vals = vals.reshape(len(P), len(ss))
        okr = (ok & zf).reshape(len(P), len(ss)).all(axis=1)
        rows, rhs = [], []
        for i in np.nonzero(okr)[0]:
            v = vals[i]
            vin = float(np.median(v[sin_]))
            vout = float(np.median(v[sout]))
            if vin - vout < 2.5:
                continue
            half = 0.5 * (vin + vout)
            above = v >= half
            cross = [k for k in range(len(ss) - 1) if above[k] and not above[k + 1]]
            if not cross:
                continue
            k = min(cross, key=lambda q: abs(ss[q]))
            s0 = ss[k] + (v[k] - half) / max(v[k] - v[k + 1], 1e-6) * (ss[k + 1] - ss[k])
            r = pw[i] - c
            rows.append([nw[i, 0], nw[i, 1], nw[i, 0] * (-r[1]) + nw[i, 1] * r[0]])
            rhs.append(s0)
        if len(rows) < 25:
            return cur, "too few edge points (%d)" % len(rows)
        A = np.array(rows)
        b = np.array(rhs)
        sol = np.linalg.lstsq(A, b, rcond=None)[0]
        res = b - A @ sol
        keep = np.abs(res) < max(1.0, 2.5 * float(np.median(np.abs(res))))
        if keep.sum() >= 20:
            sol = np.linalg.lstsq(A[keep], b[keep], rcond=None)[0]
            res = b[keep] - A[keep] @ sol
        cur = cur + np.array([sol[0], sol[1], sol[2]])
        info = "%d edge points, rms %.2f mm, last step (%.2f, %.2f, %.2f deg)" % (
            len(rows), float(np.sqrt(np.mean(res ** 2))), sol[0], sol[1], math.degrees(sol[2]))
        if abs(sol[0]) < 0.05 and abs(sol[1]) < 0.05 and abs(sol[2]) < math.radians(0.05):
            break
    cur[2] = wrap(cur[2])
    return cur, info


def refine_object_edges(view, tpl, pose, Hobj, iters=3):
    """Sub-pixel refinement of the object's pose from depth: along the outline's normals, at the top's height,
    find where the surface seen drops below the top (z < H - 1.5), then solve for (dx, dy, dth)."""
    P, n = outline_normals(tpl)
    if P is None:
        return pose, "no outline"
    ss = np.arange(-4.0, 4.01, 0.25)
    cur = np.array(pose, float)
    info = ""
    Z = view.Z
    for it in range(iters):
        R = rot2(cur[2])
        c = cur[:2]
        pw = P @ R.T + c
        nw = n @ R.T
        Q = pw[:, None, :] + ss[None, :, None] * nw[:, None, :]
        pts3 = np.concatenate([Q.reshape(-1, 2), np.full((Q.shape[0] * Q.shape[1], 1), Hobj)], axis=1)
        u, v, ok = view.proj(pts3)
        with np.errstate(invalid="ignore"):
            z = Z[v, u]
            good = ok & np.isfinite(z) & (z < Hobj + 3.0)
        z = np.where(good, z, np.nan).reshape(len(P), len(ss))
        okr = np.isfinite(z).all(axis=1)
        rows, rhs = [], []
        thr = Hobj - 1.5
        for i in np.nonzero(okr)[0]:
            zz = z[i]
            if not (np.all(zz[ss <= -2.0] > thr) and np.all(zz[ss >= 2.0] < thr)):
                continue
            above = zz > thr
            cross = [k for k in range(len(ss) - 1) if above[k] and not above[k + 1]]
            if len(cross) != 1:
                continue
            k = cross[0]
            s0 = ss[k] + (zz[k] - thr) / max(zz[k] - zz[k + 1], 1e-6) * (ss[k + 1] - ss[k])
            r = pw[i] - c
            rows.append([nw[i, 0], nw[i, 1], nw[i, 0] * (-r[1]) + nw[i, 1] * r[0]])
            rhs.append(s0)
        if len(rows) < 25:
            return cur, "too few edge points (%d)" % len(rows)
        A = np.array(rows)
        b = np.array(rhs)
        sol = np.linalg.lstsq(A, b, rcond=None)[0]
        res = b - A @ sol
        keep = np.abs(res) < max(1.0, 2.5 * float(np.median(np.abs(res))))
        if keep.sum() >= 20:
            sol = np.linalg.lstsq(A[keep], b[keep], rcond=None)[0]
            res = b[keep] - A[keep] @ sol
        cur = cur + np.array([sol[0], sol[1], sol[2]])
        info = "%d edge points, rms %.2f mm" % (len(rows), float(np.sqrt(np.mean(res ** 2))))
        if abs(sol[0]) < 0.05 and abs(sol[1]) < 0.05 and abs(sol[2]) < math.radians(0.05):
            break
    cur[2] = wrap(cur[2])
    return cur, info


def consensus(goals, tol=0.015):
    """Each mark mask (colour thresholds, SAM prompts) gives a fit; masks miss or add different bits (shadows,
    pattern): take the median pose of the fits that agree and score within tol of the group's best."""
    out = []
    used = [False] * len(goals)
    for i, g in enumerate(goals):
        if used[i]:
            continue
        grp = []
        for j, h in enumerate(goals):
            if used[j] or h["score"] < g["score"] - tol:
                continue
            if abs(wrap(h["pose"][2] - g["pose"][2])) < math.radians(8.0) and \
                    math.hypot(h["pose"][0] - g["pose"][0], h["pose"][1] - g["pose"][1]) < 8.0:
                grp.append(h)
                used[j] = True
        used[i] = True
        if not grp:
            grp = [g]
        da = float(np.median([wrap(h["pose"][2] - g["pose"][2]) for h in grp]))
        new = dict(g)
        new["pose"] = np.array([float(np.median([h["pose"][0] for h in grp])),
                                float(np.median([h["pose"][1] for h in grp])), wrap(g["pose"][2] + da)])
        new["name"] = "%s+%d" % (g["name"], len(grp) - 1)
        out.append(new)
    out.sort(key=lambda r: -r["score"])
    return out


def measure_object(view, tpl, Hobj, pred, full=False):
    win = make_win(pred[0], pred[1], tpl.rmax + 45.0)
    ins, known, occ = obj_cells(view, Hobj, win)
    A0 = tpl.warp(pred, win) > 0.5
    kf = float(known[A0].mean()) if A0.any() else 0.0
    if ins.sum() * G * G < 0.25 * tpl.area:
        return np.array(pred, dtype=float), 0.0, kf
    n, lab, stats, cents = cv2.connectedComponentsWithStats(ins.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, dtype=bool)
    for i in range(1, n):
        keep[i] = stats[i, cv2.CC_STAT_AREA] * G * G >= 0.08 * tpl.area
    if not keep.any():
        return np.array(pred, dtype=float), 0.0, kf
    ins = keep[lab]
    M = ins.astype(np.float32)
    K = known.astype(np.float32)
    rows, cols = np.nonzero(ins)
    cm = (win[0] + G * float(cols.mean()), win[1] + G * float(rows.mean()))
    if full:
        angs = np.radians(np.arange(0.0, 360.0, 4.0))
    else:
        angs = pred[2] + np.radians(np.arange(-45.0, 46.0, 3.0))
    best = None
    for cx, cy in (cm, (pred[0], pred[1])):
        for a in angs:
            sc = iou(tpl.warp((cx, cy, a), win), M, K)
            if best is None or sc > best[0]:
                best = (sc, (cx, cy, a))
    pose, sc = refine(tpl, M, K, win, best[1])
    A1 = tpl.warp(pose, win) > 0.5
    if A1.any():
        kf = float(known[A1].mean())
    return pose, sc, kf


def redetect_object(view, tpl, Hobj, hint):
    comps = object_components(view, max(2.5, 0.45 * Hobj), Hobj + 4.0)
    best = None
    for area, mask in comps[:5]:
        pts = view.P[mask][:, :2]
        c = np.median(pts, axis=0)
        d = float(np.hypot(c[0] - hint[0], c[1] - hint[1]))
        if best is None or d < best[0]:
            best = (d, c)
    if best is None:
        return None, 0.0
    c = best[1]
    pose, sc, kf = measure_object(view, tpl, Hobj, (float(c[0]), float(c[1]), hint[2]), full=True)
    return pose, sc


# ---------------------------------------------------------------- push model
def simulate(tpl, pose, P0, u, span, travel, mu=MU_C, step=1.0, kr=1.0):
    """Quasi-static push of the object by a flat face (centre P0, normal u, lateral span).
    kr scales the object's resistance to turning (fitted online).
    Returns (travel at first contact or None, [(travel, x, y, th), ...] after contact)."""
    x, y, th = float(pose[0]), float(pose[1]), float(pose[2])
    u = np.asarray(u, dtype=float)
    t = np.array([-u[1], u[0]])
    ls = np.linspace(span[0], span[1], 9)
    ks = np.arange(0.0, 6.01, 0.5)
    P = np.array(P0, dtype=float)
    trav = 0.0
    kc = None
    recs = []
    cl2 = max(tpl.cls2, 1.0) * kr
    nit = 0
    while trav < travel - 1e-6 and nit < 600:
        nit += 1
        F = P[None, :] + ls[:, None] * t[None, :]
        S = F[:, None, :] + ks[None, :, None] * u[None, None, :]
        ins = tpl.inside_world(S.reshape(-1, 2), (x, y, th)).reshape(len(ls), len(ks))
        has = ins.any(axis=1)
        if not has.any():
            adv = min(5.0, travel - trav)
            P = P + adv * u
            trav += adv
            if kc is not None:
                recs.append((trav, x, y, th))
            continue
        first = np.where(has, ins.argmax(axis=1) * 0.5, 1e9)
        dmin = float(first.min())
        if dmin >= 1.0:
            adv = min(dmin - 0.25, travel - trav)
            P = P + adv * u
            trav += adv
            if kc is not None:
                recs.append((trav, x, y, th))
            continue
        if kc is None:
            kc = trav + dmin
        adv = min(step, travel - trav)
        e = max(0.0, adv - dmin)
        cset = first <= dmin + 0.75
        lc = ls[cset]
        lo, hi = float(lc.min()), float(lc.max())
        lcen = float((np.array([x, y]) - P) @ t)
        if hi - lo >= 3.0 and lo - 0.5 <= lcen <= hi + 0.5:
            vx, vy, w = u[0], u[1], 0.0
        else:
            if lcen < lo:
                le = lo
            elif lcen > hi:
                le = hi
            else:
                le = float(lc.mean())
            X = P + le * t + dmin * u
            r = X - np.array([x, y])
            sp = np.array([-r[1], r[0]])
            A = np.eye(2) + np.outer(sp, sp) / cl2
            f = np.linalg.solve(A, u)
            fn = float(f @ u)
            ft = float(f @ t)
            if fn > 1e-9 and abs(ft) <= mu * fn:
                v = f
                w = float(sp @ f) / cl2
            else:
                fe = u + math.copysign(mu, ft) * t
                v = fe
                w = float(sp @ fe) / cl2
                vc = v + w * sp
                den = float(vc @ u)
                if den < 1e-6:
                    break
                v = v / den
                w = w / den
            vx, vy = float(v[0]), float(v[1])
        x += vx * e
        y += vy * e
        th += w * e
        P = P + adv * u
        trav += adv
        recs.append((trav, x, y, th))
    return kc, recs


def set_geom(Hobj):
    """The closed fingers taper towards their tips: the part that meets the object's top edge (at height Hobj)
    sets the contact face (measured in the world model with pins of 12, 20, 30 and 35 mm)."""
    global FRONT, LAT, CLR_U, CLR_T
    zr = float(Hobj) - (PUSH_Z - 13.0)
    FRONT = float(np.interp(zr, [0.0, 7.0, 15.0, 25.0, 30.0, 40.0], [0.5, 2.6, 4.7, 10.3, 12.4, 15.5]))
    hw = float(np.interp(zr, [0.0, 7.0, 15.0, 25.0, 30.0, 40.0], [6.0, 9.0, 11.0, 13.0, 16.5, 18.0]))
    LAT = 0.75 * hw
    CLR_U = FRONT + 2.0
    CLR_T = hw + 2.5
    print("pusher for H=%.1f: front %.1f, contact half width %.1f, clearance %.1f x %.1f" % (
        Hobj, FRONT, LAT, CLR_U, CLR_T))


def template_pieces(tpl, strip=4):
    """The template cut into convex trapezoids (strips across y, one per run of cells), local mm: the object for
    the world model."""
    Tb = tpl.Tb
    ct = tpl.ct
    rows = np.nonzero(Tb.any(axis=1))[0]
    if len(rows) == 0:
        return []
    r_min, r_max = int(rows.min()), int(rows.max())

    def runs_of(row):
        r = Tb[row].astype(np.int8)
        d = np.diff(np.concatenate([[0], r, [0]]))
        starts = np.nonzero(d == 1)[0]
        ends = np.nonzero(d == -1)[0] - 1
        return list(zip(starts, ends))

    def run_at(row, col):
        if not Tb[row, col]:
            return None
        a = col
        while a > 0 and Tb[row, a - 1]:
            a -= 1
        b = col
        while b < Tb.shape[1] - 1 and Tb[row, b + 1]:
            b += 1
        return a, b

    pieces = []
    for r0 in range(r_min, r_max + 1, strip):
        r1 = min(r0 + strip, r_max + 1)
        rm = (r0 + r1 - 1) // 2
        for (a, b) in runs_of(rm):
            if b - a < 1:
                continue
            mid = (a + b) // 2
            rt = run_at(r0, mid)
            rb = run_at(r1 - 1, mid)
            if rt is None or rb is None:
                rt = rb = (a, b)
            yt = (r0 - 0.5 - ct) * G
            yb = (r1 - 0.5 - ct) * G
            P = [((rt[0] - 0.5 - ct) * G, yt), ((rt[1] + 0.5 - ct) * G, yt),
                 ((rb[1] + 0.5 - ct) * G, yb), ((rb[0] - 0.5 - ct) * G, yb)]
            if yb - yt < 0.9 or P[1][0] - P[0][0] < 0.9 or P[2][0] - P[3][0] < 0.9:
                continue
            pieces.append([[round(float(x), 2), round(float(y), 2)] for x, y in P])
    return pieces


def quat_yaw(q):
    w, x, y, z = [float(v) for v in q]
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def footprint_blocked(tpl, pose, tcp, u, margin, extra=0.0):
    t = np.array([-u[1], u[0]])
    us = np.arange(-CLR_U - extra, CLR_U + extra + 0.01, 2.5)
    ts = np.arange(-CLR_T - extra, CLR_T + extra + 0.01, 2.5)
    pts = (np.asarray(tcp)[None, None, :] + us[:, None, None] * u[None, None, :]
           + ts[None, :, None] * t[None, None, :]).reshape(-1, 2)
    return bool(tpl.inside_world(pts, pose, dil=margin).any())


def behind_blocked(tpl, pose, tcp, u, depth=20.0):
    """Object material right behind the pusher (it sits in a concavity, e.g. a Y's fork): the object could end up
    pressed by both fingers from opposite sides, which counts as gripped."""
    t = np.array([-u[1], u[0]])
    us = np.arange(-CLR_U - depth, -CLR_U + 0.01, 2.5)
    ts = np.arange(-CLR_T + 3.0, CLR_T - 3.0 + 0.01, 3.0)
    pts = (np.asarray(tcp)[None, None, :] + us[:, None, None] * u[None, None, :]
           + ts[None, :, None] * t[None, None, :]).reshape(-1, 2)
    return bool(tpl.inside_world(pts, pose, dil=2.0).any())


def pinched(tpl, recs, tcp0, u, upto):
    """Along a predicted push (records up to travel `upto`), is the pusher ever flanked by the object on both
    sides, or with object material right behind it? (Fingers pressed from opposite sides = gripped.)"""
    t = np.array([-u[1], u[0]])
    ss = np.arange(-CLR_U, CLR_U + 0.01, 2.5)
    ls = np.array([CLR_T + 0.5, CLR_T + 2.5])
    last = -1e9
    for r in recs:
        if r[0] > upto + 1e-6:
            break
        if r[0] - last < 4.0:
            continue
        last = r[0]
        tcp = np.asarray(tcp0) + r[0] * u
        L = (tcp[None, None, :] + ss[:, None, None] * u[None, None, :] + ls[None, :, None] * t[None, None, :])
        Rr = (tcp[None, None, :] + ss[:, None, None] * u[None, None, :] - ls[None, :, None] * t[None, None, :])
        pose = r[1:4]
        if tpl.inside_world(L.reshape(-1, 2), pose).any() and tpl.inside_world(Rr.reshape(-1, 2), pose).any():
            return True
        if behind_blocked(tpl, pose, tcp, u, depth=12.0):
            return True
    return False


def arm_ok(arm, p):
    b = BASES[arm]
    d = math.hypot(p[0] - b[0], p[1] - b[1])
    if d > REACH_MAX or d < REACH_MIN or p[1] < -385.0:
        return False
    if arm == "left" and p[0] > XLIM:
        return False
    if arm == "right" and p[0] < -XLIM:
        return False
    return True


# ---------------------------------------------------------------- controller
class Runner:
    def __init__(self, robot):
        self.r = robot
        self.mode = {"left": "home", "right": "home"}   # home | parked | work
        self.closed = {"left": False, "right": False}
        self.heavy = False
        self.gslide = 1.0
        self.kr = 1.0
        self.delta = DELTA0
        self.wm_ok = False
        self.wm_fail = 0
        self.wm_pieces = []
        self.wm_gripped = []
        self.wm_mu = 0.5
        self.wm_mass = 0.2
        self.wm_adapt = False
        self.n_fit_calls = 0
        self.wall0 = time.time()
        self.wm_hist = []
        self.wm_margin = None
        self.err_qs = 1.0
        self.err_wm = 1.0
        self.plan_wxy = 1.0
        self.goal_th = 0.0
        self.true_goals = None
        self.last_travel = 0.0
        self.fit_hist = []
        D_, K_, G_ = np.meshgrid(FIT_DELTA, FIT_KR, FIT_G, indexing="ij")
        self.fit_prior = 0.3 * ((D_ - DELTA0) / 2.0) ** 2 + 2.0 * np.log(G_) ** 2 + 1.0 * np.log(K_) ** 2
        self.black = []
        self.tpl = None
        self.H = None
        self.goals = []
        self.pose = None
        self.precise = False      # the last pose came from a wrist look
        self.nshow = 0
        self.mark_cands = None
        self.head_view = None
        self.last_wrist_view = None
        self.nmiss = 0

    # ---- basics
    def tleft(self):
        try:
            return 100.0 - float(self.r.time_s())
        except Exception:
            return 0.0

    def reserve(self):
        t = 1.0
        for arm in ("left", "right"):
            if self.mode[arm] != "home":
                t += 2.2
            if self.closed[arm]:
                t += 1.0
        return t

    def mv(self, arm, xyz, a, c, soc=False):
        try:
            res = self.r.move(arm, [float(v) for v in xyz], [float(v) for v in a],
                              [float(v) for v in c], stop_on_contact=bool(soc))
        except Exception as e:
            print("move error", arm, e)
            return {"done": False, "moved": False, "why": "error", "curved": False}
        if not isinstance(res, dict):
            res = {"done": True, "moved": True, "why": "", "curved": False}
        return res

    def state(self, arm):
        st = self.r.state(arm)
        return np.array(st["tcp_mm"], dtype=float), st

    def zsafe(self):
        return (self.H if self.H is not None else 40.0) + TRANSIT_CLEAR + 13.0

    def lift(self, arm, z):
        p, st = self.state(arm)
        if p[2] < z - 3.0:
            self.mv(arm, (p[0], p[1], z), st["approach_dir"], st["closing_dir"])

    def look_head(self):
        fr = self.r.look(["head"])
        return View(fr["head"])

    def show(self, label, img):
        if self.nshow < 12:
            try:
                self.r.show(label, img)
                self.nshow += 1
            except Exception as e:
                print("show failed", e)

    def overlay(self, view, label, extra=None):
        try:
            img = view.rgb.copy()
            tpl = self.tpl
            if tpl is None or len(tpl.outline) == 0:
                return
            items = []
            if self.pose is not None:
                items.append((self.pose, self.H, (0, 255, 0)))
            for g in self.goals[:2]:
                items.append((g["pose"], 0.0, (0, 80, 255)))
            if extra is not None:
                items.append((extra, 0.0, (255, 255, 0)))
            for pose, z, col in items:
                R = rot2(pose[2])
                w = tpl.outline @ R.T + np.array([pose[0], pose[1]])
                pts = np.concatenate([w, np.full((len(w), 1), z)], axis=1)
                uv, dep = view.f.project(pts)
                uv = np.asarray(uv, dtype=float).reshape(-1, 2)
                uv = uv[np.all(np.isfinite(uv), axis=1)]
                if len(uv) > 2:
                    cv2.polylines(img, [np.round(uv).astype(np.int32).reshape(-1, 1, 2)], True, col, 1)
            self.show(label, img)
        except Exception as e:
            print("overlay failed", e)

    # ---- arm management
    def park(self, arm):
        if self.mode[arm] in ("parked", "home") and self.mode[arm] == "parked":
            return True
        self.lift(arm, self.zsafe())
        for c in ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0)):
            r = self.mv(arm, PARK[arm], DOWN, c)
            if r.get("moved", False):
                self.mode[arm] = "parked"
                return True
        print("could not park", arm)
        return False

    def activate(self, arm, close=True):
        other = OTHER[arm]
        if self.mode[other] == "work":
            self.park(other)
        if close and not self.closed[arm]:
            try:
                self.r.set_gripper(arm, 0.0)
            except Exception as e:
                print("gripper error", e)
            self.closed[arm] = True
        self.mode[arm] = "work"

    def finish_all(self):
        for arm in ("left", "right"):
            if self.mode[arm] == "work":
                p, st = self.state(arm)
                z = max(self.zsafe() + 20.0, 110.0)
                if p[2] < z - 3.0:
                    self.mv(arm, (p[0], p[1], z), st["approach_dir"], st["closing_dir"])
        for arm in ("left", "right"):
            if self.closed[arm]:
                try:
                    self.r.set_gripper(arm, 88.0)
                except Exception as e:
                    print("gripper error", e)
                self.closed[arm] = False
        for arm in ("left", "right"):
            if self.mode[arm] != "home":
                try:
                    r = self.r.home(arm)
                    if isinstance(r, dict) and not r.get("moved", True):
                        print("home refused", arm, r.get("why"))
                        p, st = self.state(arm)
                        self.mv(arm, (p[0], p[1], 200.0), DOWN, st["closing_dir"])
                        self.r.home(arm)
                except Exception as e:
                    print("home error", e)
                self.mode[arm] = "home"

    # ---- wrist camera
    def view_options(self, arm, Gp):
        """Wrist-camera poses looking down at Gp. The camera sits on the side s = a x c of the fingers and the
        wrist keeps the closing sign nearer to its present one, so s can only be turned within about 90 degrees
        of where the camera is now: choose s there, the TCP nearest to the arm's base first."""
        base = BASES[arm]
        p, st = self.state(arm)
        c0 = np.array(st["closing_dir"], float)
        G2 = np.asarray(Gp[:2], float)
        scur = np.cross(DOWN, c0)[:2]
        if np.linalg.norm(scur) < 0.3:
            scur = unit(base - G2)
        scur = unit(scur)
        opts = []
        for K in (VIEW_K, 30.0):
            for deg in (0.0, 20.0, -20.0, 40.0, -40.0, 60.0, -60.0, 80.0, -80.0):
                sd = rot2(math.radians(deg)) @ scur
                c = np.array([-sd[1], sd[0], 0.0])      # a x c = sd for a = down
                tcp = G2 + K * sd
                d = math.hypot(tcp[0] - base[0], tcp[1] - base[1])
                if 150.0 < d < 480.0 and tcp[1] > -385.0:
                    opts.append((d + 0.05 * abs(deg) + (0.0 if K == VIEW_K else 40.0), tcp, c, sd))
            if opts:
                break
        opts.sort(key=lambda o: o[0])
        return [(o[1], o[2], o[3]) for o in opts[:4]]

    def wrist_look(self, arm, Gp):
        opts = self.view_options(arm, Gp)
        if not opts:
            return None
        self.activate(arm, close=False)
        self.lift(arm, self.zsafe())
        for tcp, c, s in opts:
            r = self.mv(arm, (tcp[0], tcp[1], VIEW_Z), DOWN, c)
            if not r.get("moved", False):
                continue
            p, st = self.state(arm)
            ca = np.array(st["closing_dir"], float)
            sa = np.cross(DOWN, ca)[:2]
            if float(sa @ s) < 0.7:
                tcp2 = np.asarray(Gp[:2], float) + VIEW_K * unit(sa)
                print("  wrist took the other side: re-aiming")
                self.mv(arm, (tcp2[0], tcp2[1], VIEW_Z), DOWN, ca)
            fr = self.r.look([arm + "_wrist"])
            return View(fr[arm + "_wrist"], fine=True)
        print("  no wrist view of (%.0f, %.0f) with the %s arm" % (Gp[0], Gp[1], arm))
        return None

    def view_arms(self, Gp):
        """Arms that can look at Gp: the active one first, then the nearer one."""
        order = sorted(("left", "right"), key=lambda a: math.hypot(Gp[0] - BASES[a][0], Gp[1] - BASES[a][1]))
        for a in ("left", "right"):
            if self.mode[a] == "work":
                order = [a] + [b for b in order if b != a]
                break
        return [a for a in order if self.view_options(a, Gp)]

    def view_arm(self, Gp):
        arms = self.view_arms(Gp)
        return arms[0] if arms else None

    def wrist_look_any(self, Gp):
        for a in self.view_arms(Gp):
            v = self.wrist_look(a, Gp)
            if v is not None:
                return a, v
        return None, None

    # ---- perception
    def perceive(self):
        self.park("right")
        self.park("left")
        v = self.look_head()
        self.head_view = v
        det = detect_object(v)
        if det is None:
            print("no object found")
            return False
        tpl, H, nocc, kf = det
        self.tpl, self.H = tpl, H
        set_geom(H)
        self.pose = np.array([tpl.cx, tpl.cy, 0.0])
        cands = mark_candidates(self.r, v)
        self.mark_cands = cands
        print("mark candidates:", len(cands))
        goals = register_mark(v, tpl, H, cands)
        self.goals = self.dedup(goals)
        for g in self.goals:
            print("head goal %s score %.3f ratio %.2f pose (%.1f, %.1f, %.1f deg)" % (
                g["name"], g["score"], g["ratio"], g["pose"][0], g["pose"][1], math.degrees(g["pose"][2])))
        self.overlay(v, "head detection")
        if not self.goals:
            print("no mark found")
            return False
        try:
            self.precise_init()
        except Exception as e:
            print("precise init error", repr(e))
        self.wm_init()
        return True

    def dedup(self, goals):
        if not goals:
            return []
        best = goals[0]
        keep = []
        for g in goals:
            if g["score"] < best["score"] - 0.04:
                continue
            if math.hypot(g["pose"][0] - best["pose"][0], g["pose"][1] - best["pose"][1]) > 15.0:
                continue
            dup = False
            for k in keep:
                if abs(wrap(k["pose"][2] - g["pose"][2])) < math.radians(8.0):
                    dup = True
                    break
            if not dup:
                keep.append(g)
        return keep

    def precise_init(self):
        """Wrist looks: the object's template at 0.6 mm a pixel, then the mark's pose with it."""
        tpl0 = self.tpl
        obj_c = np.array([tpl0.cx, tpl0.cy])
        g0 = self.goals[0]["pose"]
        both = math.hypot(g0[0] - obj_c[0], g0[1] - obj_c[1]) < 95.0
        Gp = (obj_c + np.array(g0[:2])) / 2.0 if both else obj_c
        arm, v = self.wrist_look_any(Gp)
        if v is None:
            print("no wrist view possible of the object")
            both = False
        else:
            win = make_win(obj_c[0], obj_c[1], tpl0.rmax + 40.0)
            # top height from the wrist depth
            with np.errstate(invalid="ignore"):
                near = (np.hypot(v.P[..., 0] - obj_c[0], v.P[..., 1] - obj_c[1]) < tpl0.rmax) & \
                    (np.abs(v.Z - self.H) < 5.0)
            if near.sum() > 200:
                H2 = float(np.median(v.Z[near]))
                print("wrist top height %.1f (head %.1f)" % (H2, self.H))
                self.H = H2
                set_geom(H2)
            ins, known, occ = obj_cells(v, self.H, win)
            fp = cv2.dilate(largest_cc(ins).astype(np.uint8), disk(10)) > 0
            kfrac = float(known[fp].mean()) if fp.any() else 0.0
            area = float(ins.sum()) * G * G
            print("wrist object: area %.0f (head %.0f) known %.3f" % (area, tpl0.area, kfrac))
            if kfrac > 0.97 and 0.8 * tpl0.area < area < 1.25 * tpl0.area:
                tpl2 = Template(ins, win)
                self.tpl = tpl2
                self.pose = np.array([tpl2.cx, tpl2.cy, 0.0])
                print("precise template: area %.0f rho %.1f centre (%.1f, %.1f) holes %d" % (
                    tpl2.area, tpl2.rho, tpl2.cx, tpl2.cy, tpl2.nholes))
            else:
                print("keeping the head template")
            self.overlay(v, "wrist object")
        # the mark
        if not both and v is not None and self.goals[0]["score"] < 0.82:
            # a weak head detection (shadow? the mark half hidden behind the object?): look for the mark in this
            # close view of the object's surroundings too
            try:
                gl = register_mark(v, self.tpl, self.H, mark_candidates(self.r, v, ymin=-450.0))
                gl = [g for g in gl if g["score"] > max(0.85, self.goals[0]["score"] + 0.08)]
                if gl:
                    print("mark found near the object in the wrist view: score %.3f at (%.1f, %.1f)" % (
                        gl[0]["score"], gl[0]["pose"][0], gl[0]["pose"][1]))
                    g0 = gl[0]["pose"]
                    both = True
            except Exception as e:
                print("near-object mark search failed", repr(e))
        if not both:
            arm2, v = self.wrist_look_any(g0)
        goals = []
        if v is not None:
            cands = mark_candidates(self.r, v, ymin=-450.0)
            goals = register_mark(v, self.tpl, self.H, cands, near=(g0[0], g0[1], 45.0))
            goals = [g for g in goals if math.hypot(g["pose"][0] - g0[0], g["pose"][1] - g0[1]) < 25.0]
            for g in goals[:10]:
                print("   mark fit %-34s %.3f (%.2f, %.2f, %.2f deg)" % (
                    g["name"], g["score"], g["pose"][0], g["pose"][1], math.degrees(g["pose"][2])))
            goals = self.dedup(consensus(goals))
            for g in goals:
                try:
                    p2, info = refine_mark_edges(v, self.tpl, g["pose"])
                except Exception as e:
                    p2, info = g["pose"], "error %r" % (e,)
                dd = math.hypot(p2[0] - g["pose"][0], p2[1] - g["pose"][1])
                dth = abs(wrap(p2[2] - g["pose"][2]))
                print("   edge refinement: %s -> (%.2f, %.2f, %.2f deg), moved %.2f mm %.2f deg" % (
                    info, p2[0], p2[1], math.degrees(p2[2]), dd, math.degrees(dth)))
                if dd < 3.0 and dth < math.radians(3.0) and "edge points" in info:
                    g["pose"] = p2
            for g in goals:
                print("wrist goal %s score %.3f ratio %.2f pose (%.1f, %.1f, %.1f deg)" % (
                    g["name"], g["score"], g["ratio"], g["pose"][0], g["pose"][1], math.degrees(g["pose"][2])))
        if goals and goals[0]["score"] > 0.8:
            self.goals = goals
            self.overlay(v, "wrist mark")
        elif self.tpl is not tpl0:
            goals = register_mark(self.head_view, self.tpl, self.H, self.mark_cands)
            goals = self.dedup(goals)
            if goals:
                self.goals = goals
                print("head goals re-registered with the precise template: (%.1f, %.1f, %.1f deg) score %.3f" % (
                    goals[0]["pose"][0], goals[0]["pose"][1], math.degrees(goals[0]["pose"][2]), goals[0]["score"]))
                if v is not None:
                    # the close view could not segment the mark (an outline broken by a shadow...): its edges
                    # still tell where it is
                    for g in goals:
                        try:
                            p2, info = refine_mark_edges(v, self.tpl, g["pose"])
                        except Exception as e:
                            p2, info = g["pose"], "error %r" % (e,)
                        dd = math.hypot(p2[0] - g["pose"][0], p2[1] - g["pose"][1])
                        dth = abs(wrap(p2[2] - g["pose"][2]))
                        print("   edge refinement of the head goal: %s, moved %.2f mm %.2f deg" % (
                            info, dd, math.degrees(dth)))
                        if dd < 4.0 and dth < math.radians(4.0) and "edge points" in info:
                            g["pose"] = p2
            else:
                print("lost the goals with the precise template: back to the head template")
                self.tpl = tpl0
                self.pose = np.array([tpl0.cx, tpl0.cy, 0.0])

    def pick_goal(self, pose):
        best = None
        for g in self.goals:
            e = pose_err(self.tpl, pose, g["pose"])
            if best is None or e < best[0]:
                best = (e, g["pose"])
        return best[1]

    def err(self, pose, wxy=1.0):
        rho = self.tpl.rho
        best = None
        for g in self.goals:
            gp = g["pose"]
            e = math.sqrt(wxy * ((pose[0] - gp[0]) ** 2 + (pose[1] - gp[1]) ** 2) + (rho * wrap(pose[2] - gp[2])) ** 2)
            if best is None or e < best:
                best = e
        return best

    def rot_err(self, pose):
        g = self.pick_goal(pose)
        return abs(wrap(pose[2] - g[2]))

    def staging_goals(self):
        """If the object, once on the mark, could not be pushed in some directions (the far side out of reach),
        put a staging goal on the reachable side: turn the object there, then push it straight in."""
        dirs = [np.array([math.cos(k * math.pi / 4.0), math.sin(k * math.pi / 4.0)]) for k in range(8)]
        g = self.goals[0]["pose"]
        infeas = [d for d in dirs if not self.can_push(g, d)]
        if not infeas:
            return None
        s = np.sum(infeas, axis=0)
        if np.linalg.norm(s) < 0.5:
            return None
        m = unit(s)
        kk = 110.0
        for k in (50.0, 80.0, 110.0):
            st = (g[0] + k * m[0], g[1] + k * m[1], g[2])
            if all(self.can_push(st, d) for d in dirs):
                kk = k
                break
        print("goal cannot be pushed towards %s: staging %.0f mm along (%.2f, %.2f)" % (
            [tuple(np.round(d, 2)) for d in infeas], kk, m[0], m[1]))
        out = []
        for gg in self.goals:
            h = dict(gg)
            h["pose"] = np.array([gg["pose"][0] + kk * m[0], gg["pose"][1] + kk * m[1], gg["pose"][2]])
            out.append(h)
        return out

    def measure_in(self, v, pred):
        pose, sc, kf = measure_object(v, self.tpl, self.H, pred)
        if sc < 0.6:
            p2, s2 = redetect_object(v, self.tpl, self.H, pred)
            if p2 is not None and s2 > sc:
                pose, sc = p2, s2
        return pose, sc, kf

    def observe(self, pred, wrist_arm=None):
        """The object's pose after a push: head camera, or a wrist look if asked or if the head view is poor."""
        if wrist_arm is None:
            v = self.look_head()
            pose, sc, kf = self.measure_in(v, pred)
            if sc >= 0.7 and kf >= 0.65:
                # wait for a slippery object to stop
                for k in range(3):
                    try:
                        self.r.wait(0.15)
                    except Exception:
                        break
                    v = self.look_head()
                    p2, s2, k2 = measure_object(v, self.tpl, self.H, pose)
                    if s2 < 0.6:
                        break
                    still = (math.hypot(p2[0] - pose[0], p2[1] - pose[1]) < 0.8
                             and abs(wrap(p2[2] - pose[2])) < math.radians(0.6))
                    pose, sc = p2, s2
                    if still:
                        break
                self.precise = False
                return pose, sc
            print("  head view poor (score %.2f, known %.2f)" % (sc, kf))
            wrist_arm = self.view_arm(pred)
        if wrist_arm is None:
            return np.array(pred, float), 0.0
        Gp = np.array(pred[:2], float)
        if self.goals:
            g = self.pick_goal(pred)
            if math.hypot(g[0] - pred[0], g[1] - pred[1]) < 30.0:
                Gp = np.array(g[:2], float)
        v = self.wrist_look(wrist_arm, Gp)
        if v is None:
            return np.array(pred, float), 0.0
        pose, sc, kf = self.measure_in(v, pred)
        if sc >= 0.6:
            try:
                self.r.wait(0.15)
            except Exception:
                pass
            fr = self.r.look([wrist_arm + "_wrist"])
            v2 = View(fr[wrist_arm + "_wrist"], fine=True)
            p2, s2, k2 = measure_object(v2, self.tpl, self.H, pose)
            if s2 >= 0.6:
                pose, sc, v, kf = p2, s2, v2, k2
        if sc >= 0.7:
            try:
                p3, info = refine_object_edges(v, self.tpl, pose, self.H)
                dd = math.hypot(p3[0] - pose[0], p3[1] - pose[1])
                if "edge points" in info and dd < 2.5 and abs(wrap(p3[2] - pose[2])) < math.radians(2.5):
                    print("  object edges: %s, moved %.2f mm %.2f deg" % (
                        info, dd, math.degrees(wrap(p3[2] - pose[2]))))
                    pose = p3
            except Exception as e:
                print("  object edge refinement failed", repr(e))
        print("  wrist measure: score %.3f known %.2f" % (sc, kf))
        self.last_wrist_view = v
        self.precise = sc >= 0.7
        return pose, sc

    # ---- planning
    def t_push(self, arm, tcp0, D, cur):
        t = 0.0
        if self.mode[OTHER[arm]] == "work":
            t += 1.6
        if not self.closed[arm]:
            t += 0.9
        if self.mode[arm] != "work":
            t += 0.6
        t += float(np.linalg.norm(tcp0 - cur[arm])) / 250.0 + 0.9
        t += D / 50.0 * (1.8 if self.heavy else 1.0)
        return t

    def blacklisted(self, P0, u):
        for (bx, by, ux, uy) in self.black:
            if math.hypot(P0[0] - bx, P0[1] - by) < 8.0 and ux * u[0] + uy * u[1] > 0.94:
                return True
        return False

    def one_push(self, pose, b, n, da, gap, margin, Dmax, step, cur, wt, arms=("left", "right")):
        tpl = self.tpl
        R = rot2(pose[2])
        bw = np.array([pose[0], pose[1]]) + R @ b
        nw = R @ n
        u = rot2(da) @ (-nw)
        P0 = bw - gap * u
        tcp0 = P0 - (FRONT + self.delta) * u
        if self.blacklisted(P0, u):
            return None
        okarms = [a for a in arms if arm_ok(a, tcp0)]
        if not okarms:
            return None
        if footprint_blocked(tpl, pose, tcp0, u, margin, extra=max(0.0, self.delta)):
            return None
        if behind_blocked(tpl, pose, tcp0, u):
            return None
        kc, recs = simulate(tpl, pose, P0, u, (-LAT, LAT), Dmax, step=step, kr=self.kr)
        if kc is None or not recs:
            return None
        if self.gslide != 1.0:
            # the object goes further (or less far) than the model, by the fitted gain, once in contact
            recs = [(kc + (r[0] - kc) / self.gslide, r[1], r[2], r[3]) for r in recs]
        arr = np.array(recs)
        errs = np.array([self.err(r[1:4], self.plan_wxy) for r in arr])
        best = None
        for arm in okarms:
            feas = np.array([arm_ok(arm, tcp0 + d * u) for d in arr[:, 0]])
            if not feas.any():
                continue
            # the feasible prefix only
            lim = len(feas) if feas.all() else int(np.argmin(feas))
            if lim <= 0:
                continue
            e = errs[:lim] + 0.01 * (arr[:lim, 0] - kc)
            j = int(np.argmin(e))
            D = float(arr[j, 0])
            if D - kc < 0.3:
                continue
            if behind_blocked(tpl, arr[j, 1:4], tcp0 + D * u, u) or pinched(tpl, arr, tcp0, u, D):
                continue
            t1 = self.t_push(arm, tcp0, D, cur)
            v1 = float(errs[j]) + wt * t1
            if best is None or v1 < best["v1"]:
                # also where along this push the object is turned best (for turning pairs)
                aerr = np.abs((self.goal_th - arr[:lim, 3] + math.pi) % (2.0 * math.pi) - math.pi)
                jr = int(np.argmin(aerr + 0.002 * (arr[:lim, 0] - kc)))
                best = dict(arm=arm, tcp0=tcp0, u=u, P0=P0, D=D, kc=kc, p1=arr[j, 1:4].copy(), E1=float(errs[j]),
                            t1=t1, v1=v1, recs=arr, end=tcp0 + D * u, j_rot=jr, a_rot=float(aerr[jr]))
        return best

    def plan(self, pose, fine):
        tpl = self.tpl
        # while the object is turned far from the goal, turning matters more than where it is
        self.plan_wxy = 0.3 if self.rot_err(pose) > math.radians(12.0) else 1.0
        self.goal_th = float(self.pick_goal(pose)[2])
        E0 = self.err(pose, self.plan_wxy)
        cur = {}
        for arm in ("left", "right"):
            try:
                cur[arm] = self.state(arm)[0][:2]
            except Exception:
                cur[arm] = np.array(PARK[arm][:2])
        if fine:
            wt, gap, margin, step = 0.25, 7.0, 3.5, 0.5
            dangs = (0.0, math.radians(12.0), -math.radians(12.0))
            Dmax = min(45.0, 2.5 * E0 + 15.0)
            stride = 1
        else:
            wt, gap, margin, step = 0.02 * E0 + 0.4, 10.0, 6.0, 1.0
            dangs = (0.0, math.radians(22.0), -math.radians(22.0))
            # long pushes go wrong the most (a light grippy object went 242 mm instead of 158): at most ~110 mm
            Dmax = min(gap + FRONT + 115.0, 1.3 * E0 + 25.0)
            stride = 2
        samples = tpl.samples[::stride]
        cands = []
        for (b, n) in samples:
            for da in dangs:
                c = self.one_push(pose, b, n, da, gap, margin, Dmax, step, cur, wt)
                if c is not None:
                    cands.append(c)
        if not cands:
            return None, E0
        cands.sort(key=lambda c: c["v1"])
        top = cands[:16]
        a0 = abs(wrap(self.goal_th - pose[2]))
        if a0 > math.radians(2.0):
            # turning pushes, each stopped where the object is turned best: a first push that turns but also
            # shifts the object only pays off with a second push, which the lookahead below looks for
            rc = [c for c in cands if c["a_rot"] < a0 - math.radians(1.5)]
            rc.sort(key=lambda c: c["a_rot"])
            n_add = 0
            for c in rc:
                if n_add >= 8:
                    break
                arr = c["recs"]
                jr = c["j_rot"]
                Dr = float(arr[jr, 0])
                if Dr - c["kc"] < 0.5 or pinched(tpl, arr, c["tcp0"], c["u"], Dr):
                    continue
                r = dict(c)
                r["D"] = Dr
                r["p1"] = arr[jr, 1:4].copy()
                r["E1"] = self.err(r["p1"], self.plan_wxy)
                r["t1"] = self.t_push(c["arm"], c["tcp0"], Dr, cur)
                r["v1"] = r["E1"] + wt * r["t1"]
                r["end"] = c["tcp0"] + Dr * c["u"]
                r["turn"] = True
                top.append(r)
                n_add += 1
        # two-step lookahead
        samples2 = tpl.samples[::(2 if fine else 4)]
        for c in top:
            cur2 = dict(cur)
            cur2[c["arm"]] = c["end"]
            J2 = c["E1"]
            for (b, n) in samples2:
                c2 = self.one_push(c["p1"], b, n, 0.0, gap, margin, Dmax, max(step, 1.0), cur2, wt)
                if c2 is not None:
                    J2 = min(J2, c2["v1"])
            c["v2"] = wt * c["t1"] + J2
            # do not strand the object where the push it then needs is out of reach (also if it goes 40 % further)
            arr = c["recs"]
            Dover = c["kc"] + 1.4 * (c["D"] - c["kc"])
            jo = int(np.clip(np.searchsorted(arr[:, 0], Dover), 0, len(arr) - 1))
            for pp, pen in ((c["p1"], 60.0), (arr[jo, 1:4], 35.0)):
                gp = self.pick_goal(pp)
                dvec = np.array([gp[0] - pp[0], gp[1] - pp[1]])
                if np.linalg.norm(dvec) > 20.0 and not self.can_push(pp, unit(dvec)):
                    c["v2"] += pen
                    c["pen"] = pen
                    break
        top.sort(key=lambda c: c["v2"])
        best = top[0]
        if self.wm_ok:
            # predictive control with the world model: simulate the best few pushes as they would be executed,
            # correct each one's value by the world model's view of its outcome, weighted by how well each model
            # has predicted the pushes so far
            goal = self.pick_goal(pose)
            cand = top[:6]
            for c in cand:
                c["Dx"] = self.exec_D(c, fine, goal, quiet=True)
            dth = wrap(goal[2] - pose[2])
            if abs(dth) > math.radians(12.0):
                # turning pushes: the push model may misjudge them, the world model may know better
                cxy = np.array([pose[0], pose[1]])
                rot = []
                for c in cands:
                    if any(c is t for t in cand):
                        continue
                    u = c["u"]
                    pc = c["P0"] + c["kc"] * u
                    rvec = pc - cxy
                    tq = rvec[0] * u[1] - rvec[1] * u[0]
                    if tq * dth > 0 and abs(tq) > 0.45 * tpl.rho:
                        rot.append((abs(tq), c))
                rot.sort(key=lambda t: -t[0])
                used = []
                for lev, c in rot:
                    if len(used) >= 4:
                        break
                    if any(np.linalg.norm(c["P0"] - o["P0"]) < 15.0 for o in used):
                        continue
                    arr = c["recs"]
                    Dx = min(c["kc"] + 40.0, float(arr[-1, 0]))
                    while Dx > c["kc"] + 5.0 and not arm_ok(c["arm"], c["tcp0"] + Dx * c["u"]):
                        Dx -= 5.0
                    if Dx <= c["kc"] + 5.0 or pinched(tpl, arr, c["tcp0"], c["u"], Dx):
                        continue
                    j = int(np.clip(np.searchsorted(arr[:, 0], Dx), 0, len(arr) - 1))
                    c = dict(c)
                    c["Dx"] = Dx
                    c["D"] = Dx
                    c["p1"] = arr[j, 1:4].copy()
                    c["E1"] = self.err(c["p1"], self.plan_wxy)
                    c["t1"] = self.t_push(c["arm"], c["tcp0"], Dx, cur)
                    c["v2"] = c["E1"] + wt * c["t1"]
                    c["turn"] = True
                    used.append(c)
                cand = cand + used
            self.wm_gripped = []
            preds = self.wm_predict([(c, c["Dx"]) for c in cand])
            grips = self.wm_gripped if len(self.wm_gripped) == len(cand) else [False] * len(cand)
            w = self.wm_trust()
            scores = []
            for c, pw, gr in zip(cand, preds, grips):
                arr = c["recs"]
                j = int(np.clip(np.searchsorted(arr[:, 0], c["Dx"]), 0, len(arr) - 1))
                Eq = self.err(arr[j, 1:4], self.plan_wxy)
                c["p_wm"] = pw
                c["v3"] = c["v2"] + (0.0 if pw is None else w * (self.err(pw, self.plan_wxy) - Eq))
                if gr:
                    c["v3"] = 1e6   # the world model says the fingers would hold the object: never
                    print("  world model: this push would grip the object: dropped")
                scores.append(round(float(c["v3"]), 2))
            best = min(cand, key=lambda c: c["v3"])
            try:
                self.r.wm_note({"decision": {"candidates": len(cand), "chosen": cand.index(best), "nominal": 0,
                                             "scores": scores, "wm_weight": round(w, 2)}})
            except Exception:
                pass
            if best is not top[0]:
                print("  world model re-ranked the pushes (weight %.2f)%s: %s" % (
                    w, " - a turning push" if best.get("turn") else "", scores))
        # accept a push only if it is expected to help (by the blend of both models when the world model ran)
        # (the stranding penalty only ranks the pushes: it does not decide whether to push at all)
        e1 = best["E1"]
        if "v3" in best and best["v3"] < 1e5:
            e1 = best["E1"] + (best["v3"] - best["v2"])
        val = best.get("v3", best["v2"]) - best.get("pen", 0.0)
        if val > E0 - (0.05 if fine else 0.5) and e1 > E0 - 0.05:
            if fine:
                return None, E0
            # far from the goal, giving up is never better: take the push that brings the object nearest
            # (plain pose error, both models blended), if it brings it nearer at all
            E0u = self.err(pose)
            pool = [c for c in top if c.get("v3", 0.0) < 1e5]
            for c in pool:
                pq = c["p1"]
                eu = self.err(pq)
                if c.get("p_wm") is not None:
                    eu = eu + self.wm_trust() * (self.err(c["p_wm"]) - eu)
                c["eu"] = eu
            pool = [c for c in pool if c["eu"] < E0u - 2.0]
            if any(c.get("pen", 0.0) == 0.0 for c in pool):
                pool = [c for c in pool if c.get("pen", 0.0) == 0.0]
            if not pool:
                print("  no push brings the object nearer (plain error %.1f)" % E0u)
                return None, E0
            best = min(pool, key=lambda c: c["eu"])
            print("  taking the push that brings the object nearest: %.1f -> %.1f mm" % (E0u, best["eu"]))
        return best, E0

    def exec_D(self, plan, fine, goal, quiet=False):
        """The TCP travel to execute for a planned push (a little short in the fine phase; 70 % when going past the
        goal could not be undone because the far side is out of reach)."""
        f = 0.9 if fine else 1.0
        if not self.can_push(goal, -np.asarray(plan["u"], float)):
            f = min(f, 0.7)
            if not quiet:
                print("  the far side is out of reach: pushing %.0f%% of the way" % (100 * f))
        return plan["kc"] + max(0.4, (plan["D"] - plan["kc"]) * f)

    def wm_fit(self, t0, t1, old, obs, sz):
        """Model adaptation in the world model: replay the joint actions the robot executed for this push, from
        the pose observed before it, under a grid of (friction, mass); keep the pair that reproduces the observed
        outcomes of all pushes so far best."""
        if not (self.wm_ok and self.wm_adapt) or t1 - t0 < 0.2:
            return
        self.n_fit_calls += 1
        if len(self.wm_hist) >= 4 and self.n_fit_calls % 3 != 0:
            return   # the fit settles after a few pushes: save the world model's budget
        got = self.r.wm_actions(since_s=t0, until_s=t1)
        acts = got.get("actions", []) if isinstance(got, dict) else []
        if not acts or len(acts) > 190:
            return
        rho = self.tpl.rho
        errs = np.zeros(len(WM_GRID))
        for k, (mu, mass) in enumerate(WM_GRID):
            est = self.wm_estimate(old)
            est["mu"], est["mass"] = mu, mass
            self.r.wm_reset(estimate=est, absent="keep", at_s=t0)
            res = self.r.wm_simulate([[["actions", acts]]], horizon_s=len(acts) * 0.04 + 1.0, settle_s=0.3)
            b = res[0].get("bodies", {}).get("w_obj") if res and res[0].get("ok", False) else None
            if b is None:
                errs[k] = 50.0
            else:
                errs[k] = math.hypot(b["pos"][0] - obs[0], b["pos"][1] - obs[1]) + \
                    rho * abs(wrap(quat_yaw(b["quat"]) - obs[2]))
        self.wm_hist.append(errs / sz)
        tot = np.sum(self.wm_hist, axis=0)
        k = int(np.argmin(tot))
        self.wm_mu, self.wm_mass = WM_GRID[k]
        print("  world-model fit over %d pushes: friction %.2f mass %.2f kg (replay errors %s mm)" % (
            len(self.wm_hist), self.wm_mu, self.wm_mass, np.round(errs, 1).tolist()))

    def wm_trust(self):
        eq, ew = self.err_qs, self.err_wm
        return float(np.clip(eq / max(eq + ew, 1e-6), 0.15, 0.9))

    # ---- world model
    def wm_estimate(self, pose):
        if self.wm_adapt or self.wm_margin is None:
            margin = float(np.clip(self.delta - 1.0, 0.0, 4.0))
        else:
            margin = self.wm_margin
        return {"pieces": self.wm_pieces, "pose": [float(pose[0]), float(pose[1]), float(pose[2])],
                "thick": float(max(8.0, self.H - margin)), "mass": self.wm_mass, "mu": self.wm_mu,
                "margin": margin, "name": "w_obj"}

    def wm_init(self):
        self.wm_ok = False
        try:
            av = self.r.wm_available()
            if not (isinstance(av, dict) and av.get("simulation", False)):
                print("world model: not available")
                return
            self.wm_adapt = bool(av.get("dynamics_adaptation", False))
            self.wm_margin = float(np.clip(self.delta - 1.0, 0.0, 4.0))
            self.wm_pieces = template_pieces(self.tpl)
            st = self.r.wm_reset(estimate=self.wm_estimate(self.pose), absent="keep")
            b = st.get("bodies", {}).get("w_obj") if isinstance(st, dict) else None
            if b is None:
                print("world model: my object is not built (the model world has no model()): not used")
                return
            p = b["pos"]
            if math.hypot(p[0] - self.pose[0], p[1] - self.pose[1]) > 3.0 or not st.get("physical", True):
                print("world model: object built at", p, "not where asked: not used")
                return
            self.wm_ok = True
            print("world model: object of %d pieces built (dynamics adaptation %s)" % (
                len(self.wm_pieces), self.wm_adapt))
        except Exception as e:
            print("world model unavailable:", repr(e))

    def wm_commands(self, plan, D):
        arm = plan["arm"]
        u = np.asarray(plan["u"], float)
        c = [float(u[0]), float(u[1]), 0.0]
        tcp0 = plan["tcp0"]
        zs = self.zsafe()
        cmds = []
        if not self.closed[arm]:
            cmds.append(["set_gripper", arm, 0.0])
        p, st = self.state(arm)
        if p[2] < zs - 3.0:
            cmds.append(["move", arm, [float(p[0]), float(p[1]), zs], list(st["approach_dir"]),
                         list(st["closing_dir"]), False])
        cmds.append(["move", arm, [float(tcp0[0]), float(tcp0[1]), zs], [0.0, 0.0, -1.0], c, False])
        cmds.append(["move", arm, [float(tcp0[0]), float(tcp0[1]), PUSH_Z], [0.0, 0.0, -1.0], c, False])
        end = tcp0 + D * u
        cmds.append(["move", arm, [float(end[0]), float(end[1]), PUSH_Z], [0.0, 0.0, -1.0], c, not self.heavy])
        bk = end - 5.0 * u
        cmds.append(["move", arm, [float(bk[0]), float(bk[1]), PUSH_Z], [0.0, 0.0, -1.0], c, False])
        return cmds

    def wm_predict(self, plans):
        """Simulate the pushes (plan, D) in the world model from the current estimate: predicted poses."""
        if not self.wm_ok:
            return [None] * len(plans)
        try:
            self.r.wm_reset(estimate=self.wm_estimate(self.pose), absent="keep")
            res = self.r.wm_simulate([self.wm_commands(p, D) for p, D in plans], horizon_s=12.0, settle_s=0.3)
            out = []
            self.wm_gripped = []
            for r in res:
                b = r.get("bodies", {}).get("w_obj") if r.get("ok", False) else None
                gr = r.get("gripped", {}) if isinstance(r, dict) else {}
                self.wm_gripped.append(bool(gr) and "w_obj" in gr)
                out.append(None if b is None else np.array([b["pos"][0], b["pos"][1], quat_yaw(b["quat"])]))
            return out
        except Exception as e:
            print("world model error:", repr(e))
            self.wm_fail += 1
            if self.wm_fail > 3:
                self.wm_ok = False
            return [None] * len(plans)

    # ---- execution
    def chunk_push(self, arm, tcp0, u, pos, D, a, c):
        n = 0
        while pos < D - 0.3 and n < 120:
            n += 1
            if self.tleft() < self.reserve() + 1.0:
                break
            nxt = min(D, pos + 3.0)
            q = tcp0 + nxt * u
            r = self.mv(arm, (q[0], q[1], PUSH_Z), a, c)
            pos = nxt
            if "short" in str(r.get("why", "")):
                print("  push held up")
                break

    def execute(self, plan, D):
        arm = plan["arm"]
        u = np.asarray(plan["u"], dtype=float)
        a = DOWN
        c = np.array([u[0], u[1], 0.0])
        tcp0 = plan["tcp0"]
        zs = self.zsafe()
        self.activate(arm)
        self.lift(arm, zs)
        r = self.mv(arm, (tcp0[0], tcp0[1], zs), a, c)
        if not r.get("moved", False):
            # far out: the arm reaches further low down; come in lower (fingertips 15 mm over the object)
            zl = (self.H if self.H is not None else 40.0) + 15.0 + 13.0
            print("  transit refused (%s): trying lower" % str(r.get("why", ""))[:40])
            r = self.mv(arm, (tcp0[0], tcp0[1], zl), a, c)
            if not r.get("moved", False):
                print("  transit refused:", r.get("why", ""))
                return False
        r = self.mv(arm, (tcp0[0], tcp0[1], PUSH_Z), a, c)
        if not r.get("moved", False) or not r.get("done", False):
            print("  descent failed:", r.get("why", ""))
            self.lift(arm, zs)
            return False
        end = tcp0 + D * u
        if not self.heavy:
            r = self.mv(arm, (end[0], end[1], PUSH_Z), a, c, True)
            p, st = self.state(arm)
            prog = float((p[:2] - tcp0) @ u)
            if prog < D - 1.5 and "contact" in str(r.get("why", "")):
                # the knock of the first touch can trip the force limit: try once more from here
                r = self.mv(arm, (end[0], end[1], PUSH_Z), a, c, True)
                p, st = self.state(arm)
                prog2 = float((p[:2] - tcp0) @ u)
                if prog2 < D - 1.5 and "contact" in str(r.get("why", "")):
                    print("  stopped on contact at %.1f, then %.1f of %.1f mm (contact predicted at %.1f): pushing "
                          "in steps" % (prog, prog2, D, plan["kc"]))
                    if prog2 - prog < 2.5:
                        self.heavy = True
                    self.chunk_push(arm, tcp0, u, max(0.0, prog2), D, a, c)
        else:
            pre = max(0.0, plan["kc"] - 4.0)
            if pre > 0.5:
                q = tcp0 + pre * u
                self.mv(arm, (q[0], q[1], PUSH_Z), a, c)
            self.chunk_push(arm, tcp0, u, pre, D, a, c)
        p, st = self.state(arm)
        self.last_travel = float((p[:2] - tcp0) @ u)
        bk = p[:2] - 5.0 * u
        self.mv(arm, (bk[0], bk[1], PUSH_Z), a, c)
        self.mv(arm, (bk[0], bk[1], zs), a, c)
        return True

    # ---- main loop
    def can_push(self, pose, d):
        """Is there a reachable pusher placement that pushes the object (at pose) along direction d?"""
        R = rot2(pose[2])
        c = np.array([pose[0], pose[1]])
        for (b, n) in self.tpl.samples[::2]:
            u = -(R @ n)
            if float(u @ d) < 0.85:
                continue
            tcp = c + R @ b - (8.0 + FRONT + self.delta) * u
            if (arm_ok("left", tcp) or arm_ok("right", tcp)) and \
                    not footprint_blocked(self.tpl, pose, tcp, u, 3.0, extra=max(0.0, self.delta)):
                return True
        return False

    def loop(self):
        fails = 0
        relooks = 0
        if self.true_goals is None:
            self.true_goals = self.goals
            self.staging = False
            try:
                st = self.staging_goals() if self.err(self.pose) > 30.0 else None
            except Exception as e:
                print("staging error", repr(e))
                st = None
            if st is not None:
                self.goals = st
                self.staging = True
        for it in range(120):
            tl = self.tleft()
            if tl < self.reserve() + 5.0:
                print("time is short: stopping")
                break
            wall = time.time() - self.wall0
            if wall > 900.0 and self.wm_ok:
                print("wall clock %.0f s: world model off for the rest" % wall)
                self.wm_ok = False
            if wall > 1200.0:
                print("wall clock %.0f s: finishing" % wall)
                break
            if self.staging and ((self.err(self.pose) < 12.0 and self.rot_err(self.pose) < math.radians(6.0))
                                 or tl < 45.0):
                print("staging done: on to the mark")
                self.goals = self.true_goals
                self.staging = False
            goal = self.pick_goal(self.pose)
            cov = coverage(self.tpl, self.pose, goal)
            E0 = self.err(self.pose)
            target = 0.972 if tl > 40.0 else (0.963 if tl > 22.0 else 0.956)
            print("t=%.1f pose (%.1f, %.1f, %.1f) err %.2f mm cov %.3f %s delta %.1f g %.2f kr %.2f" % (
                100.0 - tl, self.pose[0], self.pose[1], math.degrees(self.pose[2]), E0, cov,
                "precise" if self.precise else "head", self.delta, self.gslide, self.kr))
            fine = E0 < 12.0
            if fine and not self.precise and relooks < 2:
                relooks += 1
                arm = self.view_arm(self.pose)
                pose, sc = self.observe(self.pose, wrist_arm=arm)
                if sc >= 0.6:
                    self.pose = pose
                continue
            if cov >= target and (self.precise or relooks >= 2) and not self.staging:
                break
            plan, E0 = self.plan(self.pose, fine)
            if plan is None:
                print("no useful push found")
                if not self.precise and relooks < 2:
                    relooks += 1
                    pose, sc = self.observe(self.pose, wrist_arm=self.view_arm(self.pose))
                    if sc >= 0.6:
                        self.pose = pose
                    continue
                break
            relooks = 0
            D = self.exec_D(plan, fine, goal)
            recs = plan["recs"]
            j = int(np.clip(np.searchsorted(recs[:, 0], D), 0, len(recs) - 1))
            pred = recs[j, 1:4].copy()
            print("  push %s u=(%.2f, %.2f) tcp0 (%.1f, %.1f) D=%.1f contact at %.1f -> predicted err %.2f (v2 %.2f)" % (
                plan["arm"], plan["u"][0], plan["u"][1], plan["tcp0"][0], plan["tcp0"][1], D, plan["kc"],
                plan["E1"], plan.get("v2", -1)))
            old = self.pose.copy()
            was_precise = self.precise
            if "p_wm" in plan and abs(plan.get("Dx", -1.0) - D) < 0.01:
                p_wm = plan["p_wm"]
            else:
                self.wm_gripped = []
                p_wm = self.wm_predict([(plan, D)])[0]
                if self.wm_gripped and self.wm_gripped[0]:
                    print("  world model: this push would grip the object: skipped")
                    self.black.append((plan["P0"][0], plan["P0"][1], plan["u"][0], plan["u"][1]))
                    continue
            t_start = 100.0 - self.tleft()
            ok = self.execute(plan, D)
            t_end = 100.0 - self.tleft()
            if not ok:
                fails += 1
                self.black.append((plan["P0"][0], plan["P0"][1], plan["u"][0], plan["u"][1]))
                if fails > 6:
                    break
                continue
            wrist = plan["arm"] if fine else None
            pose, sc = self.observe(pred, wrist_arm=wrist)
            if sc < 0.5:
                print("  object not found after push; using the prediction")
                self.pose = pred
                self.precise = False
                continue
            moved = math.hypot(pose[0] - old[0], pose[1] - old[1]) + self.tpl.rho * abs(wrap(pose[2] - old[2]))
            dpp = pred[:2] - old[:2]
            dpa = pose[:2] - old[:2]
            nn = float(dpp @ dpp)
            pmove = math.sqrt(nn) + self.tpl.rho * abs(wrap(pred[2] - old[2]))
            print("  moved %.1f (predicted %.1f)" % (moved, pmove))
            rho = self.tpl.rho

            def perr(p):
                return math.hypot(p[0] - pose[0], p[1] - pose[1]) + rho * abs(wrap(p[2] - pose[2]))
            print("  prediction errors: push model %.1f mm, world model %s" % (
                perr(pred), "-" if p_wm is None else "%.1f mm (wm pose %.1f, %.1f, %.1f)" % (
                    perr(p_wm), p_wm[0], p_wm[1], math.degrees(p_wm[2]))))
            if p_wm is not None and sc >= 0.6:
                # how much to trust each model: running mean of their errors on the pushes made (scaled by size)
                sz = 2.0 + 0.15 * max(moved, pmove)
                self.err_qs = 0.7 * self.err_qs + 0.3 * perr(pred) / sz
                self.err_wm = 0.7 * self.err_wm + 0.3 * perr(p_wm) / sz
                try:
                    self.wm_fit(t_start, t_end, old, pose, sz)
                except Exception as e:
                    print("  wm fit error", repr(e))
            if moved < 0.6 and pmove > 1.0:
                self.nmiss += 1
                self.black.append((plan["P0"][0], plan["P0"][1], plan["u"][0], plan["u"][1]))
                print("  push missed the object: blacklisted")
            try:
                self.fit_model(old, plan, self.last_travel, pose, was_precise and self.precise, moved)
            except Exception as e:
                print("  fit error", repr(e))
            self.pose = pose

    def fit_model(self, old, plan, D, obs, precise, moved):
        """Model adaptation: replay every executed push in the push model under a grid of (contact offset delta,
        turning resistance kr, travel gain g); keep the triple that reproduces all observed outcomes best."""
        rho = self.tpl.rho
        u = np.asarray(plan["u"], float)
        tcp0 = np.asarray(plan["tcp0"], float)
        table = np.zeros((len(FIT_DELTA), len(FIT_KR), len(FIT_G)))
        for i, dl in enumerate(FIT_DELTA):
            P0 = tcp0 + (FRONT + dl) * u
            for k, kr in enumerate(FIT_KR):
                kc, recs = simulate(self.tpl, old, P0, u, (-LAT, LAT), 2.6 * D + 12.0,
                                    step=(0.5 if D < 30.0 else 1.0), kr=kr)
                arr = np.array(recs) if recs else None
                for m, g in enumerate(FIT_G):
                    if kc is None or arr is None or D <= kc:
                        p = old
                    else:
                        Dm = kc + g * (D - kc)
                        j = int(np.searchsorted(arr[:, 0], Dm))
                        p = old if j == 0 and Dm < arr[0, 0] - 0.5 else arr[min(j, len(arr) - 1), 1:4]
                    table[i, k, m] = math.hypot(p[0] - obs[0], p[1] - obs[1]) + rho * abs(wrap(p[2] - obs[2]))
        w = (1.0 if precise else 0.6) / (2.0 + 0.1 * moved)
        self.fit_hist.append(w * table)
        tot = sum(self.fit_hist) + self.fit_prior
        i, k, m = np.unravel_index(int(np.argmin(tot)), tot.shape)
        cur = (self.delta, self.kr, self.gslide)
        self.delta, self.kr, self.gslide = float(FIT_DELTA[i]), float(FIT_KR[k]), float(FIT_G[m])
        print("  model fit over %d pushes: delta %.1f kr %.2f g %.2f (was %.1f %.2f %.2f); this push's error %.1f "
              "-> %.1f mm" % (len(self.fit_hist), self.delta, self.kr, self.gslide, cur[0], cur[1], cur[2],
                              float(np.min(table)), float(table[i, k, m])))

    def verify(self):
        arm = self.view_arm(self.pose)
        pose, sc = self.observe(self.pose, wrist_arm=arm)
        if sc < 0.6:
            return None
        self.pose = pose
        cov = coverage(self.tpl, pose, self.pick_goal(pose))
        print("verify: pose (%.1f, %.1f, %.1f) cov %.3f" % (pose[0], pose[1], math.degrees(pose[2]), cov))
        try:
            self.overlay(self.last_wrist_view, "final wrist")
        except Exception:
            pass
        return cov


def run(robot, task):
    rn = Runner(robot)
    ok = False
    try:
        ok = rn.perceive()
    except Exception as e:
        print("perception error", repr(e))
    if ok:
        for rnd in range(2):
            try:
                rn.loop()
            except Exception as e:
                print("loop error", repr(e))
            if rn.tleft() < rn.reserve() + 6.0:
                break
            try:
                cov = rn.verify()
            except Exception as e:
                print("verify error", repr(e))
                cov = None
            if cov is None or cov >= 0.96:
                break
    try:
        rn.finish_all()
    except Exception as e:
        print("final finish error", repr(e))
