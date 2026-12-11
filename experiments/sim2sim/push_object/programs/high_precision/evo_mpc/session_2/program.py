import math
import time
import numpy as np
import cv2

# ================================================================ constants
G = 1.0                 # grid resolution, mm per cell
BASES = {"left": np.array([-300.0, -450.0]), "right": np.array([300.0, -450.0])}
PARK = {"left": (-380.0, -320.0, 260.0), "right": (380.0, -320.0, 260.0)}
READY = {"left": (-290.0, -300.0, 215.0), "right": (290.0, -300.0, 215.0)}
PARK_C = (0.0, 1.0, 0.0)
DOWN = np.array([0.0, 0.0, -1.0])
SAM_PROMPTS = ["letter", "letter shape", "flat colored shape on the table",
               "sticker", "painted marking on the table", "outline of a letter"]
# finger model (measured in the world model against a fixed box): fingers closed, tilted TILT deg forward along the
# push direction, closing along it: the front finger's face is vertical, FACE_T mm ahead of the TCP, flat over
# about +-8 mm across and rounded to about +-17 mm.
TILT = 25.0
FACE_T = 7.7
TIP_Z = 3.0             # fingertip height above the table while pushing
GAP = 8.0               # free travel before the face reaches the object
FOOT_BACK = 34.0        # footprint of the fingers near the table, behind the TCP (mm)
FOOT_LAT = 21.0         # ... and to each side
CLEAR = 3.0             # clearance to the object when lowering next to it
SPAN = 12.0             # half width of the pushing face (analytic model)
MU_C = 0.5              # finger friction
XLIM = 150.0            # left arm works at x <= XLIM, right arm at x >= -XLIM
REACH = 540.0           # max TCP distance from the arm's base while pushing
REACH_DOWN = 490.0      # pushes with the fingers straight down reach this far from the arm's base
SEGS = (3.0, 6.0, 10.0, 15.0, 21.0, 28.0, 36.0, 46.0, 58.0, 72.0, 90.0, 110.0)
SEGS_FINE = (1.5, 3.0, 4.5, 6.0, 8.0, 10.0, 13.0, 16.0, 20.0, 25.0, 30.0)
SEGS_UF = (0.75, 1.5, 2.25, 3.0, 4.0, 5.0, 6.5, 8.0, 10.0, 13.0)
DIAG = True   # print extra perception diagnostics
SAM_DU = 0    # (integer pixel shift of segmentation masks: replaced by the column-dependent correction below)
SAM_U0 = 1.778     # segmentation-mask column correction du = SAM_U0 - SAM_U1 * u (px)
SAM_U1 = 0.00339
SAM_DY_MM = 0.45   # residual world-y bias of segmentation-based goals
GOAL_CHECK = False  # near-goal re-registration on mark slivers: one-sided views bias it (practice s1: 2 mm off)
IMP = 0.15          # a push "improves" if it lowers the objective J by more than this
CAM = np.array([0.0, -410.0, 543.0])   # head camera


# ================================================================ utilities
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


# ================================================================ camera view
class View:
    def __init__(self, frame):
        self.f = frame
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
    pts = grid_pts(win, Hh)
    u, v, ok = view.proj(pts)
    Pp = view.P[v, u]
    with np.errstate(invalid="ignore"):
        zp = Pp[:, 2]
        fin = ok & np.isfinite(zp)
        dxy = np.hypot(Pp[:, 0] - pts[:, 0], Pp[:, 1] - pts[:, 1])
        ins = fin & (np.abs(zp - Hh) < 2.5) & (dxy < 5.0)
        dcell = np.linalg.norm(pts - view.eye[None, :], axis=1)
        dpix = view.dist[v, u]
        occ = fin & (~ins) & (dpix < dcell - 6.0) & (zp > Hh + 3.0)
    known = ok & (~occ)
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


# ================================================================ template
class Template:
    def __init__(self, mask_win, win):
        x0, y0, W, Hh = win
        m = fill_holes(largest_cc(mask_win))
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, disk(1)) > 0
        m = fill_holes(largest_cc(m))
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

    def make_contour(self, step=5.0):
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

    def warp(self, pose, win):
        x0, y0, W, Hh = win
        x, y, th = pose
        c, s = math.cos(th), math.sin(th)
        ct = self.ct
        tx = (x - x0) / G - (c * ct - s * ct)
        ty = (y - y0) / G - (s * ct + c * ct)
        M = np.float32([[c, -s, tx], [s, c, ty]])
        return cv2.warpAffine(self.T, M, (W, Hh), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def refine(tpl, M, K, win, pose, steps=None):
    if steps is None:
        steps = ((3.0, 3.0), (1.5, 1.5), (0.75, 0.75), (0.35, 0.35), (0.2, 0.15))
    best = np.array(pose, dtype=float)
    bs = iou(tpl.warp(best, win), M, K)
    for dp, dad in steps:
        da = math.radians(dad)
        moves = ((dp, 0, 0), (-dp, 0, 0), (0, dp, 0), (0, -dp, 0), (0, 0, da), (0, 0, -da))
        for it in range(25):
            improved = False
            for d in moves:
                cand = best + np.array(d)
                sc = iou(tpl.warp(cand, win), M, K)
                if sc > bs + 1e-7:
                    bs = sc
                    best = cand
                    improved = True
            if not improved:
                break
    best[2] = wrap(best[2])
    return best, bs


def robust_cov(tpl, p, g, dxy=0.6, dth_deg=0.4):
    """Coverage if the estimates were off by a plausible perception error (the worst of a few such errors)."""
    dth = math.radians(dth_deg)
    worst = coverage(tpl, p, g)
    for d in ((dxy, 0, 0), (-dxy, 0, 0), (0, dxy, 0), (0, -dxy, 0), (0, 0, dth), (0, 0, -dth)):
        worst = min(worst, coverage(tpl, (p[0] + d[0], p[1] + d[1], p[2] + d[2]), g))
    return worst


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


# ================================================================ perception
def table_region(view, ymin=-370.0):
    P = view.P
    with np.errstate(invalid="ignore"):
        return view.fin & (P[..., 0] > -690) & (P[..., 0] < 690) & (P[..., 1] > ymin) & (P[..., 1] < 490)


def object_components(view, zlo, zhi):
    with np.errstate(invalid="ignore"):
        m = table_region(view) & (view.Z > zlo) & (view.Z < zhi)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
    comps = []
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a >= 60:
            comps.append((a, lab == i))
    comps.sort(key=lambda t: -t[0])
    return comps


def detect_object(view):
    comps = object_components(view, 4.0, 110.0)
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
    fp = cv2.dilate(largest_cc(ins).astype(np.uint8), disk(15)) > 0
    nocc = int((occ & fp).sum())
    print("object: H=%.1f area=%.0f rmax=%.1f rho=%.1f centre=(%.1f, %.1f) occluded cells=%d"
          % (Hobj, tpl.area, tpl.rmax, tpl.rho, tpl.cx, tpl.cy, nocc))
    return tpl, Hobj, nocc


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


def mark_candidates(robot, view):
    Z = view.Z
    tab = table_region(view, -390.0)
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
                        cands.append(("colour>%.1f/c%d" % (thr, k), lab == (j + 1)))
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
            if SAM_DU > 0:
                # the segmentation masks sit ~1 px left of the image (measured: marks registered ~0.9 px left of
                # where the depth-measured object ends up on them): shift right
                sh = np.zeros_like(mask)
                sh[:, SAM_DU:] = mask[:, :-SAM_DU]
                mask = sh
            mm = mask & base
            nm = int(mm.sum())
            nr = int((mask & raised).sum())
            if nm < 40 or nr > nm:
                continue
            cands.append(("sam:" + ph, mm))
    return cands


def diag_alignment(view):
    """DIAG: colour vs depth edge columns of the table's left/right borders (pixel alignment check)."""
    try:
        rgb = view.rgb.astype(np.float32)
        tablec = (rgb[..., 0] - rgb[..., 2]) > 40.0
        with np.errstate(invalid="ignore"):
            tabled = view.fin & (np.abs(view.Z) < 3.0)
        dl, dr = [], []
        for v in range(70, 260, 6):
            cc = np.nonzero(tablec[v, :])[0]
            dd = np.nonzero(tabled[v, :])[0]
            if len(cc) < 50 or len(dd) < 50:
                continue
            # sub-pixel colour edge: fraction of the boundary pixel's "table-ness"
            dl.append(float(cc[0] - dd[0]))
            dr.append(float(cc[-1] - dd[-1]))
        if dl:
            print("  DIAG align: left edge colour-depth %.2f px (n %d), right edge %.2f px" % (
                float(np.median(dl)), len(dl), float(np.median(dr))))
    except Exception as e:
        print("  DIAG align failed", repr(e))


def goal_ok(pose):
    x, y = float(pose[0]), float(pose[1])
    if abs(x) > 640.0 or y < -540.0 or y > 440.0:
        return False
    d = min(float(np.linalg.norm(np.array([x, y]) - BASES[a])) for a in BASES)
    return d < 660.0


def register_mark(view, tpl, Hobj, cands):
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
        angs = np.radians(np.arange(0.0, 360.0, 4.0))
        scs = np.array([iou(tpl.warp((c[0], c[1], a), win), M, K) for a in angs])
        results.append(dict(name=name, win=win, M=M, K=K, c=c, angs=angs, scs=scs, ratio=ratio, robo=robo, pm=pm))
    results.sort(key=lambda r: -float(r["scs"].max()))
    if DIAG:
        for r in results[:12]:
            i = int(np.argmax(r["scs"]))
            pz, sz = refine(tpl, r["M"], r["K"], r["win"], (r["c"][0], r["c"][1], r["angs"][i]))
            print("  DIAG reg %-34s score %.3f ratio %.2f pose (%.2f, %.2f, %.2f)" % (
                r["name"], sz, r["ratio"], pz[0], pz[1], math.degrees(pz[2])))
    goals = []
    for r in results[:6]:
        scs = r["scs"]
        n = len(scs)
        idx = [i for i in range(n) if scs[i] >= scs[(i - 1) % n] and scs[i] >= scs[(i + 1) % n]]
        idx.sort(key=lambda i: -scs[i])
        for i in idx[:3]:
            if scs[i] < scs.max() - 0.15:
                continue
            pose, sc = refine(tpl, r["M"], r["K"], r["win"], (r["c"][0], r["c"][1], r["angs"][i]))
            if r["name"].startswith("sam:"):
                # segmentation masks sit left of the image by an amount linear in the column (measured in
                # practice over 8 scenes against true mark positions: -1.78 + 0.00339 u px, residual 0.1 px)
                try:
                    uvp, dep = view.f.project(np.array([[pose[0], pose[1], 0.0]]))
                    uc = float(np.asarray(uvp, float).reshape(-1, 2)[0, 0])
                    zc = float(np.asarray(dep, float).reshape(-1)[0])
                    du = float(np.clip(SAM_U0 - SAM_U1 * uc, -0.6, 1.6))
                    pose[0] += du * zc / float(view.f.fx)
                except Exception as e:
                    print("  SAM correction failed", repr(e))
                pose[1] -= SAM_DY_MM     # residual bias of segmentation-based goals (measured in practice)
            if not goal_ok(pose):
                print("  goal off the table / out of reach rejected: (%.0f, %.0f)" % (pose[0], pose[1]))
                continue
            goals.append(dict(score=sc, pose=pose, name=r["name"], win=r["win"], robo=r["robo"], ratio=r["ratio"],
                              pm=r["pm"]))
    goals.sort(key=lambda g: -g["score"])
    return goals


def colour_feats(rgb):
    f = np.asarray(rgb, np.float32)
    S = f.sum(axis=-1) + 30.0
    return np.stack([f[..., 0] / S, f[..., 1] / S, np.log(S)], axis=-1)


class ColourModel:
    """Gaussian colour clusters of the mark and of the table around it (normalised r, g and log brightness)."""

    def __init__(self, view, mark_mask, table_mask):
        self.ok = False
        F = colour_feats(view.rgb)
        mk = F[mark_mask]
        tb = F[table_mask]
        if len(mk) < 60 or len(tb) < 200:
            return
        self.clusters = []
        # two clusters (patterned marks), merged if close
        c = np.array([mk[np.argmin(mk[:, 2])], mk[np.argmax(mk[:, 2])]])
        for it in range(8):
            d = ((mk[:, None, :] - c[None, :, :]) ** 2).sum(-1)
            lab = np.argmin(d, axis=1)
            for k in range(2):
                if (lab == k).sum() > 0:
                    c[k] = mk[lab == k].mean(axis=0)
        for k in range(2):
            pts = mk[lab == k]
            if len(pts) >= max(25, 0.15 * len(mk)):
                self.clusters.append(self.gauss(pts))
        self.table = self.gauss(tb)
        self.ok = len(self.clusters) > 0

    @staticmethod
    def gauss(pts):
        # chroma only (normalised r, g): shadows on the table change brightness, not chroma
        pts = pts[:, :2]
        mu = pts.mean(axis=0)
        cv = np.cov(pts.T) + np.diag([3e-5, 3e-5])
        return mu, np.linalg.inv(cv)

    @staticmethod
    def maha(F, g):
        d = F[..., :2] - g[0]
        return np.sqrt(np.maximum(np.einsum("...i,ij,...j->...", d, g[1], d), 0.0))

    def separable(self):
        """Is the mark's chroma clearly different from the table's?"""
        mu_t = self.table[0]
        return all(float(self.maha(g[0][None, :], self.table)[0]) > 6.0 for g in self.clusters)

    def classify(self, rgb):
        """(mark, table): pixels positively like the mark, and positively like the table (others: unknown)."""
        F = colour_feats(rgb)
        dm = np.min(np.stack([self.maha(F, g) for g in self.clusters], 0), axis=0)
        dt = self.maha(F, self.table)
        return (dm < 3.0) & (dm < dt), (dt < 3.0) & (dt < dm)


def getclusters(cm):
    return cm.clusters if (cm is not None and cm.ok) else []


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


# ================================================================ outline -> convex pieces (for the world model)
def cross2(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


def signed_area(P):
    P = np.asarray(P, float)
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def offset_poly(P, d):
    """Miter offset of a CCW polygon outwards by d."""
    P = np.asarray(P, float)
    n = len(P)
    out = []
    for i in range(n):
        p0, p1, p2 = P[i - 1], P[i], P[(i + 1) % n]
        e1 = unit(p1 - p0)
        e2 = unit(p2 - p1)
        n1 = np.array([e1[1], -e1[0]])
        n2 = np.array([e2[1], -e2[0]])
        den = max(1.0 + float(n1 @ n2), 0.3)
        out.append(p1 + d * (n1 + n2) / den)
    return np.array(out)


def in_tri(p, a, b, c):
    eps = 1e-9
    d1 = cross2(b - a, p - a)
    d2 = cross2(c - b, p - b)
    d3 = cross2(a - c, p - c)
    return d1 > eps and d2 > eps and d3 > eps


def tri_quality(a, b, c):
    la, lb, lc = np.linalg.norm(b - c), np.linalg.norm(c - a), np.linalg.norm(a - b)
    ar = abs(cross2(b - a, c - a)) / 2.0
    return ar / max(la * la + lb * lb + lc * lc, 1e-9)


def triangulate(P):
    n = len(P)
    idx = list(range(n))
    tris = []
    guard = 0
    while len(idx) > 3 and guard < 5000:
        guard += 1
        m = len(idx)
        best = None
        for k in range(m):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % m]
            a, b, c = P[i0], P[i1], P[i2]
            if cross2(b - a, c - b) <= 1e-9:
                continue
            bad = False
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                if in_tri(P[j], a, b, c):
                    bad = True
                    break
            if bad:
                continue
            q = tri_quality(a, b, c)
            if best is None or q > best[0]:
                best = (q, k)
        if best is None:
            # degenerate polygon: drop the flattest vertex
            k = int(np.argmin([abs(cross2(P[idx[k]] - P[idx[k - 1]], P[idx[(k + 1) % m]] - P[idx[k]]))
                               for k in range(m)]))
            idx.pop(k)
            continue
        k = best[1]
        tris.append([idx[k - 1], idx[k], idx[(k + 1) % m]])
        idx.pop(k)
    if len(idx) == 3:
        tris.append(list(idx))
    return tris


def is_convex(P, poly):
    m = len(poly)
    for k in range(m):
        a, b, c = P[poly[k - 1]], P[poly[k]], P[poly[(k + 1) % m]]
        if cross2(b - a, c - b) < -1e-6:
            return False
    return True


def merge_convex(P, tris):
    polys = [list(t) for t in tris]
    changed = True
    while changed:
        changed = False
        for a in range(len(polys)):
            A = polys[a]
            for b in range(a + 1, len(polys)):
                B = polys[b]
                found = None
                for k in range(len(A)):
                    i, j = A[k], A[(k + 1) % len(A)]
                    for l in range(len(B)):
                        if B[l] == j and B[(l + 1) % len(B)] == i:
                            found = (i, j)
                            break
                    if found:
                        break
                if not found:
                    continue
                i, j = found
                ka = A.index(j)
                Ar = A[ka:] + A[:ka]
                kb = B.index(i)
                Br = B[kb:] + B[:kb]
                Mg = Ar + Br[1:-1]
                if is_convex(P, Mg):
                    polys[a] = Mg
                    polys.pop(b)
                    changed = True
                    break
            if changed:
                break
    return polys


def convex_pieces(tpl, eps=1.5, vmax=26):
    m = tpl.Tb.astype(np.uint8)
    res = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnts = res[0] if len(res) == 2 else res[1]
    c = max(cnts, key=cv2.contourArea)
    while True:
        ap = cv2.approxPolyDP(c, eps / G, True).reshape(-1, 2).astype(float)
        if len(ap) <= vmax or eps >= 4.0:
            break
        eps += 0.5
    print("model outline: eps %.1f mm" % eps)
    P = (ap - tpl.ct) * G
    if signed_area(P) < 0:
        P = P[::-1].copy()
    P = offset_poly(P, 0.5 * G)
    tris = triangulate(P)
    polys = merge_convex(P, tris)
    out = []
    for pl in polys:
        q = [[round(float(P[i][0]), 2), round(float(P[i][1]), 2)] for i in pl]
        out.append(q)
    return out, P


# ================================================================ analytic push model (quasi-static, face contact)
def simulate(tpl, pose, P0, u, span, travel, mu=MU_C):
    x, y, th = float(pose[0]), float(pose[1]), float(pose[2])
    u = np.asarray(u, dtype=float)
    t = np.array([-u[1], u[0]])
    ls = np.linspace(span[0], span[1], 9)
    ks = np.arange(0.0, 6.01, 0.5)
    P = np.array(P0, dtype=float)
    trav = 0.0
    kc = None
    recs = []
    cl2 = max(tpl.cls2, 1.0)
    nit = 0
    while trav < travel - 1e-6 and nit < 500:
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
        adv = min(1.0, travel - trav)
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


def push_cfg(u, tilt, Hobj, radial=None):
    """Gripper orientation for a push along u (2D).
    tilt == 0: fingers straight down, closing across u: the usual push. The face is slanted (~20 deg) and meets the
    object's top rim, 4.7 + 0.367 h mm ahead of the TCP (h: contact height above the fingertips).
    radial given: approach tilted `tilt` deg outwards along `radial` (from the arm's base): for far reach.
    else tilt > 0: approach tilted `tilt` deg forward, closing along u (vertical face, FACE_T ahead)."""
    tr = math.radians(tilt)
    if radial is not None and tilt > 1.0:
        a = np.array([radial[0] * math.sin(tr), radial[1] * math.sin(tr), -math.cos(tr)])
        c = np.array([u[0], u[1], 0.0])
        c = unit(c - float(c @ a) * a)
        face = float(np.clip(4.7 + 0.367 * (Hobj - TIP_Z), 6.0, 18.5))
        tcpz = TIP_Z + 13.0 * math.cos(tr) + 6.0
        return a, c, face, tcpz
    if tilt > 1.0:
        a = np.array([u[0] * math.sin(tr), u[1] * math.sin(tr), -math.cos(tr)])
        c = np.array([u[0], u[1], 0.0])
        c = unit(c - float(c @ a) * a)
        face = FACE_T
        tcpz = TIP_Z + 13.0 * math.cos(tr)
    else:
        # fingers straight down, closing ALONG u: the two closed fingers stand one behind the other, so the object
        # can never touch both (closing across u leaves a notch between the tips where a corner can wedge = a grip)
        a = DOWN.copy()
        c = np.array([u[0], u[1], 0.0])
        face = float(np.clip(-2.8 + 0.5 * (Hobj - TIP_Z), 2.5, 17.0))
        tcpz = TIP_Z + 13.0
    return a, c, face, tcpz


def gframe(a, c):
    """Gripper frame (columns: closing, approach x closing, approach)."""
    a = unit(np.asarray(a, float))
    c = np.asarray(c, float)
    c = unit(c - float(c @ a) * a)
    return np.stack([c, np.cross(a, c), a], axis=1)


def turn_to(a0, c0, a1, c1):
    """Axis and angle (deg) of the rigid turn from gripper orientation (a0, c0) to (a1, +-c1) (the smaller one)."""
    R0 = gframe(a0, c0)
    best = None
    for sgn in (1.0, -1.0):
        R1 = gframe(a1, sgn * np.asarray(c1, float))
        Rr = R1 @ R0.T
        cs = float(np.clip((np.trace(Rr) - 1.0) / 2.0, -1.0, 1.0))
        ang = math.acos(cs)
        if best is None or ang < best[0]:
            best = (ang, Rr, sgn)
    ang, Rr, sgn = best
    if ang < math.radians(0.5):
        return None, 0.0, sgn
    if ang > math.radians(179.0):
        # half turn: the axis from the symmetric part
        M = (Rr + np.eye(3)) / 2.0
        k = int(np.argmax(np.diag(M)))
        ax = unit(M[:, k])
    else:
        ax = np.array([Rr[2, 1] - Rr[1, 2], Rr[0, 2] - Rr[2, 0], Rr[1, 0] - Rr[0, 1]]) / (2.0 * math.sin(ang))
    return unit(ax), math.degrees(ang), sgn


def foot_clear(tpl, pose, tcp, u, face, back=FOOT_BACK):
    t = np.array([-u[1], u[0]])
    us = np.arange(-back, face + 1.51, 3.0)
    ls = np.arange(-FOOT_LAT, FOOT_LAT + 0.01, 3.0)
    pts = (np.asarray(tcp)[None, None, :] + us[:, None, None] * u[None, None, :]
           + ls[None, :, None] * t[None, None, :]).reshape(-1, 2)
    return not tpl.inside_world(pts, pose, dil=CLEAR).any()


# ================================================================ world model wrapper
class WModel:
    def __init__(self, robot):
        self.r = robot
        self.ok = False
        self.est = None
        self.H = 20.0
        self.yaw_trace = None
        self.calls = 0
        self.var = "w_obj"
        self.alt = None
        self.vars = ["w_obj"]
        self.score = {"w_obj": 0.0, "w_objm": 0.0, "w_objs": 0.0}

    def setup(self, tpl, H, pose):
        try:
            av = self.r.wm_available()
            print("wm_available:", av)
            if not (isinstance(av, dict) and av.get("simulation", False)):
                return False
        except Exception as e:
            print("wm_available error", repr(e))
            return False
        try:
            pieces, P = convex_pieces(tpl)
            print("model outline: %d vertices, %d convex pieces" % (len(P), len(pieces)))
            self.est = {"pieces": pieces, "thick": float(H)}
            self.H = float(H)
            st = self.r.wm_reset(estimate=self.est, objects=self.objs(pose), absent="park")
            things = list(st.get("things", []))
            print("model things:", things, "physical:", st.get("physical"))
            if "w_obj" not in things:
                print("the model world has no w_obj: world model not used")
                return False
            # further copies of other frictions (if the model world has them): the program uses whichever explains
            # its observations best
            self.vars = [n for n in ("w_obj", "w_objm", "w_objs") if n in things]
            self.alt = self.vars[1] if len(self.vars) > 1 else None
            self.ok = True
            return True
        except Exception as e:
            print("world model setup failed:", repr(e))
            self.ok = False
            return False

    def others(self):
        return [n for n in self.vars if n != self.var]

    def objs(self, pose, var=None):
        return {(var or self.var): {"pos": [float(pose[0]), float(pose[1]), self.H / 2.0 + 0.3],
                                    "yaw_deg": math.degrees(float(pose[2]))}}

    def reset(self, pose, var=None):
        try:
            st = self.r.wm_reset(estimate=self.est, objects=self.objs(pose, var), absent="park")
            if not st.get("physical", True):
                print("  model start not physical:", st.get("penetration_mm"))
            return True
        except Exception as e:
            print("wm_reset failed:", repr(e))
            self.ok = False
            return False

    def room(self, n, horizon):
        """Can a call of n candidates of this horizon still be afforded?"""
        try:
            s = self.r.wm_stats()
            b = s.get("budget", {})
            sim_left = float(b.get("sim_s", 3000.0)) - float(s.get("sim_s", 0.0))
            wall_left = float(b.get("wall_s", 600.0)) - float(s.get("wall_s", 0.0))
            ro_left = float(b.get("rollouts", 4000)) - float(s.get("rollouts", 0))
            return sim_left > n * (horizon + 0.5) + 5.0 and wall_left > 45.0 and ro_left > n + 2, sim_left, wall_left
        except Exception as e:
            print("wm_stats failed", repr(e))
            return False, 0.0, 0.0

    def simulate(self, batch, horizon):
        out = []
        try:
            for i0 in range(0, len(batch), 64):
                res = self.r.wm_simulate(batch[i0:i0 + 64], horizon_s=float(horizon), settle_s=0.3, record="each")
                out.extend(res)
            self.calls += 1
            return out
        except Exception as e:
            print("wm_simulate failed:", repr(e))
            return None


# ================================================================ controller
class Runner:
    def __init__(self, robot):
        self.r = robot
        self.mode = {"left": "home", "right": "home"}   # home | parked | free
        self.closed = {"left": False, "right": False}
        self.active = None
        self.heavy = False
        self.stops = 0
        self.tpl = None
        self.H = None
        self.goals = []
        self.pose = None
        self.nshow = 0
        self.wm = WModel(robot)
        self.bad = []
        self.gain = 1.0
        self.hist = []
        self.cur = {}
        self.kbias = 0.0
        self.kscale = 1.0
        self.debug = True
        self.last_items = []
        self.corr = {}
        self.curved_bad = set()
        self.fine_miss = []
        self.g_xy = 1.0
        self.g_th = 1.0
        self.r_xy = []
        self.r_th = []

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
                t += 2.6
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

    def tcp(self, arm):
        st = self.r.state(arm)
        return np.array(st["tcp_mm"], dtype=float), st

    def look(self):
        fr = self.r.look(["head"])
        return View(fr["head"])

    def show(self, label, img):
        if self.nshow < 12:
            try:
                self.r.show(label, img)
                self.nshow += 1
            except Exception as e:
                print("show failed", e)

    def overlay(self, view, label):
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
        self.cur = {}
        if self.mode[arm] == "home":
            # from the start pose: one direct move (checked: a straight move)
            for c in (PARK_C, (1.0, 0.0, 0.0)):
                r = self.mv(arm, PARK[arm], DOWN, c)
                if r.get("moved", False):
                    self.mode[arm] = "parked"
                    return True
        try:
            p, st = self.tcp(arm)
            a0 = np.array(st["approach_dir"], float)
            c0 = np.array(st["closing_dir"], float)
        except Exception:
            return False
        zs = max(p[2], (self.H or 30.0) + 60.0)
        if p[2] < zs - 3.0:
            self.mv(arm, (p[0], p[1], zs), a0, c0)
        r = self.mv(arm, PARK[arm], DOWN, PARK_C)
        ok = bool(r.get("moved", False))
        if r.get("curved", False):
            print("  (curved park move)")
        if not ok:
            # turn in place, then translate
            cmds, _ = self.goto_cmds(arm, PARK[arm], DOWN, PARK_C, a0, c0, (p[0], p[1], zs))
            ok = True
            for cmd in cmds:
                r = self.exec_cmd(cmd)
                if not r.get("moved", False):
                    ok = False
                    break
        if not ok:
            r = self.mv(arm, PARK[arm], a0, c0)
            if r.get("moved", False):
                ax, ang, sgn = turn_to(a0, c0, DOWN, PARK_C)
                if ax is not None:
                    self.exec_cmd(["turn", arm, list(PARK[arm]), list(ax), ang])
                ok = True
        if ok:
            self.mode[arm] = "parked"
            if self.active == arm:
                self.active = None
            return True
        print("could not park", arm)
        return False

    def finish_all(self):
        for arm in ("left", "right"):
            if self.mode[arm] == "free":
                p, st = self.tcp(arm)
                zs = max(p[2], (self.H or 30.0) + 120.0, 170.0)
                if p[2] < zs - 3.0:
                    r = self.mv(arm, (p[0], p[1], zs), st["approach_dir"], st["closing_dir"])
                    if not r.get("moved", False):
                        self.park(arm)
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
                        self.park(arm)
                        self.r.home(arm)
                except Exception as e:
                    print("home error", e)
                self.mode[arm] = "home"
        self.active = None

    # ---- perception
    def perceive(self):
        self.park("right")
        self.park("left")
        det = None
        goals = []
        for attempt in range(2):
            v = self.look()
            det = detect_object(v)
            if det is None:
                continue
            tpl, Hobj, nocc = det
            if DIAG:
                diag_alignment(v)
            cands = mark_candidates(self.r, v)
            print("mark candidates:", len(cands))
            goals = register_mark(v, tpl, Hobj, cands)
            if goals and goals[0]["score"] >= 0.6:
                break
        if det is None or not goals:
            print("perception failed: object", det is not None, "goals", len(goals))
            return False
        tpl, Hobj, nocc = det
        self.tpl = tpl
        self.H = Hobj
        self.pose = np.array([tpl.cx, tpl.cy, 0.0])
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
        self.goals = keep
        for g in keep:
            print("goal %s score %.3f ratio %.2f pose (%.1f, %.1f, %.1f deg)" % (
                g["name"], g["score"], g["ratio"], g["pose"][0], g["pose"][1], math.degrees(g["pose"][2])))
        # the mark's colours (for checking, near the end, whether slivers of the mark still show)
        self.cmodel = None
        try:
            pm = best["pm"]
            with np.errstate(invalid="ignore"):
                flat = v.fin & (np.abs(v.Z) < 2.5)
                raised = v.fin & (v.Z > 2.5)
            inner = cv2.dilate(pm.astype(np.uint8), disk(4)) > 0
            ring = cv2.dilate(pm.astype(np.uint8), disk(16)) > 0
            rz = cv2.dilate(raised.astype(np.uint8), disk(4)) > 0
            mark_px = cv2.erode(pm.astype(np.uint8), disk(1)) > 0
            self.cmodel = ColourModel(v, mark_px & flat, ring & ~inner & flat & ~rz)
            print("mark colour model: ok %s, clusters %d, separable %s" % (
                self.cmodel.ok, len(getclusters(self.cmodel)), self.cmodel.ok and self.cmodel.separable()))
        except Exception as e:
            print("colour model failed", repr(e))
            self.cmodel = None
        self.overlay(v, "initial detection")
        return True

    def refine_goal(self):
        """Near the goal: re-register the goal on what can still be seen of the mark around the object (a direct,
        relative measurement: slivers of the mark showing on one side mean the object must go that way)."""
        cm = self.cmodel
        if not GOAL_CHECK or cm is None or not cm.ok or not cm.separable():
            return
        try:
            v = self.look()
            tpl = self.tpl
            gi = int(np.argmin([pose_err(tpl, self.pose, g["pose"]) for g in self.goals]))
            g = np.array(self.goals[gi]["pose"], float)
            win = make_win(g[0], g[1], tpl.rmax + 20.0)
            px, pt = cm.classify(v.rgb)
            lab, known, robo = table_cells(v, win, px, self.H)
            labt, known2, robo2 = table_cells(v, win, pt, self.H)
            objfp = cv2.dilate((tpl.warp(self.pose, win) > 0.2).astype(np.uint8), disk(1)) > 0
            # only cells positively seen as mark or as bare table count (pattern colours, object sides: unknown)
            K = known & ~objfp & (lab | labt)
            Tg = tpl.warp(g, win) > 0.5
            ring = (cv2.dilate(Tg.astype(np.uint8), disk(8)) > 0) & ~Tg & K
            M = lab & K
            nmark = int((M & (cv2.dilate(Tg.astype(np.uint8), disk(6)) > 0)).sum())
            if int(ring.sum()) < 250:
                print("  goal check: too little table visible around the goal (%d cells)" % int(ring.sum()))
                return
            if nmark < 40:
                print("  goal check: no mark visible around the object (%d cells)" % nmark)
                return
            Mf = M.astype(np.float32)
            Kf = K.astype(np.float32)
            s0 = iou(tpl.warp(g, win), Mf, Kf)
            nb, sc = refine(tpl, Mf, Kf, win, g, steps=((1.0, 1.0), (0.5, 0.5), (0.25, 0.3)))
            d = pose_err(tpl, nb, g)
            print("  goal check: %d mark cells visible, IoU %.3f -> %.3f, goal shift (%.1f, %.1f, %.1f deg) = %.1f mm" % (
                nmark, s0, sc, nb[0] - g[0], nb[1] - g[1], math.degrees(wrap(nb[2] - g[2])), d))
            if d > 4.0 or sc < s0 + 0.03:
                return
            new = g + 0.5 * np.array([nb[0] - g[0], nb[1] - g[1], wrap(nb[2] - g[2])])
            new[2] = wrap(new[2])
            self.goals[gi]["pose"] = new
            print("  goal moved half-way to (%.1f, %.1f, %.1f deg)" % (new[0], new[1], math.degrees(new[2])))
        except Exception as e:
            print("  goal check failed", repr(e))

    def pick_goal(self, pose):
        best = None
        for g in self.goals:
            e = pose_err(self.tpl, pose, g["pose"])
            if best is None or e < best[0]:
                best = (e, g["pose"])
        return best[1]

    def err_any(self, pose):
        return min(pose_err(self.tpl, pose, g["pose"]) for g in self.goals)

    def observe(self, pred):
        pose, sc, kf = np.array(pred, dtype=float), 0.0, 0.0
        for attempt in range(2):
            v = self.look()
            pose, sc, kf = measure_object(v, self.tpl, self.H, pred)
            if sc < 0.6:
                p2, s2 = redetect_object(v, self.tpl, self.H, pred)
                if p2 is not None and s2 > sc:
                    pose, sc = p2, s2
            if sc >= 0.6 and kf >= 0.8:
                break
            print("  view poor (score %.2f, known %.2f): parking" % (sc, kf))
            moved = False
            for arm in ("left", "right"):
                if self.mode[arm] == "free":
                    self.park(arm)
                    moved = True
            if not moved:
                break
        if sc >= 0.6:
            for k in range(4):
                try:
                    self.r.wait(0.1 if k == 0 else 0.25)
                except Exception:
                    break
                v = self.look()
                p2, s2, k2 = measure_object(v, self.tpl, self.H, pose)
                if s2 < 0.5:
                    break
                still = (math.hypot(p2[0] - pose[0], p2[1] - pose[1]) < 0.8
                         and abs(wrap(p2[2] - pose[2])) < math.radians(0.6))
                pose, sc = p2, s2
                if still:
                    break
        return pose, sc

    # ---- planning
    def arm_for(self, tcp0, tcp1):
        opts = []
        for arm in ("left", "right"):
            if arm == "left" and max(tcp0[0], tcp1[0]) > XLIM:
                continue
            if arm == "right" and min(tcp0[0], tcp1[0]) < -XLIM:
                continue
            b = BASES[arm]
            r0 = float(np.linalg.norm(tcp0 - b))
            r1 = float(np.linalg.norm(tcp1 - b))
            if max(r0, r1) > REACH or min(r0, r1) < 150.0:
                continue
            blocked = False
            for bb in self.bad:
                if bb[0] == arm and math.hypot(bb[1] - tcp0[0], bb[2] - tcp0[1]) < 30.0:
                    blocked = True
            if blocked:
                continue
            opts.append(arm)
        if not opts:
            return None
        if self.active in opts:
            return self.active
        if len(opts) == 2:
            # the nearer base
            d = [float(np.linalg.norm(tcp0 - BASES[a])) for a in opts]
            return opts[int(np.argmin(d))]
        return opts[0]

    def cur_xyz(self, arm):
        if arm in self.cur:
            return self.cur[arm]
        if self.mode[arm] == "home":
            p = np.array(PARK[arm])
        else:
            try:
                p = self.tcp(arm)[0]
            except Exception:
                p = np.array(PARK[arm])
        self.cur[arm] = p
        return p

    def zhi(self, cd):
        return self.H + 36.0 if cd["tilt"] > 1 else self.H + 30.0

    def zobs(self):
        return self.H + 110.0

    def time_est(self, cd, s):
        arm = cd["arm"]
        t = 0.0
        if self.active is not None and self.active != arm:
            t += 1.5
        if self.mode[arm] == "home":
            t += 1.4
        if not self.closed[arm]:
            t += 0.95
        cur = self.cur_xyz(arm)
        p1 = np.array([cd["tcp0"][0], cd["tcp0"][1], self.zhi(cd)])
        t += float(np.linalg.norm(cur - p1)) / 230.0 + 0.15
        if "turn_s" not in cd:
            a0, c0 = self.cur_ori(arm)
            ax, ang, sgn = turn_to(a0, c0, cd["a"], cd["c"])
            cd["turn_s"] = 0.0 if ax is None else ang / 90.0 + 0.15
        t += cd["turn_s"]
        t += (self.zhi(cd) - cd["tcpz"]) / 230.0 + 0.12
        t += s / 48.0 + 0.15
        t += (self.zobs() - cd["tcpz"]) / 230.0 + 0.35
        return t

    def J(self, p):
        """Objective: pose error (mm) plus a coverage term near the goal."""
        e = self.err_any(p)
        pen = self.ws_pen(p)
        if e < 30.0:
            cov = coverage(self.tpl, p, self.pick_goal(p))
            return e + 40.0 * (1.0 - cov) + pen, e, cov
        return e + 40.0 + pen, e, 0.0

    def gen_candidates(self, pose, E0, fine=False, jitter=0):
        tpl = self.tpl
        R = rot2(pose[2])
        c0 = np.array([pose[0], pose[1]])
        travel = GAP + min(115.0, 1.4 * E0 + 12.0)
        wt = 0.3 + 0.04 * E0
        nb = 24 if fine else 16
        dths = (0.0, 15.0, -15.0, 35.0, -35.0) if fine else (0.0, 22.0, -22.0)
        if jitter == 1:
            dths = (8.0, -8.0, 28.0, -28.0, 48.0, -48.0)
        elif jitter == 2:
            dths = (0.0, 20.0, -20.0, 42.0, -42.0)
            nb = 31
        groups = {}
        ns = len(tpl.samples)
        for i, (b, n) in enumerate(tpl.samples):
            cw = c0 + R @ b
            nw = R @ n
            for dth in dths:
                u = rot2(math.radians(dth)) @ (-nw)
                Pf0 = cw - GAP * u
                tilt = 0.0
                a, cdir, face, tcpz = push_cfg(u, tilt, self.H)
                tcp0 = Pf0 - face * u
                arm = self.arm_for(tcp0, tcp0 + travel * u)
                if arm is None:
                    continue
                rfar = max(float(np.linalg.norm(tcp0 - BASES[arm])),
                           float(np.linalg.norm(tcp0 + min(travel, 40.0) * u - BASES[arm])))
                if rfar > REACH_DOWN:
                    # (tilted far-reach pushes were tried: their rollouts were 30-100x slower, often blocked)
                    continue
                if not foot_clear(tpl, pose, tcp0, u, face, face + 6.0):
                    continue
                if self.curved_sig(arm, tcp0, u, tilt) in self.curved_bad:
                    continue
                kc, recs = simulate(tpl, pose, Pf0, u, (-SPAN, SPAN), travel)
                if kc is None or not recs:
                    continue
                arr = np.array(recs)
                errs = np.array([self.err_any(rw[1:4]) + self.ws_pen(rw[1:4]) for rw in arr])
                keff = arr[:, 0] - kc
                j = int(np.argmin(errs + 0.01 * keff))
                if keff[j] < 0.4:
                    j = min(len(arr) - 1, int(np.searchsorted(arr[:, 0], kc + 4.0)))
                pe = float(errs[j])
                cd = dict(i=i, dth=dth, tilt=tilt, arm=arm, u=u, tcp0=tcp0, a=a, c=cdir, tcpz=tcpz, face=face,
                          kc=float(kc), s_best=float(arr[j, 0]), pe=pe, recs=arr)
                cd["score"] = pe + wt * self.time_est(cd, float(arr[j, 0]))
                cd["bin"] = i * nb // max(ns, 1)
                key = (cd["bin"], dth)
                if key not in groups or cd["score"] < groups[key]["score"]:
                    groups[key] = cd
        cands = sorted(groups.values(), key=lambda d: d["score"])
        # every region of the outline first (the analytic model ranks rotations poorly), then the rest by score
        first, rest, seen = [], [], set()
        for cd in cands:
            if cd["bin"] not in seen:
                first.append(cd)
                seen.add(cd["bin"])
            else:
                rest.append(cd)
        return first + rest

    def cur_ori(self, arm):
        key = arm + "_ori"
        if key in self.cur:
            return self.cur[key]
        try:
            p, st = self.tcp(arm)
            o = (np.array(st["approach_dir"], float), np.array(st["closing_dir"], float))
        except Exception:
            o = (DOWN.copy(), np.array(PARK_C, float))
        self.cur[key] = o
        return o

    def goto_cmds(self, arm, xyz, a, c, a0, c0, p0):
        """Turn rigidly about the current TCP to the new orientation (a turn is done or refused whole, never a
        curved swing), then translate with that orientation."""
        cmds = []
        ax, ang, sgn = turn_to(a0, c0, a, c)
        c = list(sgn * np.asarray(c, float))
        if ax is not None:
            cmds.append(["turn", arm, [float(v) for v in p0], [float(v) for v in ax], float(ang)])
        cmds.append(["move", arm, [float(v) for v in xyz], [float(v) for v in a], [float(v) for v in c], False])
        return cmds, c

    def prefix_cmds(self, cd, liftrot=False):
        """The commands that bring the arm to the push start (the same list is simulated and executed)."""
        arm = cd["arm"]
        other = "right" if arm == "left" else "left"
        cmds = []
        if self.mode[other] == "free":
            po = self.cur_xyz(other)
            ao, co = self.cur_ori(other)
            zs = float(max(po[2], self.H + 60.0))
            if po[2] < zs - 3.0:
                cmds.append(["move", other, [float(po[0]), float(po[1]), zs], [float(v) for v in ao],
                             [float(v) for v in co], False])
            cmds.append(["move", other, list(PARK[other]), list(DOWN), list(PARK_C), False])
        if not self.closed[arm]:
            cmds.append(["set_gripper", arm, 0.0])
        a, c = list(map(float, cd["a"])), list(map(float, cd["c"]))
        t0 = cd["tcp0"]
        if liftrot:
            g, c = self.goto_cmds(arm, (t0[0], t0[1], self.zhi(cd)), a, c, *self.cur_ori(arm), self.cur_xyz(arm))
            cmds += g
        else:
            cmds.append(["move", arm, [float(t0[0]), float(t0[1]), float(self.zhi(cd))], a, c, False])
        cmds.append(["move", arm, [float(t0[0]), float(t0[1]), float(cd["tcpz"])], a, c, False])
        cd["c_exec"] = c
        return cmds

    def build_cmds(self, cd, s_list, liftrot=False):
        arm = cd["arm"]
        t0 = cd["tcp0"]
        cmds = self.prefix_cmds(cd, liftrot)
        a, c = list(map(float, cd["a"])), list(map(float, cd["c_exec"]))
        npre = len(cmds)
        u = cd["u"]
        idx = []
        for s in s_list:
            q = t0 + s * u
            if self.heavy:
                # chunked free moves of 3 mm
                last = idx[-1][1] if idx else 0.0
                k = last
                while k < s - 1e-6:
                    k = min(s, k + 3.0)
                    qq = t0 + k * u
                    cmds.append(["move", arm, [float(qq[0]), float(qq[1]), float(cd["tcpz"])], a, c, False])
                idx.append((len(cmds) - 1, s))
            else:
                cmds.append(["move", arm, [float(q[0]), float(q[1]), float(cd["tcpz"])], a, c, True])
                idx.append((len(cmds) - 1, s))
        return cmds, npre, idx

    def wm_choose(self, cands, pose, E0, K, fine=False, liftrot=False):
        """Simulate up to K candidates (segmented pushes) in the world model; the best (candidate, length)."""
        wt = 0.3 + 0.04 * E0
        J0 = self.J(pose)[0]
        smax_all = GAP + min(115.0, 1.4 * E0 + 12.0)
        segs = (SEGS_UF if E0 < 4.0 else SEGS_FINE) if fine else SEGS
        batch = []
        metas = []
        horizon = 0.0
        for cd in cands[:K]:
            if fine:
                smax = cd["kc"] + min(30.0, 2.5 * E0 + 6.0)
            else:
                smax = min(smax_all, max(cd["kc"] + 12.0, 1.5 * (cd["s_best"] - cd["kc"]) + cd["kc"] + 8.0))
            s_list = [cd["kc"] + d for d in segs if cd["kc"] + d <= smax + 1e-6]
            if not s_list:
                s_list = [smax]
            cmds, npre, idx = self.build_cmds(cd, s_list, liftrot)
            if len(cmds) > 190:
                continue
            batch.append(cmds)
            metas.append((cd, npre, idx))
            horizon = max(horizon, self.time_est(cd, s_list[-1]) + 1.5 + (1.0 if liftrot else 0.0)
                          + (0.08 * len(cmds) if self.heavy else 0.0))
        if not batch:
            return None, 0
        horizon = min(horizon, 10.0)
        ok, sim_left, wall_left = self.wm.room(len(batch), horizon)
        if not ok:
            print("  world model budget too low (sim %.0f s, wall %.0f s left)" % (sim_left, wall_left))
            self.wm.ok = False
            return None, 0
        if not self.wm.reset(pose):
            return None, 0
        t0 = time.time()
        res = self.wm.simulate(batch, horizon)
        dtw = time.time() - t0
        if dtw > 45.0:
            self.kscale = max(0.4, self.kscale * 0.7)
            print("  slow world-model call (%.0f s): candidate count scaled to %.2f" % (dtw, self.kscale))
        if res is None:
            return None, 0
        best = None
        allitems = []
        scores = []
        nvalid = 0
        ncurved = 0
        diag = []
        for (cd, npre, idx), rr in zip(metas, res):
            sc_c = None
            try:
                rad = unit(cd["tcp0"] - BASES[cd["arm"]])
                rel = float(cd["u"] @ rad)
                rs = rr.get("results", []) or []
                cflag = any(isinstance(x, dict) and x.get("curved", False) for x in rs[:npre])
                diag.append("%s%s%s%.1f/%+.1f" % (cd["arm"][0], "C" if cflag else "", "" if rr.get("ok", False) else "X",
                                                  float(rr.get("wall_s", 0.0) or 0.0), rel))
            except Exception:
                pass
            if not rr.get("ok", False) or int(rr.get("refused", 0) or 0) > 0:
                if int(rr.get("refused", 0) or 0) > 0:
                    self.bad.append((cd["arm"], float(cd["tcp0"][0]), float(cd["tcp0"][1])))
                scores.append(None)
                continue
            results = rr.get("results", []) or []
            short = False
            curved = False
            for k in range(min(npre, len(results))):
                rk = results[k]
                if isinstance(rk, dict) and ("short" in str(rk.get("why", "")) or not rk.get("moved", True)):
                    short = True
                if isinstance(rk, dict) and rk.get("curved", False) and k >= npre - 3:
                    curved = True
            if curved:
                ncurved += 1
                self.curved_bad.add(self.curved_sig(cd["arm"], cd["tcp0"], cd["u"], cd["tilt"]))
            if short or curved:
                scores.append(None)
                continue
            tr = rr.get("trace") or []
            V = self.wm.var
            if len(tr) >= npre and npre >= 1:
                p_desc = tr[npre - 1].get(V)
                if p_desc is not None and math.hypot(p_desc[0] - pose[0], p_desc[1] - pose[1]) > 1.5:
                    scores.append(None)
                    continue
            bd = (rr.get("bodies") or {}).get(V)
            if bd is None:
                scores.append(None)
                continue
            Rm = np.asarray(bd["rot"], float)
            tilt = math.degrees(math.acos(float(np.clip(Rm[2, 2], -1.0, 1.0))))
            if tilt > 2.5 or float(bd["pos"][2]) > self.H / 2.0 + 3.0 or rr.get("gripped"):
                scores.append(None)
                continue
            nvalid += 1
            # the trace gives positions only: the yaw at intermediate push lengths is interpolated along the
            # object's path (exact yaw only at the end of the rollout, after settling)
            thf = math.atan2(Rm[1, 0], Rm[0, 0])
            pf = np.array([float(bd["pos"][0]), float(bd["pos"][1])])
            pts = []
            prev = np.array([pose[0], pose[1]])
            Lc = 0.0
            for (ti, s) in idx:
                if ti < len(tr) and tr[ti].get(V) is not None:
                    o = np.array(tr[ti][V][:2], float)
                    Lc += float(np.linalg.norm(o - prev))
                    prev = o
                    pts.append((s, o, Lc))
            Lend = Lc + float(np.linalg.norm(pf - prev))
            dth_f = wrap(thf - pose[2])
            outs = []
            for k, (s, o, Lk) in enumerate(pts):
                if k == len(pts) - 1:
                    p = (pf[0], pf[1], thf)
                else:
                    fr = Lk / Lend if Lend > 0.5 else 0.0
                    p = (float(o[0]), float(o[1]), pose[2] + fr * dth_f)
                outs.append((k, s, p))
            if self.debug and nvalid <= 4:
                print("    dbg %s i%d dth%.0f tilt%.0f kc %.1f: %s" % (
                    cd["arm"], cd["i"], cd["dth"], cd["tilt"], cd["kc"],
                    " ".join("%.0f:(%.1f,%.1f,%.1f)" % (s, p[0], p[1], math.degrees(p[2])) for k, s, p in outs[::2])))
            for k, s, p in outs:
                pg = self.gained(pose, p)
                jv, e, cov = self.J(pg)
                tt = self.time_est(cd, s)
                sc = jv + wt * tt
                if sc_c is None or sc < sc_c:
                    sc_c = sc
                item = dict(score=sc, cd=cd, s=s, pred=np.array(p), e=e, J=jv, cov=cov, k=k, liftrot=liftrot,
                            last=(k == len(outs) - 1), t=tt, rate=(J0 - jv) / (tt + 0.6), fine=fine)
                allitems.append(item)
            scores.append(None if sc_c is None else round(sc_c, 1))
        best = self.pick_item(allitems, J0, fine)
        self.last_items = allitems
        print("  WM: %d candidates (%d valid, %d curved), horizon %.1f s, %.1f s wall; best J %.2f (now %.2f)" % (
            len(batch), nvalid, ncurved, horizon, time.time() - t0, best["J"] if best else -1.0, J0))
        print("   cand: " + " ".join(diag))
        try:
            ci = -1
            if best is not None:
                for mi, m in enumerate(metas):
                    if m[0] is best["cd"]:
                        ci = mi
            self.r.wm_note({"decision": {"candidates": len(batch), "chosen": ci, "nominal": 0, "scores": scores}})
        except Exception:
            pass
        return best, ncurved

    def gained(self, pose, p):
        """A model prediction corrected by the gains learned in this episode (translation, rotation)."""
        return (pose[0] + self.g_xy * (p[0] - pose[0]), pose[1] + self.g_xy * (p[1] - pose[1]),
                pose[2] + self.g_th * wrap(p[2] - pose[2]))

    def update_gains(self, old, pred, obs):
        rho = self.tpl.rho
        pr = rho * wrap(pred[2] - old[2])
        ob = rho * wrap(obs[2] - old[2])
        if abs(pr) > 1.0:
            self.r_th.append((pr, ob))
        dp = np.array([pred[0] - old[0], pred[1] - old[1]])
        do = np.array([obs[0] - old[0], obs[1] - old[1]])
        n2 = float(dp @ dp)
        if n2 > 4.0:
            self.r_xy.append((math.sqrt(n2), float(do @ dp) / math.sqrt(n2)))
        # weighted least squares over the recent pushes (large motions count more; a prior of 1 with weight 3 mm^2)
        if self.r_th:
            rs = self.r_th[-8:]
            num = 3.0 + sum(p * o for p, o in rs)
            den = 3.0 + sum(p * p for p, o in rs)
            self.g_th = float(np.clip(num / den, 0.7, 5.0))
        if self.r_xy:
            rs = self.r_xy[-8:]
            num = 9.0 + sum(p * o for p, o in rs)
            den = 9.0 + sum(p * p for p, o in rs)
            self.g_xy = float(np.clip(num / den, 0.6, 1.6))
        print("  gains: rotation %.2f (%d), translation %.2f (%d)" % (self.g_th, len(self.r_th), self.g_xy, len(self.r_xy)))

    def curved_sig(self, arm, tcp0, u, tilt):
        """A coarse signature of a push start (arm, place, direction, tilt): moves to it were curved before."""
        ang = int(round(math.degrees(math.atan2(u[1], u[0])) / 30.0)) % 12
        return (arm, int(round(tcp0[0] / 40.0)), int(round(tcp0[1] / 40.0)), ang, tilt > 1.0)

    def pick_item(self, items, J0, fine):
        """Among improving pushes: far from the goal the best progress per second, near it the best score;
        if nothing improves, the lowest J."""
        imp = [it for it in items if it["J"] < J0 - IMP]
        if imp:
            if fine:
                return min(imp, key=lambda it: it["score"])
            return max(imp, key=lambda it: it.get("rate", 0.0))
        if items:
            return min(items, key=lambda it: it["J"])
        return None

    def confirm(self, items, pose, E0, J0, n=3):
        """Simulate the best few (candidate, push length) pairs exactly as they would be executed (one push move)."""
        wt = 0.3 + 0.04 * E0
        fine = bool(items and items[0].get("fine", False))
        if fine:
            imp = sorted([it for it in items if it["J"] < J0 - IMP], key=lambda it: it["score"])
        else:
            imp = sorted([it for it in items if it["J"] < J0 - IMP], key=lambda it: -it.get("rate", 0.0))
        rest = sorted([it for it in items if it["J"] >= J0 - IMP], key=lambda it: it["J"])
        picks = []
        per_cd = {}
        for it in imp + rest:
            k = id(it["cd"])
            if per_cd.get(k, 0) >= 2:
                continue
            if any(p["cd"] is it["cd"] and abs(p["s"] - it["s"]) < 1.0 for p in picks):
                continue
            picks.append(it)
            per_cd[k] = per_cd.get(k, 0) + 1
            if len(picks) >= n:
                break
        if not picks:
            return None
        batch = []
        horizon = 0.0
        for it in picks:
            cmds, npre, idx = self.build_cmds(it["cd"], [it["s"]], it["liftrot"])
            rc, park = self.retreat_cmds(it["cd"], it["s"], it["pred"])
            batch.append((cmds + rc, npre, rc, park))
            horizon = max(horizon, self.time_est(it["cd"], it["s"]) + 2.0 + (1.0 if it["liftrot"] else 0.0)
                          + (0.08 * len(cmds) if self.heavy else 0.0))
        horizon = min(horizon, 15.0)
        ok, sim_left, wall_left = self.wm.room(len(batch), horizon)
        if not ok or not self.wm.reset(pose):
            return picks[0]
        res = self.wm.simulate([b[0] for b in batch], horizon)
        if res is None:
            return picks[0]
        out = []
        for it, (cmds, npre, rc, park), rr in zip(picks, batch, res):
            if not rr.get("ok", False) or int(rr.get("refused", 0) or 0) > 0:
                continue
            rs = rr.get("results", []) or []
            if any(isinstance(x, dict) and (x.get("curved", False) or "short" in str(x.get("why", "")))
                   for x in rs[max(0, npre - 3):npre]):
                continue
            if any(isinstance(x, dict) and (x.get("curved", False) or not x.get("moved", True)) for x in rs[npre + 1:]):
                print("   confirm i%d s=%.1f: the retreat is curved or refused: rejected" % (it["cd"]["i"], it["s"]))
                continue
            tr = rr.get("trace") or []
            V = self.wm.var
            if len(tr) >= npre and tr[npre - 1].get(V) is not None:
                pd = tr[npre - 1][V]
                if math.hypot(pd[0] - pose[0], pd[1] - pose[1]) > 1.5:
                    continue
            if len(tr) >= 2 and tr[-2].get(V) is not None and tr[-1].get(V) is not None:
                # the last retreat move (the gripper already lifted): the object must not move then
                pa, pb = tr[-2][V], tr[-1][V]
                if math.hypot(pa[0] - pb[0], pa[1] - pb[1]) > 3.0 and V == "w_obj":
                    print("   confirm i%d s=%.1f: the retreat moves the object: rejected" % (it["cd"]["i"], it["s"]))
                    continue
            bd = (rr.get("bodies") or {}).get(V)
            if bd is None:
                continue
            Rm = np.asarray(bd["rot"], float)
            tilt = math.degrees(math.acos(float(np.clip(Rm[2, 2], -1.0, 1.0))))
            if tilt > 2.5 or float(bd["pos"][2]) > self.H / 2.0 + 3.0 or rr.get("gripped"):
                continue
            p = (float(bd["pos"][0]), float(bd["pos"][1]), math.atan2(Rm[1, 0], Rm[0, 0]))
            pg = self.gained(pose, p)
            jv, e, cov = self.J(pg)
            c2 = dict(it)
            tt = self.time_est(it["cd"], it["s"])
            c2.update(score=jv + wt * tt, pred=np.array(p), e=e, J=jv, cov=cov, t=tt, rate=(J0 - jv) / (tt + 0.6),
                      confirmed=True, retreat=rc, park_after=park, cmds=cmds, horizon=horizon)
            out.append(c2)
            print("   confirm i%d s=%.1f: J %.2f (segment estimate %.2f)" % (it["cd"]["i"], it["s"], jv, it["J"]))
        if not out:
            return None
        best = self.pick_item(out, J0, fine)
        if best is not None and self.wm.alt is not None:
            # the same push under the other friction models: to tell afterwards which model explains reality
            best["pred_alt"] = {}
            for alt in self.wm.others():
                try:
                    ok, sl, wl = self.wm.room(1, best["horizon"])
                    if ok and self.wm.reset(pose, var=alt):
                        ra = self.wm.simulate([best["cmds"]], best["horizon"])
                        if ra and ra[0].get("ok", False):
                            bd = (ra[0].get("bodies") or {}).get(alt)
                            if bd is not None:
                                Rm = np.asarray(bd["rot"], float)
                                best["pred_alt"][alt] = np.array([float(bd["pos"][0]), float(bd["pos"][1]),
                                                                  math.atan2(Rm[1, 0], Rm[0, 0])])
                except Exception as e:
                    print("   alternate model failed", repr(e))
        return best

    def rotation_first(self, items, J0):
        """Near the goal, when no push lowers J: a push that halves the angle error without moving the object
        far off (the translation is then easy to fix with pushes through the centroid)."""
        g = self.pick_goal(self.pose)
        dth0 = abs(wrap(g[2] - self.pose[2]))
        if dth0 < math.radians(0.8):
            return None
        dxy0 = math.hypot(g[0] - self.pose[0], g[1] - self.pose[1])
        big = dth0 > math.radians(3.0)
        best = None
        for it in items:
            p = self.gained(self.pose, it["pred"])
            dth1 = abs(wrap(g[2] - p[2]))
            dxy = math.hypot(g[0] - p[0], g[1] - p[1])
            if big:
                ok = dth1 <= 0.6 * dth0 and dxy <= max(8.0, dxy0 + 4.0) and it["J"] <= J0 + 10.0
            else:
                ok = dth1 <= 0.5 * dth0 and dxy <= 4.0 and it["J"] <= J0 + 4.0
            if not ok:
                continue
            val = math.degrees(dth1) + 0.3 * dxy
            if best is None or val < best[0]:
                best = (val, it)
        best = best[1] if best is not None else None
        if best is not None:
            print("  rotation first: angle error %.1f -> %.1f deg" % (
                math.degrees(dth0), math.degrees(abs(wrap(g[2] - self.gained(self.pose, best["pred"])[2])))))
        return best

    def explore_pick(self, items, J0):
        """When nothing improves: a push that moves the object substantially, rotating it towards the goal if the
        angle is off (else translating it towards the goal), among those not much worse."""
        g = self.pick_goal(self.pose)
        dth0 = wrap(g[2] - self.pose[2])
        best = None
        for it in items:
            if it["J"] > J0 + 10.0:
                continue
            p = it["pred"]
            mvd = math.hypot(p[0] - self.pose[0], p[1] - self.pose[1]) + self.tpl.rho * abs(wrap(p[2] - self.pose[2]))
            if mvd < 2.0:
                continue
            if abs(dth0) > math.radians(10.0):
                val = wrap(p[2] - self.pose[2]) * math.copysign(1.0, dth0) - 0.002 * it["J"]
            else:
                d0 = math.hypot(g[0] - self.pose[0], g[1] - self.pose[1])
                d1 = math.hypot(g[0] - p[0], g[1] - p[1])
                val = (d0 - d1) - 0.01 * it["J"]
            if best is None or val > best[0]:
                best = (val, it)
        return best[1] if best is not None else None

    # ---- execution
    def chunk_push(self, arm, tcp0, u, pos, D, tz, a, c):
        n = 0
        while pos < D - 0.3 and n < 80:
            n += 1
            if self.tleft() < self.reserve() + 1.0:
                break
            nxt = min(D, pos + 3.0)
            q = tcp0 + nxt * u
            r = self.mv(arm, (q[0], q[1], tz), a, c)
            pos = nxt
            if "short" in str(r.get("why", "")):
                print("  push held up")
                break

    def occl_frac(self, pose, tcp, a, arm):
        """Rough fraction of the object's top hidden from the head camera by a gripper at tcp (approach a)."""
        tpl = self.tpl
        R = rot2(pose[2])
        b = np.array([s[0] for s in tpl.samples[::2]])
        if len(b) == 0:
            return 0.0
        w2 = b @ R.T + np.array([pose[0], pose[1]])
        Q = np.concatenate([w2, np.full((len(w2), 1), self.H)], axis=1)
        a = unit(np.asarray(a, float))
        tcp = np.asarray(tcp, float)
        ts = np.arange(-13.0, 261.0, 12.0)
        S = tcp[None, :] - ts[:, None] * a[None, :]
        rad = np.where(ts < 75.0, 24.0, 62.0)
        wrist = tcp - 260.0 * a
        sh = np.array([BASES[arm][0], BASES[arm][1], 260.0])
        fs = np.linspace(0.0, 1.0, 12)[1:]
        S2 = wrist[None, :] + fs[:, None] * (sh - wrist)[None, :]
        S = np.concatenate([S, S2], axis=0)
        rad = np.concatenate([rad, np.full(len(S2), 45.0)])
        w = Q - CAM[None, :]
        L = np.linalg.norm(w, axis=1)
        wn = w / L[:, None]
        v = S - CAM[None, :]
        t = v @ wn.T
        d2 = np.sum(v * v, axis=1)[:, None] - t * t
        occ = (t > 0.0) & (t < L[None, :] - 5.0) & (d2 < (rad * rad)[:, None])
        return float(occ.any(axis=0).mean())

    def obs_point(self, arm, bk, u, a, pose):
        """A place to hold the gripper while looking, that hides little of the object (towards the arm's base
        first: lifting far out can leave the arm's straight-line workspace)."""
        zo = self.zobs()
        tob = unit(BASES[arm] - bk)
        side = np.array([-tob[1], tob[0]])
        # a fixed ready pose in front of the arm's base first: transits from it to push starts are straight lines
        # (from poses far out, many were not)
        rd = np.array(READY[arm], float)
        if self.occl_frac(pose, rd, a, arm) < 0.03:
            return rd
        opts = [np.array([bk[0] + 90.0 * tob[0], bk[1] + 90.0 * tob[1], zo + 40.0]),
                np.array([bk[0], bk[1], zo]),
                np.array([bk[0] - 60.0 * u[0], bk[1] - 60.0 * u[1], zo]),
                np.array([bk[0] + 160.0 * tob[0], bk[1] + 160.0 * tob[1], zo + 90.0]),
                np.array([bk[0] + 90.0 * tob[0] + 70.0 * side[0], bk[1] + 90.0 * tob[1] + 70.0 * side[1], zo + 40.0]),
                np.array([bk[0] + 90.0 * tob[0] - 70.0 * side[0], bk[1] + 90.0 * tob[1] - 70.0 * side[1], zo + 40.0])]
        r0 = float(np.linalg.norm(bk - BASES[arm]))
        for q in opts:
            # never further out from the arm's base than the push itself (straight lines stay feasible)
            if float(np.linalg.norm(q[:2] - BASES[arm])) > r0 + 1.0 or float(np.linalg.norm(q[:2] - BASES[arm])) < 170.0:
                continue
            f = self.occl_frac(pose, q, a, arm)
            if f < 0.03:
                return q
        return None

    def recover(self, arm, why):
        """After a curved or blocked real move: bring the arm back to a known pose (home, then park)."""
        print("  recovering the %s arm (%s)" % (arm, why))
        try:
            r = self.r.home(arm)
            print("   home:", r)
        except Exception as e:
            print("   home error", e)
        self.mode[arm] = "home"
        if self.active == arm:
            self.active = None
        self.cur = {}
        self.park(arm)

    def retreat_cmds(self, cd, s_end, pred):
        """After a push: back off 5 mm, lift to just above the object, then go to a place to look from (or park)."""
        arm = cd["arm"]
        u = np.asarray(cd["u"], float)
        a = [float(v) for v in cd["a"]]
        c = [float(v) for v in cd.get("c_exec", cd["c"])]
        end = cd["tcp0"] + s_end * u
        bk = end - 5.0 * u
        tz = float(cd["tcpz"])
        cmds = [["move", arm, [float(bk[0]), float(bk[1]), tz], a, c, False],
                ["move", arm, [float(bk[0]), float(bk[1]), float(max(tz, self.H + 30.0))], a, c, False]]
        q = self.obs_point(arm, bk, u, a, pred)
        if q is None:
            q = np.array([bk[0], bk[1], self.zobs()])
            park = True
        else:
            park = False
        cmds.append(["move", arm, [float(v) for v in q], a, c, False])
        return cmds, park

    def ws_pen(self, p):
        """Penalty (mm) for an object pose far from both arms or near the table's edge."""
        # beyond about 390 mm from the nearer base the arm can no longer get behind the object to push it back
        # (vertical reach ~490 mm): penalise going further out than that, or than the goal itself
        d = min(float(np.linalg.norm(np.array(p[:2]) - BASES[a])) for a in BASES)
        lim = 390.0
        if self.goals:
            g = self.goals[0]["pose"]
            lim = max(lim, min(float(np.linalg.norm(np.array(g[:2]) - BASES[a])) for a in BASES) + 8.0)
        pen = 3.0 * max(0.0, d - lim)
        pen += 3.0 * max(0.0, abs(float(p[0])) - 560.0) + 3.0 * max(0.0, float(p[1]) - 380.0)
        return pen

    def exec_cmd(self, cmd):
        name = cmd[0]
        if name == "move":
            return self.mv(cmd[1], cmd[2], cmd[3], cmd[4], cmd[5])
        if name == "turn":
            try:
                r = self.r.turn(cmd[1], [float(v) for v in cmd[2]], [float(v) for v in cmd[3]], float(cmd[4]))
            except Exception as e:
                print("turn error", e)
                return {"done": False, "moved": False, "why": "error", "curved": False}
            return r if isinstance(r, dict) else {"done": True, "moved": True, "why": "", "curved": False}
        if name == "set_gripper":
            try:
                self.r.set_gripper(cmd[1], float(cmd[2]))
            except Exception as e:
                print("gripper error", e)
            return {"done": True, "moved": True, "why": "", "curved": False}
        return {"done": False, "moved": False, "why": "unknown", "curved": False}

    def execute(self, cd, s_end, liftrot=False, pred=None, retreat=None, park_after=False):
        arm = cd["arm"]
        other = "right" if arm == "left" else "left"
        u = np.asarray(cd["u"], dtype=float)
        tz = cd["tcpz"]
        tcp0 = cd["tcp0"]
        pre = self.prefix_cmds(cd, liftrot)
        a, c = cd["a"], cd["c_exec"]
        for k, cmd in enumerate(pre):
            r = self.exec_cmd(cmd)
            if cmd[0] == "set_gripper":
                self.closed[cmd[1]] = True
                continue
            if r.get("curved", False):
                print("  (curved move)", cmd[0], cmd[1])
                if cmd[1] == arm:
                    self.recover(arm, "curved transit")
                    return False
            if cmd[1] == other:
                if not r.get("moved", False):
                    print("  could not move the other arm away (%s): parking it" % r.get("why", ""))
                    self.park(other)
                elif cmd[0] == "move" and np.allclose(cmd[2], PARK[other]):
                    self.mode[other] = "parked"
                    if self.active == other:
                        self.active = None
                continue
            last = k == len(pre) - 1
            if not r.get("moved", False):
                print("  transit refused:", r.get("why", ""))
                self.bad.append((arm, float(tcp0[0]), float(tcp0[1])))
                if self.mode[arm] == "free":
                    p, st = self.tcp(arm)
                    self.mv(arm, (p[0], p[1], max(p[2], self.zobs())), st["approach_dir"], st["closing_dir"])
                return False
            self.mode[arm] = "free"
            self.active = arm
            if last:
                p, st = self.tcp(arm)
                if not r.get("done", False) or p[2] > tz + 3.0:
                    print("  descent held up (%s) at z %.1f: aborting" % (r.get("why", ""), p[2]))
                    self.bad.append((arm, float(tcp0[0]), float(tcp0[1])))
                    self.mv(arm, (p[0], p[1], self.zobs()), a, c)
                    return False
        end = tcp0 + s_end * u
        if not self.heavy:
            r = self.mv(arm, (end[0], end[1], tz), a, c, True)
            p, st = self.tcp(arm)
            prog = float((p[:2] - tcp0) @ u)
            if prog < s_end - 1.5 and "contact" in str(r.get("why", "")):
                self.stops += 1
                print("  stopped on contact at %.1f of %.1f mm (stop %d): pushing in steps" % (prog, s_end, self.stops))
                if self.stops >= 2:
                    self.heavy = True
                self.chunk_push(arm, tcp0, u, max(0.0, prog), s_end, tz, a, c)
        else:
            pre = max(0.0, cd["kc"] - 3.0)
            if pre > 0.5:
                q = tcp0 + pre * u
                self.mv(arm, (q[0], q[1], tz), a, c)
            self.chunk_push(arm, tcp0, u, pre, s_end, tz, a, c)
        p, st = self.tcp(arm)
        bk = p[:2] - 5.0 * u
        if retreat is None:
            retreat, park_after = self.retreat_cmds(cd, s_end, pred if pred is not None else self.pose)
        # the back-off is from where the push really ended; then lift, then the (simulated) look-from place
        steps = [["move", arm, [float(bk[0]), float(bk[1]), float(tz)], list(a), list(c), False],
                 ["move", arm, [float(bk[0]), float(bk[1]), float(max(tz, self.H + 30.0))], list(a), list(c), False],
                 retreat[-1]]
        for cmd in steps:
            r = self.exec_cmd(cmd)
            if r.get("curved", False) or "short" in str(r.get("why", "")):
                print("  (curved or blocked retreat move)")
                self.recover(arm, "retreat")
                return True
            if not r.get("moved", False):
                print("  retreat move refused:", r.get("why", ""))
                break
        if park_after:
            self.park(arm)
        return True

    # ---- main loop
    def loop(self):
        fails = 0
        stuck = 0
        parked_once = False
        for it in range(80):
            tl = self.tleft()
            if tl < self.reserve() + 5.0:
                print("time is short: stopping")
                break
            J0, E0, cov = self.J(self.pose)
            if E0 < 6.0:
                self.refine_goal()
                J0, E0, cov = self.J(self.pose)
            target = 0.972 if tl > 25.0 else 0.962
            rcov = robust_cov(self.tpl, self.pose, self.pick_goal(self.pose)) if cov > 0.9 else 0.0
            print("t=%.1f pose (%.1f, %.1f, %.1f) err %.2f mm cov %.3f (robust %.3f) J %.2f" % (
                100.0 - tl, self.pose[0], self.pose[1], math.degrees(self.pose[2]), E0, cov, rcov, J0))
            # stop when the coverage holds even with a plausible perception error (thin letters need tighter fits)
            if cov >= target and rcov >= (0.952 if tl > 25.0 else 0.94):
                break
            # or when pushes near the goal miss their predictions by more than the error that is left: further
            # pushes are then as likely to hurt as to help
            if len(self.fine_miss) >= 2:
                sig = float(np.median(self.fine_miss[-4:]))
                if cov >= 0.968 and rcov >= 0.945 and E0 < 0.8 * sig:
                    print("  remaining error %.2f mm < push scatter %.2f mm: stopping here" % (E0, sig))
                    break
            fine = E0 < 15.0
            t0 = time.time()
            self.cur = {}
            cands = self.gen_candidates(self.pose, E0, fine)
            print("  %d candidate groups (%.1f s)" % (len(cands), time.time() - t0))
            if not cands:
                print("no push found")
                break
            choice = None
            items = []
            if self.wm.ok:
                K = max(8, int((36 if fine else 24) * self.kscale))
                self.last_items = []
                choice, ncurved = self.wm_choose(cands, self.pose, E0, K, fine)
                items += self.last_items
                if ncurved > 0.3 * K and self.active is not None and not parked_once:
                    # from where the arm is, many push starts need curved moves: park it for real and plan again
                    print("  %d of %d candidates need curved moves from here: parking the %s arm" % (
                        ncurved, K, self.active))
                    self.park(self.active)
                    parked_once = True
                    continue
                if choice is None and ncurved > 0 and self.wm.ok:
                    print("  all valid candidates needed curved moves: lift and turn first")
                    self.last_items = []
                    choice, ncurved = self.wm_choose(cands, self.pose, E0, K, fine, liftrot=True)
                    items += self.last_items
                def better(c1, c2):
                    if c2 is None:
                        return c1
                    if c1 is None:
                        return c2
                    i1, i2 = c1["J"] < J0 - IMP, c2["J"] < J0 - IMP
                    if i1 and i2:
                        if not fine:
                            return c1 if c1.get("rate", 0.0) >= c2.get("rate", 0.0) else c2
                        return c1 if c1["score"] <= c2["score"] else c2
                    if i1 or i2:
                        return c1 if i1 else c2
                    return c1 if c1["J"] <= c2["J"] else c2

                if choice is not None and choice["J"] > J0 - IMP and len(cands) > K and self.wm.ok:
                    print("  no improving push among the first %d: trying the rest" % K)
                    self.last_items = []
                    choice2, nc2 = self.wm_choose(cands[K:], self.pose, E0, K, fine)
                    items += self.last_items
                    choice = better(choice, choice2)
                if choice is not None and choice["J"] > J0 - IMP and self.wm.ok:
                    for jit in (1, 2):
                        print("  no improving push: jittered candidate set %d" % jit)
                        c3 = self.gen_candidates(self.pose, E0, fine, jitter=jit)
                        self.last_items = []
                        choice3, nc3 = self.wm_choose(c3, self.pose, E0, K, fine)
                        items += self.last_items
                        choice = better(choice, choice3)
                        if choice is not None and choice["J"] < J0 - IMP:
                            break
                if items and self.wm.ok:
                    cf = self.confirm(items, self.pose, E0, J0)
                    if cf is not None:
                        choice = cf
                    else:
                        print("  confirmation found nothing valid")
                        if choice is None or choice["J"] > J0 - IMP:
                            # nothing trustworthy: look again and plan again (no blind analytic push)
                            fails += 1
                            if fails > 6:
                                break
                            pose, sc = self.observe(self.pose)
                            if sc >= 0.6:
                                self.pose = pose
                            continue
                if choice is not None and choice["J"] > J0 - IMP:
                    stuck += 1
                    print("  WM finds no improving push (best J %.2f vs %.2f), stuck %d" % (choice["J"], J0, stuck))
                    if (cov >= 0.968 and rcov >= 0.95) or (rcov >= 0.94 and tl < 40.0) or stuck >= 4 or tl < 25.0:
                        print("  accepting the current pose")
                        break
                    if choice["J"] > J0 + 8.0:
                        if stuck >= 2:
                            print("  nothing acceptable: accepting the current pose")
                            break
                        pose, sc = self.observe(self.pose)
                        if sc >= 0.6:
                            self.pose = pose
                        continue
                    ex = self.explore_pick(items, J0) if E0 > 8.0 else self.rotation_first(items, J0)
                    if ex is None and E0 <= 8.0:
                        print("  near the goal and nothing improves: accepting the current pose")
                        break
                    if ex is None:
                        print("  no push that moves the object meaningfully: accepting the current pose")
                        break
                    choice = ex
                    print("  exploring with a push that moves the object (J %.2f)" % choice["J"])
                else:
                    stuck = 0
            if choice is None:
                cd = cands[0]
                f = 0.9 if E0 < 15.0 else 1.0
                s = cd["kc"] + min(60.0, max(4.0, (cd["s_best"] - cd["kc"]) * f)) + self.kbias
                j = int(np.clip(np.searchsorted(cd["recs"][:, 0], s), 0, len(cd["recs"]) - 1))
                choice = dict(cd=cd, s=s, pred=cd["recs"][j, 1:4].copy(), e=cd["pe"], score=cd["score"], k=-1,
                              liftrot=True, J=cd["pe"])
                print("  analytic choice (contact bias %.1f)" % self.kbias)
            cd = choice["cd"]
            print("  push %s u=(%.2f, %.2f) at sample %d dth %.0f: s=%.1f (contact %.1f) predicted err %.2f J %.2f pose (%.1f, %.1f, %.1f)" % (
                cd["arm"], cd["u"][0], cd["u"][1], cd["i"], cd["dth"], choice["s"], cd["kc"], choice["e"], choice["J"],
                choice["pred"][0], choice["pred"][1], math.degrees(choice["pred"][2])))
            old = self.pose.copy()
            rk = cd["i"] * 12 // max(1, len(self.tpl.samples))
            corr = self.corr.get(rk, 0.0)
            s_exec = max(cd["kc"] - 3.0, choice["s"] - corr)
            if abs(corr) > 0.05:
                print("  push length corrected by %.1f mm for this region (%.1f -> %.1f)" % (-corr, choice["s"], s_exec))
            ok = self.execute(cd, s_exec, choice.get("liftrot", False), choice["pred"], choice.get("retreat"),
                              choice.get("park_after", False))
            parked_once = False
            if not ok:
                fails += 1
                if fails > 6:
                    break
                pose, sc = self.observe(self.pose)
                if sc >= 0.6:
                    self.pose = pose
                continue
            pose, sc = self.observe(choice["pred"])
            if sc < 0.5:
                print("  object not found after push; using prediction")
                self.pose = np.array(choice["pred"], dtype=float)
                continue
            pred = np.array(choice["pred"], dtype=float)
            dpp = np.array([pred[0] - old[0], pred[1] - old[1], self.tpl.rho * wrap(pred[2] - old[2])])
            dpa = np.array([pose[0] - old[0], pose[1] - old[1], self.tpl.rho * wrap(pose[2] - old[2])])
            nn = float(dpp @ dpp)
            ratio = float(dpa @ dpp) / nn if nn > 1e-6 else float("nan")
            print("  observed (%.1f, %.1f, %.1f): moved (%.1f, %.1f, %.1f) predicted (%.1f, %.1f, %.1f) ratio %.2f" % (
                pose[0], pose[1], math.degrees(pose[2]), dpa[0], dpa[1], dpa[2], dpp[0], dpp[1], dpp[2], ratio))
            self.hist.append((dpp, dpa))
            # which friction model explains this push better (only when the push moved the object)
            if choice.get("pred_alt") and self.wm.alt is not None:
                preds = dict(choice["pred_alt"])
                preds[self.wm.var] = pred
                rho = self.tpl.rho

                def dist3(q1, q2):
                    return math.sqrt((q1[0] - q2[0]) ** 2 + (q1[1] - q2[1]) ** 2 + (rho * wrap(q1[2] - q2[2])) ** 2)
                moved = dist3(pose, old)
                if moved > 2.0 or any(dist3(q, old) > 2.0 for q in preds.values()):
                    txt = []
                    for k, q in preds.items():
                        self.wm.score[k] = 0.6 * self.wm.score.get(k, 0.0) + dist3(pose, q)
                        txt.append("%s %.1f (%.1f)" % (k, dist3(pose, q), self.wm.score[k]))
                    print("  model check: " + ", ".join(txt))
                    cur = self.wm.var
                    bestv = min(preds.keys(), key=lambda k: self.wm.score[k])
                    if bestv != cur and self.wm.score[bestv] < 0.7 * self.wm.score[cur] - 1.0:
                        print("  switching the world model to %s" % bestv)
                        self.wm.var = bestv
                        self.corr = {}
            # contact-point motion along the push, observed vs predicted: learn a push-length correction per region
            try:
                predg = np.array(self.gained(old, pred))
                if self.err_any(old) < 10.0:
                    rho = self.tpl.rho
                    miss = math.sqrt((pose[0] - predg[0]) ** 2 + (pose[1] - predg[1]) ** 2
                                     + (rho * wrap(pose[2] - predg[2])) ** 2)
                    self.fine_miss.append(miss)
                    print("  fine push missed its prediction by %.2f mm" % miss)
                if choice.get("k", 0) != -1:
                    self.update_gains(old, pred, pose)
                b = np.asarray(self.tpl.samples[cd["i"]][0], float)
                cobs = np.array(pose[:2]) + rot2(pose[2]) @ b
                cpred = np.array(predg[:2]) + rot2(predg[2]) @ b
                cold = np.array(old[:2]) + rot2(old[2]) @ b
                mpred = float((cpred - cold) @ cd["u"])
                if mpred > 0.5 and choice.get("k", 0) != -1:
                    dlt = float((cobs - cpred) @ cd["u"])
                    k = rk
                    self.corr[k] = float(np.clip(0.5 * self.corr.get(k, 0.0) + 0.5 * (dlt + self.corr.get(k, 0.0)),
                                                 -4.0, 4.0))
                    print("  contact motion along push: observed %+.1f predicted %+.1f mm -> region %d correction %.1f" % (
                        float((cobs - cold) @ cd["u"]), mpred, k, self.corr[k]))
            except Exception as e:
                print("  correction failed", repr(e))
            if choice.get("k", 0) == -1:
                if float(np.linalg.norm(dpa)) < 0.6 and float(np.linalg.norm(dpp)) > 1.5:
                    self.kbias = min(9.0, self.kbias + 3.0)
                elif float(np.linalg.norm(dpa)) > 1.0:
                    self.kbias = max(0.0, self.kbias - 1.0)
            self.pose = pose

    def verify(self):
        v = self.look()
        pose, sc, kf = measure_object(v, self.tpl, self.H, self.pose)
        if sc < 0.6:
            p2, s2 = redetect_object(v, self.tpl, self.H, self.pose)
            if p2 is not None and s2 > sc:
                pose, sc = p2, s2
        if sc < 0.6:
            return None
        self.pose = pose
        self.refine_goal()
        cov = coverage(self.tpl, pose, self.pick_goal(pose))
        rcov = robust_cov(self.tpl, pose, self.pick_goal(pose))
        print("verify: pose (%.1f, %.1f, %.1f) cov %.3f robust %.3f known %.2f" % (
            pose[0], pose[1], math.degrees(pose[2]), cov, rcov, kf))
        self.overlay(v, "final")
        return rcov


def run(robot, task):
    rn = Runner(robot)
    ok = False
    try:
        ok = rn.perceive()
    except Exception as e:
        print("perception error", repr(e))
    if ok:
        try:
            rn.wm.setup(rn.tpl, rn.H, rn.pose)
        except Exception as e:
            print("wm setup error", repr(e))
        for rnd in range(3):
            try:
                rn.loop()
            except Exception as e:
                print("loop error", repr(e))
            try:
                rn.finish_all()
            except Exception as e:
                print("finish error", repr(e))
            if rnd == 2 or rn.tleft() < 18.0:
                break
            try:
                cov = rn.verify()
            except Exception as e:
                print("verify error", repr(e))
                cov = None
            if cov is None or cov >= (0.95 if rn.tleft() > 30.0 else 0.94):
                break
    try:
        rn.finish_all()
    except Exception as e:
        print("final finish error", repr(e))
    try:
        print("wm stats:", robot.wm_stats())
    except Exception:
        pass
