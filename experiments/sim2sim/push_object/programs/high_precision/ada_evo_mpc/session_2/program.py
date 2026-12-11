import math
import numpy as np
import cv2

# ---------------------------------------------------------------- constants
DIAG = False            # extra diagnostic looks (development only)
GENTLE_STEP = 1.0       # mm per command in the final small steps of a fine push
GENTLE_MAX = 6.0        # a push is stepped only when it goes at most this far beyond the contact
GENTLE_ERR = 30.0       # pushes are gentle (stepped) when the pose error is below this (mm)
SAFE_Z = 160.0          # TCP height reached straight up before any long move away from the object
WM_MIN_ERR = 5.0        # below this pose error the analytic model alone chooses the push (saves model budget)
LIFT_RADIUS = 380.0     # before rising high, the tool comes in to this distance from its arm's base
PARK_Z = 260.0          # height at which a tool travels to its park position (orientation unchanged)
TOP_DZ = 0.4            # smallest height tolerance (mm) for the object's top face in a close view
G = 1.0                 # grid resolution, mm per cell
Z_TIP = 4.0             # fingertip height above the table while pushing (TCP is 13 mm above the tips)
GAP = 12.0              # free travel before contact
CLEAR_MARGIN = 7.0      # extra clearance when lowering next to the object
EXTRA0 = -2.5           # prior contact offset (mm): in the target the contacted point moved 4-6 mm further
                        # than modelled in every episode of round 1 (learnt per episode from there)
MU_C = 0.5              # finger friction
TRANSIT_CLEAR = 30.0    # lowest point of the gripper above the object's top in transit
XLIM = 110.0            # left arm works at x <= XLIM, right arm at x >= -XLIM
BASES = {"left": np.array([-300.0, -450.0]), "right": np.array([300.0, -450.0])}
PARKS = {"left": [(-380.0, -320.0, 260.0), (-300.0, -260.0, 230.0)],
         "right": [(380.0, -320.0, 260.0), (300.0, -260.0, 230.0)]}
DOWN = np.array([0.0, 0.0, -1.0])
SAM_PROMPTS = ["letter", "letter shape", "flat colored shape on the table",
               "sticker", "painted marking on the table", "outline of a letter"]


def finger_geom(H):
    """Closed fingers pointing down, closing along the push: (front extent from the TCP along the push,
    lateral half width), at the object's top rim (the fingertips are wedges that widen upwards).
    Measured in the model: along closing 2.8 mm up to 10 mm above the tips, then +0.49 mm/mm;
    across 6 mm + 0.37 mm/mm."""
    h = max(0.0, min(float(H), 45.0) - Z_TIP)
    F = max(2.8, 2.8 + 0.49 * (h - 10.0)) + 0.4
    W = 6.0 + 0.37 * h + 0.4
    return F, W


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


def reach_limit(tilt_deg, along):
    eff = tilt_deg * max(0.0, min(1.0, along))
    if eff <= 45.0:
        return 470.0 + (650.0 - 470.0) * eff / 45.0
    return 650.0 + (720.0 - 650.0) * (eff - 45.0) / 45.0


# ---------------------------------------------------------------- camera view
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
        self.off_rgb = (0.0, 0.0)
        self.calib_raw = None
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
            self.calib_raw = med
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


def obj_cells(view, Hh, win, dz=1.5, dmax=4.0):
    """3-state map of the object's top at height Hh: inside, known (else hidden).
    A tight height tolerance keeps the side faces seen just below the rim out of the top."""
    pts = grid_pts(win, Hh)
    u, v, ok = view.proj(pts)
    Pp = view.P[v, u]
    with np.errstate(invalid="ignore"):
        zp = Pp[:, 2]
        fin = ok & np.isfinite(zp)
        dxy = np.hypot(Pp[:, 0] - pts[:, 0], Pp[:, 1] - pts[:, 1])
        ins = fin & (np.abs(zp - Hh) < dz) & (dxy < dmax)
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


# ---------------------------------------------------------------- template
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


def pose_err(tpl, p, g):
    dx = p[0] - g[0]
    dy = p[1] - g[1]
    da = wrap(p[2] - g[2])
    return math.sqrt(dx * dx + dy * dy + (tpl.rho * da) ** 2)


def cost_to_go(tpl, p, g):
    """Like pose_err, but a large rotation error counts more (rotating is slower than translating)."""
    dx = p[0] - g[0]
    dy = p[1] - g[1]
    da = abs(wrap(p[2] - g[2]))
    k = 1.0 + 1.5 * min(1.0, da / math.radians(30.0))
    return math.hypot(dx, dy) + k * tpl.rho * da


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


def detect_object(view, near=None, dz=1.5, dmax=4.0):
    comps = object_components(view, 4.0, 110.0)
    if near is not None:
        comps2 = []
        for a, m in comps:
            pts = view.P[m][:, :2]
            c = np.median(pts, axis=0)
            if math.hypot(c[0] - near[0], c[1] - near[1]) < 90.0:
                comps2.append((a, m))
        comps = comps2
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
    ins, known, occ = obj_cells(view, Hobj, win, dz, dmax)
    if ins.sum() * G * G < 800:
        print("object footprint too small", ins.sum())
        return None
    tpl = Template(ins, win)
    fp = cv2.dilate(largest_cc(ins).astype(np.uint8), disk(15)) > 0
    nocc = int((occ & fp).sum())
    occx = None
    if nocc > 0:
        pts3 = grid_pts(win, Hobj).reshape(win[3], win[2], 3)
        occx = float(pts3[occ & fp][:, 0].mean())
    print("object: H=%.1f area=%.0f rmax=%.1f rho=%.1f centre=(%.1f, %.1f) occluded cells=%d"
          % (Hobj, tpl.area, tpl.rmax, tpl.rho, tpl.cx, tpl.cy, nocc))
    return tpl, Hobj, nocc, occx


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
            mm = mask & base
            nm = int(mm.sum())
            nr = int((mask & raised).sum())
            if nm < 40 or nr > nm:
                continue
            cands.append(("sam:" + ph, mm))
    return cands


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
        results.append(dict(name=name, win=win, M=M, K=K, c=c, angs=angs, scs=scs, ratio=ratio, robo=robo))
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
            pose, sc = refine(tpl, r["M"], r["K"], r["win"], (r["c"][0], r["c"][1], r["angs"][i]))
            goals.append(dict(score=sc, pose=pose, name=r["name"], win=r["win"], robo=r["robo"], ratio=r["ratio"]))
    goals.sort(key=lambda g: -g["score"])
    return goals


def measure_object(view, tpl, Hobj, pred, full=False, dz=1.5, dmax=4.0):
    win = make_win(pred[0], pred[1], tpl.rmax + 45.0)
    ins, known, occ = obj_cells(view, Hobj, win, dz, dmax)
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
def simulate(tpl, pose, P0, u, span, travel, mu=MU_C):
    """Quasi-static push of the object by a flat face (centre P0, normal u, lateral span)."""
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


def config_for(arm, P0, u, D, Hobj, bad):
    """Gripper orientation and TCP for pushing with the finger face centred at P0 along u (None if unreachable).
    Fingers closed, closing along the push (u): the leading finger's outer face pushes."""
    base = BASES[arm]
    F, W = finger_geom(Hobj)
    lat = np.array([-u[1], u[0]])
    u3 = np.array([u[0], u[1], 0.0])
    zc = max(Z_TIP + 2.0, Hobj - 2.0)
    extra = Hobj + TRANSIT_CLEAR - Z_TIP
    for tilt in (0.0, 20.0, 35.0, 50.0):
        along = 1.0
        if tilt == 0.0:
            a = DOWN.copy()
            tz = Z_TIP + 13.0
            shift = np.zeros(2)
            span = (-W, W)
        else:
            mid = P0 + 0.5 * D * u
            rd = unit(mid - base)
            s = lat if float(lat @ rd) >= 0 else -lat
            along = float(s @ rd)
            if along < 0.45:
                break
            tr = math.radians(tilt)
            sn, cs, tn = math.sin(tr), math.cos(tr), math.tan(tr)
            a = np.array([s[0] * sn, s[1] * sn, -cs])
            tz = Z_TIP + 3.0 + 13.0 * cs + 6.0 * sn
            shift = -s * (tz - zc) * tn
            lo_s = (zc - (Hobj + 6.0)) * tn - W / cs
            hi_s = (zc - Z_TIP) * tn + W / cs
            span = (lo_s, hi_s) if float(s @ lat) > 0 else (-hi_s, -lo_s)
        c = u3.copy()
        tcp0 = P0 - F * u + shift
        tcp1 = tcp0 + D * u
        if arm == "left" and max(tcp0[0], tcp1[0]) > XLIM:
            continue
        if arm == "right" and min(tcp0[0], tcp1[0]) < -XLIM:
            continue
        r0 = float(np.linalg.norm(tcp0 - base))
        r1 = float(np.linalg.norm(tcp1 - base))
        if min(r0, r1) < 150.0:
            continue
        if max(r0, r1) > reach_limit(tilt, along):
            continue
        blocked = False
        for b in bad:
            if b[0] == arm and b[1] == tilt and math.hypot(b[2] - tcp0[0], b[3] - tcp0[1]) < 40.0:
                blocked = True
                break
        if blocked:
            continue
        return dict(arm=arm, tilt=tilt, a=a, c=c, tz=tz, ztr=tz + extra, span=span, tcp0=tcp0, F=F, W=W)
    return None


def clear_start(tpl, pose, P0, u, span, F, margin):
    t = np.array([-u[1], u[0]])
    us = np.arange(-2.0 * F - 2.0, 0.01, 2.0)
    ls = np.arange(span[0], span[1] + 0.01, 2.0)
    pts = (np.asarray(P0)[None, None, :] + us[:, None, None] * u[None, None, :]
           + ls[None, :, None] * t[None, None, :]).reshape(-1, 2)
    return not tpl.inside_world(pts, pose, dil=margin).any()


def path_clear(tpl, pose, p0, p1, rad):
    p0 = np.asarray(p0, dtype=float)[:2]
    p1 = np.asarray(p1, dtype=float)[:2]
    n = max(2, int(np.linalg.norm(p1 - p0) / 2.0) + 1)
    s = np.linspace(0.0, 1.0, n)
    pts = p0[None, :] + s[:, None] * (p1 - p0)[None, :]
    return not tpl.inside_world(pts, pose, dil=rad).any()


# ---------------------------------------------------------------- convex pieces of the template (for the world model)
def cross2(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def ear_clip(P):
    n = len(P)
    idx = list(range(n))
    tris = []
    guard = 0
    while len(idx) > 3 and guard < 4 * n * n:
        guard += 1
        m = len(idx)
        found = False
        for k in range(m):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % m]
            a, b, c = P[i0], P[i1], P[i2]
            if cross2(a, b, c) <= 1e-9:
                continue
            ok = True
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                p = P[j]
                if cross2(a, b, p) >= -1e-9 and cross2(b, c, p) >= -1e-9 and cross2(c, a, p) >= -1e-9:
                    ok = False
                    break
            if ok:
                tris.append([i0, i1, i2])
                idx.pop(k)
                found = True
                break
        if not found:
            break
    if len(idx) == 3:
        tris.append(list(idx))
    return tris


def is_convex(P, poly):
    m = len(poly)
    for k in range(m):
        if cross2(P[poly[k - 1]], P[poly[k]], P[poly[(k + 1) % m]]) < -1e-6:
            return False
    return True


def merge_pieces(P, tris):
    pieces = [list(t) for t in tris]
    changed = True
    while changed:
        changed = False
        for a in range(len(pieces)):
            A = pieces[a]
            for b in range(a + 1, len(pieces)):
                B = pieces[b]
                shared = None
                for k in range(len(A)):
                    i, j = A[k], A[(k + 1) % len(A)]
                    for l in range(len(B)):
                        if B[l] == j and B[(l + 1) % len(B)] == i:
                            shared = (i, j)
                            break
                    if shared:
                        break
                if not shared:
                    continue
                i, j = shared
                ka = A.index(j)
                Ar = A[ka:] + A[:ka]
                kb = B.index(i)
                Br = B[kb:] + B[:kb]
                Mg = Ar + Br[1:-1]
                if is_convex(P, Mg):
                    pieces[a] = Mg
                    pieces.pop(b)
                    changed = True
                    break
            if changed:
                break
    return pieces


def template_polys(tpl, eps=1.2):
    """Convex pieces (local mm, CCW) whose union is the template's outline (holes filled)."""
    m = tpl.Tb.astype(np.uint8)
    res = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnts = res[0] if len(res) == 2 else res[1]
    if not cnts:
        return []
    c = max(cnts, key=cv2.contourArea)
    ap = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(float)
    P = (ap - tpl.ct) * G
    a = 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))
    if a < 0:
        P = P[::-1].copy()
    tris = ear_clip(P)
    pieces = merge_pieces(P, tris)
    out = []
    for pc in pieces:
        q = P[pc]
        ar = 0.5 * float(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]))
        if ar > 2.0:
            out.append([round(float(v), 2) for v in q.reshape(-1)])
    return out


# ---------------------------------------------------------------- wrist-camera view of the mark
def wrist_view_pose(M, base, z, c_cur):
    """TCP and closing direction so that the wrist camera (fingers pointing down) looks at M."""
    k = (z + 60.0) * math.tan(math.radians(30.0)) - 51.0
    e = unit(np.asarray(base, float) - np.asarray(M, float)[:2])
    c = np.array([-e[1], e[0], 0.0])
    if c_cur is not None and float(c @ np.asarray(c_cur, float)) < 0.0:
        e_act = -e
    else:
        e_act = e
    tcp = np.asarray(M, float)[:2] + k * e_act
    return np.array([tcp[0], tcp[1], z]), c, k


def kmeans_centres(samp, k):
    samp = np.asarray(samp, dtype=np.float32)
    if len(samp) > 6000:
        samp = samp[np.linspace(0, len(samp) - 1, 6000).astype(int)]
    k = max(1, min(k, len(samp) // 20))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)
    cv2.setRNGSeed(1)
    comp, labels, centres = cv2.kmeans(samp, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.reshape(-1)
    out = []
    for i in range(k):
        if (labels == i).sum() >= max(10, 0.03 * len(samp)):
            out.append(centres[i])
    return np.array(out, dtype=np.float32)


def top_colour_offset(view, Hh, near_xy):
    """Pixel shift (du, dv) between the object's top face in colour and in depth, side faces left out."""
    Z = view.Z
    with np.errstate(invalid="ignore"):
        top = view.fin & (np.abs(Z - Hh) < 1.0)
        side = view.fin & (Z > 1.5) & (Z < Hh - 1.5)
        table = view.fin & (np.abs(Z) < 1.5)
        dxy = np.hypot(view.P[..., 0] - near_xy[0], view.P[..., 1] - near_xy[1])
        top = top & (dxy < 150.0)
    top = largest_cc(top)
    if top.sum() < 300:
        return None
    vv, uu = np.nonzero(top)
    pad = 12
    v0, v1 = max(0, vv.min() - pad), min(view.h, vv.max() + pad + 1)
    u0, u1 = max(0, uu.min() - pad), min(view.w, uu.max() + pad + 1)
    T = top[v0:v1, u0:u1]
    Sd = side[v0:v1, u0:u1]
    Tb = table[v0:v1, u0:u1]
    rgb = view.rgb[v0:v1, u0:u1].astype(np.float32)
    S = rgb.sum(axis=2) + 30.0
    feats = np.stack([rgb[..., 0] / S, rgb[..., 1] / S, 0.08 * np.log(S)], axis=-1).astype(np.float32)
    inner = cv2.erode(T.astype(np.uint8), disk(3)) > 0
    outer = Tb & ~(cv2.dilate((T | Sd).astype(np.uint8), disk(4)) > 0)
    if inner.sum() < 50 or outer.sum() < 80:
        return None
    Oc = kmeans_centres(feats[inner], 3)
    Tc = kmeans_centres(feats[outer], 3)
    F = feats.reshape(-1, 3)
    dT = np.sqrt(((F[:, None, :] - Tc[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    dO = np.sqrt(((F[:, None, :] - Oc[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    C = (dO < dT).reshape(T.shape).astype(np.float32)
    Df = T.astype(np.float32)
    W = (~(cv2.dilate(Sd.astype(np.uint8), disk(2)) > 0)).astype(np.float32)
    best = (-1.0, 0.0, 0.0)
    for du in np.arange(-4.0, 4.01, 0.25):
        for dv in np.arange(-4.0, 4.01, 0.25):
            M = np.float32([[1, 0, -du], [0, 1, -dv]])
            Cs = cv2.warpAffine(C, M, (C.shape[1], C.shape[0]), flags=cv2.INTER_LINEAR)
            sc = float((np.minimum(Cs, Df) * W).sum() / max(1e-6, (np.maximum(Cs, Df) * W).sum()))
            if sc > best[0]:
                best = (sc, du, dv)
    return best[1], best[2], best[0]


def rgb_depth_offset(view, zmin=3.0, near=None):
    """Pixel offset (du, dv) of the colour image against the depth image, measured on the object's silhouette:
    the colour at (u + du, v + dv) belongs to the depth pixel (u, v)."""
    with np.errstate(invalid="ignore"):
        raised = view.fin & (view.Z > zmin) & (view.Z < 120.0)
    if near is not None:
        raised = raised & near
    raised = largest_cc(raised)
    if raised.sum() < 150:
        return None
    vv, uu = np.nonzero(raised)
    pad = 14
    v0, v1 = max(0, vv.min() - pad), min(view.h, vv.max() + pad + 1)
    u0, u1 = max(0, uu.min() - pad), min(view.w, uu.max() + pad + 1)
    Dm = raised[v0:v1, u0:u1].astype(np.uint8)
    rgb = view.rgb[v0:v1, u0:u1].astype(np.float32)
    S = rgb.sum(axis=2) + 30.0
    feats = np.stack([rgb[..., 0] / S, rgb[..., 1] / S, 0.08 * np.log(S)], axis=-1).astype(np.float32)
    inner = cv2.erode(Dm, disk(3)) > 0
    outer = (cv2.dilate(Dm, disk(10)) > 0) & ~(cv2.dilate(Dm, disk(4)) > 0)
    with np.errstate(invalid="ignore"):
        outer = outer & view.fin[v0:v1, u0:u1] & (np.abs(view.Z[v0:v1, u0:u1]) < 2.0)
    if inner.sum() < 40 or outer.sum() < 80:
        return None
    Oc = kmeans_centres(feats[inner], 3)
    Tc = kmeans_centres(feats[outer], 3)
    if len(Oc) == 0 or len(Tc) == 0:
        return None
    F = feats.reshape(-1, 3)
    dT = np.sqrt(((F[:, None, :] - Tc[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    dO = np.sqrt(((F[:, None, :] - Oc[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    C = (dO < dT).reshape(Dm.shape).astype(np.float32)
    Df = Dm.astype(np.float32)
    best = (-1.0, 0.0, 0.0)
    for du in np.arange(-4.0, 4.01, 0.5):
        for dv in np.arange(-4.0, 4.01, 0.5):
            M = np.float32([[1, 0, -du], [0, 1, -dv]])
            Cs = cv2.warpAffine(C, M, (C.shape[1], C.shape[0]), flags=cv2.INTER_LINEAR)
            sc = float(np.minimum(Cs, Df).sum() / max(1e-6, np.maximum(Cs, Df).sum()))
            if sc > best[0]:
                best = (sc, du, dv)
    sc0, bu, bv = best
    for du in np.arange(bu - 0.5, bu + 0.51, 0.125):
        for dv in np.arange(bv - 0.5, bv + 0.51, 0.125):
            M = np.float32([[1, 0, -du], [0, 1, -dv]])
            Cs = cv2.warpAffine(C, M, (C.shape[1], C.shape[0]), flags=cv2.INTER_LINEAR)
            sc = float(np.minimum(Cs, Df).sum() / max(1e-6, np.maximum(Cs, Df).sum()))
            if sc > best[0]:
                best = (sc, du, dv)
    return best[1], best[2], best[0]


def object_colour_pose(view, tpl, pose, Hh):
    """The object's pose from colour alone (its top face at height Hh against what surrounds it), measured the
    same way as the mark: a colour-to-geometry offset of the camera then shifts object and mark alike."""
    P = view.P
    rgb = view.rgb.astype(np.float32)
    win = make_win(pose[0], pose[1], tpl.rmax + 40.0)
    pts = grid_pts(win, Hh)
    u, v, ok = view.proj(pts)
    Pp = P[v, u]
    with np.errstate(invalid="ignore"):
        known = ok & np.isfinite(Pp[:, 2]) & (Pp[:, 2] < Hh + 4.0)
    shp = (win[3], win[2])
    known = known.reshape(shp)
    A = tpl.warp(pose, win) > 0.5
    inner = cv2.erode(A.astype(np.uint8), disk(4)) > 0
    ring = (cv2.dilate(A.astype(np.uint8), disk(25)) > 0) & ~(cv2.dilate(A.astype(np.uint8), disk(8)) > 0)
    if (known & ring).sum() < 200 or (known & inner).sum() < 100:
        return None
    col = rgb[v, u].reshape(shp[0], shp[1], 3)
    S = col.sum(axis=2) + 30.0
    feats = np.stack([col[..., 0] / S, col[..., 1] / S, 0.08 * np.log(S)], axis=-1).astype(np.float32)
    Tc = kmeans_centres(feats[known & ring], 4)
    Oc = kmeans_centres(feats[known & inner], 3)
    if len(Tc) == 0 or len(Oc) == 0:
        return None
    F = feats.reshape(-1, 3)
    dT = np.sqrt(((F[:, None, :] - Tc[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    dO = np.sqrt(((F[:, None, :] - Oc[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    lab = ((dO < dT).reshape(shp)) & known
    lab = cv2.morphologyEx(lab.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    lab = fill_holes(cv2.morphologyEx(lab, cv2.MORPH_CLOSE, disk(2)) > 0)
    near = cv2.dilate(A.astype(np.uint8), disk(12)) > 0
    lab = lab & near
    M = lab.astype(np.float32)
    K = (known | lab).astype(np.float32)
    p2, sc = refine(tpl, M, K, win, pose, steps=((1.0, 1.0), (0.5, 0.5), (0.25, 0.25), (0.12, 0.1)))
    return p2, sc


def mark_refine_view(view, tpl, goal_pose, name="view", min_iou=0.0):
    """Refine the mark's pose in one view: table colour clusters (a ring outside the coarse mark) against mark
    colour clusters (inside it), each table cell labelled by the nearer cluster (shading-tolerant features),
    then IoU registration of the template on the table plane."""
    P = view.P
    with np.errstate(invalid="ignore"):
        Z = P[..., 2]
        flat = view.fin & (np.abs(Z) < 2.5)
    rgb = view.rgb.astype(np.float32)
    du, dv = view.off_rgb
    if abs(du) > 0.01 or abs(dv) > 0.01:
        Msh = np.float32([[1, 0, -du], [0, 1, -dv]])
        rgb = cv2.warpAffine(rgb, Msh, (rgb.shape[1], rgb.shape[0]), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
    win = make_win(goal_pose[0], goal_pose[1], tpl.rmax + 45.0)
    pts = grid_pts(win, 0.0)
    u, v, ok = view.proj(pts)
    Pp = P[v, u]
    with np.errstate(invalid="ignore"):
        dxy = np.hypot(Pp[:, 0] - pts[:, 0], Pp[:, 1] - pts[:, 1])
        flat_ok = flat[v, u]
        known = ok & flat_ok & (dxy < 3.0)
    Ain = (tpl.warp(goal_pose, win) > 0.5).reshape(-1)
    if Ain.any():
        print("%s: inside the coarse mark: %d cells, in image %d, flat %d, near %d" % (
            name, int(Ain.sum()), int((ok & Ain).sum()), int((ok & flat_ok & Ain).sum()), int((known & Ain).sum())))
    shp = (win[3], win[2])
    known = known.reshape(shp)
    A = tpl.warp(goal_pose, win) > 0.5
    inner = cv2.erode(A.astype(np.uint8), disk(4)) > 0
    ring = (cv2.dilate(A.astype(np.uint8), disk(30)) > 0) & ~(cv2.dilate(A.astype(np.uint8), disk(8)) > 0)
    if (known & ring).sum() < 300 or (known & inner).sum() < 100:
        print("%s: too little seen (ring %d, inner %d)" % (name, (known & ring).sum(), (known & inner).sum()))
        return None
    col = rgb[v, u].reshape(shp[0], shp[1], 3)
    S = col.sum(axis=2) + 30.0
    feats = np.stack([col[..., 0] / S, col[..., 1] / S, 0.08 * np.log(S)], axis=-1).astype(np.float32)
    Tc = kmeans_centres(feats[known & ring], 4)
    Mc = kmeans_centres(feats[known & inner], 4)
    if len(Tc) == 0 or len(Mc) == 0:
        return None
    # mark clusters that look like the table (outlined marks: bare table inside) are not mark colours
    dmt = np.sqrt(((Mc[:, None, :] - Tc[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    Mc = Mc[dmt > 0.025]
    if len(Mc) == 0:
        print("%s: no mark colour apart from the table" % name)
        return None
    F = feats.reshape(-1, 3)
    dT = np.sqrt(((F[:, None, :] - Tc[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    dM = np.sqrt(((F[:, None, :] - Mc[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    raw = ((dM < dT).reshape(shp)) & known
    near = cv2.dilate(A.astype(np.uint8), disk(15)) > 0
    lab_old = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    lab_old = fill_holes((cv2.morphologyEx(lab_old, cv2.MORPH_CLOSE, disk(2)) > 0) & near)
    rho = float(raw[known & inner].mean()) if (known & inner).any() else 1.0
    cover = float(lab_old[known & inner].mean()) if (known & inner).any() else 1.0
    if cover < 0.9 and rho < 0.85:
        # a pattern with parts that look like the table (dark checks on dark wood...): smooth the density of
        # mark-coloured cells and cut at half the density inside the mark (the edge, whatever the pattern)
        kf = known.astype(np.float32)
        dens = cv2.GaussianBlur(raw.astype(np.float32), (0, 0), 3.0)
        norm = cv2.GaussianBlur(kf, (0, 0), 3.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            dens = np.where(norm > 0.2, dens / np.maximum(norm, 1e-6), 0.0)
        rho_s = float(np.median(dens[known & inner]))
        lab = (dens > 0.5 * rho_s) & known
        print("%s: patterned mark (density inside %.2f, filled %.2f): smoothed mask" % (name, rho, cover))
        lab = fill_holes(lab & near)
    else:
        lab = lab_old
    ratio = float(lab.sum()) / max(1.0, float((A & known).sum() + 1))
    if ratio < 0.6 or ratio > 1.4:
        print("%s: mark mask ratio %.2f: not used" % (name, ratio))
        return None
    M = lab.astype(np.float32)
    K = (known | lab).astype(np.float32)
    s0 = iou(tpl.warp(goal_pose, win), M, K)
    pose, sc = refine(tpl, M, K, win, goal_pose,
                      steps=((2.0, 2.0), (1.0, 1.0), (0.5, 0.5), (0.25, 0.25), (0.12, 0.1)))
    print("%s: %d table / %d mark colours, ratio %.2f, iou %.3f -> %.3f, shift (%.1f, %.1f) mm, %.2f deg" % (
        name, len(Tc), len(Mc), ratio, s0, sc, pose[0] - goal_pose[0], pose[1] - goal_pose[1],
        math.degrees(wrap(pose[2] - goal_pose[2]))))
    if sc < min_iou:
        return None
    return pose, sc, lab, win


# ---------------------------------------------------------------- controller
class Runner:
    def __init__(self, robot):
        self.r = robot
        self.mode = {"left": "home", "right": "home"}   # home | parked | free
        self.closed = {"left": False, "right": False}
        self.low = {"left": False, "right": False}       # tool down at pushing height, next to the object
        self.heavy = False
        self.gslide = 1.0
        self.extra = EXTRA0
        self.bad = []
        self.tpl = None
        self.H = None
        self.goals = []
        self.pose = None
        self.nshow = 0
        self.wm_ok = False
        self.polys = []
        self.mass = 0.3
        self.mu = 0.5
        self.wm_calls = 0
        self.trace_fmt_shown = False
        self.mu_known = False
        self.nfit = 0
        self.npush = 0
        self.noimp = 0
        self.wm_fail = 0
        self.hb = np.zeros(3)
        self.nverify = 0
        self.nrej = 0
        self.skip_wm_once = False
        self.dzt = 1.0
        self.hview = None
        self.cands = []

    # ---- basics
    def tleft(self):
        try:
            return 100.0 - float(self.r.time_s())
        except Exception:
            return 0.0

    def reserve(self):
        t = 1.0
        for arm in ("left", "right"):
            if self.mode[arm] == "free":
                t += 4.5
            elif self.mode[arm] == "parked":
                t += 2.5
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
        if res.get("curved", False):
            print("  (curved move)", arm)
        return res

    def tcp(self, arm):
        st = self.r.state(arm)
        return np.array(st["tcp_mm"], dtype=float), st

    def look(self):
        try:
            fr = self.r.look(["head"])
        except Exception:
            fr = self.r.look()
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
    def lift_cmds(self, arm, p, st, zs):
        """Commands that take the tool straight up to zs in stages: first just above the object, then (if the
        tool is far out, where a straight line up may be impossible and the arm would swing on a curved path)
        in towards the arm's base, then up."""
        a = [float(v) for v in st["approach_dir"]]
        c = [float(v) for v in st["closing_dir"]]
        cmds = []
        if p[2] >= zs - 3.0:
            return cmds
        z1 = min(zs, (self.H if self.H is not None else 30.0) + 45.0)
        q = np.array(p, dtype=float)
        if q[2] < z1 - 3.0:
            cmds.append(["move", arm, [float(q[0]), float(q[1]), float(z1)], a, c, False])
            q[2] = z1
        if zs > z1 + 3.0:
            base = BASES[arm]
            d = float(np.linalg.norm(q[:2] - base))
            if d > LIFT_RADIUS:
                q[:2] = base + (q[:2] - base) * (LIFT_RADIUS / d)
                cmds.append(["move", arm, [float(q[0]), float(q[1]), float(z1)], a, c, False])
            cmds.append(["move", arm, [float(q[0]), float(q[1]), float(zs)], a, c, False])
        return cmds

    def park_cmds(self, arm, p, st):
        """Commands that take a tool from near the object to its park position along straight segments only:
        staged lift, straight up to PARK_Z, then across at that height, the orientation kept all along (a move
        that changes the orientation while travelling may be made on a curved joint path that can swing low)."""
        a = [float(v) for v in st["approach_dir"]]
        c = [float(v) for v in st["closing_dir"]]
        cmds = self.lift_cmds(arm, p, st, SAFE_Z)
        q = np.array(p, dtype=float)
        if cmds:
            q = np.array(cmds[-1][2], dtype=float)
        if float(np.dot(unit(np.asarray(a, dtype=float)), DOWN)) < math.cos(math.radians(8.0)):
            # a tilted gripper keeps no straight path across the table: point it down first, in place, up here
            a = [0.0, 0.0, -1.0]
            cl = np.asarray(c, dtype=float)
            cl = unit(np.array([cl[0], cl[1], 0.0])) if math.hypot(cl[0], cl[1]) > 0.2 else np.array([0.0, 1.0, 0.0])
            c = [float(cl[0]), float(cl[1]), 0.0]
            cmds.append(["move", arm, [float(q[0]), float(q[1]), float(q[2])], a, c, False])
        pk = PARKS[arm][0]
        zt = max(SAFE_Z, float(q[2]))
        cmds.append(["move", arm, [float(pk[0]), float(pk[1]), zt], a, c, False])
        if zt < PARK_Z - 3.0:
            cmds.append(["move", arm, [float(pk[0]), float(pk[1]), PARK_Z], a, c, False])
        return cmds

    def lift(self, arm, z=None):
        p, st = self.tcp(arm)
        zs = z if z is not None else (self.H + TRANSIT_CLEAR + 25.0 if self.H is not None else 150.0)
        for cmd in self.lift_cmds(arm, p, st, zs):
            r = self.mv(arm, cmd[2], cmd[3], cmd[4], False)
            if r.get("curved", False):
                print("  warning: a lift move was curved")
        self.low[arm] = False

    def move_away(self, arm, idx=0):
        if self.mode[arm] == "free":
            p, st = self.tcp(arm)
            ok = True
            for cmd in self.park_cmds(arm, p, st):
                r = self.mv(arm, cmd[2], cmd[3], cmd[4], False)
                if not r.get("moved", False):
                    ok = False
                    break
                if r.get("curved", False):
                    print("  warning: a park move was curved")
            self.low[arm] = False
            if ok:
                self.mode[arm] = "parked"
                return True
            self.lift(arm, SAFE_Z)
        for q in PARKS[arm][idx:]:
            for c in ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0)):
                r = self.mv(arm, q, DOWN, c)
                if r.get("moved", False):
                    self.mode[arm] = "parked"
                    self.low[arm] = False
                    return True
        print("could not park", arm)
        return False

    def activate(self, arm):
        other = "right" if arm == "left" else "left"
        if self.mode[other] == "free":
            self.move_away(other)
        if self.mode[arm] == "home":
            if not self.move_away(arm):
                print("activating", arm, "from its start pose")
        if not self.closed[arm]:
            try:
                self.r.set_gripper(arm, 0.0)
            except Exception as e:
                print("gripper error", e)
            self.closed[arm] = True
        return True

    def finish_all(self):
        for arm in ("left", "right"):
            if self.mode[arm] == "free":
                if not self.move_away(arm):
                    p, st = self.tcp(arm)
                    self.mv(arm, (p[0], p[1], p[2] + 60.0), st["approach_dir"], st["closing_dir"])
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
                    self.robust_home(arm)
                except Exception as e:
                    print("home error", e)
                self.mode[arm] = "home"

    def robust_home(self, arm):
        start = np.array([-300.0 if arm == "left" else 300.0, -207.0, 157.0])
        r = self.r.home(arm)
        p, st = self.tcp(arm)
        if float(np.linalg.norm(p - start)) < 25.0:
            return True
        print("home did not arrive (%s): recovering" % str(r.get("why", "") if isinstance(r, dict) else r)[:80])
        for q, c in ((PARKS[arm][1], (1.0, 0.0, 0.0)), (PARKS[arm][0], (0.0, 1.0, 0.0))):
            self.mv(arm, q, DOWN, c)
            self.r.home(arm)
            p, st = self.tcp(arm)
            if float(np.linalg.norm(p - start)) < 25.0:
                return True
        self.mv(arm, start, (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0))
        p, st = self.tcp(arm)
        return float(np.linalg.norm(p - start)) < 25.0

    # ---- perception
    def perceive(self):
        # the start-pose grippers hide part of the table from the head camera: park both first
        self.move_away("left")
        self.move_away("right")
        det = None
        goals = []
        for attempt in range(2):
            v = self.look()
            det = detect_object(v)
            if det is None:
                continue
            tpl, Hobj, nocc, occx = det
            cands = mark_candidates(self.r, v)
            print("mark candidates:", len(cands))
            goals = register_mark(v, tpl, Hobj, cands)
            if goals:
                break
        if det is None or not goals:
            print("perception failed: object", det is not None, "goals", len(goals))
            return False
        tpl, Hobj, nocc, occx = det
        self.tpl = tpl
        self.H = Hobj
        self.pose = np.array([tpl.cx, tpl.cy, 0.0])
        self.hview = v
        self.cands = cands
        # a sharper template of the object from a close wrist view from above
        try:
            arm = "left" if (np.linalg.norm(self.pose[:2] - BASES["left"])
                             < np.linalg.norm(self.pose[:2] - BASES["right"])) else "right"
            vw = self.wrist_look(arm, self.pose[:2], 170.0)
            if vw is not None:
                # height tolerance from the depth noise on the top face: a loose tolerance adds the rim of the
                # side faces seen by the camera to the template (a one-sided band that shifts its centre)
                dzt = 1.0
                try:
                    with np.errstate(invalid="ignore"):
                        zz = vw.Z[vw.fin & (np.abs(vw.Z - Hobj) < 4.0)]
                    if len(zz) > 200:
                        hm = float(np.median(zz))
                        mad = float(np.median(np.abs(zz - hm)))
                        dzt = float(np.clip(3.0 * 1.4826 * mad, TOP_DZ, 1.0))
                        print("top face depth spread %.2f mm: template height tolerance %.2f" % (1.4826 * mad, dzt))
                except Exception as e:
                    print("depth spread error", repr(e))
                self.dzt = dzt
                dw = detect_object(vw, near=self.pose[:2], dz=dzt, dmax=2.0)
                if dw is not None:
                    tw, Hw, _, _ = dw
                    ratio = tw.area / max(1.0, tpl.area)
                    print("wrist template: area %.0f (head %.0f), H %.1f (head %.1f)" % (tw.area, tpl.area, Hw, Hobj))
                    try:
                        print("calibration medians: head", v.calib_raw, "wrist", vw.calib_raw)
                        print("top-face colour/depth shift: head", top_colour_offset(v, Hobj, self.pose[:2]),
                              "wrist", top_colour_offset(vw, Hw, self.pose[:2]))
                    except Exception as e:
                        print("offset diag error", repr(e))
                    if 0.8 < ratio < 1.2 and abs(Hw - Hobj) < 6.0:
                        g2 = register_mark(v, tw, Hw, cands)
                        if g2:
                            self.tpl, self.H = tw, Hw
                            tpl, Hobj = tw, Hw
                            self.pose = np.array([tw.cx, tw.cy, 0.0])
                            goals = g2
                            print("using the wrist template")
        except Exception as e:
            print("wrist template error", repr(e))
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
        F, W = finger_geom(self.H)
        print("finger at the rim: front %.1f, half width %.1f" % (F, W))
        self.overlay(v, "initial detection")
        try:
            self.refine_mark(v)
        except Exception as e:
            print("mark refinement error", repr(e))
        try:
            self.wm_setup()
        except Exception as e:
            print("world model setup error", repr(e))
            self.wm_ok = False
        return True

    def refine_mark(self, hview):
        for g in self.goals:
            res = mark_refine_view(hview, self.tpl, g["pose"], "head view", 0.8)
            if res is not None:
                pose = res[0]
                if (math.hypot(pose[0] - g["pose"][0], pose[1] - g["pose"][1]) < 8.0
                        and abs(wrap(pose[2] - g["pose"][2])) < math.radians(5.0)):
                    g["head_pose"] = pose
        g0 = np.array(self.goals[0]["pose"], dtype=float)
        dl = float(np.linalg.norm(g0[:2] - BASES["left"]))
        dr = float(np.linalg.norm(g0[:2] - BASES["right"]))
        arm = "left" if dl < dr else "right"
        other = "right" if arm == "left" else "left"
        if self.mode[other] == "free":
            q, st = self.tcp(other)
            if float(np.linalg.norm(q[:2] - g0[:2])) < 220.0:
                self.move_away(other)
        view = self.wrist_look(arm, g0[:2], 150.0)
        if DIAG:
            for rot in (90.0, 180.0, -90.0):
                try:
                    p, st = self.tcp(arm)
                    base_dir = rot2(math.radians(rot)) @ (np.asarray(BASES[arm], dtype=float) - g0[:2])
                    tcp, c, k = wrist_view_pose(g0[:2], g0[:2] + base_dir, 150.0, st["closing_dir"])
                    r = self.mv(arm, tcp, DOWN, c)
                    if not r.get("moved", False):
                        print("DIAG view rot %.0f refused" % rot)
                        continue
                    p, st = self.tcp(arm)
                    ca = np.asarray(st["closing_dir"], dtype=float)
                    want = g0[:2] + k * np.array([ca[1], -ca[0]])
                    self.mv(arm, (want[0], want[1], 150.0), DOWN, ca)
                    v2 = View(self.r.look([arm + "_wrist"])[arm + "_wrist"])
                    res2 = mark_refine_view(v2, self.tpl, g0, "DIAG wrist rot %.0f" % rot, 0.0)
                    if res2 is not None:
                        print("DIAG rot %.0f: mark pose (%.2f, %.2f, %.2f deg), camera x axis (%.2f, %.2f)" % (
                            rot, res2[0][0], res2[0][1], math.degrees(res2[0][2]), v2.f.R[0][0], v2.f.R[1][0]))
                except Exception as e:
                    print("DIAG error", repr(e))
            if view is not None:
                print("DIAG rot 0: camera x axis (%.2f, %.2f)" % (view.f.R[0][0], view.f.R[1][0]))
        best_img = None
        if DIAG and view is not None:
            try:
                print("DIAG wrist view off", view.off, "head view off", hview.off)
                res = mark_refine_view(view, self.tpl, self.goals[0]["pose"], "DIAG", 0.0)
                if res is not None:
                    pose = res[0]
                    img = view.rgb.copy()
                    for dxy, col in (((0.0, 0.0), (0, 255, 0)), ((-1.3, -1.2), (0, 0, 255))):
                        R = rot2(pose[2])
                        w = self.tpl.outline @ R.T + np.array([pose[0] + dxy[0], pose[1] + dxy[1]])
                        pts = np.concatenate([w, np.zeros((len(w), 1))], axis=1)
                        uv, dep = view.f.project(pts)
                        uv = np.asarray(uv, dtype=float).reshape(-1, 2)
                        cv2.polylines(img, [np.round(uv * 4).astype(np.int32).reshape(-1, 1, 2)], True, col, 1,
                                      cv2.LINE_AA, 2)
                    lab = res[2]
                    uvc, dep = view.f.project(np.array([[pose[0], pose[1], 0.0]]))
                    u0, v0 = int(uvc[0][0]), int(uvc[0][1])
                    for (du, dv) in ((-90, -60), (60, 30)):
                        cu, cv_ = u0 + du, v0 + dv
                        crop = img[max(0, cv_ - 40):cv_ + 40, max(0, cu - 60):cu + 60]
                        big = np.repeat(np.repeat(crop, 4, axis=0), 4, axis=1)
                        self.show("DIAG crop %d %d" % (du, dv), big)
                    self.show("DIAG full", img)
            except Exception as e:
                print("DIAG error", repr(e))
        for g in self.goals:
            res = None
            if view is not None:
                res = mark_refine_view(view, self.tpl, g["pose"], "wrist view", 0.85)
            new = None
            if res is not None:
                pose = res[0]
                if (math.hypot(pose[0] - g["pose"][0], pose[1] - g["pose"][1]) < 10.0
                        and abs(wrap(pose[2] - g["pose"][2])) < math.radians(6.0)):
                    new = pose
                    if best_img is None:
                        best_img = (pose, res[2], res[3])
            if new is None and "head_pose" in g:
                new = g["head_pose"]
            if new is not None:
                hp = g.get("head_pose", g["pose"])
                print("goal refined: coarse (%.1f, %.1f, %.1f deg) head (%.1f, %.1f, %.1f deg) -> (%.1f, %.1f, %.1f deg)"
                      % (g["pose"][0], g["pose"][1], math.degrees(g["pose"][2]), hp[0], hp[1],
                         math.degrees(hp[2]), new[0], new[1], math.degrees(new[2])))
                g["pose"] = np.array(new, dtype=float)
        if view is None:
            return
        try:
            img = view.rgb.copy()
            if best_img is not None and len(self.tpl.outline):
                pose = best_img[0]
                R = rot2(pose[2])
                w = self.tpl.outline @ R.T + np.array([pose[0], pose[1]])
                pts = np.concatenate([w, np.zeros((len(w), 1))], axis=1)
                uv, dep = view.f.project(pts)
                uv = np.asarray(uv, dtype=float).reshape(-1, 2)
                uv = uv[np.all(np.isfinite(uv), axis=1)]
                if len(uv) > 2:
                    cv2.polylines(img, [np.round(uv).astype(np.int32).reshape(-1, 1, 2)], True, (0, 80, 255), 1)
            self.show("wrist view of the mark", img)
        except Exception as e:
            print("wrist overlay failed", e)

    def wrist_look(self, arm, target, z):
        """Put the arm's wrist camera above `target` (fingers pointing down) and look with it."""
        target = np.asarray(target, dtype=float)[:2]
        if self.mode[arm] == "free":
            self.lift(arm, min(SAFE_Z, z))
        for zz in (z, z + 50.0):
            for rot in (0.0, 90.0, -90.0, 180.0):
                p, st = self.tcp(arm)
                base_dir = np.asarray(BASES[arm], dtype=float) - target
                if rot != 0.0:
                    base_dir = rot2(math.radians(rot)) @ base_dir
                tcp, c, k = wrist_view_pose(target, target + base_dir, zz, st["closing_dir"])
                if float(np.linalg.norm(tcp[:2] - BASES[arm])) > 480.0:
                    continue
                if arm == "left" and tcp[0] > XLIM + 60.0 or arm == "right" and tcp[0] < -XLIM - 60.0:
                    continue
                # turn in place first, then travel with the orientation kept (straight segments only)
                cc = np.asarray(st["closing_dir"], dtype=float)
                ac = np.asarray(st["approach_dir"], dtype=float)
                if (abs(float(np.dot(unit(cc), unit(c)))) < math.cos(math.radians(8.0))
                        or float(np.dot(unit(ac), DOWN)) < math.cos(math.radians(8.0))):
                    rr = self.mv(arm, p, DOWN, c)
                    if not rr.get("moved", False):
                        print("wrist view: turning in place refused:", rr.get("why", ""))
                    p, st = self.tcp(arm)
                    tcp, c, k = wrist_view_pose(target, target + base_dir, zz, st["closing_dir"])
                r = self.mv(arm, tcp, DOWN, c)
                if r.get("curved", False):
                    print("  warning: the move to the wrist view was curved")
                if not r.get("moved", False):
                    print("wrist view pose refused at z=%.0f rot %.0f: %s" % (zz, rot, r.get("why", "")))
                    continue
                self.mode[arm] = "free"
                self.low[arm] = False
                p, st = self.tcp(arm)
                ca = np.asarray(st["closing_dir"], dtype=float)
                want = target + k * np.array([ca[1], -ca[0]])
                if float(np.linalg.norm(want - p[:2])) > 5.0:
                    r = self.mv(arm, (want[0], want[1], zz), DOWN, ca)
                    if not r.get("moved", False):
                        print("wrist view correction refused:", r.get("why", ""))
                fr = self.r.look([arm + "_wrist"])
                return View(fr[arm + "_wrist"])
        return None

    def wrist_measure(self):
        """The object's pose from a close wrist view from above (the final check)."""
        arm = "left" if (np.linalg.norm(self.pose[:2] - BASES["left"])
                         < np.linalg.norm(self.pose[:2] - BASES["right"])) else "right"
        other = "right" if arm == "left" else "left"
        if self.mode[other] == "free":
            self.move_away(other)
        vw = self.wrist_look(arm, self.pose[:2], 170.0)
        if vw is None:
            return None
        pose, sc, kf = measure_object(vw, self.tpl, self.H, self.pose, dz=self.dzt, dmax=2.0)
        print("wrist measurement: score %.3f known %.2f" % (sc, kf))
        if sc < 0.75:
            return None
        try:
            rc = object_colour_pose(vw, self.tpl, pose, self.H)
            if rc is not None:
                print("wrist measurement by colour: (%.2f, %.2f, %.2f deg) iou %.3f; by depth (%.2f, %.2f, %.2f deg)" % (
                    rc[0][0], rc[0][1], math.degrees(rc[0][2]), rc[1], pose[0], pose[1], math.degrees(pose[2])))
        except Exception as e:
            print("colour measurement error", repr(e))
        try:
            img = vw.rgb.copy()
            for pp, col in ((pose, (0, 255, 0)), (self.pick_goal(pose), (0, 80, 255))):
                R = rot2(pp[2])
                w = self.tpl.outline @ R.T + np.array([pp[0], pp[1]])
                zz = self.H if col[1] == 255 else 0.0
                pts = np.concatenate([w, np.full((len(w), 1), zz)], axis=1)
                uv, dep = vw.f.project(pts)
                uv = np.asarray(uv, dtype=float).reshape(-1, 2)
                uv = uv[np.all(np.isfinite(uv), axis=1)]
                if len(uv) > 2:
                    cv2.polylines(img, [np.round(uv).astype(np.int32).reshape(-1, 1, 2)], True, col, 1)
            self.show("wrist check", img)
        except Exception as e:
            print("overlay failed", e)
        return pose

    # ---- world model
    def wm_setup(self):
        self.wm_ok = False
        try:
            av = self.r.wm_available()
            self.wm_ok = bool(av.get("simulation", False))
        except Exception as e:
            print("wm_available error", e)
        if not self.wm_ok:
            print("world model: not available")
            return
        self.polys = template_polys(self.tpl)
        print("world model: object as %d convex pieces" % len(self.polys))
        if not self.polys:
            self.wm_ok = False
            return
        st = self.r.wm_reset(estimate=self.wm_estimate(self.pose), settle_s=0.3)
        res = self.r.wm_simulate([[["wait", 1.5]]], horizon_s=3.0)
        p0 = self.wm_pose(st.get("bodies", {}).get("w_obj"))
        p1 = self.wm_pose(res[0].get("bodies", {}).get("w_obj")) if res else None
        if p0 is None or p1 is None:
            print("world model: object not found")
            self.wm_ok = False
            return
        print("world model: settled pose (%.1f, %.1f, %.1f) vs estimate (%.1f, %.1f, %.1f); drift in 1.5 s %.2f mm" % (
            p0[0], p0[1], math.degrees(p0[2]), self.pose[0], self.pose[1], math.degrees(self.pose[2]),
            math.hypot(p1[0] - p0[0], p1[1] - p0[1])))

    def wm_estimate(self, pose, mu=None):
        return {"polys": self.polys, "thick": float(self.H), "mass": float(self.mass),
                "mu": float(self.mu if mu is None else mu),
                "pose": [float(pose[0]), float(pose[1]), math.degrees(float(pose[2]))]}

    def wm_budget_ok(self, E0):
        try:
            ws = self.r.wm_stats()
            used = float(ws.get("wall_s", 0.0))
            bud = float(ws.get("budget", {}).get("wall_s", 600.0))
            frac = used / max(1.0, bud)
            if frac > 0.85:
                return False
            if frac > 0.55 and E0 < 25.0:
                return False
            return True
        except Exception as e:
            print("wm_stats error", e)
            return True

    def cur_xy(self):
        cur = {}
        for arm in ("left", "right"):
            try:
                cur[arm] = self.tcp(arm)[0][:2]
            except Exception:
                cur[arm] = np.array(PARKS[arm][0][:2])
        return cur

    def fit_mu(self, old, obs, t0, t1):
        """Replay the push the robot just made in the model under several frictions; keep the one that best
        reproduces the observed outcome."""
        acts = self.r.wm_actions(t0, t1)
        actions = acts.get("actions", []) if isinstance(acts, dict) else []
        if not actions:
            return
        hz = 0.04 * len(actions) + 1.0
        mus = [0.05, 0.12, 0.3, 0.7]
        errs = []
        for mu in mus:
            self.r.wm_reset(estimate=self.wm_estimate(old, mu), at_s=t0)
            res = self.r.wm_simulate([[["actions", actions]]], horizon_s=hz, settle_s=1.0)
            pr = self.wm_pose(res[0].get("bodies", {}).get("w_obj")) if res else None
            errs.append(pose_err(self.tpl, pr, obs) if pr is not None else 1e9)
        self.nfit += 1
        e = np.array(errs)
        print("  friction fit: " + ", ".join("mu %.2f: %.1f" % (m, v) for m, v in zip(mus, errs)))
        if not np.all(np.isfinite(e)) or e.max() - e.min() < 0.5:
            print("  friction fit: no information")
            return
        i = int(np.argmin(e))
        lm = math.log(mus[i])
        if 0 < i < len(mus) - 1:
            x0, x1, x2 = math.log(mus[i - 1]), lm, math.log(mus[i + 1])
            y0, y1, y2 = e[i - 1], e[i], e[i + 1]
            den = (x0 - x1) * (x0 - x2) * (x1 - x2)
            if abs(den) > 1e-9:
                A = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
                B = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / den
                if A > 1e-9:
                    lm = float(np.clip(-B / (2 * A), x0, x2))
        new = math.exp(lm)
        if self.mu_known:
            new = math.exp(0.5 * math.log(self.mu) + 0.5 * lm)
        self.mu = float(np.clip(new, 0.03, 1.2))
        self.mu_known = True
        print("  friction estimate: %.3f" % self.mu)
        try:
            self.r.wm_note({"estimate": {"mu": round(self.mu, 3), "errors": [round(float(v), 2) for v in errs]}})
        except Exception:
            pass

    def wm_pose(self, b):
        if b is None:
            return None
        if isinstance(b, dict):
            pos = b.get("pos")
            rot = b.get("rot")
        else:
            pos, rot = b, None
        if pos is None:
            return None
        yaw = 0.0
        if rot is not None:
            R = np.asarray(rot, dtype=float).reshape(3, 3)
            yaw = math.atan2(R[1, 0], R[0, 0])
        return np.array([float(pos[0]), float(pos[1]), yaw])

    def build_cmds(self, q, real=False):
        """The robot commands of a candidate (a push or a turn), from the robot's present state; with tags.
        real: the commands for the robot, whose push length carries the learnt contact offset (self.extra);
        the model simulates the nominal push."""
        cfg = q["cfg"]
        arm = cfg["arm"]
        other = "right" if arm == "left" else "left"
        a = [0.0, 0.0, -1.0] if q.get("kind") == "turn" else [float(v) for v in cfg["a"]]
        c = [float(v) for v in cfg["c"]]
        tz, ztr = cfg["tz"], cfg["ztr"]
        tcp0 = np.asarray(cfg["tcp0"], dtype=float)
        cmds, tags = [], []
        if self.mode[other] == "free":
            qq, st = self.tcp(other)
            pc = self.park_cmds(other, qq, st)
            for k, cm in enumerate(pc):
                cmds.append(cm)
                tags.append("park_other" if k == len(pc) - 1 else "lift_other")
        if self.mode[arm] == "home":
            cmds.append(["move", arm, list(PARKS[arm][0]), [0.0, 0.0, -1.0], [0.0, 1.0, 0.0], False])
            tags.append("park_self")
        if not self.closed[arm]:
            cmds.append(["set_gripper", arm, 0.0])
            tags.append("close")
        p, st = self.tcp(arm)
        F, W = finger_geom(self.H)
        a_cur = unit(np.asarray(st["approach_dir"], dtype=float))
        c_cur = unit(np.asarray(st["closing_dir"], dtype=float))
        if self.mode[arm] == "home":
            # the park command above takes it there first
            p = np.array(PARKS[arm][0], dtype=float)
            a_cur = DOWN.copy()
            c_cur = np.array([0.0, 1.0, 0.0])
        same_or = (float(np.dot(a_cur, unit(a))) > math.cos(math.radians(8.0))
                   and abs(float(np.dot(c_cur, unit(c)))) > math.cos(math.radians(8.0)))
        if (self.low[arm] and self.mode[arm] == "free" and abs(p[2] - tz) < 4.0 and same_or
                and path_clear(self.tpl, self.pose, p[:2], tcp0, max(F, W) + 5.0)):
            cmds.append(["move", arm, [float(tcp0[0]), float(tcp0[1]), tz], a, c, False])
            tags.append("low")
        else:
            turn_big = float(np.dot(a_cur, unit(a))) < math.cos(math.radians(15.0))
            qp = np.array(p, dtype=float)
            if self.mode[arm] != "home":
                ztop = SAFE_Z if turn_big else ztr
                for cm in self.lift_cmds(arm, p, st, ztop):
                    cmds.append(cm)
                    tags.append("lift")
                    qp = np.array(cm[2], dtype=float)
            if turn_big:
                # a new tilt: turned high above the table (as before)
                cmds.append(["move", arm, [float(tcp0[0]), float(tcp0[1]), float(max(SAFE_Z, ztr))], a, c, False])
                tags.append("transit")
            elif not same_or and self.mode[arm] == "free" and qp[2] < SAFE_Z - 3.0:
                # near the object: turn the gripper in place, just above it, then travel with the orientation kept
                # (a move that turns while it travels may be made on a curved joint path that can swing low)
                cmds.append(["move", arm, [float(qp[0]), float(qp[1]), float(qp[2])], a, c, False])
                tags.append("transit")
            cmds.append(["move", arm, [float(tcp0[0]), float(tcp0[1]), ztr], a, c, False])
            tags.append("transit")
            cmds.append(["move", arm, [float(tcp0[0]), float(tcp0[1]), tz], a, c, False])
            tags.append("descend")
        ndesc = len(cmds)
        if q.get("kind") == "turn":
            C = q["C"]
            cmds.append(["turn", arm, [float(C[0]), float(C[1]), float(tz)], [0.0, 0.0, 1.0], float(q["ang"])])
            tags.append("turn")
            te = np.asarray(q["te"], dtype=float)
            bk = np.asarray(q["pend"], dtype=float) - 4.0 * te
            cmds.append(["move", arm, [float(bk[0]), float(bk[1]), tz], a, [float(te[0]), float(te[1]), 0.0], False])
            tags.append("retreat")
        else:
            u = np.asarray(q["u"], dtype=float)
            D = q["D"]
            if real:
                D = max(float(q.get("kc", 0.0)) - 2.0, D + self.extra)
            end = tcp0 + D * u
            gentle = q.get("gentle", False) and (D - float(q.get("kc", 0.0))) <= GENTLE_MAX
            if gentle or self.heavy:
                # up to just short of the contact at 5 cm/s, then small steps (slow contact: no kick)
                kc_eff = float(q.get("kc", 0.0)) + (min(0.0, self.extra) if real else 0.0)
                pre = max(0.0, kc_eff - 3.0)
                if pre > 0.5:
                    p1 = tcp0 + pre * u
                    cmds.append(["move", arm, [float(p1[0]), float(p1[1]), tz], a, c, not self.heavy])
                    tags.append("approach")
                step = 2.5 if (self.heavy and not gentle) else GENTLE_STEP
                s = pre
                while s < D - 1e-6 and len(cmds) < 150:
                    s = min(D, s + step)
                    p1 = tcp0 + s * u
                    cmds.append(["move", arm, [float(p1[0]), float(p1[1]), tz], a, c, False])
                    tags.append("step")
            else:
                cmds.append(["move", arm, [float(end[0]), float(end[1]), tz], a, c, True])
                tags.append("push")
            bk = end - 4.0 * u
            cmds.append(["move", arm, [float(bk[0]), float(bk[1]), tz], a, c, False])
            tags.append("retreat")
        return cmds, tags, ndesc

    def execute_cmds(self, q, cmds, tags):
        """Run a candidate's commands on the robot (the same commands the model simulated)."""
        arm = q["cfg"]["arm"]
        other = "right" if arm == "left" else "left"
        for cmd, tag in zip(cmds, tags):
            if self.tleft() < self.reserve() + 0.5:
                print("  out of time during the candidate")
                return False
            name = cmd[0]
            if name == "set_gripper":
                try:
                    self.r.set_gripper(cmd[1], float(cmd[2]))
                except Exception as e:
                    print("gripper error", e)
                self.closed[cmd[1]] = float(cmd[2]) < 10.0
                continue
            if name == "turn":
                try:
                    r = self.r.turn(cmd[1], cmd[2], cmd[3], cmd[4])
                except Exception as e:
                    print("turn error", e)
                    r = {"moved": False, "why": "error"}
                if not isinstance(r, dict):
                    r = {"moved": True, "done": True}
                if not r.get("moved", False):
                    print("  turn refused:", r.get("why", ""))
                    self.bad.append((arm, 0.0, q["cfg"]["tcp0"][0], q["cfg"]["tcp0"][1]))
                    self.lift(arm)
                    return False
                continue
            r = self.mv(cmd[1], cmd[2], cmd[3], cmd[4], cmd[5])
            if not r.get("moved", False):
                print("  %s refused: %s" % (tag, r.get("why", "")))
                if tag in ("low", "transit", "descend", "push"):
                    self.bad.append((arm, q["cfg"].get("tilt", 0.0), q["cfg"]["tcp0"][0], q["cfg"]["tcp0"][1]))
                if self.mode[arm] == "free":
                    self.lift(arm)
                return False
            if tag == "park_other":
                self.mode[other] = "parked"
                self.low[other] = False
            elif tag == "lift_other":
                self.low[other] = False
            elif tag == "park_self":
                self.mode[arm] = "parked"
            elif tag in ("transit", "lift"):
                self.mode[arm] = "free"
                self.low[arm] = False
            elif tag in ("descend", "low"):
                self.mode[arm] = "free"
                if not r.get("done", False):
                    print("  %s not completed: %s" % (tag, r.get("why", "")))
                    self.bad.append((arm, q["cfg"].get("tilt", 0.0), q["cfg"]["tcp0"][0], q["cfg"]["tcp0"][1]))
                    self.lift(arm)
                    return False
                self.low[arm] = q["cfg"].get("tilt", 0.0) == 0.0
            elif tag == "push" and cmd[5]:
                p, st = self.tcp(arm)
                tgt = np.asarray(cmd[2], dtype=float)
                rem = float(np.linalg.norm(tgt[:2] - p[:2]))
                if rem > 1.5 and "contact" in str(r.get("why", "")):
                    print("  stopped on contact %.1f mm short: pushing in steps" % rem)
                    self.heavy = True
                    u = unit(tgt[:2] - p[:2])
                    pos = 0.0
                    n = 0
                    while pos < rem - 0.3 and n < 60:
                        n += 1
                        if self.tleft() < self.reserve() + 1.0:
                            break
                        pos = min(rem, pos + 4.0)
                        qq = p[:2] + pos * u
                        r2 = self.mv(arm, (qq[0], qq[1], tgt[2]), cmd[3], cmd[4])
                        if "short" in str(r2.get("why", "")):
                            print("  push held up")
                            break
        if not self.low[arm]:
            self.lift(arm)
        return True

    def turn_candidates(self, pose, goal, nmax=3):
        """Rotation candidates: a finger against an edge far from the centre, the gripper then turned about the
        object's centre so that the finger sweeps along an arc and turns the object."""
        tpl = self.tpl
        dth = wrap(goal[2] - pose[2])
        if abs(dth) < math.radians(5.0):
            return []
        sgn = 1.0 if dth > 0 else -1.0
        C = np.array([pose[0], pose[1]])
        R = rot2(pose[2])
        F, W = finger_geom(self.H)
        items = []
        for (b, n) in tpl.samples:
            bw = C + R @ b
            nw = R @ n
            rv = bw - C
            r = float(np.linalg.norm(rv))
            if r < 0.45 * tpl.rmax:
                continue
            tdir = sgn * np.array([-rv[1], rv[0]]) / r
            qd = float(tdir @ (-nw))
            if qd < 0.6:
                continue
            items.append((r * qd, bw, r))
        items.sort(key=lambda t: -t[0])
        chosen = []
        for it in items:
            if all(float(np.linalg.norm(it[1] - o[1])) > 15.0 for o in chosen):
                chosen.append(it)
            if len(chosen) >= nmax + 3:
                break
        out = []
        maxang = min(70.0, abs(math.degrees(dth)) + 10.0)
        aa = np.linspace(-(F + 1.0), F + 1.0, 5)
        bb = np.linspace(-(W + 1.0), W + 1.0, 9)
        nrej = 0
        for lever, bw, r in chosen:
            ds = (F + 7.0) / r
            ps = C + rot2(-sgn * ds) @ (bw - C)
            rs = ps - C
            ts = sgn * np.array([-rs[1], rs[0]]) / float(np.linalg.norm(rs))
            lt = np.array([-ts[1], ts[0]])
            foot = ps[None, None, :] + aa[:, None, None] * ts[None, None, :] + bb[None, :, None] * lt[None, None, :]
            if tpl.inside_world(foot.reshape(-1, 2), pose, dil=1.5).any():
                nrej += 1
                continue
            for ang in (0.5 * maxang, maxang):
                total = ang + math.degrees(ds)
                Rt = rot2(sgn * math.radians(total))
                pe = C + Rt @ rs
                te = Rt @ ts
                mid = C + rot2(0.5 * sgn * math.radians(total)) @ rs
                for arm in ("left", "right"):
                    base = BASES[arm]
                    ok = True
                    for pt in (ps, mid, pe):
                        d = float(np.linalg.norm(pt - base))
                        if d < 160.0 or d > 465.0:
                            ok = False
                        if arm == "left" and pt[0] > XLIM:
                            ok = False
                        if arm == "right" and pt[0] < -XLIM:
                            ok = False
                    blocked = any(b_[0] == arm and math.hypot(b_[2] - ps[0], b_[3] - ps[1]) < 30.0 for b_ in self.bad)
                    if not ok or blocked:
                        continue
                    tz = Z_TIP + 13.0
                    cfg = dict(arm=arm, tilt=0.0, a=DOWN.copy(), c=np.array([ts[0], ts[1], 0.0]), tz=tz,
                               ztr=tz + self.H + TRANSIT_CLEAR - Z_TIP, tcp0=ps, F=F, W=W)
                    out.append(dict(kind="turn", cfg=cfg, C=C.copy(), ang=sgn * total, pend=pe, te=te, D=0.0,
                                    pe=None,
                                    fast=False, scale=1.0, kc=0.0, ktot=0.0, u=ts, recs=None))
                    break
        if not out:
            print("  no turn candidates (%d edge points, %d blocked at the start)" % (len(chosen), nrej))
        return out[:8]

    def wm_check(self, plans):
        """Simulate the candidate pushes in the world model: refusals, a descent that would disturb the object,
        and the predicted outcome."""
        cands, nds = [], []
        hz = 2.0
        for pl in plans:
            cm, tg, nd = self.build_cmds(pl)
            cands.append(cm)
            nds.append(nd)
            t = 1.0
            prev = None
            for c in cm:
                if c[0] == "set_gripper":
                    t += 1.0
                elif c[0] == "turn":
                    t += abs(float(c[4])) / 90.0 + 0.2
                elif c[0] == "move":
                    q = np.asarray(c[2], dtype=float)
                    dist = float(np.linalg.norm(q - prev)) if prev is not None else 300.0
                    t += max(0.12, dist / (50.0 if c[5] else 220.0)) + 0.06
                    if prev is None or dist > 100.0:
                        t += 0.6
                    prev = q
            hz = max(hz, min(14.0, 1.3 * t + 1.0))
        try:
            ws = self.r.wm_stats()
            bud = ws.get("budget", {}) if isinstance(ws, dict) else {}
            used_wall = float(ws.get("wall_s", 0.0))
            used_sim = float(ws.get("sim_s", 0.0))
            if used_wall > 0.8 * float(bud.get("wall_s", 600.0)):
                self.wm_ok = False
                raise RuntimeError("world model computing budget nearly spent (%.0f s)" % used_wall)
            if used_sim + len(cands) * (hz + 0.6) > 0.97 * float(bud.get("sim_s", 3000.0)):
                raise RuntimeError("world model simulated-time budget nearly spent (%.0f s)" % used_sim)
        except RuntimeError:
            raise
        except Exception as e:
            print("wm_stats error", e)
        st = self.r.wm_reset(estimate=self.wm_estimate(self.pose), settle_s=0.1)
        if not st.get("physical", True):
            raise RuntimeError("model start state not physical: %s" % str(st.get("penetration_mm"))[:120])
        p0 = self.wm_pose(st.get("bodies", {}).get("w_obj"))
        if p0 is None:
            p0 = np.array(self.pose, dtype=float)
        res = self.r.wm_simulate(cands, horizon_s=hz, settle_s=0.3, record="each")
        self.wm_calls += 1
        out = []
        for pl, r, nd in zip(plans, res, nds):
            info = dict(ok=bool(r.get("ok", False)), refused=int(r.get("refused", 0) or 0), disturbed=False,
                        pred=None)
            fin = self.wm_pose(r.get("bodies", {}).get("w_obj"))
            info["pred"] = fin
            tr = r.get("trace")
            try:
                if tr is not None and len(tr) >= nd:
                    ent = tr[nd - 1]
                    if not self.trace_fmt_shown:
                        print("trace entry format:", str(ent)[:300])
                        self.trace_fmt_shown = True
                    b = None
                    if isinstance(ent, dict):
                        b = ent.get("w_obj")
                        if b is None and isinstance(ent.get("bodies"), dict):
                            b = ent["bodies"].get("w_obj")
                    pd = self.wm_pose(b)
                    has_rot = isinstance(b, dict) and b.get("rot") is not None
                    if pd is not None:
                        dd = math.hypot(pd[0] - p0[0], pd[1] - p0[1])
                        if dd > 1.0 or (has_rot and abs(wrap(pd[2] - p0[2])) > math.radians(0.6)):
                            info["disturbed"] = True
            except Exception as e:
                print("trace parse error", e)
            if r.get("ended") not in (None, "end"):
                info["ok"] = False
            # a curved (joint-space) move before the contact may sweep low over the object: not trusted
            try:
                rs = r.get("results") or []
                for k_, rr in enumerate(rs[:nd]):
                    if isinstance(rr, dict) and rr.get("curved", False):
                        info["curved"] = True
            except Exception:
                pass
            ws_ = float(r.get("wall_s", 0.0) or 0.0)
            if ws_ > 3.0:
                print("    slow candidate: %.1f s computing, %s tilt %.0f arm %s, %d commands, sim %.1f s, ended %s" % (
                    ws_, pl.get("kind"), pl["cfg"].get("tilt", 0.0), pl["cfg"]["arm"], len(cands[len(out)]),
                    float(r.get("sim_s", 0.0) or 0.0), r.get("ended")))
            out.append(info)
        return out

    def pick_goal(self, pose):
        best = None
        for g in self.goals:
            e = pose_err(self.tpl, pose, g["pose"])
            if best is None or e < best[0]:
                best = (e, g["pose"])
        return best[1]

    def observe(self, pred):
        pose, sc, kf = np.array(pred, dtype=float), 0.0, 0.0
        for attempt in range(3):
            v = self.look()
            pose, sc, kf = measure_object(v, self.tpl, self.H, pred)
            if sc < 0.6:
                p2, s2 = redetect_object(v, self.tpl, self.H, pred)
                if p2 is not None and s2 > sc:
                    pose, sc = p2, s2
            if sc >= 0.6 and kf >= 0.6:
                break
            print("  view poor (score %.2f, known %.2f): moving arms away" % (sc, kf))
            moved = False
            for arm in ("left", "right"):
                if self.mode[arm] == "free":
                    if attempt == 0 and self.low[arm]:
                        self.lift(arm)
                    else:
                        self.move_away(arm)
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
                still = (math.hypot(p2[0] - pose[0], p2[1] - pose[1]) < 0.6
                         and abs(wrap(p2[2] - pose[2])) < math.radians(0.5))
                pose, sc = p2, s2
                if still:
                    break
        pose = np.array(pose, dtype=float) + self.hb
        pose[2] = wrap(pose[2])
        return pose, sc

    # ---- planning
    def time_est(self, cfg, D, cur):
        arm = cfg["arm"]
        other = "right" if arm == "left" else "left"
        t = 0.0
        if self.mode[other] == "free":
            t += 1.5
        if self.mode[arm] == "home":
            t += 1.5
            start = np.array(PARKS[arm][0][:2])
        else:
            start = cur[arm]
        if not self.closed[arm]:
            t += 0.9
        dist = float(np.linalg.norm(cfg["tcp0"] - start))
        if self.low[arm] and dist < 120.0:
            t += dist / 250.0 + 0.1
        else:
            t += dist / 220.0 + 0.6
        try:
            if self.mode[arm] != "home":
                a_cur = np.asarray(self.r.state(arm)["approach_dir"], dtype=float)
                if float(np.dot(unit(a_cur), unit(cfg["a"]))) < math.cos(math.radians(15.0)):
                    t += 3.0
        except Exception:
            pass
        t += D / 50.0 * (1.6 if self.heavy else 1.0)
        return t

    def plan(self, pose, goal, nmax=6, wide=False):
        allc = []
        dangs = (0.0, -20.0, 20.0, -40.0, 40.0, -60.0, 60.0) if wide else (0.0, -25.0, 25.0)
        tpl = self.tpl
        E0 = pose_err(tpl, pose, goal)
        R = rot2(pose[2])
        c = np.array([pose[0], pose[1]])
        gvec = np.array([goal[0] - pose[0], goal[1] - pose[1]])
        gd = float(np.linalg.norm(gvec))
        rot_mm = tpl.rho * abs(wrap(goal[2] - pose[2]))
        travel = GAP + min(110.0, 1.4 * E0 + 15.0)
        wt = 0.03 * E0 + 0.15
        F, W = finger_geom(self.H)
        cur = {}
        for arm in ("left", "right"):
            try:
                cur[arm] = self.tcp(arm)[0][:2]
            except Exception:
                cur[arm] = np.array(PARKS[arm][0][:2])
        for (b, n) in tpl.samples:
            bw = c + R @ b
            un = -(R @ n)
            for dang in dangs:
                u = rot2(math.radians(dang)) @ un if dang != 0.0 else un
                if rot_mm < 0.3 * E0 and gd > 1e-6 and float(u @ gvec) / gd < 0.2:
                    continue
                P0 = bw - GAP * u
                opts = []
                for arm in ("left", "right"):
                    cfg = config_for(arm, P0, u, travel, self.H, self.bad)
                    if cfg is None:
                        continue
                    if not clear_start(tpl, pose, P0, u, cfg["span"], F, CLEAR_MARGIN):
                        continue
                    opts.append(cfg)
                if not opts:
                    continue
                kc, recs = simulate(tpl, pose, P0, u, (-W, W), travel)
                if kc is None or not recs:
                    continue
                arr = np.array(recs)
                dx = arr[:, 1] - goal[0]
                dy = arr[:, 2] - goal[1]
                da = (arr[:, 3] - goal[2] + math.pi) % (2.0 * math.pi) - math.pi
                errs = np.sqrt(dx * dx + dy * dy + (tpl.rho * da) ** 2)
                keff = arr[:, 0] - kc
                j = int(np.argmin(errs + 0.01 * keff))
                if keff[j] < 0.4:
                    continue
                pe = float(errs[j])
                if pe > 0.97 * E0 - 0.05:
                    continue
                for cfg in opts:
                    tt = self.time_est(cfg, float(arr[j, 0]), cur)
                    sc = pe + wt * tt
                    allc.append(dict(score=sc, cfg=cfg, P0=P0, u=u, kc=kc, ktot=float(arr[j, 0]),
                                     pe=pe, recs=arr, E0=E0))
        allc.sort(key=lambda d: d["score"])
        out = []
        for d in allc:
            dup = False
            for o in out:
                if (o["cfg"]["arm"] == d["cfg"]["arm"] and float(np.linalg.norm(o["P0"] - d["P0"])) < 8.0
                        and float(o["u"] @ d["u"]) > 0.985):
                    dup = True
                    break
            if not dup:
                out.append(d)
            if len(out) >= nmax:
                break
        return out

    # ---- execution
    def chunk_push(self, arm, tcp0, u, pos, D, tz, a, c):
        n = 0
        while pos < D - 0.3 and n < 80:
            n += 1
            if self.tleft() < self.reserve() + 1.0:
                break
            nxt = min(D, pos + 4.0)
            q = tcp0 + nxt * u
            r = self.mv(arm, (q[0], q[1], tz), a, c)
            pos = nxt
            if "short" in str(r.get("why", "")):
                print("  push held up")
                break

    def execute(self, plan, D, fast=False):
        cfg = plan["cfg"]
        arm = cfg["arm"]
        u = np.asarray(plan["u"], dtype=float)
        a, c, tz, ztr = cfg["a"], cfg["c"], cfg["tz"], cfg["ztr"]
        tcp0 = cfg["tcp0"]
        if not self.activate(arm):
            self.bad.append((arm, cfg["tilt"], tcp0[0], tcp0[1]))
            return False
        p, st = self.tcp(arm)
        F, W = finger_geom(self.H)
        direct = False
        if self.low[arm] and self.mode[arm] == "free" and abs(p[2] - tz) < 4.0:
            if path_clear(self.tpl, self.pose, p[:2], tcp0, max(F, W) + 5.0):
                r = self.mv(arm, (tcp0[0], tcp0[1], tz), a, c)
                direct = bool(r.get("done", False))
                if not direct:
                    print("  low move failed:", r.get("why", ""))
        if not direct:
            if p[2] < ztr - 3.0:
                self.mv(arm, (p[0], p[1], ztr), st["approach_dir"], st["closing_dir"])
            self.low[arm] = False
            r = self.mv(arm, (tcp0[0], tcp0[1], ztr), a, c)
            if not r.get("moved", False):
                print("  transit refused:", r.get("why", ""))
                self.bad.append((arm, cfg["tilt"], tcp0[0], tcp0[1]))
                return False
            self.mode[arm] = "free"
            r = self.mv(arm, (tcp0[0], tcp0[1], tz), a, c)
            if not r.get("moved", False) or not r.get("done", False):
                print("  descent failed:", r.get("why", ""))
                self.bad.append((arm, cfg["tilt"], tcp0[0], tcp0[1]))
                p, st = self.tcp(arm)
                self.mv(arm, (p[0], p[1], ztr), a, c)
                return False
        self.mode[arm] = "free"
        self.low[arm] = cfg["tilt"] == 0.0
        end = tcp0 + D * u
        if fast and not self.heavy:
            r = self.mv(arm, (end[0], end[1], tz), a, c, False)
            if not r.get("moved", False):
                print("  push refused:", r.get("why", ""))
                self.bad.append((arm, cfg["tilt"], tcp0[0], tcp0[1]))
                self.lift(arm)
                return False
        elif not self.heavy:
            r = self.mv(arm, (end[0], end[1], tz), a, c, True)
            if not r.get("moved", False):
                print("  push refused:", r.get("why", ""))
                self.bad.append((arm, cfg["tilt"], tcp0[0], tcp0[1]))
                self.lift(arm)
                return False
            p, st = self.tcp(arm)
            prog = float((p[:2] - tcp0) @ u)
            if prog < D - 1.5 and "contact" in str(r.get("why", "")):
                print("  stopped on contact at %.1f of %.1f mm: pushing in steps" % (prog, D))
                self.heavy = True
                self.chunk_push(arm, tcp0, u, max(0.0, prog), D, tz, a, c)
        else:
            pre = max(0.0, plan["kc"] - 3.0)
            if pre > 0.5:
                q = tcp0 + pre * u
                self.mv(arm, (q[0], q[1], tz), a, c)
            self.chunk_push(arm, tcp0, u, pre, D, tz, a, c)
        p, st = self.tcp(arm)
        bk = p[:2] - 4.0 * u
        self.mv(arm, (bk[0], bk[1], tz), a, c)
        if not self.low[arm]:
            self.mv(arm, (bk[0], bk[1], ztr), a, c)
        return True

    # ---- main loop
    def loop(self):
        fails = 0
        stall = 0
        self.noimp = 0
        self.wide = False
        for it in range(80):
            tl = self.tleft()
            if tl < self.reserve() + 5.0:
                print("time is short: stopping")
                break
            goal = self.pick_goal(self.pose)
            cov = coverage(self.tpl, self.pose, goal)
            E0 = pose_err(self.tpl, self.pose, goal)
            J0 = cost_to_go(self.tpl, self.pose, goal)
            target = 0.972 if tl > 30.0 else 0.962
            print("t=%.1f pose (%.1f, %.1f, %.1f) err %.2f mm cov %.3f" % (
                100.0 - tl, self.pose[0], self.pose[1], math.degrees(self.pose[2]), E0, cov))
            if cov >= target:
                if self.nverify >= 2 or tl < self.reserve() + 9.0:
                    break
                self.nverify += 1
                pw = None
                try:
                    pw = self.wrist_measure()
                except Exception as e:
                    print("wrist check error", repr(e))
                if pw is None:
                    break
                gw = self.pick_goal(pw)
                covw = coverage(self.tpl, pw, gw)
                d = np.array([pw[0] - self.pose[0], pw[1] - self.pose[1], wrap(pw[2] - self.pose[2])])
                if math.hypot(d[0], d[1]) > 6.0 or abs(d[2]) > math.radians(5.0):
                    # the object moved since the last look (or the view is wrong): no head correction from this
                    print("wrist check: object at (%.1f, %.1f, %.1f), %.1f mm / %.1f deg from the last estimate: "
                          "taken as a new pose, head correction kept" % (pw[0], pw[1], math.degrees(pw[2]),
                                                                         math.hypot(d[0], d[1]), math.degrees(d[2])))
                    self.pose = pw
                    continue
                self.hb = self.hb + d
                print("wrist check: pose (%.1f, %.1f, %.1f) cov %.3f; head correction now (%.2f, %.2f, %.2f deg)" % (
                    pw[0], pw[1], math.degrees(pw[2]), covw, self.hb[0], self.hb[1], math.degrees(self.hb[2])))
                self.pose = pw
                if covw >= target - 0.006:
                    break
                continue
            use_wm = (self.wm_ok and (E0 >= WM_MIN_ERR or self.wide) and not self.skip_wm_once
                      and self.wm_budget_ok(E0))
            self.skip_wm_once = False
            nplan = (8 if self.wide else 6) if use_wm else 3
            plans = self.plan(self.pose, goal, nmax=nplan, wide=self.wide)
            if not plans:
                print("no useful push found")
                break
            f = 0.9 if E0 < 15.0 else 1.0
            fast = False
            gentle = E0 < GENTLE_ERR
            cands = []
            for k, pl in enumerate(plans):
                keff = max(0.6, (pl["ktot"] - pl["kc"]) * f / self.gslide)
                scales = (1.0, 0.6, 1.35) if (use_wm and k < 2) else (1.0,)
                for s in scales:
                    q = dict(pl)
                    D = pl["kc"] + keff * s
                    q["D"] = min(D, pl["ktot"] * max(1.0, s) + 6.0)
                    q["fast"] = fast
                    q["gentle"] = gentle
                    q["scale"] = s
                    q["kind"] = "push"
                    cands.append(q)
            if use_wm:
                # tilted fingers are slow to simulate (close to the table): few of them per decision
                kept, ntilt = [], 0
                for q in cands:
                    if q["cfg"].get("tilt", 0.0) != 0.0:
                        ntilt += 1
                        if ntilt > 2:
                            continue
                    kept.append(q)
                cands = kept
                try:
                    tc = self.turn_candidates(self.pose, goal, nmax=2)[:3]
                    if tc:
                        print("  + %d turn candidates" % len(tc))
                    cands.extend(tc)
                except Exception as e:
                    print("turn candidates error", repr(e))
            chosen = cands[0]
            wmpred = None
            if use_wm:
                try:
                    infos = self.wm_check(cands)
                    best = None
                    for q, inf in zip(cands, infos):
                        if q["kind"] == "turn":
                            pr_ = inf["pred"]
                            print("    turn %+.0f from (%.0f, %.0f): refused %d ok %s disturbed %s pred %s" % (
                                q["ang"], q["cfg"]["tcp0"][0], q["cfg"]["tcp0"][1], inf["refused"], inf["ok"],
                                inf["disturbed"], "-" if pr_ is None else "(%.1f, %.1f, %.1f) err %.1f" % (
                                    pr_[0], pr_[1], math.degrees(pr_[2]),
                                    pose_err(self.tpl, pr_, self.pick_goal(pr_)))))
                        if inf["refused"] > 0:
                            self.bad.append((q["cfg"]["arm"], q["cfg"]["tilt"], q["cfg"]["tcp0"][0],
                                             q["cfg"]["tcp0"][1]))
                            continue
                        if not inf["ok"]:
                            continue
                        if inf["disturbed"] or inf["pred"] is None:
                            continue
                        pr = inf["pred"]
                        g2 = self.pick_goal(pr)
                        e_wm = cost_to_go(self.tpl, pr, g2) if J0 > 12.0 else pose_err(self.tpl, pr, g2)
                        sc = e_wm + (0.03 * E0 + 0.15) * self.time_est(q["cfg"], q["D"], self.cur_xy())
                        if best is None or sc < best[0]:
                            best = (sc, q, pr, e_wm)
                    if best is None:
                        print("  model rejected all %d candidates" % len(cands))
                        for q in cands:
                            self.bad.append((q["cfg"]["arm"], q["cfg"].get("tilt", 0.0), q["cfg"]["tcp0"][0],
                                             q["cfg"]["tcp0"][1]))
                        self.nrej += 1
                        if self.nrej < 2:
                            continue
                        raise RuntimeError("model rejected every candidate twice: acting on the analytic plan")
                    self.nrej = 0
                    sc, chosen, wmpred, e_wm = best
                    print("  model: best of %d candidates (%s) predicts err %.2f (analytic %s, scale %.2f)" % (
                        len(cands), chosen["kind"], e_wm,
                        "%.2f" % chosen["pe"] if chosen.get("pe") is not None else "-", chosen["scale"]))
                    if e_wm > (J0 if J0 > 12.0 else E0) - 0.15:
                        if not self.wide:
                            print("  model predicts no improvement: widening the search")
                            self.wide = True
                            continue
                        print("  model predicts no improvement (wide search): acting anyway")
                        self.noimp += 1
                        self.wide = False
                    else:
                        self.noimp = 0
                        self.wide = False
                    try:
                        self.r.wm_note({"decision": {"candidates": len(cands), "chosen": cands.index(chosen),
                                                     "nominal": 0, "predicted_err": round(e_wm, 2)}})
                    except Exception:
                        pass
                except Exception as e:
                    print("world model check failed:", repr(e))
                    if "rejected every candidate" in str(e):
                        self.nrej = 0
                        self.skip_wm_once = True
                        continue
                    else:
                        self.wm_fail += 1
                        if self.wm_fail >= 2:
                            self.wm_ok = False
                    chosen = cands[0]
            plan = chosen
            D = plan["D"]
            if plan["kind"] == "turn":
                pred = np.array(wmpred if wmpred is not None else self.pose, dtype=float)
                print("  turn %s by %.0f deg about (%.1f, %.1f) from (%.1f, %.1f)" % (
                    plan["cfg"]["arm"], plan["ang"], plan["C"][0], plan["C"][1], plan["cfg"]["tcp0"][0],
                    plan["cfg"]["tcp0"][1]))
            else:
                recs = plan["recs"]
                j = int(np.clip(np.searchsorted(recs[:, 0], D), 0, len(recs) - 1))
                pred = recs[j, 1:4].copy()
                print("  push %s tilt %.0f u=(%.2f, %.2f) D=%.1f contact at %.1f predicted err %.2f extra %.1f%s" % (
                    plan["cfg"]["arm"], plan["cfg"]["tilt"], plan["u"][0], plan["u"][1], D, plan["kc"], plan["pe"],
                    self.extra, " FAST" if plan["fast"] else ""))
            old = self.pose.copy()
            t_push0 = float(self.r.time_s())
            cmds, tags, nd = self.build_cmds(plan, real=True)
            ok = self.execute_cmds(plan, cmds, tags)
            t_push1 = float(self.r.time_s())
            if not ok:
                fails += 1
                if fails > 6:
                    break
                pose, sc = self.observe(self.pose)
                if sc >= 0.6:
                    self.pose = pose
                continue
            pose, sc = self.observe(pred)
            if sc < 0.5:
                print("  object not found after push; using prediction")
                self.pose = pred
                continue
            if wmpred is not None:
                print("  prediction: analytic (%.1f, %.1f, %.1f) model (%.1f, %.1f, %.1f) observed (%.1f, %.1f, %.1f)" % (
                    pred[0], pred[1], math.degrees(pred[2]), wmpred[0], wmpred[1], math.degrees(wmpred[2]),
                    pose[0], pose[1], math.degrees(pose[2])))
                perr = pose_err(self.tpl, wmpred, pose)
                pmov = pose_err(self.tpl, old, pose)
                self.npush += 1
                if pmov > 3.0 and (self.npush <= 2 or perr > 0.35 * pmov + 2.0) and self.nfit < 2:
                    try:
                        self.fit_mu(old, pose, t_push0, t_push1)
                    except Exception as e:
                        print("  friction fit failed:", repr(e))
            dpp = pred[:2] - old[:2]
            dpa = pose[:2] - old[:2]
            nn = float(dpp @ dpp)
            moved = math.hypot(dpa[0], dpa[1]) + self.tpl.rho * abs(wrap(pose[2] - old[2]))
            exp = math.hypot(dpp[0], dpp[1]) + self.tpl.rho * abs(wrap(pred[2] - old[2]))
            if plan["kind"] == "turn":
                print("  turned: moved %.1f (model expected %.1f)" % (moved, exp))
                self.pose = pose
                continue
            # contact offset: how far the contacted point really moved along the push, against the prediction
            try:
                u_ = np.asarray(plan["u"], dtype=float)
                bw = np.asarray(plan["P0"], dtype=float) + GAP * u_
                ref = wmpred if wmpred is not None else pred

                def along(pn):
                    rel = bw - old[:2]
                    q_ = rot2(wrap(pn[2] - old[2])) @ rel + np.asarray(pn[:2], dtype=float)
                    return float((q_ - bw) @ u_)

                d_obs = along(pose)
                d_pred = along(ref)
                res_ = d_obs - d_pred
                if E0 < 45.0 and abs(res_) < 15.0:
                    w_ = 0.5 if abs(d_pred) < 12.0 else 0.25
                    self.extra = float(np.clip(self.extra - w_ * res_, -6.0, 8.0))
                print("  contact point moved %.1f along the push (predicted %.1f): contact offset now %.1f" % (
                    d_obs, d_pred, self.extra))
            except Exception as e:
                print("  offset update error", repr(e))
            if nn > 16.0 and not plan["fast"] and wmpred is None:
                ratio = float(dpa @ dpp) / nn
                self.gslide = float(np.clip(0.6 * self.gslide + 0.4 * ratio, 0.7, 2.5))
            print("  moved %.1f (expected %.1f), slide gain %.2f" % (moved, exp, self.gslide))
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
        pose = np.array(pose, dtype=float) + self.hb
        pose[2] = wrap(pose[2])
        self.pose = pose
        cov = coverage(self.tpl, pose, self.pick_goal(pose))
        print("verify: pose (%.1f, %.1f, %.1f) cov %.3f" % (pose[0], pose[1], math.degrees(pose[2]), cov))
        self.overlay(v, "final")
        return cov


def run(robot, task):
    rn = Runner(robot)
    ok = False
    try:
        ok = rn.perceive()
    except Exception as e:
        print("perception error", repr(e))
    if ok:
        for rnd in range(3):
            try:
                rn.loop()
            except Exception as e:
                print("loop error", repr(e))
            try:
                rn.finish_all()
            except Exception as e:
                print("finish error", repr(e))
            if rnd == 2 or rn.tleft() < 15.0:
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
