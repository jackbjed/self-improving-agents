import math
import numpy as np
import cv2

# ---------------------------------------------------------------- constants
G = 1.0                 # grid resolution, mm per cell
PUSH_TIP_Z = 4.0        # lowest point of the fingers above the table while pushing
GAP = 15.0              # free travel before contact
CLEAR_MARGIN = 6.0      # extra clearance when lowering next to the object
MU_C = 0.5              # finger friction
TRANSIT_CLEAR = 45.0    # lowest point of the gripper above the object's top in transit
POLE = (-28.0, 28.0, -493.0, -452.0)     # head camera pole (x0, x1, y0, y1), tall
PLATE = (-152.0, 152.0, -518.0, -423.0)  # head camera foot plate, 13 mm high
XLIM = 110.0            # left arm works at x <= XLIM, right arm at x >= -XLIM
BASES = {"left": np.array([-300.0, -450.0]), "right": np.array([300.0, -450.0])}
PARKS = {"left": [(-380.0, -320.0, 260.0), (-300.0, -260.0, 230.0)],
         "right": [(380.0, -320.0, 260.0), (300.0, -260.0, 230.0)]}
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
        return 455.0 + (650.0 - 455.0) * eff / 45.0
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
    # robot occlusion near the footprint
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


def mark_robot_occlusion(tpl, goal):
    win = goal["win"]
    fp = tpl.warp(goal["pose"], win) > 0.3
    fp = cv2.dilate(fp.astype(np.uint8), disk(10)) > 0
    occ = goal["robo"] & fp
    n = int(occ.sum())
    if n == 0:
        return 0, None
    pts3 = grid_pts(win, 0.0).reshape(win[3], win[2], 3)
    return n, float(pts3[occ][:, 0].mean())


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


# ---------------------------------------------------------------- pusher (finger) model
def synthetic_cloud():
    """Fallback finger model: fins that taper towards the tip (as seen in round 0)."""
    pts = []
    for s in np.arange(-55.0, 13.01, 2.0):
        h = 13.0 - s
        hw = min(30.0, 3.0 + 27.0 * h / 86.0)
        t = min(35.0, 4.0 + 31.0 * h / 86.0)
        for ww in np.linspace(-hw, hw, 7):
            for cc in np.linspace(-t, t, 7):
                pts.append((s, cc, ww))
    return np.array(pts, dtype=float)


def gripper_frame(st):
    a = unit(np.asarray(st["approach_dir"], dtype=float))
    c = np.asarray(st["closing_dir"], dtype=float)
    c = unit(c - float(c @ a) * a)
    return a, c, np.cross(a, c)


def finger_cloud_from_view(view, st):
    """Points of the fingers (gripper frame s along approach, cc along closing, ww across) as if closed."""
    tcp = np.asarray(st["tcp_mm"], dtype=float)
    a, c, w = gripper_frame(st)
    op = float(st.get("opening_mm", 88.0))
    P = view.P.reshape(-1, 3)
    ok = np.isfinite(P[:, 0]) & np.isfinite(P[:, 2])
    d = P[ok] - tcp[None, :]
    s = d @ a
    cc = d @ c
    ww = d @ w
    half = 0.5 * op
    sel = (s > -55.0) & (s < 18.0) & (np.abs(ww) < 40.0) & (np.abs(cc) > half - 5.0) & (np.abs(cc) < half + 40.0)
    if int(sel.sum()) < 60:
        return None
    ccs = cc[sel]
    ccc = ccs - np.sign(ccs) * (half - 0.4)
    return np.stack([s[sel], ccc, ww[sel]], 1)


class Pusher:
    def __init__(self, cloud, source):
        cloud = np.asarray(cloud, dtype=float)
        if len(cloud) > 2500:
            idx = np.linspace(0, len(cloud) - 1, 2500).astype(int)
            cloud = cloud[idx]
        self.cloud = cloud
        self.source = source

    def offsets(self, a, c):
        a = unit(a)
        c = np.asarray(c, dtype=float)
        c = unit(c - float(c @ a) * a)
        w = np.cross(a, c)
        C = self.cloud
        return C[:, 0:1] * a[None, :] + C[:, 1:2] * c[None, :] + C[:, 2:3] * w[None, :]

    def geometry(self, a, c_list, u, lat, H):
        """TCP height, front offset F along u, lateral centre/span of the front, contact and clearance points."""
        O = np.vstack([self.offsets(a, c) for c in c_list])
        zmin = float(np.percentile(O[:, 2], 0.3))
        tz = PUSH_TIP_Z - zmin
        zw = tz + O[:, 2]
        top = max(PUSH_TIP_Z + 3.0, H - 1.0)
        band = zw <= top
        if int(band.sum()) < 8:
            band = zw <= float(np.percentile(zw, 5))
        B = O[band][:, :2]
        du = B @ u
        dl = B @ lat
        F = float(np.percentile(du, 99.5))
        front = du >= F - 3.0
        lc = float(np.median(dl[front]))
        span = (float(dl[front].min()) - lc, float(dl[front].max()) - lc)
        kb = zw <= H + 3.0
        K = O[kb][:, :2]
        if len(K) > 400:
            K = K[np.linspace(0, len(K) - 1, 400).astype(int)]
        return tz, F, lc, span, K


def calibrate_pusher(view, states):
    clouds = []
    for arm, st in states.items():
        try:
            cl = finger_cloud_from_view(view, st)
            print("finger calibration %s: %d points" % (arm, 0 if cl is None else len(cl)))
            if cl is not None:
                clouds.append(cl)
        except Exception as e:
            print("finger calibration error", arm, repr(e))
    if clouds:
        cloud = np.vstack(clouds)
        try:
            # profile summary (for the log)
            for h0 in (0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0):
                m = np.abs((13.0 - cloud[:, 0]) - h0) < 2.5
                if m.sum() >= 3:
                    print("  h=%4.1f above tip: n=%4d  ww [%6.1f, %6.1f]  cc [%6.1f, %6.1f]" % (
                        h0, int(m.sum()), cloud[m, 2].min(), cloud[m, 2].max(), cloud[m, 1].min(), cloud[m, 1].max()))
            p = Pusher(cloud, "camera")
            ok = True
            for ang in (0.0, 90.0):
                u = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
                lat = np.array([-u[1], u[0]])
                tz, F, lc, span, K = p.geometry(DOWN, [np.array([lat[0], lat[1], 0.0])], u, lat, 25.0)
                print("  check u=%.0f deg: tz %.1f F %.1f lc %.1f span (%.1f, %.1f)" % (ang, tz, F, lc, span[0], span[1]))
                if not (8.0 <= tz <= 24.0 and 0.5 <= F <= 34.0 and abs(lc) < 20.0):
                    ok = False
            smax = float(np.percentile(cloud[:, 0], 99.7))
            print("  tip s=%.1f" % smax)
            if ok and 7.0 <= smax <= 19.0:
                return p
            print("finger calibration implausible: using the default finger model")
        except Exception as e:
            print("finger calibration check error", repr(e))
    return Pusher(synthetic_cloud(), "default")


def in_box(pts, box, m):
    return ((pts[:, 0] > box[0] - m) & (pts[:, 0] < box[1] + m)
            & (pts[:, 1] > box[2] - m) & (pts[:, 1] < box[3] + m))


def hits_stand(tcp_xy, a, c, K):
    """Would the gripper (body or low finger parts) touch the head camera's stand?"""
    a = unit(a)
    c = np.asarray(c, dtype=float)
    c = unit(c - float(c @ a) * a)
    w = np.cross(a, c)
    ctr = np.array([tcp_xy[0], tcp_xy[1], 0.0]) - 110.0 * a
    pts = []
    for i in np.linspace(-90.0, 90.0, 9):
        for j in (-32.0, 0.0, 32.0):
            for k in (-30.0, 0.0, 30.0):
                pts.append((ctr + i * c + j * w + k * a)[:2])
    pts = np.array(pts)
    if in_box(pts, POLE, 18.0).any():
        return True
    low = np.asarray(tcp_xy)[None, :] + K
    if in_box(low, PLATE, 10.0).any():
        return True
    return False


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


def config_for(arm, P0, u, D, Hobj, bad, pusher):
    """Gripper orientation and TCP for pushing with face centre P0 along u (None if unreachable)."""
    base = BASES[arm]
    lat = np.array([-u[1], u[0]])
    u3 = np.array([u[0], u[1], 0.0])
    lat3 = np.array([lat[0], lat[1], 0.0])
    extra = Hobj + TRANSIT_CLEAR - PUSH_TIP_Z
    for tilt in (0.0, 20.0, 35.0):
        along = 1.0
        if tilt == 0.0:
            a = DOWN.copy()
            c = lat3.copy()
        else:
            mid = P0 + 0.5 * D * u
            rd = unit(mid - base)
            s = lat if float(lat @ rd) >= 0 else -lat
            along = float(s @ rd)
            if along < 0.45:
                break
            tr = math.radians(tilt)
            sn, cs = math.sin(tr), math.cos(tr)
            a = np.array([s[0] * sn, s[1] * sn, -cs])
            c = unit(np.cross(a, u3))
        try:
            tz, F, lc, span, K = pusher.geometry(a, [c, -c], u, lat, Hobj)
        except Exception as e:
            print("pusher geometry error", repr(e))
            continue
        tcp0 = P0 - F * u - lc * lat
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
        if hits_stand(tcp0, a, c, K) or hits_stand(tcp1, a, c, K):
            continue
        blocked = False
        for b in bad:
            if b[0] == arm and b[1] == tilt and math.hypot(b[2] - tcp0[0], b[3] - tcp0[1]) < 40.0:
                blocked = True
                break
        if blocked:
            continue
        return dict(arm=arm, tilt=tilt, a=a, c=c, tz=tz, ztr=tz + extra, span=span, tcp0=tcp0,
                    F=F, lc=lc, K=K, lat=lat)
    return None


def clear_start(tpl, pose, tcp0, K, margin):
    pts = np.asarray(tcp0)[None, :] + K
    return not tpl.inside_world(pts, pose, dil=margin).any()


# ---------------------------------------------------------------- controller
class Runner:
    def __init__(self, robot):
        self.r = robot
        self.mode = {"left": "home", "right": "home"}   # home | parked | free
        self.closed = {"left": False, "right": False}
        self.heavy = False
        self.gslide = 1.0
        self.bad = []
        self.tpl = None
        self.H = None
        self.goals = []
        self.pose = None
        self.nshow = 0
        self.pusher = Pusher(synthetic_cloud(), "default")
        self.b_fast = 0.5           # object moves this much further than the commanded push-through (5 cm/s push)
        self.b_slow = 0.0           # the same for gentle (micro-step) pushes; negative after misses
        self.nfine = 0              # pushes made near the goal (coverage >= 0.85)
        self.ban = []               # (P0 x, P0 y, ux, uy, pose x, pose y) pushes that missed twice
        self.miss = None            # the last push that missed

    # ---- basics
    def tleft(self):
        try:
            return 100.0 - float(self.r.time_s())
        except Exception:
            return 0.0

    def reserve(self):
        t = 1.5
        for arm in ("left", "right"):
            if self.mode[arm] == "free":
                t += 5.5
            elif self.mode[arm] == "parked":
                t += 3.5
            elif self.closed[arm]:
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

    def show_fingers(self, view, states):
        try:
            img = view.rgb.copy()
            for arm, st in states.items():
                tcp = np.asarray(st["tcp_mm"], dtype=float)
                a, c, w = gripper_frame(st)
                op = float(st.get("opening_mm", 88.0))
                C = self.pusher.cloud
                # draw the model as it would be with the gripper open, where it was measured
                cc = C[:, 1] + np.sign(C[:, 1]) * (0.5 * op - 0.4)
                pts = tcp[None, :] + C[:, 0:1] * a[None, :] + cc[:, None] * c[None, :] + C[:, 2:3] * w[None, :]
                uv, dep = view.f.project(pts)
                uv = np.asarray(uv, dtype=float).reshape(-1, 2)
                for (uu, vv) in uv[::3]:
                    if np.isfinite(uu) and np.isfinite(vv) and 0 <= uu < img.shape[1] and 0 <= vv < img.shape[0]:
                        img[int(vv), int(uu)] = (255, 0, 0)
            self.show("finger model", img)
        except Exception as e:
            print("show fingers failed", repr(e))

    # ---- arm management
    def move_away(self, arm, idx=0):
        if self.mode[arm] == "free":
            p, st = self.tcp(arm)
            zs = self.H + TRANSIT_CLEAR + 13.0 if self.H is not None else 150.0
            if p[2] < zs - 6.0:
                self.mv(arm, (p[0], p[1], zs), st["approach_dir"], st["closing_dir"])
        for q in PARKS[arm][idx:]:
            for c in ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0)):
                r = self.mv(arm, q, DOWN, c)
                if r.get("moved", False):
                    self.mode[arm] = "parked"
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
                    self.r.home(arm)
                except Exception as e:
                    print("home error", e)
                self.mode[arm] = "home"

    # ---- perception
    def perceive(self):
        det = None
        goals = []
        for attempt in range(3):
            v = self.look()
            if attempt == 0:
                try:
                    states = {}
                    for arm in ("left", "right"):
                        states[arm] = self.r.state(arm)
                    self.pusher = calibrate_pusher(v, states)
                    print("pusher model:", self.pusher.source, len(self.pusher.cloud), "points")
                    self.show_fingers(v, states)
                except Exception as e:
                    print("pusher calibration failed", repr(e))
            det = detect_object(v)
            if det is None:
                if attempt == 0:
                    self.move_away("left")
                    self.move_away("right")
                    continue
                return False
            tpl, Hobj, nocc, occx = det
            if nocc > 15 and attempt < 2:
                arm = "left" if occx < 0 else "right"
                if self.mode[arm] == "home" and self.move_away(arm):
                    continue
            cands = mark_candidates(self.r, v)
            print("mark candidates:", len(cands))
            goals = register_mark(v, tpl, Hobj, cands)
            if goals:
                n, mx = mark_robot_occlusion(tpl, goals[0])
                if n > 15 and attempt < 2:
                    arm = "left" if mx < 0 else "right"
                    if self.mode[arm] == "home" and self.move_away(arm):
                        continue
            break
        if det is None or not goals:
            print("perception failed: object", det is not None, "goals", len(goals))
            return False
        tpl, Hobj, nocc, occx = det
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
        self.overlay(v, "initial detection")
        return True

    def pick_goal(self, pose):
        best = None
        for g in self.goals:
            e = pose_err(self.tpl, pose, g["pose"])
            if best is None or e < best[0]:
                best = (e, g["pose"])
        return best[1]

    def observe(self, pred, kmin=0.6):
        pose, sc, kf = np.array(pred, dtype=float), 0.0, 0.0
        for attempt in range(3):
            v = self.look()
            pose, sc, kf = measure_object(v, self.tpl, self.H, pred)
            if sc < 0.6:
                p2, s2 = redetect_object(v, self.tpl, self.H, pred)
                if p2 is not None and s2 > sc:
                    pose, sc = p2, s2
            if sc >= 0.6 and kf >= kmin:
                break
            print("  view poor (score %.2f, known %.2f): moving arms away" % (sc, kf))
            moved = False
            for arm in ("left", "right"):
                if self.mode[arm] == "free":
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
                still = (math.hypot(p2[0] - pose[0], p2[1] - pose[1]) < 0.8
                         and abs(wrap(p2[2] - pose[2])) < math.radians(0.6))
                pose, sc = p2, s2
                if still:
                    break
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
        t += float(np.linalg.norm(cfg["tcp0"] - start)) / 220.0 + 0.5
        t += D / 50.0 * (1.6 if self.heavy else 1.0)
        return t

    def banned(self, P0, u, pose):
        for b in self.ban:
            if math.hypot(b[4] - pose[0], b[5] - pose[1]) > 6.0:
                continue
            if math.hypot(b[0] - P0[0], b[1] - P0[1]) < 10.0 and b[2] * u[0] + b[3] * u[1] > 0.95:
                return True
        return False

    def plan(self, pose, goal):
        tpl = self.tpl
        E0 = pose_err(tpl, pose, goal)
        R = rot2(pose[2])
        c = np.array([pose[0], pose[1]])
        gvec = np.array([goal[0] - pose[0], goal[1] - pose[1]])
        gd = float(np.linalg.norm(gvec))
        rot_mm = tpl.rho * abs(wrap(goal[2] - pose[2]))
        travel = GAP + min(110.0, 1.4 * E0 + 15.0)
        wt = 0.03 * E0 + 0.15
        cur = {}
        for arm in ("left", "right"):
            try:
                cur[arm] = self.tcp(arm)[0][:2]
            except Exception:
                cur[arm] = np.array(PARKS[arm][0][:2])
        best = None
        for (b, n) in tpl.samples:
            bw = c + R @ b
            u = -(R @ n)
            if rot_mm < 0.3 * E0 and gd > 1e-6 and float(u @ gvec) / gd < 0.2:
                continue
            P0 = bw - GAP * u
            if self.banned(P0, u, pose):
                continue
            opts = []
            for arm in ("left", "right"):
                cfg = config_for(arm, P0, u, travel, self.H, self.bad, self.pusher)
                if cfg is None:
                    continue
                if not clear_start(tpl, pose, cfg["tcp0"], cfg["K"], CLEAR_MARGIN):
                    continue
                opts.append(cfg)
            if not opts:
                continue
            sp = opts[0]["span"]
            kc, recs = simulate(tpl, pose, P0, u, (min(sp[0], -2.0), max(sp[1], 2.0)), travel)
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
                if best is None or sc < best["score"]:
                    best = dict(score=sc, cfg=cfg, P0=P0, u=u, kc=kc, ktot=float(arr[j, 0]),
                                pe=pe, recs=arr, E0=E0)
        return best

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

    def disturbed(self):
        """After a curved (joint-space) move: is the object still where we think it is?"""
        try:
            v = self.look()
            pose, sc, kf = measure_object(v, self.tpl, self.H, self.pose)
            if sc < 0.6 or kf < 0.5:
                p2, s2 = redetect_object(v, self.tpl, self.H, self.pose)
                if p2 is not None and s2 > sc:
                    pose, sc = p2, s2
                    kf = 1.0
            if sc < 0.6 or kf < 0.5:
                print("  cannot check the object after a curved move (score %.2f, known %.2f)" % (sc, kf))
                return True
            d = math.hypot(pose[0] - self.pose[0], pose[1] - self.pose[1])
            da = abs(wrap(pose[2] - self.pose[2]))
            if d > 2.0 or da > math.radians(2.0):
                print("  the object moved during a curved move (%.1f mm, %.1f deg)" % (d, math.degrees(da)))
                self.pose = pose
                return True
            return False
        except Exception as e:
            print("  disturbed check failed", repr(e))
            return True

    def execute(self, plan, D, gentle=False):
        cfg = plan["cfg"]
        arm = cfg["arm"]
        u = np.asarray(plan["u"], dtype=float)
        a, c, tz, ztr = cfg["a"], cfg["c"], cfg["tz"], cfg["ztr"]
        tcp0 = cfg["tcp0"]
        if not self.activate(arm):
            self.bad.append((arm, cfg["tilt"], tcp0[0], tcp0[1]))
            return False
        p, st = self.tcp(arm)
        if p[2] < ztr - 3.0:
            self.mv(arm, (p[0], p[1], ztr), st["approach_dir"], st["closing_dir"])
            p, st = self.tcp(arm)
        curved = False
        far = float(np.linalg.norm(p[:2] - tcp0)) > 200.0 or self.mode[arm] != "free"
        r = {"moved": False}
        if far:
            # long transit: arrive above the start high, then go straight down
            zhi = ztr + 60.0
            r = self.mv(arm, (tcp0[0], tcp0[1], zhi), a, c)
            if r.get("moved", False):
                curved = curved or bool(r.get("curved", False))
                self.mode[arm] = "free"
                r = self.mv(arm, (tcp0[0], tcp0[1], ztr), a, c)
        if not r.get("moved", False):
            r = self.mv(arm, (tcp0[0], tcp0[1], ztr), a, c)
        if not r.get("moved", False):
            print("  transit refused:", r.get("why", ""))
            self.bad.append((arm, cfg["tilt"], tcp0[0], tcp0[1]))
            return False
        curved = curved or bool(r.get("curved", False))
        self.mode[arm] = "free"
        if curved and self.disturbed():
            self.bad.append((arm, cfg["tilt"], tcp0[0], tcp0[1]))
            return False
        r = self.mv(arm, (tcp0[0], tcp0[1], tz), a, c)
        if not r.get("moved", False) or not r.get("done", False):
            print("  descent failed:", r.get("why", ""))
            self.bad.append((arm, cfg["tilt"], tcp0[0], tcp0[1]))
            p, st = self.tcp(arm)
            self.mv(arm, (p[0], p[1], ztr), a, c)
            return False
        # the wrist chose one of the two closing directions: correct the travel (and the lateral
        # position) for the finger geometry it actually has, and add the learned extra reach
        lat = cfg["lat"]
        dF = 0.0
        dl = 0.0
        try:
            p, st = self.tcp(arm)
            ca = np.asarray(st["closing_dir"], dtype=float)
            tza, Fa, lca, spa, Ka = self.pusher.geometry(a, [ca], u, lat, self.H)
            dF = float(np.clip(cfg["F"] - Fa, -5.0, 25.0))
            dl = float(np.clip(cfg["lc"] - lca, -15.0, 15.0))
            if abs(dF) > 0.5 or abs(dl) > 0.5:
                print("  actual fingers: F %.1f (planned %.1f), lateral %.1f (planned %.1f)" % (Fa, cfg["F"], lca, cfg["lc"]))
        except Exception as e:
            print("  geometry check failed", repr(e))
        if abs(dl) > 0.5:
            tcp0 = tcp0 + dl * lat
            r = self.mv(arm, (tcp0[0], tcp0[1], tz), a, c)
        D = D + dF
        end = tcp0 + D * u
        kc_eff = plan["kc"] + dF
        if gentle:
            # approach at 5 cm/s to just before the contact, then creep in 0.5 mm steps so that the object
            # is never moving fast (on a slippery table it keeps sliding after a fast push)
            pre = min(D, kc_eff - 2.5 + min(0.0, D - kc_eff - 0.4))
            pos = 0.0
            if pre > 0.5:
                q = tcp0 + pre * u
                r = self.mv(arm, (q[0], q[1], tz), a, c, True)
                p, st = self.tcp(arm)
                pos = max(0.0, float((p[:2] - tcp0) @ u))
                if "contact" in str(r.get("why", "")):
                    print("  contact during the approach at %.1f mm" % pos)
            n = 0
            while pos < D - 0.05 and n < 60:
                n += 1
                if self.tleft() < self.reserve() + 1.0:
                    break
                pos = min(D, pos + 0.5)
                q = tcp0 + pos * u
                r = self.mv(arm, (q[0], q[1], tz), a, c)
                if "short" in str(r.get("why", "")):
                    print("  gentle push held up")
                    break
            p, st = self.tcp(arm)
            bk = p[:2] - 6.0 * u
            self.mv(arm, (bk[0], bk[1], tz), a, c)
            self.mv(arm, (bk[0], bk[1], ztr), a, c)
            return True
        if not self.heavy:
            r = self.mv(arm, (end[0], end[1], tz), a, c, True)
            p, st = self.tcp(arm)
            prog = float((p[:2] - tcp0) @ u)
            if prog < D - 1.5 and "contact" in str(r.get("why", "")):
                print("  stopped on contact at %.1f of %.1f mm: pushing in steps" % (prog, D))
                self.heavy = True
                self.chunk_push(arm, tcp0, u, max(0.0, prog), D, tz, a, c)
        else:
            pre = max(0.0, kc_eff - 3.0)
            if pre > 0.5:
                q = tcp0 + pre * u
                self.mv(arm, (q[0], q[1], tz), a, c)
            self.chunk_push(arm, tcp0, u, pre, D, tz, a, c)
        p, st = self.tcp(arm)
        bk = p[:2] - 6.0 * u
        self.mv(arm, (bk[0], bk[1], tz), a, c)
        self.mv(arm, (bk[0], bk[1], ztr), a, c)
        return True

    # ---- main loop
    def loop(self):
        fails = 0
        for it in range(70):
            tl = self.tleft()
            if tl < self.reserve() + 6.0:
                print("time is short: stopping")
                break
            goal = self.pick_goal(self.pose)
            cov = coverage(self.tpl, self.pose, goal)
            E0 = pose_err(self.tpl, self.pose, goal)
            if tl > 30.0:
                target = max(0.965, 0.975 - 0.002 * self.nfine)
            else:
                target = 0.955
            print("t=%.1f pose (%.1f, %.1f, %.1f) err %.2f mm cov %.3f (target %.3f)" % (
                100.0 - tl, self.pose[0], self.pose[1], math.degrees(self.pose[2]), E0, cov, target))
            if cov >= target:
                break
            plan = self.plan(self.pose, goal)
            if plan is None:
                print("no useful push found")
                break
            if cov >= 0.85:
                self.nfine += 1
            f = 0.9 if E0 < 15.0 else 1.0
            pt_des = max(0.0, (plan["ktot"] - plan["kc"]) * f)
            gentle = pt_des <= 6.0
            b = self.b_slow if gentle else self.b_fast
            pt = max(0.4, pt_des - b)
            D = plan["kc"] + pt
            recs = plan["recs"]
            j = int(np.clip(np.searchsorted(recs[:, 0], D + b), 0, len(recs) - 1))
            pred = recs[j, 1:4].copy()
            print("  push %s tilt %.0f u=(%.2f, %.2f) D=%.1f contact at %.1f push-through %.1f (wanted %.1f, bias %.1f, %s) "
                  "predicted err %.2f (F %.1f tz %.1f span %.1f..%.1f)" % (
                      plan["cfg"]["arm"], plan["cfg"]["tilt"], plan["u"][0], plan["u"][1], D, plan["kc"], pt, pt_des, b,
                      "gentle" if gentle else "normal", plan["pe"],
                      plan["cfg"]["F"], plan["cfg"]["tz"], plan["cfg"]["span"][0], plan["cfg"]["span"][1]))
            old = self.pose.copy()
            ok = self.execute(plan, D, gentle)
            if not ok:
                fails += 1
                if fails > 6:
                    break
                pose, sc = self.observe(self.pose)
                if sc >= 0.6:
                    self.pose = pose
                continue
            pose, sc = self.observe(pred, 0.75 if E0 < 8.0 else 0.6)
            if sc < 0.5:
                print("  object not found after push; using prediction")
                self.pose = pred
                continue
            dpp = pred[:2] - old[:2]
            dpa = pose[:2] - old[:2]
            nn = float(dpp @ dpp)
            moved = (math.hypot(dpa[0], dpa[1]) > 0.8 or abs(wrap(pose[2] - old[2])) > math.radians(0.6))
            pmoved = (math.sqrt(nn) > 1.2 or abs(wrap(pred[2] - old[2])) > math.radians(1.0))
            if not moved and pmoved:
                # the fingers did not reach the object: push further from now on (both modes)
                inc = min(max(pt, 1.5), 12.0) + 1.5
                self.b_fast = float(max(-25.0, self.b_fast - inc))
                self.b_slow = float(max(-25.0, self.b_slow - inc))
                P0 = plan["P0"]
                u = plan["u"]
                if self.miss is not None and math.hypot(self.miss[0] - P0[0], self.miss[1] - P0[1]) < 10.0 \
                        and self.miss[2] * u[0] + self.miss[3] * u[1] > 0.95:
                    self.ban.append((P0[0], P0[1], u[0], u[1], pose[0], pose[1]))
                    print("  missed twice: banning this push")
                self.miss = (P0[0], P0[1], u[0], u[1])
                print("  the push missed the object: bias now fast %.1f slow %.1f" % (self.b_fast, self.b_slow))
            else:
                self.miss = None
                if moved:
                    # where along the simulated push does the observed pose lie? -> additive bias
                    try:
                        arr = plan["recs"]
                        ddx = arr[:, 1] - pose[0]
                        ddy = arr[:, 2] - pose[1]
                        dda = (arr[:, 3] - pose[2] + math.pi) % (2.0 * math.pi) - math.pi
                        ee = np.sqrt(ddx * ddx + ddy * ddy + (self.tpl.rho * dda) ** 2)
                        jj = int(np.argmin(ee))
                        mot = math.hypot(dpa[0], dpa[1]) + self.tpl.rho * abs(wrap(pose[2] - old[2]))
                        if float(ee[jj]) < max(1.5, 0.35 * mot) and jj < len(arr) - 1:
                            bo = float(arr[jj, 0]) - D
                            if gentle:
                                self.b_slow = float(np.clip(0.5 * self.b_slow + 0.5 * bo, -25.0, 6.0))
                            else:
                                self.b_fast = float(np.clip(0.5 * self.b_fast + 0.5 * bo, -25.0, 10.0))
                            print("  observed push-through bias %.1f mm (fit %.1f mm): bias now fast %.1f slow %.1f" % (
                                bo, float(ee[jj]), self.b_fast, self.b_slow))
                    except Exception as e:
                        print("  bias fit failed", repr(e))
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
            if rnd == 2 or rn.tleft() < 18.0:
                break
            try:
                cov = rn.verify()
            except Exception as e:
                print("verify error", repr(e))
                cov = None
            if cov is None or cov >= 0.953:
                break
    try:
        rn.finish_all()
    except Exception as e:
        print("final finish error", repr(e))
