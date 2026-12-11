import math
import numpy as np
import cv2

# ---------------------------------------------------------------- constants
G = 1.0                 # grid resolution, mm per cell
BASES = {"left": np.array([-300.0, -450.0]), "right": np.array([300.0, -450.0])}
PARK = {"left": (-380.0, -320.0, 260.0), "right": (380.0, -320.0, 260.0)}
DOWN = np.array([0.0, 0.0, -1.0])
SAM_PROMPTS = ["letter", "letter shape", "flat colored shape on the table",
               "sticker", "painted marking on the table", "outline of a letter"]
GAP = 8.0               # free travel of the fingertip before the expected contact
MU_C = 0.35             # finger-object friction used by the push model
TILTS = (45.0, 30.0, 0.0)
# measured reach of the TCP at push height (mm from the arm's base) against the angle (deg) between the push
# direction and the direction from the base (probe in the practice simulator; the robot is the same in the target)
REACH_TAB = {45.0: ((0.0, 670.0), (45.0, 612.0), (90.0, 472.0), (135.0, 360.0), (180.0, 330.0)),
             30.0: ((0.0, 612.0), (45.0, 555.0), (90.0, 472.0), (135.0, 360.0), (180.0, 440.0)),
             0.0: ((0.0, 472.0), (180.0, 472.0))}
PHI_MAX_TILTED = 95.0    # tilted pushes not pointing back toward the base (the forearm then sweeps low)
RMIN = {45.0: 290.0, 30.0: 290.0, 0.0: 230.0}   # tilted hands close to the base: transits became joint swings
LAMS = (0.6, 1.0, 1.5, 2.2, 3.2, 4.5, 6.5)
MUS = (0.15, 0.4, 0.8)


def reach_max(tilt, phi):
    tab = REACH_TAB[tilt]
    xs = [p[0] for p in tab]
    ys = [p[1] for p in tab]
    return float(np.interp(phi, xs, ys)) - 12.0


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
        S = int(2 * math.ceil(r.max() / G + 40) + 1)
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
        self.outline = np.zeros((0, 2))
        self.make_sdf()
        self.make_contour()

    def make_sdf(self):
        m = self.Tb.astype(np.uint8)
        din = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        dout = cv2.distanceTransform((1 - m).astype(np.uint8), cv2.DIST_L2, 5)
        sdf = np.where(self.Tb, -(din - 0.5), dout - 0.5).astype(np.float32) * G
        sdf = cv2.GaussianBlur(sdf, (5, 5), 1.0)
        gy, gx = np.gradient(sdf)
        n = np.sqrt(gx * gx + gy * gy) + 1e-6
        self.sdf = sdf
        self.gx = (gx / n).astype(np.float32)
        self.gy = (gy / n).astype(np.float32)

    def sdf_at(self, lx, ly):
        fc = np.asarray(lx, float) / G + self.ct
        fr = np.asarray(ly, float) / G + self.ct
        S = self.S
        ok = (fc >= 0) & (fc < S - 1) & (fr >= 0) & (fr < S - 1)
        c0 = np.clip(np.floor(fc).astype(np.int64), 0, S - 2)
        r0 = np.clip(np.floor(fr).astype(np.int64), 0, S - 2)
        ac = np.clip(fc - c0, 0.0, 1.0)
        ar = np.clip(fr - r0, 0.0, 1.0)

        def bil(img):
            return (img[r0, c0] * (1 - ac) * (1 - ar) + img[r0, c0 + 1] * ac * (1 - ar)
                    + img[r0 + 1, c0] * (1 - ac) * ar + img[r0 + 1, c0 + 1] * ac * ar)

        d = np.where(ok, bil(self.sdf), 99.0)
        gx = np.where(ok, bil(self.gx), 0.0)
        gy = np.where(ok, bil(self.gy), 0.0)
        return d, gx, gy

    def sdf_world(self, pts, pose):
        pts = np.asarray(pts, float).reshape(-1, 2)
        c, s = math.cos(pose[2]), math.sin(pose[2])
        dx = pts[:, 0] - pose[0]
        dy = pts[:, 1] - pose[1]
        return self.sdf_at(c * dx + s * dy, -s * dx + c * dy)[0]

    def make_contour(self, step=4.0):
        m = self.Tb.astype(np.uint8)
        res = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnts = res[0] if len(res) == 2 else res[1]
        self.cpts = np.zeros((0, 2))
        self.cnrm = np.zeros((0, 2))
        if not cnts:
            return
        c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(float)
        pts = (c - self.ct) * G
        self.outline = pts.copy()
        N = len(pts)
        if N < 10:
            return
        nxt = np.roll(pts, -1, axis=0)
        seg = np.hypot(nxt[:, 0] - pts[:, 0], nxt[:, 1] - pts[:, 1])
        L = float(seg.sum())
        cum = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
        n = max(24, int(L / step))
        targets = np.arange(n) * L / n
        idxs = np.clip(np.searchsorted(cum, targets), 0, N - 1)
        P = pts[idxs]
        # push each sample out to the zero level + 1 mm, along the SDF gradient
        for it in range(3):
            d, gx, gy = self.sdf_at(P[:, 0], P[:, 1])
            P = P + np.stack([gx, gy], 1) * (1.0 - d)[:, None]
        d, gx, gy = self.sdf_at(P[:, 0], P[:, 1])
        nr = np.stack([gx, gy], 1)
        nn = np.linalg.norm(nr, axis=1)
        ok = (nn > 0.5) & (np.abs(d - 1.0) < 1.0)
        P = P[ok]
        nr = nr[ok] / nn[ok][:, None]
        # keep only points on convex-ish stretches: no inner corner or pocket right next to them
        tg = np.stack([-nr[:, 1], nr[:, 0]], 1)
        safe = np.ones(len(P), dtype=bool)
        tests = [(float(dn), 0.0) for dn in range(3, 52, 4)] + [
                 (4.0, 9.0), (4.0, -9.0), (9.0, 14.0), (9.0, -14.0), (18.0, 16.0), (18.0, -16.0)]
        for dn, dt in tests:
            Q = P + dn * nr + dt * tg
            safe &= self.sdf_at(Q[:, 0], Q[:, 1])[0] > 0.8
        self.cpts = P[safe]
        self.cnrm = nr[safe]
        self.cpts_all = P
        self.cnrm_all = nr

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
        lab0, known, robo = table_cells(view, win, pm, Hobj)
        # an outlined mark seen from afar can come as a broken band: also try a stronger closing before filling
        for kc in (2, 6):
            lab = cv2.morphologyEx(lab0.astype(np.uint8), cv2.MORPH_CLOSE, disk(kc)) > 0
            lab = fill_holes(lab)
            if kc > 2:
                lab = cv2.morphologyEx(lab.astype(np.uint8), cv2.MORPH_OPEN, disk(kc - 2)) > 0
            ratio = float(lab.sum()) * G * G / tpl.area
            if ratio < 0.3 or ratio > 2.2:
                continue
            M = lab.astype(np.float32)
            K = (known | lab).astype(np.float32)
            rows, cols = np.nonzero(lab)
            c = (win[0] + G * float(cols.mean()), win[1] + G * float(rows.mean()))
            angs = np.radians(np.arange(0.0, 360.0, 4.0))
            scs = np.array([iou(tpl.warp((c[0], c[1], a), win), M, K) for a in angs])
            results.append(dict(name=name + ("" if kc == 2 else "/closed"), win=win, M=M, K=K, c=c, angs=angs,
                                scs=scs, ratio=ratio, robo=robo))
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


# ---------------------------------------------------------------- pusher geometry
def tilt_params(tilt, H):
    """The closed gripper, fingers tilted forward along the push by `tilt` degrees, closing across the push."""
    t = math.radians(tilt)
    st, ct = math.sin(t), math.cos(t)
    if tilt > 1.0:
        ahead = 13.0 * st + 4.6 * ct
        if abs(tilt - 45.0) < 1.0:
            ahead = 12.3
        elif abs(tilt - 30.0) < 1.0:
            ahead = 10.4
        low = 13.0 * ct + 4.6 * st            # lowest point of the fingers below the TCP
        zt = low + 3.0
        cz = zt - 13.0 * ct + 4.6 * st        # height of the front contact point
        if cz > H - 4.0:
            zt = max(low + 1.0, zt - (cz - (H - 4.0)))
            cz = zt - 13.0 * ct + 4.6 * st
        fp = [(0.0, 3.5)]
        for s in np.arange(0.0, 87.0, 3.0):
            hw = 4.6 + 0.37 * s
            ua = (13.0 - s) * st - hw * ct - ahead
            za = zt - (13.0 - s) * ct - hw * st
            if za > H + 4.0:
                break
            fp.append((float(ua), 2.0 + 0.52 * max(0.0, s - 13.0) + 2.0))
        body_low = zt + 73.0 * ct - 30.0 * st
    else:
        # fingers straight down, closing across the push; the front edge leans forward (0.37 mm per mm) and
        # touches the object's top rim
        low = 13.0
        zt = 16.0
        ahead = 9.4 + 0.37 * max(0.0, H - zt)
        cz = H
        hb = 2.0 + 0.52 * max(0.0, H - zt) + 2.0
        fp = [(float(ua), hb) for ua in np.arange(0.0, -2.0 * ahead - 0.1, -3.0)]
        body_low = zt + 73.0
    return dict(tilt=tilt, ahead=ahead, zt=zt, cz=cz, fp=fp, body_low=body_low, low=low)


def push_dirs(tilt, u):
    t = math.radians(tilt)
    a = np.array([math.sin(t) * u[0], math.sin(t) * u[1], -math.cos(t)])
    c = np.array([-u[1], u[0], 0.0])
    return a, c


def descent_clear(tpl, pose, P0, u, tp, margin=3.0):
    """The fingers' footprint where they come down (front edge at P0) must be clear of the object."""
    lat = np.array([-u[1], u[0]])
    if tp["tilt"] > 1.0:
        lens = np.arange(0.0, -10.1, 2.5)
        hb = 4.0
    else:
        lens = np.arange(0.0, -2.0 * tp["ahead"] - 0.1, 3.0 * -1.0)
        hb = 2.0 + 0.52 * 20.0
    pts = []
    for ua in lens:
        for b in (-hb, -0.5 * hb, 0.0, 0.5 * hb, hb):
            pts.append(P0 + ua * u + b * lat)
    d = tpl.sdf_world(np.array(pts), pose)
    return bool(np.all(d > margin))


def footprint_clear(tpl, pose, Pc, u, fp, margin=0.5):
    lat = np.array([-u[1], u[0]])
    pts = []
    for ua, hb in fp:
        if ua > -2.0:
            continue
        for b in (-hb, -0.5 * hb, 0.0, 0.5 * hb, hb):
            pts.append(Pc + ua * u + b * lat)
    if not pts:
        return True
    d = tpl.sdf_world(np.array(pts), pose)
    return bool(np.all(d > margin))


# ---------------------------------------------------------------- push model
def sim_push(tpl, pose, P0, U, nsteps, ds=1.0, mu=MU_C, lam=1.0):
    """Quasi-static pushes of the object by points P0 + s U (N candidates at once), ellipsoidal limit surface.
    lam scales the limit surface's c^2 (more = the object turns less); mu is the finger-object friction."""
    N = len(P0)
    x = np.full(N, float(pose[0]))
    y = np.full(N, float(pose[1]))
    th = np.full(N, float(pose[2]))
    P = np.array(P0, float).copy()
    Ux = U[:, 0].copy()
    Uy = U[:, 1].copy()
    traj = np.zeros((nsteps, N, 3))
    first = np.full(N, -1, dtype=np.int64)
    c2 = max(tpl.cls2, 1.0) * np.broadcast_to(np.asarray(lam, float), (N,))
    mu = np.broadcast_to(np.asarray(mu, float), (N,))
    for k in range(nsteps):
        P[:, 0] += ds * Ux
        P[:, 1] += ds * Uy
        for it in range(3):
            c = np.cos(th)
            s = np.sin(th)
            dx = P[:, 0] - x
            dy = P[:, 1] - y
            lx = c * dx + s * dy
            ly = -s * dx + c * dy
            d, gx, gy = tpl.sdf_at(lx, ly)
            pen = -d
            m = pen > 0.02
            if not m.any():
                break
            first[(first < 0) & m] = k
            nx = -(c * gx - s * gy)
            ny = -(s * gx + c * gy)
            nn = np.hypot(nx, ny) + 1e-9
            nx = nx / nn
            ny = ny / nn
            tx, ty = -ny, nx
            Jx, Jy = -dy, dx
            JU = Jx * Ux + Jy * Uy
            den = c2 + Jx * Jx + Jy * Jy
            Fx = Ux - Jx * JU / den
            Fy = Uy - Jy * JU / den
            Fn = Fx * nx + Fy * ny
            Ft = Fx * tx + Fy * ty
            stick = (Fn > 1e-6) & (np.abs(Ft) <= mu * Fn)
            sg = np.where(Ft >= 0, 1.0, -1.0)
            Vx = np.where(stick, Fx, nx + sg * mu * tx)
            Vy = np.where(stick, Fy, ny + sg * mu * ty)
            W = (Jx * Vx + Jy * Vy) / c2
            vcn = (Vx + W * Jx) * nx + (Vy + W * Jy) * ny
            ok = m & (vcn > 0.05)
            sc = np.where(ok, np.minimum(pen, 3.0) / np.maximum(vcn, 0.05), 0.0)
            sc = np.minimum(sc, 6.0)
            x = x + Vx * sc
            y = y + Vy * sc
            th = th + W * sc
        traj[k, :, 0] = x
        traj[k, :, 1] = y
        traj[k, :, 2] = th
    return traj, first


# ---------------------------------------------------------------- controller
class Runner:
    def __init__(self, robot):
        self.r = robot
        self.mode = {"left": "home", "right": "home"}   # home | parked | free
        self.closed = {"left": False, "right": False}
        self.heavy = False
        self.kappa = 1.0
        self.slip = 0.0
        self.bad = []
        self.tpl = None
        self.H = None
        self.goals = []
        self.pose = None
        self.nshow = 0
        self.zsafe = 80.0
        self.misses = 0
        self.lam = 2.2
        self.mu = 0.4
        self.delta = 0.0
        self.trouble = {"left": 0, "right": 0}
        self.last_stop = False
        self.micro = False
        self.goal_override = None
        L, M = np.meshgrid(np.array(LAMS), np.array(MUS), indexing="ij")
        self.prior = 0.015 * np.log(L / 2.2) ** 2 + 0.02 * np.log(M / 0.4) ** 2
        self.fitcost = np.zeros(L.shape)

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
                t += 1.8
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
        self.last_stop = "short" in str(res.get("why", ""))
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
    def lift(self, arm, z):
        p, st = self.tcp(arm)
        if p[2] < z - 2.0:
            r = self.mv(arm, (p[0], p[1], z), st["approach_dir"], st["closing_dir"])
            return r.get("moved", False)
        return True

    def rot(self, arm, a, c):
        """Turn the gripper where it is. Sent as a stop-on-contact move it is made without a joint swing, or refused."""
        p, st = self.tcp(arm)
        r = self.mv(arm, (p[0], p[1], p[2]), a, c, True)
        return bool(r.get("moved", False) and r.get("done", False))

    def park(self, arm):
        """Out of the head camera's way: high near the arm's base, fingers down (turns made in place, up high)."""
        if self.mode[arm] == "parked":
            return True
        q = PARK[arm]
        if self.mode[arm] == "free":
            # up and in first, then turn in place, then a straight move at constant orientation
            self.retract(arm)
            self.neutral(arm)
        elif self.mode[arm] == "home":
            if not self.rot(arm, DOWN, (1.0, 0.0, 0.0)):
                self.rot(arm, DOWN, (0.0, 1.0, 0.0))
        p, st = self.tcp(arm)
        # a straight path that passes close over the arm's own base cannot be followed: the arm would swing its
        # joints instead (near the object). Go by a point above the start position then.
        b = BASES[arm]
        a0 = p[:2]
        d = np.array(q[:2]) - a0
        L2 = float(d @ d)
        tt = 0.0 if L2 < 1e-6 else float(np.clip(((b - a0) @ d) / L2, 0.0, 1.0))
        if float(np.linalg.norm(a0 + tt * d - b)) < 220.0 and float(np.linalg.norm(a0 - b)) > 230.0:
            wp = (b[0], b[1] + 250.0, max(p[2], 200.0))
            self.mv(arm, wp, st["approach_dir"], st["closing_dir"])
            p, st = self.tcp(arm)
        r = self.mv(arm, q, st["approach_dir"], st["closing_dir"])
        if r.get("moved", False):
            self.mode[arm] = "parked"
            return True
        for c in ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0)):
            r = self.mv(arm, q, DOWN, c)
            if r.get("moved", False):
                self.mode[arm] = "parked"
                return True
        print("could not park", arm)
        return False

    def note_trouble(self, arm, kind):
        if kind != "stop":
            return
        self.trouble[arm] += 1
        if self.trouble[arm] >= 3 and self.tleft() > self.reserve() + 12.0:
            print("  %s keeps getting stopped: resetting it to its start pose" % arm)
            self.reset_arm(arm, park_after=True)
            self.trouble[arm] = 0

    def reset_arm(self, arm, park_after=False):
        """Back to the start pose along straight lines (no wide joint swings), then home() from there."""
        START = {"left": (-300.0, -207.0, 157.0), "right": (300.0, -207.0, 157.0)}
        A0 = (0.0, 1.0, 0.0)
        C0 = (1.0, 0.0, 0.0)
        if self.mode[arm] == "free":
            self.retract(arm)
        s = np.array(START[arm])

        def at_start():
            p2, st2 = self.tcp(arm)
            ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(st2["approach_dir"], A0))))))
            return float(np.max(np.abs(p2 - s))) < 40.0 and ang < 10.0

        # fingers down where it is (a turn in place), above the start position at constant orientation,
        # then home() - from there only a modest joint move, high above the table near the base
        self.neutral(arm)
        p, st = self.tcp(arm)
        q = (s[0], s[1], max(p[2], 200.0))
        r = self.mv(arm, q, st["approach_dir"], st["closing_dir"])
        if not r.get("moved", False):
            print("reset: could not get above the start position", arm)
        try:
            self.r.home(arm)
        except Exception as e:
            print("home error", e)
        self.mode[arm] = "home"
        if park_after and self.mode[arm] == "home":
            self.park(arm)
        return True

    def neutral(self, arm):
        """Turn the gripper to fingers-down where it is (high up), so that later joint moves stay small."""
        p, st = self.tcp(arm)
        a0 = np.asarray(st["approach_dir"], float)
        if float(a0 @ DOWN) > 0.97:
            return True
        c0 = np.asarray(st["closing_dir"], float)
        cl = np.array([c0[0], c0[1], 0.0])
        if np.linalg.norm(cl) < 0.3:
            cl = np.array([1.0, 0.0, 0.0])
        for c in (unit(cl), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])):
            if self.rot(arm, DOWN, c):
                return True
        return False

    def prepare(self, arm):
        other = "right" if arm == "left" else "left"
        if self.mode[other] == "free":
            self.park(other)
        if not self.closed[arm]:
            try:
                self.r.set_gripper(arm, 0.0)
            except Exception as e:
                print("gripper error", e)
            self.closed[arm] = True

    def transit(self, arm, target, a, c, zlow=None):
        """Bring the gripper to `target` (above the push start) in the push orientation."""
        a = np.asarray(a, float)
        c = np.asarray(c, float)

        def got(res, tgt):
            if not res.get("moved", False):
                return False
            return res.get("done", False) or np.linalg.norm(self.tcp(arm)[0] - np.asarray(tgt)) < 6.0

        def go(tgt_list):
            # straight moves at constant orientation to the target (or the lower one)
            for tgt in tgt_list:
                p2, st2 = self.tcp(arm)
                r = self.mv(arm, tgt, st2["approach_dir"], st2["closing_dir"])
                if got(r, tgt):
                    return tuple(tgt)
            return None

        targets = [tuple(target)]
        if zlow is not None and zlow < target[2] - 4.0:
            targets.append((target[0], target[1], zlow))
        p, st = self.tcp(arm)
        ca = float(np.dot(np.asarray(st["approach_dir"], float), a))
        cc = abs(float(np.dot(np.asarray(st["closing_dir"], float), c)))
        big = not (ca > 0.9 and cc > 0.85)
        if self.mode[arm] == "free" and not big:
            # a small turn: one straight move from just above the object
            self.lift(arm, self.zsafe)
            for tgt in targets:
                r = self.mv(arm, tgt, a, c)
                if got(r, tgt):
                    return tuple(tgt)
        # a big turn: turned in place (stop-on-contact moves are made straight or refused: no joint swings),
        # then straight moves at constant orientation
        zh = self.zsafe + 40.0
        if self.mode[arm] == "free":
            self.lift(arm, zh)
        if self.mode[arm] != "parked":
            if self.rot(arm, a, c) or (self.neutral(arm) and self.rot(arm, a, c)):
                res = go(targets)
                if res is not None:
                    return res
        # at a hub between the base and the target, at a moderate height
        b = BASES[arm]
        d = np.array([target[0] - b[0], target[1] - b[1]])
        rr = float(np.linalg.norm(d))
        hxy = b + d * (min(rr, 340.0) / max(rr, 1e-6))
        zhub = zh
        if self.pose is not None and self.tpl is not None and \
                math.hypot(hxy[0] - self.pose[0], hxy[1] - self.pose[1]) < self.tpl.rmax + 60.0:
            zhub = max(zh, self.H + 100.0)     # turning right next to the object: do it higher
        hub = (hxy[0], hxy[1], zhub)
        p, st = self.tcp(arm)
        r = self.mv(arm, hub, st["approach_dir"], st["closing_dir"])
        if got(r, hub):
            if self.rot(arm, a, c) or (self.neutral(arm) and self.rot(arm, a, c)):
                res = go(targets)
                if res is not None:
                    return res
        return None

    def retract(self, arm):
        """Up to a moderate height and toward the arm's base (a place where it can turn its hand freely)."""
        p, st = self.tcp(arm)
        b = BASES[arm]
        d = np.array([p[0] - b[0], p[1] - b[1]])
        r = float(np.linalg.norm(d))
        z = max(p[2], min(150.0, self.zsafe + 60.0))
        if r > 380.0:
            q = b + d * (380.0 / r)
            tgt = (q[0], q[1], z)
        else:
            tgt = (p[0], p[1], z)
        if float(np.linalg.norm(np.asarray(tgt) - p)) > 2.0:
            if p[2] < z - 2.0:
                self.lift(arm, z)
            p, st = self.tcp(arm)
            self.mv(arm, tgt, st["approach_dir"], st["closing_dir"])

    def finish_all(self):
        for arm in ("left", "right"):
            if self.mode[arm] == "free":
                try:
                    self.retract(arm)
                except Exception as e:
                    print("lift error", e)
        for arm in ("left", "right"):
            if self.closed[arm]:
                try:
                    self.r.set_gripper(arm, 88.0)
                except Exception as e:
                    print("gripper error", e)
                self.closed[arm] = False
        for arm in ("left", "right"):
            if self.mode[arm] == "free":
                # never home() straight from a turned pose: the joints would swing widely
                try:
                    self.reset_arm(arm)
                except Exception as e:
                    print("reset error", e)
            elif self.mode[arm] == "parked":
                # parked high near the base, fingers down: home() is a modest joint move from there
                try:
                    self.r.home(arm)
                except Exception as e:
                    print("home error", e)
                self.mode[arm] = "home"

    # ---- perception
    def perceive(self):
        det = None
        goals = []
        for attempt in range(2):
            v = self.look()
            det = detect_object(v)
            need_park = False
            if det is None:
                need_park = True
            else:
                tpl, Hobj, nocc, occx = det
                if nocc > 0:
                    need_park = True
                else:
                    cands = mark_candidates(self.r, v)
                    print("mark candidates:", len(cands))
                    goals = register_mark(v, tpl, Hobj, cands)
                    if not goals or goals[0]["score"] < 0.86:
                        need_park = True
                    else:
                        n, mx = mark_robot_occlusion(tpl, goals[0])
                        if n > 10:
                            need_park = True
            if need_park and attempt == 0:
                print("parking both arms for a clear view")
                for arm in ("left", "right"):
                    if self.mode[arm] == "home":
                        self.park(arm)
                continue
            break
        if det is None or not goals:
            print("perception failed: object", det is not None, "goals", len(goals))
            return False
        tpl, Hobj, nocc, occx = det
        self.tpl = tpl
        self.H = Hobj
        self.zsafe = Hobj + 34.0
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

    def goal_poses(self):
        if self.goal_override:
            return self.goal_override
        return [g["pose"] for g in self.goals]

    def staging_plan(self):
        """Stuck: plan toward an intermediate pose instead (the goal's position at the current angle, else a
        point toward the middle of the table), so that the object leaves a corner the arms cannot work in."""
        g = self.pick_goal(self.pose)
        th = float(self.pose[2])
        stages = [[(g[0], g[1], th)],
                  [(0.5 * (g[0] + self.pose[0]), max(-210.0, 0.5 * (g[1] + self.pose[1]) + 60.0), th)],
                  [(0.6 * self.pose[0], -170.0, th)]]
        for st in stages:
            self.goal_override = st
            try:
                opts = self.plan(self.pose, relax=0.97)
            finally:
                self.goal_override = None
            if opts:
                print("stuck: pushing toward a staging pose (%.0f, %.0f)" % (st[0][0], st[0][1]))
                return opts
        return []

    def err(self, pose):
        return min(pose_err(self.tpl, pose, g) for g in self.goal_poses())

    def pick_goal(self, pose):
        best = None
        for g in self.goal_poses():
            e = pose_err(self.tpl, pose, g)
            if best is None or e < best[0]:
                best = (e, g)
        return best[1]

    def measure(self, pred):
        v = self.look()
        pose, sc, kf = measure_object(v, self.tpl, self.H, pred)
        if sc < 0.6:
            p2, s2 = redetect_object(v, self.tpl, self.H, pred)
            if p2 is not None and s2 > sc:
                pose, sc = p2, s2
        return pose, sc, kf, v

    def clear_view(self, arm):
        """Take the hand out of the head camera's view cheaply: up and toward its base, orientation kept."""
        p, st = self.tcp(arm)
        b = BASES[arm]
        d = np.array([p[0] - b[0], p[1] - b[1]])
        r = float(np.linalg.norm(d))
        q = b + d * (min(r, 270.0) / max(r, 1e-6))
        tgt = (q[0], q[1], max(p[2], 170.0))
        if p[2] < 168.0:
            self.lift(arm, 170.0)
        p, st = self.tcp(arm)
        res = self.mv(arm, tgt, st["approach_dir"], st["closing_dir"])
        return bool(res.get("moved", False))

    def observe(self, pred, arm=None):
        pose, sc, kf, v = self.measure(pred)
        fine = self.err(pose) < 8.0 if sc >= 0.6 else False
        if (sc < 0.75 or kf < (0.6 if fine else 0.45)) and arm is not None and self.mode[arm] == "free":
            print("  view poor (score %.2f, known %.2f): moving %s out of the view" % (sc, kf, arm))
            if self.clear_view(arm):
                pose, sc, kf, v = self.measure(pred)
            if sc < 0.75 or kf < (0.6 if fine else 0.45):
                print("  still poor (score %.2f, known %.2f): parking %s" % (sc, kf, arm))
                self.park(arm)
                pose, sc, kf, v = self.measure(pred)
        if sc < 0.6:
            for a2 in ("left", "right"):
                if self.mode[a2] == "free":
                    self.park(a2)
            pose, sc, kf, v = self.measure(pred)
        if sc >= 0.6:
            for k in range(5):
                try:
                    self.r.wait(0.12 if k == 0 else 0.3)
                except Exception:
                    break
                p2, s2, k2, v2 = self.measure(pose)
                if s2 < 0.5:
                    break
                still = (math.hypot(p2[0] - pose[0], p2[1] - pose[1]) < 0.6
                         and abs(wrap(p2[2] - pose[2])) < math.radians(0.5))
                pose, sc, v = p2, s2, v2
                if still:
                    break
        return pose, sc, v

    # ---- planning
    def reach(self, arm, tilt, tcp0, u):
        """How far (mm) the TCP can travel from tcp0 along u within the arm's reach (None: tcp0 itself is out)."""
        base = BASES[arm]
        d = tcp0 - base
        r0 = float(np.linalg.norm(d))
        if r0 < RMIN[tilt]:
            return None
        cosang = float(u @ (d / max(r0, 1e-6)))
        phi = math.degrees(math.acos(max(-1.0, min(1.0, cosang))))
        if tilt > 1.0 and phi > PHI_MAX_TILTED:
            return None
        rmax = reach_max(tilt, phi)
        if r0 > rmax:
            return None
        for b in self.bad:
            if b[0] != arm:
                continue
            kind = b[5] if len(b) > 5 else "refuse"
            dd = math.hypot(b[2] - tcp0[0], b[3] - tcp0[1])
            cu = float(np.dot(b[4], u))
            if kind == "stop":
                if (tilt > 1.0) == (b[1] > 1.0) and dd < 60.0 and cu > 0.7:
                    return None
            elif b[1] == tilt and dd < 35.0 and cu > 0.9:
                return None
        bb = float(d @ u)
        disc = bb * bb - (r0 * r0 - rmax * rmax)
        smax = -bb + math.sqrt(max(disc, 0.0))
        # do not come too close to the base either
        if bb < 0.0:
            smin_close = -bb   # closest approach along the line
            dmin = math.sqrt(max(r0 * r0 - bb * bb, 0.0))
            if dmin < RMIN[tilt]:
                smax = min(smax, -bb - math.sqrt(max(RMIN[tilt] ** 2 - dmin * dmin, 0.0)))
        return max(0.0, smax)

    def keepout_ok(self, arm, tilt, tcp, u):
        """The gripper must keep clear of the head camera's stand and of the other arm's base region."""
        t = math.radians(tilt)
        a2 = np.array([math.sin(t) * u[0], math.sin(t) * u[1]])     # horizontal part of the approach
        lat = np.array([-u[1], u[0]])
        pts = [tcp]
        if tilt > 1.0:
            for back in (60.0, 110.0):
                bc = tcp - back * a2
                pts += [bc, bc + 80.0 * lat, bc - 80.0 * lat]
        else:
            pts += [tcp + 87.0 * lat, tcp - 87.0 * lat]
        pole = np.array([0.0, -472.0])
        for i, q in enumerate(pts):
            if float(np.linalg.norm(q - pole)) < 85.0:
                return False
            # the stand's foot plate is only 13 mm high: only the fingertips (pts[0]) come that low
            if i == 0 and abs(q[0]) < 175.0 and q[1] < -405.0:
                return False
        # do not reach across into the other arm's corner near the robot's edge
        xl = 90.0 + max(0.0, tcp[1] + 250.0) * 0.8
        if arm == "left" and tcp[0] > xl:
            return False
        if arm == "right" and tcp[0] < -xl:
            return False
        return True

    def arm_cost(self, arm, tilt, tcp0, tcp1, u):
        base = BASES[arm]
        rad = unit(0.5 * (tcp0 + tcp1) - base)
        cosang = float(u @ rad)
        # time: transit and set-up
        t = 0.0
        other = "right" if arm == "left" else "left"
        if self.mode[other] == "free":
            t += 1.3
        if not self.closed[arm]:
            t += 0.9
        if self.mode[arm] == "free":
            try:
                cur = self.cur[arm]
            except Exception:
                cur = np.array(PARK[arm][:2])
        else:
            cur = np.array(PARK[arm][:2])
            t += 0.4
        t += float(np.linalg.norm(tcp0 - cur[:2])) / 230.0 + 0.6
        t += 0.25 * abs(cosang - 1.0)
        return t

    def ws_dist(self, x, y):
        d = None
        for arm in ("left", "right"):
            b = BASES[arm]
            dd = np.hypot(np.asarray(x) - b[0], np.asarray(y) - b[1])
            d = dd if d is None else np.minimum(d, dd)
        return d

    def make_cands(self, pose, use_all, dl, sub=1):
        tpl = self.tpl
        cp = tpl.cpts_all if use_all else tpl.cpts
        cn = tpl.cnrm_all if use_all else tpl.cnrm
        if len(cp) == 0:
            return np.zeros((0, 2)), np.zeros((0, 2))
        cp = cp[::sub]
        cn = cn[::sub]
        R = rot2(pose[2])
        cen = np.array([pose[0], pose[1]])
        bw = cp @ R.T + cen
        nw = cn @ R.T
        P0s, Us = [], []
        for d in dl:
            Rd = rot2(math.radians(d))
            U = -(nw @ Rd.T)
            P0s.append(bw - GAP * U)
            Us.append(U)
        P0s = np.concatenate(P0s, 0)
        Us = np.concatenate(Us, 0)
        d0 = tpl.sdf_world(P0s, pose)
        keep = d0 > 4.0
        return P0s[keep], Us[keep]

    def errors(self, pose, traj):
        """Pose error along the pushes (with a workspace penalty) and a rotation-first variant."""
        tpl = self.tpl
        goals = self.goal_poses()
        E = None
        Er = None
        for g in goals:
            dx = traj[:, :, 0] - g[0]
            dy = traj[:, :, 1] - g[1]
            da = (traj[:, :, 2] - g[2] + math.pi) % (2.0 * math.pi) - math.pi
            dxy = np.sqrt(dx * dx + dy * dy)
            e = np.sqrt(dxy * dxy + (tpl.rho * da) ** 2)
            er = tpl.rho * np.abs(da) + 0.25 * dxy
            E = e if E is None else np.minimum(E, e)
            Er = er if Er is None else np.minimum(Er, er)
        g0 = goals[0]
        lim = max(float(self.ws_dist(pose[0], pose[1])), float(self.ws_dist(g0[0], g0[1])), 400.0) + 5.0
        dws = self.ws_dist(traj[:, :, 0], traj[:, :, 1])
        pen = 1.5 * np.maximum(0.0, dws - lim) + 1.0 * np.maximum(0.0, traj[:, :, 1] - max(220.0, g0[1] + 40.0))
        # near the robot's edge the arms can hardly push sideways: only go there close to the goal
        far_x = np.abs(traj[:, :, 0] - g0[0]) > 60.0
        pen = pen + 1.0 * np.maximum(0.0, -290.0 - traj[:, :, 1]) * far_x
        return E + pen, Er + pen

    def rot_err(self, pose):
        best = None
        for g in self.goal_poses():
            e = self.tpl.rho * abs(wrap(pose[2] - g[2])) + 0.25 * math.hypot(pose[0] - g[0], pose[1] - g[1])
            best = e if best is None else min(best, e)
        return best

    def reach_vec(self, tcp, U, tilt):
        ok = np.zeros(len(tcp), dtype=bool)
        tab = REACH_TAB[tilt]
        xs = [p[0] for p in tab]
        ys = [p[1] for p in tab]
        for arm in ("left", "right"):
            d = tcp - BASES[arm][None, :]
            r = np.linalg.norm(d, axis=1)
            cosang = np.sum(U * d, axis=1) / np.maximum(r, 1e-6)
            phi = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
            rmax = np.interp(phi, xs, ys) - 12.0
            okk = (r <= rmax) & (r >= RMIN[tilt])
            if tilt > 1.0:
                okk &= phi <= PHI_MAX_TILTED
            # the same keep-out rules as for real pushes: the camera stand, the other arm's corner
            pts = [tcp]
            if tilt > 1.0:
                pts.append(tcp - 90.0 * math.sin(math.radians(tilt)) * U)
            for i, q in enumerate(pts):
                okk &= np.hypot(q[:, 0], q[:, 1] + 472.0) >= 85.0
                if i == 0:
                    okk &= ~((np.abs(q[:, 0]) < 175.0) & (q[:, 1] < -405.0))
            xl = 90.0 + np.maximum(0.0, tcp[:, 1] + 250.0) * 0.8
            if arm == "left":
                okk &= tcp[:, 0] <= xl
            else:
                okk &= tcp[:, 0] >= -xl
            ok |= okk
        return ok

    def second_best(self, pose1):
        """The best error one more push could reach from pose1 (coarse; reach checked for the start only)."""
        E1 = self.err(pose1)
        P0s, Us = self.make_cands(pose1, False, (-20.0, 0.0, 20.0), sub=2)
        if len(P0s) == 0:
            return E1
        ok = (self.reach_vec(P0s - 12.3 * Us, Us, 45.0) | self.reach_vec(P0s - 10.4 * Us, Us, 30.0)
              | self.reach_vec(P0s - 10.0 * Us, Us, 0.0))
        P0s, Us = P0s[ok], Us[ok]
        if len(P0s) == 0:
            return E1
        ds = 1.0 if E1 < 40.0 else 2.0
        nsteps = int(math.ceil((min(150.0, 1.4 * E1 + 20.0) + GAP) / ds))
        traj, first = sim_push(self.tpl, pose1, P0s, Us, nsteps, ds, mu=self.mu, lam=self.lam)
        E, Er = self.errors(pose1, traj)
        steps = np.arange(nsteps)[:, None]
        contact = (first[None, :] >= 0) & (steps >= first[None, :])
        E = np.where(contact, E, 1e9)
        return float(min(E1, E.min()))

    def plan(self, pose, exclude=(), relax=0.93, use_all=False, two_step=True):
        tpl = self.tpl
        H = self.H
        E0 = self.err(pose)
        R0 = self.rot_err(pose)
        fine = E0 < 12.0
        ds = 0.5 if fine else 1.0
        reach = min(150.0, 1.4 * E0 + 20.0) + GAP
        nsteps = int(math.ceil(reach / ds))
        dl = (-24.0, -12.0, 0.0, 12.0, 24.0) if fine else (-20.0, 0.0, 20.0)
        P0s, Us = self.make_cands(pose, use_all, dl)
        if len(P0s) == 0:
            return []
        traj, first = sim_push(tpl, pose, P0s, Us, nsteps, ds, mu=self.mu, lam=self.lam)
        E, Er = self.errors(pose, traj)
        steps = np.arange(nsteps)[:, None]
        contact = (first[None, :] >= 0) & (steps >= first[None, :])
        Ec = np.where(contact, E, 1e9)
        Erc = np.where(contact, Er, 1e9)
        Ebest = Ec.min(axis=0)
        Erbest = Erc.min(axis=0)
        wt = min(3.0, 0.4 + 0.03 * E0)
        opts = []
        self.cur = {}
        for arm in ("left", "right"):
            try:
                self.cur[arm] = self.tcp(arm)[0][:2]
            except Exception:
                self.cur[arm] = np.array(PARK[arm][:2])
        cand = list(np.argsort(Ebest)[:150])
        rot_on = two_step and R0 > 4.0
        if rot_on:
            for j in np.argsort(Erbest)[:60]:
                if int(j) not in cand:
                    cand.append(int(j))
        tps = {t: tilt_params(t, H) for t in TILTS}
        pen_steps = 0.02 * np.arange(nsteps) * ds
        for j in cand:
            if first[j] < 0:
                continue
            a_ok = float(Ebest[j]) <= relax * E0 - 0.05
            b_ok = rot_on and float(Erbest[j]) < 0.75 * R0
            if not a_ok and not b_ok:
                continue
            kc = int(first[j])
            u = Us[j]
            lat = np.array([-u[1], u[0]])
            P0 = P0s[j]
            Pc = P0 + (kc + 1) * ds * u
            best = {"A": None, "B": None}
            for tilt in TILTS:
                tp = tps[tilt]
                if tp["body_low"] < H + 6.0:
                    continue
                if not footprint_clear(tpl, pose, Pc, u, tp["fp"]):
                    continue
                hb0 = 4.0 if tilt > 1.0 else 2.0 + 0.52 * max(0.0, H - tp["zt"]) + 2.0
                if tilt == 0.0:
                    # the vertical fingers are wide at the rim: no part of the object beside the contact either
                    side = np.array([Pc - 3.0 * u + 18.0 * lat, Pc - 3.0 * u - 18.0 * lat,
                                     Pc - 8.0 * u + 22.0 * lat, Pc - 8.0 * u - 22.0 * lat])
                    if np.any(tpl.sdf_world(side, pose) < 0.5):
                        continue
                # where the fingers come down (P0, before the push) nothing of the object may be under them
                if not descent_clear(tpl, pose, P0, u, tp):
                    continue
                tcp0 = P0 - tp["ahead"] * u
                for arm in ("left", "right"):
                    if (arm, tilt, int(j)) in exclude:
                        continue
                    smax = self.reach(arm, tilt, tcp0, u)
                    if smax is None:
                        continue
                    if not self.keepout_ok(arm, tilt, tcp0, u):
                        continue
                    kmax = min(nsteps - 1, int(smax / ds) - 1)
                    dlt = 0.0 if self.micro else max(0.0, self.delta)
                    kmin = kc + max(1, int(math.ceil((dlt + 0.4) / ds)))
                    if kmax < kmin:
                        continue
                    for kind in ("A", "B"):
                        if kind == "A":
                            if not a_ok:
                                continue
                            seg = Ec[kmin:kmax + 1, j] + pen_steps[kmin:kmax + 1]
                        else:
                            if not b_ok:
                                continue
                            seg = Erc[kmin:kmax + 1, j] + pen_steps[kmin:kmax + 1]
                        k = kmin + int(np.argmin(seg))
                        eb = float(Ec[k, j])
                        if (k - kc) * ds < 0.3:
                            continue
                        if not self.keepout_ok(arm, tilt, tcp0 + (k + 1) * ds * u, u):
                            continue
                        if kind == "A" and eb > relax * E0 - 0.05:
                            continue
                        if kind == "B" and float(Erc[k, j]) > 0.75 * R0:
                            continue
                        # never wedge the fingers into a notch: both sides of the fingertip must stay clear
                        wedge = False
                        for kk in (kc, (kc + k) // 2, k):
                            Pk = P0 + (kk + 1) * ds * u
                            pts = np.array([Pk - 2.0 * u + hb0 * lat, Pk - 5.0 * u + hb0 * lat,
                                            Pk - 2.0 * u - hb0 * lat, Pk - 5.0 * u - hb0 * lat])
                            sd = tpl.sdf_world(pts, traj[kk, j])
                            if min(sd[0], sd[1]) < 0.3 and min(sd[2], sd[3]) < 0.3:
                                wedge = True
                                break
                        if wedge:
                            continue
                        Dtip = (k + 1) * ds
                        tcp1 = tcp0 + Dtip * u
                        t = self.arm_cost(arm, tilt, tcp0, tcp1, u)
                        t += Dtip / 50.0
                        if tilt == 0.0 and (k - kc) * ds > 80.0:
                            continue
                        pen = 0.03 * (k - kc) * ds + ((4.0 + 0.04 * (k - kc) * ds) if tilt == 0.0 else 0.0)
                        sc = eb + wt * t + pen
                        if best[kind] is None or sc < best[kind][0]:
                            best[kind] = (sc, arm, tilt, k, eb, wt * t + pen)
            for kind in ("A", "B"):
                if best[kind] is None:
                    continue
                sc, arm, tilt, k, eb, cost = best[kind]
                opts.append(dict(score=sc, cost=cost, kind=kind, arm=arm, tilt=tilt, j=int(j), P0=P0, u=u,
                                 kc=kc, k=k, ds=ds, Dtip=(k + 1) * ds, pe=eb, E0=E0, E2=None,
                                 traj=traj[:, j, :].copy(), rerr=float(Erc[k, j])))
        if two_step and opts and E0 > 1.0:
            A = sorted([o for o in opts if o["kind"] == "A"], key=lambda o: o["score"])[:6]
            Bs = sorted([o for o in opts if o["kind"] == "B"], key=lambda o: o["rerr"] + o["cost"])[:8]
            g0 = self.goal_poses()[0]
            for o in A + Bs:
                p1 = o["traj"][o["k"]]
                e2 = self.second_best(p1)
                o["E2"] = e2
                # the intermediate pose's own workspace/edge penalty still counts (half)
                edge = 1.0 * max(0.0, -290.0 - float(p1[1])) * (abs(float(p1[0]) - g0[0]) > 60.0)
                o["score"] = min(o["pe"], e2 + wt * 3.0 + 0.5 * edge) + o["cost"]
            # options without a look-ahead keep their one-step score; drop rotation options that lead nowhere
            opts = [o for o in opts if o["kind"] == "A" or (o["E2"] is not None and o["E2"] + wt * 3.0 < relax * E0)]
        opts.sort(key=lambda o: o["score"])
        return opts

    # ---- execution
    def chunk_push(self, arm, start, u, z, a, c, pos, D, step):
        n = 0
        while pos < D - 0.2 and n < 200:
            n += 1
            if self.tleft() < self.reserve() + 1.0:
                break
            nxt = min(D, pos + step)
            q = start + nxt * u
            r = self.mv(arm, (q[0], q[1], z), a, c)
            if not r.get("moved", False):
                print("  chunk refused:", r.get("why", ""))
                break
            pos = nxt
            if "short" in str(r.get("why", "")):
                print("  push held up")
                break
        return pos

    def execute(self, opt):
        arm, tilt = opt["arm"], opt["tilt"]
        tp = tilt_params(tilt, self.H)
        u = np.asarray(opt["u"], float)
        a, c = push_dirs(tilt, u)
        P0 = opt["P0"]
        tcp0 = P0 - tp["ahead"] * u
        zt = tp["zt"]
        self.prepare(arm)
        zlow = self.H + 12.0 + tp["low"]
        ok = self.transit(arm, (tcp0[0], tcp0[1], self.zsafe), a, c, zlow=zlow)
        if ok is None:
            print("  transit failed", arm, tilt)
            kind = "stop" if self.last_stop else "refuse"
            self.bad.append((arm, tilt, tcp0[0], tcp0[1], u.copy(), kind))
            self.mode[arm] = "free"
            self.note_trouble(arm, kind)
            return False
        self.mode[arm] = "free"
        # the descent as a stop-on-contact move: such a move is a straight line or refused, never a joint swing
        r = self.mv(arm, (tcp0[0], tcp0[1], zt), a, c, True)
        if not r.get("moved", False) or not r.get("done", False):
            print("  descent failed:", r.get("why", ""))
            kind = "stop" if "short" in str(r.get("why", "")) else "refuse"
            self.bad.append((arm, tilt, tcp0[0], tcp0[1], u.copy(), kind))
            self.lift(arm, self.zsafe)
            self.note_trouble(arm, kind)
            return False
        self.trouble[arm] = 0
        # how far to push: contact travel scaled by the learned gain
        Dc = (opt["k"] - opt["kc"]) * opt["ds"]
        dlt = 0.0 if self.micro else self.delta
        Dcmd = (opt["kc"] + 1) * opt["ds"] + max(0.4, Dc / self.kappa - dlt)
        end = tcp0 + Dcmd * u
        fine = opt["E0"] < 12.0
        pos = 0.0
        if self.micro and not self.heavy:
            # slow, in half-millimetre steps: the least overshoot
            pre = max(0.0, (opt["kc"] + 1) * opt["ds"] - 3.0)
            if pre > 0.5:
                q = tcp0 + pre * u
                self.mv(arm, (q[0], q[1], zt), a, c, True)
            pos = self.chunk_push(arm, tcp0, u, zt, a, c, pre, Dcmd, 0.5)
        elif self.heavy:
            pre = max(0.0, (opt["kc"] + 1) * opt["ds"] - 4.0)
            if pre > 0.5:
                q = tcp0 + pre * u
                self.mv(arm, (q[0], q[1], zt), a, c)
            pos = self.chunk_push(arm, tcp0, u, zt, a, c, pre, Dcmd, 2.0)
        elif self.slip > 0.5 and fine:
            pre = max(0.0, (opt["kc"] + 1) * opt["ds"] - 3.0)
            if pre > 0.5:
                q = tcp0 + pre * u
                self.mv(arm, (q[0], q[1], zt), a, c, True)
            pos = self.chunk_push(arm, tcp0, u, zt, a, c, pre, Dcmd, 1.0)
        else:
            r = self.mv(arm, (end[0], end[1], zt), a, c, True)
            if not r.get("moved", False) and "contact" not in str(r.get("why", "")):
                print("  push refused:", r.get("why", ""))
                self.bad.append((arm, tilt, tcp0[0], tcp0[1], u.copy()))
                self.lift(arm, self.zsafe)
                return False
            p, st = self.tcp(arm)
            prog = float((p[:2] - tcp0) @ u)
            pos = prog
            tries = 0
            while prog < Dcmd - 1.5 and "contact" in str(r.get("why", "")) and tries < 3:
                # a stop at the first touch can be the impact alone: try again from here, slowly
                tries += 1
                r = self.mv(arm, (end[0], end[1], zt), a, c, True)
                p, st = self.tcp(arm)
                p2 = float((p[:2] - tcp0) @ u)
                gain = p2 - prog
                prog = p2
                pos = prog
                if "contact" in str(r.get("why", "")) and prog < Dcmd - 1.5 and (gain < 1.5 or tries >= 2):
                    print("  held at %.1f of %.1f mm: heavy, pushing in steps" % (prog, Dcmd))
                    self.heavy = True
                    pos = self.chunk_push(arm, tcp0, u, zt, a, c, max(0.0, prog), Dcmd, 2.0)
                    break
        # retreat: back off, then up and away
        p, st = self.tcp(arm)
        bk = p[:2] - 5.0 * u
        self.mv(arm, (bk[0], bk[1], zt), a, c)
        bk2 = p[:2] - 35.0 * u
        r = self.mv(arm, (bk2[0], bk2[1], self.zsafe), a, c)
        if not r.get("moved", False):
            self.lift(arm, self.zsafe)
        # the push actually made, in model steps
        opt["Dmade"] = pos
        return True

    def fit_push(self, opt, old, new):
        """Which limit-surface scale and finger friction explain the push just made best (and the push gain)."""
        Dmade = opt.get("Dmade", None)
        if Dmade is None:
            return
        tpl = self.tpl
        moved = math.hypot(new[0] - old[0], new[1] - old[1]) + tpl.rho * abs(wrap(new[2] - old[2]))
        if moved < 2.0:
            return
        L, M = np.meshgrid(np.array(LAMS), np.array(MUS), indexing="ij")
        lam = L.ravel()
        mu = M.ravel()
        N = len(lam)
        ds = 1.0
        nsteps = int((Dmade * 1.8 + 14.0) / ds)
        P0 = np.repeat(np.asarray(opt["P0"], float)[None, :], N, 0)
        U = np.repeat(np.asarray(opt["u"], float)[None, :], N, 0)
        traj, first = sim_push(tpl, old, P0, U, nsteps, ds, mu=mu, lam=lam)
        dx = traj[:, :, 0] - new[0]
        dy = traj[:, :, 1] - new[1]
        da = (traj[:, :, 2] - new[2] + math.pi) % (2.0 * math.pi) - math.pi
        e = dx * dx + dy * dy + (tpl.rho * da) ** 2
        steps = np.arange(nsteps)[:, None]
        valid = (first[None, :] >= 0) & (steps >= first[None, :])
        e = np.where(valid, e, 1e9)
        kb = np.argmin(e, axis=0)
        eb = e[kb, np.arange(N)]
        if not np.all(np.isfinite(eb)) or eb.min() > 1e8:
            return
        w = 1.0 / (moved * moved + 25.0)
        self.fitcost = 0.7 * self.fitcost + np.minimum(eb * w, 2.0).reshape(L.shape)
        i, j = np.unravel_index(int(np.argmin(self.fitcost + self.prior)), L.shape)
        self.lam, self.mu = float(LAMS[i]), float(MUS[j])
        n = i * len(MUS) + j
        if first[n] >= 0:
            need = (kb[n] - first[n] + 1) * ds
            made = Dmade - (first[n] + 1) * ds
            if 0.5 < made < 25.0:
                # short pushes: an offset (contact earlier than modelled, or a little slide after the push)
                self.delta = float(np.clip(0.65 * self.delta + 0.35 * np.clip(need - made, -3.0, 6.0), -3.0, 6.0))
            elif made >= 25.0:
                kobs = float(np.clip(need / max(made + self.delta, 1.0), 0.5, 3.0))
                self.kappa = float(np.clip(0.5 * self.kappa + 0.5 * kobs, 0.6, 2.5))
                if kobs > 1.35:
                    self.slip = min(1.0, self.slip + 0.5)
                elif kobs < 1.1:
                    self.slip = max(0.0, self.slip - 0.25)
            if made < 25.0 and need - made > 3.0:
                self.slip = min(1.0, self.slip + 0.25)
        print("  fit: lam %.1f mu %.2f kappa %.2f delta %.1f (best residual %.1f mm)" % (
            self.lam, self.mu, self.kappa, self.delta, math.sqrt(float(eb[n]))))

    def wrist_refine(self):
        """Look at the mark from close by with a wrist camera and register it again (finer pixels)."""
        g = np.array(self.goals[0]["pose"], float)
        arms = sorted(("left", "right"), key=lambda a: math.hypot(g[0] - BASES[a][0], g[1] - BASES[a][1]))
        for arm in arms:
            if math.hypot(g[0] - BASES[arm][0], g[1] - BASES[arm][1]) > 560.0:
                continue
            other = "right" if arm == "left" else "left"
            if self.mode[other] == "free":
                self.park(other)
            if self.mode[arm] == "free":
                self.retract(arm)
            # fingers down where it is first (a turn in place); then put the hand where the camera, on the side
            # the wrist actually chose, looks at the mark: camera 60 mm above the TCP and 51 mm along n = a x c,
            # looking 30 deg off the approach towards -n
            self.neutral(arm)
            p, st = self.tcp(arm)
            c_act = np.asarray(st["closing_dir"], float)
            n = np.array([c_act[1], -c_act[0]])
            nn = float(np.linalg.norm(n))
            if nn < 0.5:
                continue
            n = n / nn
            moved_ok = False
            for z in (230.0, 190.0, 150.0):
                k = 0.577 * (z + 60.0) - 51.0
                tcp = (g[0] + k * n[0], g[1] + k * n[1], z)
                res = self.mv(arm, tcp, DOWN, st["closing_dir"])
                if res.get("moved", False):
                    moved_ok = True
                    break
            if not moved_ok:
                continue
            self.mode[arm] = "free"
            v = None
            for attempt in range(2):
                try:
                    fr = self.r.look([arm + "_wrist"])
                    f = fr[arm + "_wrist"]
                except Exception as e:
                    print("wrist look failed", e)
                    return False
                R = np.asarray(f.R, float)
                eye = np.asarray(f.eye, float).reshape(3)
                ax = R[:, 2]
                if ax[2] > -0.2:
                    return False
                hit = eye + ax * (-eye[2] / ax[2])
                off = g[:2] - hit[:2]
                if float(np.linalg.norm(off)) < 35.0 or attempt == 1:
                    v = View(f)
                    break
                p, st = self.tcp(arm)
                nt = (p[0] + off[0], p[1] + off[1], p[2])
                if math.hypot(nt[0] - BASES[arm][0], nt[1] - BASES[arm][1]) > 520.0:
                    v = View(f)
                    break
                res = self.mv(arm, nt, st["approach_dir"], st["closing_dir"])
                if not res.get("moved", False):
                    v = View(f)
                    break
            if v is None:
                return False
            cands = mark_candidates(self.r, v)
            goals = register_mark(v, self.tpl, self.H, cands)
            for gg in goals[:4]:
                print("  wrist candidate %s score %.3f pose (%.1f, %.1f, %.1f deg)" % (
                    gg["name"], gg["score"], gg["pose"][0], gg["pose"][1], math.degrees(gg["pose"][2])))
            try:
                self.show("wrist view", v.rgb.copy())
            except Exception:
                pass
            best = None
            head_score = float(self.goals[0]["score"])
            for gg in goals:
                p = gg["pose"]
                near = math.hypot(p[0] - g[0], p[1] - g[1]) <= 20.0
                # a weak head estimate may be wrong altogether: then a good close-up registration wins
                if not near and not (head_score < 0.8 and gg["score"] >= 0.88
                                     and math.hypot(p[0] - g[0], p[1] - g[1]) <= 150.0):
                    continue
                if best is None or gg["score"] > best["score"]:
                    best = gg
            if best is None or best["score"] < 0.85:
                print("wrist view: no consistent mark (%d goals)" % len(goals))
                return False
            keep = []
            for gg in goals:
                p = gg["pose"]
                if gg["score"] < best["score"] - 0.04 or math.hypot(p[0] - best["pose"][0], p[1] - best["pose"][1]) > 6.0:
                    continue
                if any(abs(wrap(k["pose"][2] - p[2])) < math.radians(8.0) for k in keep):
                    continue
                keep.append(gg)
            for gg in keep:
                print("wrist goal %s score %.3f pose (%.1f, %.1f, %.1f deg)" % (
                    gg["name"], gg["score"], gg["pose"][0], gg["pose"][1], math.degrees(gg["pose"][2])))
            # keep the head's symmetric variants that the wrist did not see, moved by the same shift
            self.goals = keep
            try:
                img = v.rgb.copy()
                self.show("wrist view of the mark", img)
            except Exception:
                pass
            return True
        return False

    def predicted_after(self, opt):
        Dc = (opt["k"] - opt["kc"]) * opt["ds"]
        Dmade = opt.get("Dmade", None)
        if Dmade is None:
            return opt["traj"][opt["k"]]
        kk = int(round(Dmade / opt["ds"])) - 1
        kk = int(np.clip(kk, 0, len(opt["traj"]) - 1))
        # what the model says for the commanded travel (before the gain)
        return opt["traj"][kk]

    # ---- main loop
    def loop(self):
        fails = 0
        nopro = 0
        nouse = 0
        stuck = 0
        for it in range(80):
            tl = self.tleft()
            if tl < self.reserve() + 6.5:
                print("time is short: stopping")
                break
            goal = self.pick_goal(self.pose)
            cov = coverage(self.tpl, self.pose, goal)
            E0 = self.err(self.pose)
            target = 0.985 if tl > 35.0 else (0.975 if tl > 20.0 else 0.962)
            print("t=%.1f pose (%.1f, %.1f, %.1f) err %.2f mm cov %.3f kappa %.2f slip %.2f" % (
                100.0 - tl, self.pose[0], self.pose[1], math.degrees(self.pose[2]), E0, cov, self.kappa, self.slip))
            if cov >= target:
                break
            opts = self.plan(self.pose)
            if not opts:
                opts = self.plan(self.pose, relax=0.99)
            if not opts:
                opts = self.plan(self.pose, relax=0.99, use_all=True)
            if not opts and E0 < 10.0 and not self.micro:
                # close but stuck: switch to slow micro pushes that ignore the learned overshoot
                print("no useful push: switching to micro pushes")
                self.micro = True
                opts = self.plan(self.pose, relax=0.99)
                if not opts:
                    opts = self.plan(self.pose, relax=0.99, use_all=True)
            if not opts and E0 >= 10.0:
                opts = self.staging_plan()
            if not opts:
                nouse += 1
                print("no useful push found")
                if nouse >= 4 or self.tleft() < self.reserve() + 12.0:
                    break
                # perhaps an arm is in a bad state or the view was off: start the arms afresh and look again
                for a2 in ("left", "right"):
                    if self.mode[a2] == "free":
                        self.park(a2)
                pose, sc, v = self.observe(self.pose)
                if sc >= 0.6:
                    self.pose = pose
                self.bad = []
                continue
            done = False
            tried = 0
            for opt in opts:
                if tried >= 6:
                    break
                # skip options that an earlier failure in this round has ruled out
                tp_o = tilt_params(opt["tilt"], self.H)
                tcp0_o = opt["P0"] - tp_o["ahead"] * np.asarray(opt["u"], float)
                if self.reach(opt["arm"], opt["tilt"], tcp0_o, np.asarray(opt["u"], float)) is None:
                    continue
                tried += 1
                print("  push[%s] %s tilt %.0f u=(%.2f, %.2f) tip travel %.1f contact at %.1f predicted err %.2f "
                      "then %s (score %.2f)" % (
                          opt.get("kind", "?"), opt["arm"], opt["tilt"], opt["u"][0], opt["u"][1], opt["Dtip"],
                          (opt["kc"] + 1) * opt["ds"], opt["pe"],
                          "-" if opt.get("E2") is None else "%.2f" % opt["E2"], opt["score"]))
                old = self.pose.copy()
                ok = self.execute(opt)
                if not ok:
                    fails += 1
                    continue
                done = True
                break
            if not done:
                print("no executable push")
                stuck += 1
                if stuck >= 3:
                    # start both arms afresh (the blacklist keeps the poses that failed)
                    for a2 in ("left", "right"):
                        if self.mode[a2] == "free":
                            self.reset_arm(a2, park_after=True)
                    stuck = 0
                continue
            stuck = 0
            pred = self.predicted_after(opt)
            pose, sc, v = self.observe(pred, opt["arm"])
            if sc < 0.5:
                print("  object not found after push; using prediction")
                self.pose = np.array(pred, float)
                continue
            # learn: how far did it really go compared to the model (for the push actually made)
            dpp = np.array([pred[0] - old[0], pred[1] - old[1], self.tpl.rho * wrap(pred[2] - old[2])])
            dpa = np.array([pose[0] - old[0], pose[1] - old[1], self.tpl.rho * wrap(pose[2] - old[2])])
            nn = float(dpp @ dpp)
            moved = float(np.linalg.norm(dpa))
            print("  moved %.1f (predicted %.1f); pose (%.1f, %.1f, %.1f) pred (%.1f, %.1f, %.1f)" % (
                moved, math.sqrt(nn), pose[0], pose[1], math.degrees(pose[2]), pred[0], pred[1], math.degrees(pred[2])))
            try:
                self.fit_push(opt, old, pose)
            except Exception as e:
                print("  fit error", repr(e))
            if moved < 0.4 and math.sqrt(nn) > 0.4:
                # the push did not reach the object: the learned offset made it too short
                self.delta = max(-3.0, self.delta - 1.0)
                print("  push did not reach: contact offset now %.1f" % self.delta)
            if moved < 0.4 and nn > 4.0:
                nopro += 1
                self.misses += 1
            self.pose = pose

    def verify(self):
        pose, sc, kf, v = self.measure(self.pose)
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
        try:
            rn.wrist_refine()
        except Exception as e:
            print("wrist refine error", repr(e))
        try:
            rn.loop()
        except Exception as e:
            print("loop error", repr(e))
    try:
        rn.finish_all()
    except Exception as e:
        print("finish error", repr(e))
    if ok:
        try:
            rn.verify()
        except Exception as e:
            print("verify error", repr(e))
