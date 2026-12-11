import math
import time
import numpy as np
import cv2

# ---------------------------------------------------------------- constants
G = 1.0                 # grid resolution, mm per cell
PUSH_TIP_Z = 3.5        # fingertip height above the table while pushing
FH = 8.0                # half lateral width of the closed fingers (contact face): set from the object's height
HC = 14.0               # half lateral thickness used for clearance: set from the object's height
HALF_DEPTH = 10.0       # TCP to front face of the fingers at the contact height: set from the object's height
GAP = 12.0              # free travel before contact
# Measured (probe against a fixed box, fingers closed and pointing down): how far the closed fingers reach from the
# TCP's vertical line, as a function of the height above the fingertips' ends. The fingers taper to their tips.
PROF_H = [0.0, 3.0, 28.0, 43.0, 55.0, 75.0]
PROF_PERP = [5.0, 5.8, 14.9, 20.4, 24.8, 27.0]   # along the fingers' width (push direction normal to closing_dir)
PROF_PAR = [2.0, 2.2, 11.9, 19.7, 25.7, 28.0]    # along closing_dir (the two closed fingers' thickness)


W2 = 44.0                # half the gap between the open fingers' inner faces (fully open: 88.8 mm)
RPAR = 8.0               # one finger's thickness at the contact height: set from the object's height


def set_finger_geometry(Hobj):
    """Contact geometry for pushing an object of height Hobj with the fingertips at PUSH_TIP_Z."""
    global FH, HC, HALF_DEPTH, RPAR
    h = max(1.0, Hobj - PUSH_TIP_Z)
    HALF_DEPTH = float(np.interp(h, PROF_H, PROF_PERP))
    RPAR = float(np.interp(h, PROF_H, PROF_PAR))
    FH = max(3.0, float(np.interp(h, PROF_H, PROF_PAR)) - 1.0)
    HC = float(np.interp(h + 8.0, PROF_H, PROF_PAR)) + 3.0
    print("finger geometry for H=%.1f: front reach %.1f, contact half-width %.1f, clearance half-width %.1f"
          % (Hobj, HALF_DEPTH, FH, HC))
CLEAR_MARGIN = 7.0      # extra clearance when lowering next to the object
MU_C = 0.5              # finger friction
TRANSIT_CLEAR = 35.0    # lowest point of the gripper above the object's top in transit
XLIM = 110.0            # left arm works at x <= XLIM, right arm at x >= -XLIM
BASES = {"left": np.array([-300.0, -450.0]), "right": np.array([300.0, -450.0])}
PARKS = {"left": [(-380.0, -320.0, 260.0), (-300.0, -260.0, 230.0)],
         "right": [(380.0, -320.0, 260.0), (300.0, -260.0, 230.0)]}
DOWN = np.array([0.0, 0.0, -1.0])
# Pixel-lookup corrections, calibrated in practice against true poses (16 scenes): project() puts the pixel (i, j)
# at (i, j) while the images' pixel (i, j) shows the ray through (i + 0.5, j + 0.5); SAM's masks are unbiased with a
# (-0.5, -0.5) lookup; the depth image (object's top) with (0, -0.5) and a 1.5 mm height tolerance (a looser one
# takes in the visible side walls' upper rim and pulls the estimate towards the image's centre).
OBJ_SHIFT = (0.0, -0.5)     # pixel offset when looking up the depth image for the object's top
OBJ_ZTOL = 1.5              # a cell is on the object's top if the depth there is within this of the top's height
MASK_SHIFT = (0.0, 0.0)     # pixel offset when looking up a mark mask (bilinear) (diagnostic)
SAM_SHIFT = (-0.5, -0.5)    # pixel offset when looking up a SAM mask (bilinear)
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


def fill_small_holes(mask, max_cells):
    """Fill the holes of a mask that are smaller than max_cells (noise), keep the real ones (O, P, A...)."""
    m = (np.asarray(mask) > 0)
    holes = fill_holes(m) & ~m
    if not holes.any():
        return m
    n, lab, stats, cents = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=4)
    out = m.copy()
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < max_cells:
            out |= lab == i
    return out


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
        return 490.0 + (650.0 - 490.0) * eff / 45.0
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

    def projf(self, pts):
        pts = np.asarray(pts, dtype=float)
        uv, dep = self.f.project(pts)
        uv = np.asarray(uv, dtype=float).reshape(-1, 2) - self.off[None, :]
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(uv[:, 0]) & np.isfinite(uv[:, 1])
        uv = np.where(ok[:, None], uv, -10.0)
        return uv, ok

    def proj(self, pts, shift=(0.0, 0.0)):
        pts = np.asarray(pts, dtype=float)
        uv, dep = self.f.project(pts)
        uv = np.asarray(uv, dtype=float).reshape(-1, 2) - self.off[None, :] + np.asarray(shift, float)[None, :]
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
    u, v, ok = view.proj(pts, OBJ_SHIFT)
    Pp = view.P[v, u]
    with np.errstate(invalid="ignore"):
        zp = Pp[:, 2]
        fin = ok & np.isfinite(zp)
        dxy = np.hypot(Pp[:, 0] - pts[:, 0], Pp[:, 1] - pts[:, 1])
        ins = fin & (np.abs(zp - Hh) < OBJ_ZTOL) & (dxy < 2.0 * OBJ_ZTOL)
        dcell = np.linalg.norm(pts - view.eye[None, :], axis=1)
        dpix = view.dist[v, u]
        occ = fin & (~ins) & (dpix < dcell - 6.0) & (zp > Hh + 3.0)
    known = ok & (~occ)
    shp = (win[3], win[2])
    return (ins & known).reshape(shp), known.reshape(shp), occ.reshape(shp)


def table_cells(view, win, pixmask, hobj=None, shift=None):
    """Cells on the table plane: label from pixmask where the table is seen there."""
    sh = MASK_SHIFT if shift is None else shift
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
    if sh[0] != 0.0 or sh[1] != 0.0:
        uv, okf = view.projf(pts)
        mx = (uv[:, 0] + sh[0]).astype(np.float32).reshape(win[3], win[2])
        my = (uv[:, 1] + sh[1]).astype(np.float32).reshape(win[3], win[2])
        smp = cv2.remap(pixmask.astype(np.float32), mx, my, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0).reshape(-1)
        lab = known & (smp > 0.5)
    else:
        lab = known & pixmask[v, u]
    shp = (win[3], win[2])
    return lab.reshape(shp), known.reshape(shp), robo.reshape(shp)


# ---------------------------------------------------------------- template
class Template:
    def __init__(self, mask_win, win):
        x0, y0, W, Hh = win
        hmax = int(60.0 / (G * G))
        m = fill_small_holes(largest_cc(mask_win), hmax)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, disk(1)) > 0
        m = fill_small_holes(largest_cc(m), hmax)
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
        self.cdepth = []
        self.hull = None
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
        try:
            self.hull = cv2.convexHull(pts.astype(np.float32))
        except Exception:
            self.hull = None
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
        # how deep inside the convex hull each sample lies (0 on the hull; > 0 in a notch or hollow)
        self.cdepth = []
        for b, n_ in out:
            d = 0.0
            if self.hull is not None:
                try:
                    d = max(0.0, float(cv2.pointPolygonTest(self.hull, (float(b[0]), float(b[1])), True)))
                except Exception:
                    d = 0.0
            self.cdepth.append(d)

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
        lab0, known, robo = table_cells(view, win, pm, Hobj, SAM_SHIFT if name.startswith("sam") else None)
        lab = cv2.morphologyEx(lab0.astype(np.uint8), cv2.MORPH_CLOSE, disk(2)) > 0
        lab = fill_holes(lab)
        ratio = float(lab.sum()) * G * G / tpl.area
        if ratio < 0.75:
            # an outlined mark (a coloured border, bare table inside) seen as a band with gaps: close and fill it
            lab2 = fill_holes(cv2.morphologyEx(lab0.astype(np.uint8), cv2.MORPH_CLOSE, disk(5)) > 0)
            ratio2 = float(lab2.sum()) * G * G / tpl.area
            if 0.75 <= ratio2 <= 1.5:
                lab, ratio = lab2, ratio2
                name = name + "/filled"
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
    # the whole circle (a push may turn the object far more or less than predicted), finer near the prediction
    angs = np.concatenate([np.radians(np.arange(0.0, 360.0, 5.0)),
                           pred[2] + np.radians(np.arange(-30.0, 30.1, 2.5))])
    cand = []
    for cx, cy in (cm, (pred[0], pred[1])):
        for a in angs:
            cand.append((iou(tpl.warp((cx, cy, a), win), M, K), cx, cy, float(a)))
    cand.sort(key=lambda c: -c[0])
    smax = cand[0][0]
    seeds = []
    for c in cand:
        if c[0] < smax - 0.04 or len(seeds) >= 3:
            break
        if all(abs(wrap(c[3] - s[3])) > math.radians(10.0) for s in seeds):
            seeds.append(c)
    outs = [refine(tpl, M, K, win, (s[1], s[2], s[3])) for s in seeds]
    rbest = max(o[1] for o in outs)
    near = [o for o in outs if o[1] >= rbest - 0.01]
    pose, sc = min(near, key=lambda o: abs(wrap(o[0][2] - pred[2])))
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
def simulate(tpl, pose, P0, u, span, travel, mu=MU_C, kc2=1.0, gap=None):
    """Quasi-static push of the object by a pusher whose front contact points lie on the line through P0
    perpendicular to u: `span` is (lo, hi) for a flat face, or an array of lateral offsets (open gripper: the two
    fingers). gap = (half width, depth): the space between the open fingers, which the object must never enter
    (the trajectory is cut there)."""
    x, y, th = float(pose[0]), float(pose[1]), float(pose[2])
    u = np.asarray(u, dtype=float)
    t = np.array([-u[1], u[0]])
    if isinstance(span, tuple) and len(span) == 2:
        ls = np.linspace(span[0], span[1], 9)
    else:
        ls = np.asarray(span, dtype=float)
    ks = np.arange(0.0, 6.01, 0.25)
    P = np.array(P0, dtype=float)
    trav = 0.0
    kc = None
    recs = []
    cl2 = max(tpl.cls2, 1.0) * kc2
    G0 = None
    if gap is not None:
        gl = np.linspace(-gap[0] + 1.0, gap[0] - 1.0, 15)
        gk = np.linspace(-2.0 * gap[1], -4.5, 5)
        G0 = (gl[:, None, None] * t[None, None, :] + gk[None, :, None] * u[None, None, :]).reshape(-1, 2)
        outer = gap[0] + RPAR
    else:
        outer = float(np.max(np.abs(ls)))
    # bands beside the fingers, behind their front line: object parts there on BOTH sides at once would press on
    # the two fingers from opposite sides (pushing from inside a notch): a grip
    sl = np.linspace(outer + 1.0, max(outer + 5.0, HC + 3.0), 4)
    sk = np.linspace(-2.0 * HALF_DEPTH, -3.5, 5)
    SBp = (sl[:, None, None] * t[None, None, :] + sk[None, :, None] * u[None, None, :]).reshape(-1, 2)
    SBm = (-sl[:, None, None] * t[None, None, :] + sk[None, :, None] * u[None, None, :]).reshape(-1, 2)
    unsafe = False
    nit = 0
    while trav < travel - 1e-6 and nit < 500:
        nit += 1
        if G0 is not None and tpl.inside_world(P[None, :] + G0, (x, y, th), dil=2.5).any():
            unsafe = True
            break
        if (tpl.inside_world(P[None, :] + SBp, (x, y, th), dil=1.5).any()
                and tpl.inside_world(P[None, :] + SBm, (x, y, th), dil=1.5).any()):
            unsafe = True
            break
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
        first = np.where(has, ins.argmax(axis=1) * 0.25, 1e9)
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
        cset = first <= dmin + 0.5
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
    SIM_FLAG["unsafe"] = unsafe
    SIM_FLAG["cut"] = trav
    return kc, recs


SIM_FLAG = {"unsafe": False, "cut": 0.0}   # whether the last simulate() was cut short for safety, and where


def config_for(arm, P0, u, D, Hobj, bad, open_=False):
    """Gripper orientation and TCP for pushing with face centre P0 along u (None if unreachable)."""
    base = BASES[arm]
    lat = np.array([-u[1], u[0]])
    u3 = np.array([u[0], u[1], 0.0])
    zc = PUSH_TIP_Z + min(8.0, max(1.0, (Hobj - PUSH_TIP_Z) / 2.0))
    extra = Hobj + TRANSIT_CLEAR - PUSH_TIP_Z
    for tilt in (0.0, 20.0):
        along = 1.0
        if open_ and tilt > 0.0:
            break
        if tilt == 0.0:
            a = DOWN.copy()
            c = np.array([lat[0], lat[1], 0.0])
            tz = PUSH_TIP_Z + 13.0
            shift = np.zeros(2)
            span = (-(W2 + RPAR + 4.0), W2 + RPAR + 4.0) if open_ else (-HC, HC)
        else:
            mid = P0 + (0.5 * D - HALF_DEPTH) * u
            rd = unit(mid - base)
            s = lat if float(lat @ rd) >= 0 else -lat
            along = float(s @ rd)
            if along < 0.45:
                break
            tr = math.radians(tilt)
            sn, cs, tn = math.sin(tr), math.cos(tr), math.tan(tr)
            a = np.array([s[0] * sn, s[1] * sn, -cs])
            c = np.cross(a, u3)
            tz = PUSH_TIP_Z + 13.0 * cs + HC * sn
            shift = -s * (tz - zc) * tn
            lo_s = (zc - (Hobj + 10.0)) * tn - HC / cs
            hi_s = (zc - PUSH_TIP_Z) * tn + HC / cs
            span = (lo_s, hi_s) if float(s @ lat) > 0 else (-hi_s, -lo_s)
        tcp0 = P0 - HALF_DEPTH * u + shift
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
        return dict(arm=arm, tilt=tilt, a=a, c=c, tz=tz, ztr=tz + extra, span=span, tcp0=tcp0, open=bool(open_))
    return None


def in_notch(tpl, pose, P0, u, half):
    """True if, with the fingers' front at the contact (GAP ahead of P0), parts of the object lie beside the fingers
    on both sides (within 40 mm, level with or behind their front): the finger would push from inside a notch,
    whose walls could close on the two fingers."""
    t = np.array([-u[1], u[0]])
    Pc = np.asarray(P0, dtype=float) + GAP * u
    ls = np.linspace(half + 2.0, 40.0, 6)
    ks = np.linspace(-2.0 * HALF_DEPTH - 10.0, -3.0, 6)
    side = []
    for sg in (1.0, -1.0):
        pts = (Pc[None, None, :] + sg * ls[:, None, None] * t[None, None, :]
               + ks[None, :, None] * u[None, None, :]).reshape(-1, 2)
        side.append(bool(tpl.inside_world(pts, pose, dil=1.0).any()))
    return side[0] and side[1]


def clear_start(tpl, pose, P0, u, span, margin):
    t = np.array([-u[1], u[0]])
    us = np.arange(-2.0 * HALF_DEPTH, 0.01, 3.0)
    ls = np.arange(span[0], span[1] + 0.01, 3.0)
    pts = (np.asarray(P0)[None, None, :] + us[:, None, None] * u[None, None, :]
           + ls[None, :, None] * t[None, None, :]).reshape(-1, 2)
    return not tpl.inside_world(pts, pose, dil=margin).any()


# ---------------------------------------------------------------- controller
class Runner:
    def __init__(self, robot):
        self.r = robot
        self.mode = {"left": "home", "right": "home"}   # home | parked | free
        self.closed = {"left": False, "right": False}
        self.heavy = False
        self.gslide = 1.0
        self.extra = 0.0
        self.kc2 = 1.0
        self.mu = MU_C
        self.hist = []
        self.cerr = []                   # (push direction, how much earlier than modelled the contact came) per push
        self.obj_corr = np.zeros(3)      # wrist-camera pose minus head-camera pose of the object (last comparison)
        self.raw = None                  # the last head-camera pose (uncorrected)
        self.mark_pending = True         # the mark still to be looked at closely with a wrist camera
        self.goal_from_wrist = False     # the goal comes from a close look (then the object's is used too)
        self.obj_checked = 0             # close looks at the object done
        # open-gripper (two-finger line) pushes: off. In practice the object got between the open fingers when it
        # turned differently from the model ("gripped", s14 / s36), and they brought little.
        self.use_open = False
        self.bad = []
        self.tpl = None
        self.H = None
        self.goals = []
        self.pose = None
        self.nshow = 0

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

    # ---- arm management
    def move_away(self, arm, idx=0):
        if self.mode[arm] == "free":
            p, st = self.tcp(arm)
            zs = self.H + TRANSIT_CLEAR + 30.0 if self.H is not None else 150.0
            if p[2] < zs - 3.0:
                self.mv(arm, (p[0], p[1], zs), st["approach_dir"], st["closing_dir"])
        for q in PARKS[arm][idx:]:
            for c in ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0)):
                r = self.mv(arm, q, DOWN, c)
                if r.get("moved", False):
                    self.mode[arm] = "parked"
                    return True
        print("could not park", arm)
        return False

    def activate(self, arm, want_open=False):
        other = "right" if arm == "left" else "left"
        if self.mode[other] == "free":
            self.move_away(other)
        if self.mode[arm] == "home":
            if not self.move_away(arm):
                print("activating", arm, "from its start pose")
        if want_open == self.closed[arm]:
            try:
                self.r.set_gripper(arm, 88.0 if want_open else 0.0)
            except Exception as e:
                print("gripper error", e)
            self.closed[arm] = not want_open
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
        # the start-pose grippers hide parts of the table from the head camera: park both arms first
        self.move_away("left")
        self.move_away("right")
        for attempt in range(3):
            v = self.look()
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
        set_finger_geometry(Hobj)
        self.pose = np.array([tpl.cx, tpl.cy, 0.0])
        self.raw = self.pose.copy()
        for g in goals[:12]:
            print("  candidate %s score %.3f ratio %.2f pose (%.1f, %.1f, %.1f deg)" % (
                g["name"], g["score"], g["ratio"], g["pose"][0], g["pose"][1], math.degrees(g["pose"][2])))
        best = goals[0]
        keep = [best]
        # average the agreeing registrations of the same kind (several SAM prompts give slightly different masks)
        newp = []
        for k in keep:
            grp = [g for g in goals if g["score"] >= k["score"] - 0.02 and g["name"][:3] == k["name"][:3]
                   and abs(wrap(g["pose"][2] - k["pose"][2])) < math.radians(4.0)
                   and math.hypot(g["pose"][0] - k["pose"][0], g["pose"][1] - k["pose"][1]) < 3.0]
            if len(grp) > 1:
                th = k["pose"][2] + float(np.mean([wrap(g["pose"][2] - k["pose"][2]) for g in grp]))
                newp.append(np.array([float(np.mean([g["pose"][0] for g in grp])),
                                      float(np.mean([g["pose"][1] for g in grp])), wrap(th)]))
            else:
                newp.append(np.array(k["pose"], dtype=float))
        for k, p in zip(keep, newp):
            k["pose"] = p
        self.set_goals(keep[0]["pose"], keep[0], verbose=True)
        self.overlay(v, "initial detection")
        return True

    def set_goals(self, bp, ref, verbose=False):
        """The goal pose bp and, where the letter is truly symmetric, its turned equivalents."""
        bp = np.array(bp, dtype=float)
        keep = [dict(ref, pose=bp)]
        # other orientations only where the letter is truly symmetric (an H, N, O... turned half a turn covers itself);
        # a nearly square O turned a quarter turn fits the mark almost as well but covers it only ~94 %
        for q in (1, 2, 3):
            alt = np.array([bp[0], bp[1], wrap(bp[2] + q * math.pi / 2.0)])
            sc = coverage(self.tpl, alt, bp)
            if verbose:
                print("  self-coverage turned %d deg: %.3f" % (q * 90, sc))
            # (the template's own small errors make even an exact half-turn symmetry score only ~0.96)
            if sc >= (0.94 if q == 2 else 0.975):
                keep.append(dict(ref, pose=alt, name=ref["name"] + "+sym%d" % (q * 90)))
        self.goals = keep
        for g in keep:
            print("goal %s score %.3f ratio %.2f pose (%.1f, %.1f, %.1f deg)" % (
                g["name"], g["score"], g["ratio"], g["pose"][0], g["pose"][1], math.degrees(g["pose"][2])))

    # ---- close looks with a wrist camera (about 3x finer than the head camera's)
    def wrist_look(self, xy):
        x, y = float(xy[0]), float(xy[1])
        first = "left" if x < 0 else "right"
        for arm in (first, "right" if first == "left" else "left"):
            for hc in (290.0, 230.0):
                res = self.wrist_look_arm(arm, x, y, hc)
                if res is not None:
                    return res, arm
        print("  wrist look: no pose reached")
        return None, first

    def wrist_look_arm(self, arm, x, y, hc):
        """Put the gripper (fingers down) where its wrist camera, about hc above the table, looks at (x, y): the camera
        on the arm's side of the point looking outwards (the gripper then stands nearer the arm's base)."""
        other = "right" if arm == "left" else "left"
        base = BASES[arm]
        rh = unit(np.array([x, y]) - base)
        k = 0.577 * hc - 51.0
        T = np.array([x, y]) - k * rh
        if float(np.linalg.norm(T - base)) > 520.0:
            return None
        if self.mode[other] == "free":
            self.move_away(other)
        if self.mode[arm] == "home":
            self.move_away(arm)
        p, st = self.tcp(arm)
        if self.mode[arm] == "free" and self.H is not None and p[2] < self.H + 60.0:
            self.mv(arm, (p[0], p[1], self.H + 60.0), st["approach_dir"], st["closing_dir"])
        # the camera looks along -(approach x closing) horizontally: closing (rh_y, -rh_x) puts it looking along rh
        c = (float(rh[1]), float(-rh[0]), 0.0)
        r = self.mv(arm, (T[0], T[1], hc - 60.0), DOWN, c)
        if not r.get("moved", False):
            return None
        self.mode[arm] = "free"
        p, st = self.tcp(arm)
        ca = np.asarray(st["closing_dir"], dtype=float)
        fh = np.array([-ca[1], ca[0]])
        if float(fh @ rh) < 0.0:
            # the wrist took the other closing sign: the camera faces the base; turn it round
            try:
                r = self.r.turn(arm, [float(v_) for v_ in p], [0.0, 0.0, 1.0], 180.0)
            except Exception as ex:
                print("  turn error", repr(ex))
                r = {}
            if not (isinstance(r, dict) and r.get("moved", False)):
                print("  wrist look: could not turn the camera round")
        return self.wrist_frame(arm, x, y)

    def wrist_frame(self, arm, x, y):
        """Look with the arm's wrist camera, centring the point (x, y) by small moves; a View or None."""
        name = arm + "_wrist"
        fr = None
        turns = [90.0, -180.0]
        for it in range(4):
            try:
                fr = self.r.look([name])[name]
            except Exception as e:
                print("  wrist look failed", repr(e))
                return None
            uv, dep = fr.project(np.array([[x, y, 0.0]]))
            uv = np.asarray(uv, dtype=float).reshape(-1, 2)
            u, v = float(uv[0, 0]), float(uv[0, 1])
            if 150.0 <= u <= 490.0 and 110.0 <= v <= 370.0:
                break
            if it == 3:
                break
            # move the gripper so that the camera's axis meets the table at xy; if that is out of reach, turn the
            # gripper about the vertical to bring the camera round to another side
            e = np.asarray(fr.eye, dtype=float).reshape(3)
            fz = np.asarray(fr.R, dtype=float)[:, 2]
            if fz[2] > -0.2:
                break
            hit = e + (e[2] / -fz[2]) * fz
            p, st = self.tcp(arm)
            r = self.mv(arm, (p[0] + x - hit[0], p[1] + y - hit[1], p[2]), st["approach_dir"], st["closing_dir"])
            if r.get("moved", False):
                continue
            turned = False
            while turns and not turned:
                ang = turns.pop(0)
                try:
                    r = self.r.turn(arm, [float(v_) for v_ in p], [0.0, 0.0, 1.0], ang)
                except Exception as ex:
                    print("  turn error", repr(ex))
                    r = {}
                turned = bool(isinstance(r, dict) and r.get("moved", False))
            if not turned:
                break
        if fr is None:
            return None
        uv, dep = fr.project(np.array([[x, y, 0.0]]))
        uv = np.asarray(uv, dtype=float).reshape(-1, 2)
        if not (60.0 <= uv[0, 0] <= 580.0 and 60.0 <= uv[0, 1] <= 420.0):
            print("  wrist look: target not in view (%.0f, %.0f)" % (uv[0, 0], uv[0, 1]))
            return None
        return View(fr)

    def refine_mark_wrist(self):
        g0 = self.goals[0]["pose"]
        wv, arm = self.wrist_look(g0[:2])
        if wv is None:
            return False
        cands = mark_candidates(self.r, wv)
        goals = register_mark(wv, self.tpl, self.H, cands)
        near = []
        for g in goals:
            for cur in self.goals:
                if (math.hypot(g["pose"][0] - cur["pose"][0], g["pose"][1] - cur["pose"][1]) < 8.0
                        and abs(wrap(g["pose"][2] - cur["pose"][2])) < math.radians(8.0)):
                    near.append((g, cur))
                    break
        if not near:
            print("  wrist look at the mark: no consistent registration (%d candidates)" % len(goals))
            return False
        near.sort(key=lambda t: -t[0]["score"])
        b, cur = near[0]
        grp = [g for g, c in near if g["score"] >= b["score"] - 0.02 and g["name"][:3] == b["name"][:3]
               and abs(wrap(g["pose"][2] - b["pose"][2])) < math.radians(4.0)
               and math.hypot(g["pose"][0] - b["pose"][0], g["pose"][1] - b["pose"][1]) < 3.0]
        th = b["pose"][2] + float(np.mean([wrap(g["pose"][2] - b["pose"][2]) for g in grp]))
        newp = np.array([float(np.mean([g["pose"][0] for g in grp])), float(np.mean([g["pose"][1] for g in grp])),
                         wrap(th)])
        print("  wrist look at the mark: %s score %.3f (n=%d) pose (%.1f, %.1f, %.1f deg); head had (%.1f, %.1f, %.1f)"
              % (b["name"], b["score"], len(grp), newp[0], newp[1], math.degrees(newp[2]),
                 cur["pose"][0], cur["pose"][1], math.degrees(cur["pose"][2])))
        if b["score"] < 0.75:
            return False
        self.set_goals(newp, dict(cur, name="wrist:" + b["name"], score=b["score"], ratio=b["ratio"]))
        self.goal_from_wrist = True
        return True

    def refine_object_wrist(self):
        wv, arm = self.wrist_look(self.pose[:2])
        if wv is None:
            return None
        pose_w, sc, kf = measure_object(wv, self.tpl, self.H, self.pose)
        # calibrated in practice (7 scenes vs true poses): from the wrist camera's 30 degree view the object's top
        # reads ~0.65 mm towards the camera (the side wall facing it passes the height test just past the edge)
        fh = np.asarray(wv.f.R, dtype=float)[:2, 2]
        if float(np.linalg.norm(fh)) > 0.1:
            pose_w[:2] = pose_w[:2] + 0.65 * fh / float(np.linalg.norm(fh))
        print("  wrist look at the object: score %.3f known %.2f pose (%.1f, %.1f, %.1f deg); head had (%.1f, %.1f, %.1f)"
              % (sc, kf, pose_w[0], pose_w[1], math.degrees(pose_w[2]), self.pose[0], self.pose[1],
                 math.degrees(self.pose[2])))
        if sc < 0.6 or kf < 0.5:
            return None
        d = pose_w - self.raw
        d[2] = wrap(d[2])
        if math.hypot(d[0], d[1]) > 6.0 or abs(d[2]) > math.radians(5.0):
            print("  (head and wrist disagree too much: not used)")
            return None
        if not self.goal_from_wrist:
            print("  (the goal is the head camera's: object kept in the head camera's frame)")
            return None
        self.obj_corr = d
        self.pose = pose_w
        return pose_w

    def pick_goal(self, pose):
        best = None
        for g in self.goals:
            e = self.cost(pose, g["pose"])
            if best is None or e < best[0]:
                best = (e, g["pose"])
        return best[1]

    def observe(self, pred):
        """The object's pose from the head camera, corrected by the last wrist-camera comparison."""
        pose, sc = self.observe_raw(np.array(pred, dtype=float) - self.obj_corr)
        self.raw = pose.copy()
        pose = pose + self.obj_corr
        pose[2] = wrap(pose[2])
        return pose, sc

    def observe_raw(self, pred):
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
                if self.mode[arm] != "free":
                    continue
                if attempt == 0:
                    # first a short step up and outwards (cheaper than going back to the park pose)
                    p, st = self.tcp(arm)
                    s = 1.0 if arm == "right" else -1.0
                    r = self.mv(arm, (p[0] + s * 90.0, p[1] - 40.0, min(p[2] + 110.0, 260.0)),
                                st["approach_dir"], st["closing_dir"])
                    if r.get("moved", False):
                        moved = True
                        continue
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
        if bool(cfg.get("open", False)) == self.closed[arm]:
            t += 0.9
        if cfg.get("tilt", 0.0) > 0.0:
            t += 0.6   # prefer the fingers straight down (a tilted pair leans sideways over the table)
        t += float(np.linalg.norm(cfg["tcp0"] - start)) / 220.0 + 0.5
        t += D / 50.0 * (1.6 if self.heavy else 1.0)
        return t

    def lrot(self):
        """mm of pushing that one radian of turn costs, from the fitted model (best lever ~0.75 rmax)."""
        c = math.sqrt(max(self.tpl.cls2, 1.0) * self.kc2)
        r = 0.75 * self.tpl.rmax
        return 1.6 * (2.0 * c if c <= r else (c * c + r * r) / r)

    def cost(self, pose, goal):
        return (math.hypot(pose[0] - goal[0], pose[1] - goal[1])
                + self.lrot() * abs(wrap(pose[2] - goal[2])))

    def plan(self, pose, goal, angled=(0.0, 25.0, -25.0), relax=False, tw=1.0, lrs=1.0):
        tpl = self.tpl
        Lr = self.lrot() * lrs
        E0 = tw * math.hypot(pose[0] - goal[0], pose[1] - goal[1]) + Lr * abs(wrap(pose[2] - goal[2]))

        def bdist(xs, ys):
            return np.minimum(np.hypot(xs - BASES["left"][0], ys - BASES["left"][1]),
                              np.hypot(xs - BASES["right"][0], ys - BASES["right"][1]))

        # pushing the object far from both arms can leave it where the push back (from its far side) is out of reach
        dgoal = float(bdist(np.array([goal[0]]), np.array([goal[1]]))[0])
        far_lim = max(395.0, dgoal + 15.0, float(bdist(np.array([pose[0]]), np.array([pose[1]]))[0]) + 5.0)
        # a goal far from both arms: overshooting it outwards may need a push back from the object's far side that
        # no arm reaches, so the last pushes should rather fall short (s69)
        over_w = 2.0 if dgoal > 380.0 else 0.0

        # the table's edges (x -700..700, y up to 500) and the robot's side: never push the letter near them
        # (practice s116: a slippery F pushed to and fro for a large turn went over the edge)
        # (relaxed to where the goal and the object already are, so that neither is ever penalised in itself)
        xe = max(700.0 - tpl.rmax - 40.0, abs(goal[0]) + 5.0, abs(pose[0]) + 2.0)
        ye = max(500.0 - tpl.rmax - 40.0, goal[1] + 5.0, pose[1] + 2.0)
        yn = min(-345.0, goal[1] - 5.0, pose[1] - 2.0)

        def far_pen(xs, ys):
            d = bdist(xs, ys)
            edge = (np.maximum(0.0, np.abs(xs) - xe) + np.maximum(0.0, ys - ye) + np.maximum(0.0, yn - ys))
            return (3.0 * np.maximum(0.0, d - far_lim) + over_w * np.maximum(0.0, d - dgoal - 0.5)
                    + 20.0 * edge)
        R = rot2(pose[2])
        c = np.array([pose[0], pose[1]])
        gvec = np.array([goal[0] - pose[0], goal[1] - pose[1]])
        gd = float(np.linalg.norm(gvec))
        rot_mm = Lr * abs(wrap(goal[2] - pose[2]))
        travel = GAP + min(150.0, 1.2 * E0 + 15.0)
        wt = 0.03 * E0 + 0.15
        cur = {}
        for arm in ("left", "right"):
            try:
                cur[arm] = self.tcp(arm)[0][:2]
            except Exception:
                cur[arm] = np.array(PARKS[arm][0][:2])
        # pushers: the closed fingers (one contact face), or the open gripper (two fingers W2 apart: a line pusher
        # that turns a straight edge of the object flush with it, or one finger alone), its finger A or B on the point
        lso = np.concatenate([np.linspace(W2, W2 + RPAR, 3), np.linspace(-W2 - RPAR, -W2, 3)])
        fo = W2 + 0.5 * RPAR
        kinds = [("closed", 0.0, (-FH, FH), None)]
        if self.use_open:
            kinds += [("openA", -fo, lso, (W2, HALF_DEPTH)), ("openB", fo, lso, (W2, HALF_DEPTH))]
        cands = []
        slippery = self.gslide > 1.25
        for k, (b, n) in enumerate(tpl.samples):
            if slippery and k < len(tpl.cdepth) and tpl.cdepth[k] > 4.0:
                # a sliding object moves unlike the model: push it only on its convex hull, where no part of it
                # can close round the fingers
                continue
            bw = c + R @ b
            u0 = -(R @ n)
            for kind, loff, span, gap in kinds:
                if kind != "closed" and k % 2 == 1:
                    continue
                for ang in angled:
                    if ang != 0.0 and (k % 2 == 1 or rot_mm < 0.2 * E0 or kind != "closed"):
                        continue
                    u = rot2(math.radians(ang)) @ u0
                    if rot_mm < 0.3 * E0 and gd > 1e-6 and float(u @ gvec) / gd < 0.2:
                        continue
                    t = np.array([-u[1], u[0]])
                    P0 = bw - GAP * u + loff * t
                    if kind == "closed" and in_notch(tpl, pose, P0, u, HC):
                        continue
                    opts = []
                    for arm in ("left", "right"):
                        cfg = config_for(arm, P0, u, travel, self.H, self.bad, kind != "closed")
                        if cfg is None:
                            continue
                        if not clear_start(tpl, pose, P0, u, cfg["span"], CLEAR_MARGIN):
                            continue
                        opts.append(cfg)
                    if not opts:
                        continue
                    kc, recs = simulate(tpl, pose, P0, u, span, travel, self.mu, self.kc2, gap)
                    unsafe, cut = SIM_FLAG["unsafe"], SIM_FLAG["cut"]
                    if kc is None or not recs:
                        continue
                    arr = np.array(recs)
                    dx = arr[:, 1] - goal[0]
                    dy = arr[:, 2] - goal[1]
                    da = (arr[:, 3] - goal[2] + math.pi) % (2.0 * math.pi) - math.pi
                    errs = tw * np.sqrt(dx * dx + dy * dy) + Lr * np.abs(da) + far_pen(arr[:, 1], arr[:, 2])
                    keff = arr[:, 0] - kc
                    j = int(np.argmin(errs + 0.01 * keff))
                    if keff[j] < 0.4:
                        continue
                    if unsafe and cut < arr[j, 0] + 8.0:
                        continue   # too close to where the object would touch the fingers' sides / get between them
                    pe = float(errs[j])
                    if pe > (0.995 if relax else 0.97) * E0 - 0.05:
                        continue
                    bc = None
                    for cfg in opts:
                        tt = self.time_est(cfg, float(arr[j, 0]), cur)
                        sc = pe + wt * tt
                        if bc is None or sc < bc["score"]:
                            bc = dict(score=sc, tt=tt, cfg=cfg, P0=P0, u=u, kc=kc, ktot=float(arr[j, 0]),
                                      pe=pe, recs=arr, E0=E0, kind=kind, span=span, gap=gap)
                    cands.append(bc)
        if not cands:
            return None
        # robustness: the push's outcome under a less and a more turnable object (the model is uncertain)
        cands.sort(key=lambda d: d["score"])
        fac = 2.5 if len(self.hist) < 2 else 1.8
        best = None
        for d in cands[:10]:
            worst = d["pe"]
            bad = False
            for kca in (self.kc2 / fac, self.kc2 * fac):
                kc_, rr = simulate(tpl, pose, d["P0"], d["u"], d["span"], d["ktot"] + 8.0, self.mu, kca, d["gap"])
                if SIM_FLAG["unsafe"]:
                    bad = True
                    break
                if kc_ is None or not rr:
                    e = E0 + 20.0
                else:
                    ra = np.array(rr)
                    jj = int(np.clip(np.searchsorted(ra[:, 0], d["ktot"]), 0, len(ra) - 1))
                    f = ra[jj]
                    e = (tw * math.hypot(f[1] - goal[0], f[2] - goal[1]) + Lr * abs(wrap(f[3] - goal[2]))
                         + float(far_pen(np.array([f[1]]), np.array([f[2]]))[0]))
                worst = max(worst, e)
            if bad:
                continue
            d["rscore"] = 0.5 * d["pe"] + 0.5 * worst + wt * d["tt"]
            d["worst"] = worst
            if best is None or d["rscore"] < best["rscore"]:
                best = d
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

    def execute(self, plan, D):
        cfg = plan["cfg"]
        arm = cfg["arm"]
        u = np.asarray(plan["u"], dtype=float)
        a, c, tz, ztr = cfg["a"], cfg["c"], cfg["tz"], cfg["ztr"]
        tcp0 = cfg["tcp0"]
        if not self.activate(arm, bool(cfg.get("open", False))):
            self.bad.append((arm, cfg["tilt"], tcp0[0], tcp0[1]))
            return False
        p, st = self.tcp(arm)
        if p[2] < ztr - 3.0:
            self.mv(arm, (p[0], p[1], ztr), st["approach_dir"], st["closing_dir"])
            p, st = self.tcp(arm)
        # a large turn of the gripper is done first, in place and high up: a move that turns and travels at once
        # may be made along a curved joint path (it dipped towards the object in the target, r1 ep3)
        ca = np.asarray(st["closing_dir"], dtype=float)
        aa = np.asarray(st["approach_dir"], dtype=float)
        cdot = abs(float(ca @ unit(c)))
        adot = float(aa @ unit(a))
        if cdot < math.cos(math.radians(40.0)) or adot < math.cos(math.radians(10.0)):
            zs = max(float(p[2]), ztr + 30.0)
            if p[2] < zs - 3.0:
                self.mv(arm, (p[0], p[1], zs), st["approach_dir"], st["closing_dir"])
            r0 = self.mv(arm, (p[0], p[1], zs), a, c)
            if r0.get("curved", False):
                print("  (turned in place along a curved path, high up)")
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
        end = tcp0 + D * u
        if not self.heavy:
            r = self.mv(arm, (end[0], end[1], tz), a, c, True)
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
        bk = p[:2] - 6.0 * u
        self.mv(arm, (bk[0], bk[1], tz), a, c)
        self.mv(arm, (bk[0], bk[1], ztr), a, c)
        return True

    def contact_corr(self, u):
        """How much earlier than modelled the fingers meet the object when pushing along u (from past pushes in
        similar directions; a prior of 0 weighs like one push)."""
        if not self.cerr:
            return 0.0
        a = math.atan2(float(u[1]), float(u[0]))
        num, den = 0.0, 1.0
        for ang, e in self.cerr[-12:]:
            c = math.cos(wrap(a - ang))
            w = 0.15 + 0.85 * max(0.0, c) ** 4
            num += w * e
            den += w
        return float(np.clip(num / den, -6.0, 8.0))

    def identify(self):
        """Fit the push model's rotational resistance (kc2) and finger friction to the pushes seen so far."""
        hs = self.hist[-8:]
        if not hs:
            return
        best = None
        for mu in (0.25, 0.5, 0.9):
            for kc2 in (0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 5.6, 8.0, 12.0, 17.0, 24.0):
                tot = 0.0
                for h in hs:
                    kc, recs = simulate(self.tpl, h["old"], h["P0"], h["u"], h["span"], h["D"], mu, kc2, h["gap"])
                    if kc is None or not recs:
                        fin = h["old"]
                    else:
                        fin = np.array(recs[-1][1:4])
                    # compare the turn and the translation (the translation scale is handled by gslide)
                    dth = wrap(fin[2] - h["obs"][2])
                    tot += (self.tpl.rho * dth) ** 2 + 0.25 * float(np.sum((fin[:2] - h["obs"][:2]) ** 2))
                if best is None or tot < best[0]:
                    best = (tot, mu, kc2)
        self.mu, self.kc2 = best[1], best[2]
        print("  model fit over %d pushes: finger mu %.2f, rotation resistance x%.1f (rms %.1f)" % (
            len(hs), self.mu, self.kc2, math.sqrt(best[0] / len(hs))))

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
            E0 = self.cost(self.pose, goal)
            target = 0.985 if tl > 45.0 else (0.975 if tl > 25.0 else 0.965)
            print("t=%.1f pose (%.1f, %.1f, %.1f) err %.2f mm cov %.3f" % (
                100.0 - tl, self.pose[0], self.pose[1], math.degrees(self.pose[2]), E0, cov))
            if self.mark_pending and tl > self.reserve() + 20.0:
                # a close look at the mark: at once (unless the object hides much of it), and again once the
                # object is off it if it was partly hidden
                if cov < 0.02 or (it == 0 and cov < 0.5):
                    self.mark_pending = cov >= 0.02
                    if self.refine_mark_wrist():
                        goal = self.pick_goal(self.pose)
                        cov = coverage(self.tpl, self.pose, goal)
                        E0 = self.cost(self.pose, goal)
            if self.obj_checked == 0 and cov >= 0.93 and cov < target and tl > self.reserve() + 12.0:
                # an early close look at the object near the goal: the final pushes then work in the wrist camera's
                # frame (the goal comes from a close look too; head and wrist differ by ~1-2 mm)
                self.obj_checked += 1
                if self.refine_object_wrist() is not None:
                    goal = self.pick_goal(self.pose)
                    cov = coverage(self.tpl, self.pose, goal)
                    E0 = self.cost(self.pose, goal)
                    print("  after the close look: cov %.3f" % cov)
            if cov >= target:
                if self.obj_checked < 3 and tl > self.reserve() + 10.0:
                    # a close look at the object on the mark (the wrist camera sees ~3x finer than the head's)
                    self.obj_checked += 1
                    if self.refine_object_wrist() is not None:
                        goal = self.pick_goal(self.pose)
                        cov = coverage(self.tpl, self.pose, goal)
                        print("  after the close look: cov %.3f" % cov)
                        if cov < target:
                            continue
                break
            plan = self.plan(self.pose, goal)
            if plan is None:
                print("no useful push found: relaxing")
                plan = self.plan(self.pose, goal, angled=(0.0, 15.0, -15.0, 30.0, -30.0), relax=True)
            if ((plan is None or E0 - plan["pe"] < 0.06 * E0)
                    and math.hypot(self.pose[0] - goal[0], self.pose[1] - goal[1]) > 20.0):
                # little progress possible without turning it the wrong way: move it nearer first, turn later
                alt = self.plan(self.pose, goal, angled=(0.0, 15.0, -15.0, 30.0, -30.0), relax=True, lrs=0.25)
                if alt is not None:
                    print("  (moving it nearer first)")
                    plan = alt
            rot_err = abs(wrap(self.pose[2] - goal[2]))

            def rot_prog(p):
                if p is None:
                    return -1.0
                rr = p["recs"]
                jj = int(np.clip(np.searchsorted(rr[:, 0], p["ktot"]), 0, len(rr) - 1))
                return rot_err - abs(wrap(rr[jj, 3] - goal[2]))

            if rot_err > math.radians(4.0) and rot_prog(plan) < 0.3 * rot_err:
                # turning in place takes pushes that each move it off the spot; the greedy cost undervalues them
                alt = self.plan(self.pose, goal, angled=(0.0, 15.0, -15.0, 30.0, -30.0), relax=True, tw=0.3)
                if alt is not None and rot_prog(alt) > rot_prog(plan) + math.radians(1.5):
                    print("  (turning first: %.1f deg instead of %.1f)" % (math.degrees(rot_prog(alt)),
                                                                          math.degrees(max(0.0, rot_prog(plan)))))
                    plan = alt
            if plan is None:
                print("no useful push found")
                break
            f = 0.9 if E0 < 15.0 else 1.0
            D = plan["kc"] + max(0.6, (plan["ktot"] - plan["kc"]) * f / self.gslide)
            D = min(D, plan["ktot"] + 6.0)
            recs = plan["recs"]
            j = int(np.clip(np.searchsorted(recs[:, 0], D), 0, len(recs) - 1))
            pred = recs[j, 1:4].copy()
            print("  push %s %s tilt %.0f u=(%.2f, %.2f) D=%.1f contact at %.1f predicted err %.2f (worst %.2f)" % (
                plan["cfg"]["arm"], plan["kind"], plan["cfg"]["tilt"], plan["u"][0], plan["u"][1], D, plan["kc"],
                plan["pe"], plan.get("worst", -1.0)))
            old = self.pose.copy()
            ecorr = self.contact_corr(plan["u"])
            D_exec = max(1.0, D - ecorr)
            if abs(ecorr) > 0.2:
                print("  (contact correction %.1f mm: travel %.1f)" % (ecorr, D_exec))
            ok = self.execute(plan, D_exec)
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
            mv_pred = pose_err(self.tpl, pred, old)
            mv_obs = pose_err(self.tpl, pose, old)
            lever = float(np.cross(plan["u"], np.asarray(plan["P0"]) - old[:2]))
            print("  predicted (%.1f, %.1f, %.1f) observed (%.1f, %.1f, %.1f); lever %.1f mm; turn pred %.1f obs %.1f"
                  % (pred[0], pred[1], math.degrees(pred[2]), pose[0], pose[1], math.degrees(pose[2]), lever,
                     math.degrees(wrap(pred[2] - old[2])), math.degrees(wrap(pose[2] - old[2]))))
            if mv_obs > 1.5:
                self.hist.append(dict(old=old.copy(), P0=np.array(plan["P0"], float), u=np.array(plan["u"], float),
                                      D=float(D), obs=pose.copy(), span=plan["span"], gap=plan["gap"]))
                self.identify()
            # where did the contact really happen? (earlier: e > 0; later: e < 0), learnt per push direction
            u_ = np.asarray(plan["u"], dtype=float)
            b_plan = D - plan["kc"]
            b_exec = D_exec - plan["kc"]
            e_obs = None
            if mv_pred > 0.5 and mv_obs < 0.35 * mv_pred and mv_obs < 0.8:
                e_obs = -(b_exec + 0.5)
                print("  push had no effect (predicted %.1f, seen %.1f)" % (mv_pred, mv_obs))
            elif b_plan <= 10.0 and abs(wrap(pose[2] - old[2])) < math.radians(4.0):
                k_lin = float((pred[:2] - old[:2]) @ u_) / max(0.3, b_plan)
                if k_lin > 0.3:
                    e_obs = float((pose[:2] - old[:2]) @ u_) / k_lin - b_exec
            if e_obs is not None:
                e_obs = float(np.clip(e_obs, -6.0, 8.0))
                self.cerr.append((math.atan2(u_[1], u_[0]), e_obs))
                print("  contact %.1f mm %s than modelled (push direction %.0f deg)" % (
                    abs(e_obs), "earlier" if e_obs > 0 else "later", math.degrees(math.atan2(u_[1], u_[0]))))
            dpp = pred[:2] - old[:2]
            dpa = pose[:2] - old[:2]
            nn = float(dpp @ dpp)
            if nn > 16.0:
                ratio = float(dpa @ dpp) / nn
                self.gslide = float(np.clip(0.6 * self.gslide + 0.4 * ratio, 0.7, 2.5))
            self.pose = pose

    def verify(self):
        v = self.look()
        pr = self.pose - self.obj_corr
        pose, sc, kf = measure_object(v, self.tpl, self.H, pr)
        if sc < 0.6:
            p2, s2 = redetect_object(v, self.tpl, self.H, pr)
            if p2 is not None and s2 > sc:
                pose, sc = p2, s2
        if sc < 0.6:
            return None
        self.raw = pose.copy()
        pose = pose + self.obj_corr
        pose[2] = wrap(pose[2])
        self.pose = pose
        cov = coverage(self.tpl, pose, self.pick_goal(pose))
        print("verify: pose (%.1f, %.1f, %.1f) cov %.3f" % (pose[0], pose[1], math.degrees(pose[2]), cov))
        self.overlay(v, "final")
        return cov


SELFTEST = 0


def selftest(robot):
    win = make_win(0.0, 0.0, 110.0)
    x0, y0, W, Hh = win
    X, Y = np.meshgrid(x0 + G * np.arange(W), y0 + G * np.arange(Hh))
    m = ((np.abs(X) <= 60) & (Y >= 30) & (Y <= 60)) | ((np.abs(X) <= 15) & (Y >= -60) & (Y < 30))
    tpl = Template(m, win)
    set_finger_geometry(20.0)
    print("T template: centre (%.1f, %.1f) area %.0f rho %.1f c %.1f rmax %.1f samples %d" % (
        tpl.cx, tpl.cy, tpl.area, tpl.rho, math.sqrt(tpl.cls2), tpl.rmax, len(tpl.samples)))
    pose = np.array([0.0, -150.0, 0.0])
    lso = np.concatenate([np.linspace(W2, W2 + RPAR, 3), np.linspace(-W2 - RPAR, -W2, 3)])
    for ang in (0.0, 10.0, 20.0, 35.0):
        u = rot2(math.radians(ang)) @ np.array([0.0, -1.0])
        t = np.array([-u[1], u[0]])
        P0 = pose[:2] + 90.0 * (-u)   # well above the bar, centred on the centroid line
        for kc2 in (1.0, 6.0):
            t0 = time.time()
            kc, recs = simulate(tpl, pose, P0, u, lso, 120.0, 0.5, kc2, (W2, HALF_DEPTH))
            dt = time.time() - t0
            if kc is None or not recs:
                print("line push ang %.0f kc2 %.0f: no contact (%.3f s)" % (ang, kc2, dt))
                continue
            arr = np.array(recs)
            for tr in (kc + 5, kc + 15, kc + 30, kc + 60, arr[-1, 0]):
                j = int(np.clip(np.searchsorted(arr[:, 0], tr), 0, len(arr) - 1))
                print("line push ang %.0f kc2 %.0f: contact %.1f; at travel %.1f pose (%.1f, %.1f, %.1f deg) [%.3f s]"
                      % (ang, kc2, kc, arr[j, 0], arr[j, 1], arr[j, 2], math.degrees(arr[j, 3]), dt))
            kc, recs = simulate(tpl, pose, P0 + 40.0 * t, u, (-FH, FH), 120.0, 0.5, kc2)
            if recs:
                arr = np.array(recs)
                print("  point push off 40 ang %.0f kc2 %.0f: contact %.1f end pose (%.1f, %.1f, %.1f deg)" % (
                    ang, kc2, kc, arr[-1, 1], arr[-1, 2], math.degrees(arr[-1, 3])))
    rn = Runner(robot)
    rn.tpl = tpl
    rn.H = 20.0
    for kc2 in (1.0, 6.0):
        rn.kc2 = kc2
        for goal in ((0.0, 100.0, 0.0), (0.0, 0.0, 0.6), (40.0, -150.0, 1.2), (-150.0, -100.0, -2.5)):
            gp = np.array([pose[0] + goal[0], pose[1] + goal[1], goal[2]])
            for use_open in (False, True):
                rn.use_open = use_open
                t0 = time.time()
                pl = rn.plan(pose, gp)
                dt = time.time() - t0
                if pl is None:
                    print("plan kc2 %.0f goal %s open %s: none [%.2f s]" % (kc2, goal, use_open, dt))
                    continue
                print("plan kc2 %.0f goal %s open %s: %s %s u=(%.2f, %.2f) E0 %.1f -> %.1f [%.2f s]" % (
                    kc2, goal, use_open, pl["cfg"]["arm"], pl["kind"], pl["u"][0], pl["u"][1], pl["E0"], pl["pe"], dt))


def diag_perception(robot):
    global OBJ_SHIFT, MASK_SHIFT, OBJ_ZTOL
    rn = Runner(robot)
    rn.move_away("left")
    rn.move_away("right")
    v = rn.look()
    print("DIAG calib off", v.off.tolist())
    try:
        uv, dep = v.f.project(np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [0.0, 100.0, 0.0]]))
        print("DIAG project of (0,0,0),(100,0,0),(0,100,0):", np.round(np.asarray(uv, float), 3).tolist())
        for (uu, vv) in ((320, 240), (100, 300), (500, 200)):
            print("DIAG points[%d,%d] = %s; locate = %s" % (vv, uu, np.round(v.P[vv, uu], 2).tolist(),
                                                          str(np.round(v.f.locate(uu, vv), 2).tolist())))
    except Exception as e:
        print("DIAG proj test failed", repr(e))
    base = None
    for zt in (2.5, 1.5, 1.0):
        OBJ_ZTOL = zt
        for sh in ((0.0, 0.0), (-0.5, -0.5), (-0.25, -0.5), (0.0, -0.5), (0.25, -0.5)):
            OBJ_SHIFT = sh
            det = detect_object(v)
            if det is None:
                print("DIAG object ztol", zt, "shift", sh, "none")
                continue
            tpl, Hobj, nocc, occx = det
            print("DIAG object ztol %.1f shift %s: centre (%.2f, %.2f) area %.0f H %.1f" % (
                zt, sh, tpl.cx, tpl.cy, tpl.area, Hobj))
            if sh == (0.0, 0.0) and zt == 2.5:
                base = det
    OBJ_SHIFT = (0.0, 0.0)
    OBJ_ZTOL = 2.5
    if base is None:
        return
    tpl, Hobj, nocc, occx = base
    cands = mark_candidates(robot, v)
    for sh in ((0.0, 0.0), (0.001, 0.0), (-0.5, -0.5), (-0.75, -0.45), (-1.0, -0.5), (-0.75, -0.25)):
        MASK_SHIFT = sh
        goals = register_mark(v, tpl, Hobj, cands)
        seen = {}
        for g in goals:
            kind = g["name"].split(":")[0].split(">")[0]
            if seen.get(kind, 0) >= (3 if kind == "sam" else 1):
                continue
            seen[kind] = seen.get(kind, 0) + 1
            print("DIAG mark shift %s best %s: score %.3f ratio %.2f pose (%.2f, %.2f, %.2f deg)" % (
                sh, g["name"], g["score"], g["ratio"], g["pose"][0], g["pose"][1], math.degrees(g["pose"][2])))
    MASK_SHIFT = (0.0, 0.0)


def diag_wrist(robot):
    """Close looks at the object and at the mark with several pixel-lookup shifts (to compare with true poses)."""
    global OBJ_SHIFT, SAM_SHIFT, OBJ_ZTOL
    rn = Runner(robot)
    if not rn.perceive():
        return
    print("DIAG head object (%.2f, %.2f, %.2f) goal (%.2f, %.2f, %.2f)" % (
        rn.pose[0], rn.pose[1], math.degrees(rn.pose[2]), rn.goals[0]["pose"][0], rn.goals[0]["pose"][1],
        math.degrees(rn.goals[0]["pose"][2])))
    for what in ("object", "mark"):
        xy = rn.pose[:2] if what == "object" else rn.goals[0]["pose"][:2]
        wv, arm = rn.wrist_look(xy)
        if wv is None:
            print("DIAG wrist look at the", what, "failed")
            continue
        print("DIAG wrist %s camera eye %s fwd %s" % (what, np.round(wv.eye, 1).tolist(),
                                                     np.round(np.asarray(wv.f.R)[:, 2], 3).tolist()))
        if what == "object":
            for zt in (1.5, 2.5):
                OBJ_ZTOL = zt
                for sh in ((0.0, 0.0), (-0.5, -0.5), (0.0, -0.5), (-0.5, 0.0)):
                    OBJ_SHIFT = sh
                    p, sc, kf = measure_object(wv, rn.tpl, rn.H, rn.pose)
                    print("DIAG wrist object ztol %.1f shift %s: (%.2f, %.2f, %.2f) score %.3f known %.2f" % (
                        zt, sh, p[0], p[1], math.degrees(p[2]), sc, kf))
            OBJ_SHIFT = (0.0, -0.5)
            OBJ_ZTOL = 1.5
        else:
            cands = mark_candidates(robot, wv)
            for sh in ((0.0, 0.0), (-0.5, -0.5), (0.0, -0.5), (-0.5, 0.0), (0.001, 0.0)):
                SAM_SHIFT = sh
                gs = register_mark(wv, rn.tpl, rn.H, cands)
                n = 0
                for g in gs:
                    if not g["name"].startswith("sam") or n >= 2:
                        continue
                    n += 1
                    print("DIAG wrist mark shift %s %s: (%.2f, %.2f, %.2f) score %.3f" % (
                        sh, g["name"], g["pose"][0], g["pose"][1], math.degrees(g["pose"][2]), g["score"]))
            SAM_SHIFT = (-0.5, -0.5)
    rn.finish_all()


def run(robot, task):
    if SELFTEST == 3:
        diag_wrist(robot)
        return
    if SELFTEST == 2:
        diag_perception(robot)
        return
    if SELFTEST:
        selftest(robot)
        return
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
            if cov is None or cov >= 0.965:
                break
    try:
        rn.finish_all()
    except Exception as e:
        print("final finish error", repr(e))
