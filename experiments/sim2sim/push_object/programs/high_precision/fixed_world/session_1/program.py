import math
import numpy as np
import cv2

# ---------------------------------------------------------------- constants
G = 1.0                 # grid resolution, mm per cell
TIP_Z = 4.0             # lowest point of the fingers above the table while pushing
GAP = 10.0              # free travel before contact
CLEAR_MARGIN = 5.0      # clearance of the finger's footprint from the object when lowering
TRANSIT_CLEAR = 40.0    # lowest point of the gripper above the object's top in transit
XLIM = 200.0            # left arm works at x <= XLIM, right arm at x >= -XLIM
BASES = {"left": np.array([-300.0, -450.0]), "right": np.array([300.0, -450.0])}
PARK = {"left": (-380.0, -320.0, 260.0), "right": (380.0, -320.0, 260.0)}
DOWN = np.array([0.0, 0.0, -1.0])
SIMWHY = {"why": ""}
SAM_PROMPTS = ["letter", "letter shape", "flat colored shape on the table",
               "sticker", "painted marking on the table", "outline of a letter"]
# Pusher variants (closed gripper, fingers tilted towards the push so that the fingertip leads). The fingers
# taper towards their tips on every side (measured: width faces ~20 deg, outer faces ~17 deg), so tilted they
# are like a leaning inverted pyramid: the leading face leans back by `lean` mm per mm of height, the sides
# flare out by `flare` mm per mm, the back face leans back by `backr` mm per mm.
#   lat:   closing_dir across the push (the fingers' width faces lead)
#   along: closing_dir in the push's vertical plane (one finger's outer face leads)
# 'along' keeps the wrist camera beside the fingers (safe); with 'lat' the wrist may put its camera low behind
# the fingers (checked after the transit, from the measured closing_dir).
VARIANTS = [dict(kind="along", tilt=25.0, hs=2.5, hw=4.5, lean=0.14, flare=0.37, backr=0.9),
            dict(kind="along", tilt=30.0, hs=2.5, hw=4.5, lean=0.23, flare=0.37, backr=1.07),
            dict(kind="lat", tilt=30.0, hs=4.5, hw=3.5, lean=0.17, flare=0.30, backr=1.24),
            dict(kind="lat", tilt=35.0, hs=4.5, hw=3.5, lean=0.26, flare=0.30, backr=1.45)]
# conservative finger shape used by the planner (smallest lean, largest flare and back)
PLAN_FINGER = dict(hs=4.5, hw=4.5, lean=0.14, flare=0.37, backr=1.24)


def finger_guards(fg, Hobj):
    """Points (along u, across) relative to the fingertip's leading point, where the finger is at the height of
    the object's top and half-way up: none of them may be inside the object while pushing."""
    out = []
    htop = max(2.0, Hobj - TIP_Z - 1.0)
    # only the flared sides (the leading face is behind the tip and may lie flat against a face), up to the
    # object's top: in a concave corner they wedged against the rims and the finger rode up (practice C)
    for h in (htop, 0.5 * htop, 0.25 * htop):
        b = fg["lean"] * h + 1.5
        s = fg["hw"] + fg["flare"] * h
        depth = 2.0 * fg["hs"] + (fg["backr"] - fg["lean"]) * h
        for k in range(5):
            du = -b - depth * k / 4.0
            out.append((du, s))
            out.append((du, -s))
    return np.array(out, dtype=float)


def finger_footprint(fg, Hobj):
    """(back, half-width) of the finger's footprint below the object's top (+3 mm), from its leading point."""
    h = Hobj + 3.0 - TIP_Z
    return 2.0 * fg["hs"] + fg["backr"] * h, fg["hw"] + fg["flare"] * h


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
        # tight: cells just outside an edge facing the camera see the side face just below the top
        ins = fin & (np.abs(zp - Hh) < 1.3) & (dxy < 2.5)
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
        Ts = cv2.GaussianBlur(self.T, (0, 0), 1.5)
        self.gx = cv2.Sobel(Ts, cv2.CV_32F, 1, 0, ksize=3)
        self.gy = cv2.Sobel(Ts, cv2.CV_32F, 0, 1, ksize=3)
        self.make_contour()

    def normal_local(self, lx, ly):
        """Outward normal of the outline near the local point (lx, ly) (None if not near the outline)."""
        col = int(round(lx / G + self.ct))
        row = int(round(ly / G + self.ct))
        if not (1 <= col < self.S - 1 and 1 <= row < self.S - 1):
            return None
        g = np.array([self.gx[row, col], self.gy[row, col]], dtype=float)
        n = float(np.linalg.norm(g))
        if n < 1e-4:
            return None
        return -g / n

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


class ArrTpl:
    """A template given as an array in the frame of another template (e.g. the outline band of a mark)."""
    def __init__(self, tpl, T):
        self.T = T.astype(np.float32)
        self.ct = tpl.ct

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


def agree(A, M, K):
    """Fraction of the visible cells (K) whose label (M) the predicted footprint A explains."""
    k = float(K.sum())
    if k < 1.0:
        return 0.0
    a = A > 0.5
    m = M > 0.5
    kk = K > 0.5
    return 1.0 - float(((a ^ m) & kk).sum()) / k


def refine(tpl, M, K, win, pose, steps=None, score=iou):
    if steps is None:
        steps = ((3.0, 3.0), (1.5, 1.5), (0.75, 0.75), (0.35, 0.35), (0.2, 0.15))
    best = np.array(pose, dtype=float)
    bs = score(tpl.warp(best, win), M, K)
    for dp, dad in steps:
        da = math.radians(dad)
        moves = ((dp, 0, 0), (-dp, 0, 0), (0, dp, 0), (0, -dp, 0), (0, 0, da), (0, 0, -da))
        for it in range(25):
            improved = False
            for d in moves:
                cand = best + np.array(d)
                sc = score(tpl.warp(cand, win), M, K)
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


def colour_feats(rgb):
    f = np.asarray(rgb).astype(np.float32)
    S = f.sum(axis=-1) + 30.0
    return np.stack([f[..., 0] / S / 0.03, f[..., 1] / S / 0.03, np.log(S) / 0.35], axis=-1)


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


def reachable_xy(x, y, margin=0.0):
    d = min(math.hypot(x - b[0], y - b[1]) for b in BASES.values())
    return d < 600.0 - margin and -340.0 < y < 300.0 and abs(x) < 640.0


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
        if not reachable_xy(cen[0], cen[1]):
            continue
        win = make_win(cen[0], cen[1], tpl.rmax + 60.0)
        lab, known, robo = table_cells(view, win, pm, Hobj)
        lab = cv2.morphologyEx(lab.astype(np.uint8), cv2.MORPH_CLOSE, disk(2)) > 0
        raw = float(lab.sum())
        lab = fill_holes(lab)
        fillr = raw / max(1.0, float(lab.sum()))
        ratio = float(lab.sum()) * G * G / tpl.area
        if ratio < 0.3 or ratio > 2.2:
            continue
        M = lab.astype(np.float32)
        K = (known | lab).astype(np.float32)
        rows, cols = np.nonzero(lab)
        c = (win[0] + G * float(cols.mean()), win[1] + G * float(rows.mean()))
        angs = np.radians(np.arange(0.0, 360.0, 4.0))
        scs = np.array([iou(tpl.warp((c[0], c[1], a), win), M, K) for a in angs])
        results.append(dict(name=name, win=win, M=M, K=K, c=c, angs=angs, scs=scs, ratio=ratio, robo=robo,
                            fillr=fillr, pm=pm))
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
            goals.append(dict(score=sc, pose=pose, name=r["name"], win=r["win"], robo=r["robo"], ratio=r["ratio"],
                              fillr=r["fillr"], pm=r["pm"]))
    goals.sort(key=lambda g: -g["score"])
    return goals


def measure_object(view, tpl, Hobj, pred, full=False, alt=None):
    return measure_fused([view], tpl, Hobj, pred, full, alt)


def measure_fused(views, tpl, Hobj, pred, full=False, alt=None):
    """Object pose from one or more cameras: their cell maps of the object's top are merged."""
    win = make_win(pred[0], pred[1], tpl.rmax + 45.0)
    ins = known = None
    for view in views:
        i1, k1, o1 = obj_cells(view, Hobj, win)
        ins = i1 if ins is None else (ins | i1)
        known = k1 if known is None else (known | k1)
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
        if alt is not None:
            angs = np.concatenate([angs, alt + np.radians(np.arange(-30.0, 31.0, 3.0))])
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
def simulate(tpl, pose, P0, u, hw, travel, mu=0.4, guards=None, c2scale=1.0):
    """Quasi-static push of the object by a narrow face (centre P0, normal u, half-width hw). Stops where a guard
    point of the finger (its flared sides above the tip) would touch the object."""
    SIMWHY["why"] = "iter"
    x, y, th = float(pose[0]), float(pose[1]), float(pose[2])
    u = np.asarray(u, dtype=float)
    t = np.array([-u[1], u[0]])
    ls = np.linspace(-hw, hw, 5)
    ks = np.arange(0.0, 6.01, 0.5)
    P = np.array(P0, dtype=float)
    trav = 0.0
    kc = None
    recs = []
    cl2 = max(tpl.cls2, 1.0) * c2scale
    nit = 0
    while trav < travel - 1e-6 and nit < 400:
        nit += 1
        if guards is not None:
            gp = P[None, :] + guards[:, 0:1] * u[None, :] + guards[:, 1:2] * t[None, :]
            if tpl.inside_world(gp, (x, y, th)).any():
                SIMWHY["why"] = "guard"
                if kc is None:
                    return None, [], trav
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
            # contact normal: the object's face normal at the contact (into the object)
            cth, sth = math.cos(th), math.sin(th)
            nl = tpl.normal_local(cth * r[0] + sth * r[1], -sth * r[0] + cth * r[1])
            if nl is None:
                nin = u.copy()
            else:
                nin = -np.array([cth * nl[0] - sth * nl[1], sth * nl[0] + cth * nl[1]])
            un = float(u @ nin)
            if un < 0.3:
                SIMWHY["why"] = "grazing"
                break
            tn = np.array([-nin[1], nin[0]])
            A = np.eye(2) + np.outer(sp, sp) / cl2
            f = np.linalg.solve(A, u)
            fn = float(f @ nin)
            ft = float(f @ tn)
            if fn > 1e-9 and abs(ft) <= mu * fn:
                v = f
                w = float(sp @ f) / cl2
            else:
                fe = nin + math.copysign(mu, ft) * tn
                v = fe
                w = float(sp @ fe) / cl2
                vc = v + w * sp
                den = float(vc @ nin)
                if den < 1e-6:
                    SIMWHY["why"] = "den"
                    break
                v = v * (un / den)
                w = w * (un / den)
            vx, vy = float(v[0]), float(v[1])
        x += vx * e
        y += vy * e
        th += w * e
        P = P + adv * u
        trav += adv
        recs.append((trav, x, y, th))
    return kc, recs, trav


def variant_geom(vr, u):
    """Gripper orientation for a push along u; TCP height and the lead point's offset ahead of the TCP."""
    tr = math.radians(vr["tilt"])
    sn, cs = math.sin(tr), math.cos(tr)
    hs = vr["hs"]
    a = np.array([u[0] * sn, u[1] * sn, -cs])
    if vr["kind"] == "lat":
        c = np.array([-u[1], u[0], 0.0])
    else:
        c = np.array([u[0] * cs, u[1] * cs, sn])
    drop = 13.0 * cs + hs * sn
    doff = 13.0 * sn + hs * cs - 1.0
    return a, c, drop, doff


POLE = (-58.0, 58.0, -523.0, -422.0)    # the head camera's pole (x -28..28, y -493..-452) + 30 mm


def seg_hits_box(a, b, box):
    x0, x1, y0, y1 = box
    for t in np.linspace(0.0, 1.0, 25):
        q = a + t * (b - a)
        if x0 <= q[0] <= x1 and y0 <= q[1] <= y1:
            return True
    return False


def pole_ok(arm, p, u):
    """The arm's links (base to the tool, and base to the wrist ~110 mm behind the tool) must not cross the
    camera's pole (practice and target: transits stopped against it)."""
    b = BASES[arm]
    p = np.asarray(p[:2], dtype=float)
    w = p - 110.0 * np.asarray(u, dtype=float)
    return not (seg_hits_box(b, p, POLE) or seg_hits_box(b, w, POLE))


def reach_ok(arm, p, u, margin=15.0):
    """Measured reach of a tilted pushing gripper near the table: ~590 mm from the arm's base pushing away
    from it, ~530 sideways, ~490 pushing towards it."""
    if arm == "left" and p[0] > XLIM:
        return False
    if arm == "right" and p[0] < -XLIM:
        return False
    if not pole_ok(arm, p, u):
        return False
    d = np.asarray(p[:2], dtype=float) - BASES[arm]
    r = float(np.linalg.norm(d))
    if r < 225.0:     # cramped arm: joint moves from there swept low (practice s10: flipped the object),
        return False  # descents there were refused
    u = np.asarray(u, dtype=float)
    cp = float(d @ u) / r
    rmax = 530.0 + (55.0 if cp >= 0.0 else 45.0) * cp
    # pushing sideways or back at far reach may contort the arm (its forearm came down to the table at 490
    # mm in practice): checked on the head camera after the transit; keep a margin here
    if cp < 0.5:
        rmax = min(rmax, 485.0)
    return r <= rmax - margin


def footprint_clear(tpl, pose, P0, u, back, halfw, margin):
    t = np.array([-u[1], u[0]])
    us = np.arange(-back, 0.01, 2.0)
    ls = np.arange(-halfw, halfw + 0.01, 2.0)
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
        self.beta = 1.0
        self.last_view = None
        self.ydead = None
        self.rdead = None
        self.low_at = (0.0, 0.0, 0.0)
        self.low_over_obj = False
        self.inspected = 0
        self.resets = {}
        self.c2s = 1.6      # objects turned ~2x less than the plain model predicted in practice; learnt online
        self.refined_mid = False
        self.last_views = None
        self.mark_feats = None
        self.table_feats = None
        self.cam_model = None
        self.goal_terms = "head"
        self.insp_cov = None
        self.bad = set()
        self.tpl = None
        self.H = None
        self.goals = []
        self.pose = None
        self.nshow = 0
        self.pref = {"left": 0, "right": 0}

    # ---- basics
    def tleft(self):
        try:
            return 100.0 - float(self.r.time_s())
        except Exception:
            return 0.0

    def reserve(self, busy=None):
        """Robot time needed to finish (lift, open, home) with the arms as they are (or `busy` in use)."""
        t = 1.0
        for arm in ("left", "right"):
            if self.mode[arm] == "free" or arm == busy:
                t += 5.5
            elif self.mode[arm] == "parked":
                t += 2.3
            if self.closed[arm] or arm == busy:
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

    def safe_z(self):
        return (self.H if self.H is not None else 40.0) + TRANSIT_CLEAR + 30.0

    # ---- arm management
    def lift(self, arm, z=None):
        """Straight up; if the arm cannot (far reach: practice s23 got stuck low and then opened its gripper
        beside the object), back off along the fingers' lean and towards the base first, then up."""
        p, st = self.tcp(arm)
        z = self.safe_z() if z is None else z
        if p[2] >= z - 3.0:
            return True
        a, c = st["approach_dir"], st["closing_dir"]
        r = self.mv(arm, (p[0], p[1], z), a, c)
        if r.get("moved", False):
            return True
        ah = np.array([a[0], a[1]], dtype=float)
        dirs = []
        if np.linalg.norm(ah) > 0.1:
            dirs.append(-unit(ah))
        dirs.append(unit(BASES[arm] - p[:2]))
        for d in dirs:
            for step in (25.0, 60.0, 100.0):
                q = p[:2] + step * d
                r1 = self.mv(arm, (q[0], q[1], p[2] + 8.0), a, c)
                if not r1.get("moved", False):
                    continue
                p2, st2 = self.tcp(arm)
                r2 = self.mv(arm, (p2[0], p2[1], z), a, c)
                if r2.get("moved", False):
                    print("  lifted after backing off %.0f mm" % step)
                    return True
                p, st = p2, st2
        r = self.mv(arm, (p[0], p[1], z), DOWN, (-ah[1], ah[0], 0.0) if np.linalg.norm(ah) > 0.1 else (1, 0, 0))
        if r.get("moved", False):
            return True
        print("  WARNING could not lift", arm)
        return False

    def park(self, arm):
        if self.mode[arm] == "free":
            self.lift(arm, 200.0)
        q = PARK[arm]
        for c in ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0)):
            r = self.mv(arm, q, DOWN, c)
            if r.get("moved", False):
                self.mode[arm] = "parked"
                return True
        p, st = self.tcp(arm)
        r = self.mv(arm, (p[0], p[1], 260.0), st["approach_dir"], st["closing_dir"])
        r = self.mv(arm, q, DOWN, (0.0, 1.0, 0.0))
        if r.get("moved", False):
            self.mode[arm] = "parked"
            return True
        print("could not park", arm)
        return False

    def activate(self, arm):
        other = "right" if arm == "left" else "left"
        if self.mode[other] == "free":
            self.park(other)
        if self.mode[arm] == "home":
            self.park(arm)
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
                p, st = self.tcp(arm)
                bk = p.copy()
                # step back from the object, then straight up
                try:
                    a = np.asarray(st["approach_dir"], dtype=float)
                    h = np.array([a[0], a[1]])
                    if np.linalg.norm(h) > 0.2 and p[2] < 60.0:
                        bk[:2] = p[:2] - 4.0 * unit(h)
                        self.mv(arm, bk, st["approach_dir"], st["closing_dir"])
                except Exception as e:
                    print("step back failed", e)
                self.lift(arm, 200.0)
                # home is a joint move: from beside the object its fingers swept down through it (practice):
                # go to the park pose (high, near the arm's base) first
                if not self.park(arm):
                    self.lift(arm, 260.0)
        for arm in ("left", "right"):
            if self.closed[arm]:
                try:
                    self.r.set_gripper(arm, 88.0)
                except Exception as e:
                    print("gripper error", e)
                self.closed[arm] = False
        for arm in ("left", "right"):
            if self.mode[arm] != "home":
                # the hand only has to be back at its start pose: a Cartesian move there from the park pose
                # (home() turns every joint back to zero; after many curved moves the joints can be wound up
                # and it swung the arm behind the robot and below the table in practice)
                self.safe_home(arm)
                self.mode[arm] = "home"

    def safe_home(self, arm):
        """home() from the park pose; if it stops short (from another joint branch it swept the arm through
        the table once in practice), back to the park pose, up high, and again."""
        try:
            r = self.r.home(arm)
            if not isinstance(r, dict) or r.get("done", True):
                return True
            print("  home stopped:", r.get("why", ""))
            self.mv(arm, PARK[arm], DOWN, (0.0, 1.0, 0.0))
            p, st = self.tcp(arm)
            for z in (400.0, 340.0):
                r = self.mv(arm, (p[0], p[1], z), st["approach_dir"], st["closing_dir"])
                if r.get("moved", False):
                    break
            r = self.r.home(arm)
            return not isinstance(r, dict) or r.get("done", True)
        except Exception as e:
            print("home error", e)
            return False

    # ---- perception
    def perceive(self):
        self.park("left")
        self.park("right")
        det = None
        goals = []
        v = self.look()
        det = detect_object(v)
        if det is None:
            print("perception failed: no object")
            return False
        tpl, Hobj, nocc, occx = det
        cands = mark_candidates(self.r, v)
        print("mark candidates:", len(cands))
        goals = register_mark(v, tpl, Hobj, cands)
        if not goals:
            print("perception failed: no mark")
            return False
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
        # colour samples of the mark (its own pixels) and of the bare table, for re-fitting the goal later
        try:
            fe = colour_feats(v.rgb)
            mpx = fe[best["pm"]]
            rng = np.random.default_rng(0)
            if len(mpx) > 400:
                mpx = mpx[rng.choice(len(mpx), 400, replace=False)]
            with np.errstate(invalid="ignore"):
                flat = table_region(v, -390.0) & (np.abs(v.Z) < 2.5)
                raised = v.fin & (v.Z > 2.5)
            far = flat & ~(cv2.dilate(raised.astype(np.uint8), disk(5)) > 0) & ~(
                cv2.dilate(best["pm"].astype(np.uint8), disk(8)) > 0)
            tpx = fe[far]
            if len(tpx) > 600:
                tpx = tpx[rng.choice(len(tpx), 600, replace=False)]
            self.mark_feats = mpx
            self.table_feats = tpx
        except Exception as e:
            print("colour samples failed", e)
        self.overlay(v, "initial detection")
        return True

    def mark_cells(self, view, gp, win):
        """(mark cells, table-visible cells) in the window from one view, by colour against the samples."""
        tpl = self.tpl
        Z = view.Z
        P = view.P
        with np.errstate(invalid="ignore"):
            flat = table_region(view, -390.0) & (np.abs(Z) < 2.5)
            raised = view.fin & (Z > 2.5)
            dgoal = np.hypot(P[..., 0] - gp[0], P[..., 1] - gp[1])
        # only one pixel around the object is left out: the mark's visible slivers are that thin
        objd = cv2.dilate(raised.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        base = flat & ~objd
        with np.errstate(invalid="ignore"):
            near = base & (dgoal < tpl.rmax + 30.0)
        vv, uu = np.nonzero(near)
        mk = np.zeros(Z.shape, dtype=bool)
        if len(vv) > 0:
            fe = colour_feats(view.rgb[vv, uu])
            dm = np.full(len(fe), 1e9)
            dt = np.full(len(fe), 1e9)
            for i0 in range(0, len(self.mark_feats), 100):
                d = ((fe[:, None, :] - self.mark_feats[None, i0:i0 + 100, :]) ** 2).sum(axis=2)
                dm = np.minimum(dm, d.min(axis=1))
            for i0 in range(0, len(self.table_feats), 100):
                d = ((fe[:, None, :] - self.table_feats[None, i0:i0 + 100, :]) ** 2).sum(axis=2)
                dt = np.minimum(dt, d.min(axis=1))
            mk[vv, uu] = (dm < dt) & (dm < 2.0)
        lab, known, robo = table_cells(view, win, mk)
        return lab, known, int(mk.sum())

    def refine_goal(self, views, max_move=4.0):
        """Re-fit the goal to the mark pixels still visible around the object (cells hidden by the object or
        the arms are left out). Returns True if the goal moved."""
        tpl = self.tpl
        if self.mark_feats is None or self.table_feats is None:
            return False
        if not isinstance(views, (list, tuple)):
            views = [views]
        gi = None
        best = None
        for i, g in enumerate(self.goals):
            e = pose_err(tpl, self.pose, g["pose"])
            if best is None or e < best:
                best, gi = e, i
        g = self.goals[gi]
        gp = np.array(g["pose"], dtype=float)
        win = make_win(gp[0], gp[1], tpl.rmax + 30.0)
        lab = known = None
        npx = 0
        for view in views:
            l1, k1, n1 = self.mark_cells(view, gp, win)
            npx += n1
            lab = l1 if lab is None else (lab | l1)
            known = k1 if known is None else (known | k1)
        # leave out the object's own footprint (holes in it show the mark beneath, which the hole-less
        # templates cannot explain)
        own = tpl.warp(self.pose, win) > 0.2
        own = cv2.dilate(own.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        lab = lab & ~own
        known = known & ~own
        M = lab.astype(np.float32)
        K = known.astype(np.float32)
        T = tpl
        if g.get("fillr", 1.0) < 0.6:
            # outlined mark: compare with its band only
            L = max(1.0, float(len(tpl.outline)) * G)
            band = float(np.clip(g["fillr"] * tpl.area / L, 3.0, 10.0))
            er = cv2.erode(tpl.Tb.astype(np.uint8), disk(band / G)) > 0
            T = ArrTpl(tpl, tpl.Tb & ~er)
        pred = T.warp(gp, win) > 0.5
        vis = float((pred & known).sum())
        print("refine goal (%d views): mark px %d, lab cells %d, known %d, pred %d, pred&lab %d" % (
            len(views), npx, int(lab.sum()), int(known.sum()), int(pred.sum()), int((pred & lab).sum())))
        nlab = float(lab.sum())
        if nlab < 80.0:
            # (with little mark seen, a fit would just hide the predicted mark under the object)
            print("refine goal: mark hardly visible (%.0f cells)" % nlab)
            return False
        s0 = iou(T.warp(gp, win), M, K)
        newp, s1 = refine(T, M, K, win, gp, steps=((1.5, 1.5), (0.75, 0.75), (0.35, 0.35), (0.2, 0.15)))
        dpos = math.hypot(newp[0] - gp[0], newp[1] - gp[1])
        dang = abs(wrap(newp[2] - gp[2]))
        expl = float(((T.warp(newp, win) > 0.5) & lab).sum()) / nlab
        print("refine goal: visible %.0f cells, score %.3f -> %.3f, moved %.1f mm %.1f deg, explains %.2f" % (
            vis, s0, s1, dpos, math.degrees(dang), expl))
        if s1 > s0 + 0.1 and s1 >= 0.3 and dpos < max_move and dang < math.radians(4.0) and expl >= 0.6:
            for g2 in self.goals:
                # symmetric copies move with it
                if g2 is not g and abs(wrap(g2["pose"][2] - gp[2])) > math.radians(30.0):
                    d = np.array(newp) - gp
                    g2["pose"] = np.array([g2["pose"][0] + d[0], g2["pose"][1] + d[1], wrap(g2["pose"][2] + d[2])])
            g["pose"] = np.array([newp[0], newp[1], wrap(newp[2])])
            return dpos > 0.3 or dang > math.radians(0.3)
        return False

    def learn_cam(self, arm, f):
        """The wrist camera's eye offset and optical axis in the gripper's frame (approach, closing, a x c)."""
        try:
            st = self.r.state(arm)
            p = np.asarray(st["tcp_mm"], dtype=float)
            a = unit(st["approach_dir"])
            c = unit(st["closing_dir"])
            w = np.cross(a, c)
            B = np.stack([a, c, w], axis=1)
            eye = np.asarray(f.eye, dtype=float).reshape(3)
            ax = np.asarray(f.R, dtype=float)[:, 2]
            self.cam_model = (B.T @ (eye - p), B.T @ ax)
        except Exception as e:
            print("learn cam failed", e)

    def inspect_pose(self, arm, g, eye_z=280.0):
        """Gripper pose (pointing down) from which the wrist camera's axis hits the goal, nearest the base.
        The wrist takes the closing direction's sign nearer its present one (that decides the camera's side)."""
        if self.cam_model is None:
            return None
        E, A = self.cam_model
        a = np.array([0.0, 0.0, -1.0])
        try:
            ccur = np.asarray(self.r.state(arm)["closing_dir"], dtype=float)
        except Exception:
            ccur = None
        best = None
        for k in range(12):
            ang = 2.0 * math.pi * k / 12.0
            c = np.array([math.cos(ang), math.sin(ang), 0.0])
            if ccur is not None:
                d = float(c @ ccur)
                if abs(d) < 0.25:
                    continue
                if d < 0.0:
                    c = -c
            w = np.cross(a, c)
            off = E[0] * a + E[1] * c + E[2] * w
            ax = A[0] * a + A[1] * c + A[2] * w
            if ax[2] > -0.3:
                continue
            t = -eye_z / ax[2]
            hit_from_eye = t * ax
            p = np.array([g[0], g[1], 0.0]) - hit_from_eye - off
            p[2] = eye_z - off[2]
            r = float(np.linalg.norm(p[:2] - BASES[arm]))
            if not pole_ok(arm, p[:2], unit(np.array([g[0], g[1]]) - p[:2])):
                continue
            if best is None or r < best[0]:
                best = (r, p, c)
        return best

    def inspect(self, arm):
        """Look at the goal from above with `arm`'s wrist camera (about 0.7 mm a pixel): refine the goal from
        the visible mark and re-measure the object. Returns the coverage, or None."""
        g = self.pick_goal(self.pose)
        name = arm + "_wrist"
        a = (0.0, 0.0, -1.0)
        c = (1.0, 0.0, 0.0)
        self.lift(arm, 200.0)
        planned = self.inspect_pose(arm, g)
        f = None
        if self.cam_model is not None:
            print("inspect: camera model eye %s axis %s; planned %s" % (
                np.round(self.cam_model[0], 1), np.round(self.cam_model[1], 2),
                None if planned is None else "r %.0f tcp %s c %s" % (planned[0], np.round(planned[1], 0),
                                                                      np.round(planned[2], 2))))
        if planned is not None and planned[0] < 470.0:
            r0, p0, c0 = planned
            r = self.mv(arm, p0, a, c0)
            if r.get("moved", False):
                self.mode[arm] = "free"
                f = True
                p, st = self.tcp(arm)
                cc = np.asarray(st["closing_dir"], dtype=float)
                if float(cc @ c0) < 0.0:
                    # the wrist took the other sign: plan again for the closing direction it has
                    E, A = self.cam_model
                    aa = np.array(a)
                    w = np.cross(aa, cc)
                    off = E[0] * aa + E[1] * cc + E[2] * w
                    ax = A[0] * aa + A[1] * cc + A[2] * w
                    if ax[2] < -0.3:
                        eye_z = p[2] + off[2]
                        q = np.array([g[0], g[1], 0.0]) - (-eye_z / ax[2]) * ax - off
                        self.mv(arm, (q[0], q[1], p[2]), a, cc)
                c = tuple(cc)
        R = rot2(g[2])
        ring = self.tpl.outline[::8] @ R.T + np.array([g[0], g[1]])
        ring3 = np.concatenate([ring, np.zeros((len(ring), 1))], axis=1)

        def in_view(f, margin):
            uv, dep = f.project(ring3)
            uv = np.asarray(uv, dtype=float).reshape(-1, 2)
            return bool(np.all(np.isfinite(uv)) and np.all(uv[:, 0] > margin) and np.all(uv[:, 0] < 640 - margin)
                        and np.all(uv[:, 1] > margin) and np.all(uv[:, 1] < 480 - margin))

        if f is True:
            try:
                f = self.r.look([name])[name]
            except Exception as e:
                print("inspect look failed", e)
                f = None
        else:
            f = None
            for z in (260.0, 220.0, 180.0):
                r = self.mv(arm, (g[0], g[1], z), a, c)
                if not r.get("moved", False):
                    continue
                self.mode[arm] = "free"
                try:
                    f = self.r.look([name])[name]
                except Exception as e:
                    print("inspect look failed", e)
                break
        if f is None:
            print("inspect: no view")
            return None
        self.learn_cam(arm, f)
        if not in_view(f, 15):
            # centre the camera's view on the goal
            eye = np.asarray(f.eye, dtype=float).reshape(3)
            ax = np.asarray(f.R, dtype=float)[:, 2]
            if ax[2] < -0.2:
                hit = eye[:2] + (-eye[2] / ax[2]) * ax[:2]
                o = hit - np.array([g[0], g[1]])
                p, st = self.tcp(arm)
                for frac in (1.0, 0.6):
                    r = self.mv(arm, (p[0] - frac * o[0], p[1] - frac * o[1], p[2]), st["approach_dir"],
                                st["closing_dir"])
                    if r.get("moved", False):
                        break
                if not r.get("moved", False):
                    print("inspect: could not centre the camera (offset %.0f, %.0f)" % (o[0], o[1]))
            f = self.r.look([name])[name]
            if not in_view(f, 0):
                print("inspect: goal not in the wrist camera's view")
                return None
        try:
            fr = self.r.look(["head", name])
            views = {n: View(fr[n]) for n in ("head", name) if n in fr}
        except Exception as e:
            print("inspect look failed", e)
            return None
        # The head and the wrist camera see the object with different small biases (~1-2 mm, practice truth):
        # the object and the goal must come from the same camera. The goal comes from the head unless it has
        # been re-fitted in a wrist view; then the wrist's object pose is used.
        pw, sw, kw = measure_fused([views[name]], self.tpl, self.H, self.pose)
        ph, sh, kh = measure_fused([views["head"]], self.tpl, self.H, self.pose) if "head" in views else (None, 0, 0)
        if ph is None or sh < 0.75 or kh < 0.6:
            ph = self.pose
        print("inspect: object wrist (%.1f, %.1f, %.1f) score %.2f known %.2f; head (%.1f, %.1f, %.1f)" % (
            pw[0], pw[1], math.degrees(pw[2]), sw, kw, ph[0], ph[1], math.degrees(ph[2])))
        wrist_ok = sw >= 0.75 and kw >= 0.7
        if wrist_ok:
            try:
                saved_goals = [np.array(gg["pose"], dtype=float) for gg in self.goals]
                self.pose = pw
                if self.refine_goal([views[name]]):
                    self.goal_terms = "wrist"
                    print("inspect: goal re-fitted in the wrist's view")
            except Exception as e:
                print("refine goal error", repr(e))
                for gg, sp in zip(self.goals, saved_goals):
                    gg["pose"] = sp
        self.pose = pw if (self.goal_terms == "wrist" and wrist_ok) else ph
        g = self.pick_goal(self.pose)
        cov = coverage(self.tpl, self.pose, g)
        self.insp_cov = cov
        print("inspect: goal (%.1f, %.1f, %.1f) cov %.3f [%s terms]" % (g[0], g[1], math.degrees(g[2]), cov,
                                                                     self.goal_terms))
        self.overlay(views[name], "inspect")
        return cov

    def pick_goal(self, pose):
        best = None
        for g in self.goals:
            e = pose_err(self.tpl, pose, g["pose"])
            if best is None or e < best[0]:
                best = (e, g["pose"])
        return best[1]

    def look_views(self):
        names = ["head"] + [a + "_wrist" for a in ("left", "right") if self.mode[a] == "free"]
        try:
            fr = self.r.look(names)
        except Exception:
            fr = self.r.look()
        out = {}
        for n in names:
            if n in fr:
                try:
                    out[n] = View(fr[n])
                except Exception as e:
                    print("view error", n, e)
                if n.endswith("_wrist") and self.cam_model is None:
                    self.learn_cam(n.replace("_wrist", ""), fr[n])
        return out

    def measure_views(self, views, pred, alt=None, only=None):
        names = [n for n in views if only is None or n in only]
        if not names:
            return np.array(pred, dtype=float), 0.0, 0.0, None
        pose, sc, kf = measure_fused([views[n] for n in names], self.tpl, self.H, pred, alt=alt)
        name = "+".join(n.replace("_wrist", "") for n in names)
        if sc < 0.6 and "head" in views:
            p2, s2 = redetect_object(views["head"], self.tpl, self.H, pred)
            if p2 is not None and s2 > sc:
                pose, sc = p2, s2
        return pose, sc, kf, name

    def observe(self, pred, need_known=0.6, alt=None):
        pose, sc, kf, name = np.array(pred, dtype=float), 0.0, 0.0, None
        for attempt in range(3):
            views = self.look_views()
            pose, sc, kf, name = self.measure_views(views, pred, alt)
            if sc >= 0.6 and kf >= need_known:
                break
            if sc >= 0.6 and self.tleft() < self.reserve() + 10.0:
                break     # no time to move the arms out of the view: make do
            print("  view poor (score %.2f, known %.2f, %s): moving arms away" % (sc, kf, name))
            moved = False
            for arm in ("left", "right"):
                if self.mode[arm] == "free":
                    self.park(arm)
                    moved = True
            if not moved:
                break
        if sc >= 0.6:
            for k in range(5):
                try:
                    self.r.wait(0.1 if k == 0 else 0.25)
                except Exception:
                    break
                views = self.look_views()
                p2, s2, k2, n2 = self.measure_views(views, pose)
                if s2 < 0.5:
                    break
                still = (math.hypot(p2[0] - pose[0], p2[1] - pose[1]) < 0.6
                         and abs(wrap(p2[2] - pose[2])) < math.radians(0.5))
                pose, sc = p2, s2
                if still:
                    break
        self.last_view = name
        self.last_views = views
        return pose, sc

    # ---- planning
    def ymin_of(self, poses):
        """Lowest y of the object's outline at each pose (N x 3)."""
        o = self.tpl.outline[::4]
        if len(o) == 0:
            return poses[:, 1] - self.tpl.rmax
        c = np.cos(poses[:, 2])[:, None]
        s = np.sin(poses[:, 2])[:, None]
        ys = poses[:, 1][:, None] + s * o[None, :, 0] + c * o[None, :, 1]
        return ys.min(axis=1)

    def far_of(self, poses):
        """Farthest outline point of the object from the nearer arm base, at each pose (N x 3)."""
        o = self.tpl.outline[::4]
        c = np.cos(poses[:, 2])[:, None]
        s = np.sin(poses[:, 2])[:, None]
        xs = poses[:, 0][:, None] + c * o[None, :, 0] - s * o[None, :, 1]
        ys = poses[:, 1][:, None] + s * o[None, :, 0] + c * o[None, :, 1]
        dl = np.hypot(xs - BASES["left"][0], ys - BASES["left"][1])
        dr = np.hypot(xs - BASES["right"][0], ys - BASES["right"][1])
        return np.minimum(dl, dr).max(axis=1)

    def edge_pen(self, poses):
        """Keep the object out of places it cannot be pushed back from: the strip along the robot's edge, and
        beyond the arms' reach for pushes towards the robot (unless the goal is there)."""
        poses = np.asarray(poses, dtype=float)
        if self.ydead is None:
            g = np.array([self.goals[0]["pose"]])
            self.ydead = min(-375.0, float(self.ymin_of(g)[0]) - 8.0)
            self.rdead = max(470.0, float(self.far_of(g)[0]) + 8.0)
        return (np.maximum(0.0, self.ydead - self.ymin_of(poses))
                + np.maximum(0.0, self.far_of(poses) - self.rdead))

    def time_est(self, arm, tcp0, D, cur):
        other = "right" if arm == "left" else "left"
        t = 0.0
        if self.mode[other] == "free":
            t += 1.5
        if self.mode[arm] == "home":
            t += 1.5
            start = np.array(PARK[arm][:2])
        else:
            start = cur[arm]
        if not self.closed[arm]:
            t += 0.9
        if arm != self.last_arm:
            t += 0.5
        t += float(np.linalg.norm(tcp0 - start)) / 200.0 + 1.0
        t += D / 50.0 * (1.6 if self.heavy else 1.0)
        return t

    def plan(self, pose, goal, exclude=(), gain=0.97):
        tpl = self.tpl
        E0 = pose_err(tpl, pose, goal)
        R = rot2(pose[2])
        c = np.array([pose[0], pose[1]])
        gvec = np.array([goal[0] - pose[0], goal[1] - pose[1]])
        gd = float(np.linalg.norm(gvec))
        rot_mm = tpl.rho * abs(wrap(goal[2] - pose[2]))
        travel = GAP + min(120.0, 1.4 * E0 + 12.0)
        wt = 0.03 * E0 + 0.1
        cur = {}
        for arm in ("left", "right"):
            try:
                cur[arm] = self.tcp(arm)[0][:2]
            except Exception:
                cur[arm] = np.array(PARK[arm][:2])
        cands = []
        pen0 = float(self.edge_pen(np.array([pose]))[0])
        back, halfw = finger_footprint(PLAN_FINGER, self.H)
        guards = finger_guards(PLAN_FINGER, self.H)
        for si, (b, n) in enumerate(tpl.samples):
            bw = c + R @ b
            un = -(R @ n)
            for dang in (0.0, -15.0, 15.0):
                u = rot2(math.radians(dang)) @ un
                if (si, dang) in exclude:
                    continue
                if rot_mm < 0.3 * E0 and gd > 1e-6 and float(u @ gvec) / gd < 0.2:
                    continue
                P0 = bw - GAP * u
                # finger footprint behind the contact point must be clear
                if not footprint_clear(tpl, pose, P0, u, back, halfw, 3.0):
                    continue
                arms = []
                for arm in ("left", "right"):
                    tcp0 = P0 - 7.0 * u
                    if reach_ok(arm, tcp0, u, 5.0) and not self.place_banned(arm, P0, u):
                        arms.append(arm)
                if not arms:
                    continue
                kc, recs, tstop = simulate(tpl, pose, P0, u, 4.0, travel, guards=guards, c2scale=self.c2s)
                swhy = SIMWHY["why"]
                if kc is None or not recs:
                    continue
                safe = tstop - 1.5 if tstop < travel - 0.5 else 1e9
                arr0 = np.array(recs)
                arr0 = arr0[arr0[:, 0] <= safe]
                if len(arr0) == 0:
                    continue
                for arm in arms:
                    # the push may only go as far as the arm reaches
                    smax = kc
                    for s in np.arange(kc, float(arr0[-1, 0]) + 0.01, 5.0):
                        # (25 mm inside the limit: at the limit the arm could not lift away afterwards)
                        if not reach_ok(arm, P0 - 7.0 * u + s * u, u, 25.0):
                            break
                        smax = s
                    arr = arr0[arr0[:, 0] <= smax + 1e-6]
                    if len(arr) == 0:
                        continue
                    dx = arr[:, 1] - goal[0]
                    dy = arr[:, 2] - goal[1]
                    da = (arr[:, 3] - goal[2] + math.pi) % (2.0 * math.pi) - math.pi
                    errs = np.sqrt(dx * dx + dy * dy + (tpl.rho * da) ** 2)
                    # keep the object out of the strip along the robot's edge (it cannot be pushed out of there)
                    errs = errs + self.edge_pen(arr[:, 1:4])
                    keff = arr[:, 0] - kc
                    j = int(np.argmin(errs + 0.01 * keff))
                    if keff[j] < 0.4:
                        continue
                    pe = float(errs[j])
                    if pe > gain * (E0 + pen0) - 0.05:
                        continue
                    tt = self.time_est(arm, P0 - 7.0 * u, float(arr[j, 0]), cur)
                    sc = pe + wt * tt
                    why = "end" if tstop >= travel - 0.5 else swhy
                    cands.append(dict(score=sc, arm=arm, P0=P0, u=u, kc=kc, ktot=float(arr[j, 0]),
                                      pe=pe, recs=arr, E0=E0, key=(si, dang), safe=min(safe, smax),
                                      why="%s/%.0f" % (why, tstop)))
        cands.sort(key=lambda d: d["score"])
        return cands

    # ---- execution
    def chunk_push(self, arm, tcp0, u, pos, D, tz, a, c):
        """After a contact stop (an impact or a heavy object): steps that stop on contact, then free steps
        if those make no progress."""
        n = 0
        stalls = 0
        stuck = 0
        while pos < D - 0.3 and n < 40:
            n += 1
            if self.tleft() < self.reserve() + 1.0:
                break
            soc = stalls < 2
            nxt = min(D, pos + (4.0 if soc else 3.0))
            q = tcp0 + nxt * u
            r = self.mv(arm, (q[0], q[1], tz), a, c, soc)
            p, st = self.tcp(arm)
            newpos = float((p[:2] - tcp0) @ u)
            if p[2] > tz + 2.5:
                print("  WARNING ride-up in steps: z %.1f (target %.1f) force %s" % (p[2], tz, st.get("force_n")))
                break
            if newpos < pos + 0.5:
                stalls += 1
                stuck += 1
                if stalls == 2:
                    print("  heavy: free steps")
                    self.heavy = True
                if stuck >= 4:
                    # held by something (target: 60 steps without progress near the camera's stand)
                    print("  push makes no progress: giving up here")
                    self.ban_place(arm, tcp0, u)
                    break
            else:
                stuck = 0
            pos = max(pos, newpos)
            if "short" in str(r.get("why", "")):
                print("  push held up")
                break

    def arm_low(self, arm, tcp, lower):
        """Lowest point of the arm's links (head camera, not the fingers or the object), as it would be after
        lowering the arm by `lower` mm. Looking takes no robot time."""
        try:
            fr = self.r.look(["head"])
            P = np.asarray(fr["head"].points(), dtype=float).reshape(-1, 3)
        except Exception as e:
            print("arm_low look failed", e)
            return 99.0
        with np.errstate(invalid="ignore"):
            P = P[np.isfinite(P[:, 2]) & (P[:, 2] > 3.0) & (P[:, 1] > -330.0)]
        if len(P) == 0:
            return 99.0
        b = BASES[arm]
        t2 = np.asarray(tcp[:2], dtype=float)
        seg = t2 - b
        L2 = float(seg @ seg)
        s = np.clip(((P[:, :2] - b) @ seg) / max(L2, 1.0), 0.0, 1.0)
        dseg = np.linalg.norm(P[:, :2] - (b[None, :] + s[:, None] * seg[None, :]), axis=1)
        dtcp = np.linalg.norm(P[:, :2] - t2[None, :], axis=1)
        m = (dseg < 120.0) & (dtcp > 80.0)
        over = np.zeros(len(P), dtype=bool)
        if self.tpl is not None and self.pose is not None:
            m &= ~self.tpl.inside_world(P[:, :2], self.pose, dil=15.0)
            over = self.tpl.inside_world(P[:, :2], self.pose, dil=30.0)
        if not m.any():
            return 99.0
        # links nearer the shoulder come down less than the tool when it is lowered
        rt = max(1.0, float(np.linalg.norm(seg)))
        frac = np.clip(np.linalg.norm(P[:, :2] - b[None, :], axis=1) / rt, 0.3, 1.0)
        zp = P[:, 2] - lower * frac
        j = int(np.argmin(np.where(m, zp, 1e9)))
        self.low_at = (float(P[j, 0]), float(P[j, 1]), float(P[j, 2]))
        self.low_over_obj = bool(over[j]) and zp[j] < self.H + 10.0
        return float(zp[j])

    def place_banned(self, arm, P0, u):
        """True if every variant is banned at this push start."""
        if not self.bad:
            return False
        for k, vr in enumerate(VARIANTS):
            a, c, drop, doff = variant_geom(vr, u)
            if self.badkey(arm, k, P0 - doff * u, u) not in self.bad:
                return False
        return True

    def ban_place(self, arm, tcp0, u):
        """Ban this place (and its neighbours, similar directions) for every variant of this arm."""
        for kk in range(len(VARIANTS)):
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    bk = self.badkey(arm, kk, tcp0 + 25.0 * np.array([dx, dy]), u)
                    for da in (-1, 0, 1):
                        self.bad.add((bk[0], bk[1], bk[2], bk[3], (bk[4] + da) % 36))

    def badkey(self, arm, k, tcp0, u):
        ang = int(round(math.degrees(math.atan2(u[1], u[0])) / 10.0)) % 36
        return (arm, k, int(round(tcp0[0] / 25.0)), int(round(tcp0[1] / 25.0)), ang)

    def execute(self, plan, D):
        """'done' (pushed), 'refused' (nothing moved) or 'aborted' (moved, but could not push)."""
        arm = plan["arm"]
        u = np.asarray(plan["u"], dtype=float)
        P0 = np.asarray(plan["P0"], dtype=float)
        order = list(range(len(VARIANTS)))
        k0 = self.pref[arm]
        order = [k0] + [k for k in order if k != k0]
        geo = []
        for k in order:
            vr = VARIANTS[k]
            a, c, drop, doff = variant_geom(vr, u)
            tcp0 = P0 - doff * u
            tcp1 = tcp0 + D * u
            if self.badkey(arm, k, tcp0, u) in self.bad:
                continue
            if not (reach_ok(arm, tcp0, u, 0.0) and reach_ok(arm, tcp1, u, 0.0)):
                continue
            back, halfw = finger_footprint(vr, self.H)
            if not footprint_clear(self.tpl, self.pose, P0, u, back, halfw, 3.0):
                continue
            geo.append((k, a, c, drop, doff, tcp0))
        if not geo:
            return "refused"
        self.activate(arm)
        moved = False
        used = None
        reset_done = False
        for k, a, c, drop, doff, tcp0 in geo:
            ztop = self.H + 60.0 + drop
            zmid = self.H + 12.0 + drop
            tz = TIP_Z + drop
            # a transit that turns the gripper may be made as a curved joint move (practice: such moves swept
            # the object off the table and flipped it): always go up first, turn high above the target, then
            # come straight down
            zway = max(ztop + 60.0, 150.0)
            if self.mode[arm] == "free":
                self.lift(arm, zway)
            rw = self.mv(arm, (tcp0[0], tcp0[1], zway), a, c)
            if rw.get("moved", False):
                self.mode[arm] = "free"
                moved = True
            r = self.mv(arm, (tcp0[0], tcp0[1], ztop), a, c)
            if not r.get("moved", False):
                # lower transit (the reach is larger nearer the table)
                ztop = self.H + 35.0 + drop
                r = self.mv(arm, (tcp0[0], tcp0[1], ztop), a, c)
            if not r.get("moved", False):
                self.bad.add(self.badkey(arm, k, tcp0, u))
                continue
            moved = True
            self.mode[arm] = "free"
            if not r.get("done", False):
                print("  transit not done:", r.get("why", ""))
                self.bad.add(self.badkey(arm, k, tcp0, u))
                continue
            if VARIANTS[k]["kind"] == "lat":
                p, st = self.tcp(arm)
                cam = np.cross(np.asarray(st["approach_dir"], float), np.asarray(st["closing_dir"], float))
                if cam[2] < 0.0:
                    print("  wrist camera would be low behind the fingers: next variant")
                    self.bad.add(self.badkey(arm, k, tcp0, u))
                    continue
            low = self.arm_low(arm, np.array([tcp0[0], tcp0[1], ztop]), ztop - tz)
            if low < 30.0:
                print("  arm links low: %.0f mm (r %.0f) lowest point seen at %s, tcp (%.0f, %.0f, %.0f)" % (
                    low, float(np.linalg.norm(tcp0 - BASES[arm])), tuple(round(v) for v in self.low_at),
                    tcp0[0], tcp0[1], ztop))
            if low < -25.0 or self.low_over_obj:
                # the arm came here in a configuration with a link low (its descents then stopped against it)
                print("  arm links would come down to the table or the object: next variant")
                self.bad.add(self.badkey(arm, k, tcp0, u))
                self.lift(arm, zway)
                continue
            r = self.mv(arm, (tcp0[0], tcp0[1], zmid), a, c)
            if not r.get("moved", False) or not r.get("done", False):
                print("  descent (1) failed:", r.get("why", ""))
                self.ban_place(arm, tcp0, u)
                self.lift(arm, zway)
                continue
            r = self.mv(arm, (tcp0[0], tcp0[1], tz), a, c, True)
            if not r.get("moved", False):
                print("  descent (2) refused:", r.get("why", ""))
                self.bad.add(self.badkey(arm, k, tcp0, u))
                self.lift(arm, ztop)
                continue
            if not r.get("done", False):
                p, st = self.tcp(arm)
                print("  WARNING descent (2) stopped:", r.get("why", ""), "at z %.1f (target %.1f) force %s" % (
                    p[2], tz, st.get("force_n")))
                self.ban_place(arm, tcp0, u)
                self.lift(arm, zway)
                return "touched"
            used = (k, a, c, tz, tcp0, doff, ztop)
            break
        if used is None:
            return "aborted" if moved else "refused"
        k, a, c, tz, tcp0, doff, ztop = used
        self.pref[arm] = k
        self.last_arm = arm
        end = tcp0 + D * u
        r = self.mv(arm, (end[0], end[1], tz), a, c, True)
        if not r.get("moved", False):
            print("  push refused:", r.get("why", ""))
            self.bad.add(self.badkey(arm, k, tcp0, u))
            self.lift(arm, ztop)
            return "aborted"
        p, st = self.tcp(arm)
        prog = float((p[:2] - tcp0) @ u)
        if p[2] > tz + 2.5:
            print("  WARNING ride-up: z %.1f (target %.1f) after %.1f of %.1f mm, why=%s force %s" % (
                p[2], tz, prog, D, r.get("why", ""), st.get("force_n")))
        elif prog < D - 1.5 and "contact" in str(r.get("why", "")):
            print("  stopped on contact at %.1f of %.1f mm: pushing in steps" % (prog, D))
            self.chunk_push(arm, tcp0, u, max(0.0, prog), D, tz, a, c)
        elif prog < D - 1.5:
            print("  WARNING push stopped at %.1f of %.1f: %s z %.1f force %s" % (
                prog, D, r.get("why", ""), p[2], st.get("force_n")))
        p, st = self.tcp(arm)
        bk = p[:2] - 5.0 * u
        self.mv(arm, (bk[0], bk[1], tz), a, c)
        self.mv(arm, (bk[0], bk[1], ztop), a, c)
        return "done"

    # ---- main loop
    def loop(self):
        fails = 0
        self.last_arm = None
        for it in range(80):
            tl = self.tleft()
            if tl < self.reserve() + 5.0:
                print("time is short: stopping")
                break
            goal = self.pick_goal(self.pose)
            cov = coverage(self.tpl, self.pose, goal)
            E0 = pose_err(self.tpl, self.pose, goal)
            target = 0.976 if tl > 25.0 else 0.965
            print("t=%.1f pose (%.1f, %.1f, %.1f) err %.2f mm cov %.3f" % (
                100.0 - tl, self.pose[0], self.pose[1], math.degrees(self.pose[2]), E0, cov))
            if cov >= target or (cov >= 0.93 and self.inspected == 0):
                # check closely (the head camera's 2 mm pixels were not enough, practice/target): once when
                # nearly there (corrects the goal before the fine pushes), again before stopping
                arm = self.last_arm
                if (self.inspected < 2 and arm is not None and self.mode[arm] == "free"
                        and self.tleft() > self.reserve(busy=arm) + 8.0):
                    self.inspected += 1
                    c2 = self.inspect(arm)
                    other = "right" if arm == "left" else "left"
                    if c2 is None and self.tleft() > self.reserve(busy=other) + 10.0:
                        self.park(arm)
                        if self.mode[other] == "home":
                            self.park(other)
                        c2 = self.inspect(other)
                        if c2 is not None:
                            self.last_arm = other
                    if c2 is not None:
                        if c2 < target - 0.004:
                            continue
                        break
                if cov >= target:
                    break
            cands = self.plan(self.pose, goal)
            if not cands:
                cands = self.plan(self.pose, goal, gain=0.998)
                print("no push with a clear gain: %d with a small gain" % len(cands))
            if not cands:
                print("no useful push found")
                break
            done = False
            aborted = 0
            for plan in cands[:150]:
                if aborted >= 3 or self.tleft() < self.reserve() + 4.0:
                    break
                f = 0.9 if E0 < 15.0 else 1.0
                Dm = plan["kc"] + max(0.6, (plan["ktot"] - plan["kc"]) * f)
                Dm = min(Dm, plan["safe"])
                D = max(plan["kc"] + 0.3, Dm + self.beta)
                recs = plan["recs"]
                j = int(np.clip(np.searchsorted(recs[:, 0], Dm), 0, len(recs) - 1))
                pred = recs[j, 1:4].copy()
                old = self.pose.copy()
                est = 3.0 + D / 40.0 + (1.0 if self.mode[plan["arm"]] != "free" else 0.0)
                if self.tleft() < self.reserve(busy=plan["arm"]) + est + 0.5:
                    continue
                st = self.execute(plan, D)
                if st == "refused":
                    continue
                print("  push %s u=(%.2f, %.2f) D=%.1f contact at %.1f predicted err %.2f (sim %s): %s" % (
                    plan["arm"], plan["u"][0], plan["u"][1], D, plan["kc"], plan["pe"], plan.get("why", ""), st))
                if st == "aborted":
                    aborted += 1
                    continue
                if st == "touched":
                    break
                done = True
                break
            if not done:
                fails += 1
                if fails > 3:
                    break
                pose, sc = self.observe(self.pose)
                if sc >= 0.6:
                    self.pose = pose
                continue
            need = 0.85 if E0 < 15.0 else 0.6
            pose, sc = self.observe(pred, need, alt=old[2])
            if sc < 0.5:
                print("  object not found after push; using prediction")
                self.pose = pred
                continue
            # calibrate the rotation (rotational friction): observed vs predicted turn
            dth_p = wrap(pred[2] - old[2])
            dth_a = wrap(pose[2] - old[2])
            if abs(dth_p) > math.radians(4.0):
                kap = float(np.clip(dth_a / dth_p, 0.2, 2.0))
                self.c2s = float(np.clip(self.c2s * (1.0 / kap) ** 0.6, 0.6, 6.0))
                print("  turn %.1f deg, predicted %.1f: rotation scale %.2f" % (
                    math.degrees(dth_a), math.degrees(dth_p), self.c2s))
            # calibrate the push offset: which model travel explains what was observed?
            recs = np.vstack([np.array([[plan["kc"], old[0], old[1], old[2]]]), plan["recs"]])
            dx = recs[:, 1] - pose[0]
            dy = recs[:, 2] - pose[1]
            da = (recs[:, 3] - pose[2] + math.pi) % (2.0 * math.pi) - math.pi
            errs = np.sqrt(dx * dx + dy * dy + (self.tpl.rho * da) ** 2)
            js = int(np.argmin(errs))
            moved_mm = pose_err(self.tpl, pose, old)
            bobs = None
            if errs[js] < max(1.5, 0.35 * moved_mm) and 0 < js < len(recs) - 1 and moved_mm > 2.0:
                bobs = float(np.clip(D - recs[js, 0], -6.0, 8.0))
                self.beta = float(np.clip(0.5 * self.beta + 0.5 * bobs, -6.0, 8.0))
            print("  result (%.1f, %.1f, %.1f) [%s] predicted (%.1f, %.1f, %.1f) fit err %.1f beta_obs %s beta %.1f" % (
                pose[0], pose[1], math.degrees(pose[2]), self.last_view, pred[0], pred[1], math.degrees(pred[2]),
                errs[js], "%.1f" % bobs if bobs is not None else "-", self.beta))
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
            if rnd == 2 or rn.tleft() < 15.0:
                break
            if rn.insp_cov is not None and rn.insp_cov >= 0.965:
                # the close look (same camera for object and goal) confirmed it: no head-only second guessing
                break
            try:
                cov = rn.verify()
            except Exception as e:
                print("verify error", repr(e))
                cov = None
            if cov is None or cov >= 0.968:
                break
    try:
        rn.finish_all()
    except Exception as e:
        print("final finish error", repr(e))
