"""Push a letter-shaped object onto the marked area of the same letter.

Outline:
  * perception on a 2 mm table grid, by projecting grid cells into every camera and
    comparing with the depth there (exact simulator depth):
      - object top face (at its height h) -> template of the letter's footprint
      - flat cells classified by colour (table wood vs. anything else) -> marked area
  * the mark pose = best placement of the object's own footprint on the mark evidence
  * closed-loop pushing: quasi-static push model (ellipsoidal limit surface), greedy choice of
    contact point / direction / distance, with a closed gripper pointing down (or tilted
    forward for reach), executed slowly (stop_on_contact speed), re-observed after every push.
  * finally retract, open both grippers, home both arms.
"""
import math
import numpy as np
import cv2
from scipy import ndimage, optimize

CELL = 2.0
X0 = -700.0
Y0 = -600.0
NX = 700
NY = 550
BASE = {"left": np.array([-300.0, -450.0]), "right": np.array([300.0, -450.0])}
HOME = {"left": np.array([-300.0, -207.0, 157.0]), "right": np.array([300.0, -207.0, 157.0])}
ARMS = ("left", "right")
CAM_NAMES = ("head", "left_wrist", "right_wrist")

GRID_X = X0 + (np.arange(NX) + 0.5) * CELL
GRID_Y = Y0 + (np.arange(NY) + 0.5) * CELL


def log(*args):
    try:
        print(*args, flush=True)
    except Exception:
        pass


def unit(v):
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return v.copy()
    return v / n


def wrap_deg(a):
    return (float(a) + 180.0) % 360.0 - 180.0


def rot2(theta_deg):
    t = math.radians(float(theta_deg))
    c = math.cos(t)
    s = math.sin(t)
    return np.array([[c, -s], [s, c]])


def world_to_grid(x, y):
    return (np.asarray(x, dtype=float) - X0) / CELL - 0.5, (np.asarray(y, dtype=float) - Y0) / CELL - 0.5


def robot_zone_xy(x, y):
    """Places where robot parts stand low on the table (arm bases, camera stand) or the table edge."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.zeros(np.broadcast(x, y).shape, dtype=bool)
    for b in BASE.values():
        z |= (x - b[0]) ** 2 + (y - b[1]) ** 2 < 125.0 ** 2
    z |= (y < -400.0) & (np.abs(x) < 175.0)
    z |= (x < -688.0) | (x > 688.0) | (y < -588.0) | (y > 488.0)
    return z


def roi_box(xa, xb, ya, yb):
    i0 = int(max(0, math.floor((xa - X0) / CELL)))
    i1 = int(min(NX, math.ceil((xb - X0) / CELL) + 1))
    j0 = int(max(0, math.floor((ya - Y0) / CELL)))
    j1 = int(min(NY, math.ceil((yb - Y0) / CELL) + 1))
    if i1 <= i0:
        i1 = min(NX, i0 + 1)
    if j1 <= j0:
        j1 = min(NY, j0 + 1)
    return (j0, j1, i0, i1)


def roi_cells(roi):
    j0, j1, i0, i1 = roi
    XX, YY = np.meshgrid(GRID_X[i0:i1], GRID_Y[j0:j1])
    return XX, YY


class Cam:
    """One camera frame with a verified projection model."""

    def __init__(self, name, f):
        self.name = name
        self.frame = f
        self.fx = float(f.fx)
        self.fy = float(f.fy)
        self.cx = float(f.cx)
        self.cy = float(f.cy)
        self.eye = np.asarray(f.eye, dtype=float).reshape(3)
        self.depth = np.asarray(f.depth, dtype=float)
        self.P = np.asarray(f.points(), dtype=float)
        self.rgb = np.asarray(f.rgb)
        self.H = int(self.depth.shape[0])
        self.W = int(self.depth.shape[1])
        R = np.asarray(f.R, dtype=float).reshape(3, 3)
        self.R = R
        self.off = 0.0
        self.calib_err = -1.0
        try:
            self.calibrate(R)
        except Exception as ex:
            log("calibrate failed", name, repr(ex))

    def calibrate(self, R):
        vs = np.linspace(15, self.H - 16, 14).astype(int)
        us = np.linspace(15, self.W - 16, 14).astype(int)
        VV, UU = np.meshgrid(vs, us, indexing="ij")
        VV = VV.ravel()
        UU = UU.ravel()
        d = self.depth[VV, UU]
        P = self.P[VV, UU]
        ok = np.isfinite(d) & np.all(np.isfinite(P), axis=1) & (d > 0)
        if int(ok.sum()) < 5:
            return
        VV = VV[ok].astype(float)
        UU = UU[ok].astype(float)
        d = d[ok]
        P = P[ok]
        best = None
        for cand in (R, R.T):
            for off in (0.0, 0.5):
                cam = np.stack([(UU + off - self.cx) / self.fx * d, (VV + off - self.cy) / self.fy * d, d], axis=1)
                w = self.eye[None, :] + cam @ cand.T
                err = float(np.median(np.linalg.norm(w - P, axis=1)))
                if best is None or err < best[0]:
                    best = (err, cand, off)
        self.R = best[1]
        self.off = best[2]
        self.calib_err = best[0]

    def project(self, X):
        d = X - self.eye
        c = d @ self.R
        zc = c[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.fx * c[..., 0] / zc + self.cx - self.off
            v = self.fy * c[..., 1] / zc + self.cy - self.off
        return u, v, zc

    def status(self, XX, YY, z0, zlo, zhi, xytol, pass_tol):
        """For points (XX, YY, z0): +1 the camera sees a surface there (height within [z0-zlo, z0+zhi]),
        -1 its ray passes the point (the surface seen is deeper), 0 unknown (occluded / out of view)."""
        shp = XX.shape
        n = XX.size
        X = np.stack([XX.ravel(), YY.ravel(), np.full(n, float(z0))], axis=1)
        u, v, zc = self.project(X)
        ok = np.isfinite(u) & np.isfinite(v) & (zc > 20.0)
        ui = np.full(n, -1, dtype=np.int64)
        vi = np.full(n, -1, dtype=np.int64)
        ui[ok] = np.round(u[ok]).astype(np.int64)
        vi[ok] = np.round(v[ok]).astype(np.int64)
        ok &= (ui >= 0) & (ui < self.W) & (vi >= 0) & (vi < self.H)
        st = np.zeros(n, dtype=np.int8)
        idx = np.nonzero(ok)[0]
        if idx.size:
            uu = ui[idx]
            vv = vi[idx]
            d = self.depth[vv, uu]
            P = self.P[vv, uu]
            Xo = X[idx]
            with np.errstate(invalid="ignore"):
                dz = P[:, 2] - Xo[:, 2]
                hit = np.isfinite(d) & (dz >= -zlo) & (dz <= zhi) & \
                    (np.hypot(P[:, 0] - Xo[:, 0], P[:, 1] - Xo[:, 1]) <= xytol)
                passes = (~np.isfinite(d)) | (d > zc[idx] + pass_tol)
            passes &= ~hit
            s = np.zeros(idx.size, dtype=np.int8)
            s[hit] = 1
            s[passes] = -1
            st[idx] = s
        return st.reshape(shp), ui.reshape(shp), vi.reshape(shp)


def make_cams(frames):
    cams = []
    for name in CAM_NAMES:
        f = frames[name] if name in frames else None
        if f is None:
            continue
        try:
            cams.append(Cam(name, f))
        except Exception as ex:
            log("camera failed", name, repr(ex))
    return cams


def object_evidence(cams, h, roi):
    """+1 where the object's top face (height h) is seen, -1 where a ray passes height h there."""
    XX, YY = roi_cells(roi)
    acc = np.zeros(XX.shape, dtype=float)
    cnt = np.zeros(XX.shape, dtype=float)
    for cam in cams:
        st, _, _ = cam.status(XX, YY, h, 1.8, 3.5, 4.5, 2.5)
        acc += st
        cnt += (st != 0)
    Er = np.where(cnt > 0, acc / np.maximum(cnt, 1.0), 0.0)
    Er[robot_zone_xy(XX, YY)] = 0.0
    E = np.zeros((NY, NX), dtype=np.float32)
    j0, j1, i0, i1 = roi
    E[j0:j1, i0:i1] = Er
    return E


def chroma(rgb):
    f = rgb.astype(np.float64)
    S = f.sum(axis=1) + 1e-6
    return np.stack([f[:, 0] / S, f[:, 1] / S], axis=1), S


def color_stats(rgb):
    X, S = chroma(rgb)
    med = np.median(X, axis=0)
    mad = np.maximum(1.4826 * np.median(np.abs(X - med), axis=0), 0.003)
    Smed = float(np.median(S))
    Smad = max(1.4826 * float(np.median(np.abs(S - Smed))), 5.0)
    keep = np.all(np.abs(X - med) < 3.0 * mad, axis=1) & (S > 0.4 * Smed)
    if int(keep.sum()) > 50:
        Xk = X[keep]
        mu = Xk.mean(axis=0)
        C = np.cov(Xk.T) + np.eye(2) * 1e-6
    else:
        mu = med
        C = np.diag(mad ** 2)
    Ci = np.linalg.inv(C)
    return {"mu": mu, "Ci": Ci, "Smed": Smed, "Shi": Smed + max(6.0 * Smad, 0.45 * Smed), "Slo": 0.28 * Smed}


def classify_mark(rgb, cs):
    X, S = chroma(rgb)
    D = X - cs["mu"]
    d2 = np.einsum("ni,ij,nj->n", D, cs["Ci"], D)
    dark = S < 0.4 * cs["Smed"]
    mark = (d2 > 36.0) | (S > cs["Shi"])
    mark = np.where(dark, S < cs["Slo"], mark)
    return mark


def flat_labels(cams, block):
    """Per grid cell: 1 = flat and not table-coloured (mark), -1 = flat table, 0 unknown."""
    XX, YY = roi_cells((0, NY, 0, NX))
    rz = robot_zone_xy(XX, YY)
    lab = np.zeros((NY, NX), dtype=np.int8)
    have = np.zeros((NY, NX), dtype=bool)
    head_info = None
    for cam in cams:
        st, ui, vi = cam.status(XX, YY, 0.0, 1.5, 1.5, 4.5, 1e9)
        hit = (st == 1) & ~rz & ~block
        if cam.name == "head":
            head_info = (st, ui, vi, hit.copy())
        hit &= ~have
        if int(hit.sum()) < 300:
            continue
        cols = cam.rgb[vi[hit], ui[hit]]
        cs = color_stats(cols)
        mk = classify_mark(cols, cs)
        lab[hit] = np.where(mk, 1, -1).astype(np.int8)
        have |= hit
    return lab, head_info

class Template:
    """The object's footprint (seen from above) in its own frame: centroid at 0, theta = 0 at the start."""

    def __init__(self, cells_xy):
        cells_xy = np.asarray(cells_xy, dtype=float)
        self.c0 = cells_xy.mean(axis=0)
        p = cells_xy - self.c0
        self.p = p
        o = CELL / 4.0
        sub = np.array([[-o, -o], [o, -o], [-o, o], [o, o]])
        self.ps = (p[:, None, :] + sub[None, :, :]).reshape(-1, 2)
        r = np.hypot(p[:, 0], p[:, 1])
        self.rmax = float(r.max()) + CELL
        self.cfric = max(float(r.mean()), 5.0)
        self.rho = max(float(np.sqrt((r ** 2).mean())), 5.0)
        self.area = p.shape[0] * CELL * CELL
        self.poff = p[0] / CELL - np.round(p[0] / CELL)
        self.PR = int(math.ceil(self.rmax / CELL)) + 50
        n = 2 * self.PR + 1
        m = np.zeros((n, n), dtype=np.uint8)
        idx = np.round(p / CELL - self.poff).astype(int) + self.PR
        m[idx[:, 1], idx[:, 0]] = 1
        self.mask = m
        dout = cv2.distanceTransform((1 - m).astype(np.uint8), cv2.DIST_L2, 5)
        din = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        # signed distance (mm, > 0 outside) with its zero on the cell edges
        self.sdf = (np.where(m > 0, -(din - 0.5), dout - 0.5) * CELL).astype(np.float32)
        sm = cv2.GaussianBlur(self.sdf, (0, 0), 1.2)
        gy, gx = np.gradient(sm)
        self.gx = gx.astype(np.float32)
        self.gy = gy.astype(np.float32)
        self.Rr = int(math.ceil(self.rmax / CELL)) + 1

    def patch_idx(self, q):
        return q[:, 0] / CELL - self.poff[0] + self.PR, q[:, 1] / CELL - self.poff[1] + self.PR

    def sdf_at(self, q):
        q = np.asarray(q, dtype=float).reshape(-1, 2)
        ii, jj = self.patch_idx(q)
        return ndimage.map_coordinates(self.sdf, [jj, ii], order=1, mode="nearest")

    def normal_at(self, q):
        ii, jj = self.patch_idx(q)
        gx = ndimage.map_coordinates(self.gx, [jj, ii], order=1, mode="nearest")
        gy = ndimage.map_coordinates(self.gy, [jj, ii], order=1, mode="nearest")
        n = np.stack([gx, gy], axis=1)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        return n

    def render(self, theta):
        q = self.ps @ rot2(theta).T
        R2 = self.Rr
        n = 2 * R2 + 1
        m = np.zeros((n, n), dtype=np.float32)
        idx = np.clip(np.round(q / CELL).astype(int) + R2, 0, n - 1)
        m[idx[:, 1], idx[:, 0]] = 1.0
        return m

    @staticmethod
    def to_world(q, pose):
        return np.asarray(q, dtype=float) @ rot2(pose[2]).T + np.array([pose[0], pose[1]])

    @staticmethod
    def to_obj(w, pose):
        return (np.asarray(w, dtype=float) - np.array([pose[0], pose[1]])) @ rot2(pose[2])

    def coverage(self, pose, target):
        """Fraction of the object footprint at `target` covered by the object at `pose`."""
        w = self.to_world(self.ps, target)
        q = self.to_obj(w, pose)
        return float(np.mean(self.sdf_at(q) < 0.0))


def score_at(Es, tmpl, x, y, th):
    q = tmpl.ps @ rot2(th).T
    fi = (q[:, 0] + x - X0) / CELL - 0.5
    fj = (q[:, 1] + y - Y0) / CELL - 0.5
    v = ndimage.map_coordinates(Es, [fj, fi], order=1, mode="constant", cval=0.0)
    return float(v.mean())


def coarse_search(E, tmpl, thetas, cx=None, cy=None, half=None, box=None):
    n = 2 * tmpl.Rr + 1
    if box is not None:
        j0, j1, i0, i1 = box
    elif cx is None:
        j0, j1, i0, i1 = 0, NY, 0, NX
    else:
        ci = (cx - X0) / CELL - 0.5
        cj = (cy - Y0) / CELL - 0.5
        hw = half / CELL
        i0 = int(max(0, math.floor(ci - hw - tmpl.Rr)))
        i1 = int(min(NX, math.ceil(ci + hw + tmpl.Rr) + 1))
        j0 = int(max(0, math.floor(cj - hw - tmpl.Rr)))
        j1 = int(min(NY, math.ceil(cj + hw + tmpl.Rr) + 1))
    crop = np.ascontiguousarray(E[j0:j1, i0:i1], dtype=np.float32)
    if crop.shape[0] < n or crop.shape[1] < n:
        return []
    out = []
    for th in thetas:
        T = tmpl.render(th)
        ts = float(T.sum())
        res = cv2.matchTemplate(crop, T, cv2.TM_CCORR)
        _, mx, _, loc = cv2.minMaxLoc(res)
        ii = i0 + loc[0] + tmpl.Rr
        jj = j0 + loc[1] + tmpl.Rr
        out.append((float(mx) / max(ts, 1.0), X0 + (ii + 0.5) * CELL, Y0 + (jj + 0.5) * CELL, float(th)))
    return out


def refine(Es, tmpl, x, y, th, step=2.0, iters=300):
    def f(v):
        return -score_at(Es, tmpl, v[0], v[1], v[2])

    x0 = np.array([x, y, th], dtype=float)
    simplex = np.array([x0, x0 + [step, 0, 0], x0 + [0, step, 0], x0 + [0, 0, step]])
    try:
        r = optimize.minimize(f, x0, method="Nelder-Mead",
                              options={"initial_simplex": simplex, "xatol": 0.08, "fatol": 1e-6, "maxiter": iters})
        v = r.x
        sc = -float(r.fun)
    except Exception as ex:
        log("refine failed", repr(ex))
        v = x0
        sc = -f(x0)
    return float(v[0]), float(v[1]), float(v[2]), sc


def distinct_peaks(cs, k=6, dth=14.0, dxy=14.0):
    cs = sorted(cs, key=lambda r: -r[0])
    out = []
    for c in cs:
        ok = True
        for o in out:
            if abs(wrap_deg(c[3] - o[3])) < dth and math.hypot(c[1] - o[1], c[2] - o[2]) < dxy:
                ok = False
                break
        if ok:
            out.append(c)
        if len(out) >= k:
            break
    return out


def detect_object(cams):
    """Find the raised object: returns (h, bbox) or None."""
    pts = []
    for cam in cams:
        P = cam.P.reshape(-1, 3)
        ok = np.all(np.isfinite(P), axis=1)
        P = P[ok]
        P = P[(P[:, 2] > 3.0) & (P[:, 2] < 110.0)]
        if P.shape[0] == 0:
            continue
        P = P[~robot_zone_xy(P[:, 0], P[:, 1])]
        pts.append(P)
    if not pts:
        return None
    P = np.concatenate(pts, axis=0)
    if P.shape[0] < 30:
        return None
    i = np.floor((P[:, 0] - X0) / CELL).astype(np.int64)
    j = np.floor((P[:, 1] - Y0) / CELL).astype(np.int64)
    ok = (i >= 0) & (i < NX) & (j >= 0) & (j < NY)
    P = P[ok]
    i = i[ok]
    j = j[ok]
    m = np.zeros((NY, NX), dtype=np.uint8)
    m[j, i] = 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    plab = lab[j, i]
    best = -1
    best_cnt = 0
    for k in range(1, n):
        area = stats[k, cv2.CC_STAT_AREA] * CELL * CELL
        if area < 600.0 or area > 90000.0:
            continue
        cnt = int(np.sum(plab == k))
        if cnt > best_cnt:
            best = k
            best_cnt = cnt
    if best < 0:
        return None
    zin = P[plab == best, 2]
    z90 = float(np.percentile(zin, 90))
    top = zin[zin > z90 - 4.0]
    h = float(np.median(top))
    Q = P[plab == best]
    bbox = (float(Q[:, 0].min()), float(Q[:, 0].max()), float(Q[:, 1].min()), float(Q[:, 1].max()))
    return h, bbox


def build_template(cams, h, bbox):
    roi = roi_box(bbox[0] - 40, bbox[1] + 40, bbox[2] - 40, bbox[3] + 40)
    E = object_evidence(cams, h, roi)
    pos = (E > 0.3).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(pos, connectivity=8)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = lab == k
    filled = ndimage.binary_fill_holes(mask)
    holes = filled & ~mask
    hl, nh = ndimage.label(holes)
    if nh > 0:
        sizes = ndimage.sum(holes, hl, index=np.arange(1, nh + 1))
        small = np.nonzero(sizes < 25)[0] + 1
        if small.size:
            mask |= np.isin(hl, small)
    jj, ii = np.nonzero(mask)
    if jj.size < 100:
        return None
    cells = np.stack([GRID_X[ii], GRID_Y[jj]], axis=1)
    tm = Template(cells)
    # visibility: the ring around the footprint should be seen as free
    m8 = mask.astype(np.uint8)
    ring = (cv2.dilate(m8, np.ones((11, 11), np.uint8)) > 0) & ~(cv2.dilate(m8, np.ones((5, 5), np.uint8)) > 0)
    rv = E[ring]
    free_frac = float(np.mean(rv < -0.2)) if rv.size else 0.0
    return tm, mask, free_frac


def mark_search(E, tmpl, step=3.0):
    """Global search of the template on evidence E. Returns refined candidates [(score, x, y, th)]."""
    Es = cv2.GaussianBlur(E, (0, 0), 1.0)
    pos = (E > 0.5).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(pos, connectivity=8)
    minc = 0.15 * tmpl.area / (CELL * CELL)
    ii0, ii1, jj0, jj1 = NX, 0, NY, 0
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < minc:
            continue
        x, y, w, hh = stats[k, 0], stats[k, 1], stats[k, 2], stats[k, 3]
        ii0 = min(ii0, x)
        ii1 = max(ii1, x + w)
        jj0 = min(jj0, y)
        jj1 = max(jj1, y + hh)
    if ii1 <= ii0:
        return []
    pad = tmpl.Rr + 6
    box = (max(0, jj0 - pad), min(NY, jj1 + pad), max(0, ii0 - pad), min(NX, ii1 + pad))
    cs = coarse_search(E, tmpl, np.arange(0.0, 360.0, step), box=box)
    if not cs:
        return []
    peaks = distinct_peaks(cs, k=6)
    out = []
    for (sc, x, y, th) in peaks:
        rx, ry, rth, rs = refine(Es, tmpl, x, y, th)
        out.append((rs, rx, ry, wrap_deg(rth)))
    out.sort(key=lambda r: -r[0])
    return out


def detect_mark(robot, cams, tmpl, obj_mask):
    block = cv2.dilate(obj_mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    lab, head_info = flat_labels(cams, block)
    M0 = lab == 1
    T = lab == -1
    variants = []
    m8 = M0.astype(np.uint8)
    variants.append(("raw", M0))
    for ks in (5, 9):
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
        mc = cv2.morphologyEx(m8, cv2.MORPH_CLOSE, k) > 0
        mc = ndimage.binary_fill_holes(mc)
        mc = cv2.morphologyEx(mc.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        variants.append(("close%d" % ks, mc))
    results = []
    for name, M in variants:
        E = np.where(M, 1.0, np.where(T, -0.5, 0.0)).astype(np.float32)
        cands = mark_search(E, tmpl)
        if cands:
            log("mark variant", name, "best", ["%.3f@(%.0f,%.0f,%.0f)" % c for c in cands[:3]])
            results.append((cands[0][0], name, cands, E))
    best = max(results, key=lambda r: r[0]) if results else None
    if (best is None or best[0] < 0.45) and head_info is not None:
        st, ui, vi, hit = head_info
        for phrase in ("flat colored letter shape on the table", "colored letter", "letter shape", "painted mark"):
            try:
                segs = robot.segment(cams[0].frame, phrase)
            except Exception as ex:
                log("segment failed", repr(ex))
                break
            for (mask, sc) in list(segs)[:3]:
                mask = np.asarray(mask, dtype=bool)
                inm = np.zeros((NY, NX), dtype=bool)
                inm[hit] = mask[vi[hit], ui[hit]]
                if inm.sum() < 0.3 * tmpl.area / (CELL * CELL):
                    continue
                E = np.where(inm, 1.0, np.where(hit, -0.5, 0.0)).astype(np.float32)
                cands = mark_search(E, tmpl)
                if cands:
                    log("sam", phrase, "%.3f" % cands[0][0])
                    if best is None or cands[0][0] > best[0]:
                        best = (cands[0][0], "sam:" + phrase, cands, E)
    if best is None:
        return None
    sc, name, cands, E = best
    # among (nearly) equally good placements (symmetric letters) take the smallest turn
    good = [c for c in cands if c[0] >= sc - 0.03]
    good.sort(key=lambda c: abs(wrap_deg(c[3])))
    chosen = good[0]
    # how much of the chosen placement was actually observed
    q = Template.to_world(tmpl.ps, chosen[1:])
    fi, fj = world_to_grid(q[:, 0], q[:, 1])
    labv = ndimage.map_coordinates(lab.astype(np.float32), [fj, fi], order=0, mode="constant", cval=0.0)
    big = (cv2.dilate(obj_mask.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0).astype(np.float32)
    blk = ndimage.map_coordinates(big, [fj, fi], order=0, mode="constant", cval=0.0)
    unknown = float(np.mean((labv == 0) & (blk < 0.5)))
    log("mark: variant %s score %.3f pose (%.1f, %.1f, %.1f) unknown %.2f" % (name, chosen[0], chosen[1], chosen[2], chosen[3], unknown))
    return {"pose": (chosen[1], chosen[2], chosen[3]), "score": chosen[0], "unknown": unknown, "lab": lab}

W_TIP = 12.0                      # assumed half-thickness of the closed finger pair at the tips
TAPER = (35.0 - 12.0) / 86.0      # it grows to ~35 at the root, 86 mm up
CLEARANCE = 4.5                   # lowest finger point above the table while pushing
GAP = 14.0                        # free travel before the expected contact
PRE_MARGIN = 7.0                  # clearance of the descending fingers from the object
ALPHAS = (90.0, 75.0, 62.0, 50.0)  # finger pitch below horizontal (90 = straight down)
S_MAX = 90.0
PRECISE_S = 40.0                  # pushes up to this long end with a slow, stepped stretch
SLOW_LEN = 8.0                    # length of that slow stretch (mm)
FINE_STEP = 0.7                   # step of the slow stretch (mm per move command)
APPROACH_MARGIN = 6.0             # the slow stretch starts this far before the expected contact (at most)
APPROACH_MARGIN_LEARNED = 4.5     # ... once the contact offset has been measured
LAMBDA_ROT = 2.0                  # weight of the rotation error in the planner's cost (relative to RMS displacement)
STEP_T = 0.11                     # robot time of one small move command (s)
ROT_MAX = math.radians(28.0)
REACH = 512.0
WRIST_D = 238.0
SHOULDER_Z = 112.0


def finger_points(w_tip=W_TIP, taper=TAPER):
    out = []
    for s in np.arange(-73.0, 13.01, 2.0):
        w = w_tip + (13.0 - s) * taper
        for t in np.linspace(-w, w, 11):
            for q in np.linspace(-30.0, 30.0, 13):
                out.append((s, t, q))
    return np.array(out)


def measure_fingers(robot, cams):
    """Thickness profile of one finger near the tips, from the wrist cameras (which see their own fingertips).
    Returns (w_tip, taper) of the closed pair's half-thickness, or None."""
    ests = []
    for cam in cams:
        if cam.name not in ("left_wrist", "right_wrist"):
            continue
        arm = "left" if cam.name.startswith("left") else "right"
        try:
            st = robot.state(arm)
            tcp = np.asarray(st["tcp_mm"], dtype=float)
            a = unit(st["approach_dir"])
            c = np.asarray(st["closing_dir"], dtype=float)
            c = unit(c - a * float(np.dot(c, a)))
            half_open = float(st["opening_mm"]) / 2.0
            P = cam.P.reshape(-1, 3)
            dep = cam.depth.reshape(-1)
            ok = np.isfinite(dep) & (dep < 140.0) & np.all(np.isfinite(P), axis=1)
            P = P[ok]
            if P.shape[0] < 200:
                continue
            d = P - tcp
            s = d @ a
            t = np.abs(d @ c)
            sel = (s > -45.0) & (s < 14.0) & (t > half_open - 3.0) & (t < half_open + 60.0)
            if int(sel.sum()) < 100:
                continue
            s = s[sel]
            t = t[sel]
            xs = []
            ys = []
            for b0 in np.arange(-45.0, 14.0, 4.0):
                m = (s >= b0) & (s < b0 + 4.0)
                if int(m.sum()) >= 10:
                    xs.append(13.0 - (b0 + 2.0))
                    ys.append(float(np.percentile(t[m], 98)) - half_open)
            if len(xs) >= 3:
                A = np.stack([np.ones(len(xs)), np.array(xs)], axis=1)
                coef = np.linalg.lstsq(A, np.array(ys), rcond=None)[0]
                log("finger profile %s: thickness %.1f at tip, taper %.3f (%d bins, max %.1f)" %
                    (arm, coef[0], coef[1], len(xs), max(ys)))
                ests.append((float(coef[0]), float(coef[1]), max(ys)))
        except Exception as ex:
            log("finger measure failed", repr(ex))
    if not ests:
        return None
    w_tip = max(e[0] for e in ests)
    taper = max(e[1] for e in ests)
    if not (3.0 <= w_tip <= 45.0):
        return None
    return float(np.clip(w_tip + 1.0, 6.0, 40.0)), float(np.clip(taper, 0.0, 0.6))


class PusherGeom:
    """Closed fingers, approach pitched `alpha` below horizontal along the push direction u,
    closing direction in the vertical plane of u (the fingers' 60 mm width across u)."""

    def __init__(self, alpha, h, FP):
        self.alpha = float(alpha)
        a = math.radians(alpha)
        ca = math.cos(a)
        sa = math.sin(a)
        s = FP[:, 0]
        t = FP[:, 1]
        q = FP[:, 2]
        f = s * ca + t * sa          # along u, from the TCP
        z = -s * sa + t * ca         # up, from the TCP
        self.tcp_z = CLEARANCE - float(z.min())
        za = z + self.tcp_z
        self.ok = False
        self.L = 0.0
        self.fp = np.zeros((0, 2))
        top = h - 0.5
        below = za <= top
        if h < CLEARANCE + 4.0 or not np.any(below):
            return
        L = float(f[below].max())
        lvl = max(top - 6.0, float(za.min()) + 0.5)
        b6 = za <= lvl
        L6 = float(f[b6].max()) if np.any(b6) else L
        if L - L6 > 0.8 * (top - lvl) + 0.5:
            return  # the first touch would be on the top rim with a face pressing down
        self.L = L
        low = za < h + 6.0
        fp = np.stack([f[low], q[low]], axis=1)
        self.fp = np.unique(np.round(fp / 2.0) * 2.0, axis=0)
        self.ok = True


def orient(alpha, u):
    uu = unit([float(u[0]), float(u[1])])
    if alpha >= 89.9:
        ca, sa = 0.0, 1.0
    else:
        ar = math.radians(alpha)
        ca, sa = math.cos(ar), math.sin(ar)
    a = np.array([ca * uu[0], ca * uu[1], -sa])
    c = np.array([sa * uu[0], sa * uu[1], ca])
    return a, c


class Cand:
    def __init__(self, b, n, tau, cf, V, w, kind, span):
        self.b = b
        self.n = n
        self.u = -n
        self.tau = tau
        self.cf = cf
        self.V = V
        self.w = w
        self.kind = kind
        self.span = span


def make_candidates(tmpl):
    res = cv2.findContours(tmpl.mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnts = res[-2]
    allq = []
    for cn in cnts:
        cn = cn.reshape(-1, 2).astype(float)
        if cn.shape[0] < 10:
            continue
        cn = cn[::3]
        allq.append(np.stack([(cn[:, 0] - tmpl.PR + tmpl.poff[0]) * CELL,
                              (cn[:, 1] - tmpl.PR + tmpl.poff[1]) * CELL], axis=1))
    if not allq:
        return []
    q = np.concatenate(allq, axis=0)
    n = tmpl.normal_at(q)
    sd = tmpl.sdf_at(q)
    b = q - n * sd[:, None]
    tau = np.stack([-n[:, 1], n[:, 0]], axis=1)
    ks = np.arange(-30.0, 30.01, 3.0)
    ds = np.arange(0.0, 16.01, 0.5)
    P = (b[:, None, None, :] + ks[None, :, None, None] * tau[:, None, None, :]
         + (6.0 - ds)[None, None, :, None] * n[:, None, None, :])
    sv = tmpl.sdf_at(P.reshape(-1, 2)).reshape(len(b), len(ks), len(ds))
    inside = sv < 0.0
    anyin = inside.any(axis=2)
    first = np.argmax(inside, axis=2)
    dk = np.where(anyin, ds[first], np.inf)
    c2 = tmpl.cfric ** 2
    cos_lim = math.cos(math.radians(24.0))
    cands = []
    for i in range(len(b)):
        d = dk[i]
        dmin = float(d.min())
        if not np.isfinite(dmin) or dmin < 0.5:
            continue
        inK = d <= dmin + 1.5
        K = ks[inK]
        kmin = float(K.min())
        kmax = float(K.max())
        kc = -float(b[i] @ tau[i])
        u = -n[i]
        r = None
        if kmax - kmin >= 9.0 and kmin - 1.0 <= kc <= kmax + 1.0:
            V = u.copy()
            w = 0.0
            kind = "line"
        else:
            kidx = int(np.argmin(np.abs(ks - np.clip(kc, kmin, kmax)) + np.where(inK, 0.0, 1e6)))
            r = b[i] + ks[kidx] * tau[i] + n[i] * (6.0 - d[kidx])
            w = float((r[0] * u[1] - r[1] * u[0]) / (c2 + r @ r))
            V = u - w * np.array([-r[1], r[0]])
            kind = "point"
            if float(V @ u) / max(float(np.linalg.norm(V)), 1e-9) < cos_lim:
                continue
        cf = b[i] + n[i] * (6.0 - dmin)
        cd = Cand(b[i].copy(), n[i].copy(), tau[i].copy(), cf, V, w, kind, kmax - kmin)
        cd.r = None if r is None else np.asarray(r, dtype=float).copy()
        cands.append(cd)
    return cands


def angle_between(a1, a2, sign_free=False):
    d = float(np.dot(unit(a1), unit(a2)))
    if sign_free:
        d = abs(d)
    return math.degrees(math.acos(max(-1.0, min(1.0, d))))


def plan_push(ctx):
    tm = ctx.tmpl
    pose = ctx.pose
    target = ctx.target
    ex = target[0] - pose[0]
    ey = target[1] - pose[1]
    eth = math.radians(wrap_deg(target[2] - pose[2]))
    # near the goal the rotation is weighted more than its RMS displacement: it is the costly part to correct
    # (off-centre pushes that also translate), while translation is cheap to fix last with straight pushes
    lam = LAMBDA_ROT if math.hypot(ex, ey) < 50.0 else 1.0
    rho2 = lam * tm.rho ** 2
    J0 = ex * ex + ey * ey + rho2 * eth * eth
    R = rot2(pose[2])
    t = np.array([pose[0], pose[1]])
    states = {}
    for arm in ARMS:
        try:
            states[arm] = ctx.robot.state(arm)
        except Exception:
            states[arm] = None
    feas = {}
    for g in ctx.geoms:
        if not g.ok:
            continue
        L = g.L + ctx.get_delta(g.alpha)
        ok = np.zeros(len(ctx.cands), dtype=bool)
        sel = g.fp[:, 0] < g.L - 3.0
        for ci, c in enumerate(ctx.cands):
            pre = c.cf + c.n * (L + GAP)
            pts = pre[None, :] + g.fp[:, 0:1] * c.u[None, :] + g.fp[:, 1:2] * c.tau[None, :]
            if float(tm.sdf_at(pts).min()) < PRE_MARGIN:
                continue
            if np.any(sel):
                con = c.cf + c.n * g.L
                pts = con[None, :] + g.fp[sel, 0:1] * c.u[None, :] + g.fp[sel, 1:2] * c.tau[None, :]
                if float(tm.sdf_at(pts).min()) < 0.8:
                    continue
            ok[ci] = True
        feas[g.alpha] = ok
    best = None
    for ci, c in enumerate(ctx.cands):
        Vw = R @ c.V
        uw = R @ c.u
        w = c.w
        num = Vw[0] * ex + Vw[1] * ey + rho2 * w * eth
        den = float(Vw @ Vw) + rho2 * w * w
        if num <= 0 or den <= 1e-9:
            continue
        s = min(num / den, S_MAX)
        if abs(w) > 1e-9:
            s = min(s, ROT_MAX / abs(w))
        if s < 0.8:
            continue
        for arm in ARMS:
            for g in ctx.geoms:
                if not g.ok or not feas[g.alpha][ci]:
                    continue
                key = (arm, int(round(c.cf[0] / 3.0)), int(round(c.cf[1] / 3.0)),
                       int(round(math.degrees(math.atan2(c.n[1], c.n[0])) / 10.0)), float(g.alpha))
                nd = int(ctx.duds.get(key, 0))
                if nd >= 3:
                    continue
                extra = 2.5 * nd
                dl = ctx.get_delta(g.alpha) + ctx.contact_resid(c.cf, c.n, g.alpha)
                L = g.L + dl
                a3, c3 = orient(g.alpha, uw)
                pre_w = R @ (c.cf + c.n * (L + GAP)) + t
                pre3 = np.array([pre_w[0], pre_w[1], g.tcp_z])
                above3 = np.array([pre_w[0], pre_w[1], ctx.z_safe])
                if not (ctx.reach_ok(arm, pre3, a3) and ctx.reach_ok(arm, above3, a3)):
                    continue
                if ctx.is_blocked(arm, g.alpha, pre_w):
                    continue
                precise = s <= PRECISE_S
                if precise:
                    s_cmd = float(np.clip(s * 0.95, 0.8, S_MAX))
                else:
                    s_cmd = float(np.clip(s * 0.9 / ctx.kappa, 0.8, S_MAX))
                end3 = None
                frac = 1.0
                for fr in (1.0, 0.65, 0.4):
                    e_w = R @ (c.cf + c.n * (L - s_cmd * fr - extra)) + t
                    e3 = np.array([e_w[0], e_w[1], g.tcp_z])
                    if ctx.reach_ok(arm, e3, a3):
                        end3 = e3
                        frac = fr
                        break
                if end3 is None:
                    continue
                s_eff = (0.95 if precise else 0.9) * s * frac
                J1 = (ex - s_eff * Vw[0]) ** 2 + (ey - s_eff * Vw[1]) ** 2 + rho2 * (eth - s_eff * w) ** 2
                gain = J0 - J1
                if gain <= 0.05:
                    continue
                if c.kind == "line":
                    gain *= 1.15
                travel = GAP + s_cmd * frac + extra
                margin = APPROACH_MARGIN if ctx.n_delta(g.alpha) < 2 else APPROACH_MARGIN_LEARNED
                slow_len = min(SLOW_LEN, margin + s_cmd * frac + extra, travel) if precise else 0.0
                # time estimate
                tt = 0.35 + 2.0 * (ctx.z_safe - g.tcp_z) / 250.0 + (travel - slow_len) / 50.0 + \
                    (slow_len / FINE_STEP) * STEP_T
                st = states.get(arm)
                if ctx.active == arm and st is not None:
                    cur = np.asarray(st["tcp_mm"], dtype=float)
                    ang = max(angle_between(st["approach_dir"], a3), angle_between(st["closing_dir"], c3, True))
                    tt += np.linalg.norm(cur - above3) / 250.0 + ang / 90.0
                else:
                    tt += np.linalg.norm(HOME[arm] - above3) / 250.0 + 1.0
                    if ctx.active is not None:
                        tt += 3.0
                    if not ctx.closed[arm]:
                        tt += 0.9
                val = gain / tt
                if best is None or val > best["val"]:
                    best = {"val": val, "arm": arm, "alpha": g.alpha, "u": np.array([uw[0], uw[1], 0.0]),
                            "a": a3, "c": c3, "pre3": pre3, "above3": above3, "end3": end3,
                            "s_cmd": s_cmd * frac, "time": tt, "ci": ci, "Vw": Vw, "w": w, "L": L,
                            "pred": (pose[0] + s_eff * Vw[0], pose[1] + s_eff * Vw[1],
                                     pose[2] + math.degrees(s_eff * w)),
                            "gain": gain, "kind": c.kind, "precise": precise, "slow_len": slow_len,
                            "extra": extra, "key": key, "delta_used": dl,
                            "cf": c.cf.copy(), "cn": c.n.copy(), "r": None if c.r is None else c.r.copy(),
                            "s_eff": s_eff}
                break
    return best

class Ctx:
    def __init__(self, robot):
        self.robot = robot
        self.tmpl = None
        self.h = 30.0
        self.mark_pose = None
        self.target = None
        self.pose = None
        self.cands = []
        self.geoms = []
        self.kappa = 1.0
        self.delta = 4.0
        self.dsamples = []
        self.dsamples_by_alpha = {}
        self.duds = {}
        self.csamples = []
        self.c0 = 30.0
        self.resid = []
        self.active = None
        self.closed = {"left": False, "right": False}
        self.z_safe = 100.0
        self.blocked = []
        self.reach = {"left": REACH, "right": REACH}
        self.slippery = False
        self.npush = 0
        self.raised = False
        self.need_better_view = False
        self.nshow = 0

    def delta_list(self, alpha):
        k = int(round(float(alpha)))
        if k not in self.dsamples_by_alpha:
            # prior: straight-down fingers reach about 4 mm beyond the finger model (round 1); tilted ones less
            self.dsamples_by_alpha[k] = [4.0 if k >= 89 else 0.0]
        return self.dsamples_by_alpha[k]

    def get_delta(self, alpha):
        lst = self.delta_list(alpha)
        return float(np.clip(np.median(lst[-5:]), -10.0, 20.0))

    def n_delta(self, alpha):
        return len(self.delta_list(alpha)) - 1

    def contact_resid(self, cf, n, alpha):
        """Correction of the tilt's offset for this contact of the object: the offsets measured by the last (up to 3)
        precise pushes there (within 8 mm and 20 degrees), shrunk towards the tilt's offset (weight n/(n+1));
        0 if none."""
        if not self.resid:
            return 0.0
        ang = math.degrees(math.atan2(float(n[1]), float(n[0])))
        k = int(round(float(alpha)))
        vals = [tv for (x, y, a, al, tv) in self.resid
                if al == k and math.hypot(x - float(cf[0]), y - float(cf[1])) < 8.0 and abs(wrap_deg(a - ang)) < 20.0]
        if not vals:
            return 0.0
        vals = vals[-3:]
        nc = float(len(vals))
        base = self.get_delta(alpha)
        return float(np.clip(nc / (nc + 1.0) * (float(np.mean(vals)) - base), -4.0, 4.0))

    def reach_ok(self, arm, tcp, a):
        b = BASE[arm]
        wp = np.asarray(tcp, dtype=float) - WRIST_D * np.asarray(a, dtype=float)
        d = math.sqrt((wp[0] - b[0]) ** 2 + (wp[1] - b[1]) ** 2 + (wp[2] - SHOULDER_Z) ** 2)
        hd = math.hypot(tcp[0] - b[0], tcp[1] - b[1])
        if d > self.reach[arm] or hd < 120.0:
            return False
        if tcp[1] < -395.0:
            return False
        if arm == "right" and tcp[0] < -170.0:
            return False
        if arm == "left" and tcp[0] > 170.0:
            return False
        return True

    def block(self, arm, alpha, xy):
        self.blocked.append((arm, float(alpha), float(xy[0]), float(xy[1])))

    def is_blocked(self, arm, alpha, xy):
        for (ar, al, x, y) in self.blocked:
            if ar == arm and abs(al - alpha) < 1.0 and math.hypot(x - xy[0], y - xy[1]) < 20.0:
                return True
        return False

    def time_left(self):
        return 100.0 - float(self.robot.time_s())


def show(ctx, label, img):
    if ctx.nshow >= 12:
        return
    try:
        ctx.robot.show(label, img)
        ctx.nshow += 1
    except Exception as ex:
        log("show failed", repr(ex))


def overlay(ctx, cams, label):
    try:
        head = None
        for c in cams:
            if c.name == "head":
                head = c
        if head is None or ctx.tmpl is None:
            return
        img = head.rgb.copy()
        for pose, col, z in ((ctx.target, (0, 255, 0), 0.0), (ctx.pose, (255, 0, 255), ctx.h)):
            if pose is None:
                continue
            w = Template.to_world(ctx.tmpl.p, pose)
            X = np.concatenate([w, np.full((w.shape[0], 1), z)], axis=1)
            u, v, zc = head.project(X)
            ok = np.isfinite(u) & np.isfinite(v) & (zc > 0)
            ui = np.round(u[ok]).astype(int)
            vi = np.round(v[ok]).astype(int)
            k = (ui >= 0) & (ui < head.W) & (vi >= 0) & (vi < head.H)
            img[vi[k], ui[k]] = col
        show(ctx, label, img)
    except Exception as ex:
        log("overlay failed", repr(ex))


def mv(ctx, arm, xyz, a, c, contact=False):
    r = ctx.robot.move(arm, [float(v) for v in xyz], [float(v) for v in a], [float(v) for v in c],
                       stop_on_contact=bool(contact))
    if not isinstance(r, dict):
        r = {"done": False, "moved": True, "why": "", "curved": False}
    return r


def cur_tcp(ctx, arm):
    return np.asarray(ctx.robot.state(arm)["tcp_mm"], dtype=float)


def back_off(ctx, arm):
    """Move the gripper 8 mm horizontally away from the object, then up to the safe height."""
    st = ctx.robot.state(arm)
    tcp = np.asarray(st["tcp_mm"], dtype=float)
    if tcp[2] >= ctx.z_safe - 2.0:
        return
    if ctx.pose is not None:
        d = unit([tcp[0] - ctx.pose[0], tcp[1] - ctx.pose[1]])
        if np.linalg.norm(d) > 0.5:
            mv(ctx, arm, [tcp[0] + 8.0 * d[0], tcp[1] + 8.0 * d[1], tcp[2]], st["approach_dir"], st["closing_dir"])
            tcp = cur_tcp(ctx, arm)
    mv(ctx, arm, [tcp[0], tcp[1], ctx.z_safe + 20.0], st["approach_dir"], st["closing_dir"])


def park(ctx, arm):
    back_off(ctx, arm)
    r = ctx.robot.home(arm)
    if isinstance(r, dict) and not r.get("moved", True):
        st = ctx.robot.state(arm)
        tcp = np.asarray(st["tcp_mm"], dtype=float)
        mv(ctx, arm, [tcp[0], tcp[1], max(tcp[2], 220.0)], st["approach_dir"], st["closing_dir"])
        ctx.robot.home(arm)
    if ctx.active == arm:
        ctx.active = None


def raise_arms(ctx):
    for arm in ARMS:
        sx = -1.0 if arm == "left" else 1.0
        for (x, y, z) in ((300.0, -330.0, 300.0), (300.0, -300.0, 260.0), (330.0, -280.0, 230.0)):
            r = mv(ctx, arm, [sx * x, y, z], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0])
            if r.get("moved", False):
                break
    ctx.raised = True


def execute_push(ctx, p):
    robot = ctx.robot
    arm = p["arm"]
    if ctx.active is not None and ctx.active != arm:
        park(ctx, ctx.active)
    fresh = ctx.active != arm
    ctx.active = arm
    if not ctx.closed[arm]:
        robot.set_gripper(arm, 0.0)
        ctx.closed[arm] = True
    a = p["a"]
    c = p["c"]
    zs = ctx.z_safe
    st = robot.state(arm)
    tcp = np.asarray(st["tcp_mm"], dtype=float)
    if tcp[2] < zs - 3.0:
        mv(ctx, arm, [tcp[0], tcp[1], zs], st["approach_dir"], st["closing_dir"])
    above = np.asarray(p["above3"], dtype=float)
    if fresh:
        # coming from home / a raised pose: turn the gripper high above the target first
        mv(ctx, arm, [above[0], above[1], max(zs, 150.0)], a, c)
    r = mv(ctx, arm, above, a, c)
    if not r.get("moved", False):
        tcp = cur_tcp(ctx, arm)
        r1 = mv(ctx, arm, [tcp[0], tcp[1], max(zs, tcp[2])], a, c)
        if r1.get("moved", False):
            r = mv(ctx, arm, above, a, c)
    tcp = cur_tcp(ctx, arm)
    if not r.get("moved", False) or np.linalg.norm(tcp - above) > 10.0:
        log("cannot get above", arm, np.round(above, 1), r.get("why"))
        ctx.block(arm, p["alpha"], above[:2])
        return None
    pre = np.asarray(p["pre3"], dtype=float)
    r = mv(ctx, arm, pre, a, c)
    tcp = cur_tcp(ctx, arm)
    if not r.get("moved", False) or np.linalg.norm(tcp - pre) > 6.0:
        log("cannot descend", r.get("why"), np.round(tcp, 1))
        mv(ctx, arm, above, a, c)
        ctx.block(arm, p["alpha"], above[:2])
        return None
    u3 = np.asarray(p["u"], dtype=float)
    end = np.asarray(p["end3"], dtype=float)
    precise = bool(p.get("precise", False))
    slow_len = float(p.get("slow_len", 0.0)) if precise else 0.0
    t_push0 = robot.time_s()
    # the fast part of the push (5 cm/s, stopping at a touch): to the end, or to where the slow stretch starts
    tgt = end - u3 * slow_len
    if float(np.dot(tgt - pre, u3)) < 1.0:
        tgt = pre.copy()
        r = {"moved": True, "why": "", "done": True}
    else:
        r = mv(ctx, arm, tgt, a, c, contact=True)
        if not r.get("moved", False):
            if precise:
                log("push approach refused", r.get("why"))
                mv(ctx, arm, above, a, c)
                ctx.block(arm, p["alpha"], above[:2])
                return None
            end = pre + (end - pre) * 0.5
            r = mv(ctx, arm, end, a, c, contact=True)
            if not r.get("moved", False):
                log("push refused", r.get("why"))
                mv(ctx, arm, above, a, c)
                ctx.block(arm, p["alpha"], above[:2])
                return None
    contact_stop = None
    why = str(r.get("why", ""))
    if "contact" in why:
        contact_stop = cur_tcp(ctx, arm)
    nsteps = 0
    if precise or contact_stop is not None:
        nsteps = step_to(ctx, arm, end, u3, a, c, slow_len, FINE_STEP if precise else 2.5)
    end_tcp = cur_tcp(ctx, arm)
    t_push1 = robot.time_s()
    back = end_tcp - u3 * 6.0
    mv(ctx, arm, back, a, c)
    mv(ctx, arm, [back[0], back[1], zs], a, c)
    log("push %s a=%.0f s=%.1f extra=%.1f offset=%.1f kind=%s precise=%s slow=%.1f steps=%d (%.2fs) "
        "contact_stop=%s end=%s" %
        (arm, p["alpha"], p["s_cmd"], p.get("extra", 0.0), p.get("delta_used", 0.0), p["kind"], precise, slow_len,
         nsteps,
         t_push1 - t_push0, contact_stop is not None, np.round(end_tcp, 1)))
    return {"end_tcp": end_tcp, "contact_stop": contact_stop}


def step_to(ctx, arm, end, u3, a, c, slow_len, fine_step):
    """Go on along u3 to `end` in small free moves: 2.5 mm steps until `slow_len` is left, then `fine_step`
    steps (a slow push: the object is let go at a low speed, so it does not slide on)."""
    base = cur_tcp(ctx, arm)
    rem0 = float(np.dot(np.asarray(end, dtype=float) - base, u3))
    done_d = 0.0
    n = 0
    while done_d < rem0 - 0.05 and n < 200:
        left = rem0 - done_d
        if left <= slow_len + 1e-6:
            st = fine_step
        else:
            st = min(2.5, left - slow_len)
        done_d = min(rem0, done_d + max(st, 0.2))
        nxt = base + u3 * done_d
        nxt[2] = end[2]
        rr = mv(ctx, arm, nxt, a, c)
        n += 1
        if not rr.get("moved", False) or "short" in str(rr.get("why", "")):
            log("step stopped:", rr.get("why"))
            break
        if ctx.time_left() < finish_reserve(ctx) + 0.8:
            break
    return n


def fit_object(ctx, cams, pred, wide=False):
    tm = ctx.tmpl
    half = 220.0 if wide else 70.0
    ext = tm.rmax + half + 12.0
    roi = roi_box(pred[0] - ext, pred[0] + ext, pred[1] - ext, pred[1] + ext)
    E = object_evidence(cams, ctx.h, roi)
    Es = cv2.GaussianBlur(E, (0, 0), 0.8)
    if wide:
        thetas = np.arange(0.0, 360.0, 3.0)
    else:
        thetas = pred[2] + np.arange(-32.0, 32.01, 2.0)
    cs = coarse_search(E, tm, thetas, pred[0], pred[1], half)
    if not cs:
        return None, None
    best = None
    for (sc, x, y, th) in distinct_peaks(cs, k=3):
        rx, ry, rth, rs = refine(Es, tm, x, y, th)
        if best is None or rs > best[3]:
            best = (rx, ry, rth, rs)
    q = Template.to_world(tm.ps, best[:3])
    fi, fj = world_to_grid(q[:, 0], q[:, 1])
    ev = ndimage.map_coordinates(E, [fj, fi], order=0, mode="constant", cval=0.0)
    known = float(np.mean(np.abs(ev) > 0.2))
    posf = float(np.mean(ev > 0.2))
    th = pred[2] + wrap_deg(best[2] - pred[2])
    return (best[0], best[1], th), {"score": best[3], "known": known, "ratio": posf / max(known, 1e-6)}


def poor(q):
    return q is None or q["ratio"] < 0.8 or q["known"] < 0.3


def look_fit(ctx, pred):
    cams = make_cams(ctx.robot.look())
    pose, q = fit_object(ctx, cams, pred)
    if poor(q):
        p2, q2 = fit_object(ctx, cams, pred if pose is None else pose, wide=True)
        if p2 is not None and (q is None or q2["score"] > q["score"]):
            pose, q = p2, q2
    return pose, q, cams


def observe(ctx, pred, check_rest):
    pose, q, cams = look_fit(ctx, pred)
    if poor(q) and ctx.active is not None:
        # get the pushing arm out of the view
        st = ctx.robot.state(ctx.active)
        tcp = np.asarray(st["tcp_mm"], dtype=float)
        mv(ctx, ctx.active, [tcp[0], tcp[1], max(tcp[2], 250.0)], st["approach_dir"], st["closing_dir"])
        pose, q, cams = look_fit(ctx, pred)
        if poor(q):
            park(ctx, ctx.active)
            pose, q, cams = look_fit(ctx, pred)
    if check_rest and pose is not None:
        for _ in range(6):
            ctx.robot.wait(0.3)
            p2, q2, cams = look_fit(ctx, pose)
            if p2 is None:
                break
            moved = math.hypot(p2[0] - pose[0], p2[1] - pose[1]) > 0.8 or abs(wrap_deg(p2[2] - pose[2])) > 0.5
            pose, q = p2, q2
            if not moved:
                break
            ctx.slippery = True
    return pose, q, cams


def gap_along(tm, pose, tcp_xy, u2):
    """Distance from the TCP along u to the object's boundary (min over the fingers' width)."""
    qt = Template.to_obj(np.asarray(tcp_xy, dtype=float)[None, :2], pose)[0]
    uo = rot2(pose[2]).T @ np.asarray(u2, dtype=float)
    to = np.array([-uo[1], uo[0]])
    ks = np.arange(-27.0, 27.01, 3.0)
    ds = np.arange(-8.0, 45.01, 0.5)
    P = qt[None, None, :] + ks[:, None, None] * to[None, None, :] + ds[None, :, None] * uo[None, None, :]
    sv = tm.sdf_at(P.reshape(-1, 2)).reshape(len(ks), len(ds))
    inside = sv < 0.0
    anyin = inside.any(axis=1)
    if not anyin.any():
        return None
    first = np.argmax(inside, axis=1)
    return float(np.min(np.where(anyin, ds[first], np.inf)))


def learn(ctx, p, info, old, new):
    """Learn from a push's outcome. The planned contact point of the object should move along u by the
    commanded travel past the modelled contact (s_cmd + extra); what it moved more is the overshoot (the
    pusher's real reach beyond the model plus what the object slid on after the pusher stopped). For the
    precise (slow-ended) pushes the offset delta is set so that this overshoot vanishes.
    Returns "dud" when the object did not move at all."""
    tm = ctx.tmpl
    u2 = np.asarray(p["u"][:2], dtype=float)
    dx = new[0] - old[0]
    dy = new[1] - old[1]
    dth_deg = wrap_deg(new[2] - old[2])
    dth = math.radians(dth_deg)
    cf = np.asarray(p["cf"], dtype=float)
    w_old = Template.to_world(cf[None, :], old)[0]
    w_new = Template.to_world(cf[None, :], new)[0]
    d_act = float((w_new - w_old) @ u2)
    s_plan = float(p["s_cmd"]) + float(p.get("extra", 0.0))
    over = d_act - s_plan
    try:
        g_end = gap_along(tm, new, info["end_tcp"][:2], u2)
    except Exception:
        g_end = None
    Vw = p["Vw"]
    w = p["w"]
    rho2 = tm.rho ** 2
    gg = float(Vw @ Vw) + rho2 * w * w
    s_act = (dx * Vw[0] + dy * Vw[1] + rho2 * w * dth) / max(gg, 1e-9)
    # a still object is re-observed within about 0.2 mm and 0.2 degrees (0.7 mm with the arm elsewhere)
    moved = math.hypot(dx, dy) > 0.8 or abs(dth_deg) > 0.6 or d_act > 0.8
    res = "ok"
    dlist = ctx.delta_list(p["alpha"])
    d_used = float(p.get("delta_used", ctx.get_delta(p["alpha"])))
    if not moved:
        if s_plan >= 1.0:
            key = p.get("key")
            ctx.duds[key] = int(ctx.duds.get(key, 0)) + 1
            res = "dud"
        if p.get("precise", False):
            # the pusher stopped short of the object: its reach is at most this
            dlist.append(d_used - s_plan - 1.0)
    elif p.get("precise", False):
        if abs(dth_deg) < 15.0 and -12.0 < over < 25.0:
            dlist.append(d_used + over)
            if "cn" in p:
                # the offset measured at this contact (absolute), for contact_resid
                cn = p["cn"]
                ctx.resid.append((float(cf[0]), float(cf[1]), math.degrees(math.atan2(float(cn[1]), float(cn[0]))),
                                  int(round(float(p["alpha"]))), float(d_used + over)))
    else:
        if p["s_cmd"] >= 20.0:
            ratio = float(np.clip(s_act / p["s_cmd"], 0.3, 3.0))
            ctx.kappa = float(np.clip(0.6 * ctx.kappa + 0.4 * ratio, 0.6, 1.8))
    ctx.delta = ctx.get_delta(p["alpha"])
    pr = p.get("pred", old)
    log("learn: moved (%.1f, %.1f, %.1f deg) predicted (%.1f, %.1f, %.1f deg) contact pt %.1f / plan %.1f "
        "(over %.1f) gap_end %s s_act %.1f, precise %s, alpha %.0f delta %.1f -> %.1f, kappa %.2f %s" %
        (dx, dy, dth_deg, pr[0] - old[0], pr[1] - old[1], wrap_deg(pr[2] - old[2]), d_act, s_plan, over,
         "-" if g_end is None else "%.1f" % g_end, s_act, p.get("precise", False), p["alpha"], d_used, ctx.delta,
         ctx.kappa, res))
    if res == "ok":
        try:
            learn_rotation(ctx, p, d_act, dth)
        except Exception as ex:
            log("learn_rotation failed", repr(ex))
    return res


def learn_rotation(ctx, p, d_act, dth):
    """The push model's friction radius c (w = (r x u) / (c^2 + r^2) per mm of contact travel) from the observed
    rotation of point pushes; c is kept between 0.6 of its first value and the object's largest radius."""
    tm = ctx.tmpl
    r = p.get("r")
    w_plan = float(p.get("w", 0.0))
    if r is None or p.get("kind") != "point" or abs(w_plan) < 1e-6 or d_act < 2.5:
        return
    if not p.get("precise", False):
        return  # a fast push lets the object spin on: its rotation says little about the quasi-static model
    if abs(w_plan * d_act) < math.radians(1.5) or abs(w_plan * d_act) > math.radians(15.0):
        return
    r = np.asarray(r, dtype=float)
    r2 = float(r @ r)
    k_old = tm.cfric ** 2 + r2
    w_obs = dth / d_act
    lo = 0.6 * ctx.c0
    hi = max(ctx.c0, 0.95 * tm.rmax)
    if w_obs * w_plan <= 0.0:
        c2 = hi * hi
    else:
        c2 = k_old * (w_plan / w_obs) - r2
        c2 = float(np.clip(c2, lo * lo, hi * hi))
    ctx.csamples.append(c2)
    c_new = float(np.clip(math.sqrt(float(np.median(ctx.csamples[-5:]))), lo, hi))
    log("rotation: predicted %.1f deg, observed %.1f deg -> c sample %.1f, c %.1f (was %.1f, first %.1f)" %
        (math.degrees(w_plan * d_act), math.degrees(dth), math.sqrt(c2), c_new, tm.cfric, ctx.c0))
    if abs(c_new - tm.cfric) > 0.05 * tm.cfric:
        tm.cfric = c_new
        ctx.cands = make_candidates(tm)
        log("candidates rebuilt: %d" % len(ctx.cands))


def symmetry_angles(tm):
    out = [0.0]
    for phi in (90.0, 180.0, 270.0):
        if tm.coverage((0.0, 0.0, phi), (0.0, 0.0, 0.0)) > 0.93:
            out.append(phi)
    return out


def effective_target(ctx, sym):
    mp = ctx.mark_pose
    best = None
    for phi in sym:
        th = mp[2] + phi
        d = wrap_deg(th - ctx.pose[2])
        if best is None or abs(d) < abs(best):
            best = d
    return (mp[0], mp[1], ctx.pose[2] + best)


def finish_reserve(ctx):
    r = 1.2
    for arm in ARMS:
        if ctx.raised or ctx.active == arm:
            r += 3.0
        if ctx.closed[arm]:
            r += 1.0
    return r


def perceive(ctx, cams):
    det = detect_object(cams)
    if det is None:
        log("no object found")
        return False
    h, bbox = det
    bt = build_template(cams, h, bbox)
    if bt is None:
        log("no template")
        return False
    tm, mask, free_frac = bt
    log("object: h %.1f area %.0f mm2 centroid (%.1f, %.1f) rmax %.1f free ring %.2f" %
        (h, tm.area, tm.c0[0], tm.c0[1], tm.rmax, free_frac))
    mk = detect_mark(ctx.robot, cams, tm, mask)
    if mk is None:
        log("no mark found")
        return False
    ctx.h = h
    ctx.tmpl = tm
    ctx.mark_pose = mk["pose"]
    ctx.target = mk["pose"]
    ctx.pose = (float(tm.c0[0]), float(tm.c0[1]), 0.0)
    ctx.need_better_view = free_frac < 0.8 or mk["unknown"] > 0.12 or mk["score"] < 0.3
    return True


def main(ctx):
    robot = ctx.robot
    cams = make_cams(robot.look())
    for cam in cams:
        log("cam %s calib err %.2f off %.1f" % (cam.name, cam.calib_err, cam.off))
    fm = measure_fingers(robot, cams)
    w_tip, taper = (fm if fm is not None else (W_TIP + 3.0, TAPER))
    log("finger model: half-thickness %.1f at the tips, taper %.3f" % (w_tip, taper))
    ok = perceive(ctx, cams)
    if not ok or ctx.need_better_view:
        log("raising the arms for a clearer view")
        raise_arms(ctx)
        cams2 = make_cams(robot.look())
        saved = (ctx.tmpl, ctx.mark_pose, ctx.target, ctx.pose, ctx.h)
        if perceive(ctx, cams2):
            cams = cams2
        elif ok:
            ctx.tmpl, ctx.mark_pose, ctx.target, ctx.pose, ctx.h = saved
        else:
            return
    overlay(ctx, cams, "start: object (magenta) and mark (green)")
    tm = ctx.tmpl
    ctx.z_safe = ctx.h + 62.0
    fp = finger_points(w_tip, taper)
    ctx.geoms = [PusherGeom(a, ctx.h, fp) for a in ALPHAS]
    for g in ctx.geoms:
        log("pusher alpha %.0f ok %s tcp_z %.1f L %.1f" % (g.alpha, g.ok, g.tcp_z, g.L))
    ctx.c0 = float(tm.cfric)
    ctx.csamples = [ctx.c0 ** 2]  # prior sample
    ctx.cands = make_candidates(tm)
    sym = symmetry_angles(tm)
    log("candidates %d symmetry %s friction radius %.1f rho %.1f" % (len(ctx.cands), sym, tm.cfric, tm.rho))
    best_cov = -1.0
    stall = 0
    fails = 0
    while True:
        ctx.target = effective_target(ctx, sym)
        cov = tm.coverage(ctx.pose, ctx.target)
        ex = ctx.target[0] - ctx.pose[0]
        ey = ctx.target[1] - ctx.pose[1]
        eth = wrap_deg(ctx.target[2] - ctx.pose[2])
        tl = ctx.time_left()
        log("t=%.1f pose (%.1f, %.1f, %.1f) err (%.1f, %.1f, %.1f) coverage %.3f" %
            (100.0 - tl, ctx.pose[0], ctx.pose[1], ctx.pose[2], ex, ey, eth, cov))
        if cov >= 0.95:
            # (episodes judged successful ended as low as 0.913 internal; 0.95 leaves a margin and saves time)
            log("done: coverage %.3f" % cov)
            break
        if cov > best_cov + 0.004:
            best_cov = cov
            stall = 0
        else:
            stall += 1
        if (stall >= 3 and cov >= 0.94) or (stall >= 7 and cov >= 0.92):
            log("done (stalled %d): coverage %.3f" % (stall, cov))
            break
        reserve = finish_reserve(ctx)
        if tl < reserve + 2.5:
            break
        p = plan_push(ctx)
        if p is None:
            log("no feasible push")
            if ctx.active is not None and fails < 3:
                fails += 1
                park(ctx, ctx.active)
                continue
            break
        if tl < reserve + p["time"] + 1.0:
            log("not enough time for another push")
            break
        old = ctx.pose
        info = execute_push(ctx, p)
        if info is None:
            fails += 1
            if fails > 14:
                break
            continue
        ctx.npush += 1
        newp, q, cams = observe(ctx, p["pred"], ctx.slippery or ctx.npush <= 2)
        if newp is None:
            log("object lost")
            break
        res = learn(ctx, p, info, old, newp)
        ctx.pose = newp
        if res == "dud" and ctx.active is not None and int(ctx.duds.get(p.get("key"), 0)) >= 2:
            # the same push missed twice: perhaps the arm hid part of the object; look again with the arm away
            # (a single miss is usually the contact offset's spread: the next try there goes 2.5 mm deeper)
            log("dud push: parking %s and looking again" % ctx.active)
            park(ctx, ctx.active)
            p2, q2, cams2 = look_fit(ctx, ctx.pose)
            if p2 is not None and not poor(q2):
                log("re-observed pose (%.1f, %.1f, %.1f)" % (p2[0], p2[1], p2[2]))
                ctx.pose = p2
                cams = cams2
    overlay(ctx, cams, "end of pushing")


def finish(ctx):
    robot = ctx.robot
    for arm in ARMS:
        st = robot.state(arm)
        tcp = np.asarray(st["tcp_mm"], dtype=float)
        a = np.asarray(st["approach_dir"], dtype=float)
        at_home = float(np.linalg.norm(tcp - HOME[arm])) < 25.0 and a[1] > 0.97
        if not at_home:
            back_off(ctx, arm)
        st = robot.state(arm)
        if ctx.closed[arm] or float(st.get("commanded_mm", 88.0)) < 80.0 or float(st.get("opening_mm", 88.0)) < 75.0:
            robot.set_gripper(arm, 88.0)
            ctx.closed[arm] = False
        if not at_home:
            r = robot.home(arm)
            if isinstance(r, dict) and not r.get("moved", True):
                st = robot.state(arm)
                tcp = np.asarray(st["tcp_mm"], dtype=float)
                mv(ctx, arm, [tcp[0], tcp[1], max(tcp[2], 220.0)], st["approach_dir"], st["closing_dir"])
                robot.home(arm)
        if ctx.active == arm:
            ctx.active = None


def run(robot, task):
    ctx = Ctx(robot)
    try:
        main(ctx)
    except Exception as ex:
        log("main error:", repr(ex))
    try:
        finish(ctx)
    except Exception as ex:
        log("finish error:", repr(ex))
