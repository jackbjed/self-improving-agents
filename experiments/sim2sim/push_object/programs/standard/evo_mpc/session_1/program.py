"""Push a letter-shaped object onto the marked area of the same letter.

Outline:
  * perception on a 2 mm table grid, by projecting grid cells into every camera and
    comparing with the depth there (exact simulator depth):
      - object top face (at its height h) -> template of the letter's footprint
      - flat cells classified by colour (table wood vs. anything else) -> marked area
  * the mark pose = best placement of the object's own footprint on the mark evidence
  * closed-loop control with two primitives, both with a closed gripper (fingers down, or tilted for reach):
      - push: a straight push at 5 cm/s (stop_on_contact speed) from a contact on the object's side;
        quasi-static prediction, its rotation scaled by a learned efficiency;
      - turn: the fingers set against a side face far from the centroid, then the gripper turned about a
        vertical axis through the predicted centre of rotation (turn_gripper);
    candidates of both kinds are proposed analytically; when the world model is available the best of them
    are simulated there (the object rebuilt from its seen outline) and the one with the best predicted
    outcome per second is executed; observe, learn, repeat.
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
OBJ = "w_obj"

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


def fl(v):
    return [float(x) for x in v]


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
        # (zlo 1.8: a ray just past the object's camera-facing edge can meet its side face a little below the top
        # and grow the footprint towards the camera by ~1 mm; a tighter 1.0 was tried (v25) but not kept: the
        # target's depth is only "exact to about a millimetre" and a tighter band could erode the footprint there)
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
        # the measured table surface is not exactly at z = 0 (the practice renderer reads it 1.4 .. 1.7 mm higher,
        # growing with distance): be generous, the object is far thicker than this
        st, ui, vi = cam.status(XX, YY, 0.0, 4.0, 6.0, 5.0, 1e9)
        hit = (st == 1) & ~rz & ~block
        if cam.name == "head":
            head_info = (st, ui, vi, hit.copy())
        hit &= ~have
        if int(hit.sum()) < 300:
            continue
        cols = cam.rgb[vi[hit], ui[hit]]
        cs = color_stats(cols)
        mk = classify_mark(cols, cs)
        log("flat %s: n %d table chroma %s S %.0f marked %d" % (cam.name, int(hit.sum()), np.round(cs["mu"], 3),
                                                                 cs["Smed"], int(mk.sum())))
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
        P = P[(P[:, 2] > 7.0) & (P[:, 2] < 110.0)]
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
    log("flat labels: mark %d table %d unknown %d" % (int(M0.sum()), int(T.sum()), int((lab == 0).sum())))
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
    log("mark: variant %s score %.3f pose (%.1f, %.1f, %.1f) unknown %.2f" % (name, chosen[0], chosen[1], chosen[2],
                                                                               chosen[3], unknown))
    return {"pose": (chosen[1], chosen[2], chosen[3]), "score": chosen[0], "unknown": unknown, "lab": lab}


# ================================================================================================ the pusher
# The fingers are wedges: thin at the tips, about 35 mm thick at the root, 86 mm long (the wrist cameras see
# only their thin ends: a measurement from them underestimates the taper; practice pushes showed the contact
# ~5 mm earlier than a thin-finger model predicts).
W_TIP = 4.5                       # half-thickness of the closed finger pair at the tips
TAPER = (35.0 - 4.5) / 86.0       # it grows to ~35 at the root, 86 mm up
CLEARANCE = 4.5                   # lowest finger point above the table while pushing
GAP = 14.0                        # free travel before the expected contact
PRE_MARGIN = 7.0                  # clearance of the descending fingers from the object
# finger pitch below horizontal (90 = straight down).  At ~70 the wedge's front face is vertical: the push is
# horizontal (straight down, the slanted face presses the object's top rim down and the push rotates it less)
ALPHAS = (70.0, 80.0, 90.0, 60.0, 50.0)
S_MAX = 100.0
ROT_MAX = math.radians(25.0)
REACH = 512.0
WRIST_D = 238.0
SHOULDER_Z = 112.0
DELTA0 = -2.0                     # mm: prior correction of the finger front (target pushes: -1 .. -3)
GAP_T = 8.0                       # free travel before the contact in a turn (smaller: less overshoot)
TURN_MAX = 50.0                   # deg: the most a turn action asks of the object
TURN_CMD_MAX = 75.0               # deg: the most a turn action turns the gripper
ROT_TOL = 2.0                     # deg: below this rotation error no turn is planned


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
        self.fmin = 0.0
        self.fmax = 0.0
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
        self.fmin = float(self.fp[:, 0].min())
        self.fmax = float(self.fp[:, 0].max())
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
    n0 = tmpl.normal_at(q)
    sd = tmpl.sdf_at(q)
    b = q - n0 * sd[:, None]
    ks = np.arange(-30.0, 30.01, 3.0)
    ds = np.arange(0.0, 16.01, 0.5)
    c2 = tmpl.cfric ** 2
    cos_lim = math.cos(math.radians(24.0))
    cands = []
    # pushes along the face normal, and oblique ones (+-20 deg, inside the finger's friction cone): an object
    # whose faces do not point the way it must go is otherwise pushed in a zig-zag (target round 2, an A)
    for off in (0.0, 20.0, -20.0):
        n = n0 @ rot2(off).T
        tau = np.stack([-n[:, 1], n[:, 0]], axis=1)
        P = (b[:, None, None, :] + ks[None, :, None, None] * tau[:, None, None, :]
             + (6.0 - ds)[None, None, :, None] * n[:, None, None, :])
        sv = tmpl.sdf_at(P.reshape(-1, 2)).reshape(len(b), len(ks), len(ds))
        inside = sv < 0.0
        anyin = inside.any(axis=2)
        first = np.argmax(inside, axis=2)
        dk = np.where(anyin, ds[first], np.inf)
        for i in range(len(b)):
            if off != 0.0 and i % 2:
                continue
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
            if off == 0.0 and kmax - kmin >= 9.0 and kmin - 1.0 <= kc <= kmax + 1.0:
                V = u.copy()
                w = 0.0
                kind = "line"
            else:
                kidx = int(np.argmin(np.abs(ks - np.clip(kc, kmin, kmax)) + np.where(inK, 0.0, 1e6)))
                r = b[i] + ks[kidx] * tau[i] + n[i] * (6.0 - d[kidx])
                w = float((r[0] * u[1] - r[1] * u[0]) / (c2 + r @ r))
                V = u - w * np.array([-r[1], r[0]])
                kind = "point" if off == 0.0 else "oblique"
                if float(V @ u) / max(float(np.linalg.norm(V)), 1e-9) < cos_lim:
                    continue
            cf = b[i] + n[i] * (6.0 - dmin)
            cands.append(Cand(b[i].copy(), n[i].copy(), tau[i].copy(), cf, V, w, kind, kmax - kmin))
    return cands


def angle_between(a1, a2, sign_free=False):
    d = float(np.dot(unit(a1), unit(a2)))
    if sign_free:
        d = abs(d)
    return math.degrees(math.acos(max(-1.0, min(1.0, d))))


# ================================================================================================ context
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
        self.kappa = 1.0          # real / commanded push travel of the object
        self.rot_eff = 0.5        # real / quasi-static-predicted rotation of a straight push
        self.turn_gain = 2.0      # commanded / obtained rotation of a turn (world-model lab: ~0.45 obtained)
        self.cor_k = 1.0
        self.delta_a = {}         # per finger pitch: correction of the finger front's offset L (mm)
        self.dsamples_a = {}
        self.active = None
        self.closed = {"left": False, "right": False}
        self.z_safe = 100.0
        self.blocked = []
        self.bad_turn = set()
        self.reach = {"left": REACH, "right": REACH}
        self.slippery = False
        self.npush = 0
        self.raised = False
        self.need_better_view = False
        self.nshow = 0
        self.wm = None
        self.wm_kt = 1.0          # real / model-predicted translation
        self.wm_kr = {"push": 1.0, "turn": 1.0}   # real / model-predicted rotation (target: 1.5 .. 4)
        self.turn_trust = 1.0     # halved by every turn that did not turn the object
        self.recovery = False     # planning only to bring the object back within the arms' working room
        self.rot_step = 20.0      # deg a rotation action achieves (learned)
        self.refit_aborts = 0     # approaches aborted in a row because the object had moved
        self.push_extra = {}      # (contact, arm) -> extra depth after pushes there that did not move the object
        self.wm_blocked = set()   # approaches the world model saw blocked (this decision)
        self.verifies = 0         # clean-look checks before finishing that sent the robot back to work
        self.sym = [0.0]

    def reach_ok(self, arm, tcp, a):
        b = BASE[arm]
        a = np.asarray(a, dtype=float)
        wp = np.asarray(tcp, dtype=float) - WRIST_D * a
        d = math.sqrt((wp[0] - b[0]) ** 2 + (wp[1] - b[1]) ** 2 + (wp[2] - SHOULDER_Z) ** 2)
        hd = math.hypot(tcp[0] - b[0], tcp[1] - b[1])
        lim = self.reach[arm]
        # fingers tilted back towards the arm's base (a pull from the far side): the wrist then reaches less far
        # (the world model saw such descents blocked 17 mm short of the table)
        if hd > 1.0 and (a[0] * (b[0] - tcp[0]) + a[1] * (b[1] - tcp[1])) / hd > 0.1:
            lim -= 25.0
        if d > lim or hd < 175.0:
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
        near = 0
        for (ar, al, x, y) in self.blocked:
            if ar != arm:
                continue
            d = math.hypot(x - xy[0], y - xy[1])
            if abs(al - alpha) < 1.0 and d < 30.0:
                return True
            if d < 70.0:
                near += 1
        return near >= 3          # this arm failed again and again around here, whatever the pitch

    def delta(self, alpha):
        return self.delta_a.get(float(alpha), DELTA0)

    def add_dsample(self, alpha, s):
        k = float(alpha)
        self.dsamples_a.setdefault(k, [DELTA0]).append(float(s))
        self.delta_a[k] = float(np.clip(np.median(self.dsamples_a[k]), -10.0, 10.0))

    def time_left(self):
        return 100.0 - float(self.robot.time_s())

    def safe_heights(self):
        """heights to travel at above the object: the usual one, then lower ones (fingertips still >= ~15 mm above
        the object's top) for places near the arm's reach, where a high wrist is out of reach."""
        return (self.z_safe, self.h + 45.0, self.h + 32.0)

    def approach_z(self, arm, xy, a):
        for z in self.safe_heights():
            if self.reach_ok(arm, np.array([xy[0], xy[1], z]), a):
                return float(z)
        return None

    def geom(self, alpha):
        for g in self.geoms:
            if abs(g.alpha - alpha) < 0.5:
                return g
        return None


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


# ================================================================================================ moving
def mv(ctx, arm, xyz, a, c, contact=False):
    r = ctx.robot.move(arm, [float(v) for v in xyz], [float(v) for v in a], [float(v) for v in c],
                       stop_on_contact=bool(contact))
    if not isinstance(r, dict):
        r = {"done": False, "moved": True, "why": "", "curved": False}
    return r


def cur_tcp(ctx, arm):
    return np.asarray(ctx.robot.state(arm)["tcp_mm"], dtype=float)


def lift(ctx, arm, a=None, c=None, extra=0.0):
    """straight up to the highest travel height the arm can reach here."""
    st = ctx.robot.state(arm)
    tcp = np.asarray(st["tcp_mm"], dtype=float)
    a = st["approach_dir"] if a is None else a
    c = st["closing_dir"] if c is None else c
    for z in ctx.safe_heights():
        z = z + extra if z == ctx.z_safe else z
        if tcp[2] >= z - 2.0:
            return True
        r = mv(ctx, arm, [tcp[0], tcp[1], z], a, c)
        if r.get("moved", False):
            return True
    return False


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
    lift(ctx, arm, extra=20.0)


NEUTRAL = {"left": np.array([-200.0, -220.0, 210.0]), "right": np.array([200.0, -220.0, 210.0])}
DOWN = np.array([0.0, 0.0, -1.0])
XDIR = np.array([1.0, 0.0, 0.0])


def go_neutral(ctx, arm):
    """a roomy pose above the table in front of the arm: from there home() and other moves are safe."""
    r = mv(ctx, arm, NEUTRAL[arm], DOWN, XDIR)
    if not r.get("moved", False):
        st = ctx.robot.state(arm)
        tcp = np.asarray(st["tcp_mm"], dtype=float)
        mv(ctx, arm, [tcp[0], tcp[1], max(tcp[2], 210.0)], st["approach_dir"], st["closing_dir"])
        r = mv(ctx, arm, NEUTRAL[arm], DOWN, XDIR)
    return r.get("moved", False)


def safe_home(ctx, arm):
    """home() turns the joints directly: from a cramped pose (near the arm's base, or low) that can swing the
    arm through the table or behind the robot, so go by the neutral pose then."""
    st = ctx.robot.state(arm)
    tcp = np.asarray(st["tcp_mm"], dtype=float)
    hd = float(np.linalg.norm(tcp[:2] - BASE[arm]))
    if hd < 230.0 or tcp[2] < 60.0 or abs(tcp[0] - BASE[arm][0]) > 260.0:
        go_neutral(ctx, arm)
    r = ctx.robot.home(arm)
    if isinstance(r, dict) and (not r.get("moved", True) or "short" in str(r.get("why", ""))):
        go_neutral(ctx, arm)
        ctx.robot.home(arm)


def park(ctx, arm):
    back_off(ctx, arm)
    safe_home(ctx, arm)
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


def prepare_arm(ctx, arm):
    if ctx.active is not None and ctx.active != arm:
        park(ctx, ctx.active)
    fresh = ctx.active != arm
    ctx.active = arm
    if not ctx.closed[arm]:
        ctx.robot.set_gripper(arm, 0.0)
        ctx.closed[arm] = True
    return fresh


def landing_clear(ctx, p):
    """A fresh look (no robot time): are there raised points (the object) where the fingers will land?"""
    g = ctx.geom(p["alpha"])
    if g is None:
        return True
    try:
        cams = make_cams(ctx.robot.look())
    except Exception as ex:
        log("look failed", repr(ex))
        return True
    u = unit(p["u"][:2])
    tau = np.array([-u[1], u[0]])
    pre = np.asarray(p["pre3"], dtype=float)
    cnt = 0
    for cam in cams:
        P = cam.P.reshape(-1, 3)
        ok = np.all(np.isfinite(P), axis=1)
        P = P[ok]
        P = P[(P[:, 2] > 6.0) & (P[:, 2] < ctx.h + 12.0)]
        if P.shape[0] == 0:
            continue
        P = P[~robot_zone_xy(P[:, 0], P[:, 1])]
        d = P[:, :2] - pre[None, :2]
        f = d @ u
        q = d @ tau
        inside = (f >= g.fmin - 3.0) & (f <= g.fmax + 3.0) & (np.abs(q) <= 33.0)
        cnt = max(cnt, int(inside.sum()))
    if cnt > 12:
        log("landing spot not clear: %d raised points under the fingers" % cnt)
        return False
    # has the object moved since it was last seen (a slippery one still sliding)?  The plan is then stale.
    # (only a well-seen fit counts: the gripper above hides part of the object; and at most twice in a row, so
    # that a biased fit cannot stall the episode)
    if ctx.refit_aborts < 2:
        try:
            pose, q = fit_object(ctx, cams, ctx.pose)
            if pose is not None and q is not None and q["known"] > 0.6 and q["ratio"] > 0.9:
                dd = math.hypot(pose[0] - ctx.pose[0], pose[1] - ctx.pose[1])
                da = abs(wrap_deg(pose[2] - ctx.pose[2]))
                if dd > 4.0 or da > 3.0:
                    log("object moved since planning (%.1f mm, %.1f deg): replanning" % (dd, da))
                    ctx.slippery = True
                    ctx.refit_aborts += 1
                    return False
        except Exception as ex:
            log("landing refit failed", repr(ex))
    return True


def approach(ctx, p):
    """Bring the closed gripper above the pre-contact point and down to it: "ok", "blocked" or "unclear"."""
    robot = ctx.robot
    arm = p["arm"]
    fresh = prepare_arm(ctx, arm)
    a = p["a"]
    c = p["c"]
    zs = ctx.z_safe
    lift(ctx, arm)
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
        if not r.get("moved", False) and go_neutral(ctx, arm):
            mv(ctx, arm, [above[0], above[1], max(zs, 150.0)], a, c)
            r = mv(ctx, arm, above, a, c)
    tcp = cur_tcp(ctx, arm)
    if not r.get("moved", False) or np.linalg.norm(tcp - above) > 10.0:
        log("cannot get above", arm, np.round(above, 1), r.get("why"))
        ctx.block(arm, p["alpha"], above[:2])
        return "blocked"
    if not landing_clear(ctx, p):
        return "unclear"
    pre = np.asarray(p["pre3"], dtype=float)
    r = mv(ctx, arm, pre, a, c)
    tcp = cur_tcp(ctx, arm)
    if not r.get("moved", False) or np.linalg.norm(tcp - pre) > 6.0:
        log("cannot descend", r.get("why"), np.round(tcp, 1))
        mv(ctx, arm, above, a, c)
        ctx.block(arm, p["alpha"], above[:2])
        return "blocked"
    return "ok"


def execute_push(ctx, p):
    st = approach(ctx, p)
    if st != "ok":
        return st
    arm = p["arm"]
    a = p["a"]
    c = p["c"]
    zs = ctx.z_safe
    pre = np.asarray(p["pre3"], dtype=float)
    u3 = np.asarray(p["u"], dtype=float)
    end = np.asarray(p["end3"], dtype=float)
    r = mv(ctx, arm, end, a, c, contact=True)
    if not r.get("moved", False):
        end = pre + (end - pre) * 0.5
        r = mv(ctx, arm, end, a, c, contact=True)
        if not r.get("moved", False):
            log("push refused", r.get("why"))
            mv(ctx, arm, p["above3"], a, c)
            ctx.block(arm, p["alpha"], p["above3"][:2])
            return "blocked"
    contact_stop = None
    why = str(r.get("why", ""))
    if "contact" in why:
        tcp = cur_tcp(ctx, arm)
        contact_stop = tcp.copy()
        # pushed blind at the normal speed in short steps: at most 25 mm, then look again (a long blind push let a
        # grippy Y turn until its notch closed round the fingers: flagged gripped in practice)
        rem = min(float(np.dot(end - tcp, u3)), 25.0)
        if rem > 1.0:
            nstep = int(math.ceil(rem / 4.0))
            for k in range(1, nstep + 1):
                nxt = tcp + u3 * min(rem, 4.0 * k)
                nxt[2] = end[2]
                rr = mv(ctx, arm, nxt, a, c)
                if not rr.get("moved", False) or "short" in str(rr.get("why", "")):
                    break
                # a heavy, grippy object: the fingers must not climb its edge (pressing on it from above /
                # touching it with both fingers): the measured tool point rising means they do
                if cur_tcp(ctx, arm)[2] > end[2] + 1.5:
                    log("push aborted: the fingers ride up the object's edge")
                    break
    end_tcp = cur_tcp(ctx, arm)
    back = end_tcp - u3 * 6.0
    mv(ctx, arm, back, a, c)
    lift(ctx, arm, a, c)
    log("push %s a=%.0f s=%.1f kind=%s contact_stop=%s end=%s" % (arm, p["alpha"], p["s_cmd"], p["kind"],
                                                                  contact_stop is not None, np.round(end_tcp, 1)))
    return {"end_tcp": end_tcp, "contact_stop": contact_stop}


def execute_turn(ctx, p):
    st = approach(ctx, p)
    if st != "ok":
        return st
    robot = ctx.robot
    arm = p["arm"]
    phi = float(p["phi"])
    done_phi = 0.0
    why = ""
    nheavy = 0
    for (q3, aq, cq, ang) in arc_waypoints(p, phi):
        r = mv(ctx, arm, q3, aq, cq, contact=True)
        w = str(r.get("why", ""))
        if not r.get("moved", False):
            why = "refused: " + w[:40]
            break
        if "contact" in w:
            # a heavy object stops the slow move: this segment at the normal speed (short, so no fling)
            nheavy += 1
            r = mv(ctx, arm, q3, aq, cq)
            w = str(r.get("why", ""))
            if not r.get("moved", False) or "short" in w:
                why = "held: " + w[:40]
                break
            if cur_tcp(ctx, arm)[2] > q3[2] + 1.5:
                why = "the fingers ride up the object's edge"
                done_phi = ang
                break
        elif "short" in w:
            why = "held: " + w[:40]
            break
        done_phi = ang
    if abs(done_phi) < 1e-6 and why.startswith("refused"):
        log("turn refused at once", why)
        mv(ctx, arm, p["above3"], p["a"], p["c"])
        ctx.block(arm, p["alpha"], p["above3"][:2])
        return "blocked"
    st = robot.state(arm)
    tcp = np.asarray(st["tcp_mm"], dtype=float)
    ue = rot2(done_phi) @ np.asarray(p["u"][:2], dtype=float)
    back = np.array([tcp[0] - 6.0 * ue[0], tcp[1] - 6.0 * ue[1], tcp[2]])
    mv(ctx, arm, back, st["approach_dir"], st["closing_dir"])
    lift(ctx, arm, st["approach_dir"], st["closing_dir"])
    log("turn %s a=%.0f arc %.1f of %.1f deg about %s (%d heavy segments) %s" % (
        arm, p["alpha"], done_phi, phi, np.round(p["centre"][:2], 1), nheavy, why))
    return {"end_tcp": tcp, "done_phi": done_phi, "contact_stop": None}


# ================================================================================================ planning
def pose_err(ctx, pose):
    tg = ctx.target
    return tg[0] - pose[0], tg[1] - pose[1], math.radians(wrap_deg(tg[2] - pose[2]))


def pull_reach(ctx, xy):
    """how far the nearer arm must reach to get behind (on the far side of) the object at xy."""
    far = np.array([xy[0], xy[1] + 0.8 * ctx.tmpl.rmax + 25.0])
    return min(float(np.linalg.norm(far - BASE[a])) for a in ARMS)


def push_room(ctx, xy):
    """how far from the nearer arm's base its fingers would stand to push the object at xy away from the robot."""
    near = np.array([xy[0], xy[1] - 0.8 * ctx.tmpl.rmax - 25.0])
    return min(float(np.linalg.norm(near - BASE[a])) for a in ARMS)


def reach_penalty(ctx, pose):
    P = 0.0
    # an object pushed beyond its target, where no arm can get behind it, cannot be pushed back towards the robot
    # (pointing down an arm reaches ~490 mm out near the table)
    if pose[1] > ctx.target[1] + 10.0:
        lim = max(490.0, pull_reach(ctx, ctx.target) + 15.0)
        d = pull_reach(ctx, pose)
        if d > lim:
            P += 6.0 * (d - lim) ** 2
    # nor can an object short of its target, right in front of an arm's base, be pushed away from it
    if pose[1] < ctx.target[1] - 10.0:
        lim2 = min(200.0, push_room(ctx, ctx.target) - 15.0)
        d2 = push_room(ctx, pose)
        if d2 < lim2:
            P += 6.0 * (lim2 - d2) ** 2
    return P


def cost(ctx, pose):
    """an estimate of the robot time (s) still needed from this pose: about 3 s per 80 mm of translation and 3 s
    per rot_step degrees of rotation (learned: what a turn action achieves), plus the working-room penalty.
    Linear, not quadratic: a turn that also shifts the object is worth it when the shift is cheap to undo."""
    ex, ey, eth = pose_err(ctx, pose)
    d = math.hypot(ex, ey)
    if ctx.recovery:
        # recovery: just get the object back to where the arms can work on it
        return reach_penalty(ctx, pose) / 300.0 + 0.001 * d
    th = abs(math.degrees(eth))
    return (3.0 * math.sqrt(d * d + 4.0) / 80.0 + 3.0 * math.sqrt(th * th + 1.0) / ctx.rot_step
            + reach_penalty(ctx, pose) / 300.0)


def compute_feas(ctx, gap=GAP, margin=PRE_MARGIN):
    """per pusher geometry: which contact candidates leave the descending fingers clear of the object."""
    tm = ctx.tmpl
    feas = {}
    for g in ctx.geoms:
        ok = np.zeros(len(ctx.cands), dtype=bool)
        if g.ok:
            L = max(g.L, g.L + ctx.delta(g.alpha))       # the pre-contact point never comes closer than modelled
            sel = g.fp[:, 0] < g.L - 3.0
            for ci, c in enumerate(ctx.cands):
                pre = c.cf + c.n * (L + gap)
                pts = pre[None, :] + g.fp[:, 0:1] * c.u[None, :] + g.fp[:, 1:2] * c.tau[None, :]
                if float(tm.sdf_at(pts).min()) < margin:
                    continue
                con = c.cf + c.n * g.L
                if np.any(sel):
                    pts = con[None, :] + g.fp[sel, 0:1] * c.u[None, :] + g.fp[sel, 1:2] * c.tau[None, :]
                    if float(tm.sdf_at(pts).min()) < 0.8:
                        continue
                # no pushing from inside a narrow notch (a U, Y, V, an E's slot): with the object close behind the
                # fingers too, it would be pressed from both sides by one gripper (= gripped)
                pts = con[None, :] + g.fp[:, 0:1] * c.u[None, :] + g.fp[:, 1:2] * c.tau[None, :]
                if float(tm.sdf_at(pts - 12.0 * c.u[None, :]).min()) < 0.0 or \
                        float(tm.sdf_at(pts - 6.0 * c.u[None, :]).min()) < 0.0:
                    continue
                ok[ci] = True
        feas[g.alpha] = ok
    return feas


def overhead_time(ctx, arm, above3, a3, c3, tcp_z, states):
    tt = 0.5 + 2.0 * max(ctx.z_safe - tcp_z, 0.0) / 250.0
    st = states.get(arm)
    if ctx.active == arm and st is not None:
        cur = np.asarray(st["tcp_mm"], dtype=float)
        ang = max(angle_between(st["approach_dir"], a3), angle_between(st["closing_dir"], c3, True))
        tt += float(np.linalg.norm(cur - above3)) / 250.0 + ang / 90.0
    else:
        tt += float(np.linalg.norm(HOME[arm] - above3)) / 250.0 + 1.0
        if ctx.active is not None:
            tt += 3.0
        if not ctx.closed[arm]:
            tt += 0.9
    return tt


def plan_push(ctx, feas, states, topk=10):
    tm = ctx.tmpl
    pose = ctx.pose
    ex, ey, eth = pose_err(ctx, pose)
    rho2 = tm.rho ** 2                 # (the push length is chosen on a quadratic proxy, its value by cost())
    J0 = cost(ctx, pose)
    R = rot2(pose[2])
    t = np.array([pose[0], pose[1]])
    out = []
    for ci, c in enumerate(ctx.cands):
        Vw = R @ c.V
        uw = R @ c.u
        w = c.w * ctx.rot_eff
        num = Vw[0] * ex + Vw[1] * ey + rho2 * w * eth
        den = float(Vw @ Vw) + rho2 * w * w
        if ctx.recovery:
            s = 40.0
        else:
            if num <= 0 or den <= 1e-9:
                continue
            s = min(num / den, S_MAX)
            if abs(w) > 1e-9:
                s = min(s, ROT_MAX / abs(w))
            if s < 0.8:
                continue
        best_c = None
        for arm in ARMS:
            for g in ctx.geoms:
                if not g.ok or not feas[g.alpha][ci]:
                    continue
                dl = ctx.delta(g.alpha)
                L = g.L + dl - ctx.push_extra.get((ci, arm), 0.0)
                a3, c3 = orient(g.alpha, uw)
                pre_w = R @ (c.cf + c.n * (max(L, g.L) + GAP)) + t
                pre3 = np.array([pre_w[0], pre_w[1], g.tcp_z])
                if not ctx.reach_ok(arm, pre3, a3):
                    continue
                za = ctx.approach_z(arm, pre_w, a3)
                if za is None:
                    continue
                above3 = np.array([pre_w[0], pre_w[1], za])
                if ctx.is_blocked(arm, g.alpha, pre_w):
                    continue
                # the length: the quadratic proxy's choice and shorter / fixed ones, valued by cost() (a long push
                # from a point contact may turn the object too far)
                svals = [s] if ctx.recovery else [s, 0.5 * s, 0.25 * s, 12.0, 30.0, 60.0]
                tov = overhead_time(ctx, arm, above3, a3, c3, g.tcp_z, states)
                got = None
                for sv in sorted(set(round(v, 1) for v in svals if 0.8 <= v <= S_MAX)):
                    s_cmd = float(np.clip(sv * 0.92 / ctx.kappa, 1.5, S_MAX))
                    end3 = None
                    frac = 1.0
                    for fr in (1.0, 0.65, 0.4):
                        e_w = R @ (c.cf + c.n * (L - s_cmd * fr)) + t
                        e3 = np.array([e_w[0], e_w[1], g.tcp_z])
                        if ctx.reach_ok(arm, e3, a3):
                            end3 = e3
                            frac = fr
                            break
                    if end3 is None:
                        continue
                    s_eff = s_cmd * frac * ctx.kappa
                    pred = (pose[0] + s_eff * Vw[0], pose[1] + s_eff * Vw[1], pose[2] + math.degrees(s_eff * w))
                    gain = J0 - cost(ctx, pred)
                    if gain <= 0.01:
                        continue
                    if c.kind == "line":
                        gain *= 1.1
                    tt = tov + (GAP + s_cmd * frac) / 50.0 + 0.5
                    val = gain / tt
                    if got is None or val > got[0]:
                        got = (val, end3, s_cmd * frac, tt, pred, gain)
                if got is None:
                    continue
                val, end3, s_do, tt, pred, gain = got
                cand = {"type": "push", "val": val, "arm": arm, "alpha": g.alpha, "u": np.array([uw[0], uw[1], 0.0]),
                        "a": a3, "c": c3, "pre3": pre3, "above3": above3, "end3": end3, "s_cmd": s_do,
                        "time": tt, "ci": ci, "Vw": Vw, "w": c.w, "L": L, "delta": dl, "pred": pred, "gain": gain,
                        "kind": c.kind, "tcp_z": g.tcp_z, "extra": ctx.push_extra.get((ci, arm), 0.0)}
                if best_c is None or val > best_c["val"]:
                    best_c = cand
                break
        if best_c is not None:
            out.append(best_c)
    out.sort(key=lambda d: -d["val"])
    return out[:topk]


def plan_turn(ctx, feas, states, topk=10):
    tm = ctx.tmpl
    pose = ctx.pose
    ex, ey, eth = pose_err(ctx, pose)
    eth_deg = math.degrees(eth)
    if abs(eth_deg) < ROT_TOL:
        return []
    sgn = 1.0 if eth > 0 else -1.0
    want = min(abs(eth_deg), TURN_MAX)
    if ctx.turn_trust < 0.2 and (ctx.wm is None or not ctx.wm.ok):
        return []
    J0 = cost(ctx, pose)
    R = rot2(pose[2])
    t = np.array([pose[0], pose[1]])
    cf2 = (tm.cfric * ctx.cor_k) ** 2
    out = []
    for ci, c in enumerate(ctx.cands):
        if ci in ctx.bad_turn:
            continue
        r = c.cf
        u = c.u
        tau = float(r[0] * u[1] - r[1] * u[0])
        if tau * sgn <= 0 or abs(tau) < 0.3 * tm.rmax:
            continue
        cor = np.array([-u[1], u[0]]) * cf2 / tau
        pc = r - cor
        rp = float(np.linalg.norm(pc))
        if rp < 15.0:
            continue
        tdir = sgn * np.array([-pc[1], pc[0]]) / rp
        cosv = float(tdir @ u)
        if cosv < 0.75:
            continue
        cor_w = R @ cor + t
        uw = R @ u
        best_c = None
        for arm in ARMS:
            for g in ctx.geoms:
                if g.alpha < 60.0 or not g.ok or not feas[g.alpha][ci]:
                    continue
                L = g.L + ctx.delta(g.alpha)
                Lp = max(L, g.L)
                pre_w = R @ (c.cf + c.n * (Lp + GAP_T)) + t
                rpre = float(np.linalg.norm(pre_w - cor_w))
                gap_deg = math.degrees((GAP_T + Lp - L) / max(rpre, 1.0))
                a3, c3 = orient(g.alpha, uw)
                pre3 = np.array([pre_w[0], pre_w[1], g.tcp_z])
                if not ctx.reach_ok(arm, pre3, a3):
                    continue
                za = ctx.approach_z(arm, pre_w, a3)
                if za is None:
                    continue
                above3 = np.array([pre_w[0], pre_w[1], za])
                if ctx.is_blocked(arm, g.alpha, pre_w):
                    continue
                cmd = None
                for wf in (1.0, 0.6, 0.35):
                    wa = min(want * wf, (TURN_CMD_MAX - gap_deg) / ctx.turn_gain)
                    phi = sgn * (wa * ctx.turn_gain + gap_deg)
                    okr = True
                    for fr in (0.5, 1.0):
                        Rf = rot2(phi * fr)
                        e_w = Rf @ (pre_w - cor_w) + cor_w
                        ae, _ = orient(g.alpha, Rf @ uw)
                        if not ctx.reach_ok(arm, np.array([e_w[0], e_w[1], g.tcp_z]), ae):
                            okr = False
                            break
                    if okr:
                        cmd = (wa, phi)
                        break
                if cmd is None:
                    continue
                wa, phi = cmd
                phe = sgn * wa
                cen = rot2(phe) @ (t - cor_w) + cor_w
                pred = (float(cen[0]), float(cen[1]), pose[2] + phe)
                gain = J0 - cost(ctx, pred)
                if gain <= 0.01:
                    continue
                nseg = max(2, int(math.ceil(abs(phi) / ARC_STEP)))
                tt = (overhead_time(ctx, arm, above3, a3, c3, g.tcp_z, states) + math.radians(abs(phi)) * rpre / 50.0
                      + 0.08 * nseg + 0.7)
                val = gain / tt * (1.0 if c.kind == "line" else 0.85) * cosv * ctx.turn_trust
                cand = {"type": "turn", "val": val, "arm": arm, "alpha": g.alpha,
                        "u": np.array([uw[0], uw[1], 0.0]), "a": a3, "c": c3, "pre3": pre3, "above3": above3,
                        "centre": np.array([cor_w[0], cor_w[1], g.tcp_z]), "phi": phi, "want": phe,
                        "time": tt, "ci": ci, "L": L, "pred": pred, "gain": gain, "kind": c.kind,
                        "tcp_z": g.tcp_z, "gap_deg": gap_deg, "rpre": rpre}
                if best_c is None or val > best_c["val"]:
                    best_c = cand
                break
        if best_c is not None:
            out.append(best_c)
    out.sort(key=lambda d: -d["val"])
    return out[:topk]


# ================================================================================================ world model
def offset_polygon(pts, d):
    """miter offset of a CCW polygon: d > 0 moves the boundary inwards, d < 0 outwards."""
    P = np.asarray(pts, float)
    n = len(P)
    out = []
    for i in range(n):
        p0, p1, p2 = P[i - 1], P[(i) % n], P[(i + 1) % n]
        t1 = unit(p1 - p0)
        t2 = unit(p2 - p1)
        n1 = np.array([-t1[1], t1[0]])
        n2 = np.array([-t2[1], t2[0]])
        den = max(1.0 + float(n1 @ n2), 0.25)
        q = p1 + d * (n1 + n2) / den
        out.append((float(q[0]), float(q[1])))
    return out


def signed_area(P):
    P = np.asarray(P, float)
    x = P[:, 0]
    y = P[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def template_outline(tm):
    """The footprint's outline and holes (mm, object frame) as polygons, for the model world."""
    res = cv2.findContours(tm.mask.copy(), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    cnts, hier = res[-2], res[-1]
    if hier is None or not len(cnts):
        return None, []
    outer = None
    oarea = 0.0
    holes = []
    for eps in (0.8, 1.2, 1.6):
        outer = None
        oarea = 0.0
        holes = []
        nv = 0
        for k, cn in enumerate(cnts):
            area = abs(float(cv2.contourArea(cn)))
            parent = int(hier[0][k][3])
            ap = cv2.approxPolyDP(cn, eps, True).reshape(-1, 2).astype(float)
            if len(ap) < 3:
                continue
            pts = np.stack([(ap[:, 0] - tm.PR + tm.poff[0]) * CELL, (ap[:, 1] - tm.PR + tm.poff[1]) * CELL], axis=1)
            if signed_area(pts) < 0:
                pts = pts[::-1]
            if parent < 0:
                if area > oarea:
                    outer = pts
                    oarea = area
            elif area * CELL * CELL > 60.0:
                holes.append(pts)
        if outer is None:
            return None, []
        nv = len(outer) + sum(len(h) for h in holes)
        if nv <= 70:
            break
    # the contours run through the boundary cells' centres: the true edge is half a cell further out
    outer = offset_polygon(outer, -0.5 * CELL)
    holes = [offset_polygon(h, 0.5 * CELL) for h in holes]
    return [fl(p) for p in outer], [[fl(p) for p in h] for h in holes]


def yaw_of(b):
    if "rot" in b and b["rot"] is not None:
        R = np.asarray(b["rot"], dtype=float).reshape(3, 3)
        return math.degrees(math.atan2(R[1, 0], R[0, 0])), float(R[2, 2])
    q = b.get("quat")
    if q is not None:
        w, x, y, z = [float(v) for v in q]
        yaw = math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
        r22 = 1.0 - 2.0 * (x * x + y * y)
        return yaw, r22
    return None, 1.0


class WorldModel:
    def __init__(self, ctx):
        self.ok = False
        self.robot = ctx.robot
        self.est = None
        self.ncalls = 0
        self.ncand = 0
        self.sim_s = 0.0
        try:
            av = self.robot.wm_available()
            log("world model:", av)
            sim = av.get("simulation", False) if isinstance(av, dict) else bool(av)
            if not sim:
                return
            outer, holes = template_outline(ctx.tmpl)
            if outer is None:
                log("world model: no outline")
                return
            est = {"outer": outer, "holes": holes, "h": float(max(ctx.h - 1.0, 5.0)),
                   "pose": [float(ctx.pose[0]), float(ctx.pose[1]), float(ctx.pose[2])]}
            # every reset must pass the estimate again: without it the model world's own seed-0 scene is built
            self.est = est
            st = self.robot.wm_reset(estimate=est, objects=self.place(ctx.pose))
            things = list(st.get("things", [])) if isinstance(st, dict) else []
            if OBJ not in things:
                log("world model: no %s among %s" % (OBJ, things[:6]))
                return
            if isinstance(st, dict) and not st.get("physical", True):
                log("world model: start state not physical", st.get("penetration_mm"))
                return
            log("world model ready: outline %d points, %d holes" % (len(outer), len(holes)))
            self.ok = True
        except Exception as ex:
            log("world model unavailable:", repr(ex))
            self.ok = False

    @staticmethod
    def place(pose):
        return {OBJ: {"pos": [float(pose[0]), float(pose[1]), 0.3], "yaw_deg": float(pose[2])}}

    def evaluate(self, ctx, cmd_lists, horizon, n_apps=None):
        """simulate the command lists from the current state; returns predicted (x, y, th) or None for each.
        n_apps: per list, how many commands bring the gripper to its start: if one of them is held up (it ran
        into the object: a descent onto its top), the candidate is bad."""
        if not self.ok:
            return None
        try:
            st = self.robot.wm_reset(estimate=self.est, objects=self.place(ctx.pose))
            things = list(st.get("things", [])) if isinstance(st, dict) else []
            if things and things != [OBJ]:
                log("world model: unexpected things %s (disabled)" % things[:4])
                self.ok = False
                return None
            res = self.robot.wm_simulate(cmd_lists, horizon_s=float(horizon), settle_s=0.3)
        except Exception as ex:
            log("world model call failed (disabled):", repr(ex))
            self.ok = False
            return None
        self.ncalls += 1
        self.ncand += len(cmd_lists)
        out = []
        for k, r in enumerate(res):
            try:
                if self.ncalls <= 3 or not r.get("ok", False):
                    whys = []
                    for cr in (r.get("results") or []):
                        if isinstance(cr, dict) and (cr.get("why") or not cr.get("moved", True)):
                            whys.append(str(cr.get("why", ""))[:40])
                    log("  wm rollout %d: ok %s ended %s refused %s %s" % (k, r.get("ok"), r.get("ended"),
                                                                       r.get("refused"), whys[:3]))
                if not r.get("ok", False):
                    out.append(None)
                    continue
                self.sim_s += float(r.get("sim_s", 0.0) or 0.0)
                b = r["bodies"][OBJ]
                pos = [float(v) for v in b["pos"]]
                yaw, r22 = yaw_of(b)
                if yaw is None:
                    out.append(None)
                    continue
                bad = False
                if b.get("held"):
                    bad = True
                if r.get("gripped"):
                    bad = True
                if pos[2] > 4.0 or r22 < math.cos(math.radians(3.0)):
                    bad = True
                blocked = False
                if n_apps is not None and k < len(n_apps):
                    for j, cr in enumerate((r.get("results") or [])[:n_apps[k]]):
                        w = str(cr.get("why", "")) if isinstance(cr, dict) else ""
                        if "short" in w or "contact" in w:
                            bad = True
                            blocked = True
                            log("  wm rollout %d: blocked on its way in, command %d of %d (%s)" % (
                                k, j, n_apps[k], w[:50]))
                            break
                th = ctx.pose[2] + wrap_deg(yaw - ctx.pose[2])
                out.append({"pose": (pos[0], pos[1], th), "bad": bad, "refused": int(r.get("refused", 0) or 0),
                            "blocked": blocked})
            except Exception as ex:
                log("world model result unreadable", repr(ex))
                out.append(None)
        return out


def wm_commands(ctx, p, states):
    cmds = []
    arm = p["arm"]
    zs = float(ctx.z_safe)
    if ctx.active is not None and ctx.active != arm:
        other = ctx.active
        st = states.get(other)
        if st is not None:
            tcp = st["tcp_mm"]
            if tcp[2] < zs:
                cmds.append(["move", other, [float(tcp[0]), float(tcp[1]), zs + 20.0], fl(st["approach_dir"]),
                             fl(st["closing_dir"]), False])
        cmds.append(["home", other])
    if not ctx.closed[arm]:
        cmds.append(["set_gripper", arm, 0.0])
    st = states.get(arm)
    a = fl(p["a"])
    c = fl(p["c"])
    if st is not None:
        tcp = st["tcp_mm"]
        if tcp[2] < zs - 3.0:
            cmds.append(["move", arm, [float(tcp[0]), float(tcp[1]), zs], fl(st["approach_dir"]),
                         fl(st["closing_dir"]), False])
    above = p["above3"]
    if ctx.active != arm:
        cmds.append(["move", arm, [float(above[0]), float(above[1]), max(zs, 150.0)], a, c, False])
    cmds.append(["move", arm, fl(above), a, c, False])
    cmds.append(["move", arm, fl(p["pre3"]), a, c, False])
    p["n_app"] = len(cmds)            # the commands before the push / turn itself
    zs = float(above[2])              # (lifting back to the approach height)
    if p["type"] == "push":
        end = np.asarray(p["end3"], dtype=float)
        cmds.append(["move", arm, fl(end), a, c, True])
        back = end - np.asarray(p["u"], dtype=float) * 6.0
        cmds.append(["move", arm, fl(back), a, c, False])
        cmds.append(["move", arm, [float(back[0]), float(back[1]), zs], a, c, False])
    else:
        wps = arc_waypoints(p, p["phi"])
        for (q3, aq, cq, _) in wps:
            cmds.append(["move", arm, fl(q3), fl(aq), fl(cq), True])
        q3, ae, ce, _ = wps[-1]
        ue = unit([ae[0], ae[1]]) if p["alpha"] < 89.9 else unit([ce[0], ce[1]])
        back = [float(q3[0] - 6.0 * ue[0]), float(q3[1] - 6.0 * ue[1]), float(q3[2])]
        cmds.append(["move", arm, back, fl(ae), fl(ce), False])
        cmds.append(["move", arm, [back[0], back[1], zs], fl(ae), fl(ce), False])
    return cmds


ARC_STEP = 7.0                    # deg per straight segment of a turn's arc


def arc_waypoints(p, phi):
    """a turn as an arc of short straight moves about p["centre"] (slow, stop_on_contact speed: a fast turn
    flings a slippery object): [(tcp3, approach, closing, angle so far)]."""
    pre = np.asarray(p["pre3"], dtype=float)
    cen = np.asarray(p["centre"], dtype=float)
    u = np.asarray(p["u"][:2], dtype=float)
    n = max(2, int(math.ceil(abs(phi) / ARC_STEP)))
    out = []
    for k in range(1, n + 1):
        ang = phi * k / n
        Rk = rot2(ang)
        xy = Rk @ (pre[:2] - cen[:2]) + cen[:2]
        ak, ck = orient(p["alpha"], Rk @ u)
        out.append((np.array([xy[0], xy[1], pre[2]]), ak, ck, ang))
    return out


def push_variant(ctx, p, s_new):
    """the same push with another travel beyond the contact (None if the arm cannot reach its end)."""
    q = dict(p)
    pre = np.asarray(p["pre3"], dtype=float)
    end = np.asarray(p["end3"], dtype=float)
    span = float(np.linalg.norm(end[:2] - pre[:2]))
    base = span - p["s_cmd"]                       # pre -> expected contact
    e = pre + (end - pre) * ((base + s_new) / max(span, 1e-6))
    if not ctx.reach_ok(p["arm"], e, p["a"]):
        return None
    q["end3"] = e
    q["s_cmd"] = float(s_new)
    q["time"] = p["time"] + (s_new - p["s_cmd"]) / 50.0
    q["variant"] = round(s_new / max(p["s_cmd"], 1e-6), 2)
    return q


def wm_calibrate(ctx, feas, states):
    """Where does each finger pitch's front really touch?  Push the modelled object 15 mm in the world
    model (its robot is the real robot) and compare how far it went: the difference is the offset."""
    if ctx.wm is None or not ctx.wm.ok:
        return
    pushes = plan_push(ctx, feas, states, topk=60)
    if not pushes:
        return
    sel = []
    for alpha in (70.0, 90.0, 80.0):
        for p in pushes:
            if p["alpha"] == alpha and p["kind"] == "line" and p["arm"] == pushes[0]["arm"]:
                q = push_variant(ctx, p, 15.0)
                if q is not None:
                    sel.append(q)
                    break
    if not sel:
        return
    cmds = [wm_commands(ctx, p, states) for p in sel]
    preds = ctx.wm.evaluate(ctx, cmds, max(p["time"] for p in sel) + 2.0)
    if preds is None:
        return
    for p, pr in zip(sel, preds):
        if pr is None or pr["bad"] or pr["refused"] > 0:
            continue
        u = np.asarray(p["u"][:2], dtype=float)
        d = float(np.dot(np.array(pr["pose"][:2]) - np.array(ctx.pose[:2]), u))
        dth = abs(wrap_deg(pr["pose"][2] - ctx.pose[2]))
        if dth > 6.0:
            continue
        e = d - p["s_cmd"]
        log("wm calibration: pitch %.0f pushed %.1f mm for 15 -> finger front offset %.1f mm (turned %.1f deg)" %
            (p["alpha"], d, e, dth))
        if -12.0 < e < 15.0:
            ctx.add_dsample(p["alpha"], e)
            ctx.add_dsample(p["alpha"], e)
    try:
        ctx.robot.wm_note({"probe": "finger front offset per pitch", "delta": ctx.delta_a})
    except Exception:
        pass


def approach_key(p):
    return (p["arm"], float(p["alpha"]), int(round(p["pre3"][0] / 3.0)), int(round(p["pre3"][1] / 3.0)))


def wm_score(ctx, sel, states, J0):
    """simulate the candidates; their value = predicted cost reduction per second. (best, index, scores)"""
    cmds = [wm_commands(ctx, p, states) for p in sel]
    horizon = max(p["time"] for p in sel) + 2.0
    preds = ctx.wm.evaluate(ctx, cmds, horizon, [p.get("n_app", 0) for p in sel])
    if preds is None:
        return None
    scores = []
    bestv = None
    besti = -1
    for i, (p, pr) in enumerate(zip(sel, preds)):
        if pr is not None and (pr["bad"] or pr["refused"] > 0):
            p["wm_bad"] = True            # never to be executed, not even as the analytic fallback
            if pr.get("blocked"):
                ctx.wm_blocked.add(approach_key(p))
                try:
                    g = ctx.geom(p["alpha"])
                    R = rot2(ctx.pose[2])
                    pre_o = Template.to_obj(np.asarray(p["pre3"][:2])[None, :], ctx.pose)[0]
                    uo = R.T @ np.asarray(p["u"][:2], dtype=float)
                    to = np.array([-uo[1], uo[0]])
                    pts = pre_o[None, :] + g.fp[:, 0:1] * uo[None, :] + g.fp[:, 1:2] * to[None, :]
                    sd = ctx.tmpl.sdf_at(pts)
                    k = int(np.argmin(sd))
                    log("  blocked candidate %d: %s %s a%.0f %s clearance %.1f mm at finger point (f %.0f, q %.0f), "
                        "pre z %.1f above z %.1f" % (i, p["type"], p["kind"], p["alpha"], p["arm"], float(sd[k]),
                                                    g.fp[k, 0], g.fp[k, 1], p["pre3"][2], p["above3"][2]))
                except Exception as ex:
                    log("  blocked candidate diag failed", repr(ex))
        if pr is None or pr["bad"] or pr["refused"] > 0:
            scores.append(None)
            continue
        dx = pr["pose"][0] - ctx.pose[0]
        dy = pr["pose"][1] - ctx.pose[1]
        dth = wrap_deg(pr["pose"][2] - ctx.pose[2])
        kr = ctx.wm_kr.get(p["type"], 1.0)
        pp = (ctx.pose[0] + ctx.wm_kt * dx, ctx.pose[1] + ctx.wm_kt * dy, ctx.pose[2] + kr * dth)
        p["wm_raw"] = pr["pose"]
        p["wm_pred"] = pp
        v = (J0 - cost(ctx, pp)) / max(p["time"], 0.5)
        scores.append(round(v, 2))
        if bestv is None or v > bestv:
            bestv = v
            besti = i
    log("wm: %d candidates, scores %s" % (len(sel), scores))
    return (bestv if bestv is not None else -1e9), besti, scores


def choose(ctx, pushes, turns, states):
    ctx.wm_blocked = set()
    allc = sorted(pushes + turns, key=lambda d: -d["val"])
    if not allc:
        return None
    best = allc[0]
    if ctx.wm is None or not ctx.wm.ok:
        return best
    eth = pose_err(ctx, ctx.pose)[2]
    big_turn = abs(math.degrees(eth)) > 10.0
    npush = 3 if big_turn else 5
    sel = pushes[:npush] + turns[:(5 if big_turn else 3)]
    # the pushes that turn the object most the right way (the analytic model is least sure about turning)
    if abs(math.degrees(eth)) > 4.0:
        rot = sorted(pushes[npush:], key=lambda d: -(wrap_deg(d["pred"][2] - ctx.pose[2]) *
                                                     math.copysign(1.0, eth)) / max(d["time"], 0.5))
        sel += [d for d in rot[:3] if wrap_deg(d["pred"][2] - ctx.pose[2]) * eth > 0]
    # variants of the analytic favourites: a shorter / longer push, a smaller / larger turn
    for p in pushes[:(1 if big_turn else 2)]:
        for f in (0.6, 1.4):
            q = push_variant(ctx, p, max(1.5, p["s_cmd"] * f))
            if q is not None:
                sel.append(q)
    for p in turns[:2]:
        for f in (0.7, 1.35):
            q = dict(p)
            q["phi"] = p["phi"] * f
            q["want"] = p["want"] * f
            q["time"] = p["time"] + (f - 1.0) * math.radians(abs(p["phi"])) * p.get("rpre", 80.0) / 50.0
            q["variant"] = f
            sel.append(q)
    sel = sel[:13]
    try:
        stats = ctx.robot.wm_stats()
        if isinstance(stats, dict):
            used = stats.get("used", stats)
            log("wm stats:", {k: used[k] for k in list(used)[:6]} if isinstance(used, dict) else used)
    except Exception:
        pass
    J0 = cost(ctx, ctx.pose)
    res = wm_score(ctx, sel, states, J0)
    if res is None:
        return best
    bestv, besti, scores = res
    if besti < 0 or bestv <= 0.01:
        # the model sees none of them help (most often: the pushes stop short of the object): longer pushes
        sel2 = []
        for p in pushes[:6]:
            for ds in (5.0, 11.0):
                q = push_variant(ctx, p, min(S_MAX, p["s_cmd"] + ds))
                if q is not None:
                    sel2.append(q)
        for p in turns[:2]:
            q = dict(p)
            q["phi"] = p["phi"] * 1.6
            q["want"] = p["want"] * 1.6
            q["time"] = p["time"] + 0.6 * math.radians(abs(p["phi"])) * p.get("rpre", 80.0) / 50.0
            q["variant"] = 1.6
            sel2.append(q)
        sel2 = sel2[:13]
        if sel2:
            res2 = wm_score(ctx, sel2, states, J0)
            if res2 is not None and res2[1] >= 0 and (besti < 0 or res2[0] > bestv):
                bestv, besti, scores = res2
                sel = sel2
                log("wm: second round with longer pushes")
    if besti < 0 or bestv <= 0.0:
        # the analytic favourite, unless the model saw it fail (blocked on the way in, a grip, a lift...)
        for q in allc:
            if not q.get("wm_bad") and approach_key(q) not in ctx.wm_blocked:
                return q
        return None
    ch = sel[besti]
    try:
        ctx.robot.wm_note({"decision": {"candidates": len(sel), "chosen": besti, "nominal": 0,
                                        "scores": [s if s is not None else -1e9 for s in scores]}})
    except Exception:
        pass
    log("wm choice %d: %s %s pred %s (analytic %s)" % (besti, ch["type"], ch.get("variant", ""),
                                                       np.round(ch["wm_pred"], 1), np.round(ch["pred"], 1)))
    return ch


# ================================================================================================ observing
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
    # near the goal the fit must be exact: an arm hiding part of the object biases it by a few mm (practice:
    # estimated coverage 0.967, true 0.898) -> lift the arm out of the view and look again
    if (q is not None and pose is not None and ctx.active is not None and ctx.tmpl is not None
            and ctx.target is not None and q["known"] < 0.92
            and ctx.tmpl.coverage(pose, ctx.target) > 0.5):
        st = ctx.robot.state(ctx.active)
        tcp = np.asarray(st["tcp_mm"], dtype=float)
        if tcp[2] < 225.0:
            r = mv(ctx, ctx.active, [tcp[0], tcp[1], 230.0], st["approach_dir"], st["closing_dir"])
            if r.get("moved", False):
                p2, q2, cams2 = look_fit(ctx, pose)
                if p2 is not None and q2 is not None and q2["known"] >= q["known"]:
                    log("clear view: fit seen %.2f -> %.2f, moved (%.1f, %.1f, %.1f)" % (
                        q["known"], q2["known"], p2[0] - pose[0], p2[1] - pose[1], wrap_deg(p2[2] - pose[2])))
                    pose, q, cams = p2, q2, cams2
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


def learn_push(ctx, p, info, old, new):
    tm = ctx.tmpl
    u2 = np.asarray(p["u"][:2], dtype=float)
    used = float(p.get("delta", 0.0))
    Lm = p["L"] - used + float(p.get("extra", 0.0))      # the modelled finger front
    dx = new[0] - old[0]
    dy = new[1] - old[1]
    dth = math.radians(wrap_deg(new[2] - old[2]))
    samples = []
    cs = info.get("contact_stop")
    if cs is not None:
        # only a stop at the first touch tells where the finger's front is (a stop later in the push means
        # the object had moved already)
        travel = float(np.dot(np.asarray(cs[:2]) - np.asarray(p["pre3"][:2]), u2))
        if travel < GAP + max(p["L"], Lm) - Lm + 8.0:
            g = gap_along(tm, old, cs[:2], u2)
            if g is not None:
                samples.append(g - Lm)
    # where the finger ended against the object's new pose (only when the object hardly turned: then the gap
    # along u is the finger's front; a slippery object that slid on gives a larger gap: the median copes)
    if (dx * u2[0] + dy * u2[1] > 1.5) and abs(math.degrees(dth)) < 4.0 and not ctx.slippery:
        g = gap_along(tm, new, info["end_tcp"][:2], u2)
        if g is not None:
            samples.append(g - Lm)
    # a push that did not move the object: the finger's front reaches less far than assumed (and at this contact
    # in particular: next time push it deeper)
    if math.hypot(dx, dy) < 0.8 and abs(math.degrees(dth)) < 0.5 and p["s_cmd"] >= 1.0:
        samples.append(used - (p["s_cmd"] + 1.5))
        k = (p["ci"], p["arm"])
        ctx.push_extra[k] = min(20.0, ctx.push_extra.get(k, 0.0) + p["s_cmd"] + 2.0)
    for s in samples:
        if -12.0 < s < 20.0:
            ctx.add_dsample(p["alpha"], s)
    Vw = p["Vw"]
    w = p["w"] * ctx.rot_eff
    rho2 = tm.rho ** 2
    gg = float(Vw @ Vw) + rho2 * w * w
    s_act = (dx * Vw[0] + dy * Vw[1] + rho2 * w * dth) / max(gg, 1e-9)
    if p["s_cmd"] >= 8.0:
        ratio = float(np.clip(s_act / p["s_cmd"], 0.3, 3.0))
        ctx.kappa = float(np.clip(0.6 * ctx.kappa + 0.4 * ratio, 0.5, 2.5))
        if ratio > 1.25:
            ctx.slippery = True        # it slides on after the finger stops: wait for rest before looking
    # how much of the quasi-static rotation a straight push gives
    full_rot = math.degrees(p["s_cmd"] * ctx.kappa * p["w"])
    if abs(full_rot) > 2.0:
        ratio = float(np.clip(math.degrees(dth) / full_rot, 0.0, 1.5))
        ctx.rot_eff = float(np.clip(0.65 * ctx.rot_eff + 0.35 * ratio, 0.1, 1.2))
    log("learn push: moved (%.1f, %.1f, %.1f deg) s_act %.1f / cmd %.1f, delta(%.0f) %.1f -> %.1f, kappa %.2f, "
        "rot_eff %.2f" % (dx, dy, math.degrees(dth), s_act, p["s_cmd"], p["alpha"], used, ctx.delta(p["alpha"]),
                          ctx.kappa, ctx.rot_eff))


def learn_turn(ctx, p, info, old, new):
    actual = wrap_deg(new[2] - old[2])
    done = float(info.get("done_phi", p["phi"]))
    sg = 1.0 if done > 0 else -1.0
    expected = sg * max(abs(done) - p["gap_deg"], 0.0) / max(ctx.turn_gain, 1e-6)
    if abs(expected) > 4.0:
        ratio = actual / expected
        if ratio < 0.3:
            ctx.bad_turn.add(p["ci"])
            ctx.turn_trust *= 0.5
        else:
            ctx.turn_trust = min(1.0, ctx.turn_trust * 1.3)
        if 0.3 <= ratio < 3.0:
            target_gain = ctx.turn_gain / ratio
            ctx.turn_gain = float(np.clip(0.5 * ctx.turn_gain + 0.5 * target_gain, 0.6, 3.0))
    if abs(p.get("want", 0.0)) >= 12.0:
        got = abs(actual) if actual * sg > 0 else 0.0
        ctx.rot_step = float(np.clip(0.6 * ctx.rot_step + 0.4 * got, 8.0, 60.0))
    log("learn turn: turned %.1f deg (expected %.1f, commanded %.1f), moved (%.1f, %.1f), turn_gain %.2f, "
        "rot_step %.1f" % (actual, expected, done, new[0] - old[0], new[1] - old[1], ctx.turn_gain, ctx.rot_step))


def learn_wm(ctx, p, old, new):
    """compare the model's prediction of the executed action with what happened."""
    raw = p.get("wm_raw")
    if raw is None:
        return
    pdx = raw[0] - old[0]
    pdy = raw[1] - old[1]
    pdt = wrap_deg(raw[2] - old[2])
    adx = new[0] - old[0]
    ady = new[1] - old[1]
    adt = wrap_deg(new[2] - old[2])
    pl = math.hypot(pdx, pdy)
    if pl > 8.0:
        r = (adx * pdx + ady * pdy) / (pl * pl)
        ctx.wm_kt = float(np.clip(0.6 * ctx.wm_kt + 0.4 * np.clip(r, 0.3, 2.5), 0.4, 2.0))
    typ = p.get("type", "push")
    if abs(pdt) > 3.0:
        r = adt / pdt
        k0 = ctx.wm_kr.get(typ, 1.0)
        ctx.wm_kr[typ] = float(np.clip(0.6 * k0 + 0.4 * np.clip(r, 0.1, 5.0), 0.3, 5.0))
    log("learn wm: predicted (%.1f, %.1f, %.1f) got (%.1f, %.1f, %.1f): kt %.2f kr %s" %
        (pdx, pdy, pdt, adx, ady, adt, ctx.wm_kt, {k: round(v, 2) for k, v in ctx.wm_kr.items()}))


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


def verify_stop(ctx, tl):
    """Before finishing: the pushing arm out of the way (it would be parked for the finish anyway) and a clean
    look; finish only if the coverage still holds (at most twice back to work)."""
    if ctx.verifies >= 2 or tl < 12.0:
        return True
    if ctx.active is not None:
        park(ctx, ctx.active)
    newp, q, cams = observe(ctx, ctx.pose, True)
    if newp is None:
        return True
    ctx.pose = newp
    ctx.target = effective_target(ctx, ctx.sym)
    cov = ctx.tmpl.coverage(ctx.pose, ctx.target)
    log("verify: clean look, coverage %.3f (seen %.2f)" % (cov, q["known"] if q else -1.0))
    if cov >= (0.945 if tl > 30.0 else 0.93):
        return True
    ctx.verifies += 1
    return False


def finish_reserve(ctx):
    r = 1.5
    for arm in ARMS:
        if ctx.raised or ctx.active == arm:
            r += 4.0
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
    # (a mark partly hidden behind a gripper is fitted a few mm off: practice w3 s3, 9 % unseen -> 5 mm error)
    ctx.need_better_view = free_frac < 0.95 or mk["unknown"] > 0.03 or mk["score"] < 0.3
    return True


# ================================================================================================ main
def main(ctx):
    robot = ctx.robot
    cams = make_cams(robot.look())
    for cam in cams:
        log("cam %s calib err %.2f off %.1f" % (cam.name, cam.calib_err, cam.off))
    fm = measure_fingers(robot, cams)
    w_tip, taper = W_TIP, TAPER
    if fm is not None:
        w_tip = max(w_tip, fm[0])
        taper = max(taper, fm[1])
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
        log("pusher alpha %.0f ok %s tcp_z %.1f L %.1f f [%.1f, %.1f]" % (g.alpha, g.ok, g.tcp_z, g.L, g.fmin, g.fmax))
    ctx.cands = make_candidates(tm)
    sym = symmetry_angles(tm)
    ctx.sym = sym
    log("candidates %d symmetry %s rho %.1f cfric %.1f" % (len(ctx.cands), sym, tm.rho, tm.cfric))
    ctx.wm = WorldModel(ctx)
    # (wm_calibrate: the model's finger-offset estimate read 2..7 mm more negative than the target's own pushes
    # showed in round 0, so the offset starts from the prior DELTA0 and is learned from real pushes only)
    if EXPERIMENT:
        experiment(ctx)
        return
    best_cov = -1.0
    stall = 0
    fails = 0
    nact = 0
    while True:
        ctx.target = effective_target(ctx, sym)
        cov = tm.coverage(ctx.pose, ctx.target)
        ex, ey, eth = pose_err(ctx, ctx.pose)
        tl = ctx.time_left()
        log("t=%.1f pose (%.1f, %.1f, %.1f) err (%.1f, %.1f, %.1f) coverage %.3f" %
            (100.0 - tl, ctx.pose[0], ctx.pose[1], ctx.pose[2], ex, ey, math.degrees(eth), cov))
        if cov > best_cov + 0.004:
            best_cov = cov
            stall = 0
        else:
            stall += 1
        # (the estimate can be a few % optimistic: with time left, keep at it for a safer margin)
        # (practice: the clean-look estimate read 0.02-0.06 above the true coverage, ~0.034 on average)
        if tl > 30.0:
            want_stop = cov >= 0.972 or (stall >= 4 and cov >= 0.962) or (stall >= 8 and cov >= 0.945) or \
                (stall >= 12 and cov >= 0.93)
        else:
            want_stop = cov >= 0.965 or (stall >= 3 and cov >= 0.935) or (stall >= 5 and cov >= 0.92)
        if want_stop:
            if verify_stop(ctx, tl):
                break
            stall = 0
            best_cov = -1.0
            continue
        reserve = finish_reserve(ctx)
        if tl < reserve + 2.5:
            break
        feas = compute_feas(ctx)
        states = {}
        for arm in ARMS:
            try:
                states[arm] = robot.state(arm)
            except Exception:
                states[arm] = None
        pushes = plan_push(ctx, feas, states, topk=30)
        turns = plan_turn(ctx, compute_feas(ctx, GAP_T, 5.0), states)
        log("plan: %d pushes (best %.1f), %d turns (best %.1f)" % (
            len(pushes), pushes[0]["val"] if pushes else 0.0, len(turns), turns[0]["val"] if turns else 0.0))
        p = choose(ctx, pushes, turns, states)
        if p is None and cov < 0.92 and reach_penalty(ctx, ctx.pose) > 0.0:
            ctx.recovery = True
            rp = plan_push(ctx, feas, states, topk=5)
            ctx.recovery = False
            if rp:
                p = rp[0]
                log("recovery push: the object is out of the arms' working room (penalty %.0f)" %
                    reach_penalty(ctx, ctx.pose))
        if p is None:
            log("no feasible action")
            if cov >= 0.92:
                if verify_stop(ctx, tl):
                    break
                continue
            if ctx.active is not None and fails < 3:
                fails += 1
                park(ctx, ctx.active)
                continue
            break
        if tl < reserve + p["time"] + 1.0:
            log("not enough time for another action")
            break
        old = ctx.pose
        if p["type"] == "turn":
            info = execute_turn(ctx, p)
        else:
            info = execute_push(ctx, p)
        if isinstance(info, str):
            fails += 1
            if info == "unclear":
                newp, q, cams = observe(ctx, ctx.pose, True)
                if newp is not None:
                    ctx.pose = newp
            if fails > 14:
                break
            continue
        ctx.npush += 1
        nact += 1
        ctx.refit_aborts = 0
        newp, q, cams = observe(ctx, p.get("wm_pred", p["pred"]), ctx.slippery or ctx.npush <= 2)
        if newp is None:
            log("object lost")
            break
        if p["type"] == "turn":
            learn_turn(ctx, p, info, old, newp)
        else:
            learn_push(ctx, p, info, old, newp)
        learn_wm(ctx, p, old, newp)
        ctx.pose = newp
        if nact in (4, 10):
            overlay(ctx, cams, "after %d actions" % nact)
    overlay(ctx, cams, "end of pushing")
    if ctx.wm is not None:
        log("world model use: %d calls, %d candidates, %.1f s simulated" % (ctx.wm.ncalls, ctx.wm.ncand,
                                                                           ctx.wm.sim_s))


EXPERIMENT = False


def experiment(ctx):
    """world-model lab: which primitives turn this object, and how much (no robot time is used)."""
    robot = ctx.robot
    if ctx.wm is None or not ctx.wm.ok:
        log("EXP: no world model")
        return
    states = {arm: robot.state(arm) for arm in ARMS}
    feas = compute_feas(ctx)
    tm = ctx.tmpl
    R = rot2(ctx.pose[2])
    t = np.array(ctx.pose[:2])
    # 1. straight pushes of 30 mm from every contact (pitch 70 if possible), each arm that reaches
    cands = []
    for ci, c in enumerate(ctx.cands):
        if ci % 2:
            continue
        for arm in ARMS:
            for g in ctx.geoms:
                if not g.ok or not feas[g.alpha][ci]:
                    continue
                L = g.L + ctx.delta(g.alpha)
                uw = R @ c.u
                a3, c3 = orient(g.alpha, uw)
                pre_w = R @ (c.cf + c.n * (max(L, g.L) + GAP)) + t
                e_w = R @ (c.cf + c.n * (L - 30.0)) + t
                pre3 = np.array([pre_w[0], pre_w[1], g.tcp_z])
                end3 = np.array([e_w[0], e_w[1], g.tcp_z])
                if not (ctx.reach_ok(arm, pre3, a3) and ctx.reach_ok(arm, end3, a3)):
                    continue
                tau = float(c.cf[0] * c.u[1] - c.cf[1] * c.u[0])
                cands.append({"type": "push", "arm": arm, "alpha": g.alpha, "u": np.array([uw[0], uw[1], 0.0]),
                              "a": a3, "c": c3, "pre3": pre3, "above3": np.array([pre_w[0], pre_w[1], ctx.z_safe]),
                              "end3": end3, "s_cmd": 30.0, "time": 5.0, "ci": ci, "tau": tau, "kind": c.kind})
                break
            if cands and cands[-1]["ci"] == ci:
                break
    log("EXP pushes: %d" % len(cands))
    for k in range(0, len(cands), 16):
        batch = cands[k:k + 16]
        preds = ctx.wm.evaluate(ctx, [wm_commands(ctx, p, states) for p in batch], 9.0)
        for p, pr in zip(batch, preds or []):
            if pr is None:
                continue
            log("EXP push ci %d %s a%.0f tau %.0f %s -> d (%.1f, %.1f) dth %.1f bad %s" % (
                p["ci"], p["arm"], p["alpha"], p["tau"], p["kind"], pr["pose"][0] - ctx.pose[0],
                pr["pose"][1] - ctx.pose[1], wrap_deg(pr["pose"][2] - ctx.pose[2]), pr["bad"]))
    # 2. turns of +-40 deg about three centres: the predicted COR, the centroid, the contact itself
    tl = []
    for sgn in (1.0, -1.0):
        best = []
        for ci, c in enumerate(ctx.cands):
            r = c.cf
            u = c.u
            tau = float(r[0] * u[1] - r[1] * u[0])
            if tau * sgn <= 0 or abs(tau) < 0.4 * tm.rmax:
                continue
            best.append((abs(tau), ci))
        best.sort(reverse=True)
        for _, ci in best[:4]:
            c = ctx.cands[ci]
            g = ctx.geom(70.0)
            if g is None or not feas[70.0][ci]:
                continue
            L = g.L + ctx.delta(70.0)
            uw = R @ c.u
            a3, c3 = orient(70.0, uw)
            pre_w = R @ (c.cf + c.n * (max(L, g.L) + 4.0)) + t
            tau = float(c.cf[0] * c.u[1] - c.cf[1] * c.u[0])
            cor = np.array([-c.u[1], c.u[0]]) * tm.cfric ** 2 / tau
            for name, cen in (("cor", R @ cor + t), ("centroid", t), ("far", R @ (-c.cf * 0.6) + t)):
                for arm in ARMS:
                    pre3 = np.array([pre_w[0], pre_w[1], g.tcp_z])
                    if not ctx.reach_ok(arm, pre3, a3):
                        continue
                    tl.append({"type": "turn", "arm": arm, "alpha": 70.0, "u": np.array([uw[0], uw[1], 0.0]),
                               "a": a3, "c": c3, "pre3": pre3, "above3": np.array([pre_w[0], pre_w[1], ctx.z_safe]),
                               "centre": np.array([cen[0], cen[1], g.tcp_z]), "phi": 40.0 * sgn, "time": 5.0,
                               "ci": ci, "name": name, "tau": tau})
                    break
    log("EXP turns: %d" % len(tl))
    for k in range(0, len(tl), 16):
        batch = tl[k:k + 16]
        preds = ctx.wm.evaluate(ctx, [wm_commands(ctx, p, states) for p in batch], 9.0)
        for p, pr in zip(batch, preds or []):
            if pr is None:
                continue
            log("EXP turn ci %d %s centre %s tau %.0f phi %.0f -> d (%.1f, %.1f) dth %.1f bad %s" % (
                p["ci"], p["arm"], p["name"], p["tau"], p["phi"], pr["pose"][0] - ctx.pose[0],
                pr["pose"][1] - ctx.pose[1], wrap_deg(pr["pose"][2] - ctx.pose[2]), pr["bad"]))
    # 3. pivots: one arm's closed fingers held against one end, the other arm pushes the far end 30 mm
    g = ctx.geom(70.0)
    pv = []
    if g is not None:
        L = g.L + ctx.delta(70.0)
        idx = [ci for ci in range(len(ctx.cands)) if feas[70.0][ci]]
        pairs = []
        for i in idx:
            for j in idx:
                ci, cj = ctx.cands[i], ctx.cands[j]
                if float(ci.n @ cj.n) < 0.85:
                    continue
                d = float(np.linalg.norm(ci.cf - cj.cf))
                if d < 0.9 * tm.rmax:
                    continue
                pairs.append((d, i, j))
        pairs.sort(reverse=True)
        used = 0
        for d, i, j in pairs:
            if used >= 16:
                break
            P, B = ctx.cands[i], ctx.cands[j]
            uP = R @ P.u
            uB = R @ B.u
            aP, cP = orient(70.0, uP)
            aB, cB = orient(70.0, uB)
            post = R @ (P.cf + P.n * (L + 1.5)) + t
            preB = R @ (B.cf + B.n * (max(L, g.L) + GAP)) + t
            endB = R @ (B.cf + B.n * (L - 30.0)) + t
            for armP, armB in (("left", "right"), ("right", "left")):
                post3 = np.array([post[0], post[1], g.tcp_z])
                pre3 = np.array([preB[0], preB[1], g.tcp_z])
                end3 = np.array([endB[0], endB[1], g.tcp_z])
                if not (ctx.reach_ok(armP, post3, aP) and ctx.reach_ok(armB, pre3, aB)
                        and ctx.reach_ok(armB, end3, aB)):
                    continue
                zs = float(ctx.z_safe)
                cmds = [["set_gripper", armP, 0.0], ["set_gripper", armB, 0.0],
                        ["move", armP, [float(post[0]), float(post[1]), 150.0], fl(aP), fl(cP), False],
                        ["move", armP, [float(post[0]), float(post[1]), zs], fl(aP), fl(cP), False],
                        ["move", armP, fl(post3), fl(aP), fl(cP), False],
                        ["move", armB, [float(preB[0]), float(preB[1]), 150.0], fl(aB), fl(cB), False],
                        ["move", armB, [float(preB[0]), float(preB[1]), zs], fl(aB), fl(cB), False],
                        ["move", armB, fl(pre3), fl(aB), fl(cB), False],
                        ["move", armB, fl(end3), fl(aB), fl(cB), False],
                        ["move", armB, fl(end3 - np.array([uB[0], uB[1], 0.0]) * 6.0), fl(aB), fl(cB), False],
                        ["move", armB, [float(end3[0] - 6 * uB[0]), float(end3[1] - 6 * uB[1]), zs], fl(aB),
                         fl(cB), False],
                        ["move", armP, [float(post[0]), float(post[1]), zs], fl(aP), fl(cP), False]]
                sgn = float(np.sign((B.cf - P.cf)[0] * B.u[1] - (B.cf - P.cf)[1] * B.u[0]))
                pv.append((cmds, i, j, armP, d, sgn))
                used += 1
                break
    log("EXP pivots: %d" % len(pv))
    for k in range(0, len(pv), 16):
        batch = pv[k:k + 16]
        preds = ctx.wm.evaluate(ctx, [b[0] for b in batch], 14.0)
        for b, pr in zip(batch, preds or []):
            if pr is None:
                continue
            log("EXP pivot post %d push %d postarm %s dist %.0f sign %+.0f -> d (%.1f, %.1f) dth %.1f bad %s" % (
                b[1], b[2], b[3], b[4], b[5], pr["pose"][0] - ctx.pose[0], pr["pose"][1] - ctx.pose[1],
                wrap_deg(pr["pose"][2] - ctx.pose[2]), pr["bad"]))
    try:
        log("EXP wm stats", robot.wm_stats())
    except Exception:
        pass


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
            safe_home(ctx, arm)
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
