"""Push a letter-shaped object onto the marked area of the same letter.

Outline:
  * the arms are first lifted out of the head camera's view; perception on a 2 mm table grid, by projecting grid
    cells into every camera and comparing with the depth there:
      - object top face (at its height h) -> template of the letter's footprint
      - flat cells classified by colour (table wood vs. anything else) -> marked area
  * the mark pose = best placement of the object's own footprint on the mark evidence
  * closed loop: after every action the object is re-observed and the next action is planned with a quasi-static
    push model (ellipsoidal limit surface).  Two kinds of actions, both with a closed gripper pointing down:
      - straight pushes (translation, small turns)
      - arc pushes: the fingers press on a side far from the centroid and are swept around the predicted centre of
        rotation (big turns)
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
PARK = {"left": np.array([-300.0, -330.0, 300.0]), "right": np.array([300.0, -330.0, 300.0])}
ARMS = ("left", "right")
CAM_NAMES = ("head", "left_wrist", "right_wrist")
DOWN = np.array([0.0, 0.0, -1.0])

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


# ----------------------------------------------------------------------------------------------- cameras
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
        self.ztab = 0.0
        # colour vs depth: in the head camera (non-square pixels) the colour image was measured to sit about half a
        # pixel to the left of the geometry given by the depth (practice: marks found 1.1 mm too far in -x)
        self.du = COLOR_DU if name == "head" else 0.0
        try:
            self.calibrate(R)
        except Exception as ex:
            log("calibrate failed", name, repr(ex))
        try:
            Z = self.P[..., 2]
            zz = Z[np.isfinite(Z) & (np.abs(Z) < 6.0)]
            if zz.size > 1000:
                self.ztab = float(np.median(zz))
        except Exception as ex:
            log("table z failed", repr(ex))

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


def sample_rgb(cam, XX, YY, z0, sel):
    """Colours seen by cam at the points (XX, YY, z0)[sel], bilinear, with the colour image's offset applied."""
    X = np.stack([XX[sel], YY[sel], np.full(int(sel.sum()), float(z0))], axis=1)
    u, v, _ = cam.project(X)
    u = np.clip(u - cam.du, 0.0, cam.W - 1.001)
    v = np.clip(v, 0.0, cam.H - 1.001)
    u0 = np.floor(u).astype(np.int64)
    v0 = np.floor(v).astype(np.int64)
    fu = (u - u0)[:, None]
    fv = (v - v0)[:, None]
    u1 = np.minimum(u0 + 1, cam.W - 1)
    v1 = np.minimum(v0 + 1, cam.H - 1)
    img = cam.rgb.astype(np.float64)
    c = (img[v0, u0] * (1 - fu) * (1 - fv) + img[v0, u1] * fu * (1 - fv) +
         img[v1, u0] * (1 - fu) * fv + img[v1, u1] * fu * fv)
    return c


def sample_mask(cam, mask, XX, YY, z0, sel):
    X = np.stack([XX[sel], YY[sel], np.full(int(sel.sum()), float(z0))], axis=1)
    u, v, _ = cam.project(X)
    ui = np.clip(np.round(u - cam.du), 0, cam.W - 1).astype(np.int64)
    vi = np.clip(np.round(v), 0, cam.H - 1).astype(np.int64)
    return mask[vi, ui]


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


def head_of(cams):
    for c in cams:
        if c.name == "head":
            return c
    return None


def object_evidence(cams, h, roi):
    """+1 where the object's top face (height h) is seen, -1 where a ray passes height h there."""
    XX, YY = roi_cells(roi)
    acc = np.zeros(XX.shape, dtype=float)
    cnt = np.zeros(XX.shape, dtype=float)
    for cam in cams:
        st, _, _ = cam.status(XX, YY, h, 1.2, 3.5, 4.5, 2.5)
        acc += st
        cnt += (st != 0)
    Er = np.where(cnt > 0, acc / np.maximum(cnt, 1.0), 0.0)
    Er[robot_zone_xy(XX, YY)] = 0.0
    E = np.zeros((NY, NX), dtype=np.float32)
    j0, j1, i0, i1 = roi
    E[j0:j1, i0:i1] = Er
    return E


# ----------------------------------------------------------------------------------------------- the mark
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
        st, ui, vi = cam.status(XX, YY, cam.ztab, 3.0, 3.5, 4.5, 1e9)
        hit = (st == 1) & ~rz & ~block
        if cam.name == "head":
            head_info = (cam, XX, YY, hit.copy())
        hit &= ~have
        if int(hit.sum()) < 300:
            continue
        cols = sample_rgb(cam, XX, YY, cam.ztab, hit)
        cs = color_stats(cols)
        mk = classify_mark(cols, cs)
        log("flat %s: table z %.2f, %d cells, %d not table-coloured" % (cam.name, cam.ztab, int(hit.sum()), int(mk.sum())))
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
        P = P[(P[:, 2] > cam.ztab + 4.0) & (P[:, 2] < 110.0)]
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
    variants = [("raw", M0)]
    m8 = M0.astype(np.uint8)
    for ks in (5, 9, 13):
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
        mc = cv2.morphologyEx(m8, cv2.MORPH_CLOSE, k) > 0
        mc = ndimage.binary_fill_holes(mc)
        mc = cv2.morphologyEx(mc.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        variants.append(("close%d" % ks, mc))
    ncell = tmpl.area / (CELL * CELL)
    results = []
    for name, M in variants:
        if name == "close13" and results and max(r[0] for r in results) >= 0.85:
            continue
        E = np.where(M, 1.0, np.where(T, -0.5, 0.0)).astype(np.float32)
        cands = mark_search(E, tmpl)
        if cands:
            log("mark variant", name, "best", ["%.3f@(%.0f,%.0f,%.0f)" % c for c in cands[:3]])
            results.append((cands[0][0], name, cands, E))
    best = max(results, key=lambda r: r[0]) if results else None
    if (best is None or best[0] < SAM_BELOW) and head_info is not None:
        hcam, HX, HY, hit = head_info
        for phrase in ("flat colored letter shape on the table", "colored letter", "letter shape", "painted mark",
                       "patterned shape"):
            try:
                segs = robot.segment(head_of(cams).frame, phrase)
            except Exception as ex:
                log("segment failed", repr(ex))
                break
            for (mask, sc) in list(segs)[:4]:
                mask = np.asarray(mask, dtype=bool)
                inm = np.zeros((NY, NX), dtype=bool)
                inm[hit] = sample_mask(hcam, mask, HX, HY, hcam.ztab, hit)
                for tag, mm in (("", inm), ("+fill", ndimage.binary_fill_holes(inm))):
                    # a mask much larger than the letter (a shadow, the table) would let the template sit inside it
                    ratio = float(mm.sum()) / max(ncell, 1.0)
                    if ratio < 0.5 or ratio > 1.8:
                        continue
                    E = np.where(mm, 1.0, np.where(hit, -0.5, 0.0)).astype(np.float32)
                    cands = mark_search(E, tmpl)
                    if cands:
                        log("sam '%s'%s (mask score %.2f, area x%.2f): %.3f@(%.0f,%.0f,%.0f)" % (
                            phrase, tag, float(sc), ratio, cands[0][0], cands[0][1], cands[0][2], cands[0][3]))
                        if best is None or cands[0][0] > best[0]:
                            best = (cands[0][0], "sam:" + phrase + tag, cands, E)
    if best is None:
        return None
    sc, name, cands, E = best
    chosen = cands[0]
    q = Template.to_world(tmpl.ps, chosen[1:])
    fi, fj = world_to_grid(q[:, 0], q[:, 1])
    labv = ndimage.map_coordinates(lab.astype(np.float32), [fj, fi], order=0, mode="constant", cval=0.0)
    big = (cv2.dilate(obj_mask.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0).astype(np.float32)
    blk = ndimage.map_coordinates(big, [fj, fi], order=0, mode="constant", cval=0.0)
    unknown = float(np.mean((labv == 0) & (blk < 0.5)))
    log("mark: variant %s score %.3f pose (%.1f, %.1f, %.1f) unknown %.2f" % (name, chosen[0], chosen[1], chosen[2],
                                                                              chosen[3], unknown))
    return {"pose": (chosen[1], chosen[2], chosen[3]), "score": chosen[0], "unknown": unknown, "lab": lab}


# ----------------------------------------------------------------------------------------------- the pusher
W_TIP = 12.0                      # assumed half-thickness of the closed finger pair at the tips
TAPER = (35.0 - 12.0) / 86.0      # it grows to ~35 at the root, 86 mm up
CLEARANCE = 4.5                   # lowest finger point above the table while pushing
GAP = 14.0                        # free travel before the expected contact (straight pushes)
ARC_GAP = 3.0                     # gap left before an arc starts
ARC_FAR = 13.0                    # where the fingers come down before an arc
PRE_MARGIN = 7.0                  # clearance of the descending fingers from the object
ALPHAS = (90.0, 75.0, 62.0, 50.0)  # finger pitch below horizontal (90 = straight down)
S_MAX = 90.0
ROT_MAX = math.radians(28.0)
ARC_MAX = 50.0
ARC_SEG = 8.0
REACH = 512.0
WRIST_D = 238.0
SHOULDER_Z = 112.0
SLOW = 50.0                       # mm/s of a stop_on_contact move
FAST = 250.0
DEBUG_ARC = False
COLOR_DU = 0.5
SAM_BELOW = 0.85   # consult SAM when the colour-based mark fit scores below this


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
    def __init__(self, b, n, tau, cf, V, w, kind, span, rc, kmin, kmax):
        self.b = b
        self.n = n
        self.u = -n
        self.tau = tau
        self.cf = cf
        self.V = V
        self.w = w
        self.kind = kind
        self.span = span
        self.rc = rc
        self.phi = 0.0
        # lever (signed distance of the push line from the centroid) along the contact patch:
        # d(k) = d_b + k for the patch's k in [kmin, kmax] (tau x f = 1)
        f = -n
        db = float(b[0] * f[1] - b[1] * f[0])
        self.d_lo = db + kmin
        self.d_hi = db + kmax


def make_candidates(tmpl):
    res = cv2.findContours(tmpl.mask.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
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
    cands = []
    for phi in (0.0, -22.0, 22.0):
        # push direction u = -n turned by phi from the outward normal (the finger's face stays perpendicular to u)
        n = n0 @ rot2(phi).T
        cands.extend(cands_dir(tmpl, b, n, phi))
    return cands


def cands_dir(tmpl, b, n, phi):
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
        cf = b[i] + n[i] * (6.0 - dmin)
        rc = cf + tau[i] * float(np.mean(K))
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
                V = None
        cd = Cand(b[i].copy(), n[i].copy(), tau[i].copy(), cf, V, w, kind, kmax - kmin, rc, kmin, kmax)
        cd.phi = phi
        cands.append(cd)
    return cands


def angle_between(a1, a2, sign_free=False):
    d = float(np.dot(unit(a1), unit(a2)))
    if sign_free:
        d = abs(d)
    return math.degrees(math.acos(max(-1.0, min(1.0, d))))


# ----------------------------------------------------------------------------------------------- context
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
        self.g90 = None
        self.kappa = 1.0
        self.delta = 0.0
        self.dsamples = []
        self.active = None
        self.closed = {"left": False, "right": False}
        self.parked = {"left": False, "right": False}
        self.z_safe = 100.0
        self.z_low = 80.0
        self.z_min = 75.0
        self.hull = np.zeros((1, 2))
        self.blocked = []
        self.reach = {"left": REACH, "right": REACH}
        self.slippery = False
        self.heavy = False
        self.npush = 0
        self.nshow = 0
        self.feas = None
        self.feas_delta = None
        self.arc_ratio = 0.75
        self.rot_eff = 1.0
        self.narc = 0
        self.no_turn = False
        self.nturn_refused = 0
        self.pivot_fails = 0
        self.npivot_log = 0
        self.home_c = {"left": np.array([-1.0, 0.0, 0.0]), "right": np.array([-1.0, 0.0, 0.0])}
        self.park_c = {}
        self.dsamp = {}           # per pusher pitch: finger offset samples
        self.dal = {}             # per pusher pitch: learned finger offset

    def dlt(self, alpha):
        return self.dal.get(float(alpha), self.delta)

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
        self.blocked.append((arm, float(alpha), float(xy[0]), float(xy[1]), self.npush))

    def is_blocked(self, arm, alpha, xy):
        for (ar, al, x, y, k) in self.blocked:
            if self.npush - k > 6:
                continue
            if ar == arm and abs(al - alpha) < 1.0 and math.hypot(x - xy[0], y - xy[1]) < 20.0:
                return True
        return False

    def extent(self, d, th=None):
        """How far the object reaches from its centroid in direction d (world), at orientation th."""
        th = self.pose[2] if th is None else th
        hp = self.hull @ rot2(th).T
        return float(np.max(hp @ np.asarray(d, dtype=float)))

    def reach_pen(self, x, y, th=None):
        """Penalty for object poses from which it could not be pushed back towards the target (mm^2 units)."""
        g = self.g90
        L = g.L if g is not None else 8.0
        far = -1e9
        for arm in ARMS:
            b = BASE[arm]
            if arm == "right" and x < -170.0:
                continue
            if arm == "left" and x > 170.0:
                continue
            dx = abs(x - b[0])
            if dx < 480.0:
                far = max(far, b[1] + math.sqrt(480.0 ** 2 - dx * dx))
        far -= self.extent([0.0, 1.0], th) + L + GAP
        near = -392.0 + self.extent([0.0, -1.0], th) + L + GAP
        tx, ty = self.target[0], self.target[1]
        far = max(far, ty + 2.0)
        near = min(near, ty - 2.0)
        p = 0.0
        if y > far:
            p += 60.0 * (y - far) ** 2
        if y < near:
            p += 30.0 * (near - y) ** 2
        return p + self.dir_pen(x, y, th)

    def dir_pen(self, x, y, th=None):
        """Penalty when no arm could stand behind the object to push it straight towards the target."""
        tx, ty = self.target[0], self.target[1]
        dx, dy = tx - x, ty - y
        dist = math.hypot(dx, dy)
        if dist < 25.0 or self.g90 is None:
            return 0.0
        d = np.array([dx / dist, dy / dist])
        ext = self.extent(-d, th) + self.g90.L + GAP
        tilts = [orient(al, d)[0] for al in (62.0, 50.0)]
        # can the object be pushed along the straight way to the target, by one arm or the other in turn?
        ks = list(np.arange(0.0, max(dist - 20.0, 0.0), 30.0))
        bad = 0
        for k in ks:
            S = np.array([x, y]) + d * (k - ext)
            E2 = S + d * min(30.0, dist - k)
            ok = False
            for arm in ARMS:
                if self.reach_ok(arm, [S[0], S[1], self.g90.tcp_z], DOWN) and \
                        self.reach_ok(arm, [E2[0], E2[1], self.g90.tcp_z], DOWN):
                    ok = True
                    break
                for a3 in tilts:
                    if self.reach_ok(arm, [S[0], S[1], 18.5], a3) and self.reach_ok(arm, [E2[0], E2[1], 18.5], a3):
                        ok = True
                        break
                if ok:
                    break
            if not ok:
                bad += 1
                if k == 0.0:
                    return 1500.0 + 4.0 * dist
        if bad:
            return 600.0 + 1200.0 * bad / max(len(ks), 1)
        return 0.0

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


def draw_pts(img, head, X, col):
    u, v, zc = head.project(np.asarray(X, dtype=float).reshape(-1, 3))
    ok = np.isfinite(u) & np.isfinite(v) & (zc > 0)
    ui = np.round(u[ok]).astype(int)
    vi = np.round(v[ok]).astype(int)
    k = (ui >= 0) & (ui < head.W) & (vi >= 0) & (vi < head.H)
    img[vi[k], ui[k]] = col


def debug_arc_view(ctx, p, label, pose=None):
    """Head image: object (magenta), finger footprint now (cyan), arc centre (red)."""
    try:
        cams = make_cams(ctx.robot.look(["head"]))
        head = head_of(cams)
        if head is None:
            return
        pose = ctx.pose if pose is None else pose
        img = head.rgb.copy()
        w = Template.to_world(ctx.tmpl.p, pose)
        draw_pts(img, head, np.concatenate([w, np.full((w.shape[0], 1), ctx.h)], axis=1), (255, 0, 255))
        st = ctx.robot.state(p["arm"])
        tcp = np.asarray(st["tcp_mm"], dtype=float)
        cdir = unit(np.asarray(st["closing_dir"], dtype=float)[:2])
        tdir = np.array([-cdir[1], cdir[0]])
        g = ctx.g90
        pts = []
        for a_ in np.linspace(-g.L, g.L, 9):
            for b_ in np.linspace(-30, 30, 31):
                xy = tcp[:2] + a_ * cdir + b_ * tdir
                pts.append([xy[0], xy[1], 10.0])
        draw_pts(img, head, pts, (0, 255, 255))
        C = p["C"]
        cp = [[C[0] + dx, C[1] + dy, 0.0] for dx in range(-3, 4) for dy in range(-3, 4)]
        draw_pts(img, head, cp, (255, 0, 0))
        show(ctx, label, img)
    except Exception as ex:
        log("debug view failed", repr(ex))


def overlay(ctx, cams, label):
    try:
        head = head_of(cams)
        if head is None or ctx.tmpl is None:
            return
        img = head.rgb.copy()
        for pose, col, z in ((ctx.mark_pose, (0, 255, 0), 0.0), (ctx.pose, (255, 0, 255), ctx.h)):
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


# ----------------------------------------------------------------------------------------------- planning
def feasibility(ctx):
    """Per pusher geometry: which candidates have a clear place to come down and a clean first touch."""
    key = tuple(round(ctx.dlt(g.alpha), 2) for g in ctx.geoms)
    if ctx.feas is not None and ctx.feas_delta == key:
        return ctx.feas
    tm = ctx.tmpl
    feas = {}
    for g in ctx.geoms:
        if not g.ok:
            continue
        dl = ctx.dlt(g.alpha)
        ok = np.zeros(len(ctx.cands), dtype=bool)
        okarc = np.zeros(len(ctx.cands), dtype=bool)
        sel = g.fp[:, 0] < g.L - 3.0
        for ci, c in enumerate(ctx.cands):
            con = c.cf + c.n * g.L
            if np.any(sel):
                pts = con[None, :] + g.fp[sel, 0:1] * c.u[None, :] + g.fp[sel, 1:2] * c.tau[None, :]
                if float(tm.sdf_at(pts).min()) < 0.8:
                    continue
            pre = c.cf + c.n * (g.L + dl + GAP)
            pts = pre[None, :] + g.fp[:, 0:1] * c.u[None, :] + g.fp[:, 1:2] * c.tau[None, :]
            if float(tm.sdf_at(pts).min()) >= PRE_MARGIN:
                ok[ci] = True
            pre = c.cf + c.n * (g.L + dl + ARC_FAR)
            pts = pre[None, :] + g.fp[:, 0:1] * c.u[None, :] + g.fp[:, 1:2] * c.tau[None, :]
            if float(tm.sdf_at(pts).min()) >= PRE_MARGIN:
                okarc[ci] = True
        feas[g.alpha] = (ok, okarc)
    ctx.feas = feas
    ctx.feas_delta = key
    return feas


def travel_time(ctx, arm, above3, a3, c3, states):
    st = states.get(arm)
    if ctx.active == arm and st is not None:
        cur = np.asarray(st["tcp_mm"], dtype=float)
        ang = max(angle_between(st["approach_dir"], a3), angle_between(st["closing_dir"], c3, True))
        return float(np.linalg.norm(cur - above3)) / FAST + ang / 90.0
    tt = float(np.linalg.norm(PARK[arm] - above3)) / FAST + 0.8
    if not ctx.parked[arm]:
        tt += 1.0
    if ctx.active is not None:
        tt += 1.2
    if not ctx.closed[arm]:
        tt += 0.9
    return tt


def errors(ctx):
    ex = ctx.target[0] - ctx.pose[0]
    ey = ctx.target[1] - ctx.pose[1]
    eth = math.radians(wrap_deg(ctx.target[2] - ctx.pose[2]))
    return ex, ey, eth


def plan(ctx):
    tm = ctx.tmpl
    pose = ctx.pose
    target = ctx.target
    ex, ey, eth = errors(ctx)
    adeg = abs(math.degrees(eth))
    kr = 2.0 if adeg > 8.0 else 1.5
    # translation errors are cheap to remove later (pushes through the centroid); turning is not
    lam = 0.5 if adeg >= 2.0 else 1.0
    rho2 = (kr * tm.rho) ** 2
    J0 = lam * (ex * ex + ey * ey) + rho2 * eth * eth
    R = rot2(pose[2])
    t = np.array([pose[0], pose[1]])
    states = {}
    for arm in ARMS:
        try:
            states[arm] = ctx.robot.state(arm)
        except Exception:
            states[arm] = None
    feas = feasibility(ctx)
    settle = 0.6 if ctx.slippery else 0.0
    best = None
    J0 += ctx.reach_pen(pose[0], pose[1], pose[2])

    why = {"dir": 0, "small": 0, "feas": 0, "reach": 0, "blocked": 0, "end": 0, "gain": 0,
           "a_feas": 0, "a_lever": 0, "a_sign": 0, "a_gain": 0, "a_reach": 0}
    rej = []
    # straight pushes
    for ci, c in enumerate(ctx.cands):
        if c.V is None:
            continue
        uw = R @ c.u
        w = c.w * ctx.rot_eff
        Vw = R @ (c.u + (c.V - c.u) * ctx.rot_eff)
        num = lam * (Vw[0] * ex + Vw[1] * ey) + rho2 * w * eth
        den = lam * float(Vw @ Vw) + rho2 * w * w
        if num <= 0 or den <= 1e-9:
            why["dir"] += 1
            continue
        s = min(num / den, S_MAX)
        if abs(w) > 1e-9:
            s = min(s, ROT_MAX / abs(w))
        if s < 0.8:
            why["small"] += 1
            continue
        for arm in ARMS:
            for g in ctx.geoms:
                if not g.ok or g.alpha not in feas or not feas[g.alpha][0][ci]:
                    why["feas"] += 1
                    continue
                L = g.L + ctx.dlt(g.alpha)
                a3, c3 = orient(g.alpha, uw)
                pre_w = R @ (c.cf + c.n * (L + GAP)) + t
                pre3 = np.array([pre_w[0], pre_w[1], g.tcp_z])
                if not ctx.reach_ok(arm, pre3, a3):
                    why["reach"] += 1
                    continue
                above3 = None
                for za in (ctx.z_safe, ctx.z_low, ctx.z_min):
                    if ctx.reach_ok(arm, [pre_w[0], pre_w[1], za], a3):
                        above3 = np.array([pre_w[0], pre_w[1], za])
                        break
                if above3 is None:
                    why["reach"] += 1
                    continue
                if ctx.is_blocked(arm, g.alpha, pre_w):
                    why["blocked"] += 1
                    continue
                best_s = None
                tried = set()
                for sf in (1.0, 0.6, 0.35):
                    s_try = round(max(s * sf, 2.2), 1)
                    if s_try in tried:
                        continue
                    tried.add(s_try)
                    s_cmd = float(np.clip(s_try * 0.9 / ctx.kappa, 2.0, S_MAX))
                    e_w = R @ (c.cf + c.n * (L - s_cmd)) + t
                    e3 = np.array([e_w[0], e_w[1], g.tcp_z])
                    if not ctx.reach_ok(arm, e3, a3):
                        continue
                    s_eff = 0.9 * s_try
                    px = pose[0] + s_eff * Vw[0]
                    py = pose[1] + s_eff * Vw[1]
                    J1 = lam * ((ex - s_eff * Vw[0]) ** 2 + (ey - s_eff * Vw[1]) ** 2) + rho2 * (eth - s_eff * w) ** 2
                    J1 += ctx.reach_pen(px, py, pose[2] + math.degrees(s_eff * w))
                    if best_s is None or J1 < best_s[0]:
                        best_s = (J1, s_cmd, e3, s_eff, px, py)
                if best_s is None:
                    why["end"] += 1
                    continue
                J1, s_cmd, end3, s_eff, px, py = best_s
                frac = 1.0
                gain = J0 - J1
                if gain <= 0.05:
                    why["gain"] += 1
                    rej.append((gain, arm, g.alpha, round(float(uw[0]), 2), round(float(uw[1]), 2), round(s_eff, 1),
                                round(px, 1), round(py, 1),
                                round(ctx.reach_pen(px, py, pose[2] + math.degrees(s_eff * w)), 0)))
                    continue
                if c.kind == "line":
                    gain *= 1.15
                if g.alpha < 89.0:
                    gain *= 0.85
                tt = 0.4 + 2.0 * (ctx.z_safe - g.tcp_z) / FAST + (GAP + s_cmd * frac) / SLOW + settle
                tt += travel_time(ctx, arm, above3, a3, c3, states)
                val = gain / tt
                if best is None or val > best["val"]:
                    best = {"type": "push", "val": val, "arm": arm, "alpha": g.alpha, "u": np.array([uw[0], uw[1], 0.0]),
                            "a": a3, "c": c3, "pre3": pre3, "above3": above3, "end3": end3,
                            "s_cmd": s_cmd * frac, "time": tt, "ci": ci, "Vw": Vw, "w": w, "L": L, "Lg": g.L,
                            "pred": (px, py, pose[2] + math.degrees(s_eff * w)),
                            "gain": gain, "kind": c.kind}
                break

    # arc pushes (big turns): fingers straight down, closing along the face normal
    g = ctx.g90
    if g is not None and g.ok and abs(math.degrees(eth)) > 4.0 and g.alpha in feas:
        okarc = feas[g.alpha][1]
        c2 = tm.cfric ** 2
        L = g.L + ctx.dlt(90.0)
        G = np.array([pose[0], pose[1]])
        T2 = np.array([target[0], target[1]])
        maxdeg = min(ARC_MAX, (abs(math.degrees(eth)) + 4.0) / ctx.arc_ratio)
        for ci, c in enumerate(ctx.cands):
            if c.phi != 0.0:
                continue
            if not okarc[ci]:
                why["a_feas"] += 1
                continue
            f = -c.n
            if c.d_lo * c.d_hi <= 0:
                why["a_lever"] += 1
                continue
            dmin_ = min(abs(c.d_lo), abs(c.d_hi))
            if dmin_ < max(22.0, 0.35 * tm.rmax):
                why["a_lever"] += 1
                continue
            d = 0.5 * (c.d_lo + c.d_hi)
            if d * eth <= 0:
                why["a_sign"] += 1
                continue
            sgn = 1.0 if d > 0 else -1.0
            Cobj = c2 * np.array([-f[1], f[0]]) / d
            Cw = R @ Cobj + t
            far_w = R @ (c.cf + c.n * (L + ARC_FAR)) + t
            pre_w = R @ (c.cf + c.n * (L + ARC_GAP)) + t
            nw = R @ c.n
            Rp = float(np.linalg.norm(pre_w - Cw))
            bestD = None
            ar = ctx.arc_ratio
            for D in np.arange(4.0, maxdeg + 0.01, 2.0):
                # between the ideal turn about C and the object carried along the fingers' chord
                phi = sgn * D * ar
                Gi = Cw + rot2(sgn * D) @ (G - Cw)
                chord = (Cw + rot2(sgn * D) @ (pre_w - Cw)) - pre_w
                Gp = G + ar * (Gi - G) + (1.0 - ar) * chord
                e2 = T2 - Gp
                Gc = G + chord
                pen = max(ctx.reach_pen(Gp[0], Gp[1], pose[2] + phi), ctx.reach_pen(Gi[0], Gi[1], pose[2] + sgn * D),
                          ctx.reach_pen(Gc[0], Gc[1], pose[2]))
                J1 = lam * float(e2 @ e2) + rho2 * (eth - math.radians(phi)) ** 2 + pen
                if bestD is None or J1 < bestD[0]:
                    bestD = (J1, D, Gp, phi)
            J1, D, Gp, phi = bestD
            gain = J0 - J1
            if gain <= 0.05:
                why["a_gain"] += 1
                continue
            cmd = sgn * D  # commanded turn of the fingers (deg)
            for arm in ARMS:
                if ctx.is_blocked(arm, 90.0, far_w):
                    continue
                ok = True
                for fr in (0.0, 0.25, 0.5, 0.75, 1.0):
                    pw = Cw + rot2(cmd * fr) @ (pre_w - Cw)
                    if not ctx.reach_ok(arm, [pw[0], pw[1], g.tcp_z], DOWN):
                        ok = False
                        break
                if not ok:
                    why["a_reach"] += 1
                    continue
                if not ctx.reach_ok(arm, [far_w[0], far_w[1], g.tcp_z], DOWN):
                    continue
                above3 = None
                for za in (ctx.z_safe, ctx.z_low, ctx.z_min):
                    if ctx.reach_ok(arm, [far_w[0], far_w[1], za], DOWN):
                        above3 = np.array([far_w[0], far_w[1], za])
                        break
                if above3 is None:
                    continue
                a3 = DOWN.copy()
                c3 = np.array([nw[0], nw[1], 0.0])
                arc_len = Rp * math.radians(D)
                if ctx.heavy:
                    ta = D / 90.0 + 0.2
                else:
                    ta = arc_len / SLOW + 0.08 * math.ceil(D / ARC_SEG)
                tt = 0.6 + 2.0 * (ctx.z_safe - g.tcp_z) / FAST + (ARC_FAR - ARC_GAP) / SLOW + ta + settle
                tt += travel_time(ctx, arm, above3, a3, c3, states)
                val = gain / tt
                if best is None or val > best["val"]:
                    best = {"type": "arc", "val": val, "arm": arm, "alpha": 90.0, "a": a3, "c": c3,
                            "far3": np.array([far_w[0], far_w[1], g.tcp_z]),
                            "pre3": np.array([pre_w[0], pre_w[1], g.tcp_z]), "above3": above3,
                            "C": Cw, "ang": cmd, "nw": nw, "time": tt, "ci": ci,
                            "pred": (float(Gp[0]), float(Gp[1]), pose[2] + phi), "gain": gain,
                            "kind": "arc", "lever": d, "R": Rp}

    # two-arm pivot: only where single pushes turn the object poorly
    if (ctx.pivot_fails < 2 and abs(math.degrees(eth)) > 10.0 and ctx.npush >= 2 and
            (ctx.arc_ratio < 0.5 or ctx.rot_eff < 0.45)):
        try:
            pv = plan_pivot(ctx, J0, lam, rho2, eth, states, settle)
        except Exception as ex:
            log("pivot planning failed", repr(ex))
            pv = None
        if pv is not None and (best is None or pv["val"] > best["val"]):
            best = pv
    if best is None:
        log("plan: nothing; rejected %s; J0 %.0f (pen %.0f)" % (why, J0, ctx.reach_pen(pose[0], pose[1], pose[2])))
        rej.sort(key=lambda r: -r[0])
        for r in rej[:4]:
            log("   best rejected push: gain %.0f %s" % (r[0], r[1:]))
        # which pushes towards the target exist, and why they fail
        dist = math.hypot(ex, ey)
        if dist > 5.0:
            dt = np.array([ex, ey]) / dist
            nlog = 0
            for ci, c in enumerate(ctx.cands):
                uw = R @ c.u
                if float(uw @ dt) < 0.9 or nlog >= 4:
                    continue
                nlog += 1
                for g in ctx.geoms:
                    if not g.ok:
                        continue
                    L = g.L + ctx.dlt(g.alpha)
                    a3, _ = orient(g.alpha, uw)
                    pre_w = R @ (c.cf + c.n * (L + GAP)) + t
                    fe = g.alpha in feas and bool(feas[g.alpha][0][ci])
                    rl = ctx.reach_ok("left", [pre_w[0], pre_w[1], g.tcp_z], a3)
                    rr_ = ctx.reach_ok("right", [pre_w[0], pre_w[1], g.tcp_z], a3)
                    log("   towards target: cand %d u (%.2f, %.2f) V %s alpha %.0f feas %s pre (%.0f, %.0f) reach L %s R %s"
                        % (ci, uw[0], uw[1], c.V is not None, g.alpha, fe, pre_w[0], pre_w[1], rl, rr_))
    return best


PIVOT_MAX = 35.0
PIVOT_RATIO = 0.8


def body_clear(c1, ax1, c2, ax2, margin=14.0):
    """True when two grippers' bodies (about 175 mm along their closing directions, 60 mm across) do not overlap."""
    def corners(c, ax):
        ax = unit(ax)
        pp = np.array([-ax[1], ax[0]])
        hl, hw = 87.5 + margin / 2.0, 30.0 + margin / 2.0
        c = np.asarray(c, dtype=float)[:2]
        return np.array([c + ax * hl + pp * hw, c + ax * hl - pp * hw, c - ax * hl + pp * hw, c - ax * hl - pp * hw])
    a2 = unit(np.asarray(ax1, dtype=float)[:2])
    b2 = unit(np.asarray(ax2, dtype=float)[:2])
    A = corners(c1, a2)
    B = corners(c2, b2)
    for ax in (a2, b2):
        for d in (ax, np.array([-ax[1], ax[0]])):
            pa = A @ d
            pb = B @ d
            if pa.max() < pb.min() or pb.max() < pa.min():
                return True
    return False


def plan_pivot(ctx, J0, lam, rho2, eth, states, settle):
    """One arm's closed fingers stand as a post at one end of the letter; the other arm sweeps the far end around
    the post."""
    tm = ctx.tmpl
    pose = ctx.pose
    R = rot2(pose[2])
    t = np.array([pose[0], pose[1]])
    g = ctx.g90
    if g is None or not g.ok:
        return None
    feas = feasibility(ctx)
    if g.alpha not in feas:
        return None
    okarc = feas[g.alpha][1]
    L = g.L + ctx.dlt(90.0)
    sgn = 1.0 if eth > 0 else -1.0
    D = min(PIVOT_MAX, abs(math.degrees(eth)) / PIVOT_RATIO + 2.0)
    G = t.copy()
    T2 = np.array([ctx.target[0], ctx.target[1]])
    info = []
    for ci, c in enumerate(ctx.cands):
        if c.phi != 0.0 or not okarc[ci]:
            continue
        nw = R @ c.n
        rcw = R @ c.rc + t
        farw = R @ (c.cf + c.n * (L + ARC_FAR)) + t
        postw = R @ (c.cf + c.n * (L + 1.5)) + t
        prew = R @ (c.cf + c.n * (L + ARC_GAP)) + t
        reach = {}
        for arm in ARMS:
            za = None
            if ctx.reach_ok(arm, [farw[0], farw[1], g.tcp_z], DOWN) and \
                    ctx.reach_ok(arm, [postw[0], postw[1], g.tcp_z], DOWN):
                for z in (ctx.z_safe, ctx.z_low, ctx.z_min):
                    if ctx.reach_ok(arm, [farw[0], farw[1], z], DOWN):
                        za = z
                        break
            reach[arm] = za
        info.append((ci, c, nw, rcw, farw, postw, prew, reach))
    best = None
    pw_ = {"dir": 0, "moment": 0, "close": 0, "reach": 0, "body": 0, "path": 0, "gain": 0}
    for (ciA, cA, nA, rcA, farA, postA, preA, reachA) in info:
        for (ciB, cB, nB, rcB, farB, postB, preB, reachB) in info:
            if ciA == ciB:
                continue
            f = -nB
            if float(f @ nA) < 0.3:
                pw_["dir"] += 1
                continue
            rr = rcB - rcA
            m = rr[0] * f[1] - rr[1] * f[0]
            if m * sgn <= 0 or abs(m) < 0.5 * tm.rmax:
                pw_["moment"] += 1
                continue
            if float(np.linalg.norm(preB - postA)) < 75.0:
                pw_["close"] += 1
                continue
            for armA, armB in (("left", "right"), ("right", "left")):
                if reachA[armA] is None or reachB[armB] is None:
                    pw_["reach"] += 1
                    continue
                if not body_clear(postA, nA, farB, nB):
                    pw_["body"] += 1
                    continue
                ok = True
                for fr in (0.0, 0.35, 0.7, 1.0):
                    Rm = rot2(sgn * D * fr)
                    pw = rcA + Rm @ (preB - rcA)
                    if not ctx.reach_ok(armB, [pw[0], pw[1], g.tcp_z], DOWN) or \
                            not body_clear(postA, nA, pw, Rm @ nB):
                        ok = False
                        break
                if not ok:
                    pw_["path"] += 1
                    continue
                phi = sgn * D * PIVOT_RATIO
                Gp = rcA + rot2(phi) @ (G - rcA)
                e2 = T2 - Gp
                J1 = lam * float(e2 @ e2) + rho2 * (eth - math.radians(phi)) ** 2 + \
                    ctx.reach_pen(Gp[0], Gp[1], pose[2] + phi)
                gain = J0 - J1
                if gain <= 0.05:
                    pw_["gain"] += 1
                    continue
                arc_len = float(np.linalg.norm(preB - rcA)) * math.radians(D)
                tt = 5.5 + arc_len / SLOW + 0.08 * math.ceil(D / ARC_SEG) + settle
                val = gain / tt
                if best is None or val > best["val"]:
                    best = {"type": "pivot", "val": val, "arm": armB, "armA": armA, "alpha": 90.0,
                            "cA": np.array([nA[0], nA[1], 0.0]), "nA": nA, "nB": nB,
                            "aboveA": np.array([farA[0], farA[1], reachA[armA]]),
                            "farA": np.array([farA[0], farA[1], g.tcp_z]),
                            "postA": np.array([postA[0], postA[1], g.tcp_z]),
                            "aboveB": np.array([farB[0], farB[1], reachB[armB]]),
                            "farB": np.array([farB[0], farB[1], g.tcp_z]),
                            "preB": np.array([preB[0], preB[1], g.tcp_z]),
                            "rcA": rcA, "ang": sgn * D, "time": tt, "gain": gain, "kind": "pivot",
                            "pred": (float(Gp[0]), float(Gp[1]), pose[2] + phi)}
    if best is None and ctx.npivot_log < 6:
        ctx.npivot_log += 1
        log("pivot: none (%d contact candidates); rejected %s" % (len(info), pw_))
    return best


# ----------------------------------------------------------------------------------------------- motion
def mv(ctx, arm, xyz, a, c, contact=False):
    r = ctx.robot.move(arm, [float(v) for v in xyz], [float(v) for v in a], [float(v) for v in c],
                       stop_on_contact=bool(contact))
    if not isinstance(r, dict):
        r = {"done": False, "moved": True, "why": "", "curved": False}
    ctx.parked[arm] = False
    return r


def cur_tcp(ctx, arm):
    return np.asarray(ctx.robot.state(arm)["tcp_mm"], dtype=float)


def rise(ctx, arm, xy=None, a=None, c=None, extra=0.0):
    """Straight up to the safe height (or the lower one where the safe one is out of reach)."""
    st = ctx.robot.state(arm)
    tcp = np.asarray(st["tcp_mm"], dtype=float)
    a = st["approach_dir"] if a is None else a
    c = st["closing_dir"] if c is None else c
    x, y = (tcp[0], tcp[1]) if xy is None else (xy[0], xy[1])
    for z in (ctx.z_safe + extra, ctx.z_low, ctx.z_low - 6.0):
        if tcp[2] >= z - 2.0 and xy is None:
            return True
        r = mv(ctx, arm, [x, y, z], a, c)
        if r.get("moved", False):
            return True
    log("cannot rise", arm, np.round(tcp, 1))
    return False


def back_off(ctx, arm, away=None):
    """Move the gripper a little horizontally away from the object, then up to the safe height."""
    st = ctx.robot.state(arm)
    tcp = np.asarray(st["tcp_mm"], dtype=float)
    if tcp[2] >= ctx.z_safe - 2.0:
        return
    if away is None and ctx.pose is not None:
        away = unit([tcp[0] - ctx.pose[0], tcp[1] - ctx.pose[1]])
    if away is not None and np.linalg.norm(away) > 0.5:
        mv(ctx, arm, [tcp[0] + 6.0 * away[0], tcp[1] + 6.0 * away[1], tcp[2]], st["approach_dir"], st["closing_dir"])
    rise(ctx, arm, extra=10.0)


def park(ctx, arm):
    """Lift the arm out of the way (and out of the head camera's view), fingers down."""
    back_off(ctx, arm)
    sx = -1.0 if arm == "left" else 1.0
    r = {"moved": False}
    for (x, y, z) in ((300.0, -330.0, 300.0), (300.0, -300.0, 260.0), (330.0, -280.0, 230.0)):
        r = mv(ctx, arm, [sx * x, y, z], DOWN, [1.0, 0.0, 0.0])
        if r.get("moved", False):
            break
    if not r.get("moved", False):
        go_home(ctx, arm)
    ctx.parked[arm] = True
    if ctx.active == arm:
        ctx.active = None


def raise_arms(ctx):
    for arm in ARMS:
        park(ctx, arm)


def go_down(ctx, p, down3):
    """Bring the arm of plan p above down3 and lower it there. Returns True when it is there."""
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
    rise(ctx, arm)
    above = np.asarray(p["above3"], dtype=float)
    if fresh:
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
        return False
    down3 = np.asarray(down3, dtype=float)
    r = mv(ctx, arm, down3, a, c)
    tcp = cur_tcp(ctx, arm)
    if not r.get("moved", False) or np.linalg.norm(tcp - down3) > 6.0:
        log("cannot descend", r.get("why"), np.round(tcp, 1))
        mv(ctx, arm, above, a, c)
        ctx.block(arm, p["alpha"], above[:2])
        return False
    return True


def execute_push(ctx, p):
    arm = p["arm"]
    a = p["a"]
    c = p["c"]
    pre = np.asarray(p["pre3"], dtype=float)
    if not go_down(ctx, p, pre):
        return None
    u3 = np.asarray(p["u"], dtype=float)
    end = np.asarray(p["end3"], dtype=float)
    if p["s_cmd"] <= 12.0:
        # a fine push: stop short of the expected touch, then creep in 1 mm steps (each a short, slow nudge)
        app = pre + u3 * (GAP - 3.0)
        app[2] = pre[2]
        r = mv(ctx, arm, app, a, c, contact=True)
        if r.get("moved", False):
            tcp = cur_tcp(ctx, arm)
            rem = float(np.dot(end - tcp, u3))
            nst = int(math.ceil(max(rem, 0.0) / 1.0))
            for k in range(1, nst + 1):
                nxt = tcp + u3 * min(rem, 1.0 * k)
                nxt[2] = end[2]
                rr = mv(ctx, arm, nxt, a, c)
                if not rr.get("moved", False) or "short" in str(rr.get("why", "")):
                    break
            end_tcp = cur_tcp(ctx, arm)
            back = end_tcp - u3 * 6.0
            mv(ctx, arm, back, a, c)
            rise(ctx, arm, a=a, c=c)
            log("fine push %s a=%.0f s=%.1f in %d steps end=%s pred=(%.1f, %.1f, %.1f)" % (
                arm, p["alpha"], p["s_cmd"], nst, np.round(end_tcp, 1), p["pred"][0], p["pred"][1], p["pred"][2]))
            return {"end_tcp": end_tcp, "contact_stop": None}
    r = mv(ctx, arm, end, a, c, contact=True)
    if not r.get("moved", False):
        end = pre + (end - pre) * 0.5
        r = mv(ctx, arm, end, a, c, contact=True)
        if not r.get("moved", False):
            log("push refused", r.get("why"))
            mv(ctx, arm, p["above3"], a, c)
            ctx.block(arm, p["alpha"], pre[:2])
            return None
    contact_stop = None
    why = str(r.get("why", ""))
    if "contact" in why:
        tcp = cur_tcp(ctx, arm)
        contact_stop = tcp.copy()
        rem = float(np.dot(end - tcp, u3))
        if rem > 1.0 and not ctx.heavy:
            # a touch can stop a slow move by its jolt alone: try once more, slowly
            r2 = mv(ctx, arm, end, a, c, contact=True)
            tcp2 = cur_tcp(ctx, arm)
            prog = float(np.dot(tcp2 - tcp, u3))
            if "contact" not in str(r2.get("why", "")) or prog > 3.0:
                tcp = tcp2
                rem = float(np.dot(end - tcp, u3))
                if "contact" not in str(r2.get("why", "")):
                    rem = 0.0
            else:
                log("heavy object: the push needs more than ~4 N")
                ctx.heavy = True
        if rem > 1.0:
            nstep = int(math.ceil(rem / 4.0))
            for k in range(1, nstep + 1):
                nxt = tcp + u3 * min(rem, 4.0 * k)
                nxt[2] = end[2]
                rr = mv(ctx, arm, nxt, a, c)
                if not rr.get("moved", False) or "short" in str(rr.get("why", "")):
                    break
    end_tcp = cur_tcp(ctx, arm)
    back = end_tcp - u3 * 6.0
    mv(ctx, arm, back, a, c)
    rise(ctx, arm, a=a, c=c)
    log("push %s a=%.0f s=%.1f kind=%s contact_stop=%s end=%s pred=(%.1f, %.1f, %.1f)" % (
        arm, p["alpha"], p["s_cmd"], p["kind"], contact_stop is not None, np.round(end_tcp, 1),
        p["pred"][0], p["pred"][1], p["pred"][2]))
    return {"end_tcp": end_tcp, "contact_stop": contact_stop}


def execute_arc(ctx, p):
    robot = ctx.robot
    arm = p["arm"]
    a = p["a"]
    far = np.asarray(p["far3"], dtype=float)
    pre = np.asarray(p["pre3"], dtype=float)
    if not go_down(ctx, p, far):
        return None
    c0 = np.asarray(p["c"], dtype=float)
    r = mv(ctx, arm, pre, a, c0, contact=True)
    if not r.get("moved", False):
        log("arc approach refused", r.get("why"))
        back_off(ctx, arm, away=p["nw"])
        ctx.block(arm, 90.0, far[:2])
        return None
    start = cur_tcp(ctx, arm)
    Cw = np.asarray(p["C"], dtype=float)
    ang = float(p["ang"])
    done = 0.0
    dbg = DEBUG_ARC and ctx.narc == 0
    ctx.narc += 1
    if dbg:
        debug_arc_view(ctx, p, "arc start")
    turned = False
    if ctx.heavy and not ctx.no_turn:
        tcp = cur_tcp(ctx, arm)
        rr = robot.turn(arm, [float(Cw[0]), float(Cw[1]), float(tcp[2])], [0.0, 0.0, 1.0], ang)
        if isinstance(rr, dict) and not rr.get("moved", True):
            log("arc turn refused (%s): chords instead" % rr.get("why"))
            ctx.nturn_refused += 1
            if ctx.nturn_refused >= 3:
                ctx.no_turn = True
        else:
            turned = True
            done = ang
    if not turned:
        slow = not ctx.heavy
        nseg = max(1, int(math.ceil(abs(ang) / ARC_SEG)))
        for k in range(1, nseg + 1):
            if dbg and k in (3, 5, 7):
                pz, qz, _ = look_fit(ctx, ctx.pose)
                log("DBG arc chord %d: object %s" % (k, None if pz is None else np.round(pz, 1)))
                debug_arc_view(ctx, p, "arc chord %d" % k, pose=pz)
            phi = ang * k / nseg
            Rm = rot2(phi)
            pos = Cw + Rm @ (start[:2] - Cw)
            cd = Rm @ np.asarray(p["nw"], dtype=float)
            tgt = [pos[0], pos[1], start[2]]
            rr = mv(ctx, arm, tgt, a, [cd[0], cd[1], 0.0], contact=slow)
            if not rr.get("moved", False):
                log("arc chord refused", rr.get("why"))
                break
            if slow and "contact" in str(rr.get("why", "")):
                # once more slowly (a jolt can stop a slow move); a second stop means a heavy object
                rr = mv(ctx, arm, tgt, a, [cd[0], cd[1], 0.0], contact=True)
                if "contact" in str(rr.get("why", "")):
                    log("the arc needs more than ~4 N: faster chords")
                    ctx.heavy = True
                    slow = False
                    rr = mv(ctx, arm, tgt, a, [cd[0], cd[1], 0.0], contact=False)
                if not rr.get("moved", False):
                    break
            done = phi
    st = robot.state(arm)
    tcp = np.asarray(st["tcp_mm"], dtype=float)
    away = rot2(done) @ np.asarray(p["nw"], dtype=float)
    mv(ctx, arm, [tcp[0] + 6.0 * away[0], tcp[1] + 6.0 * away[1], tcp[2]], st["approach_dir"], st["closing_dir"])
    rise(ctx, arm)
    log("arc %s ang=%.1f done=%.1f C=(%.1f, %.1f) R=%.1f lever=%.1f pred=(%.1f, %.1f, %.1f)" % (
        arm, ang, done, Cw[0], Cw[1], p["R"], p["lever"], p["pred"][0], p["pred"][1], p["pred"][2]))
    if abs(done) < 1.0:
        ctx.block(arm, 90.0, far[:2])
        return None
    return {"end_tcp": tcp, "contact_stop": None, "done": done}


def execute_pivot(ctx, p):
    robot = ctx.robot
    armA = p["armA"]
    armB = p["arm"]
    cA = np.asarray(p["cA"], dtype=float)
    nB = np.asarray(p["nB"], dtype=float)
    cB = np.array([nB[0], nB[1], 0.0])
    if ctx.active is not None and ctx.active != armA:
        park(ctx, ctx.active)
    # the post
    pa = {"arm": armA, "a": DOWN, "c": cA, "above3": p["aboveA"], "alpha": 90.0}
    if not go_down(ctx, pa, p["farA"]):
        ctx.pivot_fails += 1
        return None
    mv(ctx, armA, p["postA"], DOWN, cA, contact=True)

    def give_up(why):
        log("pivot abandoned:", why)
        ctx.pivot_fails += 1
        rise(ctx, armB)
        park(ctx, armB)
        st = robot.state(armA)
        tcp = np.asarray(st["tcp_mm"], dtype=float)
        nA = np.asarray(p["nA"], dtype=float)
        mv(ctx, armA, [tcp[0] + 5.0 * nA[0], tcp[1] + 5.0 * nA[1], tcp[2]], DOWN, cA)
        rise(ctx, armA)
        ctx.active = armA
        return None

    # the pusher (the post arm stays where it is)
    if not ctx.closed[armB]:
        robot.set_gripper(armB, 0.0)
        ctx.closed[armB] = True
    above = np.asarray(p["aboveB"], dtype=float)
    mv(ctx, armB, [above[0], above[1], max(ctx.z_safe, 150.0)], DOWN, cB)
    r = mv(ctx, armB, above, DOWN, cB)
    if not r.get("moved", False) or float(np.linalg.norm(cur_tcp(ctx, armB) - above)) > 10.0:
        return give_up("pusher cannot get above")
    far = np.asarray(p["farB"], dtype=float)
    r = mv(ctx, armB, far, DOWN, cB)
    if not r.get("moved", False) or float(np.linalg.norm(cur_tcp(ctx, armB) - far)) > 6.0:
        return give_up("pusher cannot descend")
    mv(ctx, armB, p["preB"], DOWN, cB, contact=True)
    start = cur_tcp(ctx, armB)
    centre = np.asarray(p["rcA"], dtype=float)
    ang = float(p["ang"])
    nseg = max(1, int(math.ceil(abs(ang) / ARC_SEG)))
    done = 0.0
    for k in range(1, nseg + 1):
        phi = ang * k / nseg
        Rm = rot2(phi)
        pos = centre + Rm @ (start[:2] - centre)
        cd = Rm @ nB
        tgt = [pos[0], pos[1], start[2]]
        rr = mv(ctx, armB, tgt, DOWN, [cd[0], cd[1], 0.0], contact=True)
        if not rr.get("moved", False):
            break
        if "contact" in str(rr.get("why", "")):
            rr = mv(ctx, armB, tgt, DOWN, [cd[0], cd[1], 0.0], contact=True)
            if "contact" in str(rr.get("why", "")):
                rr = mv(ctx, armB, tgt, DOWN, [cd[0], cd[1], 0.0], contact=False)
            if not rr.get("moved", False):
                break
        done = phi
    # let go: the pusher backs off and rises, then the post
    st = robot.state(armB)
    tcp = np.asarray(st["tcp_mm"], dtype=float)
    away = rot2(done) @ nB
    mv(ctx, armB, [tcp[0] + 6.0 * away[0], tcp[1] + 6.0 * away[1], tcp[2]], st["approach_dir"], st["closing_dir"])
    rise(ctx, armB)
    st = robot.state(armA)
    tA = np.asarray(st["tcp_mm"], dtype=float)
    nA = np.asarray(p["nA"], dtype=float)
    mv(ctx, armA, [tA[0] + 5.0 * nA[0], tA[1] + 5.0 * nA[1], tA[2]], st["approach_dir"], st["closing_dir"])
    rise(ctx, armA)
    park(ctx, armA)
    ctx.active = armB
    ctx.parked[armB] = False
    log("pivot post %s at (%.1f, %.1f), pusher %s ang=%.1f done=%.1f pred=(%.1f, %.1f, %.1f)" % (
        armA, centre[0], centre[1], armB, ang, done, p["pred"][0], p["pred"][1], p["pred"][2]))
    if abs(done) < 1.0:
        ctx.pivot_fails += 1
        return None
    return {"end_tcp": tcp, "contact_stop": None, "done": done}


# ----------------------------------------------------------------------------------------------- observing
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
        thetas = pred[2] + np.arange(-36.0, 36.01, 2.0)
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
        st = ctx.robot.state(ctx.active)
        tcp = np.asarray(st["tcp_mm"], dtype=float)
        mv(ctx, ctx.active, [tcp[0], tcp[1], max(tcp[2], 250.0)], st["approach_dir"], st["closing_dir"])
        pose, q, cams = look_fit(ctx, pred)
        if poor(q):
            park(ctx, ctx.active)
            pose, q, cams = look_fit(ctx, pred)
    if check_rest and pose is not None:
        for _ in range(8):
            ctx.robot.wait(0.3)
            p2, q2, cams = look_fit(ctx, pose)
            if p2 is None:
                break
            moved = math.hypot(p2[0] - pose[0], p2[1] - pose[1]) > 0.8 or abs(wrap_deg(p2[2] - pose[2])) > 0.5
            pose, q = p2, q2
            if not moved:
                break
            if not ctx.slippery:
                log("slippery: the object moves on after the push")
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
    dx = new[0] - old[0]
    dy = new[1] - old[1]
    dth = math.radians(wrap_deg(new[2] - old[2]))
    if p["type"] == "pivot":
        cmd = info.get("done", p["ang"])
        r = math.degrees(dth) / cmd if abs(cmd) > 1.0 else 0.0
        if r < 0.3:
            ctx.pivot_fails += 1
        log("learn pivot: moved (%.1f, %.1f, %.1f deg) for %.1f deg (ratio %.2f), pred err (%.1f, %.1f, %.1f)" % (
            dx, dy, math.degrees(dth), cmd, r, new[0] - p["pred"][0], new[1] - p["pred"][1],
            wrap_deg(new[2] - p["pred"][2])))
        return
    if p["type"] == "arc":
        cmd = math.radians(info.get("done", p["ang"]))
        if abs(math.degrees(dth)) < 1.0 and math.hypot(dx, dy) < 2.0:
            ctx.block(p["arm"], 90.0, np.asarray(p["far3"], dtype=float)[:2])
            log("arc without effect: blocked for a while")
        if abs(cmd) > math.radians(8.0):
            ratio = float(np.clip(dth / cmd, 0.0, 1.5))
            ctx.arc_ratio = float(np.clip(0.5 * ctx.arc_ratio + 0.5 * ratio, 0.15, 1.2))
        log("learn arc: moved (%.1f, %.1f, %.1f deg) for %.1f deg, pred err (%.1f, %.1f, %.1f), arc ratio %.2f" % (
            dx, dy, math.degrees(dth), math.degrees(cmd), new[0] - p["pred"][0], new[1] - p["pred"][1],
            wrap_deg(new[2] - p["pred"][2]), ctx.arc_ratio))
        return
    tm = ctx.tmpl
    alpha = float(p["alpha"])
    u2 = np.asarray(p["u"][:2], dtype=float)
    Lm = p["Lg"]
    samples = []
    moved = dx * u2[0] + dy * u2[1] > 1.5 or abs(math.degrees(dth)) > 1.5
    g_end = gap_along(tm, new, info["end_tcp"][:2], u2)
    if moved and g_end is not None:
        samples.append(g_end - Lm)
    Vw = p["Vw"]
    w = p["w"]
    rho2 = tm.rho ** 2
    gg = float(Vw @ Vw) + rho2 * w * w
    s_act = (dx * Vw[0] + dy * Vw[1] + rho2 * w * dth) / max(gg, 1e-9)
    if not moved and p["s_cmd"] >= 2.0 and s_act < 0.3 * p["s_cmd"]:
        # the fingers did not reach the object: they reach less far than modelled (or the push is blocked)
        if g_end is not None and info.get("contact_stop") is None:
            samples.append(min(g_end - Lm - 2.0, ctx.dlt(alpha) - 0.5 * p["s_cmd"]))
        ctx.block(p["arm"], alpha, np.asarray(p["pre3"], dtype=float)[:2])
        log("push without effect: blocked for a while")
    lst = ctx.dsamp.setdefault(alpha, [])
    for s in samples:
        if -10.0 < s < 20.0:
            lst.append(s)
    if lst:
        ds = sorted(lst[-6:])
        d = float(np.median(ds)) if len(ds) >= 3 else ds[0]
        ctx.dal[alpha] = float(np.clip(d, -6.0, 8.0))
        if alpha >= 89.9:
            ctx.delta = ctx.dal[alpha]
    if p["s_cmd"] >= 8.0:
        ratio = float(np.clip(s_act / p["s_cmd"], 0.3, 3.0))
        ctx.kappa = float(np.clip(0.6 * ctx.kappa + 0.4 * ratio, 0.5, 2.5))
        if s_act > 1.25 * p["s_cmd"] + 3.0 and not ctx.slippery:
            log("slippery: the object slid on past the push")
            ctx.slippery = True
    pr_dth = wrap_deg(p["pred"][2] - old[2])
    if abs(pr_dth) > 3.0:
        r = float(np.clip(math.degrees(dth) / pr_dth, 0.0, 1.5)) * ctx.rot_eff
        ctx.rot_eff = float(np.clip(0.5 * ctx.rot_eff + 0.5 * r, 0.15, 1.2))
    log("learn: moved (%.1f, %.1f, %.1f deg) s_act %.1f / cmd %.1f, pred err (%.1f, %.1f, %.1f), "
        "delta[%.0f] %.1f, kappa %.2f, rot_eff %.2f" %
        (dx, dy, math.degrees(dth), s_act, p["s_cmd"], new[0] - p["pred"][0], new[1] - p["pred"][1],
         wrap_deg(new[2] - p["pred"][2]), alpha, ctx.dlt(alpha), ctx.kappa, ctx.rot_eff))


def rect_centre(tm, pose):
    try:
        w = Template.to_world(tm.p, pose).astype(np.float32)
        r = cv2.minAreaRect(w)
        return "(%.1f, %.1f) %.1fx%.1f" % (r[0][0], r[0][1], r[1][0], r[1][1])
    except Exception as ex:
        return repr(ex)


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
    r = 1.5
    for arm in ARMS:
        if ctx.active == arm:
            r += 4.2
        elif not ctx.parked[arm]:
            r += 1.0
        else:
            r += 2.0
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
    log("object: h %.1f area %.0f mm2 centroid (%.1f, %.1f) rmax %.1f cfric %.1f rho %.1f free ring %.2f" %
        (h, tm.area, tm.c0[0], tm.c0[1], tm.rmax, tm.cfric, tm.rho, free_frac))
    mk = detect_mark(ctx.robot, cams, tm, mask)
    if mk is None:
        log("no mark found")
        return False
    ctx.h = h
    ctx.tmpl = tm
    ctx.mark_pose = mk["pose"]
    ctx.target = mk["pose"]
    ctx.pose = (float(tm.c0[0]), float(tm.c0[1]), 0.0)
    return True


def main(ctx):
    robot = ctx.robot
    for arm in ARMS:
        try:
            ctx.home_c[arm] = unit(robot.state(arm)["closing_dir"])
        except Exception as ex:
            log("start state failed", repr(ex))
    cams0 = make_cams(robot.look())
    for cam in cams0:
        log("cam %s calib err %.2f off %.1f table z %.2f" % (cam.name, cam.calib_err, cam.off, cam.ztab))
    fm = measure_fingers(robot, cams0)
    w_tip, taper = (fm if fm is not None else (W_TIP + 3.0, TAPER))
    log("finger model: half-thickness %.1f at the tips, taper %.3f" % (w_tip, taper))
    raise_arms(ctx)
    for arm in ARMS:
        try:
            if at_park(ctx, arm):
                ctx.park_c[arm] = unit(robot.state(arm)["closing_dir"])
        except Exception as ex:
            log("park state failed", repr(ex))
    cams = make_cams(robot.look())
    if not perceive(ctx, cams):
        log("perception failed with the arms raised; trying the first look")
        if not perceive(ctx, cams0):
            return
        cams = cams0
    overlay(ctx, cams, "start: object (magenta) and mark (green)")
    tm = ctx.tmpl
    log("box centres: object %s, mark %s" % (rect_centre(tm, ctx.pose), rect_centre(tm, ctx.mark_pose)))
    ctx.z_safe = ctx.h + 42.0
    ctx.z_low = ctx.h + 26.0
    ctx.z_min = ctx.h + 20.0
    try:
        hull = cv2.convexHull(tm.p.astype(np.float32)).reshape(-1, 2).astype(float)
    except Exception:
        hull = tm.p
    ctx.hull = hull
    fp = finger_points(w_tip, taper)
    ctx.geoms = [PusherGeom(a, ctx.h, fp) for a in ALPHAS]
    for g in ctx.geoms:
        log("pusher alpha %.0f ok %s tcp_z %.1f L %.1f" % (g.alpha, g.ok, g.tcp_z, g.L))
        if g.alpha >= 89.9:
            ctx.g90 = g
    ctx.cands = make_candidates(tm)
    try:
        angs = [math.degrees(math.atan2(c.u[1], c.u[0])) for c in ctx.cands]
        hist, _ = np.histogram(angs, bins=np.arange(-180.0, 180.1, 30.0))
        log("candidate push directions (object frame, 30-deg bins from -180): %s" % list(hist))
    except Exception as ex:
        log("cand hist failed", repr(ex))
    sym = symmetry_angles(tm)
    log("candidates %d symmetry %s" % (len(ctx.cands), sym))
    best_cov = -1.0
    stall = 0
    fails = 0
    nact = 0
    verified = False
    while True:
        ctx.target = effective_target(ctx, sym)
        cov = tm.coverage(ctx.pose, ctx.target)
        ex, ey, eth = errors(ctx)
        tl = ctx.time_left()
        log("t=%.1f pose (%.1f, %.1f, %.1f) err (%.1f, %.1f, %.1f) coverage %.3f" %
            (100.0 - tl, ctx.pose[0], ctx.pose[1], ctx.pose[2], ex, ey, math.degrees(eth), cov))
        if cov > best_cov + 0.004:
            best_cov = cov
            stall = 0
        else:
            stall += 1
        reserve = finish_reserve(ctx)
        if tl < reserve + 2.5:
            break
        good = (cov >= 0.975 or (cov >= 0.95 and (stall >= 4 or tl < reserve + 8.0 or verified))
                or (cov >= 0.93 and (stall >= 8 or tl < reserve + 5.0)))
        p = None
        if not good:
            p = plan(ctx)
            if p is not None and cov >= 0.93:
                pc = tm.coverage(p["pred"], ctx.target)
                if pc < cov + 0.004:
                    log("no worthwhile action (predicted coverage %.3f)" % pc)
                    if cov >= 0.95:
                        good = True
        if good:
            if not verified and ctx.active is not None and tl > reserve + 4.5:
                # look once more with the arm out of the way (and the object surely at rest)
                log("verifying with the arm out of the view")
                park(ctx, ctx.active)
                newp, q, cams = observe(ctx, ctx.pose, True)
                verified = True
                if newp is not None:
                    ctx.pose = newp
                continue
            break
        verified = False
        if p is None:
            log("no feasible action")
            if ctx.active is not None and fails < 3:
                fails += 1
                park(ctx, ctx.active)
                continue
            if (ctx.blocked or ctx.dal) and fails < 5:
                fails += 1
                ctx.blocked = []
                ctx.dal = {}
                ctx.dsamp = {}
                ctx.delta = 0.0
                continue
            break
        if tl < reserve + p["time"] + 1.0:
            log("not enough time for another action")
            break
        log("plan %s %s gain %.0f time %.1f" % (p["type"], p["arm"], p["gain"], p["time"]))
        old = ctx.pose
        try:
            if p["type"] == "arc":
                info = execute_arc(ctx, p)
            elif p["type"] == "pivot":
                info = execute_pivot(ctx, p)
            else:
                info = execute_push(ctx, p)
        except Exception as ex:
            if "TimeUp" in repr(ex) or "over" in str(ex):
                raise
            log("action failed:", repr(ex))
            info = None
            for arm in ARMS:
                try:
                    rise(ctx, arm)
                except Exception:
                    pass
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
        learn(ctx, p, info, old, newp)
        ctx.pose = newp
        nact += 1
        if nact in (1, 4, 10):
            overlay(ctx, cams, "after action %d" % nact)
    overlay(ctx, cams, "end of pushing")
    log("box centre at the end: object %s" % rect_centre(tm, ctx.pose))


def at_park(ctx, arm):
    tcp = cur_tcp(ctx, arm)
    return float(np.linalg.norm(tcp - PARK[arm])) < 30.0


def finish(ctx):
    """Clear of the object, fingers open, both arms home. home() turns the joints directly, which from a low pose
    far out can sweep through things: always go to the raised park pose by straight moves first."""
    robot = ctx.robot
    order = [a for a in ARMS if a == ctx.active] + [a for a in ARMS if a != ctx.active]
    for arm in order:
        st = robot.state(arm)
        tcp = np.asarray(st["tcp_mm"], dtype=float)
        a = np.asarray(st["approach_dir"], dtype=float)
        at_home = float(np.linalg.norm(tcp - HOME[arm])) < 25.0 and a[1] > 0.97
        if not at_home and not at_park(ctx, arm):
            park(ctx, arm)
        st = robot.state(arm)
        if ctx.closed[arm] or float(st.get("commanded_mm", 88.0)) < 80.0 or float(st.get("opening_mm", 88.0)) < 75.0:
            robot.set_gripper(arm, 88.0)
            ctx.closed[arm] = False
        if not at_home:
            go_home(ctx, arm)
        if ctx.active == arm:
            ctx.active = None
    for arm in ARMS:
        st = robot.state(arm)
        log("final %s: tcp %s approach %s closing %s opening %.1f" % (
            arm, np.round(st["tcp_mm"], 1), np.round(st["approach_dir"], 2), np.round(st["closing_dir"], 2),
            float(st["opening_mm"])))


def go_home(ctx, arm):
    """Back to the start pose by straight moves (park -> 45 deg -> start pose), then home() for the last bit: a
    joint-space home() from an arbitrary joint configuration can swing the arm through the table."""
    robot = ctx.robot
    sx = -1.0 if arm == "left" else 1.0
    fwd = np.array([0.0, 1.0, 0.0])
    mid = unit([0.0, 1.0, -1.0])
    mid2 = unit([0.0, 1.0, -0.4])
    # at the park pose the hand should be as it was there after the first raise (same way round), else the way
    # down to the start pose needs the wrist to swing: turn it over about the vertical first
    try:
        st = robot.state(arm)
        tcp = np.asarray(st["tcp_mm"], dtype=float)
        c = unit(st["closing_dir"])
        pc = ctx.park_c.get(arm)
        log("go_home %s: from %s closing %s (park closing at the start %s)" % (
            arm, np.round(tcp, 1), np.round(c, 2), None if pc is None else np.round(pc, 2)))
        if pc is not None and at_park(ctx, arm) and float(c @ pc) < -0.5:
            rt = robot.turn(arm, [float(v) for v in tcp], [0.0, 0.0, 1.0], 180.0)
            st = robot.state(arm)
            log("go_home %s: turned over at the park pose (%s), closing now %s" % (
                arm, rt.get("why") if isinstance(rt, dict) else rt, np.round(st["closing_dir"], 2)))
    except Exception as ex:
        log("go_home check failed", repr(ex))
    for (xyz, a) in (([sx * 300.0, -270.0, 210.0], mid), ([sx * 300.0, -235.0, 180.0], mid2),
                     (list(HOME[arm]), fwd)):
        r = mv(ctx, arm, xyz, a, [1.0, 0.0, 0.0])
        if not r.get("moved", False):
            log("go_home %s: waypoint refused (%s)" % (arm, r.get("why")))
            # turn the hand about its tool point first, then move there without turning
            st = robot.state(arm)
            tcp = np.asarray(st["tcp_mm"], dtype=float)
            a0 = unit(st["approach_dir"])
            ax = np.cross(a0, a)
            if float(np.linalg.norm(ax)) > 1e-3:
                ang = math.degrees(math.atan2(float(np.linalg.norm(ax)), float(a0 @ a)))
                rt = robot.turn(arm, [float(v) for v in tcp], [float(v) for v in unit(ax)], ang)
                log("go_home %s: turn %.1f deg -> %s" % (arm, ang, rt.get("why") if isinstance(rt, dict) else rt))
            st = robot.state(arm)
            r = mv(ctx, arm, xyz, st["approach_dir"], st["closing_dir"])
            if not r.get("moved", False):
                log("go_home %s: still refused (%s)" % (arm, r.get("why")))
    # the task asks for the hand back at its start pose (within 150 mm and 20 deg): that is enough; home() is
    # only the last resort (from another joint configuration it can sweep the arm through things)
    st = robot.state(arm)
    tcp = np.asarray(st["tcp_mm"], dtype=float)
    a = np.asarray(st["approach_dir"], dtype=float)
    if float(np.max(np.abs(tcp - HOME[arm]))) < 40.0 and a[1] > 0.97:
        c = np.asarray(st["closing_dir"], dtype=float)
        if float(c @ ctx.home_c[arm]) < 0.0:
            # the hand is upside down about its pointing axis compared with the start: turn it over
            r = robot.turn(arm, [float(v) for v in tcp], [0.0, 1.0, 0.0], 180.0)
            st = robot.state(arm)
            log("go_home %s: turned the hand over (%s), closing now %s" % (
                arm, r.get("why") if isinstance(r, dict) else r, np.round(st["closing_dir"], 2)))
            c = np.asarray(st["closing_dir"], dtype=float)
        if float(c @ ctx.home_c[arm]) > 0.9:
            return
    log("go_home %s: not at the start pose by straight moves (%s): home()" % (arm, np.round(tcp, 1)))
    r = robot.home(arm)
    if not (isinstance(r, dict) and r.get("done", False)):
        log("home %s: %s" % (arm, r.get("why") if isinstance(r, dict) else r))
        mv(ctx, arm, list(HOME[arm]), fwd, [1.0, 0.0, 0.0])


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
