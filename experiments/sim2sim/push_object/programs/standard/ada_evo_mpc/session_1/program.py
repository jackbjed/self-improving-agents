"""Push a letter-shaped object onto the marked area of the same letter.

  * perception on a 2 mm table grid: the object's top face (depth, all cameras) gives its footprint (a template);
    the mark is found with SAM masks and colour outliers on the flat table, then the template is fitted to it.
  * pushing with a closed gripper, fingers tilted 70 deg below horizontal along the push (vertical front face, ~6 mm
    ahead of the TCP, measured in the world model), its lowest point 4 mm above the table.
  * planning: a vectorized quasi-static point-push model (ellipsoidal limit surface, friction cone at the finger) is
    rolled out for many contact points / directions / distances; the push with the best predicted reduction of the
    pose error per second is executed, the object is re-observed, the slide after a push is learnt.
  * optionally the world model checks the best few candidates (full command sequences) before execution.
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

# pusher configurations (closed gripper), measured in the world model
PUSH_Z = {"t70": 17.0, "down": 16.6}       # TCP height while pushing: lowest point ~4 mm above the table
TILT = {"t70": 70.0, "down": 90.0}
CFGS = ("t70", "down")
V_STOP = 50.0                               # mm/s of a stop_on_contact move
MARK_PHRASES = ("flat letter shape on the table", "colored mark on the table", "letter-shaped object")
WM_MUS = (0.05, 0.12, 0.3, 0.7)
DIAG_PERCEPTION = False
COV_DONE = 0.955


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
        """+1 the camera sees a surface at (XX, YY, z0) (height within [z0-zlo, z0+zhi]), -1 its ray passes the
        point (the surface seen is deeper), 0 unknown."""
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
        ui[~ok] = -1
        vi[~ok] = -1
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


def gripper_boxes(robot):
    out = []
    for arm in ARMS:
        try:
            st = robot.state(arm)
            tcp = np.asarray(st["tcp_mm"], dtype=float)
            a = unit(st["approach_dir"])
            c = np.asarray(st["closing_dir"], dtype=float)
            c = unit(c - a * float(np.dot(c, a)))
            b = np.cross(a, c)
            out.append((tcp, a, c, b, float(st.get("opening_mm", 0.0)) / 2.0))
        except Exception as ex:
            log("gripper box failed", arm, repr(ex))
    return out


def in_gripper(X, boxes):
    X = np.asarray(X, dtype=float).reshape(-1, 3)
    m = np.zeros(X.shape[0], dtype=bool)
    for tcp, a, c, b, ho in boxes:
        d = X - tcp
        s = d @ a
        t = d @ c
        w = d @ b
        m |= (s > -110.0) & (s < 18.0) & (np.abs(t) < ho + 42.0) & (np.abs(w) < 40.0)
    return m


# ----------------------------------------------------------------------------------------------- object
def object_evidence(cams, h, roi, boxes=None):
    """+1 where the object's top face (height h) is seen, -1 where a ray passes height h there."""
    XX, YY = roi_cells(roi)
    acc = np.zeros(XX.shape, dtype=float)
    cnt = np.zeros(XX.shape, dtype=float)
    for cam in cams:
        # only surfaces within 1 mm below the top count: a looser tolerance lets the side face just below the top
        # rim count as top and widens the footprint on the camera's side
        st, _, _ = cam.status(XX, YY, h, 1.0, 3.5, 4.5, 2.5)
        acc += st
        cnt += (st != 0)
    Er = np.where(cnt > 0, acc / np.maximum(cnt, 1.0), 0.0)
    Er[robot_zone_xy(XX, YY)] = 0.0
    if boxes:
        X = np.stack([XX.ravel(), YY.ravel(), np.full(XX.size, float(h))], axis=1)
        ig = in_gripper(X, boxes).reshape(XX.shape)
        Er[ig] = 0.0
    E = np.zeros((NY, NX), dtype=np.float32)
    j0, j1, i0, i1 = roi
    E[j0:j1, i0:i1] = Er
    return E


class Template:
    """The object's footprint (seen from above) in its own frame: centroid at 0, theta = 0 as first seen."""

    def __init__(self, cells_xy):
        cells_xy = np.asarray(cells_xy, dtype=float)
        self.c0 = cells_xy.mean(axis=0)
        p = cells_xy - self.c0
        self.p = p
        # sub-cell samples at random offsets: with a common lattice the fit score is piecewise linear with aligned
        # breakpoints and its optimum snaps to 1 mm steps
        rs = np.random.default_rng(12345)
        sub = rs.uniform(-CELL / 2.0, CELL / 2.0, size=(p.shape[0], 4, 2))
        self.ps = (p[:, None, :] + sub).reshape(-1, 2)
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
        q = np.asarray(q, dtype=float).reshape(-1, 2)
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
        w = self.to_world(self.ps, target)
        q = self.to_obj(w, pose)
        return float(np.mean(self.sdf_at(q) < 0.0))

    def sdf_world(self, pose, w):
        return self.sdf_at(self.to_obj(w, pose))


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


def detect_object(cams, boxes):
    pts = []
    for cam in cams:
        P = cam.P.reshape(-1, 3)
        ok = np.all(np.isfinite(P), axis=1)
        P = P[ok]
        P = P[(P[:, 2] > 4.5) & (P[:, 2] < 110.0)]
        if P.shape[0] == 0:
            continue
        P = P[~robot_zone_xy(P[:, 0], P[:, 1])]
        if boxes:
            P = P[~in_gripper(P, boxes)]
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


def build_template(cams, h, bbox, boxes):
    roi = roi_box(bbox[0] - 40, bbox[1] + 40, bbox[2] - 40, bbox[3] + 40)
    E = object_evidence(cams, h, roi, boxes)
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
        small = np.nonzero(np.asarray(sizes) < 25)[0] + 1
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


# ----------------------------------------------------------------------------------------------- mark
def mark_search(E, tmpl, step=3.0):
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


def mark_precision(E, tmpl, pose):
    """fraction of the positive evidence within 30 mm of the placed letter that lies on the letter."""
    q = Template.to_world(tmpl.ps, pose)
    fi, fj = world_to_grid(q[:, 0], q[:, 1])
    ii = np.clip(np.round(fi).astype(int), 0, NX - 1)
    jj = np.clip(np.round(fj).astype(int), 0, NY - 1)
    T = np.zeros((NY, NX), dtype=np.uint8)
    T[jj, ii] = 1
    T = cv2.morphologyEx(T, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    near = cv2.dilate(T, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0
    pos = E > 0.5
    tot = float(np.sum(pos & near))
    if tot < 1.0:
        return 0.0
    return float(np.sum(pos & (T > 0))) / tot


def detect_mark(robot, cams, tmpl, obj_mask, ctx):
    head = None
    for c in cams:
        if c.name == "head":
            head = c
    if head is None:
        return None
    XX, YY = roi_cells((0, NY, 0, NX))
    st, ui, vi = head.status(XX, YY, 0.0, 4.0, 4.0, 5.0, 1e9)
    rz = robot_zone_xy(XX, YY)
    block = cv2.dilate(obj_mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    hit = (st == 1) & ~rz & ~block
    ncell = tmpl.area / (CELL * CELL)
    log("mark: flat table cells seen %d" % int(hit.sum()))
    # head pixels on the object
    P = head.P
    fin = np.all(np.isfinite(P), axis=2)
    Pz = np.where(fin, P[:, :, 2], -100.0)
    gi, gj = world_to_grid(np.where(fin, P[:, :, 0], X0), np.where(fin, P[:, :, 1], Y0))
    gi = np.clip(np.round(gi).astype(int), 0, NX - 1)
    gj = np.clip(np.round(gj).astype(int), 0, NY - 1)
    big = cv2.dilate(obj_mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    obj_px = (Pz > 3.0) & big[gj, gi]
    maps = []
    seen = []
    ell5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for phrase in MARK_PHRASES:
        try:
            segs = robot.segment(head.frame, phrase)
        except Exception as ex:
            log("segment failed", repr(ex))
            break
        for (mask, sc) in list(segs)[:4]:
            mask = np.asarray(mask, dtype=bool)
            ar = int(mask.sum())
            if ar < 60:
                continue
            of = float((mask & obj_px).sum()) / ar
            if of > 0.3:
                continue
            inm = np.zeros((NY, NX), dtype=bool)
            inm[hit] = mask[vi[hit], ui[hit]]
            nin = int(inm.sum())
            if nin < 0.2 * ncell or nin > 4.0 * ncell:
                continue
            dup = False
            for s0 in seen:
                if float((s0 & inm).sum()) > 0.9 * float((s0 | inm).sum()):
                    dup = True
                    break
            if dup:
                continue
            seen.append(inm)
            filled = ndimage.binary_fill_holes(cv2.morphologyEx(inm.astype(np.uint8), cv2.MORPH_CLOSE, ell5) > 0)
            E = np.where(filled, 1.0, np.where(hit, -0.5, 0.0)).astype(np.float32)
            maps.append(("sam '%s' %.2f" % (phrase, float(sc)), E))
    # colour outliers (Lab) on the flat table
    try:
        lab = cv2.cvtColor(head.rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        vals = lab[vi[hit], ui[hit]]
        med = np.median(vals, axis=0)
        mad = np.maximum(1.4826 * np.median(np.abs(vals - med), axis=0), np.array([4.0, 1.5, 1.5]))
        dab = np.sqrt(((vals[:, 1] - med[1]) / mad[1]) ** 2 + ((vals[:, 2] - med[2]) / mad[2]) ** 2)
        dl = (vals[:, 0] - med[0]) / mad[0]
        log("mark: table Lab median %s mad %s" % (np.round(med, 1).tolist(), np.round(mad, 2).tolist()))
        for (ta, tl) in ((6.0, 4.0), (9.0, 5.0)):
            mk = (dab > ta) | (dl > tl)
            M = np.zeros((NY, NX), dtype=bool)
            M[hit] = mk
            M8 = M.astype(np.uint8)
            maps.append(("colour %.0f raw" % ta, np.where(M, 1.0, np.where(hit, -0.5, 0.0)).astype(np.float32)))
            for ks in (5, 9):
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
                mc = cv2.morphologyEx(M8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                mc = cv2.morphologyEx(mc, cv2.MORPH_CLOSE, k) > 0
                mc = ndimage.binary_fill_holes(mc)
                maps.append(("colour %.0f close%d" % (ta, ks),
                             np.where(mc, 1.0, np.where(hit, -0.5, 0.0)).astype(np.float32)))
    except Exception as ex:
        log("colour map failed", repr(ex))
    best = None
    for name, E in maps:
        try:
            cands = mark_search(E, tmpl)
        except Exception as ex:
            log("mark search failed", name, repr(ex))
            continue
        if cands:
            # how much of the evidence near the placement the letter explains (a big blob also scores high
            # on the template's own cells)
            prec = mark_precision(E, tmpl, cands[0][1:])
            f = cands[0][0] * prec
            log("mark map %s: best %s precision %.2f -> %.3f" %
                (name, ["%.3f@(%.0f,%.0f,%.0f)" % c for c in cands[:3]], prec, f))
            if best is None or f > best[0]:
                best = (f, name, [(c[0] * prec,) + tuple(c[1:]) for c in cands], E)
        else:
            log("mark map %s: nothing" % name)
    if best is None:
        return None
    sc, name, cands, E = best
    good = [c for c in cands if c[0] >= sc - 0.03]
    good.sort(key=lambda c: abs(wrap_deg(c[3])))
    chosen = good[0]
    q = Template.to_world(tmpl.ps, chosen[1:])
    fi, fj = world_to_grid(q[:, 0], q[:, 1])
    hv = ndimage.map_coordinates(hit.astype(np.float32), [fj, fi], order=0, mode="constant", cval=0.0)
    bigger = (cv2.dilate(obj_mask.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0).astype(np.float32)
    blk = ndimage.map_coordinates(bigger, [fj, fi], order=0, mode="constant", cval=0.0)
    unknown = float(np.mean((hv < 0.5) & (blk < 0.5)))
    log("mark: chosen %s score %.3f pose (%.1f, %.1f, %.1f) unknown %.2f" %
        (name, chosen[0], chosen[1], chosen[2], chosen[3], unknown))
    return {"pose": (chosen[1], chosen[2], chosen[3]), "score": chosen[0], "unknown": unknown}


# ----------------------------------------------------------------------------------------------- pusher model
def front_extent(cfg, h):
    if cfg == "t70":
        return 6.0
    return 2.2 + 0.46 * max(0.0, min(h, 45.0) - 12.0)


def orient(cfg, u):
    uu = unit([float(u[0]), float(u[1])])
    al = math.radians(TILT[cfg])
    ca, sa = math.cos(al), math.sin(al)
    if TILT[cfg] >= 89.9:
        ca, sa = 0.0, 1.0
    a = np.array([ca * uu[0], ca * uu[1], -sa])
    c = np.array([sa * uu[0], sa * uu[1], ca])
    return a, c


# footprint of the pusher at heights up to the object's top, (along u, across u) relative to the TCP
def pusher_footprint(cfg, ef):
    us = np.arange(-36.0, ef + 0.01, 6.0)
    if cfg == "down":
        us = np.arange(-ef - 2.0, ef + 0.01, 3.0)
    ts = np.arange(-16.0, 16.01, 8.0)
    UU, TT = np.meshgrid(np.append(us, ef), ts)
    return np.stack([UU.ravel(), TT.ravel()], axis=1)


def reach_mask(arm, T, A):
    """approximate reachability of TCP positions T (N,3) with approach dirs A (N,3)."""
    b = BASE[arm]
    W = T - 238.0 * A
    d = np.sqrt((W[:, 0] - b[0]) ** 2 + (W[:, 1] - b[1]) ** 2 + (W[:, 2] - 112.0) ** 2)
    hd = np.hypot(T[:, 0] - b[0], T[:, 1] - b[1])
    ok = (d <= 512.0) & (hd >= 140.0) & (T[:, 1] > -390.0)
    if arm == "left":
        ok &= T[:, 0] < 200.0
    else:
        ok &= T[:, 0] > -200.0
    return ok


# ----------------------------------------------------------------------------------------------- push model
def contour_samples(tm, step_px=2):
    res = cv2.findContours(tm.mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnts = res[-2]
    allq = []
    for cn in cnts:
        cn = cn.reshape(-1, 2).astype(float)
        if cn.shape[0] < 8:
            continue
        cn = cn[::step_px]
        allq.append(np.stack([(cn[:, 0] - tm.PR + tm.poff[0]) * CELL,
                              (cn[:, 1] - tm.PR + tm.poff[1]) * CELL], axis=1))
    if not allq:
        return np.zeros((0, 2)), np.zeros((0, 2))
    q = np.concatenate(allq, axis=0)
    n = tm.normal_at(q)
    sd = tm.sdf_at(q)
    b = q - n * sd[:, None]
    return b, n


def rollout(tm, pose, S, U, nsteps, ds, mu_c, rec_steps, cscale=1.0):
    """quasi-static point pushes: pusher front points start at S (N,2) and move along U (N,2) by ds per step.
    pose: one (x, y, th_deg) or an (N,3) array.  mu_c, cscale: scalars or (N,) arrays.
    Returns {step: (x, y, th_rad, v (N,3) last per-unit twist, last_contact_step, first_contact_step)}."""
    N = S.shape[0]
    P0 = np.asarray(pose, dtype=float)
    if P0.ndim == 1:
        P0 = np.tile(P0[None, :], (N, 1))
    px = P0[:, 0].copy()
    py = P0[:, 1].copy()
    th = np.radians(P0[:, 2])
    c2a = (np.broadcast_to(np.asarray(cscale, dtype=float), (N,)) * tm.cfric) ** 2
    mua = np.broadcast_to(np.asarray(mu_c, dtype=float), (N,)).copy()
    vlast = np.zeros((N, 3))
    lastc = np.full(N, -1, dtype=np.int64)
    firstc = np.full(N, -1, dtype=np.int64)
    rec = {}
    rs = set(int(k) for k in rec_steps)
    for k in range(1, nsteps + 1):
        s = k * ds
        fx = S[:, 0] + s * U[:, 0]
        fy = S[:, 1] + s * U[:, 1]
        for it in range(2):
            ct = np.cos(th)
            st = np.sin(th)
            dx = fx - px
            dy = fy - py
            qx = ct * dx + st * dy
            qy = -st * dx + ct * dy
            Q = np.stack([qx, qy], axis=1)
            d = tm.sdf_at(Q)
            pen = d < -0.05
            if not pen.any():
                break
            I = np.nonzero(pen)[0]
            no = tm.normal_at(Q[I])
            cI = ct[I]
            sI = st[I]
            nx = -(cI * no[:, 0] - sI * no[:, 1])
            ny = -(sI * no[:, 0] + cI * no[:, 1])
            ux = U[I, 0]
            uy = U[I, 1]
            un = ux * nx + uy * ny
            ok = un > 0.12
            rx = dx[I]
            ry = dy[I]
            c2 = c2a[I]
            mu_c = mua[I]
            A11 = 1.0 + ry * ry / c2
            A12 = -rx * ry / c2
            A22 = 1.0 + rx * rx / c2
            det = A11 * A22 - A12 * A12
            vx = (A22 * ux - A12 * uy) / det
            vy = (-A12 * ux + A11 * uy) / det
            fn = vx * nx + vy * ny
            ft = -vx * ny + vy * nx
            stick = (fn > 1e-9) & (np.abs(ft) <= mu_c * fn)
            sg = np.where(ft >= 0.0, 1.0, -1.0)
            ex = nx - mu_c * sg * ny
            ey = ny + mu_c * sg * nx
            Aex = A11 * ex + A12 * ey
            Aey = A12 * ex + A22 * ey
            den = Aex * nx + Aey * ny
            den = np.where(np.abs(den) < 1e-6, 1e-6, den)
            kk = un / den
            vx = np.where(stick, vx, kk * ex)
            vy = np.where(stick, vy, kk * ey)
            w = (rx * vy - ry * vx) / c2
            lam = np.where(ok, -d[I] / np.maximum(un, 0.12), 0.0)
            lam = np.minimum(lam, 6.0)
            px[I] += lam * vx
            py[I] += lam * vy
            th[I] += lam * w
            okI = I[ok]
            vlast[okI, 0] = vx[ok]
            vlast[okI, 1] = vy[ok]
            vlast[okI, 2] = w[ok]
            lastc[okI] = k
            nf = okI[firstc[okI] < 0]
            firstc[nf] = k
        if k in rs:
            rec[k] = (px.copy(), py.copy(), th.copy(), vlast.copy(), lastc.copy(), firstc.copy())
    return rec


def template_boxes(tm, row=3.0):
    """the footprint as boxes [cx, cy, hx, hy, ang_deg] (object frame), rows along its dominant edge direction."""
    bq, bn = contour_samples(tm, 1)
    a0 = 0.0
    if len(bn):
        ang = np.degrees(np.arctan2(bn[:, 1], bn[:, 0])) % 90.0
        hist, _ = np.histogram(ang, bins=90, range=(0.0, 90.0))
        hs = hist + np.roll(hist, 1) + np.roll(hist, -1)
        a0 = float(np.argmax(hs)) + 0.5
    q = tm.p @ rot2(-a0).T
    xs = q[:, 0]
    ys = q[:, 1]
    ymin = float(ys.min()) - 1.0
    ridx = np.floor((ys - ymin) / row).astype(int)
    boxes = []
    open_b = []
    for r in np.unique(ridx):
        x = np.sort(xs[ridx == r])
        if x.size == 0:
            continue
        br = np.nonzero(np.diff(x) > 3.0)[0]
        starts = np.concatenate([[0], br + 1])
        ends = np.concatenate([br, [x.size - 1]])
        y0 = ymin + r * row
        y1 = y0 + row
        new_open = []
        for s0, e0 in zip(starts, ends):
            x0 = float(x[s0]) - 1.0
            x1 = float(x[e0]) + 1.0
            merged = False
            for b in open_b:
                if b[4] == r - 1 and abs(b[0] - x0) < 2.1 and abs(b[1] - x1) < 2.1:
                    b[3] = y1
                    b[4] = r
                    new_open.append(b)
                    merged = True
                    break
            if not merged:
                b = [x0, x1, y0, y1, r]
                boxes.append(b)
                new_open.append(b)
        open_b = new_open
    out = []
    Rb = rot2(a0)
    for (x0, x1, y0, y1, r) in boxes:
        c = Rb @ np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0])
        out.append([float(c[0]), float(c[1]), float((x1 - x0) / 2.0), float((y1 - y0) / 2.0), float(a0)])
    return out, a0


def quat_to_yaw(q):
    w, x, y, z = [float(v) for v in q]
    return math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def wm_object(ctx, pose, mu, mass=0.3):
    return {"name": "w_obj", "pose": [float(pose[0]), float(pose[1]), float(pose[2])],
            "h": max(5.0, ctx.h - 0.7), "mass": float(mass), "mu": float(mu), "boxes": ctx.boxes}


def wm_estimate(ctx, pose, mu, mass=0.3):
    o = wm_object(ctx, pose, mu, mass)
    if ctx.wm_fixed:
        o["density_scale"] = float(ctx.wm_dscale)
    return {"objects": [o], "table_mu": float(mu), "fixed_dynamics": bool(ctx.wm_fixed)}


def density_retry(ctx, ex):
    """fixed dynamics: the harness compares the object's density with its own measure; scale ours to match once."""
    s = repr(ex)
    if not ctx.wm_fixed or "density:" not in s or ctx.wm_dscale_tries >= 2:
        return False
    try:
        part = s.split("density:")[1].split(")")[0]
        a, b = part.split("->")
        a = float(a.strip())
        b = float(b.strip().split()[0])
        if a > 0 and b > 0:
            ctx.wm_dscale *= a / b
            ctx.wm_dscale_tries += 1
            log("world model density scaled by %.4f to match the fixed dynamics" % (a / b))
            return True
    except Exception as ex2:
        log("density parse failed", repr(ex2))
    return False


def find_obj(bodies):
    """the loose object's entry among the world model's bodies (its name starts with w_obj)."""
    if not isinstance(bodies, dict):
        return None
    if "w_obj" in bodies:
        return bodies["w_obj"]
    for k in sorted(bodies):
        if str(k).startswith("w_obj"):
            return bodies[k]
    return None


def wm_disable_if_fatal(ctx, ex):
    s = repr(ex)
    if "needs a model" in s or "dynamics are fixed" in s or "does not build" in s:
        log("world model unusable here, analytic only from now:", s[:160])
        ctx.wm_ok = False


def wm_replay(ctx, t0, t1, pose0, mus):
    """replay the executed actions between robot times t0 and t1 in the world model, from the object at pose0,
    once per table/object friction in mus.  Returns [(mu, (x, y, yaw))]."""
    out = []
    if not ctx.wm_ok or ctx.boxes is None:
        return out
    try:
        acts = ctx.robot.wm_actions(since_s=float(t0), until_s=float(t1))
        A = acts["actions"] if isinstance(acts, dict) else acts
        A = [list(a) for a in A]
        if not A:
            return out
        for mu in mus:
            ctx.robot.wm_reset(estimate=wm_estimate(ctx, pose0, mu), at_s=float(t0))
            res = ctx.robot.wm_simulate([[["actions", A]]], horizon_s=len(A) * 0.04 + 2.0, settle_s=1.5)
            r = res[0]
            b = find_obj(r.get("bodies"))
            if b is None:
                continue
            out.append((float(mu), (float(b["pos"][0]), float(b["pos"][1]), quat_to_yaw(b["quat"])), r.get("ok")))
    except Exception as ex:
        log("wm replay failed", repr(ex))
        wm_disable_if_fatal(ctx, ex)
    return out


def fit_push_model(ctx):
    """choose the limit-surface scale and finger friction that best reproduce the pushes so far (analytic replays)."""
    pl = [p for p in ctx.pushlog if p["travel"] > 3.0]
    if not pl:
        return
    tm = ctx.tmpl
    # limit-surface scale, finger friction, and a contact offset delta (mm the pusher meets the object earlier than
    # the finger/outline model says: in the target small pushes moved objects 2-3x the prediction)
    grid = [(cs, mu, dl) for cs in (0.8, 1.0, 1.3, 1.7, 2.2, 3.0, 4.0) for mu in (0.2, 0.45, 0.8)
            for dl in (-1.5, 0.0, 1.5, 3.0)]
    G = len(grid)
    err = np.zeros(G)
    rho2 = tm.rho ** 2
    wsum = 0.0
    dls = np.array([g[2] for g in grid])
    for ip, p in enumerate(pl):
        wgt = 1.0 + 2.0 * ip / max(len(pl) - 1, 1)     # recent pushes count more (the end phase matters most)
        wsum += wgt
        U = np.tile(p["u"][None, :], (G, 1))
        S = np.tile(p["S"][None, :], (G, 1)) + dls[:, None] * U
        n = int(max(1, round(p["travel"])))
        rec = rollout(tm, p["pose0"], S, U, n, 1.0, np.array([g[1] for g in grid]), [n],
                      np.array([g[0] for g in grid]))
        px, py, th, vl, lastc, firstc = rec[n]
        recent = lastc >= n - 2
        vn = np.hypot(vl[:, 0], vl[:, 1])
        sl = np.where(recent, ctx.kappa * vn, 0.0)
        fx = px + sl * vl[:, 0]
        fy = py + sl * vl[:, 1]
        fth = th + sl * vl[:, 2]
        o = p["pose1"]
        dth = (math.radians(o[2]) - fth + math.pi) % (2 * math.pi) - math.pi
        e = (o[0] - fx) ** 2 + (o[1] - fy) ** 2 + rho2 * dth ** 2
        err += wgt * np.minimum(e, 2500.0)
    prior = np.array([0.3 * wsum * (math.log(g[0]) ** 2 + 0.5 * math.log(g[1] / 0.45) ** 2 + 0.15 * (g[2] / 1.5) ** 2)
                      for g in grid])
    tot = err + 10.0 * prior
    k = int(np.argmin(tot))
    ctx.cscale, ctx.mu_c, ctx.delta = grid[k]
    srt = np.argsort(tot)[:4]
    log("model fit over %d pushes: cscale %.2f mu_c %.2f delta %.1f (rms %.1f); next: %s" %
        (len(pl), ctx.cscale, ctx.mu_c, ctx.delta, math.sqrt(err[k] / wsum),
         ["%.1f/%.2f/%.1f:%.1f" % (grid[i][0], grid[i][1], grid[i][2], math.sqrt(err[i] / wsum)) for i in srt[1:]]))


# ----------------------------------------------------------------------------------------------- context
class Ctx:
    def __init__(self, robot):
        self.robot = robot
        self.tmpl = None
        self.h = 25.0
        self.mark_pose = None
        self.target = None
        self.pose = None
        self.sym = [0.0]
        self.active = None
        self.closed = {"left": False, "right": False}
        self.z_safe = 70.0
        self.blocked = []
        self.kappa = 0.6           # slide (mm) of the object released at 50 mm/s
        self.kobs = []
        self.mu_c = 0.4
        self.heavy = False
        self.npush = 0
        self.raised = False
        self.nshow = 0
        self.bq = None
        self.bn = None
        self.hist = []
        self.wm_ok = False
        self.cscale = 1.0
        self.delta = 0.0
        self.boxes = None
        self.need_better_view = False
        self.wm_mu = 0.25
        self.wm_log = []
        self.pushlog = []
        self.wm_err = {}
        self.kL = 0.025
        self.wm_trace_logged = False
        self.wm_fixed = False
        self.recoveries = 0
        self.wm_dscale = 1.0
        self.wm_dscale_tries = 0
        self.err_an = []
        self.err_wm = []

    def use_wm(self):
        if not self.wm_ok:
            return False
        if len(self.err_wm) < 2:
            return True
        a = float(np.mean(self.err_an[-4:]))
        w = float(np.mean(self.err_wm[-4:]))
        return w <= 1.3 * a + 1.0

    def time_left(self):
        return 100.0 - float(self.robot.time_s())

    def is_blocked(self, arm, cfg, xy):
        for (ar, cf, x, y) in self.blocked:
            if ar == arm and cf == cfg and math.hypot(x - xy[0], y - xy[1]) < 25.0:
                return True
        return False

    def block(self, arm, cfg, xy):
        self.blocked.append((arm, cfg, float(xy[0]), float(xy[1])))


def show(ctx, label, img):
    if ctx.nshow >= 12:
        return
    try:
        ctx.robot.show(label, img)
        ctx.nshow += 1
    except Exception as ex:
        log("show failed", repr(ex))


def overlay(ctx, cams, label, extra=None):
    try:
        head = None
        for c in cams:
            if c.name == "head":
                head = c
        if head is None or ctx.tmpl is None:
            return
        img = head.rgb.copy()
        items = [(ctx.target, (0, 255, 0), 0.0), (ctx.pose, (255, 0, 255), ctx.h)]
        if extra is not None:
            items.append((extra, (0, 255, 255), ctx.h))
        for pose, col, z in items:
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


# ----------------------------------------------------------------------------------------------- motion helpers
def mv(ctx, arm, xyz, a, c, contact=False):
    r = ctx.robot.move(arm, [float(v) for v in xyz], [float(v) for v in a], [float(v) for v in c],
                       stop_on_contact=bool(contact))
    if not isinstance(r, dict):
        r = {"done": False, "moved": True, "why": "", "curved": False}
    return r


def cur_state(ctx, arm):
    st = ctx.robot.state(arm)
    return np.asarray(st["tcp_mm"], dtype=float), np.asarray(st["approach_dir"], dtype=float), \
        np.asarray(st["closing_dir"], dtype=float)


def lift(ctx, arm, z=None):
    tcp, a, c = cur_state(ctx, arm)
    zt = ctx.z_safe if z is None else z
    if tcp[2] >= zt - 3.0:
        return
    if ctx.pose is not None and ctx.tmpl is not None:
        # if any part of the fingers is right at the object, step back horizontally first
        sd = float(ctx.tmpl.sdf_world(ctx.pose, tcp[None, :2])[0])
        if sd < 25.0 and tcp[2] < ctx.h + 20.0:
            d = unit([tcp[0] - ctx.pose[0], tcp[1] - ctx.pose[1]])
            ah = unit([a[0], a[1]])
            if np.linalg.norm(ah) > 0.5:
                d = -ah
            mv(ctx, arm, [tcp[0] + 4.0 * d[0], tcp[1] + 4.0 * d[1], tcp[2]], a, c)
            tcp, a, c = cur_state(ctx, arm)
    mv(ctx, arm, [tcp[0], tcp[1], zt], a, c)


def safe_home(ctx, arm):
    """home without sweeping over the table: a home() from a far, low pose turns the joints directly and its path
    can swing the arm over the object and into the head camera's stand (seen in practice).  Lift to a height the
    arm can reach, move the tool along a straight line to just in front of its start pose, then home()."""
    tcp, a, c = cur_state(ctx, arm)
    if float(np.linalg.norm(tcp - HOME[arm])) < 30.0 and a[1] > 0.95:
        return
    # 1. up, to the highest of a few heights the arm accepts
    if tcp[2] < 110.0:
        lift(ctx, arm)
        tcp, a, c = cur_state(ctx, arm)
        for z in (140.0, 110.0, tcp[2] + 30.0):
            if z <= tcp[2] + 1.0:
                continue
            r = mv(ctx, arm, [tcp[0], tcp[1], z], a, c)
            if r.get("moved", False):
                break
    tcp, a, c = cur_state(ctx, arm)
    pre = np.array([HOME[arm][0], -270.0, max(140.0, float(tcp[2]))])
    # 2. straight to just in front of the start pose: same orientation, else turned to point down first
    r = mv(ctx, arm, pre, a, c)
    if not r.get("moved", False) or float(np.linalg.norm(cur_state(ctx, arm)[0] - pre)) > 15.0:
        tcp, a, c = cur_state(ctx, arm)
        ch = unit([c[0], c[1], 0.0]) if math.hypot(c[0], c[1]) > 0.2 else np.array([1.0, 0.0, 0.0])
        r1 = mv(ctx, arm, tcp, [0.0, 0.0, -1.0], ch)
        if r1.get("moved", False):
            mv(ctx, arm, pre, [0.0, 0.0, -1.0], ch)
    r = ctx.robot.home(arm)
    if isinstance(r, dict) and not r.get("moved", True):
        tcp, a, c = cur_state(ctx, arm)
        mv(ctx, arm, [tcp[0], tcp[1], max(tcp[2], 200.0)], a, c)
        ctx.robot.home(arm)


def park(ctx, arm):
    lift(ctx, arm)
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


# ----------------------------------------------------------------------------------------------- planning
def reach_penalty(ctx, fx, fy, tgt):
    """seconds added to the cost-to-go when the object must still come towards the robot but its far side is out
    of the arms' reach (a pull there is impossible; only slow zig-zags remain)."""
    fx = np.asarray(fx, dtype=float)
    fy = np.asarray(fy, dtype=float)
    # how much of a pull is needed (smooth: full weight at 15 mm)
    wneed = np.clip((fy - tgt[1]) / 15.0, 0.0, 1.0)
    far = fy + 0.8 * ctx.tmpl.rmax + 14.0
    # the final pull happens at the target: is the object's far side (at its current y) reachable there?
    d = np.minimum(np.hypot(tgt[0] - BASE["left"][0], far - BASE["left"][1]),
                   np.hypot(tgt[0] - BASE["right"][0], far - BASE["right"][1]))
    return 0.15 * np.clip(d - 470.0, 0.0, 60.0) * wneed


def plan_push(ctx, topk=1, pose=None, states=None, active="ctx", closed=None, tl=None, wxy=1.0):
    tm = ctx.tmpl
    if pose is None:
        pose = ctx.pose
        tgt = ctx.target
    else:
        tgt = effective_target_for(ctx, pose)
    if active == "ctx":
        active = ctx.active
    if closed is None:
        closed = ctx.closed
    ex0 = tgt[0] - pose[0]
    ey0 = tgt[1] - pose[1]
    et0 = math.radians(wrap_deg(tgt[2] - pose[2]))
    rho2 = tm.rho ** 2
    J0 = ex0 * ex0 + ey0 * ey0 + rho2 * et0 * et0
    R = rot2(pose[2])
    tvec = np.array([pose[0], pose[1]])
    bq, bn = ctx.bq, ctx.bn
    Cw = bq @ R.T + tvec
    Nw = bn @ R.T
    phis = np.radians(np.array([-35.0, -18.0, 0.0, 18.0, 35.0]))
    S_list = []
    U_list = []
    meta = []
    gap = 10.0
    for k, ph in enumerate(phis):
        c, s = math.cos(ph), math.sin(ph)
        U = -np.stack([c * Nw[:, 0] - s * Nw[:, 1], s * Nw[:, 0] + c * Nw[:, 1]], axis=1)
        S = Cw - gap * U
        S_list.append(S)
        U_list.append(U)
        meta.extend([(i, k) for i in range(len(Cw))])
    S = np.concatenate(S_list, axis=0)
    U = np.concatenate(U_list, axis=0)
    # pusher footprints clear of the object at the start (for every config)
    ok_cfg = {}
    for cfg in CFGS:
        ef = front_extent(cfg, ctx.h)
        fp = pusher_footprint(cfg, ef)
        T = S - ef * U          # TCP xy
        tau = np.stack([-U[:, 1], U[:, 0]], axis=1)
        pts = T[:, None, :] + fp[None, :, 0:1] * U[:, None, :] + fp[None, :, 1:2] * tau[:, None, :]
        sd = tm.sdf_world(pose, pts.reshape(-1, 2)).reshape(T.shape[0], -1)
        ok_cfg[cfg] = sd.min(axis=1) > 5.0
    anyok = ok_cfg["t70"] | ok_cfg["down"]
    if not anyok.any():
        return []
    idx = np.nonzero(anyok)[0]
    S = S[idx]
    U = U[idx]
    ds = 1.0
    after = np.array([1.5, 3.0, 5.0, 8.0, 12.0, 17.0, 23.0, 30.0, 40.0, 52.0, 66.0, 82.0, 100.0, 120.0])
    nmax = int(gap + after[-1])
    steps = sorted(set(int(round(gap + a)) for a in after))
    # the learnt contact offset: the pusher meets the object delta mm earlier than modelled
    rec = rollout(tm, pose, S + ctx.delta * U, U, nmax, ds, ctx.mu_c, steps, ctx.cscale)
    if tl is None:
        tl = ctx.time_left()
    Nc = S.shape[0]
    th0 = math.radians(pose[2])
    # per k: predicted outcome (with the slide after release)
    outk = {}
    for k in steps:
        px, py, th, vl, lastc, firstc = rec[k]
        touched = firstc > 0
        recent = lastc >= k - 2
        vn = np.hypot(vl[:, 0], vl[:, 1])
        travel = np.where(touched, k - firstc, 0) * ds
        # short pushes on a slippery object end in 1 mm steps: released slowly, it slides about a third as far
        fine = (travel <= 10.0) & (ctx.kappa > 0.5) & touched
        # very short pushes on a very slippery object: 0.5 mm steps (released at ~15 mm/s: a tenth of the slide)
        ultra = fine & (travel <= 6.0) & (ctx.kappa > 1.2)
        sl = np.where(recent, ctx.kappa * vn, 0.0) * np.where(ultra, 0.1, np.where(fine, 0.35, 1.0))
        fx = px + sl * vl[:, 0]
        fy = py + sl * vl[:, 1]
        fth = th + sl * vl[:, 2]
        dxy = np.hypot(fx - pose[0], fy - pose[1])
        dthd = np.abs(np.degrees(fth - th0))
        e1xy = np.hypot(tgt[0] - fx, tgt[1] - fy)
        e1th = np.abs(np.degrees((math.radians(tgt[2]) - fth + math.pi) % (2 * math.pi) - math.pi))
        # predicted error: a floor (perception and execution noise seen in the end phase) plus a part that grows
        # with the push
        sig_xy = 0.8 + 0.08 * travel + 0.3 * sl
        sig_th = 0.6 + 0.15 * dthd
        outk[k] = (touched, fx, fy, fth, px, py, th, vl, firstc, lastc, travel, dxy, dthd, e1xy, e1th, sig_xy,
                   sig_th, fine, reach_penalty(ctx, fx, fy, tgt), ultra)
    entries = []
    rate_xy = 5.0
    rate_th = 1.0
    for arm in ARMS:
        if states is not None and arm in states:
            st = states[arm]
        else:
            try:
                st = cur_state(ctx, arm)
            except Exception:
                st = None
        for cfg in CFGS:
            ef = front_extent(cfg, ctx.h)
            al = math.radians(TILT[cfg])
            ca, sa = (0.0, 1.0) if TILT[cfg] >= 89.9 else (math.cos(al), math.sin(al))
            A3 = np.stack([ca * U[:, 0], ca * U[:, 1], np.full(Nc, -sa)], axis=1)
            T0 = S - ef * U
            P0 = np.column_stack([T0, np.full(Nc, PUSH_Z[cfg])])
            Pa = np.column_stack([T0, np.full(Nc, ctx.z_safe)])
            r0 = ok_cfg[cfg][idx] & reach_mask(arm, P0, A3) & reach_mask(arm, Pa, A3)
            for (ar, cf, bx, by) in ctx.blocked:
                if ar == arm and cf == cfg:
                    r0 &= np.hypot(T0[:, 0] - bx, T0[:, 1] - by) >= 25.0
            if not r0.any():
                continue
            # time to get there and down
            if active == arm and st is not None:
                tcp, ac, cc = st
                tt = np.zeros(Nc)
                if tcp[2] < ctx.z_safe - 3.0:
                    tt += 0.12 + (ctx.z_safe - tcp[2]) / 250.0
                yaw_new = np.degrees(np.arctan2(U[:, 1], U[:, 0]))
                ach = np.array([ac[0], ac[1]])
                if np.linalg.norm(ach) > 0.2:
                    yaw_cur = math.degrees(math.atan2(ach[1], ach[0]))
                else:
                    cch = np.array([cc[0], cc[1]])
                    yaw_cur = math.degrees(math.atan2(cch[1], cch[0]))
                dyaw = np.abs((yaw_new - yaw_cur + 180.0) % 360.0 - 180.0)
                if cfg == "down" or np.linalg.norm(ach) <= 0.2:
                    dyaw = np.minimum(dyaw, 180.0 - dyaw)
                tilt_cur = math.degrees(math.asin(max(-1.0, min(1.0, -float(unit(ac)[2])))))
                dtilt = abs(tilt_cur - TILT[cfg])
                tt += 0.12 + np.maximum(np.hypot(T0[:, 0] - tcp[0], T0[:, 1] - tcp[1]) / 250.0,
                                        np.maximum(dyaw, dtilt) / 90.0)
                # a big turn of the wrist is often refused near the table: re-home and come again
                tt += np.where(dyaw > 100.0, 2.5, 0.0)
            else:
                tt = np.full(Nc, 0.25)
                if active is not None:
                    tt += 2.0
                if not closed[arm]:
                    tt += 0.92
                tt += np.maximum(np.hypot(T0[:, 0] - HOME[arm][0], T0[:, 1] - HOME[arm][1]) / 250.0, 1.2)
            tt += 0.12 + (ctx.z_safe - PUSH_Z[cfg]) / 250.0 + 0.62
            if cfg == "down":
                tt += 0.3
            for k in steps:
                o = outk[k]
                touched = o[0]
                T1 = T0 + (k * ds) * U
                P1 = np.column_stack([T1, np.full(Nc, PUSH_Z[cfg])])
                m = touched & r0
                if not m.any():
                    continue
                m &= reach_mask(arm, P1, A3)
                stepf = 3.0 / 0.12 if ctx.heavy else V_STOP
                t = tt + k * ds / stepf
                fc = np.maximum(o[8] * ds - 3.0, 0.0)
                t = np.where(o[17], tt + fc / V_STOP + 0.12 + (k * ds - fc) * np.where(o[19], 0.24, 0.12), t)
                m &= t < tl - 8.0
                if not m.any():
                    continue
                rate_xy = max(rate_xy, float(np.max(o[11][m] / t[m])))
                rate_th = max(rate_th, float(np.max(o[12][m] / t[m])))
                entries.append((arm, cfg, k, m, t, T0, T1))
    if not entries:
        return []
    # future progress is slower than the best single push (re-approach, model error): half the best rates
    a_xy = 2.0 / rate_xy * wxy
    a_th = 2.0 / rate_th
    e0xy = math.hypot(ex0, ey0)
    e0th = abs(math.degrees(et0))
    C0 = float(cost_to_go(ctx, e0xy, e0th, a_xy, a_th)) + float(reach_penalty(ctx, [pose[0]], [pose[1]], tgt)[0])
    vals = []
    refs = []
    for ei, (arm, cfg, k, m, t, T0, T1) in enumerate(entries):
        o = outk[k]
        e1xy, e1th, sxy, sth = o[13], o[14], o[15], o[16]
        # expected error after the push: predicted error and its uncertainty in quadrature (added linearly, the
        # planner starved mid-way rotations and gave up; the end phase is bounded by the stop rules in main)
        C1 = cost_to_go(ctx, np.hypot(e1xy, sxy), np.hypot(e1th, sth), a_xy, a_th) + o[18]
        # progress rate: seconds of remaining work removed per second of robot time
        val = (C0 - C1) / t
        val = np.where(m, val, -1e18)
        ii = np.nonzero(m)[0]
        vals.append(val[ii])
        refs.append(np.stack([np.full(ii.size, ei), ii], axis=1))
    vals = np.concatenate(vals)
    refs = np.concatenate(refs, axis=0)
    order = np.argsort(-vals)
    chosen = []
    for oi in order[:4000]:
        ei, ii = int(refs[oi, 0]), int(refs[oi, 1])
        arm, cfg, k, m, t, T0, T1 = entries[ei]
        dup = 0
        for c in chosen:
            if c["arm"] == arm and np.linalg.norm(c["T0"] - T0[ii]) < 12.0 and float(np.dot(c["u"], U[ii])) > 0.98:
                dup += 1
                if abs(c["s"] - k * ds) < 12.0 or dup >= 3:
                    dup = 99
                    break
        if dup >= 99:
            continue
        o = outk[k]
        touched, fx, fy, fth, px, py, th, vl, firstc, lastc = o[:10]
        a3, c3 = orient(cfg, U[ii])
        chosen.append({"val": float(vals[oi]), "arm": arm, "cfg": cfg, "u": U[ii].copy(), "T0": T0[ii].copy(),
                       "T1": T1[ii].copy(), "s": k * ds, "s_contact": float(firstc[ii] * ds), "a": a3, "c": c3,
                       "time": float(t[ii]),
                       "pred_qs": (float(px[ii]), float(py[ii]), math.degrees(float(th[ii]))),
                       "pred": (float(fx[ii]), float(fy[ii]), math.degrees(float(fth[ii]))),
                       "v": vl[ii].copy(), "C0": C0, "a_xy": a_xy, "a_th": a_th,
                       "sig": (float(o[15][ii]), float(o[16][ii])), "fine": bool(o[17][ii]),
                       "step": 0.5 if bool(o[19][ii]) else 1.0,
                       "ci": int(idx[ii]), "recent": bool(lastc[ii] >= k - 2)})
        if len(chosen) >= topk:
            break
    return chosen


def cost_to_go(ctx, exy, eth, a_xy, a_th):
    """estimated robot time still needed from a pose error (mm, deg): travel at the best rates seen, plus the
    precision part (time of a corrective push, in proportion to the coverage the error loses)."""
    loss = ctx.kL * (np.asarray(exy) + ctx.tmpl.cfric * np.radians(np.asarray(eth)))
    # precision part: about one corrective push (2 s) per factor 3 of coverage loss above ~1 mm of error
    prec = 2.0 * np.maximum(0.0, np.log(np.maximum(loss, 1e-6) / 0.025)) / math.log(3.0)
    return a_xy * np.asarray(exy) + a_th * np.asarray(eth) + prec


def wm_commands(ctx, p):
    """the command sequence execute_push would give for plan p (without its fallbacks)."""
    arm = p["arm"]
    cfg = p["cfg"]
    a = [float(v) for v in p["a"]]
    c = [float(v) for v in p["c"]]
    u = np.asarray(p["u"], dtype=float)
    zs = float(ctx.z_safe)
    zp = PUSH_Z[cfg]
    T0 = np.asarray(p["T0"], dtype=float)
    T1 = np.asarray(p["T1"], dtype=float)
    cmds = []
    if ctx.active is not None and ctx.active != arm:
        tcp, ac, cc = cur_state(ctx, ctx.active)
        if tcp[2] < 147.0:
            cmds.append(["move", ctx.active, [float(tcp[0]), float(tcp[1]), max(zs, float(tcp[2]))],
                         list(map(float, ac)), list(map(float, cc)), False])
            cmds.append(["move", ctx.active, [float(tcp[0]), float(tcp[1]), 150.0], list(map(float, ac)),
                         list(map(float, cc)), False])
        cmds.append(["home", ctx.active])
    fresh = ctx.active != arm
    if not ctx.closed[arm]:
        cmds.append(["set_gripper", arm, 0.0])
    if fresh:
        cmds.append(["move", arm, [float(T0[0]), float(T0[1]), max(zs, 140.0)], a, c, False])
    else:
        tcp, ac, cc = cur_state(ctx, arm)
        if tcp[2] < zs - 3.0:
            cmds.append(["move", arm, [float(tcp[0]), float(tcp[1]), zs], list(map(float, ac)),
                         list(map(float, cc)), False])
    cmds.append(["move", arm, [float(T0[0]), float(T0[1]), zs], a, c, False])
    i_down = len(cmds)
    cmds.append(["move", arm, [float(T0[0]), float(T0[1]), zp], a, c, False])
    if p.get("fine", False):
        s1 = max(0.0, float(p["s_contact"]) - 3.0)
        if s1 > 1.0:
            q = T0 + u * s1
            cmds.append(["move", arm, [float(q[0]), float(q[1]), zp], a, c, True])
        stp = float(p.get("step", 1.0))
        n = int(math.ceil(max(float(p["s"]) - s1, 0.0) / stp))
        for i in range(1, n + 1):
            q = T0 + u * min(float(p["s"]), s1 + stp * i)
            cmds.append(["move", arm, [float(q[0]), float(q[1]), zp], a, c, False])
    elif ctx.heavy:
        n = int(math.ceil(float(p["s"]) / 3.0))
        for i in range(1, n + 1):
            q = T0 + u * min(float(p["s"]), 3.0 * i)
            cmds.append(["move", arm, [float(q[0]), float(q[1]), zp], a, c, False])
    else:
        cmds.append(["move", arm, [float(T1[0]), float(T1[1]), zp], a, c, True])
    back = T1 - 4.0 * u
    cmds.append(["move", arm, [float(back[0]), float(back[1]), zp], a, c, False])
    cmds.append(["move", arm, [float(back[0]), float(back[1]), zs], a, c, False])
    return cmds, i_down


def wm_refine(ctx, cands, retry=True):
    """simulate the candidates' full command sequences in the world model from the current state; return the
    candidates with their world-model outcome and value (None if the world model cannot be used)."""
    if not ctx.wm_ok or ctx.boxes is None or not cands:
        return None
    try:
        return wm_refine_once(ctx, cands)
    except Exception as ex:
        if retry and density_retry(ctx, ex):
            return wm_refine(ctx, cands, retry=False)
        log("wm refine failed", repr(ex))
        wm_disable_if_fatal(ctx, ex)
        return None


def wm_refine_once(ctx, cands):
    try:
        st = ctx.robot.wm_stats()
        b = st.get("budget", {}) if isinstance(st, dict) else {}
        used_wall = float(st.get("wall_s", 0.0)) if isinstance(st, dict) else 0.0
        used_sim = float(st.get("sim_s", 0.0)) if isinstance(st, dict) else 0.0
        if used_wall > 0.8 * float(b.get("wall_s", 600.0)) or used_sim > 0.85 * float(b.get("sim_s", 3000.0)):
            log("world model budget nearly spent: wall %.0f sim %.0f" % (used_wall, used_sim))
            return None
        mass = 0.3 if not ctx.heavy else 1.5
        s0 = ctx.robot.wm_reset(estimate=wm_estimate(ctx, ctx.pose, ctx.wm_mu, mass))
        if isinstance(s0, dict) and not s0.get("physical", True):
            log("world model start state not physical")
            return None
        b0 = find_obj(s0.get("bodies") if isinstance(s0, dict) else None)
        if b0 is None or math.hypot(float(b0["pos"][0]) - ctx.pose[0], float(b0["pos"][1]) - ctx.pose[1]) > 6.0:
            log("world model does not hold the estimated object where it should be (%s): analytic only" %
                (None if b0 is None else np.round(b0["pos"], 1).tolist()))
            ctx.wm_ok = False
            return None
        cl = []
        idown = []
        hz = 0.0
        for p in cands:
            cm, i_d = wm_commands(ctx, p)
            cl.append(cm)
            idown.append(i_d)
            hz = max(hz, p["time"] + 4.0)
        res = ctx.robot.wm_simulate(cl, horizon_s=min(hz, max(5.0, ctx.time_left() - 1.0)), settle_s=1.0,
                                    record="each")
    finally:
        pass
    tgt = ctx.target
    out = []
    if not ctx.wm_trace_logged and res:
        ctx.wm_trace_logged = True
        try:
            tr = res[0].get("trace")
            log("wm trace format: %d entries for %d commands; first: %s" %
                (len(tr) if tr else 0, len(cl[0]), str(tr[0])[:300] if tr else None))
        except Exception as ex:
            log("trace log failed", repr(ex))
    for p, r, i_d in zip(cands, res, idown):
        try:
            if not r.get("ok", False) or int(r.get("refused", 0)) > 0:
                p["wm"] = None
                p["wm_why"] = "refused" if r.get("ok", False) else "not ok"
                continue
            tr = r.get("trace") or []
            disturbed = 0.0
            if len(tr) > i_d:
                bo = tr[i_d]
                bo = bo.get("bodies", bo) if isinstance(bo, dict) else bo
                q = find_obj(bo)
                if q is not None:
                    q = q.get("pos", q) if isinstance(q, dict) else q
                    disturbed = math.hypot(float(q[0]) - ctx.pose[0], float(q[1]) - ctx.pose[1])
            b = find_obj(r.get("bodies"))
            if b is None:
                p["wm"] = None
                continue
            pw = (float(b["pos"][0]), float(b["pos"][1]), ctx.pose[2] + wrap_deg(quat_to_yaw(b["quat"]) - ctx.pose[2]))
            gr = r.get("gripped") or {}
            gr = {k: v for k, v in gr.items() if str(k).startswith("w_obj")} if isinstance(gr, dict) else {}
            e1xy = math.hypot(tgt[0] - pw[0], tgt[1] - pw[1])
            e1th = abs(wrap_deg(tgt[2] - pw[2]))
            sxy, sth = p["sig"]
            C1 = float(cost_to_go(ctx, math.hypot(e1xy, 0.8 * sxy), math.hypot(e1th, 0.8 * sth), p["a_xy"],
                                  p["a_th"])) + float(reach_penalty(ctx, [pw[0]], [pw[1]], tgt)[0])
            v = (p["C0"] - C1) / max(p["time"], 0.5)
            if disturbed > 1.5 or gr or abs(float(b["pos"][2])) > 4.5:
                v -= 100.0
            p["wm"] = pw
            p["wm_val"] = v
            p["wm_dist"] = disturbed
            out.append(p)
        except Exception as ex:
            log("wm result parse failed", repr(ex))
            p["wm"] = None
    return out


# ----------------------------------------------------------------------------------------------- execution
def moved_to(ctx, arm, r, target, tol):
    tcp, _, _ = cur_state(ctx, arm)
    return bool(r.get("moved", False)) and float(np.linalg.norm(tcp - np.asarray(target, dtype=float))) <= tol


def go_above(ctx, arm, xy, a, c, fresh):
    """bring the gripper to (xy, z_safe) in orientation (a, c); False if every way is refused."""
    zs = ctx.z_safe
    tgt = np.array([xy[0], xy[1], zs])
    hi = max(zs, 140.0)
    if fresh:
        r = mv(ctx, arm, [xy[0], xy[1], hi], a, c)
        if r.get("moved", False):
            r = mv(ctx, arm, tgt, a, c)
            if moved_to(ctx, arm, r, tgt, 6.0):
                return True
    else:
        r = mv(ctx, arm, tgt, a, c)
        if moved_to(ctx, arm, r, tgt, 6.0):
            return True
    log("approach: direct way refused (%s), going home first" % r.get("why", ""))
    # never turn the wrist a lot near the object: up, back to the start pose safely, then come again from there
    safe_home(ctx, arm)
    r = mv(ctx, arm, [xy[0], xy[1], hi], a, c)
    if r.get("moved", False):
        r = mv(ctx, arm, tgt, a, c)
        if moved_to(ctx, arm, r, tgt, 6.0):
            return True
    log("approach failed:", r.get("why", ""))
    tcp, a0, c0 = cur_state(ctx, arm)
    if tcp[2] < 120.0:
        mv(ctx, arm, [tcp[0], tcp[1], 150.0], a0, c0)
    return False


def descent_clear(ctx, T0, u, cfg):
    """a fresh look: is the object's top seen anywhere under the descending fingers?"""
    try:
        cams = make_cams(ctx.robot.look())
        ef = front_extent(cfg, ctx.h)
        fp = pusher_footprint(cfg, ef)
        tau = np.array([-u[1], u[0]])
        pts = T0[None, :] + fp[:, 0:1] * u[None, :] + fp[:, 1:2] * tau[None, :]
        roi = roi_box(pts[:, 0].min() - 12, pts[:, 0].max() + 12, pts[:, 1].min() - 12, pts[:, 1].max() + 12)
        E = object_evidence(cams, ctx.h, roi, gripper_boxes(ctx.robot))
        Em = ndimage.maximum_filter(E, size=3)
        fi, fj = world_to_grid(pts[:, 0], pts[:, 1])
        ev = ndimage.map_coordinates(Em, [fj, fi], order=0, mode="constant", cval=0.0)
        nb = int(np.sum(ev > 0.3))
        if nb > 0:
            log("descent check: object top seen under the fingers at %d of %d points" % (nb, len(ev)))
            return False
    except Exception as ex:
        log("descent check failed", repr(ex))
    return True


def push_steps(ctx, arm, tcp, u, end, a, c, zp, stepl):
    rem = float(np.dot(end[:2] - tcp[:2], u))
    n = int(math.ceil(max(rem, 0.0) / stepl))
    for i in range(1, n + 1):
        if ctx.time_left() < finish_reserve(ctx) + 1.0:
            log("steps: out of time")
            break
        nxt = tcp + np.array([u[0], u[1], 0.0]) * min(rem, stepl * i)
        nxt[2] = zp
        rr = mv(ctx, arm, nxt, a, c)
        if not rr.get("moved", False) or "short" in str(rr.get("why", "")):
            log("step held up", rr.get("why"))
            return False
    return True


def execute_push(ctx, p):
    robot = ctx.robot
    arm = p["arm"]
    cfg = p["cfg"]
    t_start = float(robot.time_s())
    if ctx.active is not None and ctx.active != arm:
        park(ctx, ctx.active)
    fresh = ctx.active != arm
    ctx.active = arm
    if not ctx.closed[arm]:
        robot.set_gripper(arm, 0.0)
        ctx.closed[arm] = True
    a, c = p["a"], p["c"]
    u = np.asarray(p["u"], dtype=float)
    zs = ctx.z_safe
    zp = PUSH_Z[cfg]
    T0 = np.asarray(p["T0"], dtype=float)
    lift(ctx, arm)
    above = np.array([T0[0], T0[1], zs])
    if not go_above(ctx, arm, T0, a, c, fresh):
        ctx.block(arm, cfg, T0)
        return None
    if not descent_clear(ctx, T0, u, cfg):
        ctx.block(arm, cfg, T0)
        return None
    pre = np.array([T0[0], T0[1], zp])
    r = mv(ctx, arm, pre, a, c)
    tcp, _, _ = cur_state(ctx, arm)
    if not r.get("moved", False) or np.linalg.norm(tcp - pre) > 6.0:
        log("cannot descend", r.get("why"), np.round(tcp, 1))
        mv(ctx, arm, above, a, c)
        ctx.block(arm, cfg, T0)
        return None
    s_total = float(p["s"])
    s_con = float(p["s_contact"])
    fine = bool(p.get("fine", False))
    end = pre + np.array([u[0], u[1], 0.0]) * s_total
    contact_stop = None
    if fine:
        # stop-mode travel up to ~3 mm before the expected contact, then 1 mm steps (slow release: little slide)
        s1 = max(0.0, s_con - 3.0)
        if s1 > 1.0:
            r = mv(ctx, arm, pre + np.array([u[0], u[1], 0.0]) * s1, a, c, contact=True)
            if "contact" in str(r.get("why", "")):
                contact_stop = cur_state(ctx, arm)[0]
        tcp, _, _ = cur_state(ctx, arm)
        push_steps(ctx, arm, tcp, u, end, a, c, zp, float(p.get("step", 1.0)))
    elif ctx.heavy:
        push_steps(ctx, arm, pre, u, end, a, c, zp, 3.0)
    else:
        r = mv(ctx, arm, end, a, c, contact=True)
        if not r.get("moved", False):
            log("push refused", r.get("why"))
            mv(ctx, arm, above, a, c)
            ctx.block(arm, cfg, T0)
            return None
        last = cur_state(ctx, arm)[0]
        tries = 0
        while "contact" in str(r.get("why", "")) and tries < 4:
            tcp, _, _ = cur_state(ctx, arm)
            if contact_stop is None:
                contact_stop = tcp.copy()
            rem = float(np.dot(end[:2] - tcp[:2], u))
            if rem < 1.0:
                break
            tries += 1
            if tries >= 2 and float(np.dot(tcp[:2] - last[:2], u)) < 3.0:
                ctx.heavy = True
                log("heavy: pushing on in 3 mm steps")
                push_steps(ctx, arm, tcp, u, end, a, c, zp, 3.0)
                break
            last = tcp.copy()
            r = mv(ctx, arm, end, a, c, contact=True)
    end_tcp, _, _ = cur_state(ctx, arm)
    back = end_tcp - np.array([u[0], u[1], 0.0]) * 4.0
    mv(ctx, arm, back, a, c)
    mv(ctx, arm, [back[0], back[1], zs], a, c)
    t_end = float(robot.time_s())
    log("push %s %s s=%.1f (contact at %.1f) fine=%s contact_stop=%s end=%s" %
        (arm, cfg, s_total, s_con, fine, contact_stop is not None, np.round(end_tcp, 1).tolist()))
    return {"end_tcp": end_tcp, "contact_stop": contact_stop, "pre": pre, "t0": t_start, "t1": t_end, "u": u,
            "ef": front_extent(cfg, ctx.h)}


# ----------------------------------------------------------------------------------------------- observation
def fit_object(ctx, cams, pred, wide=False):
    tm = ctx.tmpl
    half = 220.0 if wide else 60.0
    ext = tm.rmax + half + 12.0
    roi = roi_box(pred[0] - ext, pred[0] + ext, pred[1] - ext, pred[1] + ext)
    boxes = gripper_boxes(ctx.robot)
    E = object_evidence(cams, ctx.h, roi, boxes)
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
        tcp, a, c = cur_state(ctx, ctx.active)
        mv(ctx, ctx.active, [tcp[0], tcp[1], max(tcp[2], 230.0)], a, c)
        pose, q, cams = look_fit(ctx, pred)
        if poor(q):
            park(ctx, ctx.active)
            pose, q, cams = look_fit(ctx, pred)
    first = pose
    if check_rest and pose is not None:
        for _ in range(8):
            ctx.robot.wait(0.25)
            p2, q2, cams2 = look_fit(ctx, pose)
            if p2 is None:
                break
            moved = math.hypot(p2[0] - pose[0], p2[1] - pose[1]) > 0.7 or abs(wrap_deg(p2[2] - pose[2])) > 0.4
            pose, q, cams = p2, q2, cams2
            if not moved:
                break
    return pose, q, cams, first


def gap_along(tm, pose, F, u):
    """distance from the point F along u to the object's boundary (min over a 12 mm wide band)."""
    qt = Template.to_obj(np.asarray(F, dtype=float)[None, :2], pose)[0]
    uo = rot2(pose[2]).T @ np.asarray(u, dtype=float)
    to = np.array([-uo[1], uo[0]])
    ks = np.arange(-6.0, 6.01, 3.0)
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
    u = np.asarray(info["u"], dtype=float)
    ef = float(info["ef"])
    pre = np.asarray(info["pre"], dtype=float)
    end_tcp = np.asarray(info["end_tcp"], dtype=float)
    travel = float(np.dot(end_tcp[:2] - pre[:2], u))
    v = np.asarray(p["v"], dtype=float)
    vn = float(math.hypot(v[0], v[1]))
    g = gap_along(ctx.tmpl, new, end_tcp[:2] + ef * u, u)
    if g is not None and p.get("recent", False) and vn > 0.3 and travel > 3.0:
        # a gap of ~2 mm is geometry (finger / outline), not slide
        ctx.kobs.append(float(np.clip(max(g - 2.0, 0.0) / max(vn * vn, 0.25), 0.0, 40.0)))
        med = float(np.median(np.array(ctx.kobs)))
        if len(ctx.kobs) < 2:
            med = 0.5 * 0.6 + 0.5 * med
        ctx.kappa = float(np.clip(med, 0.2, 40.0))
    rho2 = ctx.tmpl.rho ** 2
    e_an = math.sqrt((new[0] - p["pred"][0]) ** 2 + (new[1] - p["pred"][1]) ** 2 +
                     rho2 * math.radians(wrap_deg(new[2] - p["pred"][2])) ** 2)
    if p.get("wm") is not None:
        w = p["wm"]
        e_wm = math.sqrt((new[0] - w[0]) ** 2 + (new[1] - w[1]) ** 2 +
                         rho2 * math.radians(wrap_deg(new[2] - w[2])) ** 2)
        ctx.err_an.append(e_an)
        ctx.err_wm.append(e_wm)
        log("prediction errors: analytic %.1f world model %.1f" % (e_an, e_wm))
    ctx.pushlog.append({"pose0": np.array(old, dtype=float), "S": pre[:2] + ef * u, "u": u.copy(),
                        "travel": travel, "pose1": np.array(new, dtype=float)})
    err = (new[0] - p["pred"][0], new[1] - p["pred"][1], wrap_deg(new[2] - p["pred"][2]))
    mv_ = (new[0] - old[0], new[1] - old[1], wrap_deg(new[2] - old[2]))
    pr = (p["pred"][0] - old[0], p["pred"][1] - old[1], wrap_deg(p["pred"][2] - old[2]))
    log("learn: moved (%.1f, %.1f, %.1f) predicted (%.1f, %.1f, %.1f) error (%.1f, %.1f, %.1f) travel %.1f gap %s "
        "kappa %.2f" % (mv_[0], mv_[1], mv_[2], pr[0], pr[1], pr[2], err[0], err[1], err[2], travel,
                        "None" if g is None else "%.1f" % g, ctx.kappa))
    try:
        fit_push_model(ctx)
    except Exception as ex:
        log("model fit failed", repr(ex))
    if p.get("wm") is not None:
        w = p["wm"]
        log("world-model prediction error (%.1f, %.1f, %.1f)" % (new[0] - w[0], new[1] - w[1], wrap_deg(new[2] - w[2])))
    if ctx.wm_ok and travel > 3.0 and not ctx.wm_fixed:
        reps = wm_replay(ctx, info["t0"], info["t1"], old, WM_MUS)
        rho2 = ctx.tmpl.rho ** 2
        for mu, ps, okk in reps:
            e = (new[0] - ps[0]) ** 2 + (new[1] - ps[1]) ** 2 + rho2 * math.radians(wrap_deg(new[2] - ps[2])) ** 2
            ctx.wm_err[mu] = ctx.wm_err.get(mu, 0.0) + min(e, 900.0)
            log("wm replay mu %.2f: moved (%.1f, %.1f, %.1f) err vs observed (%.1f, %.1f, %.1f) ok %s" %
                (mu, ps[0] - old[0], ps[1] - old[1], wrap_deg(ps[2] - old[2]), new[0] - ps[0], new[1] - ps[1],
                 wrap_deg(new[2] - ps[2]), okk))
        if ctx.wm_err:
            ctx.wm_mu = min(ctx.wm_err, key=lambda m: ctx.wm_err[m])
            n = len(ctx.pushlog)
            # the slide after a push at 50 mm/s on this friction
            ctx.kappa = float(np.clip(V_STOP ** 2 / (2.0 * 9810.0 * ctx.wm_mu), 0.1, 10.0))
            log("world model friction %.2f (rms %s); slide kappa %.2f" % (ctx.wm_mu, ", ".join(
                "%.2f:%.1f" % (m, math.sqrt(ctx.wm_err[m] / max(n, 1))) for m in sorted(ctx.wm_err)), ctx.kappa))
    ctx.hist.append({"pred": pr, "moved": mv_})


def shape_loss_coef(tm):
    """coverage lost per mm of displacement ~ perimeter / (pi * area)."""
    res = cv2.findContours(tm.mask.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    per = sum(float(cv2.arcLength(c, True)) for c in res[-2]) * CELL
    return float(np.clip(per / (math.pi * max(tm.area, 1.0)), 0.008, 0.08))


def ray_table(cam, u, v, z=0.0):
    """the table-frame point where the ray through pixel (u, v) meets the plane at height z."""
    d_cam = np.array([(u + cam.off - cam.cx) / cam.fx, (v + cam.off - cam.cy) / cam.fy, 1.0])
    d = cam.R @ d_cam
    if abs(d[2]) < 1e-9:
        return None
    t = (z - cam.eye[2]) / d[2]
    return cam.eye + t * d


def rgb_depth_shift(ctx, cam):
    """sub-pixel shift (du, dv) of the colour image against the depth image, from the object's top face: the region
    the depth puts at the top's height vs. the region of the top's colour.  Returns (du, dv, mm shift on the table
    (x, y), quality) or None."""
    tm = ctx.tmpl
    w = Template.to_world(tm.p, ctx.pose)
    X = np.concatenate([w, np.full((w.shape[0], 1), ctx.h)], axis=1)
    u, v, zc = cam.project(X)
    ok = np.isfinite(u) & np.isfinite(v) & (zc > 0)
    if ok.sum() < 50:
        return None
    u0, u1 = int(max(0, np.floor(u[ok].min()) - 12)), int(min(cam.W, np.ceil(u[ok].max()) + 13))
    v0, v1 = int(max(0, np.floor(v[ok].min()) - 12)), int(min(cam.H, np.ceil(v[ok].max()) + 13))
    if u1 - u0 < 20 or v1 - v0 < 20:
        return None
    P = cam.P[v0:v1, u0:u1]
    Z = np.where(np.all(np.isfinite(P), axis=2), P[:, :, 2], -100.0)
    D = (np.abs(Z - ctx.h) < 1.2).astype(np.uint8)
    Din = cv2.erode(D, np.ones((5, 5), np.uint8)) > 0
    if Din.sum() < 60:
        return None
    lab = cv2.cvtColor(np.ascontiguousarray(cam.rgb[v0:v1, u0:u1]), cv2.COLOR_RGB2LAB).astype(np.float32)
    vals = lab[Din]
    med = np.median(vals, axis=0)
    mad = np.maximum(1.4826 * np.median(np.abs(vals - med), axis=0), np.array([2.0, 1.5, 1.5]))
    C = np.all(np.abs(lab - med) < 3.5 * mad, axis=2).astype(np.float32)
    Df = D.astype(np.float32)
    best = None
    c00 = float(np.mean(np.abs(C - Df)))
    for du in np.arange(-2.5, 2.51, 0.25):
        for dv in np.arange(-2.5, 2.51, 0.25):
            M = np.float32([[1, 0, du], [0, 1, dv]])
            Ds = cv2.warpAffine(Df, M, (Df.shape[1], Df.shape[0]), flags=cv2.INTER_LINEAR, borderValue=0.0)
            cst = float(np.mean(np.abs(C - Ds)))
            if best is None or cst < best[0]:
                best = (cst, float(du), float(dv))
    cst, du, dv = best
    uc = 0.5 * (u0 + u1)
    vc = 0.5 * (v0 + v1)
    A = ray_table(cam, uc, vc, 0.0)
    B = ray_table(cam, uc + du, vc + dv, 0.0)
    if A is None or B is None:
        return None
    return du, dv, (float(B[0] - A[0]), float(B[1] - A[1])), (c00, cst)


def symmetry_angles(tm):
    out = [0.0]
    for phi in (90.0, 180.0, 270.0):
        if tm.coverage((0.0, 0.0, phi), (0.0, 0.0, 0.0)) > 0.93:
            out.append(phi)
    return out


def effective_target(ctx):
    return effective_target_for(ctx, ctx.pose)


def effective_target_for(ctx, pose):
    mp = ctx.mark_pose
    best = None
    for phi in ctx.sym:
        th = mp[2] + phi
        d = wrap_deg(th - pose[2])
        if best is None or abs(d) < abs(best):
            best = d
    return (mp[0], mp[1], pose[2] + best)


def lookahead(ctx, first):
    """two-push lookahead: for each first push (its predicted outcome), the best second push from there; returns
    the first push whose pair removes the most remaining work per second, with its pair value."""
    best = None
    for p in first:
        try:
            p1 = p["wm"] if p.get("wm") is not None else p["pred"]
            u = np.asarray(p["u"], dtype=float)
            back = np.asarray(p["T1"], dtype=float) - 4.0 * u
            states = {p["arm"]: (np.array([back[0], back[1], ctx.z_safe]), np.asarray(p["a"], dtype=float),
                                 np.asarray(p["c"], dtype=float))}
            closed = dict(ctx.closed)
            closed[p["arm"]] = True
            if ctx.active is not None and ctx.active != p["arm"]:
                states[ctx.active] = (HOME[ctx.active].copy(), np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]))
            q = plan_push(ctx, topk=1, pose=p1, states=states, active=p["arm"], closed=closed,
                          tl=ctx.time_left() - p["time"])
            if not q:
                continue
            q = q[0]
            tgt2 = effective_target_for(ctx, q["pred"])
            e2xy = math.sqrt(math.hypot(tgt2[0] - q["pred"][0], tgt2[1] - q["pred"][1]) ** 2 + p["sig"][0] ** 2 +
                             q["sig"][0] ** 2)
            e2th = math.sqrt(wrap_deg(tgt2[2] - q["pred"][2]) ** 2 + p["sig"][1] ** 2 + q["sig"][1] ** 2)
            C2 = float(cost_to_go(ctx, e2xy, e2th, p["a_xy"], p["a_th"])) + \
                float(reach_penalty(ctx, [q["pred"][0]], [q["pred"][1]], tgt2)[0])
            v2 = (p["C0"] - C2) / max(p["time"] + q["time"], 0.5)
            if best is None or v2 > best[0]:
                best = (v2, p, q)
        except Exception as ex:
            log("lookahead failed", repr(ex))
    return best


def finish_reserve(ctx):
    r = 1.5
    for arm in ARMS:
        if ctx.raised or ctx.active == arm:
            r += 3.0
        if ctx.closed[arm]:
            r += 1.0
    return r


def perceive(ctx, cams):
    boxes = gripper_boxes(ctx.robot)
    det = detect_object(cams, boxes)
    if det is None:
        log("no object found")
        return False
    h, bbox = det
    bt = build_template(cams, h, bbox, boxes)
    if bt is None:
        log("no template")
        return False
    tm, mask, free_frac = bt
    log("object: h %.1f area %.0f mm2 centroid (%.1f, %.1f) rmax %.1f cfric %.1f rho %.1f free ring %.2f" %
        (h, tm.area, tm.c0[0], tm.c0[1], tm.rmax, tm.cfric, tm.rho, free_frac))
    mk = detect_mark(ctx.robot, cams, tm, mask, ctx)
    if mk is None:
        log("no mark found")
        return False
    ctx.h = h
    ctx.tmpl = tm
    ctx.mark_pose = mk["pose"]
    ctx.target = mk["pose"]
    ctx.pose = (float(tm.c0[0]), float(tm.c0[1]), 0.0)
    ctx.need_better_view = free_frac < 0.95 or mk["unknown"] > 0.10 or mk["score"] < 0.3
    return True


def main(ctx):
    robot = ctx.robot
    cams = make_cams(robot.look())
    for cam in cams:
        log("cam %s calib err %.2f off %.1f" % (cam.name, cam.calib_err, cam.off))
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
    tm = ctx.tmpl
    # colour vs depth alignment: the mark is found in colour, the object in depth
    for cam in cams:
        if cam.name != "head":
            continue
        try:
            sh = rgb_depth_shift(ctx, cam)
            log("rgb-depth shift (du, dv, table mm, cost0/cost): %s" % (sh,))
            # logged only: in practice the object-vs-mark bias depends on where the mark lies, so a constant
            # correction made some placements worse (v11 seed 15)
        except Exception as ex:
            log("rgb-depth shift failed", repr(ex))
    if DIAG_PERCEPTION:
        mp = ctx.mark_pose
        log("DIAG object centroid (%.2f, %.2f) mark (%.2f, %.2f, %.2f) -> mark - object = (%.2f, %.2f, %.2f) "
            "symmetry %s area %.0f h %.1f" % (ctx.pose[0], ctx.pose[1], mp[0], mp[1], mp[2], mp[0] - ctx.pose[0],
                                              mp[1] - ctx.pose[1], mp[2], symmetry_angles(tm), tm.area, ctx.h))
        for cam in cams:
            if cam.name == "head":
                log("DIAG rgb-depth shift (du, dv, table mm, cost0/cost):", rgb_depth_shift(ctx, cam))
        return
    ctx.z_safe = ctx.h + 42.0
    ctx.sym = symmetry_angles(tm)
    ctx.bq, ctx.bn = contour_samples(tm)
    ctx.target = effective_target(ctx)
    overlay(ctx, cams, "start: object (magenta) and mark (green)")
    log("contour samples %d symmetry %s z_safe %.1f" % (len(ctx.bq), ctx.sym, ctx.z_safe))
    try:
        av = robot.wm_available()
        log("wm_available:", av)
        ctx.wm_ok = bool(av.get("simulation", False)) if isinstance(av, dict) else False
        ctx.wm_fixed = not bool(av.get("dynamics_adaptation", True)) if isinstance(av, dict) else False
    except Exception as ex:
        log("wm_available failed", repr(ex))
        ctx.wm_ok = False
    try:
        bx, a0 = template_boxes(tm)
        if len(bx) > 150:
            bx, a0 = template_boxes(tm, 5.0)
        ctx.boxes = bx
        barea = sum(4.0 * b[2] * b[3] for b in bx)
        log("world model: %s; object as %d boxes (rows at %.1f deg), box area %.0f vs template %.0f" %
            ("on" if ctx.wm_ok else "off", len(bx), a0, barea, tm.area))
    except Exception as ex:
        log("template boxes failed", repr(ex))
        ctx.boxes = None
    try:
        ctx.kL = shape_loss_coef(tm)
    except Exception as ex:
        log("shape loss coef failed", repr(ex))
    log("coverage loss per mm of error: %.4f" % ctx.kL)
    best_cov = -1.0
    stall = 0
    fails = 0
    while True:
        ctx.target = effective_target(ctx)
        cov = tm.coverage(ctx.pose, ctx.target)
        ex = ctx.target[0] - ctx.pose[0]
        ey = ctx.target[1] - ctx.pose[1]
        eth = wrap_deg(ctx.target[2] - ctx.pose[2])
        tl = ctx.time_left()
        log("t=%.1f pose (%.1f, %.1f, %.1f) err (%.1f, %.1f, %.1f) coverage %.3f" %
            (100.0 - tl, ctx.pose[0], ctx.pose[1], ctx.pose[2], ex, ey, eth, cov))
        # stop rules: in the target, corrections near the goal scatter by 2-3 mm / 3 deg, and refining beyond ~0.955
        # turned into long oscillations (v21, round 4): stop at the first good-enough estimate
        if cov >= COV_DONE:
            break
        if tl < 30.0 and cov >= 0.93:
            log("little time left and the coverage is good enough: stop here")
            break
        if cov > best_cov + 0.004:
            best_cov = cov
            stall = 0
        else:
            stall += 1
        if stall >= 6 and cov >= max(0.93, best_cov - 0.01):
            log("no better coverage for 6 pushes and this one is near the best: stop here")
            break
        reserve = finish_reserve(ctx)
        if tl < reserve + 3.0:
            break
        usewm = ctx.use_wm()
        cands = plan_push(ctx, topk=12 if usewm else 10)
        if not cands:
            log("no feasible push")
            if ctx.active is not None and fails < 6:
                fails += 1
                park(ctx, ctx.active)
                continue
            if fails < 6 and ctx.blocked:
                fails += 1
                ctx.blocked = []
                continue
            break
        p = cands[0]
        how = "analytic"
        pool = cands
        bval = p["val"]
        if usewm and len(cands) > 1:
            ref = wm_refine(ctx, cands)
            if ref:
                ref.sort(key=lambda q: -q["wm_val"])
                p = ref[0]
                pool = ref
                bval = p["wm_val"]
                how = "world model"
                try:
                    ich = [i for i, q in enumerate(cands) if q is p]
                    ctx.robot.wm_note({"decision": {"candidates": len(cands), "chosen": ich[0] if ich else -1,
                                                    "nominal": 0, "scores": [round(q.get("wm_val", -999.0), 2)
                                                                             for q in cands]}})
                except Exception:
                    pass
                for q in ref[:5]:
                    log("  wm cand %s %s s %.0f val %.2f (analytic %.2f) wm %s analytic %s dist %.1f" %
                        (q["arm"], q["cfg"], q["s"], q["wm_val"], q["val"], np.round(q["wm"], 1).tolist(),
                         np.round(q["pred"], 1).tolist(), q["wm_dist"]))
        if bval < 0.35 and tl > 15.0:
            la = lookahead(ctx, pool[:10])
            if la is not None:
                log("lookahead: best pair %.3f (single %.3f): %s %s s %.0f then %s %s s %.0f" %
                    (la[0], bval, la[1]["arm"], la[1]["cfg"], la[1]["s"], la[2]["arm"], la[2]["cfg"], la[2]["s"]))
                if la[0] > bval + 0.05:
                    p = la[1]
                    bval = la[0]
                    how += " + lookahead"
        if bval <= 0.02 and abs(eth) > 8.0 and tl > 30.0 and ctx.recoveries < 4:
            # stuck with the object turned the wrong way (typically carried onto the mark first): rotating costs
            # translation that the cost-to-go charges heavily; weigh translation lightly for one push
            rc = plan_push(ctx, topk=1, wxy=0.15)
            if rc and rc[0]["val"] > 0.05:
                p = rc[0]
                bval = p["val"]
                how = "rotation recovery"
                ctx.recoveries += 1
        if bval <= 0.02:
            log("no push or pair of pushes is predicted to make progress (best %.3f)" % bval)
            if ctx.active is not None and fails < 6:
                fails += 1
                park(ctx, ctx.active)
                continue
            break
        log("plan (%s): %s %s u (%.2f, %.2f) s %.1f contact %.1f time %.1f value %.2f pred %s wm %s" %
            (how, p["arm"], p["cfg"], p["u"][0], p["u"][1], p["s"], p["s_contact"], p["time"], p["val"],
             np.round(p["pred"], 1).tolist(), None if p.get("wm") is None else np.round(p["wm"], 1).tolist()))
        if tl < reserve + p["time"] + 1.0:
            log("not enough time for another push")
            break
        p["near"] = math.hypot(ex, ey) < 15.0 and abs(eth) < 8.0
        old = ctx.pose
        info = execute_push(ctx, p)
        if info is None:
            fails += 1
            if fails > 14:
                break
            continue
        ctx.npush += 1
        newp, q, cams, first = observe(ctx, p["pred"], ctx.kappa > 1.0 or ctx.npush <= 2)
        if newp is None:
            log("object lost")
            break
        learn(ctx, p, info, old, newp)
        ctx.pose = newp
        if ctx.npush % 4 == 0:
            overlay(ctx, cams, "after push %d" % ctx.npush)
    overlay(ctx, cams, "end of pushing")


def finish(ctx):
    robot = ctx.robot
    order = list(ARMS)
    if ctx.active in order:
        order.remove(ctx.active)
        order.insert(0, ctx.active)
    for arm in order:
        st = robot.state(arm)
        tcp = np.asarray(st["tcp_mm"], dtype=float)
        a = np.asarray(st["approach_dir"], dtype=float)
        at_home = float(np.linalg.norm(tcp - HOME[arm])) < 25.0 and a[1] > 0.97
        if not at_home:
            lift(ctx, arm, ctx.z_safe + 25.0)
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
