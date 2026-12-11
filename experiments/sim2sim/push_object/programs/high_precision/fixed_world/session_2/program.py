import math
import time
import numpy as np
import cv2
from scipy.spatial.transform import Rotation

# ---------------------------------------------------------------- constants
G = 1.0                 # grid resolution, mm per cell
Z_TIP = 3.0             # height of the lowest point of the fingers while pushing
GAP = 10.0              # free travel before the expected contact
CLEAR_MARGIN = 5.0      # clearance from the object where a finger comes down
MU_C = 0.5              # finger friction
XLIM = 120.0            # left arm works at x <= XLIM, right arm at x >= -XLIM
ROT_W = 1.4             # weight of the rotation error (x rho) in the planner's metric
BASES = {"left": np.array([-300.0, -450.0]), "right": np.array([300.0, -450.0])}
PARKS = {"left": [(-400.0, -330.0, 250.0), (-300.0, -260.0, 230.0)],
         "right": [(400.0, -330.0, 250.0), (300.0, -260.0, 230.0)]}
DOWN = np.array([0.0, 0.0, -1.0])
SAM_PROMPTS = ["letter", "letter shape", "flat colored shape on the table",
               "sticker", "painted marking on the table", "outline of a letter"]

# ---------------------------------------------------------------- finger model
# The closed finger pair, measured with the head camera's depth in the practice simulator (the robot is the same in
# the target). By l = distance (mm) from the fingertips' end back along the fingers (the TCP is at l = 13):
#  WPOS / WNEG: extent along +b / -b, b = approach x closing (the fingers' width; the -b edge is the more slanted)
#  TC: half thickness of the closed pair along the closing direction
PL = np.array([0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61, 65, 69, 73.0])
WPOS = np.array([4.0, 4.6, 6.4, 6.4, 8.2, 8.2, 8.7, 9.8, 10.5, 11.3, 12.0, 12.3, 13.8, 14.1, 14.9, 15.9, 20.1, 24.3,
                 29.3, 30.0])
WNEG = np.array([3.6, 4.1, 5.6, 7.3, 8.6, 9.8, 11.6, 12.9, 14.6, 15.9, 17.6, 18.9, 20.6, 21.9, 23.1, 24.9, 26.1, 27.8,
                 29.0, 30.0])
TC = np.array([2.6, 2.6, 2.6, 2.9, 2.9, 3.5, 5.0, 6.2, 7.4, 8.7, 10.2, 11.9, 14.0, 15.6, 17.5, 19.5, 21.7, 23.5,
               25.2, 33.0])


def finger_points():
    ls = np.concatenate([np.arange(0.0, 20.0, 1.0), np.arange(20.0, 73.1, 2.0)])
    pts = []
    for l in ls:
        wp = float(np.interp(l, PL, WPOS))
        wn = float(np.interp(l, PL, WNEG))
        tc = float(np.interp(l, PL, TC))
        al = 13.0 - l
        for bb in (-wn, -0.5 * wn, 0.0, 0.5 * wp, wp):
            for gg in (-tc, -0.5 * tc, 0.0, 0.5 * tc, tc):
                pts.append((al, bb, gg))
    # the gripper's body: 175 mm along the closing direction, 60 mm thick, from ~63 mm behind the TCP
    for al in (-63.0, -80.0, -100.0):
        for bb in (-30.0, 0.0, 30.0):
            for gg in np.linspace(-87.5, 87.5, 9):
                pts.append((al, bb, float(gg)))
    return np.array(pts)


FPTS = finger_points()


def local_cfgs():
    """Pushing configurations in the push frame (e_u: push direction, e_l: left of it, e_z: up):
    (kind, tilt, a, c) with the closing direction's sign as the wrist would hold it. The closing direction is kept
    horizontal so that the gripper's 175 mm body stays high above the object."""
    eu, el, ez = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
    out = [("downF", 0.0, -ez, eu), ("downF", 0.0, -ez, -eu),
           ("downB", 0.0, -ez, el), ("downB", 0.0, -ez, -el)]
    for th in (30.0, 45.0):
        t = math.radians(th)
        sn, cs = math.sin(t), math.cos(t)
        a = sn * eu - cs * ez
        out.append(("fwd", th, a, el))
        out.append(("fwd", th, a, -el))
    return out


LCFGS = local_cfgs()


def cfg_geom(a, c, H):
    """Where the finger pair touches an object of height H when its lowest point is Z_TIP above the table."""
    b = np.cross(a, c)
    P = FPTS[:, 0:1] * a[None, :] + FPTS[:, 1:2] * b[None, :] + FPTS[:, 2:3] * c[None, :]
    zmin = float(P[:, 2].min())
    tcpz = Z_TIP - zmin
    zabs = P[:, 2] + tcpz
    low = zabs <= H - 0.8
    if not low.any():
        return None
    uu = P[:, 0]
    ll = P[:, 1]
    d = float(uu[low].max())
    near = low & (uu >= d - 1.0)
    lc = 0.5 * float(ll[near].min() + ll[near].max())
    span = (float(ll[near].min()) - lc - 0.5, float(ll[near].max()) - lc + 0.5)
    fm = zabs <= H + 3.0
    foot = P[fm][:, :2] - np.array([d, lc])
    foot = np.unique(np.round(foot / 2.0) * 2.0, axis=0)
    # how much the leading face leans forward at the object's rim (a wedge there can ride up onto the object)
    lowp = zabs <= H - 8.0
    slope = 0.0
    if lowp.any():
        slope = max(0.0, (d - float(uu[lowp].max())) / 7.2)
    return dict(tcpz=tcpz, d=d, lc=lc, span=span, foot=foot, slope=slope)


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


def frame_of(a, c):
    """Rotation matrix with columns (approach, closing x approach, closing), closing made perpendicular."""
    a = unit(a)
    c = np.asarray(c, dtype=float)
    c = unit(c - float(c @ a) * a)
    b = np.cross(c, a)
    return np.stack([a, b, c], 1)


def ang_between(a, b):
    a = unit(a)
    b = unit(b)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b)))))


# ---------------------------------------------------------------- camera view
# Pixel convention of the head camera's images, measured on the table's edges (x = +-700, y = 500) at the start of
# every episode: pixel (u, v) shows the ray through (u + su, v + sv) of the pinhole model (cx, cy as given), and its
# depth reads dd mm short. (Practice simulator: su = 0, sv = 0.5, dd ~ 0.45; f.points() assumes su = sv = 0.)
CAL = {"ok": False, "su": 0.0, "sv": 0.0, "dd": 0.0, "cu": 0.0, "cv": 0.0}


def cam_rays(f, su, sv, shape):
    Hh, Ww = shape
    R = np.asarray(f.R, dtype=float)
    vv, uu = np.mgrid[0:Hh, 0:Ww]
    xc = (uu + su - float(f.cx)) / float(f.fx)
    yc = (vv + sv - float(f.cy)) / float(f.fy)
    return xc[..., None] * R[:, 0] + yc[..., None] * R[:, 1] + R[:, 2]


def ray_plane(f, u, v, z=0.0):
    R = np.asarray(f.R, dtype=float)
    eye = np.asarray(f.eye, dtype=float).reshape(3)
    xc = (u - float(f.cx)) / float(f.fx)
    yc = (v - float(f.cy)) / float(f.fy)
    d = xc * R[:, 0] + yc * R[:, 1] + R[:, 2]
    if abs(d[2]) < 1e-9:
        return None
    t = (z - eye[2]) / d[2]
    return eye + t * d


def calibrate_head(f):
    try:
        D = np.asarray(f.depth, dtype=float)
        Hh, Ww = D.shape
        eye = np.asarray(f.eye, dtype=float).reshape(3)
        rays = cam_rays(f, 0.0, 0.0, D.shape)
        P = eye[None, None, :] + D[..., None] * rays
        with np.errstate(invalid="ignore"):
            tab = np.isfinite(D) & (np.abs(P[..., 2]) < 4.0) & (P[..., 1] > -420.0)
        lefts, rights, tops = [], [], []
        for v in range(0, Hh):
            idx = np.nonzero(tab[v])[0]
            if len(idx) < 40:
                continue
            ul, ur = int(idx[0]), int(idx[-1])
            if ul > 0 and np.isfinite(D[v, ul - 1]) and P[v, ul - 1, 2] < -20.0 and P[v, ul, 0] < -600.0:
                lefts.append((ul - 0.5, v))
            if ur < Ww - 1 and np.isfinite(D[v, ur + 1]) and P[v, ur + 1, 2] < -20.0 and P[v, ur, 0] > 600.0:
                rights.append((ur + 0.5, v))
        for u in range(0, Ww, 2):
            idx = np.nonzero(tab[:, u])[0]
            if len(idx) < 40:
                continue
            vt = int(idx[0])
            if vt > 0 and np.isfinite(D[vt - 1, u]) and P[vt - 1, u, 2] < -20.0 and P[vt, u, 1] > 420.0:
                tops.append((u, vt - 0.5))
        if len(lefts) < 30 or len(rights) < 30:
            print("camera calibration: too few table edge pixels", len(lefts), len(rights), len(tops))
            return
        # vertical: the table's depth row by row against the plane's depth for rays through (v + sv)
        with np.errstate(invalid="ignore", divide="ignore"):
            sel = tab & (P[..., 1] > -300.0) & (P[..., 1] < 450.0) & (np.abs(P[..., 0]) < 600.0)
            vv, uu = np.nonzero(sel)
            if len(vv) > 4000:
                pick = np.linspace(0, len(vv) - 1, 4000).astype(int)
                vv, uu = vv[pick], uu[pick]
            R = np.asarray(f.R, dtype=float)

            def dplane(v):
                yc = (v - float(f.cy)) / float(f.fy)
                return -eye[2] / (yc * R[2, 1] + R[2, 2])
            d0 = dplane(vv.astype(float))
            g = dplane(vv + 0.5) - dplane(vv - 0.5)
            rr = D[vv, uu] - d0
            ok = np.isfinite(rr) & np.isfinite(g) & (np.abs(rr) < 6.0)
        Amat = np.stack([np.ones(int(ok.sum())), g[ok]], 1)
        coef = np.linalg.lstsq(Amat, rr[ok], rcond=None)[0]
        sv = float(np.clip(coef[1], -0.5, 0.5))
        best = None
        for su in np.arange(-0.75, 0.751, 0.05):
            xl = np.mean([ray_plane(f, a + su, b + sv)[0] for a, b in lefts])
            xr = np.mean([ray_plane(f, a + su, b + sv)[0] for a, b in rights])
            e = abs(xl + xr)
            if best is None or e < best[0]:
                best = (e, su, xl, xr)
        e, su, xl, xr = best
        yt = float("nan")
        if tops:
            yt = float(np.mean([ray_plane(f, a + su, b + sv)[1] for a, b in tops]))
        rays = cam_rays(f, su, sv, D.shape)
        with np.errstate(invalid="ignore", divide="ignore"):
            dt = (0.0 - eye[2]) / rays[..., 2]
            res = (dt - D)[tab]
        res = res[np.isfinite(res)]
        dd = float(np.median(res)) if len(res) > 1000 else 0.0
        if abs(dd) > 3.0:
            dd = 0.0
        # the colour image against the depth image: the table's side edges in both (the table is brown, the floor
        # beyond it grey)
        cu, cv = 0.0, 0.0
        try:
            rgb = np.asarray(f.rgb, dtype=np.int32)
            ctab = (rgb[..., 0] - rgb[..., 2]) > 45
            du = []
            for (a, b) in lefts:
                v = int(b)
                ud = int(round(a + 0.5))
                row = ctab[v]
                lo = max(1, ud - 4)
                hi = min(Ww - 1, ud + 5)
                idx = [k for k in range(lo, hi) if row[k] and not row[k - 1]]
                if len(idx) == 1:
                    du.append(idx[0] - ud)
            for (a, b) in rights:
                v = int(b)
                ud = int(round(a - 0.5))
                row = ctab[v]
                lo = max(0, ud - 4)
                hi = min(Ww - 2, ud + 5)
                idx = [k for k in range(lo, hi) if row[k] and not row[k + 1]]
                if len(idx) == 1:
                    du.append(idx[0] - ud)
            dv = []
            for u in range(2, 105):
                col_d = tab[:, u]
                col_c = ctab[:, u]
                vd = np.nonzero(col_d)[0]
                if len(vd) < 20 or vd[0] < 62:
                    continue
                v0 = int(vd[0])
                if col_d[v0 - 1]:
                    continue
                idx = [k for k in range(max(1, v0 - 4), min(Hh - 1, v0 + 5)) if col_c[k] and not col_c[k - 1]]
                if len(idx) == 1:
                    dv.append(idx[0] - v0)
            if len(du) > 40:
                cu = float(np.clip(np.mean(du), -1.5, 1.5))
            # (dv is not used: the table's edges seen in v all have the table on the same side, so an edge bias of
            # the colour threshold cannot be told from an offset; in practice the marks' y came out right with 0)
            dvm = float(np.mean(dv)) if dv else float("nan")
            print("camera calibration: colour vs depth: du %.2f (n %d) [dv %.2f n %d, not used]" % (
                cu, len(du), dvm, len(dv)))
        except Exception as e:
            print("colour/depth calibration failed", repr(e))
        CAL.update(ok=True, su=float(su), sv=float(sv), dd=dd, cu=cu, cv=cv)
        print("camera calibration: su %.2f sv %.2f depth offset %.2f mm (edges: left %.1f right %.1f far %.1f; "
              "n %d %d %d)" % (su, sv, dd, xl, xr, yt, len(lefts), len(rights), len(tops)))
    except Exception as e:
        print("camera calibration failed", repr(e))


class View:
    def __init__(self, frame, head=True):
        self.f = frame
        self.rgb = np.asarray(frame.rgb)
        self.eye = np.asarray(frame.eye, dtype=float).reshape(3)
        self.R = np.asarray(frame.R, dtype=float)
        self.mine = False
        if head and CAL["ok"]:
            D = np.asarray(frame.depth, dtype=float)
            rays = cam_rays(frame, CAL["su"], CAL["sv"], D.shape)
            self.P = self.eye[None, None, :] + (D + CAL["dd"])[..., None] * rays
            self.mine = True
        else:
            self.P = np.asarray(frame.points(), dtype=float)
        self.Z = self.P[..., 2]
        self.h, self.w = self.Z.shape
        with np.errstate(invalid="ignore"):
            self.fin = np.isfinite(self.Z)
            self.dist = np.linalg.norm(self.P - self.eye[None, None, :], axis=2)
        self.off = np.zeros(2)
        if self.mine:
            self.off = np.array([CAL["su"], CAL["sv"]])
        else:
            self.calib()
        # the colour image's pixel offset (it may sit a fraction of a pixel off the depth image)
        self.off_c = self.off.copy()
        if self.mine:
            self.off_c = np.array([CAL["su"] - CAL.get("cu", 0.0), CAL["sv"] - CAL.get("cv", 0.0)])

    def proj_c(self, pts):
        """Colour-image pixels of table-frame points."""
        pts = np.asarray(pts, dtype=float)
        uv = self.project(pts) - self.off_c[None, :]
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(uv[:, 0]) & np.isfinite(uv[:, 1])
            uvc = np.where(ok[:, None], uv, -10.0)
            u = np.round(uvc[:, 0]).astype(np.int64)
            v = np.round(uvc[:, 1]).astype(np.int64)
        ok = ok & (u >= 0) & (u < self.w) & (v >= 0) & (v < self.h)
        return np.clip(u, 0, self.w - 1), np.clip(v, 0, self.h - 1), ok

    def project(self, pts):
        pts = np.asarray(pts, dtype=float).reshape(-1, 3)
        if not self.mine:
            uv, dep = self.f.project(pts)
            return np.asarray(uv, dtype=float).reshape(-1, 2)
        q = (pts - self.eye[None, :]) @ self.R
        with np.errstate(invalid="ignore", divide="ignore"):
            pu = float(self.f.fx) * q[:, 0] / q[:, 2] + float(self.f.cx)
            pv = float(self.f.fy) * q[:, 1] / q[:, 2] + float(self.f.cy)
        return np.stack([pu, pv], 1)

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
        uv = self.project(pts) - self.off[None, :]
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(uv[:, 0]) & np.isfinite(uv[:, 1])
            uvc = np.where(ok[:, None], uv, -10.0)
            u = np.round(uvc[:, 0]).astype(np.int64)
            v = np.round(uvc[:, 1]).astype(np.int64)
        ok = ok & (u >= 0) & (u < self.w) & (v >= 0) & (v < self.h)
        u = np.clip(u, 0, self.w - 1)
        v = np.clip(v, 0, self.h - 1)
        return u, v, ok


ZTOL = {"top": 0.8}


def obj_cells(view, Hh, win):
    """3-state map of the object's top at height Hh: inside, known (else hidden). A cell just outside the top face's
    edge projects to a pixel that sees the side face a little below the rim: the height test must be tight, or the
    shape grows on the sides that face the camera."""
    pts = grid_pts(win, Hh)
    u, v, ok = view.proj(pts)
    Pp = view.P[v, u]
    with np.errstate(invalid="ignore"):
        zp = Pp[:, 2]
        fin = ok & np.isfinite(zp)
        dxy = np.hypot(Pp[:, 0] - pts[:, 0], Pp[:, 1] - pts[:, 1])
        ins = fin & (np.abs(zp - Hh) < ZTOL["top"]) & (dxy < 5.0)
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
    uc, vc, okc = view.proj_c(pts)
    lab = known & okc & pixmask[vc, uc]
    shp = (win[3], win[2])
    return lab.reshape(shp), known.reshape(shp), robo.reshape(shp)


# ---------------------------------------------------------------- template
class Template:
    def __init__(self, mask_win, win):
        x0, y0, W, Hh = win
        mh = largest_cc(mask_win)
        mh = cv2.morphologyEx(mh.astype(np.uint8), cv2.MORPH_OPEN, disk(1)) > 0
        mh = largest_cc(mh)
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
        # the shape with its holes (O, P, A...), for the coverage estimate (the mark has the same holes)
        hh = (mh & m).astype(np.float32)
        if float(hh.sum()) < 0.35 * float(m.sum()):
            hh = m.astype(np.float32)
        self.Th = cv2.warpAffine(hh, M, (S, S), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        self.Tb = self.T > 0.5
        self.area = float(self.Tb.sum()) * G * G
        self.hollow_area = float((self.Th > 0.5).sum()) * G * G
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
        # outward normal field (from a smoothed signed distance)
        tb = self.Tb.astype(np.uint8)
        din = cv2.distanceTransform(tb, cv2.DIST_L2, 5)
        dout = cv2.distanceTransform(1 - tb, cv2.DIST_L2, 5)
        sd = cv2.GaussianBlur((dout - din).astype(np.float32), (7, 7), 1.5)
        gx = cv2.Sobel(sd, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(sd, cv2.CV_32F, 0, 1, ksize=3)
        gn = np.sqrt(gx * gx + gy * gy) + 1e-6
        self.nx = gx / gn
        self.ny = gy / gn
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

    def normal_world(self, X, pose):
        """Outward normal of the object's outline near the world point X."""
        x, y, th = pose
        c, s = math.cos(th), math.sin(th)
        dx = X[0] - x
        dy = X[1] - y
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        col = int(round(lx / G + self.ct))
        row = int(round(ly / G + self.ct))
        if not (0 <= col < self.S and 0 <= row < self.S):
            return None
        nl = np.array([float(self.nx[row, col]), float(self.ny[row, col])])
        return np.array([c * nl[0] - s * nl[1], s * nl[0] + c * nl[1]])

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

    def warp(self, pose, win, hollow=False):
        x0, y0, W, Hh = win
        x, y, th = pose
        c, s = math.cos(th), math.sin(th)
        ct = self.ct
        tx = (x - x0) / G - (c * ct - s * ct)
        ty = (y - y0) / G - (s * ct + c * ct)
        M = np.float32([[c, -s, tx], [s, c, ty]])
        return cv2.warpAffine(self.Th if hollow else self.T, M, (W, Hh), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def refine(tpl, M, K, win, pose, steps=None, hollow=False):
    if steps is None:
        steps = ((3.0, 3.0), (1.5, 1.5), (0.75, 0.75), (0.35, 0.35), (0.2, 0.15))
    best = np.array(pose, dtype=float)
    bs = iou(tpl.warp(best, win, hollow=hollow), M, K)
    for dp, dad in steps:
        da = math.radians(dad)
        moves = ((dp, 0, 0), (-dp, 0, 0), (0, dp, 0), (0, -dp, 0), (0, 0, da), (0, 0, -da))
        for it in range(25):
            improved = False
            for d in moves:
                cand = best + np.array(d)
                sc = iou(tpl.warp(cand, win, hollow=hollow), M, K)
                if sc > bs + 1e-7:
                    bs = sc
                    best = cand
                    improved = True
            if not improved:
                break
    best[2] = wrap(best[2])
    return best, bs


def pose_err(tpl, p, g, w=ROT_W):
    dx = p[0] - g[0]
    dy = p[1] - g[1]
    da = wrap(p[2] - g[2])
    return math.sqrt(dx * dx + dy * dy + (w * tpl.rho * da) ** 2)


def coverage(tpl, p, g):
    win = make_win(g[0], g[1], tpl.rmax + 12)
    A = tpl.warp(p, win, hollow=True)
    B = tpl.warp(g, win, hollow=True)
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
    near = zs[np.abs(zs - Hobj) < 1.0]
    if len(near) > 20:
        Hobj = float(np.median(near))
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
        lab, known, robo = table_cells(view, win, pm, Hobj)
        lab = cv2.morphologyEx(lab.astype(np.uint8), cv2.MORPH_CLOSE, disk(2)) > 0
        # a letter with holes: its mark has them too (and a ring partly hidden by the object cannot be filled),
        # so also match the mask as it is against the template with its holes
        variants = [(fill_holes(lab), False)]
        if tpl.hollow_area < 0.93 * tpl.area:
            variants.append((lab, True))
        for labv, hol in variants:
            ratio = float(labv.sum()) * G * G / (tpl.hollow_area if hol else tpl.area)
            if ratio < 0.3 or ratio > 2.2:
                continue
            M = labv.astype(np.float32)
            K = (known | labv).astype(np.float32)
            rows, cols = np.nonzero(labv)
            c = (win[0] + G * float(cols.mean()), win[1] + G * float(rows.mean()))
            angs = np.radians(np.arange(0.0, 360.0, 4.0))
            scs = np.array([iou(tpl.warp((c[0], c[1], a), win, hollow=hol), M, K) for a in angs])
            results.append(dict(name=name + ("/h" if hol else ""), win=win, M=M, K=K, c=c, angs=angs, scs=scs,
                                ratio=ratio, robo=robo, hollow=hol))
    results.sort(key=lambda r: -float(r["scs"].max()))
    if PTEST:
        print("  template area %.0f hollow %.0f" % (tpl.area, tpl.hollow_area))
        for r in results[:12]:
            print("  cand %s ratio %.2f best %.3f at (%.0f, %.0f)" % (r["name"], r["ratio"], float(r["scs"].max()),
                                                                     r["c"][0], r["c"][1]))
    goals = []
    # refine more than the few best coarse scores: a mark partly hidden (by the object) starts off-centre and scores
    # low until refined
    for r in results[:12]:
        scs = r["scs"]
        n = len(scs)
        idx = [i for i in range(n) if scs[i] >= scs[(i - 1) % n] and scs[i] >= scs[(i + 1) % n]]
        idx.sort(key=lambda i: -scs[i])
        for i in idx[:2]:
            if scs[i] < scs.max() - 0.15:
                continue
            pose, sc = refine(tpl, r["M"], r["K"], r["win"], (r["c"][0], r["c"][1], r["angs"][i]),
                              hollow=r.get("hollow", False))
            goals.append(dict(score=sc, pose=pose, name=r["name"], win=r["win"], robo=r["robo"], ratio=r["ratio"]))
    goals.sort(key=lambda g: -g["score"])
    return goals


def colour_feats(rgb):
    f = np.asarray(rgb, dtype=np.float32)
    S = f.sum(axis=-1) + 30.0
    return np.stack([f[..., 0] / S, f[..., 1] / S, np.log(S)], axis=-1)


def mahal2(X, mu, cov):
    inv = np.linalg.inv(cov)
    d = X - mu[None, :]
    return np.einsum("ni,ij,nj->n", d, inv, d)


def refine_goal(view, tpl, Hobj, gpose):
    """Re-fit the mark with a colour model: the table's colour from a ring around the registered mark, the mark's
    colours (one or two, for patterns) from inside it; every table cell nearby goes to the nearer model (an edge pixel
    goes where it is more than half mark), holes are filled (outlined marks), and the template is fitted again."""
    try:
        win = make_win(gpose[0], gpose[1], tpl.rmax + 22.0)
        pts = grid_pts(win, 0.0)
        u, v, ok = view.proj(pts)
        Pp = view.P[v, u]
        with np.errstate(invalid="ignore"):
            zp = Pp[:, 2]
            fin = ok & np.isfinite(zp)
            dxy = np.hypot(Pp[:, 0] - pts[:, 0], Pp[:, 1] - pts[:, 1])
            known = fin & (np.abs(zp) < 3.0) & (dxy < 6.0)
        shp = (win[3], win[2])
        known = known.reshape(shp)
        uc, vc, okc = view.proj_c(pts)
        feats = colour_feats(view.rgb[vc, uc]).reshape(shp[0], shp[1], 3)
        A = tpl.warp(gpose, win) > 0.5
        inner = cv2.erode(A.astype(np.uint8), disk(3)) > 0
        ring = (cv2.dilate(A.astype(np.uint8), disk(14)) > 0) & ~(cv2.dilate(A.astype(np.uint8), disk(5)) > 0)
        ti = known & ring
        mi = known & inner
        if ti.sum() < 200 or mi.sum() < 150:
            return None
        Xt = feats[ti]
        mu_t = np.median(Xt, axis=0)
        cov_t = np.cov(Xt.T) + np.diag([2e-5, 2e-5, 4e-4])
        Xm = feats[mi].astype(np.float32)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)
        Xn = (Xm - mu_t[None, :]) / np.sqrt(np.diag(cov_t))[None, :]
        _, lab, cen = cv2.kmeans(Xn.astype(np.float32), 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
        lab = lab.ravel()
        models = []
        for k in range(2):
            Xk = Xm[lab == k]
            if len(Xk) < 25:
                continue
            mu_k = np.median(Xk, axis=0)
            if float(mahal2(mu_k[None, :], mu_t, cov_t)[0]) < 9.0:
                continue          # the table itself (inside an outlined mark)
            cov_k = np.cov(Xk.T) + np.diag([2e-5, 2e-5, 4e-4])
            models.append((mu_k, cov_k))
        if not models:
            return None
        X = feats.reshape(-1, 3)
        dt = mahal2(X, mu_t, cov_t) + math.log(max(1e-30, float(np.linalg.det(cov_t))))
        dm = None
        for mu_k, cov_k in models:
            d = mahal2(X, mu_k, cov_k) + math.log(max(1e-30, float(np.linalg.det(cov_k))))
            dm = d if dm is None else np.minimum(dm, d)
        M = ((dm < dt).reshape(shp)) & known
        M = cv2.morphologyEx(M.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
        M = fill_holes(largest_cc(cv2.morphologyEx(M.astype(np.uint8), cv2.MORPH_CLOSE, disk(2))))
        ratio = float(M.sum()) / max(1.0, float(A.sum()))
        if ratio < 0.8 or ratio > 1.25:
            print("  mark colour refinement: area ratio %.2f, not used" % ratio)
            return None
        K = (known | M).astype(np.float32)
        pose, sc = refine(tpl, M.astype(np.float32), K, win, gpose)
        return pose, sc, ratio
    except Exception as e:
        print("  mark colour refinement failed", repr(e))
        return None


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
    # the template has its holes filled (O, P, A...): so has the observed top face
    ins = fill_holes(ins)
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
def simulate(tpl, pose, P0, u, span, travel, mu=MU_C, step=1.0, cscale=1.0):
    """Quasi-static push of the object by a short flat face (centre P0, normal u, lateral span), the object on an
    ellipsoidal limit surface; Coulomb friction at the contact about the object's outline normal there."""
    x, y, th = float(pose[0]), float(pose[1]), float(pose[2])
    u = np.asarray(u, dtype=float)
    t = np.array([-u[1], u[0]])
    ls = np.linspace(span[0], span[1], 5)
    ks = np.arange(0.0, 6.01, 0.5)
    P = np.array(P0, dtype=float)
    trav = 0.0
    kc = None
    recs = []
    cl2 = max(tpl.cls2 * cscale, 1.0)
    nit = 0
    while trav < travel - 1e-6 and nit < 400:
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
        adv = min(step, travel - trav)
        e = max(0.0, adv - dmin)
        cset = first <= dmin + 0.75
        lc = ls[cset]
        lo, hi = float(lc.min()), float(lc.max())
        cen = np.array([x, y])
        lcen = float((cen - P) @ t)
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
            r = X - cen
            sp = np.array([-r[1], r[0]])
            A = np.eye(2) + np.outer(sp, sp) / cl2
            # contact normal (into the object): the object's outline normal there, unless the pusher meets a corner
            n = u
            if hi - lo < 3.0:
                no = tpl.normal_world(X, (x, y, th))
                if no is not None and float(-no @ u) > 0.35:
                    n = -no
            tn = np.array([-n[1], n[0]])
            f = np.linalg.solve(A, u)
            fn = float(f @ n)
            ft = float(f @ tn)
            if fn > 1e-9 and abs(ft) <= mu * fn:
                v = f
                w = float(sp @ f) / cl2
            else:
                best = None
                for sg in (1.0, -1.0):
                    fe = n + sg * mu * tn
                    vc = A @ fe
                    lam = float(vc @ n) / max(1e-6, float(u @ n))
                    if lam <= 1e-6:
                        continue
                    rel = float((vc - lam * u) @ tn)
                    # friction on the object opposes its sliding relative to the pusher
                    if rel * sg <= 1e-9:
                        best = (fe, lam)
                        break
                    if best is None:
                        best = (fe, lam)
                if best is None:
                    break
                fe, lam = best
                v = fe / lam
                w = float(sp @ fe) / cl2 / lam
            vx, vy = float(v[0]), float(v[1])
        x += vx * e
        y += vy * e
        th += w * e
        P = P + adv * u
        trav += adv
        recs.append((trav, x, y, th))
    return kc, recs


def interp_rec(arr, kc, post):
    """State of a simulated push after `post` mm of pusher travel beyond its contact."""
    if arr is None or len(arr) == 0:
        return None
    tr = kc + post
    i = int(np.searchsorted(arr[:, 0], tr))
    i = min(max(i, 0), len(arr) - 1)
    return arr[i, 1:4]


def roll_ok(c_world, base, pts, win=(100.0, 250.0)):
    """The wrist's roll range: the closing direction (as the wrist holds it) seen from above, relative to the
    direction from the arm's base out to the tool, must stay within about 78..265 degrees (measured in the practice
    simulator), i.e. not near tangential, everywhere along a straight move; `win` keeps a margin."""
    ch = np.array([c_world[0], c_world[1]])
    if float(np.linalg.norm(ch)) < 0.3:
        return True
    ang_c = math.degrees(math.atan2(ch[1], ch[0]))
    for p in pts:
        yaw = math.degrees(math.atan2(p[1] - base[1], p[0] - base[0]))
        r = (ang_c - yaw) % 360.0
        if r < win[0] or r > win[1]:
            return False
    return True


# ---------------------------------------------------------------- controller
class Runner:
    def __init__(self, robot):
        self.r = robot
        self.mode = {"left": "home", "right": "home"}   # home | parked | free
        self.closed = {"left": False, "right": False}
        self.heavy = 0
        self.last_key = "F"
        self.gslide = 1.0
        self.bias_hist = []
        self.bad = []
        self.tpl = None
        self.H = None
        self.goals = []
        self.pose = None
        self.nshow = 0
        self.geo = {}
        self.calibrated = False
        self.cscale = 2.0      # the object turns less under an off-centre push than the plain ellipsoid model says
        self.bias_lb = {}
        self.gentle = False
        self.slant_avoid = False
        self.goal_score = 1.0
        self.goal_refreshed = False
        self.nomove = 0
        self.last_dgeo = 0.0
        self.last_kce = 0.0
        self.best_err = 1e9
        self.stall = 0
        self.maxpost = 90.0    # trust region: longest push past the contact
        self.last_travel = None
        self.pool = []
        self.blocked_cache = {}

    # ---- basics
    def tleft(self):
        try:
            return 100.0 - float(self.r.time_s())
        except Exception:
            return 0.0

    def reserve(self):
        t = 2.0
        for arm in ("left", "right"):
            if self.mode[arm] == "free":
                t += 8.5
            elif self.mode[arm] == "parked":
                t += 5.0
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
        if not self.calibrated:
            self.calibrated = True
            calibrate_head(fr["head"])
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
    def zclear(self, tcpz):
        """TCP height at which a configuration with push height tcpz clears the object's top by 25 mm."""
        return tcpz + (self.H if self.H is not None else 40.0) + 25.0 - Z_TIP

    def inward(self, arm, p_from, p_to):
        """A closing direction pointing back to the arm's base from the middle of a path (keeps the wrist's roll
        mid-range all along a straight move)."""
        base = BASES[arm]
        m = 0.5 * (np.asarray(p_from[:2], dtype=float) + np.asarray(p_to[:2], dtype=float))
        d = unit(base - m)
        return np.array([d[0], d[1], 0.0])

    def reposition(self, arm, q, zsafe):
        """Go to q pointing down: lift, turn where the arm is, then a straight move (no joint-space swings)."""
        p, st = self.tcp(arm)
        if p[2] < zsafe - 3.0:
            self.mv(arm, (p[0], p[1], zsafe), st["approach_dir"], st["closing_dir"])
            p, st = self.tcp(arm)
        c = self.inward(arm, p, q)
        r = self.mv(arm, p, DOWN, c)
        if not r.get("moved", False):
            print("  turn in place refused:", r.get("why", ""))
        r = self.mv(arm, q, DOWN, c)
        return r

    def move_away(self, arm, idx=0):
        zs = (self.H if self.H is not None else 40.0) + 70.0
        for q in PARKS[arm][idx:]:
            if self.mode[arm] == "home":
                r = self.mv(arm, q, DOWN, (0.0, 1.0, 0.0))
            else:
                r = self.reposition(arm, q, zs)
            if r.get("moved", False):
                self.mode[arm] = "parked"
                return True
        print("could not park", arm)
        return False

    def activate(self, arm):
        other = "right" if arm == "left" else "left"
        if self.mode[other] in ("free", "home"):
            self.move_away(other)
        if not self.closed[arm]:
            try:
                self.r.set_gripper(arm, 0.0)
            except Exception as e:
                print("gripper error", e)
            self.closed[arm] = True
        return True

    def finish_all(self):
        # the arm that was pushing first (it is next to the object), then the other
        order = sorted(("left", "right"), key=lambda a: 0 if self.mode[a] == "free" else 1)
        for arm in order:
            if self.mode[arm] != "home":
                try:
                    self.go_home(arm)
                except Exception as e:
                    print("home error", e)
                self.mode[arm] = "home"
        for arm in ("left", "right"):
            try:
                if self.closed[arm] or float(self.r.state(arm)["opening_mm"]) < 80.0:
                    self.r.set_gripper(arm, 88.0)
            except Exception as e:
                print("gripper error", e)
            self.closed[arm] = False

    def go_home(self, arm):
        """Back to the start pose in small Cartesian steps (lift, turn in place, straight move to above the start,
        then turn towards the start orientation in three steps) so that the final joint move of home() is short:
        a long joint-space move from an arbitrary configuration can swing the arm through the table."""
        if self.mode[arm] == "home":
            return True
        x0 = -300.0 if arm == "left" else 300.0
        pre = np.array([x0, -250.0, 200.0])
        zs = max(130.0, (self.H if self.H is not None else 40.0) + 90.0)
        for attempt in range(2):
            r = self.reposition(arm, pre, zs)
            if not r.get("moved", False):
                print("  pre-home move refused:", r.get("why", ""))
            # open the gripper now, clear of the object (should time run short, it is open)
            try:
                if self.closed[arm] or float(self.r.state(arm)["opening_mm"]) < 80.0:
                    self.r.set_gripper(arm, 88.0)
                self.closed[arm] = False
            except Exception as e:
                print("gripper error", e)
            p, st = self.tcp(arm)
            Rc = Rotation.from_matrix(frame_of(st["approach_dir"], st["closing_dir"]))
            # the start orientation, with the closing direction's sign the start pose has
            Rh = Rotation.from_matrix(frame_of((0.0, 1.0, 0.0), (-1.0, 0.0, 0.0)))
            rv = (Rh * Rc.inv()).as_rotvec()
            for k in (1, 2, 3):
                Rk = Rotation.from_rotvec(rv * (k / 3.0)) * Rc
                M = Rk.as_matrix()
                r = self.mv(arm, pre, M[:, 0], M[:, 2])
                if not r.get("moved", False):
                    print("  homing turn refused:", r.get("why", ""))
            r = self.r.home(arm)
            if isinstance(r, dict) and r.get("done", False):
                self.mode[arm] = "home"
                return True
            print("  home did not finish:", r.get("why", "") if isinstance(r, dict) else r)
            p, st = self.tcp(arm)
            self.mv(arm, (p[0], p[1], max(p[2], 0.0) + 120.0), st["approach_dir"], st["closing_dir"])
        return False

    # ---- perception
    def perceive(self):
        self.move_away("left")
        self.move_away("right")
        det = None
        goals = []
        v = None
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
        self.set_goals(goals)
        self.overlay(v, "initial detection")
        # pushing geometry of every configuration for this object's height
        Hc = max(8.0, self.H - 0.8)
        for i, (kind, tilt, a, c) in enumerate(LCFGS):
            g = cfg_geom(a, c, Hc)
            if g is not None:
                self.geo[i] = g
        return True

    def set_goals(self, goals):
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
        self.goal_score = float(best["score"])
        for g in keep:
            print("goal %s score %.3f ratio %.2f pose (%.1f, %.1f, %.1f deg)" % (
                g["name"], g["score"], g["ratio"], g["pose"][0], g["pose"][1], math.degrees(g["pose"][2])))

    def refresh_goals(self):
        """A mark found with a poor fit (e.g. partly hidden by the object at the start): look at it again now that the
        object has moved, and keep the new fit if it is better."""
        self.goal_refreshed = True
        try:
            v = self.look()
            cands = mark_candidates(self.r, v)
            goals = register_mark(v, self.tpl, self.H, cands)
            g0 = self.goals[0]["pose"]
            goals = [g for g in goals if math.hypot(g["pose"][0] - g0[0], g["pose"][1] - g0[1]) < 30.0]
            if goals and goals[0]["score"] > self.goal_score + 0.03:
                print("  mark seen better now: score %.3f -> %.3f" % (self.goal_score, goals[0]["score"]))
                self.set_goals(goals)
                self.blocked_cache = {}
        except Exception as e:
            print("  goal refresh failed", repr(e))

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
            if sc >= 0.65 and (kf >= 0.6 or (kf >= 0.45 and sc >= 0.85)):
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
            for k in range(6):
                try:
                    self.r.wait(0.12 if k == 0 else 0.25)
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
        return pose, sc

    # ---- contact bias (how much later than predicted the pusher meets the object): a common part, a part for each
    # way of pushing (which face or edge of the fingers leads), and a part along the push direction (a small offset
    # of the whole perception)
    def bias_key(self, kind, a, c, u):
        if kind == "downF":
            return "F"
        b = np.cross(np.asarray(a, dtype=float), np.asarray(c, dtype=float))
        s = float(b[0] * u[0] + b[1] * u[1])
        return kind + ("+" if s >= 0 else "-")

    def bias(self, u, key):
        # prior: in the target, the outer finger face met objects ~5 mm earlier than this model of the fingers
        # (practice ~1-2 mm): start in between
        prior = {"F": -2.5}
        if not self.bias_hist:
            lb = self.bias_lb.get(key)
            v = prior.get(key, 0.0)
            return float(max(v, lb) if lb is not None else v)
        hist = self.bias_hist[-14:]
        keys = sorted(set([h[1] for h in hist] + [key]))
        nk = len(keys)
        A = []
        b = []
        for (uu, kk, bo, w) in hist:
            sw = math.sqrt(w)
            row = [sw] + [sw if kk == k else 0.0 for k in keys] + [sw * uu[0], sw * uu[1]]
            A.append(row)
            b.append(sw * (bo - prior.get(kk, 0.0)))
        A = np.array(A)
        b = np.array(b)
        lam = np.diag([1.5] + [3.0] * nk + [3.0, 3.0])
        try:
            p = np.linalg.solve(A.T @ A + lam, A.T @ b)
        except Exception:
            return 0.0
        v = p[0] + p[1 + keys.index(key)] + p[1 + nk] * u[0] + p[2 + nk] * u[1] + prior.get(key, 0.0)
        # a push that went past the expected contact without moving the object is a hard lower bound
        lb = self.bias_lb.get(key)
        if lb is not None:
            v = max(v, lb)
        return float(np.clip(v, -8.0, 10.0))

    # ---- planning
    def arm_state(self):
        cur = {}
        for arm in ("left", "right"):
            try:
                p, st = self.tcp(arm)
                cur[arm] = (p, np.array(st["approach_dir"], dtype=float), np.array(st["closing_dir"], dtype=float))
            except Exception:
                cur[arm] = (np.array(PARKS[arm][0]), DOWN.copy(), np.array([0.0, 1.0, 0.0]))
        return cur

    def candidate_cfgs(self, Pc, u, travel, cur):
        """Feasible (arm, configuration) choices for a push at the contact point Pc along u."""
        u3 = np.array([u[0], u[1], 0.0])
        l3 = np.array([-u[1], u[0], 0.0])
        lat = l3[:2]
        out = []
        for arm in ("left", "right"):
            base = BASES[arm]
            rd = unit(np.asarray(Pc) - base)
            cc = cur[arm][2]
            fams = {}
            for i, (kind, tilt, a, c) in enumerate(LCFGS):
                g = self.geo.get(i)
                if g is None:
                    continue
                aw = a[0] * u3 + a[1] * l3 + a[2] * np.array([0, 0, 1.0])
                cw = c[0] * u3 + c[1] * l3 + c[2] * np.array([0, 0, 1.0])
                if tilt > 0:
                    tdir = unit(np.array([aw[0], aw[1]]))
                    outward = float(tdir @ rd)
                    if outward < 0.7:
                        continue
                    rmax = 495.0 + (tilt / 45.0) * 150.0 * min(1.0, outward)
                    rmin = 260.0
                    rwin = (82.0, 262.0)
                else:
                    rmax = 482.0
                    rmin = 170.0
                    rwin = (100.0, 250.0)
                touch = np.asarray(Pc) - g["d"] * u - g["lc"] * lat
                s0 = touch - GAP * u
                if arm == "left" and max(s0[0], touch[0]) > XLIM:
                    continue
                if arm == "right" and min(s0[0], touch[0]) < -XLIM:
                    continue
                r0 = float(np.linalg.norm(s0 - base))
                rt = float(np.linalg.norm(touch - base))
                if min(r0, rt) < rmin or max(r0, rt) > rmax:
                    continue
                if not roll_ok(cw, base, (s0, touch), rwin):
                    continue
                blocked = False
                for bb in self.bad:
                    if bb[0] == arm and bb[1] == kind and bb[2] == tilt and \
                            math.hypot(bb[3] - s0[0], bb[4] - s0[1]) < 30.0 and abs(bb[5] - math.atan2(u[1], u[0])) < 0.5:
                        blocked = True
                        break
                if blocked:
                    continue
                key = (kind, tilt)
                score = float(cw @ cc)   # the wrist keeps the closing direction's sign nearer to the current one
                if key not in fams or score > fams[key][0]:
                    fams[key] = (score, dict(arm=arm, kind=kind, tilt=tilt, idx=i, a=aw, c=cw, z=g["tcpz"],
                                             d=g["d"], lc=g["lc"], span=g["span"], foot=g["foot"], s0=s0,
                                             rmax=rmax, rmin=rmin, rwin=rwin, slope=g["slope"]))
            order = ("downF", "downB", "fwd")
            for kind in order:
                for tilt in (0.0, 30.0, 45.0):
                    if (kind, tilt) in fams:
                        out.append(fams[(kind, tilt)][1])
        return out

    def clear_at(self, cfg, P0, u, pose):
        lat = np.array([-u[1], u[0]])
        f = cfg["foot"]
        pts = np.asarray(P0)[None, :] + f[:, 0:1] * u[None, :] + f[:, 1:2] * lat[None, :]
        return not self.tpl.inside_world(pts, pose, dil=CLEAR_MARGIN).any()

    def time_est(self, cfg, D, cur):
        arm = cfg["arm"]
        other = "right" if arm == "left" else "left"
        t = 0.0
        if self.mode[other] == "free":
            t += 1.2
        p, a, c = cur[arm]
        if not self.closed[arm]:
            t += 0.9
        dist = float(np.linalg.norm(np.asarray(cfg["s0"]) - p[:2])) + abs(p[2] - self.zclear(cfg["z"]))
        ang = max(ang_between(a, cfg["a"]), min(ang_between(c, cfg["c"]), ang_between(-np.asarray(c), cfg["c"])))
        t += max(dist / 230.0, ang / 85.0) + 0.7
        t += D / 50.0 * (1.6 if self.heavy >= 2 else 1.0)
        if cfg["tilt"] > 0:
            t += 1.0
        # slanted faces at the rim: prefer the straighter ones (much more so once a push has ridden up)
        t += (12.0 if self.slant_avoid else 4.0) * max(0.0, cfg.get("slope", 0.0) - 0.12)
        return t

    def blocked_dirs(self, goal):
        """Push directions in which the object could not be pushed once it lies on the goal (out of reach or
        blocked): an overshoot that would need such a push to undo is (nearly) unrecoverable."""
        key = (round(float(goal[0]), 1), round(float(goal[1]), 1), round(float(goal[2]), 3))
        if key in self.blocked_cache:
            return self.blocked_cache[key]
        tpl = self.tpl
        R = rot2(goal[2])
        c = np.array([goal[0], goal[1]])
        cur = self.arm_state()
        out = []
        for k in range(16):
            ang = 2.0 * math.pi * k / 16.0
            u = np.array([math.cos(ang), math.sin(ang)])
            ok = False
            for (b, n) in tpl.samples[::2]:
                un = -(R @ n)
                if float(un @ u) < 0.75:
                    continue
                bw = c + R @ b
                cfgs = self.candidate_cfgs(bw, u, GAP + 20.0, cur)
                P0 = bw - GAP * u
                for cf in cfgs:
                    if self.clear_at(cf, P0, u, goal) and self.feasible_end(cf, GAP + 15.0, u):
                        ok = True
                        break
                if ok:
                    break
            if not ok:
                out.append(u)
        self.blocked_cache[key] = out
        if out:
            print("  at the goal the object could not be pushed towards %s deg" % (
                [int(round(math.degrees(math.atan2(v[1], v[0])))) for v in out]))
        return out

    def overshoot_pen(self, xs, ys, goal):
        """Squared length of the part of a displacement from the goal that no feasible push could undo."""
        bl = self.blocked_dirs(goal)
        if not bl:
            return np.zeros_like(np.asarray(xs, dtype=float))
        dx = np.asarray(xs, dtype=float) - goal[0]
        dy = np.asarray(ys, dtype=float) - goal[1]
        pen = np.zeros_like(dx)
        for u in bl:
            pen = np.maximum(pen, np.maximum(0.0, -(dx * u[0] + dy * u[1])))
        return pen ** 2

    def perr(self, pose, goal):
        e = pose_err(self.tpl, pose, goal)
        p = float(self.overshoot_pen([pose[0]], [pose[1]], goal)[0])
        return math.sqrt(e * e + 8.0 * p)

    def feasible_end(self, cf, Dj, u):
        s1 = cf["s0"] + Dj * u
        r1 = float(np.linalg.norm(s1 - BASES[cf["arm"]]))
        if r1 > cf["rmax"] or r1 < cf["rmin"]:
            return False
        if not roll_ok(cf["c"], BASES[cf["arm"]], (s1,), cf["rwin"]):
            return False
        if cf["arm"] == "left" and s1[0] > XLIM:
            return False
        if cf["arm"] == "right" and s1[0] < -XLIM:
            return False
        return True

    def plan(self, pose, goal, depth=0):
        best = self.plan1(pose, goal, depth)
        if best is not None or depth > 0:
            return best
        # no single push helps: look two pushes ahead
        pool = self.pool
        if not pool:
            return None
        t0 = time.time()
        E0 = self.perr(pose, goal)
        pool.sort(key=lambda d: d["pe"])
        picked = []
        for cd in pool:
            if cd["pe"] > 1.5 * E0 + 3.0:
                break
            if any(math.hypot(cd["P0"][0] - p["P0"][0], cd["P0"][1] - p["P0"][1]) < 12.0 and
                   float(cd["u"] @ p["u"]) > 0.9 for p in picked):
                continue
            picked.append(cd)
            if len(picked) >= 8:
                break
        res = None
        for cd in picked:
            nxt = self.plan1(cd["pred"], goal, 1, stride=2)
            if nxt is None:
                continue
            sc = nxt["pe"] + 0.1 * cd["pe"]
            if res is None or sc < res[0]:
                res = (sc, cd, nxt["pe"])
        print("  look-ahead over %d first pushes (%.1f s)%s" % (
            len(picked), time.time() - t0, "" if res is None else ": second push to %.1f" % res[2]))
        if res is None or res[2] > 0.95 * E0:
            return None
        return res[1]

    def plan1(self, pose, goal, depth=0, stride=1):
        t0 = time.time()
        tpl = self.tpl
        E0 = self.perr(pose, goal)
        if depth == 0:
            self.pool = []
        R = rot2(pose[2])
        c = np.array([pose[0], pose[1]])
        gvec = np.array([goal[0] - pose[0], goal[1] - pose[1]])
        gd = float(np.linalg.norm(gvec))
        rot_mm = ROT_W * tpl.rho * abs(wrap(goal[2] - pose[2]))
        travel = GAP + min(self.maxpost, 1.3 * E0 + 12.0)
        wt = 0.03 * E0 + 0.12
        step = 2.0 if E0 > 40.0 else 1.0
        fine = E0 < 25.0
        cur = self.arm_state()
        dirs = (0.0, -22.0, 22.0)
        cands = []
        nsim = 0
        for (b, n) in tpl.samples[::stride]:
            bw = c + R @ b
            un = -(R @ n)
            for dang in dirs:
                u = rot2(math.radians(dang)) @ un
                if rot_mm < 0.3 * E0 and gd > 1e-6 and float(u @ gvec) / gd < 0.2:
                    continue
                cfgs = self.candidate_cfgs(bw, u, travel, cur)
                if not cfgs:
                    continue
                P0 = bw - GAP * u
                opts = [cf for cf in cfgs if self.clear_at(cf, P0, u, pose)]
                if not opts:
                    continue
                nsim += 1
                kc, recs = simulate(tpl, pose, P0, u, (-4.0, 4.0), travel, step=step, cscale=self.cscale)
                if kc is None or not recs:
                    continue
                arr = np.array(recs)
                dx = arr[:, 1] - goal[0]
                dy = arr[:, 2] - goal[1]
                da = (arr[:, 3] - goal[2] + math.pi) % (2.0 * math.pi) - math.pi
                errs = np.sqrt(dx * dx + dy * dy + (ROT_W * tpl.rho * da) ** 2
                               + 8.0 * self.overshoot_pen(arr[:, 1], arr[:, 2], goal))
                keff = arr[:, 0] - kc
                if depth == 0:
                    # first moves for a look-ahead, should no single push help
                    for post in sorted(set([max(1.5, 0.6 * E0), max(3.0, 1.2 * E0), 15.0, 35.0, 60.0])):
                        jj = int(np.searchsorted(arr[:, 0], kc + post))
                        if jj >= len(arr) or keff[min(jj, len(arr) - 1)] < 0.4:
                            continue
                        Dl = float(arr[jj, 0])
                        for cf in opts:
                            if self.feasible_end(cf, Dl, u):
                                self.pool.append(dict(score=0.0, pe=float(errs[jj]), cfg=cf, P0=P0, u=u, kc=kc,
                                                      ktot=Dl, recs=arr, E0=E0, pred=arr[jj, 1:4].copy()))
                                break
                j = int(np.argmin(errs + 0.01 * keff))
                if keff[j] < 0.4:
                    continue
                pe = float(errs[j])
                if pe > 0.97 * E0 - 0.05:
                    continue
                Dj = float(arr[j, 0])
                for cf in opts:
                    if not self.feasible_end(cf, Dj, u):
                        continue
                    tt = self.time_est(cf, Dj, cur)
                    cands.append(dict(score=pe + wt * tt, pe=pe, cfg=cf, P0=P0, u=u, kc=kc, ktot=Dj, recs=arr, E0=E0))
                    break
        cands.sort(key=lambda d: d["score"])
        if depth > 0:
            return cands[0] if cands else None
        if fine and cands:
            # robust choice: re-evaluate the best few under other friction distributions
            top = cands[:12]
            for cd in top:
                post = cd["ktot"] - cd["kc"]
                es = [cd["pe"]]
                for cs in (0.5, 2.0):
                    kc2, rec2 = simulate(tpl, pose, cd["P0"], cd["u"], (-4.0, 4.0), cd["ktot"] + 0.5, step=step,
                                         cscale=cs * self.cscale)
                    if kc2 is None or not rec2:
                        es.append(E0)
                        continue
                    st = interp_rec(np.array(rec2), kc2, post)
                    es.append(self.perr(st, goal))
                cd["rob"] = float(np.mean(es))
                cd["score"] = cd["rob"] + (cd["score"] - cd["pe"])
            top.sort(key=lambda d: d["score"])
            cands = top
        print("  planned over %d pushes, %d candidates (%.1f s)" % (nsim, len(cands), time.time() - t0))
        return cands[0] if cands else None

    # ---- execution
    def climbed(self, arm, z):
        """The fingers were pushed up the object's side (riding onto its edge): stop at once."""
        try:
            p, st = self.tcp(arm)
        except Exception:
            return False
        if p[2] > z + 1.5:
            print("  fingers pushed up to z %.1f (push height %.1f): stopping this push" % (p[2], z))
            return True
        return False

    def chunk_push(self, arm, tcp0, u, pos, D, z, a, c, step=2.0):
        n = 0
        while pos < D - 0.3 and n < 80:
            n += 1
            if self.tleft() < self.reserve() + 1.0:
                break
            nxt = min(D, pos + step)
            q = tcp0 + nxt * u
            r = self.mv(arm, (q[0], q[1], z), a, c)
            pos = nxt
            if self.climbed(arm, z):
                return "climbed"
            if "short" in str(r.get("why", "")):
                print("  push held up")
                break
        return "ok"

    def mark_bad(self, cfg, u):
        s0 = cfg["s0"]
        self.bad.append((cfg["arm"], cfg["kind"], cfg["tilt"], s0[0], s0[1], math.atan2(u[1], u[0])))

    def pried(self, arm):
        """True if something is between the closed fingers (they were forced apart): get out of there."""
        try:
            st = self.r.state(arm)
        except Exception:
            return False
        if float(st.get("opening_mm", 0.0)) > 5.0:
            print("  fingers forced apart (%.1f mm): backing off" % float(st["opening_mm"]))
            return True
        return False

    def back_off(self, arm, zup):
        p, st = self.tcp(arm)
        self.mv(arm, (p[0], p[1], max(p[2] + 15.0, zup)), st["approach_dir"], st["closing_dir"])
        try:
            self.r.set_gripper(arm, 0.0)
        except Exception:
            pass

    def execute(self, plan, D, kce):
        """Push (D: travel from the start point, kce: travel to the expected contact).
        Returns 'ok', 'refused' (the object was not touched; replan) or 'disturbed' (look again first)."""
        cfg = plan["cfg"]
        arm = cfg["arm"]
        u = np.asarray(plan["u"], dtype=float)
        a, c, z = cfg["a"], cfg["c"], cfg["z"]
        ztr = self.zclear(z)
        tcp0 = cfg["s0"]
        self.activate(arm)
        p, st = self.tcp(arm)
        ang = max(ang_between(st["approach_dir"], a),
                  min(ang_between(st["closing_dir"], c), ang_between(-np.asarray(st["closing_dir"]), c)))
        zt = ztr + (25.0 if ang > 30.0 else 0.0)
        if p[2] < zt - 3.0:
            self.mv(arm, (p[0], p[1], zt), st["approach_dir"], st["closing_dir"])
            p, st = self.tcp(arm)
        direct = ang <= 30.0 and cfg["tilt"] == 0 and roll_ok(c, BASES[arm], (p[:2], tcp0), (90.0, 258.0))
        if not direct:
            # turn where the arm is to a closing direction that stays mid-range along the way, go straight across,
            # then turn to the pushing orientation there (no joint-space swings over the object)
            cm = self.inward(arm, p, tcp0)
            r1 = self.mv(arm, (p[0], p[1], max(p[2], zt)), DOWN, cm)
            if not r1.get("moved", False):
                print("  turn refused:", r1.get("why", ""))
            r1 = self.mv(arm, (tcp0[0], tcp0[1], zt), DOWN, cm)
            if not r1.get("moved", False):
                print("  transit refused:", r1.get("why", ""))
                self.mark_bad(cfg, u)
                return "refused"
            if "short" in str(r1.get("why", "")):
                print("  transit held up:", r1.get("why", ""))
                self.mode[arm] = "free"
                self.back_off(arm, zt + 20.0)
                return "disturbed"
        r = self.mv(arm, (tcp0[0], tcp0[1], zt), a, c)
        if not r.get("moved", False):
            print("  transit refused:", r.get("why", ""))
            self.mark_bad(cfg, u)
            return "refused"
        if "short" in str(r.get("why", "")):
            print("  transit held up:", r.get("why", ""))
            self.mode[arm] = "free"
            self.back_off(arm, zt + 20.0)
            return "disturbed"
        self.mode[arm] = "free"
        if zt > ztr + 1.0:
            self.mv(arm, (tcp0[0], tcp0[1], ztr), a, c)
        r = self.mv(arm, (tcp0[0], tcp0[1], z), a, c)
        held = False
        if r.get("moved", False) and r.get("done", False):
            p, st = self.tcp(arm)
            # the fingers did not get all the way down (or were pushed aside): they are on the object's edge
            if p[2] > z + 1.0 or math.hypot(p[0] - tcp0[0], p[1] - tcp0[1]) > 1.0:
                held = True
                r = dict(r)
                r["why"] = "held up at z %.1f (%.1f mm aside)" % (p[2], math.hypot(p[0] - tcp0[0], p[1] - tcp0[1]))
        if held or not r.get("moved", False) or not r.get("done", False) or self.pried(arm):
            print("  descent failed:", r.get("why", ""))
            self.mark_bad(cfg, u)
            self.back_off(arm, ztr)
            return "disturbed" if r.get("moved", False) else "refused"
        # the wrist may hold the closing direction the other way round: correct the push for the actual geometry
        p, st = self.tcp(arm)
        cact = np.array(st["closing_dir"], dtype=float)
        key0 = self.bias_key(cfg["kind"], a, c, u)
        self.last_dgeo = 0.0
        if float(cact @ c) < 0:
            l3 = np.array([-u[1], u[0], 0.0])
            u3 = np.array([u[0], u[1], 0.0])
            cl = np.array([float(cact @ u3), float(cact @ l3), float(cact[2])])
            al = np.array([float(a @ u3), float(a @ l3), float(a[2])])
            g2 = cfg_geom(al, cl, max(8.0, self.H - 0.8))
            if g2 is not None:
                dgeo = g2["d"] - cfg["d"]
                self.last_dgeo = dgeo
                key1 = self.bias_key(cfg["kind"], a, cact, u)
                dd = dgeo - (self.bias(u, key1) - self.bias(u, key0))
                if abs(dd) > 0.2:
                    print("  closing held the other way: face %.1f mm further (geometry %.1f), push adjusted" % (
                        dd, dgeo))
                    D = D - dd
                    kce = kce - dd
            c = cact
        self.last_kce = kce
        self.last_key = self.bias_key(cfg["kind"], a, c, u)
        end = tcp0 + D * u
        gentle = plan.get("gentle", False)
        climb = False
        if gentle:
            # small corrections: at 5 cm/s to a few mm before the expected contact, then 1 mm steps, so that a
            # light or slippery object is not knocked further than pushed
            pre = max(0.0, min(kce - 6.0, D - 1.0))
            pos = 0.0
            if pre > 0.5:
                q = tcp0 + pre * u
                r = self.mv(arm, (q[0], q[1], z), a, c, True)
                if not r.get("moved", False):
                    print("  push refused:", r.get("why", ""))
                    self.mark_bad(cfg, u)
                    self.mv(arm, (tcp0[0], tcp0[1], ztr), a, c)
                    return "refused"
                p, st = self.tcp(arm)
                pos = max(0.0, float((p[:2] - tcp0) @ u))
                climb = self.climbed(arm, z)
            if not climb:
                climb = self.chunk_push(arm, tcp0, u, pos, D, z, a, c, step=1.0) == "climbed"
        elif self.heavy < 2:
            r = self.mv(arm, (end[0], end[1], z), a, c, True)
            if not r.get("moved", False):
                print("  push refused:", r.get("why", ""))
                self.mark_bad(cfg, u)
                self.mv(arm, (tcp0[0], tcp0[1], ztr), a, c)
                return "refused"
            p, st = self.tcp(arm)
            prog = float((p[:2] - tcp0) @ u)
            climb = self.climbed(arm, z)
            if not climb and prog < D - 1.5 and "contact" in str(r.get("why", "")):
                print("  stopped on contact at %.1f of %.1f mm: pushing in steps" % (prog, D))
                if prog < kce + 6.0:
                    self.heavy += 1
                climb = self.chunk_push(arm, tcp0, u, max(0.0, prog), D, z, a, c) == "climbed"
            elif not climb:
                self.heavy = 0
        else:
            # heavy: quickly to a little before the expected contact, then in small steps
            pre = max(0.0, min(kce - 5.0, D - 2.0))
            if pre > 0.5:
                q = tcp0 + pre * u
                r = self.mv(arm, (q[0], q[1], z), a, c)
                if not r.get("moved", False):
                    print("  push refused:", r.get("why", ""))
                    self.mark_bad(cfg, u)
                    self.mv(arm, (tcp0[0], tcp0[1], ztr), a, c)
                    return "refused"
                climb = self.climbed(arm, z)
            else:
                pre = 0.0
            if not climb:
                climb = self.chunk_push(arm, tcp0, u, pre, D, z, a, c) == "climbed"
        if climb:
            # slide back off the edge at the height the fingers are at, then up; this way of pushing is not used here
            p, st = self.tcp(arm)
            self.last_travel = None
            bk = p[:2] - 6.0 * u
            self.mv(arm, (bk[0], bk[1], p[2] + 1.5), a, c)
            self.mv(arm, (bk[0], bk[1], ztr + 10.0), a, c)
            self.mark_bad(cfg, u)
            self.slant_avoid = True
            return "disturbed"
        p, st = self.tcp(arm)
        self.last_travel = float((p[:2] - tcp0) @ u)
        bk = p[:2] - 4.0 * u
        self.mv(arm, (bk[0], bk[1], z + 1.5), a, c)
        self.mv(arm, (bk[0], bk[1], ztr), a, c)
        if self.pried(arm):
            self.back_off(arm, ztr + 20.0)
        self.clear_view(arm, plan.get("pred_pose"))
        return "ok"

    def clear_view(self, arm, obj):
        """If the gripper hangs between the head camera and the object, slide it sideways out of the way (cheaper
        than parking it and coming back)."""
        try:
            if obj is None:
                obj = self.pose
            p, st = self.tcp(arm)
            cam = np.array([0.0, -410.0])
            co = np.asarray(obj[:2], dtype=float)
            d = unit(co - cam)
            n = np.array([-d[1], d[0]])
            rel = p[:2] - cam
            s = float(rel @ d)
            l = float(rel @ n)
            so = float(np.linalg.norm(co - cam))
            need = self.tpl.rmax + 95.0
            if s > so + self.tpl.rmax + 20.0 or abs(l) >= need:
                return
            side = 1.0 if (BASES[arm] - cam) @ n > 0 else -1.0
            if abs(l) > 20.0 and np.sign(l) != side:
                side = float(np.sign(l))
            q = p[:2] + (side * need - l) * n
            zq = max(p[2], (self.H if self.H is not None else 30.0) + 60.0)
            if arm == "left" and q[0] > XLIM + 60.0:
                return
            if arm == "right" and q[0] < -XLIM - 60.0:
                return
            if abs(float(st["approach_dir"][2])) > 0.95 and \
                    not roll_ok(st["closing_dir"], BASES[arm], (p[:2], q), (85.0, 262.0)):
                return
            if float(np.linalg.norm(q - BASES[arm])) > 500.0:
                return
            r = self.mv(arm, (q[0], q[1], zq), st["approach_dir"], st["closing_dir"])
            if not r.get("moved", False) or r.get("curved", False):
                print("  clearing the view: move %s" % ("refused" if not r.get("moved", False) else "curved"))
        except Exception as e:
            print("  clear view failed", repr(e))

    # ---- main loop
    def loop(self):
        fails = 0
        for it in range(80):
            tl = self.tleft()
            if tl < self.reserve() + 6.0:
                print("time is short: stopping")
                break
            goal = self.pick_goal(self.pose)
            cov = coverage(self.tpl, self.pose, goal)
            E0 = pose_err(self.tpl, self.pose, goal)
            et = math.hypot(self.pose[0] - goal[0], self.pose[1] - goal[1])
            er = abs(math.degrees(wrap(self.pose[2] - goal[2])))
            # the estimates of object and mark are each good to ~1 mm: aim well inside the 95 % while time allows
            if tl > 30.0:
                c1, e1, r1 = 0.978, 1.5, 1.4
            elif tl > 18.0:
                c1, e1, r1 = 0.97, 2.2, 2.0
            else:
                c1, e1, r1 = 0.96, 4.0, 3.0
            print("t=%.1f pose (%.1f, %.1f, %.1f) goal (%.1f, %.1f, %.1f) err %.2f mm cov %.3f  [slide %.2f]" % (
                100.0 - tl, self.pose[0], self.pose[1], math.degrees(self.pose[2]),
                goal[0], goal[1], math.degrees(goal[2]), E0, cov, self.gslide))
            if (cov >= c1 and et <= e1 and er <= r1) or cov >= 0.995:
                break
            # good enough and the fine pushes no longer make it better (each one risks making it worse): stop
            if E0 < self.best_err - 0.3:
                self.best_err = E0
                self.stall = 0
            else:
                self.stall += 1
            if cov >= 0.965 and et <= 1.2 and er <= 1.0 and (self.stall >= 3 or tl < 45.0):
                print("  good enough and not improving: stopping")
                break
            plan = self.plan(self.pose, goal)
            if plan is None:
                print("no useful push found")
                break
            u = np.asarray(plan["u"], dtype=float)
            cfg = dict(plan["cfg"])
            plan["cfg"] = cfg
            bu = self.bias(u, self.bias_key(cfg["kind"], cfg["a"], cfg["c"], u))
            f = 0.85 if E0 < 15.0 else 1.0
            gentle = plan.get("E0", E0) < (30.0 if self.gslide > 1.12 else 15.0)
            plan["gentle"] = gentle
            # a stepped (gentle) push carries the object along without knocking it further: no slide factor
            post = max(0.6, (plan["ktot"] - plan["kc"]) * f / (1.0 if gentle else self.gslide))
            kce = plan["kc"] + bu
            if kce < 5.0:
                # the fingers would come down too close to where the object is met: start further back
                extra = 5.0 - kce
                cfg["s0"] = np.asarray(cfg["s0"], dtype=float) - extra * u
                plan["P0"] = np.asarray(plan["P0"], dtype=float) - extra * u
                plan["kc"] = plan["kc"] + extra
                plan["recs"] = plan["recs"].copy()
                plan["recs"][:, 0] += extra
                kce += extra
            D = kce + post
            recs = plan["recs"]
            pred = interp_rec(recs, plan["kc"], post * (1.0 if gentle else self.gslide)).copy()
            plan["pred_pose"] = pred
            print("  push %s %s%.0f u=(%.2f, %.2f) D=%.1f contact at %.1f%+.1f predicted err %.2f -> (%.1f, %.1f, %.1f)" % (
                cfg["arm"], cfg["kind"], cfg["tilt"], u[0], u[1], D, plan["kc"], bu, plan["pe"],
                pred[0], pred[1], math.degrees(pred[2])))
            old = self.pose.copy()
            self.last_travel = None
            self.last_key = "F"
            res = self.execute(plan, D, kce)
            if res != "ok":
                fails += 1
                if fails > 10:
                    break
                if res == "disturbed":
                    pose, sc = self.observe(self.pose)
                    if sc >= 0.5:
                        self.pose = pose
                continue
            pose, sc = self.observe(pred)
            if sc < 0.5:
                print("  object not found after push; using prediction")
                self.pose = pred
                continue
            self.learn(plan, old, pose, pred, bu)
            self.pose = pose
            if not self.goal_refreshed and self.goal_score < 0.85:
                self.refresh_goals()

    def learn(self, plan, old, new, pred, bu):
        """Update the contact bias and the slide factor from what the push did."""
        u = np.asarray(plan["u"], dtype=float)
        lat = np.array([-u[1], u[0]])
        # the predicted contact for the geometry the fingers actually had (the wrist may have held the closing
        # direction the other way round), and the contact that was expected with the learned bias
        kc = plan["kc"] - self.last_dgeo
        kce = self.last_kce
        bu = kce - kc
        trav = self.last_travel
        if trav is None:
            return
        # the point of the object that the pusher was to meet (body-fixed), before and after
        Xc = np.asarray(plan["P0"]) + plan["kc"] * u
        Rold = rot2(old[2])
        Rnew = rot2(new[2])
        bl = Rold.T @ (Xc - old[:2])
        Xn = new[:2] + Rnew @ bl
        disp = float((Xn - Xc) @ u)
        post_cmd = trav - kc - bu
        moved = math.hypot(new[0] - old[0], new[1] - old[1]) + self.tpl.rho * abs(wrap(new[2] - old[2]))
        key = self.last_key
        if moved < 0.5:
            self.nomove += 1
        else:
            self.nomove = 0
        if moved < 0.5 and (trav > kce + 0.5 or self.nomove >= 2):
            # the pusher did not reach the object at all: the contact is later than where the push ended
            bo = trav - kc + (1.0 if self.nomove < 3 else 3.0)
            self.bias_hist.append((u, key, bo, 2.0))
            self.bias_lb[key] = max(self.bias_lb.get(key, -99.0), bo)
            print("  push did not reach the object: contact (%s) at least %.1f mm later" % (key, bo))
            return
        if key in self.bias_lb:
            self.bias_lb[key] -= 1.0
        # how much the object turned compared with the model: adapt the model's resistance to turning
        dpr = wrap(pred[2] - old[2])
        dob = wrap(new[2] - old[2])
        if abs(dpr) > math.radians(4.0):
            rg = dob / dpr
            rg = float(np.clip(rg, 0.12, 4.0))
            wgt = min(1.0, abs(dpr) / math.radians(12.0))
            self.cscale = float(np.clip(self.cscale * math.exp(-0.6 * wgt * math.log(rg)), 0.7, 8.0))
        # trust region on the push length: shrink when the prediction missed badly, grow when it was good
        pm = math.hypot(pred[0] - old[0], pred[1] - old[1]) + self.tpl.rho * abs(dpr)
        miss = pose_err(self.tpl, new, pred, 1.0)
        if pm > 8.0:
            if miss > 0.5 * pm:
                self.maxpost = max(25.0, 0.7 * self.maxpost)
            elif miss < 0.25 * pm:
                self.maxpost = min(120.0, 1.25 * self.maxpost)
        print("  turned %.1f deg (model %.1f): turning scale %.2f; missed by %.1f of %.1f: max push %.0f" % (
            math.degrees(dob), math.degrees(dpr), self.cscale, miss, pm, self.maxpost))
        gentle = plan.get("gentle", False)
        if not gentle and post_cmd > 14.0:
            # fast long pushes: how much further than pushed the object goes (beyond the contact as now estimated)
            ratio = disp / max(1.0, trav - kc - bu)
            self.gslide = float(np.clip(0.6 * self.gslide + 0.4 * ratio, 0.7, 3.0))
        if disp > 0.3 and (gentle or post_cmd < 25.0):
            g = 1.0 if gentle else max(1.0, self.gslide)
            bo = (trav - kc) - disp / g
            self.bias_hist.append((u, key, float(np.clip(bo, -9.0, 12.0)), 1.0 if gentle else 0.6))
        print("  contact point moved %.1f mm along the push for %.1f mm of travel past the predicted contact;"
              " bias (%s) now %.1f" % (disp, trav - kc, key, self.bias(u, key)))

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


PTEST = False   # practice-only switch: perception accuracy test (never set in a submitted version)


def perception_test(robot):
    rn = Runner(robot)
    rn.move_away("left")
    rn.move_away("right")
    fr = robot.look(["head"])
    for conv in ("raw", "cal"):
        if conv == "cal":
            calibrate_head(fr["head"])
        else:
            CAL.update(ok=False, su=0.0, sv=0.0, dd=0.0, cu=0.0, cv=0.0)
        v = View(fr["head"])
        for tol in (2.5, 0.8):
            ZTOL["top"] = tol
            det = detect_object(v)
            if det is None:
                print("PT %s tol %.1f: no object" % (conv, tol))
                continue
            tpl, Hobj, nocc, occx = det
            cands = mark_candidates(robot, v)
            goals = register_mark(v, tpl, Hobj, cands)
            g = goals[0] if goals else None
            print("PT %s tol %.1f: object (%.2f, %.2f) H %.2f area %.0f | goal %s" % (
                conv, tol, tpl.cx, tpl.cy, Hobj, tpl.area,
                "none" if g is None else "(%.2f, %.2f, %.2f) %s %.3f" % (g["pose"][0], g["pose"][1],
                                                                       math.degrees(g["pose"][2]), g["name"],
                                                                       g["score"])))
            if g is not None:
                for gg in goals[:4]:
                    rg = refine_goal(v, tpl, Hobj, gg["pose"])
                    if rg is not None:
                        print("PT    %s (%.2f, %.2f, %.2f) %.3f -> refined (%.2f, %.2f, %.2f) %.3f ratio %.2f" % (
                            gg["name"], gg["pose"][0], gg["pose"][1], math.degrees(gg["pose"][2]), gg["score"],
                            rg[0][0], rg[0][1], math.degrees(rg[0][2]), rg[1], rg[2]))


def run(robot, task):
    CAL.update(ok=False, su=0.0, sv=0.0, dd=0.0, cu=0.0, cv=0.0)
    if PTEST:
        perception_test(robot)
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
            if cov is None or cov >= 0.97:
                break
    try:
        rn.finish_all()
    except Exception as e:
        print("final finish error", repr(e))
