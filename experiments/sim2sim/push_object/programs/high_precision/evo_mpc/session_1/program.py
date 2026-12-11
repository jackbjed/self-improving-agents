import math
import time
import numpy as np
import cv2

# ---------------------------------------------------------------- constants
G = 1.0                 # grid resolution, mm per cell
TIP_Z = 5.0             # fingertip height above the table while pushing
GAP = 8.0               # free travel of the pusher before contact
CLEAR = 6.0             # clearance of the pusher's footprint from the object when it is lowered
TRANSIT_CLEAR = 30.0    # fingertips above the object's top in transit
MU_C = 0.45             # finger-object friction (assumed)
XLIM = 120.0            # left arm works at x <= XLIM, right arm at x >= -XLIM
LAMBDA_T = 0.8          # mm of pose error worth one second of robot time
BASES = {"left": np.array([-300.0, -450.0]), "right": np.array([300.0, -450.0])}
PARKS = {"left": [(-380.0, -320.0, 260.0), (-300.0, -260.0, 230.0)],
         "right": [(380.0, -320.0, 260.0), (300.0, -260.0, 230.0)]}
DOWN = np.array([0.0, 0.0, -1.0])
SAM_PROMPTS = ["letter", "letter shape", "flat colored shape on the table",
               "sticker", "painted marking on the table", "outline of a letter"]
# closed gripper, fingers down (measured in practice against a fixed box): front of the fingers from the TCP along
# the push, and the half width of the contact face across it
PUSHER = {"B": (9.5, 14.0),    # closing direction along the push
          "A": (14.0, 10.0)}   # closing direction across the push
AIM_UP_DEG = 13.0       # wrist close-ups put their target this far above the image centre
CFACS = (1.0, 1.3, 1.7, 2.2, 2.9, 4.0)   # candidate scales of the push model's limit-surface radius
DEBUG = True            # extra prints and images (practice only)
PROBE = False           # measurement probe instead of the task (practice only)
RESIDUAL = False        # re-fit the goal from mark pixels around the object (shadows fool it: off)
DUAL = False            # a second wrist view from the other side before stopping (no clear gain in practice: off)
RENDER_CHECK = False    # render the world model's object for comparison at the start (debugging only)
WM_CALL_WALL = 14.0     # s of computing a world-model call aims at (its speed is measured call by call)
WM_WALL_SOFT = 300.0    # s of world-model computing after which fewer candidates are simulated
WM_WALL_HARD = 520.0    # ... and after which the world model is no longer used (its budget is 600 s)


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
        return 475.0 + (640.0 - 475.0) * eff / 45.0
    return 640.0 + (710.0 - 640.0) * (eff - 45.0) / 45.0


def yaw_tilt(body):
    """(yaw rad, tilt deg) of a world-model body record."""
    R = None
    if "rot" in body and body["rot"] is not None:
        R = np.asarray(body["rot"], dtype=float).reshape(3, 3)
    elif "quat" in body and body["quat"] is not None:
        w, x, y, z = [float(v) for v in body["quat"]]
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    if R is None:
        return 0.0, 0.0
    yaw = math.atan2(R[1, 0], R[0, 0])
    tilt = math.degrees(math.acos(float(np.clip(R[2, 2], -1.0, 1.0))))
    return yaw, tilt


# ---------------------------------------------------------------- wrist camera mount
def grip_frame(a, c):
    a = unit(a)
    c = np.asarray(c, dtype=float)
    c = unit(c - float(c @ a) * a)
    return np.column_stack([a, c, np.cross(a, c)])


def frame_angle(a1, c1, a2, c2):
    """Turn (deg) between two gripper orientations (the closing sign is free)."""
    R1 = grip_frame(a1, c1)
    best = 180.0
    for s in (1.0, -1.0):
        R2 = grip_frame(a2, s * np.asarray(c2, dtype=float))
        ang = math.degrees(math.acos(float(np.clip((np.trace(R1.T @ R2) - 1.0) / 2.0, -1.0, 1.0))))
        best = min(best, ang)
    return best


def path_cmds(arm, cur_p, cur_a, cur_c, xyz, a, c, zmin=120.0):
    """Commands to go to (xyz, a, c): a big turn is made in place first (a turn and a long move together can
    become a joint-space swing, which once hit the head camera)."""
    cmds = []
    if frame_angle(cur_a, cur_c, a, c) > 40.0:
        z = max(float(cur_p[2]), zmin)
        if z > float(cur_p[2]) + 1.0:
            cmds.append(["move", arm, [float(cur_p[0]), float(cur_p[1]), z], list(map(float, cur_a)),
                         list(map(float, cur_c)), False])
        cmds.append(["move", arm, [float(cur_p[0]), float(cur_p[1]), z], list(map(float, a)),
                     list(map(float, c)), False])
    cmds.append(["move", arm, [float(v) for v in xyz], list(map(float, a)), list(map(float, c)), False])
    return cmds


class Mount:
    """A wrist camera's pose in its gripper's frame (approach, closing, approach x closing)."""
    def __init__(self, frame, st):
        Rg = grip_frame(st["approach_dir"], st["closing_dir"])
        self.e = Rg.T @ (np.asarray(frame.eye, dtype=float).reshape(3) - np.asarray(st["tcp_mm"], dtype=float))
        self.Rl = Rg.T @ np.asarray(frame.R, dtype=float).reshape(3, 3)

    def tcp_for(self, a, c, target, d, up_deg=AIM_UP_DEG):
        """TCP that puts the camera at distance d from target, for gripper orientation (a, c), with the target
        up_deg above the image centre (the closed fingertips hide the image's lower middle)."""
        Rg = grip_frame(a, c)
        ray = unit(np.array([0.0, -math.tan(math.radians(up_deg)), 1.0]))
        zc = Rg @ (self.Rl @ ray)
        eye = np.asarray(target, dtype=float) - d * zc
        return eye - Rg @ self.e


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
        # each camera's depth is a little off (the table seen at z = +0.8 mm by the head, -0.3 by the wrists):
        # heights are measured from the table as this camera sees it
        try:
            with np.errstate(invalid="ignore"):
                zt = self.Z[self.fin & (np.abs(self.Z) < 3.0)]
            self.ztab = float(np.median(zt)) if zt.size > 500 else 0.0
        except Exception:
            self.ztab = 0.0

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
    Hv = Hh + view.ztab    # the top's height as this camera's depth has it
    with np.errstate(invalid="ignore"):
        zp = Pp[:, 2]
        fin = ok & np.isfinite(zp)
        dxy = np.hypot(Pp[:, 0] - pts[:, 0], Pp[:, 1] - pts[:, 1])
        dcell = np.linalg.norm(pts - view.eye[None, :], axis=1)
        # tolerances of a pixel or so: looser ones let the near side face's upper part count as the top,
        # which shifts the footprint towards the camera
        pix = dcell / float(view.f.fx)
        ztol = np.maximum(1.0, 0.6 * pix)
        xytol = np.maximum(1.0, 0.8 * pix)
        ins = fin & (np.abs(zp - Hv) < ztol) & (dxy < xytol)
        dpix = view.dist[v, u]
        occ = fin & (~ins) & (dpix < dcell - 6.0) & (zp > Hv + 3.0)
    known = ok & (~occ)
    shp = (win[3], win[2])
    return (ins & known).reshape(shp), known.reshape(shp), occ.reshape(shp)


SUB = ((-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25))


def obj_cells_soft(view, Hh, win):
    """As obj_cells, with each cell sampled at 4 points: the fraction of it on the object's top (sub-mm fits)."""
    ins_f = None
    known_f = None
    for dx, dy in SUB:
        w2 = (win[0] + dx * G, win[1] + dy * G, win[2], win[3])
        ins, known, occ = obj_cells(view, Hh, w2)
        ins_f = ins.astype(np.float32) if ins_f is None else ins_f + ins
        known_f = known.astype(np.float32) if known_f is None else known_f + known
    return ins_f / len(SUB), known_f / len(SUB)


def table_cells_soft(view, win, pixmask, hobj=None):
    lab_f = None
    known_f = None
    for dx, dy in SUB:
        w2 = (win[0] + dx * G, win[1] + dy * G, win[2], win[3])
        lab, known, robo = table_cells(view, w2, pixmask, hobj)
        lab_f = lab.astype(np.float32) if lab_f is None else lab_f + lab
        known_f = known.astype(np.float32) if known_f is None else known_f + known
    return lab_f / len(SUB), known_f / len(SUB)


def table_cells(view, win, pixmask, hobj=None):
    """Cells on the table plane: label from pixmask where the table is seen there."""
    pts = grid_pts(win, 0.0)
    u, v, ok = view.proj(pts)
    Pp = view.P[v, u]
    zt = view.ztab
    with np.errstate(invalid="ignore"):
        zp = Pp[:, 2] - zt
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
    def __init__(self, mask_win, win, soft=None):
        x0, y0, W, Hh = win
        m = fill_holes(largest_cc(mask_win))
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, disk(1)) > 0
        m = fill_holes(largest_cc(m))
        rows, cols = np.nonzero(m)
        xs = x0 + G * cols
        ys = y0 + G * rows
        self.cx = float(xs.mean())
        self.cy = float(ys.mean())
        mf = m.astype(np.float32)
        if soft is not None:
            # the object's fraction of each cell (sampled 4 times), inside the cleaned region
            reg = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            mf = np.where(m, np.maximum(soft, 0.5), soft * reg).astype(np.float32)
            ww = mf.sum()
            if ww > 0:
                yy, xx = np.mgrid[0:m.shape[0], 0:m.shape[1]]
                self.cx = float(x0 + G * (mf * xx).sum() / ww)
                self.cy = float(y0 + G * (mf * yy).sum() / ww)
        r = np.hypot(xs - self.cx, ys - self.cy)
        S = int(2 * math.ceil(r.max() / G + 25) + 1)
        self.S = S
        self.ct = (S - 1) / 2.0
        tx = (x0 - self.cx) / G + self.ct
        ty = (y0 - self.cy) / G + self.ct
        M = np.float32([[1, 0, tx], [0, 1, ty]])
        self.T = cv2.warpAffine(mf, M, (S, S), flags=cv2.INTER_LINEAR,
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
        self.pts = np.zeros((0, 2))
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

    def make_contour(self, step=6.0):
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
        k = max(2, int(round(3.0 / G)))
        nrms = []
        for i in range(N):
            a = pts[(i - k) % N]
            b = pts[(i + k) % N]
            t = unit(b - a)
            nrm = np.array([t[1], -t[0]]) if sarea > 0 else np.array([-t[1], t[0]])
            nrms.append(nrm)
        nrms = np.array(nrms)
        # outward normals: check against the mask
        for i in range(0, N, 3):
            p = pts[i]
            fwd = self.inside_local(p + 3.0 * nrms[i])
            bwd = self.inside_local(p - 3.0 * nrms[i])
            if fwd and not bwd:
                lo, hi = i, min(N, i + 3)
                nrms[lo:hi] = -nrms[lo:hi]
        # outline points (every 2nd), moved half a cell outwards (the boundary of the region)
        self.pts = (pts + 0.5 * G * nrms)[::2].copy()
        dense = pts + 0.5 * G * nrms
        seg = np.hypot(nxt[:, 0] - pts[:, 0], nxt[:, 1] - pts[:, 1])
        L = float(seg.sum())
        cum = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
        n = max(16, int(L / step))
        targets = np.arange(n) * L / n
        idxs = np.clip(np.searchsorted(cum, targets), 0, N - 1)
        out = []
        for i in idxs:
            out.append((dense[i].copy(), nrms[i].copy()))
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

    def boxes(self, maxn=100):
        """The template as boxes [cx, cy, hx, hy, ang_deg] (mm, template frame) for the world model."""
        best = None
        Tb = self.Tb.astype(np.float32)
        S = self.S
        for cell in (2, 3, 4, 5):
            for ang in range(0, 90, 3):
                M = cv2.getRotationMatrix2D((self.ct, self.ct), float(ang), 1.0)
                R = cv2.warpAffine(Tb, M, (S, S), flags=cv2.INTER_LINEAR)
                n = S // cell
                Rc = R[:n * cell, :n * cell].reshape(n, cell, n, cell).mean(axis=(1, 3)) > 0.5
                rects = []
                openr = {}
                for r in range(n + 1):
                    runs = []
                    if r < n:
                        row = Rc[r]
                        c0 = None
                        for cidx in range(n + 1):
                            v = bool(row[cidx]) if cidx < n else False
                            if v and c0 is None:
                                c0 = cidx
                            elif not v and c0 is not None:
                                runs.append((c0, cidx))
                                c0 = None
                    newopen = {}
                    for key in runs:
                        newopen[key] = openr.pop(key, r)
                    for key, r0 in openr.items():
                        rects.append((r0, r, key[0], key[1]))
                    openr = newopen
                if best is None or len(rects) < len(best[0]) or (
                        len(rects) == len(best[0]) and cell < best[2]):
                    best = (rects, ang, cell)
            if best is not None and len(best[0]) <= maxn:
                break
        rects, ang, cell = best
        # cv2.getRotationMatrix2D(ang) maps template pixels to rotated ones; boxes are in the rotated frame
        th = math.radians(ang)
        out = []
        for (r0, r1, c0, c1) in rects:
            # rotated-frame pixel coordinates of the box centre
            pc = (0.5 * (c0 + c1) * cell - 0.5, 0.5 * (r0 + r1) * cell - 0.5)
            dx, dy = pc[0] - self.ct, pc[1] - self.ct
            # inverse rotation (image rotation by +ang is counter-clockwise in the image, i.e. by -ang in x right,
            # y down coordinates... in the template frame (x = col, y = row) it is a turn by -ang)
            c, s = math.cos(th), math.sin(th)
            lx = c * dx - s * dy
            ly = s * dx + c * dy
            out.append([lx * G, ly * G, 0.5 * (c1 - c0) * cell * G, 0.5 * (r1 - r0) * cell * G, ang])
        return out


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


def pose_err(tpl, p, g, w=1.0):
    dx = p[0] - g[0]
    dy = p[1] - g[1]
    da = wrap(p[2] - g[2])
    return math.sqrt(dx * dx + dy * dy + (w * tpl.rho * da) ** 2)


def rot_weight(p, g):
    """Weight of the turn in the planning error: turning is the hard part, do it first."""
    da = abs(wrap(p[2] - g[2]))
    return 2.2 if da > math.radians(8.0) else 1.0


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
    Hobj = float(np.median(top)) - view.ztab
    print("object top %.2f over the table seen at %.2f" % (Hobj, view.ztab))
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
        results.append(dict(name=name, win=win, M=M, K=K, c=c, angs=angs, scs=scs, ratio=ratio, robo=robo, pm=pm))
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
                              pm=r["pm"]))
    goals.sort(key=lambda g: -g["score"])
    # sub-mm for the best ones: the mark's pixels closed and filled (patterns, outlines), cells sampled 4 times
    for g in goals[:4]:
        try:
            pmf = cv2.morphologyEx(g["pm"].astype(np.uint8), cv2.MORPH_CLOSE, disk(2)) > 0
            pmf = fill_holes(pmf)
            Ms, Ks = table_cells_soft(view, g["win"], pmf, Hobj)
            p2, s2 = refine(tpl, Ms, (Ks >= 0.5).astype(np.float32), g["win"], g["pose"],
                            steps=((0.5, 0.5), (0.25, 0.25), (0.1, 0.1)))
            if math.hypot(p2[0] - g["pose"][0], p2[1] - g["pose"][1]) < 2.0:
                g["pose"] = p2
        except Exception as e:
            print("soft mark fit failed", repr(e))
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


def residual_goal(view, tpl, Hobj, pose, goal, shown=None):
    """Re-fit the goal from what of the mark still shows around the object (both seen in the same image, so
    view-dependent biases cancel). Returns (goal pose, score, n mark cells seen in the ring) or None."""
    Z = view.Z
    with np.errstate(invalid="ignore"):
        tab = view.fin & (np.abs(Z) < 2.0)
        raised = view.fin & (Z > 2.5)
    objd = cv2.dilate(raised.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    base = tab & ~objd
    an = colour_anomaly(view.rgb, base)
    if an is None:
        return None
    mpx = (an > 4.5) & base
    win = make_win(goal[0], goal[1], tpl.rmax + 30.0)
    lab, known, robo = table_cells(view, win, mpx, Hobj)
    near, _, _ = table_cells(view, win, objd, Hobj)     # table cells seen right at the object's edge: unsure
    ofp = tpl.warp(pose, win) > 0.5
    ring = (cv2.dilate(ofp.astype(np.uint8), disk(9)) > 0) & ~ofp
    K = (known & ring & ~near).astype(np.float32)
    if K.sum() < 0.3 * ring.sum():
        return None
    M = (lab & ring).astype(np.float32)
    nm = int(M.sum())
    # agreement of the predicted visible mark (the goal's footprint outside the object) with what shows
    def score(g):
        A = tpl.warp(g, win)
        P = A * (1.0 - ofp)
        inter = float((np.minimum(P, M) * K).sum())
        fp = float((np.maximum(P - M, 0.0) * K).sum())
        fn = float((np.maximum(M - P, 0.0) * K).sum())
        return -(fp + fn) + 0.0 * inter
    best = np.array(goal, dtype=float)
    bs = score(best)
    for dp, dad in ((1.0, 1.0), (0.5, 0.5), (0.25, 0.25)):
        da = math.radians(dad)
        for it in range(12):
            improved = False
            for d in ((dp, 0, 0), (-dp, 0, 0), (0, dp, 0), (0, -dp, 0), (0, 0, da), (0, 0, -da)):
                cand = best + np.array(d)
                s = score(cand)
                if s > bs + 1e-6:
                    bs, best = s, cand
                    improved = True
            if not improved:
                break
    return best, bs, nm, mpx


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
    # the template has the letter's holes filled (as the mark's mask has): fill them here too
    filled = fill_holes(ins)
    holes = filled & ~ins
    ins = filled
    M = ins.astype(np.float32)
    K = (known | holes).astype(np.float32)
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
            # a near-symmetric letter (an A is almost a triangle) fits nearly as well turned: prefer the turn
            # that was expected, unless another fits clearly better
            adj = sc - 0.06 * min(1.0, abs(wrap(a - pred[2])) / math.radians(60.0))
            if best is None or adj > best[0]:
                best = (adj, (cx, cy, a))
    pose, sc = refine(tpl, M, K, win, best[1])
    # sub-mm: the same fit on cells sampled at 4 points each
    try:
        Ms, Ks = obj_cells_soft(view, Hobj, win)
        region = cv2.dilate(ins.astype(np.uint8), disk(3)) > 0
        Ms = np.maximum(Ms * region, holes.astype(np.float32))
        p2, s2 = refine(tpl, Ms, ((Ks >= 0.5) | holes).astype(np.float32), win, pose,
                        steps=((0.5, 0.5), (0.25, 0.25), (0.1, 0.1)))
        if math.hypot(p2[0] - pose[0], p2[1] - pose[1]) < 2.0:
            pose = p2
    except Exception as e:
        print("soft fit failed", repr(e))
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
def sim_push(tpl, pose, P0, u, span, travel, mu=MU_C, step=1.5, cfac=1.0):
    """Quasi-static push of the object (outline points) by a flat face (centre P0 moving along u, lateral span
    [lo, hi] along t = u turned +90 deg). Returns (travel at first contact or None, [(travel, x, y, th), ...])."""
    pts = tpl.pts
    if len(pts) == 0:
        return None, []
    x, y, th = float(pose[0]), float(pose[1]), float(pose[2])
    u = np.asarray(u, dtype=float)
    t = np.array([-u[1], u[0]])
    P = np.array(P0, dtype=float)
    trav = 0.0
    kc = None
    recs = []
    cl2 = max(tpl.cls2, 1.0) * cfac * cfac
    lo_s, hi_s = float(span[0]), float(span[1])
    for it in range(600):
        if trav >= travel - 1e-6:
            break
        c, s = math.cos(th), math.sin(th)
        wx = c * pts[:, 0] - s * pts[:, 1] + x - P[0]
        wy = s * pts[:, 0] + c * pts[:, 1] + y - P[1]
        d = wx * u[0] + wy * u[1]
        lt = wx * t[0] + wy * t[1]
        m = (lt >= lo_s) & (lt <= hi_s) & (d > -4.0)
        if not m.any():
            if kc is not None:
                # lost contact (the object turned away): the rest of the push moves nothing
                adv = travel - trav
                P = P + adv * u
                trav = travel
                recs.append((trav, x, y, th))
                break
            # nothing ahead in the face's span: no contact on this line
            return None, []
        dm = d[m]
        dmin = float(dm.min())
        if dmin > 0.6:
            adv = min(dmin - 0.3, travel - trav)
            P = P + adv * u
            trav += adv
            if kc is not None:
                recs.append((trav, x, y, th))
            continue
        if kc is None:
            kc = trav + max(dmin, 0.0)
        adv = min(step, travel - trav)
        e = adv - dmin if dmin > 0 else adv - 0.5 * dmin
        e = max(0.0, e)
        lc = lt[m][dm <= dmin + 0.8]
        lo, hi = float(lc.min()), float(lc.max())
        lcen = (x - P[0]) * t[0] + (y - P[1]) * t[1]
        if hi - lo >= 3.0 and lo - 0.5 <= lcen <= hi + 0.5:
            vx, vy, w = u[0], u[1], 0.0
        else:
            if lcen < lo:
                le = lo
            elif lcen > hi:
                le = hi
            else:
                le = float(lc.mean())
            X = P + le * t + max(dmin, 0.0) * u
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


def push_config(arm, P0, u, H, D, kind, tilt):
    """Gripper orientation and TCP path for pushing with the face centre starting at P0 along u (None if out of
    reach). kind "B": closing along u; "A": closing across u; tilt > 0: fingers leaning sideways, away from the
    arm's base (to reach further)."""
    base = BASES[arm]
    t = np.array([-u[1], u[0]])
    u3 = np.array([u[0], u[1], 0.0])
    along = 1.0
    if tilt == 0.0:
        a = DOWN.copy()
        front, hw = PUSHER[kind]
        c = u3.copy() if kind == "B" else np.array([t[0], t[1], 0.0])
        tz = TIP_Z + 13.0
        tcp0 = P0 - front * u
        span = (-hw, hw)
    else:
        mid = P0 + 0.5 * D * u
        rd = unit(mid - base)
        s = t if float(t @ rd) >= 0 else -t
        along = float(s @ rd)
        if along < 0.4:
            return None
        tr = math.radians(tilt)
        sn, cs, tn = math.sin(tr), math.cos(tr), math.tan(tr)
        a = np.array([s[0] * sn, s[1] * sn, -cs])
        c = unit(np.cross(a, u3))
        front, hw = PUSHER["A"]
        tz = TIP_Z + 13.0 * cs + hw * sn
        tcp0 = P0 - front * u - 13.0 * sn * s
        h = max(H - TIP_Z, 4.0)
        lo_s, hi_s = -h * tn - hw / cs, hw / cs
        span = (lo_s, hi_s) if float(s @ t) > 0 else (-hi_s, -lo_s)
    tcp1 = tcp0 + D * u
    if arm == "left" and max(tcp0[0], tcp1[0]) > XLIM:
        return None
    if arm == "right" and min(tcp0[0], tcp1[0]) < -XLIM:
        return None
    r0 = float(np.linalg.norm(tcp0 - base))
    r1 = float(np.linalg.norm(tcp1 - base))
    if min(r0, r1) < 160.0:
        return None
    if max(r0, r1) > reach_limit(tilt, along):
        return None
    ztr = tz + (H + TRANSIT_CLEAR - TIP_Z)
    return dict(arm=arm, kind=kind, tilt=tilt, a=a, c=c, tz=tz, ztr=ztr, span=span, tcp0=tcp0, front=front)


def clear_start(tpl, pose, P0, u, span, front, margin):
    t = np.array([-u[1], u[0]])
    us = np.arange(-2.0 * front - 4.0, 0.01, 3.0)
    ls = np.arange(span[0] - 3.0, span[1] + 3.01, 3.0)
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
        self.early = 0
        self.slide = 0.0
        self.ba = {"A": 0.0, "B": 0.0}   # analytic travel bias (mm) per pusher kind: actual = predicted at D + ba
        self.bw = 0.0                     # world-model bias along the predicted motion (mm)
        self.cfac = 1.6                   # scale of the push model's limit-surface radius (calibrated online)
        self.eye = np.array([0.0, -410.0, 543.0])
        self.mount = {}
        self.bad = []
        self.tpl = None
        self.H = None
        self.goals = []
        self.pose = None
        self.nshow = 0
        self.wm = False
        self.est = None
        self.wm_fail = 0
        self.wm_wall = 0.0
        self.last_wrist = None
        self.push_done = True
        self.r_bad_view = False
        self.wm_speed = 2.5     # simulated seconds per wall second (measured; it varies ~50x with the host's load)
        self.wm_simc = 3.0      # simulated seconds per candidate (measured)
        self.bf = 0.0           # fine pushes: travel the world model needs minus the travel the robot needs (mm)
        self.n_resid = 0
        self.pose_wrist = False
        self.k_rot = 1.0        # fine pushes: the turn they make over the turn the world model predicts
        self.relaxed = 0
        self.n_dual = 0
        self.last_arm = None
        try:
            av = robot.wm_available()
            self.wm = bool(av.get("simulation", False)) if isinstance(av, dict) else bool(av)
        except Exception as e:
            print("wm_available failed", repr(e))
            self.wm = False
        print("world model:", self.wm)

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
                t += 5.0
            elif self.mode[arm] == "parked":
                t += 3.0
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
        return res

    def tcp(self, arm):
        st = self.r.state(arm)
        return np.array(st["tcp_mm"], dtype=float), st

    def path_ok(self, cmds):
        """True if the world model runs these commands from the present state without a joint-space swing, a
        refusal or being held up (None if it cannot tell)."""
        if not self.wm or self.est is None or self.wm_wall > WM_WALL_HARD:
            return None
        try:
            self.wm_reset(self.pose)
            t0 = time.time()
            res = self.r.wm_simulate([cmds], horizon_s=12.0)
            self.wm_wall += time.time() - t0
            rs = res[0].get("results") or []
            for x in rs:
                if not isinstance(x, dict):
                    continue
                if not x.get("moved", True) or x.get("curved") or "short" in str(x.get("why", "")):
                    return False
            return bool(res[0].get("ok", True))
        except Exception as e:
            print("  path check failed", repr(e))
            return None

    def safe_goto(self, arm, xyz, a, c):
        """goto, checked first in the world model; through the park pose when the direct path would swing."""
        try:
            p, st = self.tcp(arm)
            direct = path_cmds(arm, p, st["approach_dir"], st["closing_dir"], xyz, a, c)
            far = float(np.linalg.norm(np.asarray(xyz, dtype=float)[:2] - p[:2])) > 150.0
        except Exception:
            return self.goto(arm, xyz, a, c)
        ok = self.path_ok(direct) if far else True
        if ok is False or (ok is None and far and self.mode[arm] == "free"):
            print("  direct path would swing: going by the park pose")
            q = PARKS[arm][0]
            r = self.goto(arm, q, DOWN, [0.0, 1.0, 0.0])
            if "short" in str(r.get("why", "")):
                return r
        return self.goto(arm, xyz, a, c)

    def goto(self, arm, xyz, a, c, zmin=120.0):
        """move, with a big turn made in place first; returns the last move's result."""
        try:
            p, st = self.tcp(arm)
            cmds = path_cmds(arm, p, st["approach_dir"], st["closing_dir"], xyz, a, c, zmin)
        except Exception:
            cmds = [["move", arm, list(xyz), list(a), list(c), False]]
        r = {"done": False, "moved": False, "why": "", "curved": False}
        for k, cm in enumerate(cmds):
            r = self.mv(arm, cm[2], cm[3], cm[4])
            if "short" in str(r.get("why", "")):
                return r
            if not r.get("moved", False):
                if k < len(cmds) - 1:
                    # the turn in place was refused: try the direct move
                    r = self.mv(arm, xyz, a, c)
                return r
        return r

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

    # ---- arm management (each returns the commands it made, for the world model to replay the same)
    def park_cmds(self, arm, cur_z=None, cur=None, idx=0):
        cmds = []
        if self.mode[arm] == "free" and cur is not None:
            zs = self.H + TRANSIT_CLEAR + 40.0 if self.H is not None else 150.0
            if cur[0][2] < zs - 3.0:
                cmds.append(["move", arm, [float(cur[0][0]), float(cur[0][1]), float(zs)],
                             list(cur[1]), list(cur[2]), False])
        q = PARKS[arm][idx]
        if cur is not None:
            p = np.asarray(cur[0], dtype=float)
            if cmds:
                p = np.array(cmds[-1][2], dtype=float)
            cmds += path_cmds(arm, p, cur[1], cur[2], q, DOWN, [0.0, 1.0, 0.0])
        else:
            cmds.append(["move", arm, list(q), list(DOWN), [0.0, 1.0, 0.0], False])
        return cmds

    def move_away(self, arm, idx=0):
        if self.mode[arm] == "free":
            p, st = self.tcp(arm)
            zs = self.H + TRANSIT_CLEAR + 40.0 if self.H is not None else 150.0
            if p[2] < zs - 3.0:
                self.mv(arm, (p[0], p[1], zs), st["approach_dir"], st["closing_dir"])
        for q in PARKS[arm][idx:]:
            for c in ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0)):
                r = self.goto(arm, q, DOWN, c)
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
    def calib_mounts(self):
        try:
            fr = self.r.look()
            for arm in ("left", "right"):
                f = fr.get(arm + "_wrist")
                if f is None:
                    continue
                st = self.r.state(arm)
                self.mount[arm] = Mount(f, st)
                print("mount %s: eye offset %s axis %s" % (arm, np.round(self.mount[arm].e, 1),
                                                         np.round(self.mount[arm].Rl[:, 2], 3)))
            return View(fr["head"])
        except Exception as e:
            print("mount calibration failed", repr(e))
            return None

    def view_plans(self, arm, target, d=280.0, away=None):
        m = self.mount.get(arm)
        if m is None:
            return []
        base = BASES[arm]
        try:
            cur_c = np.asarray(self.r.state(arm)["closing_dir"], dtype=float)
        except Exception:
            cur_c = np.array([1.0, 0.0, 0.0])
        out = []
        cur_h = np.array([cur_c[0], cur_c[1], 0.0])
        if np.linalg.norm(cur_h) < 1e-3:
            cur_h = np.array([1.0, 0.0, 0.0])
        cur_h = unit(cur_h)
        for dd in (d, d + 60.0):
            for k in range(24):
                psi = 2.0 * math.pi * k / 24.0
                c = np.array([math.cos(psi), math.sin(psi), 0.0])
                tcp = m.tcp_for(DOWN, c, target, dd)
                if tcp[2] < 90.0 or tcp[2] > 360.0:
                    continue
                rb = float(np.linalg.norm(tcp[:2] - base))
                if rb > 440.0 or rb < 150.0:
                    continue
                if arm == "left" and tcp[0] > XLIM + 60.0:
                    continue
                if arm == "right" and tcp[0] < -XLIM - 60.0:
                    continue
                # the wrist takes the closing sign nearer to its present one: a plan on the other side needs the
                # wrist turned round first (in steps), which costs time
                flip = float(c @ cur_h) < 0.0
                sc = rb / 100.0 + 3.0 * (1.0 - abs(float(c @ cur_h))) + (4.0 if flip else 0.0) + (dd - d) / 30.0
                if away is not None:
                    # a view from the other side of the target than `away` (a camera position)
                    Rg = grip_frame(DOWN, c)
                    eye = tcp + Rg @ m.e
                    v1 = unit(eye[:2] - np.asarray(target)[:2])
                    v0 = unit(np.asarray(away)[:2] - np.asarray(target)[:2])
                    sc += 6.0 * float(v1 @ v0)
                out.append((sc, tcp, c, flip))
            if out:
                break
        out.sort(key=lambda t: t[0])
        return out

    def wrist_look(self, arm, target, d=280.0, away=None):
        """Move the arm so that its wrist camera looks at target from about d mm; return the View or None."""
        if self.mode[arm] == "home":
            # from the start pose (fingers forward) a fingers-down pose is out of one move's reach: park first
            self.move_away(arm)
        plans = self.view_plans(arm, target, d, away=away)
        for sc, tcp, c, flip in plans[:4]:
            p0, st0 = self.tcp(arm)
            if p0[2] < 150.0 and self.mode[arm] == "free":
                # lift first (the gripper may be next to the object)
                self.mv(arm, (p0[0], p0[1], min(220.0, p0[2] + 80.0)), st0["approach_dir"], st0["closing_dir"])
            if flip:
                # turn the wrist round in place in steps of under 90 deg, so that it ends with closing c
                p0, st0 = self.tcp(arm)
                c0 = np.array([st0["closing_dir"][0], st0["closing_dir"][1], 0.0])
                if np.linalg.norm(c0) > 1e-3:
                    a0 = math.atan2(c0[1], c0[0])
                    a1 = math.atan2(c[1], c[0])
                    dlt = wrap(a1 - a0)
                    nst = int(math.ceil(abs(dlt) / math.radians(60.0)))
                    for s in range(1, nst):
                        ang = a0 + dlt * s / nst
                        self.mv(arm, (p0[0], p0[1], max(p0[2], 150.0)), DOWN, (math.cos(ang), math.sin(ang), 0.0))
            r = self.safe_goto(arm, tcp, DOWN, c)
            if not r.get("moved", False):
                continue
            self.mode[arm] = "free"
            if "short" in str(r.get("why", "")):
                print("  view move held up: going home")
                self.recover(arm)
                return None
            try:
                fr = self.r.look([arm + "_wrist"])
                f = fr[arm + "_wrist"]
                uv, dep = f.project(np.array([target], dtype=float))
                uv = np.asarray(uv, dtype=float).reshape(-1, 2)[0]
                if not (40 <= uv[0] <= 600 and 30 <= uv[1] <= 450):
                    # the wrist took the other closing sign: aim again with the actual orientation
                    st = self.r.state(arm)
                    tcp2 = self.mount[arm].tcp_for(st["approach_dir"], st["closing_dir"], target, d)
                    r2 = self.mv(arm, tcp2, st["approach_dir"], st["closing_dir"])
                    if not r2.get("moved", False):
                        continue
                    fr = self.r.look([arm + "_wrist"])
                    f = fr[arm + "_wrist"]
                return View(f)
            except Exception as e:
                print("wrist look failed", repr(e))
                return None
        return None

    def recover(self, arm):
        """After a move that something held up: back to the start pose (by the joints), gripper as it was."""
        self.r_bad_view = True
        try:
            self.r.home(arm)
            self.mode[arm] = "home"
        except Exception as e:
            print("recover failed", repr(e))

    def closeup_arm(self, target):
        best = None
        for arm in ("left", "right"):
            pl = self.view_plans(arm, target)
            if not pl:
                continue
            sc = pl[0][0] + (0.0 if self.mode[arm] == "free" else 0.5)
            if best is None or sc < best[0]:
                best = (sc, arm)
        return None if best is None else best[1]

    def wrist_template(self, vw):
        """A precise template of the object from a wrist close-up (True if it replaced the head's)."""
        tpl, pose = self.tpl, self.pose
        win = make_win(pose[0], pose[1], tpl.rmax + 45.0)
        ins, known, occ = obj_cells(vw, self.H, win)
        A0 = tpl.warp(pose, win) > 0.5
        kf = float(known[cv2.dilate(A0.astype(np.uint8), disk(6)) > 0].mean()) if A0.any() else 0.0
        m = largest_cc(ins)
        ratio = float(m.sum()) * G * G / tpl.area
        print("  wrist object: known %.3f area ratio %.3f" % (kf, ratio))
        if kf < 0.97 or not (0.85 < ratio < 1.2):
            return False
        try:
            soft, _ = obj_cells_soft(vw, self.H, win)
        except Exception:
            soft = None
        new = Template(m, win, soft=soft)
        if len(new.pts) < 20:
            return False
        self.tpl = new
        self.pose = np.array([new.cx, new.cy, 0.0])
        print("  precise template: area %.0f rho %.1f centre (%.1f, %.1f)" % (new.area, new.rho, new.cx, new.cy))
        return True

    def wrist_goals(self, vw, near):
        cands = mark_candidates(self.r, vw)
        goals = register_mark(vw, self.tpl, self.H, cands)
        goals = [g for g in goals if math.hypot(g["pose"][0] - near[0], g["pose"][1] - near[1]) < 30.0
                 and g["score"] > 0.75]
        return goals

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
        for g in keep:
            print("goal %s score %.3f ratio %.2f pose (%.1f, %.1f, %.1f deg)" % (
                g["name"], g["score"], g["ratio"], g["pose"][0], g["pose"][1], math.degrees(g["pose"][2])))

    def closeups(self, vhead):
        """Precise template and goal from wrist close-ups (keeps the head's where they fail)."""
        obj = np.array(self.pose[:2])
        goal = np.array(self.goals[0]["pose"][:2])
        sep = float(np.linalg.norm(obj - goal))
        zt = 0.0
        if sep < 170.0:
            views = [("both", 0.5 * (obj + goal))]
        else:
            views = [("obj", obj), ("mark", goal)]
        got_tpl = False
        got_goal = False
        for what, tgt in views:
            if self.tleft() < 60.0:
                break
            arm = self.closeup_arm(np.array([tgt[0], tgt[1], zt]))
            if arm is None:
                print("  no arm can look at", np.round(tgt, 1))
                continue
            other = "right" if arm == "left" else "left"
            if self.mode[other] == "free":
                self.move_away(other)
            vw = self.wrist_look(arm, np.array([tgt[0], tgt[1], zt]))
            if vw is None:
                continue
            if what in ("both", "obj"):
                got_tpl = self.wrist_template(vw)
            if what in ("both", "mark"):
                near = self.goals[0]["pose"]
                gs = self.wrist_goals(vw, near)
                if gs:
                    self.set_goals(gs)
                    got_goal = True
                    self.overlay(vw, "wrist close-up")
        if got_tpl and not got_goal:
            # re-register the goal with the new template on the head view
            cands = mark_candidates(self.r, vhead)
            gs = register_mark(vhead, self.tpl, self.H, cands)
            near = self.goals[0]["pose"]
            gs = [g for g in gs if math.hypot(g["pose"][0] - near[0], g["pose"][1] - near[1]) < 30.0]
            if gs:
                self.set_goals(gs)
            else:
                print("  goal re-registration failed: keeping the head's template")
                return False
        return True

    def perceive(self):
        det = None
        goals = []
        v0 = self.calib_mounts()
        for attempt in range(3):
            v = v0 if (attempt == 0 and v0 is not None) else self.look()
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
        self.eye = np.asarray(v.eye, dtype=float)
        self.tpl = tpl
        self.H = Hobj
        self.pose = np.array([tpl.cx, tpl.cy, 0.0])
        self.set_goals(goals)
        self.overlay(v, "initial detection")
        old = (self.tpl, self.pose.copy(), list(self.goals))
        try:
            if self.mount and not self.closeups(v):
                self.tpl, self.pose, self.goals = old
        except Exception as e:
            print("close-ups failed", repr(e))
            self.tpl, self.pose, self.goals = old
        return True

    def shift_goals(self, goal, g2, f):
        """Move the goal (and its symmetric twins) part of the way f towards g2."""
        d = np.array([g2[0] - goal[0], g2[1] - goal[1], wrap(g2[2] - goal[2])]) * f
        for g in self.goals:
            p = np.array(g["pose"], dtype=float)
            if math.hypot(p[0] - goal[0], p[1] - goal[1]) < 1e-6 and abs(wrap(p[2] - goal[2])) < 1e-6:
                g["pose"] = p + d
            else:
                # a twin (the same mark under the letter's symmetry): the same shift of the mark
                g["pose"] = p + d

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

    def observe_wrist(self, arm, pred, goal):
        """The object's pose from the pushing arm's wrist camera, looking at the object and the goal from close."""
        tgt = np.array([0.5 * (pred[0] + goal[0]), 0.5 * (pred[1] + goal[1]), 0.0])
        vw = self.wrist_look(arm, tgt)
        if vw is None:
            return None, 0.0
        pose, sc, kf = measure_object(vw, self.tpl, self.H, pred)
        if sc < 0.7 or kf < 0.85:
            print("  wrist view poor (score %.2f, known %.2f)" % (sc, kf))
            return None, 0.0
        for k in range(3):
            try:
                self.r.wait(0.15)
                fr = self.r.look([arm + "_wrist"])
                vw = View(fr[arm + "_wrist"])
            except Exception:
                break
            p2, s2, k2 = measure_object(vw, self.tpl, self.H, pose)
            if s2 < 0.7 or k2 < 0.85:
                break
            still = (math.hypot(p2[0] - pose[0], p2[1] - pose[1]) < 0.4
                     and abs(wrap(p2[2] - pose[2])) < math.radians(0.4))
            pose, sc = p2, s2
            if still:
                break
        self.last_wrist = vw
        self.last_arm = arm
        return pose, sc

    # ---- calibration of the push model's limit-surface scale
    def calib_errs(self, pose, cd, target_pose, D):
        cfg = cd["cfg"]
        travel = max(1.0, D + self.ba[cfg["kind"]])
        out = []
        for f in CFACS:
            kc, recs = sim_push(self.tpl, pose, cfg["P0"], cfg["u"], (-12.0, 12.0), travel, step=1.0, cfac=f)
            p = pose if (kc is None or not recs) else np.array(recs[-1][1:4])
            out.append(min(pose_err(self.tpl, p, target_pose), 40.0))
        return np.array(out)

    def calib_update(self, errs_sum, weight, src):
        if errs_sum is None:
            return
        j = int(np.argmin(errs_sum))
        f = CFACS[j]
        old = self.cfac
        self.cfac = float(math.exp((1.0 - weight) * math.log(self.cfac) + weight * math.log(f)))
        print("  push model scale (%s): best %.1f -> %.2f (was %.2f)" % (src, f, self.cfac, old))

    # ---- world model
    def wm_init(self):
        if not self.wm:
            return
        try:
            boxes = self.tpl.boxes()
            thick = max(6.0, self.H)
            self.est = {"boxes": [[round(float(v), 2) for v in b] for b in boxes], "thick": round(thick, 2)}
            self.wm_thick = thick
            t0 = time.time()
            st = self.wm_reset(self.pose)
            print("world model: object of %d boxes (thick %.1f); reset %.2fs; physical %s" % (
                len(boxes), thick, time.time() - t0, st.get("physical") if isinstance(st, dict) else "?"))
            if RENDER_CHECK:
                res = self.r.wm_simulate([[["wait", 0.05]]], horizon_s=1.0, frames=("head",))
                fr = (res[0].get("frames") or {}).get("head")
                if fr is not None:
                    vwm = View(fr)
                    vre = self.look()
                    pw, sw, kw = measure_object(vwm, self.tpl, self.H, self.pose, full=True)
                    pr, sr, kr = measure_object(vre, self.tpl, self.H, self.pose, full=True)
                    print("DEBUG template fit: wm render (%.1f, %.1f, %.1f) iou %.3f | real (%.1f, %.1f, %.1f) iou %.3f"
                          % (pw[0], pw[1], math.degrees(pw[2]), sw, pr[0], pr[1], math.degrees(pr[2]), sr))
                    uv, dep = vre.f.project(np.array([[self.pose[0], self.pose[1], 0.0]]))
                    uv = np.asarray(uv, dtype=float).reshape(-1, 2)[0]
                    u0 = int(np.clip(uv[0] - 80, 0, 480))
                    v0 = int(np.clip(uv[1] - 60, 0, 360))
                    a = np.asarray(vwm.rgb)[v0:v0 + 120, u0:u0 + 160]
                    b = np.asarray(vre.rgb)[v0:v0 + 120, u0:u0 + 160]
                    crop = np.concatenate([a, b], axis=1)
                    crop = cv2.resize(crop, (crop.shape[1] * 3, crop.shape[0] * 3), interpolation=cv2.INTER_NEAREST)
                    self.show("wm head vs real (zoom)", crop)
        except Exception as e:
            print("world model init failed:", repr(e))
            self.wm = False

    def wm_reset(self, pose):
        obj = {"w_obj": {"pos": [float(pose[0]), float(pose[1]), self.wm_thick / 2.0 + 0.2],
                         "yaw_deg": math.degrees(float(pose[2]))}}
        return self.r.wm_reset(estimate=self.est, objects=obj)

    def wm_cap(self, wall=WM_CALL_WALL):
        """How many candidates a call can simulate within about `wall` seconds at the measured speed."""
        left = WM_WALL_HARD - self.wm_wall
        wall = min(wall, max(0.0, left))
        return int(max(0, min(48, wall * self.wm_speed / max(1.0, self.wm_simc))))

    def wm_eval(self, pose, cands):
        """Simulate the candidates' command lists from the current state with the object at pose. Returns one
        (pose, tilt, ok) per candidate (None where the simulation failed)."""
        if not self.wm or not cands:
            return None
        cap = self.wm_cap()
        if cap < len(cands):
            if cap < 2:
                print("  wm: no time for simulation (speed %.2f)" % self.wm_speed)
                return None
            print("  wm: only %d of %d candidates (speed %.2f)" % (cap, len(cands), self.wm_speed))
            res = self.wm_eval(pose, cands[:cap])
            if res is None:
                return None
            return list(res) + [None] * (len(cands) - cap)
        try:
            self.wm_reset(pose)
            cmdl = [c["cmds"] for c in cands]
            hz = 1.5 * max(c["time"] for c in cands) + 3.0
            t0 = time.time()
            res = self.r.wm_simulate(cmdl, horizon_s=float(min(30.0, hz)), settle_s=0.6)
            out = []
            for c, rr in zip(cands, res):
                if not rr.get("ok", False):
                    out.append(None)
                    continue
                rs = rr.get("results") or []
                refused = any((isinstance(x, dict) and not x.get("moved", True)) for x in rs)
                # a joint-space swing or a move held up by something: not a path to take
                if any(isinstance(x, dict) and (x.get("curved") or "short" in str(x.get("why", ""))) for x in rs):
                    refused = True
                b = (rr.get("bodies") or {}).get("w_obj")
                if b is None:
                    out.append(None)
                    continue
                yaw, tilt = yaw_tilt(b)
                pos = b.get("pos", [0, 0, 0])
                gripped = bool(rr.get("gripped"))
                out.append(dict(pose=np.array([float(pos[0]), float(pos[1]), yaw]), tilt=tilt, z=float(pos[2]),
                                refused=refused, gripped=gripped, ended=rr.get("ended")))
            dt = time.time() - t0
            self.wm_wall += dt
            sims = [float(rr.get("sim_s", 0.0) or 0.0) for rr in res]
            if dt > 0.05 and sims:
                spd = sum(sims) / dt
                self.wm_speed = 0.4 * self.wm_speed + 0.6 * spd
                self.wm_simc = 0.5 * self.wm_simc + 0.5 * (sum(sims) / len(sims))
            print("  wm: %d candidates in %.2fs (sim %.1fs, longest %.1fs; total %.0fs)" % (
                len(cands), dt, sum(sims), max(sims) if sims else 0.0, self.wm_wall))
            return out
        except Exception as e:
            print("  wm_simulate failed:", repr(e))
            self.wm_fail += 1
            if self.wm_fail >= 3:
                self.wm = False
            return None

    # ---- planning
    def cur_tcp(self):
        cur = {}
        for arm in ("left", "right"):
            try:
                p, st = self.tcp(arm)
                cur[arm] = (p, list(st["approach_dir"]), list(st["closing_dir"]))
            except Exception:
                cur[arm] = (np.array(PARKS[arm][0]), list(DOWN), [0.0, 1.0, 0.0])
        return cur

    def build_cmds(self, cfg, D, cur):
        """The command list of one push (also what the world model simulates)."""
        arm = cfg["arm"]
        other = "right" if arm == "left" else "left"
        u = cfg["u"]
        a, c, tz, ztr = list(cfg["a"]), list(cfg["c"]), cfg["tz"], cfg["ztr"]
        tcp0 = cfg["tcp0"]
        cmds = []
        t = 0.0
        if self.mode[other] == "free":
            cmds += self.park_cmds(other, cur=cur[other])
            t += 1.5
        start = np.asarray(cur[arm][0], dtype=float)
        sa, sc = cur[arm][1], cur[arm][2]
        if self.mode[arm] == "home":
            q = PARKS[arm][0]
            cmds += path_cmds(arm, start, sa, sc, q, DOWN, [0.0, 1.0, 0.0])
            start = np.array(q)
            sa, sc = list(DOWN), [0.0, 1.0, 0.0]
            t += 1.5
        if not self.closed[arm]:
            cmds.append(["set_gripper", arm, 0.0])
            t += 0.9
        if self.mode[arm] == "free" and start[2] < ztr - 3.0:
            cmds.append(["move", arm, [float(start[0]), float(start[1]), float(ztr)], sa, sc, False])
            start = np.array([start[0], start[1], ztr])
            t += 0.3
        cmds += path_cmds(arm, start, sa, sc, [float(tcp0[0]), float(tcp0[1]), float(ztr)], a, c, zmin=ztr)
        t += 0.25 + float(np.linalg.norm(tcp0 - start[:2])) / 230.0 + frame_angle(sa, sc, a, c) / 90.0
        cmds.append(["move", arm, [float(tcp0[0]), float(tcp0[1]), float(tz)], a, c, False])
        t += 0.35
        end = tcp0 + D * u
        cmds.append(["move", arm, [float(end[0]), float(end[1]), float(tz)], a, c, True])
        t += 0.2 + D / 50.0
        bk = end - 5.0 * u
        cmds.append(["move", arm, [float(bk[0]), float(bk[1]), float(tz)], a, c, False])
        cmds.append(["move", arm, [float(bk[0]), float(bk[1]), float(ztr)], a, c, False])
        t += 0.6 + 0.5   # retreat and look
        return cmds, t

    def plan(self, pose, goal, relax=False):
        tpl = self.tpl
        wr = rot_weight(pose, goal)
        E0 = pose_err(tpl, pose, goal, wr)
        R = rot2(pose[2])
        c = np.array([pose[0], pose[1]])
        travel = GAP + min(160.0, 1.3 * E0 + 12.0)
        cur = self.cur_tcp()
        cands = []
        step = 2.0 if E0 > 40.0 else 1.0
        samples = tpl.samples if E0 <= 60.0 else tpl.samples[::2]
        for (b, n) in samples:
            bw = c + R @ b
            nw = R @ n
            for dang in (0.0, -30.0, 30.0):
                u = rot2(math.radians(dang)) @ (-nw)
                P0 = bw - GAP * u
                kc, recs = sim_push(tpl, pose, P0, u, (-12.0, 12.0), travel, step=step, cfac=self.cfac)
                if kc is None or len(recs) < 1:
                    continue
                arr = np.array(recs)
                dx = arr[:, 1] - goal[0]
                dy = arr[:, 2] - goal[1]
                da = (arr[:, 3] - goal[2] + math.pi) % (2.0 * math.pi) - math.pi
                errs = np.sqrt(dx * dx + dy * dy + (wr * tpl.rho * da) ** 2)
                keff = arr[:, 0] - kc
                j = int(np.argmin(errs + 0.01 * keff))
                if keff[j] < 0.5:
                    continue
                pe = float(errs[j])
                if pe > (1.05 * E0 if relax else 0.97 * E0 - 0.05):
                    continue
                D = float(arr[j, 0])
                for tilt in (0.0, 25.0, 45.0):
                    found = False
                    for kind in (("B", "A") if tilt == 0.0 else ("A",)):
                        if any(bb[0] == kind and bb[1] == tilt and np.hypot(bb[2] - P0[0], bb[3] - P0[1]) < 25.0
                               and abs(wrap(bb[4] - math.atan2(u[1], u[0]))) < 0.5 for bb in self.bad):
                            continue
                        # executed travel: the analytic model's contact bias for this pusher kind corrected
                        Dx = max(kc + 0.5, D - self.ba[kind])
                        for arm in ("left", "right"):
                            cfg = push_config(arm, P0, u, self.H, Dx, kind, tilt)
                            if cfg is None:
                                continue
                            if not clear_start(tpl, pose, P0, u, cfg["span"], cfg["front"], CLEAR):
                                continue
                            cfg["u"] = u
                            cfg["P0"] = P0
                            cmds, tt = self.build_cmds(cfg, Dx, cur)
                            cands.append(dict(cfg=cfg, D=Dx, Dt=D, kc=kc, pe=pe, pred=arr[j, 1:4].copy(), recs=arr,
                                              cmds=cmds, time=tt, score=pe + LAMBDA_T * tt, E0=E0))
                            found = True
                        if found:
                            break
                    if found:
                        break
        cands.sort(key=lambda d: d["score"])
        return cands, E0

    # ---- fine phase: linear effects of small pushes, single pushes and pairs
    def fine_cands(self, pose, goal):
        tpl = self.tpl
        rho = tpl.rho
        R = rot2(pose[2])
        c0 = np.array([pose[0], pose[1]])
        cur = self.cur_tcp()
        out = []
        for (b, n) in tpl.samples[::2]:
            bw = c0 + R @ b
            nw = R @ n
            for dang in (0.0, -35.0, 35.0):
                u = rot2(math.radians(dang)) @ (-nw)
                P0 = bw - GAP * u
                kc, recs = sim_push(tpl, pose, P0, u, (-12.0, 12.0), GAP + 10.0, step=0.5, cfac=self.cfac)
                if kc is None or len(recs) < 2:
                    continue
                last = recs[-1]
                tr = last[0] - kc
                if tr < 3.0:
                    continue
                g = np.array([last[1] - pose[0], last[2] - pose[1], rho * wrap(last[3] - pose[2])]) / tr
                if np.linalg.norm(g) < 0.05:
                    continue
                cfg = None
                for tilt, kind in ((0.0, "B"), (0.0, "A"), (25.0, "A"), (45.0, "A")):
                    if any(bb[0] == kind and bb[1] == tilt and np.hypot(bb[2] - P0[0], bb[3] - P0[1]) < 12.0
                           and abs(wrap(bb[4] - math.atan2(u[1], u[0]))) < 0.3 for bb in self.bad):
                        continue
                    for arm in ("left", "right"):
                        cf = push_config(arm, P0, u, self.H, kc + 12.0, kind, tilt)
                        if cf is None or not clear_start(tpl, pose, P0, u, cf["span"], cf["front"], CLEAR):
                            continue
                        if cfg is None or (self.mode[arm] == "free" and self.mode[cfg["arm"]] != "free"):
                            cfg = cf
                    if cfg is not None:
                        break
                if cfg is None:
                    continue
                cfg["u"] = u
                cfg["P0"] = P0
                out.append(dict(cfg=cfg, kc=kc, g=g))
        return out

    @staticmethod
    def solve_single(e, g, dmax=14.0):
        gg = float(g @ g)
        if gg < 1e-9:
            return 0.0, float(np.linalg.norm(e))
        d = float(np.clip((e @ g) / gg, 0.0, dmax))
        return d, float(np.linalg.norm(e - d * g))

    @staticmethod
    def solve_pair(e, g1, g2, dmax=14.0):
        A = np.stack([g1, g2], axis=1)
        best = (0.0, 0.0, float(np.linalg.norm(e)))
        try:
            x, *_ = np.linalg.lstsq(A, e, rcond=None)
            if x[0] >= 0 and x[1] >= 0 and x[0] <= dmax and x[1] <= dmax:
                r = float(np.linalg.norm(e - A @ x))
                if r < best[2]:
                    best = (float(x[0]), float(x[1]), r)
        except Exception:
            pass
        for (d1, r1) in (Runner.solve_single(e, g1, dmax),):
            if r1 < best[2]:
                best = (d1, 0.0, r1)
        for (d2, r2) in (Runner.solve_single(e, g2, dmax),):
            if r2 < best[2]:
                best = (0.0, d2, r2)
        return best

    def plan_fine(self, pose, goal, accept=0.95):
        """A small push (cd dict like plan()'s) chosen from linearised effects, checked in the world model."""
        tpl = self.tpl
        rho = tpl.rho
        # the turn first: it weighs double while it is over ~1 deg (a shift is easy to fix afterwards)
        dth = abs(wrap(goal[2] - pose[2]))
        wt = 3.0 if dth > math.radians(10.0) else (2.0 if dth > math.radians(1.2) else 1.0)
        W = np.array([1.0, 1.0, wt])
        e = np.array([goal[0] - pose[0], goal[1] - pose[1], rho * wrap(goal[2] - pose[2])]) * W
        E0 = float(np.linalg.norm(e))
        cands = self.fine_cands(pose, goal)
        for cd in cands:
            cd["g"] = cd["g"] * W
        if not cands:
            return None
        # rank: single pushes, and pairs (a turn often needs two)
        singles = []
        for i, cd in enumerate(cands):
            d, r = self.solve_single(e, cd["g"])
            singles.append((r, i, d))
        singles.sort()
        top = [s[1] for s in singles[:20]]
        pairs = []
        for ii in range(len(top)):
            for jj in range(ii + 1, len(top)):
                i, j = top[ii], top[jj]
                d1, d2, r = self.solve_pair(e, cands[i]["g"], cands[j]["g"])
                if d1 > 0.3 and d2 > 0.3:
                    pairs.append((r, i, j, d1, d2))
        pairs.sort()
        pick = []
        for s in singles[:3]:
            if s[1] not in pick:
                pick.append(s[1])
        for p in pairs[:2]:
            for k in (p[1], p[2]):
                if k not in pick and len(pick) < 5:
                    pick.append(k)
        # and the pushes that turn the object the needed way most for the least shift
        if abs(e[2]) > 0.8:
            rot = sorted(range(len(cands)), key=lambda i: -(math.copysign(1.0, e[2]) * cands[i]["g"][2]
                                                           / (0.3 + float(np.linalg.norm(cands[i]["g"][:2])))))
            for k in rot[:2]:
                if k not in pick and math.copysign(1.0, e[2]) * cands[k]["g"][2] > 0:
                    pick.append(k)
        print("  fine: %d pushes; best single residual %.2f, best pair %.2f (err %.2f)" % (
            len(cands), singles[0][0], pairs[0][0] if pairs else -1.0, E0))
        cur = self.cur_tcp()
        # effect samples: candidate k -> [(D, effect vector, time), ...]
        samp = {}
        if self.wm and self.wm_wall < WM_WALL_HARD:
            lean = self.wm_wall > WM_WALL_SOFT or self.wm_speed < 3.0
            turn = abs(e[2]) > rho * math.radians(4.0)
            big = dth > math.radians(10.0)
            if lean:
                offs = (1.5, 8.0, 18.0) if big else ((-1.0, 1.5, 5.0, 11.0) if turn else (-1.0, 1.5, 5.0))
            elif big:
                offs = (-1.0, 2.5, 7.0, 13.0, 20.0, 30.0)
            else:
                offs = (-1.5, 0.5, 2.5, 5.0, 8.5, 14.0, 20.0) if turn else (-1.5, 0.5, 2.5, 5.0, 8.5)
            sims = []
            ncand = max(2, int(36 / len(offs)))
            if lean or self.wm_speed < 5.0:
                ncand = min(ncand, 4)
            for k in pick[:ncand]:
                cd = cands[k]
                # around the contact as the pushes so far found it (the push model's contact bias)
                k_eff = cd["kc"] - float(np.clip(self.ba[cd["cfg"]["kind"]], -6.0, 6.0))
                for o in offs:
                    D = k_eff + o
                    if D < 1.0:
                        continue
                    cmds, tt = self.build_cmds(cd["cfg"], D, cur)
                    sims.append(dict(k=k, D=D, cmds=cmds, time=tt))
            res = self.wm_eval(pose, sims)
            if res is not None:
                for sm, rr in zip(sims, res):
                    if rr is None or rr["refused"] or rr["gripped"] or rr["tilt"] > 2.0:
                        continue
                    p = rr["pose"]
                    # the turn as the pushes so far turned the object (k_rot: real over predicted)
                    dv = np.array([p[0] - pose[0], p[1] - pose[1], self.k_rot * rho * wrap(p[2] - pose[2])]) * W
                    samp.setdefault(sm["k"], []).append((sm["D"], dv, sm["time"]))
                if DEBUG:
                    for k, lst in samp.items():
                        cf = cands[k]["cfg"]
                        print("    fine cand %s %s t%.0f u=(%.2f,%.2f) kc %.1f g=%s | wm: %s" % (
                            cf["arm"], cf["kind"], cf["tilt"], cf["u"][0], cf["u"][1], cands[k]["kc"],
                            np.round(cands[k]["g"], 2),
                            " ".join("%.1f:%s" % (D, np.round(v, 1)) for D, v, t in lst)))
        if not samp:
            if self.wm:
                return None
            # no world model: the analytic effects, with the contact bias
            for k in pick:
                cd = cands[k]
                k0 = cd["kc"] - self.ba[cd["cfg"]["kind"]]
                samp[k] = [(k0 + o, max(0.0, o) * cd["g"], 2.5) for o in (0.0, 2.0, 4.0, 6.0, 9.0, 13.0)]
        # the best single push, and the best first push of a pair (effects assumed to add)
        best = None
        zero = (0.0, np.zeros(3), 0.0)
        ks = list(samp.keys())
        for k in ks:
            for D, v, t in samp[k]:
                r = float(np.linalg.norm(e - v))
                if np.linalg.norm(v) > 0.2 and (best is None or r < best[0]):
                    best = (r, k, D, v, "single")
        bsingle = best[0] if best is not None else E0
        best_single = best
        for ii in range(len(ks)):
            for jj in range(ii + 1, len(ks)):
                i, j = ks[ii], ks[jj]
                for Di, vi, ti in samp[i]:
                    if np.linalg.norm(vi) < 0.2:
                        continue
                    for Dj, vj, tj in samp[j]:
                        if np.linalg.norm(vj) < 0.2:
                            continue
                        r = float(np.linalg.norm(e - vi - vj))
                        if r < 0.75 * bsingle - 0.2 and (best is None or r < best[0]):
                            # first the push that does more good on its own
                            ri = float(np.linalg.norm(e - vi))
                            rj = float(np.linalg.norm(e - vj))
                            if ri <= rj:
                                best = (r, i, Di, vi, "pair")
                            else:
                                best = (r, j, Dj, vj, "pair")
        worse_ok = 1.6 * E0 + 2.0 if self.tleft() - self.reserve() > 15.0 else E0
        if best is not None and best[4] == "pair" and float(np.linalg.norm(e - best[3])) > worse_ok:
            # the pair's first push alone would do too much harm: the best single one instead
            best = best_single
        if best is None:
            return None
        r, k, D, v, how = best
        r1 = float(np.linalg.norm(e - v))
        if how == "single" and r > accept * E0:
            return None
        cd = cands[k]
        pred = np.array([pose[0] + v[0], pose[1] + v[1], pose[2] + v[2] / (rho * wt)])
        # executed travel: the world model's travel corrected by what the fine pushes so far showed
        Dx = max(1.0, D - (self.bf if self.wm else 0.0))
        cmds, tt = self.build_cmds(cd["cfg"], Dx, cur)
        recs = np.array([[cd["kc"], pose[0], pose[1], pose[2]], [Dx, pred[0], pred[1], pred[2]]])
        out = dict(cfg=cd["cfg"], D=Dx, Dt=D, kc=cd["kc"], pe=r, pred=pred, recs=recs, cmds=cmds, time=tt, E0=E0,
                   fine=how, samples=[(Ds_, v_ / W, t_) for Ds_, v_, t_ in samp[k]])
        if self.wm:
            out["wm_pred"] = pred
            out["wm_err"] = r1
        print("  fine choice: %s, after it %.2f, after the pair %.2f" % (how, r1, r))
        return out

    def choose(self, pose, goal, cands, E0):
        if not cands:
            return None
        # diverse shortlist
        short = []
        for cd in cands:
            ok = True
            for s in short:
                if (cd["cfg"]["arm"] == s["cfg"]["arm"] and np.hypot(*(cd["cfg"]["P0"] - s["cfg"]["P0"])) < 8.0
                        and float(cd["cfg"]["u"] @ s["cfg"]["u"]) > 0.95):
                    ok = False
                    break
            if ok:
                short.append(cd)
            if len(short) >= 12:
                break
        if not self.wm or self.wm_wall > WM_WALL_HARD:
            return short[0]
        # the world model's computing is shared and its speed varies ~10x: spend it mostly on the fine phase
        lean = self.wm_wall > WM_WALL_SOFT or self.wm_speed < 3.0 or E0 > 40.0
        nmax = 4 if lean else 6
        overall = None
        for b0 in (0, nmax):
            batch = short[b0:b0 + nmax]
            if not batch or (b0 > 0 and (lean or not self.wm)):
                break
            res = self.wm_batch(pose, goal, batch, E0, lean)
            if res is None:
                return short[0] if b0 == 0 else (overall[1] if overall is not None else None)
            if res == "none":
                continue
            sc, cd = res
            if overall is None or sc < overall[0]:
                overall = (sc, cd)
            if cd["wm_err"] <= 0.98 * E0:
                return cd
            print("  wm: best predicted err %.1f does not improve on %.1f" % (cd["wm_err"], E0))
        if overall is not None and overall[1]["wm_err"] < E0 - 0.3:
            return overall[1]
        if overall is None:
            print("  wm: no candidate usable; taking the analytic best")
            return short[0]
        return None

    def wm_batch(self, pose, goal, batch, E0, lean):
        """World-model rollouts of a batch of candidates (with travel variants): (score, best) or "none" or None."""
        sims = []
        cur = self.cur_tcp()
        fine = E0 <= 15.0
        if fine:
            batch = batch[:3] if lean else batch[:4]
        for cd in batch:
            span = cd["D"] - cd["kc"]
            if not fine:
                sims.append(cd)
                if lean:
                    Ds = []
                else:
                    Ds = [cd["kc"] + 0.65 * span] if span > 6.0 else [cd["D"] + 3.0]
            else:
                # a line search over the travel around the expected contact (it may be a few mm off)
                kc = cd["kc"]
                Ds = [kc - 2.0, kc + 0.5, kc + 2.5, kc + 4.5, kc + 7.0]
                if lean:
                    Ds = [kc - 1.5, kc + 1.5, kc + 4.0]
                Ds = [x for x in Ds if x > 0.5]
            for D2 in Ds:
                cmds, tt = self.build_cmds(cd["cfg"], D2, cur)
                v = dict(cd)
                v["D"] = D2
                v["cmds"] = cmds
                v["time"] = tt
                j = int(np.clip(np.searchsorted(cd["recs"][:, 0], D2 + self.ba[cd["cfg"]["kind"]]), 0,
                                len(cd["recs"]) - 1))
                v["pred"] = cd["recs"][j, 1:4].copy()
                sims.append(v)
        res = self.wm_eval(pose, sims)
        if res is None:
            return None
        # calibrate the push model against the world model's predictions
        try:
            acc = None
            for cd, rr in zip(sims, res):
                if rr is None or rr["refused"]:
                    continue
                e = self.calib_errs(pose, cd, rr["pose"], cd["D"])
                acc = e if acc is None else acc + e
            self.calib_update(acc, 0.3, "wm")
        except Exception as ex:
            print("  calibration failed", repr(ex))
        best = None
        for cd, rr in zip(sims, res):
            if rr is None:
                continue
            if rr["refused"] or rr["gripped"] or rr["tilt"] > 2.0:
                continue
            wp = rr["pose"].copy()
            dv = wp[:2] - pose[:2]
            nd = float(np.linalg.norm(dv))
            if nd > 1.0 and abs(self.bw) > 0.2:
                f = max(0.0, (nd + self.bw) / nd)
                wp[:2] = pose[:2] + f * dv
                wp[2] = pose[2] + f * wrap(wp[2] - pose[2])
            cd["wm_raw"] = rr["pose"].copy()
            e = pose_err(self.tpl, wp, goal, rot_weight(pose, goal))
            if DEBUG:
                pa = cd["pred"]
                print("    cand %s %s u=(%.2f,%.2f) D=%.1f: analytic d=(%.1f, %.1f, %.1f) wm d=(%.1f, %.1f, %.1f) "
                      "err %.1f" % (cd["cfg"]["arm"], cd["cfg"]["kind"], cd["cfg"]["u"][0], cd["cfg"]["u"][1],
                                    cd["D"], pa[0] - pose[0], pa[1] - pose[1], math.degrees(wrap(pa[2] - pose[2])),
                                    rr["pose"][0] - pose[0], rr["pose"][1] - pose[1],
                                    math.degrees(wrap(rr["pose"][2] - pose[2])), e))
            sc = e + LAMBDA_T * cd["time"]
            cd["wm_pred"] = wp
            cd["wm_err"] = e
            if best is None or sc < best[0]:
                best = (sc, cd)
        if best is None:
            return "none"
        return best

    # ---- execution
    def chunk_push(self, arm, tcp0, u, pos, D, tz, a, c):
        n = 0
        while pos < D - 0.3 and n < 80:
            n += 1
            if self.tleft() < self.reserve() + 1.0:
                self.push_done = False
                break
            nxt = min(D, pos + 5.0)
            q = tcp0 + nxt * u
            r = self.mv(arm, (q[0], q[1], tz), a, c)
            pos = nxt
            if not r.get("moved", False) or "short" in str(r.get("why", "")):
                print("  push held up:", r.get("why", ""))
                self.push_done = False
                break

    def execute(self, cd):
        cfg = cd["cfg"]
        D = cd["D"]
        arm = cfg["arm"]
        u = np.asarray(cfg["u"], dtype=float)
        a, c, tz, ztr = cfg["a"], cfg["c"], cfg["tz"], cfg["ztr"]
        tcp0 = cfg["tcp0"]
        key = (cfg["kind"], cfg["tilt"], cfg["P0"][0], cfg["P0"][1], math.atan2(u[1], u[0]))
        self.activate(arm)
        p, st = self.tcp(arm)
        if p[2] < ztr - 3.0:
            self.mv(arm, (p[0], p[1], ztr), st["approach_dir"], st["closing_dir"])
        r = self.goto(arm, (tcp0[0], tcp0[1], ztr), a, c, zmin=ztr)
        if "short" in str(r.get("why", "")):
            print("  transit held up:", r.get("why", ""))
            self.bad.append(key)
            p, st = self.tcp(arm)
            self.mv(arm, (p[0], p[1], p[2] + 40.0), st["approach_dir"], st["closing_dir"])
            self.mode[arm] = "free"
            return False
        if not r.get("moved", False):
            # turn the gripper first, higher up, then go
            p, st = self.tcp(arm)
            r1 = self.mv(arm, (p[0], p[1], max(p[2], ztr + 60.0)), a, c)
            if r1.get("moved", False):
                self.mode[arm] = "free"
                r = self.mv(arm, (tcp0[0], tcp0[1], ztr), a, c)
        if not r.get("moved", False):
            print("  transit refused:", r.get("why", ""))
            self.bad.append(key)
            return False
        self.mode[arm] = "free"
        r = self.mv(arm, (tcp0[0], tcp0[1], tz), a, c)
        if not r.get("moved", False) or not r.get("done", False):
            print("  descent failed:", r.get("why", ""))
            self.bad.append(key)
            p, st = self.tcp(arm)
            self.mv(arm, (p[0], p[1], ztr), a, c)
            return False
        end = tcp0 + D * u
        self.push_done = True
        if not self.heavy:
            r = self.mv(arm, (end[0], end[1], tz), a, c, True)
            if not r.get("moved", False):
                print("  push refused:", r.get("why", ""))
                self.bad.append(key)
                p, st = self.tcp(arm)
                self.mv(arm, (p[0], p[1], ztr), a, c)
                return False
            p, st = self.tcp(arm)
            prog = float((p[:2] - tcp0) @ u)
            if prog < D - 3.0 and "contact" not in str(r.get("why", "")):
                self.push_done = False
            if prog < D - 1.5 and "contact" in str(r.get("why", "")):
                # often only the knock of meeting the object: go on slowly from where it stopped
                r2 = self.mv(arm, (end[0], end[1], tz), a, c, True)
                p, st = self.tcp(arm)
                prog2 = float((p[:2] - tcp0) @ u)
                if prog2 < D - 1.5 and "contact" in str(r2.get("why", "")):
                    print("  stopped on contact at %.1f, then %.1f of %.1f mm: pushing in steps" % (prog, prog2, D))
                    if prog2 - prog < 3.0:
                        self.early += 1
                        if self.early >= 2:
                            self.heavy = True
                    self.chunk_push(arm, tcp0, u, max(0.0, prog2), D, tz, a, c)
        else:
            pre = max(0.0, cd["kc"] - 4.0)
            if pre > 0.5:
                q = tcp0 + pre * u
                self.mv(arm, (q[0], q[1], tz), a, c)
            self.chunk_push(arm, tcp0, u, pre, D, tz, a, c)
        p, st = self.tcp(arm)
        bk = p[:2] - 5.0 * u
        self.mv(arm, (bk[0], bk[1], tz), a, c)
        self.mv(arm, (bk[0], bk[1], ztr), a, c)
        return True

    def to_obs(self, arm, pose):
        """Move the arm that just pushed to a nearby pose from where neither it nor its links hide the object from
        the head camera."""
        try:
            p, st = self.tcp(arm)
            q = self.obs_point(arm, pose, p[:2])
            if q is None:
                return False
            r = self.mv(arm, (q[0], q[1], q[2]), DOWN, st["closing_dir"])
            return bool(r.get("moved", False))
        except Exception as e:
            print("to_obs failed", repr(e))
            return False

    def obs_point(self, arm, pose, cur_xy):
        tpl = self.tpl
        base = BASES[arm]
        eye = self.eye
        Rr = tpl.rmax + 45.0
        z = self.H + 90.0
        best = None
        for k in range(16):
            ang = 2.0 * math.pi * k / 16.0
            q = np.array([pose[0] + Rr * math.cos(ang), pose[1] + Rr * math.sin(ang)])
            if arm == "left" and q[0] > XLIM:
                continue
            if arm == "right" and q[0] < -XLIM:
                continue
            rb = float(np.linalg.norm(q - base))
            if rb > 460.0 or rb < 190.0 or q[1] < -330.0:
                continue
            pts = [(q[0], q[1], z + dz) for dz in (0.0, 60.0, 120.0, 200.0)]
            cdir = unit(q - base)
            sdir = np.array([-cdir[1], cdir[0]])
            for sgn in (-1.0, 1.0):
                w = q + sgn * 70.0 * sdir
                pts.append((w[0], w[1], z + 100.0))
            for f in (0.2, 0.4, 0.6, 0.8):
                w = base * (1.0 - f) + q * f
                pts.append((w[0], w[1], 150.0 * (1.0 - f) + (z + 150.0) * f))
            P = np.array(pts)
            t = (eye[2] - self.H) / np.maximum(eye[2] - P[:, 2], 1.0)
            X = eye[None, :] + (P - eye[None, :]) * t[:, None]
            hit = tpl.inside_world(X[:, :2], pose, dil=20.0).any()
            if hit:
                continue
            d = float(np.linalg.norm(q - cur_xy))
            if best is None or d < best[0]:
                best = (d, q)
        if best is None:
            return None
        return (best[1][0], best[1][1], z)

    # ---- main loop
    def loop(self):
        fails = 0
        stuck = 0
        for it in range(60):
            tl = self.tleft()
            if tl < self.reserve() + 5.0:
                print("time is short: stopping")
                break
            goal = self.pick_goal(self.pose)
            cov = coverage(self.tpl, self.pose, goal)
            E0 = pose_err(self.tpl, self.pose, goal)
            target = 0.975 if tl > 30.0 else 0.965
            print("t=%.1f pose (%.1f, %.1f, %.1f) err %.2f mm cov %.3f slide %.1f" % (
                100.0 - tl, self.pose[0], self.pose[1], math.degrees(self.pose[2]), E0, cov, self.slide))
            if RESIDUAL and cov >= target and self.n_resid < 3 and self.pose_wrist and self.last_wrist is not None \
                    and tl > 12.0:
                # check against what of the mark still shows around the object, in the same image
                self.n_resid += 1
                try:
                    rg = residual_goal(self.last_wrist, self.tpl, self.H, self.pose, goal)
                except Exception as ex:
                    print("  residual check failed", repr(ex))
                    rg = None
                if rg is not None:
                    g2, sc, nm, mpx = rg
                    sh = pose_err(self.tpl, g2, goal)
                    if DEBUG:
                        img = np.asarray(self.last_wrist.rgb).copy()
                        img[mpx] = (255, 0, 0)
                        self.show("residual mark pixels", img)
                    print("  residual: %d mark cells show around the object; goal moves %.2f mm (%.2f, %.2f, %.2f deg)"
                          % (nm, sh, g2[0] - goal[0], g2[1] - goal[1], math.degrees(wrap(g2[2] - goal[2]))))
                    if 0.3 < sh < 4.0:
                        self.shift_goals(goal, g2, 0.75)
                        goal = self.pick_goal(self.pose)
                        cov = coverage(self.tpl, self.pose, goal)
                        E0 = pose_err(self.tpl, self.pose, goal)
                        print("  -> err %.2f mm cov %.3f" % (E0, cov))
            if DUAL and cov >= target and self.pose_wrist and self.last_wrist is not None and self.n_dual < 3 \
                    and tl > self.reserve() + 6.0 and self.last_arm in self.mount:
                # each wrist view puts the object ~0.7 mm towards its camera: check from the other side, average
                self.n_dual += 1
                self.pose_wrist = False
                try:
                    tgt = np.array([goal[0], goal[1], 0.0])
                    v2 = self.wrist_look(self.last_arm, tgt, away=np.asarray(self.last_wrist.eye))
                    if v2 is not None:
                        p2, s2, k2 = measure_object(v2, self.tpl, self.H, self.pose)
                        print("  second view: (%.1f, %.1f, %.1f) score %.2f known %.2f" % (
                            p2[0], p2[1], math.degrees(p2[2]), s2, k2))
                        if s2 >= 0.7 and k2 >= 0.85 and pose_err(self.tpl, p2, self.pose) < 6.0:
                            p = self.pose.copy()
                            avg = np.array([0.5 * (p[0] + p2[0]), 0.5 * (p[1] + p2[1]),
                                            p[2] + 0.5 * wrap(p2[2] - p[2])])
                            self.pose = avg
                            goal = self.pick_goal(self.pose)
                            cov = coverage(self.tpl, self.pose, goal)
                            E0 = pose_err(self.tpl, self.pose, goal)
                            print("  -> averaged (%.1f, %.1f, %.1f): err %.2f mm cov %.3f" % (
                                avg[0], avg[1], math.degrees(avg[2]), E0, cov))
                except Exception as ex:
                    print("  second view failed", repr(ex))
            if cov >= target:
                break
            t0 = time.time()
            cd = None
            cands = []
            if E0 <= 12.0:
                try:
                    cd = self.plan_fine(self.pose, goal)
                except Exception as ex:
                    print("  fine planning failed", repr(ex))
                    cd = None
            if cd is None:
                cands, E0 = self.plan(self.pose, goal)
                cd = self.choose(self.pose, goal, cands, E0)
            if cd is None and self.relaxed < 4 and tl > 20.0 and cov < target:
                # nothing improves enough: rather than stop short, take any improvement, else the best push there is
                self.relaxed += 1
                if E0 <= 25.0:
                    try:
                        cd = self.plan_fine(self.pose, goal, accept=1.0)
                    except Exception as ex:
                        print("  fine planning failed", repr(ex))
                        cd = None
                if cd is None:
                    cands, E0 = self.plan(self.pose, goal, relax=True)
                    if cands:
                        cd = cands[0]
                if cd is not None:
                    print("  no clearly improving push: trying the best available (%d)" % self.relaxed)
            tp = time.time() - t0
            if cd is None:
                print("no useful push found (%d candidates)" % len(cands))
                break
            cfg = cd["cfg"]
            wmp = cd.get("wm_pred")
            print("  push %s %s tilt %.0f u=(%.2f, %.2f) D=%.1f kc=%.1f pred err %.2f wm err %s (plan %.1fs, %d cands)"
                  % (cfg["arm"], cfg["kind"], cfg["tilt"], cfg["u"][0], cfg["u"][1], cd["D"], cd["kc"], cd["pe"],
                     ("%.2f" % cd["wm_err"]) if "wm_err" in cd else "-", tp, len(cands)))
            old = self.pose.copy()
            ok = self.execute(cd)
            if not ok:
                fails += 1
                if fails > 8:
                    break
                continue
            pred = wmp if wmp is not None else cd["pred"]
            pose, sc = None, 0.0
            if pose_err(self.tpl, pred, goal) < 25.0 and cfg["arm"] in self.mount and self.tleft() > 20.0:
                pose, sc = self.observe_wrist(cfg["arm"], pred, goal)
            self.pose_wrist = pose is not None
            if pose is None:
                self.to_obs(cfg["arm"], pred)
                pose, sc = self.observe(pred)
            if sc < 0.5:
                print("  object not found after push; using prediction")
                self.pose = np.array(pred, dtype=float)
                continue
            print("  -> pose (%.1f, %.1f, %.1f); predicted (%.1f, %.1f, %.1f)" % (
                pose[0], pose[1], math.degrees(pose[2]), pred[0], pred[1], math.degrees(pred[2])))
            moved = float(np.linalg.norm(pose[:2] - old[:2])) + self.tpl.rho * abs(wrap(pose[2] - old[2]))
            kind = cfg["kind"]
            recs = cd["recs"]
            if moved < 0.8:
                stuck += 1
                self.bad.append((cfg["kind"], cfg["tilt"], cfg["P0"][0], cfg["P0"][1],
                                 math.atan2(cfg["u"][1], cfg["u"][0])))
                # the contact is further than this push went (only if the push went all the way)
                if self.push_done and cd["D"] - cd["kc"] < 15.0 and "fine" not in cd:
                    self.ba[kind] = float(max(-12.0, min(self.ba[kind], cd["kc"] - cd["D"] - 0.7)))
                if self.push_done and "fine" in cd:
                    self.bf = float(max(-6.0, self.bf - 1.2))
                print("  the push did not move the object (%d); bias %s -> %.1f" % (stuck, kind, self.ba[kind]))
            elif not self.push_done:
                print("  the push was cut short: no calibration")
            elif "fine" in cd and cd.get("samples") and self.wm:
                # the turn it made against the turn predicted (the prediction already had k_rot in it)
                rp = wrap(cd["pred"][2] - old[2])
                ra = wrap(pose[2] - old[2])
                if abs(rp) > math.radians(0.6):
                    ratio = float(np.clip(ra / (rp / max(self.k_rot, 0.05)), 0.0, 1.5))
                    self.k_rot = float(np.clip(0.5 * self.k_rot + 0.5 * ratio, 0.15, 1.3))
                    print("  turn made %.2f deg of %.2f predicted: k_rot %.2f" % (
                        math.degrees(ra), math.degrees(rp), self.k_rot))
                # where on the world model's travel curve the real outcome lies
                rho = self.tpl.rho
                va = np.array([pose[0] - old[0], pose[1] - old[1], rho * wrap(pose[2] - old[2])])
                vp = np.array([cd["pred"][0] - old[0], cd["pred"][1] - old[1], rho * wrap(cd["pred"][2] - old[2])])
                nv = float(np.linalg.norm(vp))
                if nv > 0.5:
                    dirv = vp / nv
                    pts = sorted((float(D), float(v @ dirv)) for D, v, t in cd["samples"])
                    a = float(va @ dirv)
                    Ds = np.array([p[0] for p in pts])
                    ms = np.maximum.accumulate(np.array([p[1] for p in pts]))
                    if len(Ds) >= 2 and ms[-1] > ms[0] + 0.3:
                        Dm = float(np.interp(a, ms, Ds, left=Ds[0] - 1.0, right=Ds[-1] + (a - ms[-1])))
                        bf_obs = float(np.clip(Dm - cd["D"], -6.0, 6.0))
                        self.bf = 0.5 * self.bf + 0.5 * bf_obs
                        print("  fine travel bias -> %.1f (observed %.1f)" % (self.bf, bf_obs))
            else:
                # analytic bias: where along the predicted path the object actually is
                errs = np.sqrt((recs[:, 1] - pose[0]) ** 2 + (recs[:, 2] - pose[1]) ** 2
                               + (self.tpl.rho * ((recs[:, 3] - pose[2] + math.pi) % (2 * math.pi) - math.pi)) ** 2)
                j = int(np.argmin(errs))
                tau = float(recs[j, 0])
                if j == len(recs) - 1:
                    tau += float(errs[j])
                e0 = math.sqrt((old[0] - pose[0]) ** 2 + (old[1] - pose[1]) ** 2)
                if j == 0 and e0 < float(errs[0]):
                    tau = cd["kc"]
                if float(errs[j]) < 0.5 * moved + 2.0 and "fine" not in cd:
                    b_obs = float(np.clip(tau - cd["D"], -12.0, 25.0))
                    self.ba[kind] = 0.5 * self.ba[kind] + 0.5 * b_obs
                # world-model bias along its predicted motion
                if "wm_raw" in cd:
                    wr = cd["wm_raw"]
                    dv = wr[:2] - old[:2]
                    nd = float(np.linalg.norm(dv))
                    if nd > 2.0:
                        bw_obs = float((pose[:2] - wr[:2]) @ (dv / nd))
                        self.bw = float(np.clip(0.5 * self.bw + 0.5 * bw_obs, -12.0, 25.0))
                print("  biases: A %.1f B %.1f wm %.1f" % (self.ba["A"], self.ba["B"], self.bw))
                if moved > 3.0:
                    try:
                        self.calib_update(self.calib_errs(old, cd, pose, cd["D"]), 0.5, "real")
                    except Exception as ex:
                        print("  calibration failed", repr(ex))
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


def probe_views(rn):
    """PROBE: the object's and the mark's poses as measured from several views (nothing is pushed)."""
    tpl = rn.tpl
    obj = rn.pose.copy()
    goal = rn.goals[0]["pose"].copy()
    print("PROBE template centre (%.2f, %.2f); H %.2f; goal (%.2f, %.2f, %.2f)" % (
        obj[0], obj[1], rn.H, goal[0], goal[1], math.degrees(goal[2])))
    v = rn.look()
    with np.errstate(invalid="ignore"):
        zt = np.nanmedian(v.Z[v.fin & (np.abs(v.Z) < 3.0)])
    p, s, k = measure_object(v, tpl, rn.H, obj)
    print("PROBE head: table z %.2f; object (%.2f, %.2f, %.2f) iou %.3f" % (zt, p[0], p[1], math.degrees(p[2]), s))
    for arm in ("left", "right"):
        for k in range(6):
            if rn.tleft() < 15.0:
                return
            psi = 2.0 * math.pi * k / 6.0
            for what, tgt in (("obj", obj), ("mark", goal)):
                m = rn.mount.get(arm)
                if m is None:
                    continue
                c = np.array([math.cos(psi), math.sin(psi), 0.0])
                tcp = m.tcp_for(DOWN, c, np.array([tgt[0], tgt[1], 0.0]), 280.0)
                if PROBE is False:
                    continue
                if arm == "left" and tcp[0] > XLIM + 60.0 or arm == "right" and tcp[0] < -XLIM - 60.0:
                    continue
                if np.linalg.norm(tcp[:2] - BASES[arm]) > 420.0:
                    continue
                r = rn.safe_goto(arm, tcp, DOWN, c)
                if not r.get("moved", False) or "short" in str(r.get("why", "")):
                    continue
                rn.mode[arm] = "free"
                try:
                    vw = View(rn.r.look([arm + "_wrist"])[arm + "_wrist"])
                except Exception:
                    continue
                with np.errstate(invalid="ignore"):
                    zt = np.nanmedian(vw.Z[vw.fin & (np.abs(vw.Z) < 3.0)])
                    ztop = np.nanmedian(vw.Z[vw.fin & (np.abs(vw.Z - rn.H) < 3.0)])
                cam = np.asarray(vw.eye)
                if what == "obj":
                    p, s, kf = measure_object(vw, tpl, rn.H, obj)
                    print("PROBE %s psi %3d cam (%.0f, %.0f, %.0f): table z %.2f top z %.2f; object (%.2f, %.2f, %.2f) "
                          "iou %.3f known %.2f" % (arm, round(math.degrees(psi)), cam[0], cam[1], cam[2], zt, ztop,
                                                   p[0], p[1], math.degrees(p[2]), s, kf))
                else:
                    gs = rn.wrist_goals(vw, goal)
                    if gs:
                        g = gs[0]["pose"]
                        print("PROBE %s psi %3d cam (%.0f, %.0f, %.0f): table z %.2f; mark (%.2f, %.2f, %.2f) score %.3f"
                              % (arm, round(math.degrees(psi)), cam[0], cam[1], cam[2], zt, g[0], g[1],
                                 math.degrees(g[2]), gs[0]["score"]))
        rn.move_away(arm)


def run(robot, task):
    rn = Runner(robot)
    ok = False
    if PROBE:
        if rn.perceive():
            probe_views(rn)
        rn.finish_all()
        return
    try:
        ok = rn.perceive()
    except Exception as e:
        print("perception error", repr(e))
    if ok:
        rn.wm_init()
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
            # the head camera is coarse (about 2 mm a pixel): only go on when it sees a clear miss
            if cov is None or cov >= 0.92:
                break
    try:
        rn.finish_all()
    except Exception as e:
        print("final finish error", repr(e))
