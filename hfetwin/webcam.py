"""OpenCV side of the real webcam (.venv-pose): capture, camera-in-room solve, lifting MediaPipe poses
into the room frame, drawing.

Lifting: MediaPipe's metric "world landmarks" are hip-centred, sized for an average body and turned
along the view ray to the person rather than the optical axis (measured on the BRIO: reprojection
31 px with the camera axes, 18 px with the ray axes, 14 px after a PnP refinement). lift_pose starts
from the ray rotation, refines it with PnP against the 2D landmarks, solves the translation and fixes
the scale from floor contact.
"""

import math
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np

from . import body, camera

BGR = {"l": (240, 130, 50), "r": (40, 130, 245), "c": (225, 225, 225), "dim": (110, 110, 110)}
# landmarks used to place the body in the camera (face landmarks other than nose/ears would dominate the fit)
FIT_LANDMARKS = [body.LM["nose"], body.LM["left_ear"], body.LM["right_ear"]] + list(
    range(body.LM["left_shoulder"], len(body.LANDMARKS)))


# ---------------------------------------------------------------- capture

def open_webcam(device=0, size=(1280, 720), fps=30, focus=10):
    """Webcam capture at size (V4L2 on Linux, OpenCV's default backend elsewhere). focus: fixed lens focus
    (BRIO: 0 far .. 255 near; 10 is where its autofocus settles on a room), since autofocus would change the
    focal length after calibration; None keeps autofocus."""
    busy = " (only one program can use it: is calibrate_camera.py or pose_stream.py still running?)"
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY)
    if not cap.isOpened():
        raise SystemExit(f"cannot open webcam {device}{busy}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))     # BRIO needs MJPG for 720p+ at 30 fps
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    cap.set(cv2.CAP_PROP_FPS, fps)
    if focus is not None:
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        cap.set(cv2.CAP_PROP_FOCUS, focus)
    # keep the default V4L2 buffer queue: with a single buffer every other frame is dropped (14 instead of 27 fps);
    # LatestFrame drains the queue continuously, so frames do not pile up
    ok, frame = cap.read()
    if not ok or (frame.shape[1], frame.shape[0]) != tuple(size):
        got = None if frame is None else (frame.shape[1], frame.shape[0])
        raise SystemExit(f"webcam {device} gives {got}, wanted {tuple(size)}" + (busy if got is None else ""))
    return cap


class LatestFrame:
    """Reads the webcam in a thread and keeps only the newest frame, so processing never lags behind."""

    def __init__(self, cap):
        self.cap, self.frame, self.t, self.n = cap, None, 0.0, 0
        self.cond = threading.Condition()
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.running:
            ok, frame = self.cap.read()
            t = time.time()
            if not ok:
                time.sleep(0.01)
                continue
            with self.cond:
                self.frame, self.t, self.n = frame, t, self.n + 1
                self.cond.notify_all()

    def next(self, after=0, timeout=3.0):
        """(frame number, capture time, BGR frame) of the first frame newer than `after`."""
        with self.cond:
            if not self.cond.wait_for(lambda: self.n > after, timeout):
                raise RuntimeError("the webcam stopped delivering frames")
            return self.n, self.t, self.frame

    def stop(self):
        self.running = False
        self.thread.join(1.0)
        self.cap.release()


# ---------------------------------------------------------------- camera in the room

def solve_room_camera(obj, img, size, K=None, dist=None):
    """Webcam pose in the room frame from room points seen in the image (clicked, or marker corners).

    With K (from the checkerboard) only the pose is solved. Without it the focal length is estimated
    too (square pixels, centred principal point) and, with 10+ points, the radial term k1. Returns (camera dict, per-point reprojection error [px]).
    """
    obj = np.asarray(obj, np.float64).reshape(-1, 3)
    img = np.asarray(img, np.float64).reshape(-1, 2)
    if K is not None:
        dist = np.zeros(5) if dist is None else np.asarray(dist, np.float64).ravel()
        _, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_SQPNP)
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, dist, rvec, tvec)
    else:
        flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO
                 | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
        if len(obj) < 10:
            flags |= cv2.CALIB_FIX_K1
        _, K, dist, rvecs, tvecs = cv2.calibrateCamera([obj.astype(np.float32)], [img.astype(np.float32)],
                                                       tuple(size), camera.intrinsics_guess(size), np.zeros(5), flags=flags)
        rvec, tvec = rvecs[0], tvecs[0]
    R = cv2.Rodrigues(rvec)[0].T                                   # camera -> room
    cam = {"size": tuple(size), "K": np.asarray(K, np.float64), "dist": np.asarray(dist, np.float64).ravel()[:5],
           "R": R, "C": -R @ np.asarray(tvec, np.float64).ravel(), "calibrated": True}
    err = np.linalg.norm(camera.project(obj, cam)[0] - img, axis=1)
    cam["rms_px"] = float(np.sqrt(np.mean(err ** 2)))
    return cam, err


def _max_field_radius(cam):
    w, h = cam["size"]
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], float)
    return float(np.linalg.norm((corners - cam["K"][:2, 2]) / np.diag(cam["K"])[:2], axis=1).max())


def draw_room(img, cam, segs, color=(80, 220, 255), samples=24):
    """Room wireframe over the webcam image (segments behind or far outside the camera view are skipped)."""
    rmax = 1.25 * _max_field_radius(cam)
    for a, b in segs:
        P = a + (b - a) * np.linspace(0, 1, samples)[:, None]
        Xc = (P - cam["C"]) @ cam["R"]
        ok = (Xc[:, 2] > 0.05) & (np.linalg.norm(Xc[:, :2] / np.maximum(Xc[:, 2:], 1e-6), axis=1) < rmax)
        uv = camera.project(P, cam)[0]
        for i in range(samples - 1):
            if ok[i] and ok[i + 1]:
                cv2.line(img, tuple(np.round(uv[i]).astype(int)), tuple(np.round(uv[i + 1]).astype(int)), color, 1,
                         cv2.LINE_AA)


# ---------------------------------------------------------------- MediaPipe pose -> room frame

def ray_rotation(d):
    """Rotation taking +Z to the unit vector d without roll (camera frame)."""
    z = np.array([0.0, 0.0, 1.0])
    d = np.asarray(d, float) / np.linalg.norm(d)
    axis = np.cross(z, d)
    s, c = np.linalg.norm(axis), float(np.dot(z, d))
    if s < 1e-9:
        return np.eye(3)
    k = axis / s
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * Kx + (1 - c) * Kx @ Kx


def solve_translation(B, xn, w):
    """Translation t (camera frame) such that B + t projects onto the normalised image points xn.

    Linear least squares: x (Z + tz) = X + tx and y (Z + tz) = Y + ty for every point, weighted by w.
    """
    B, xn, w = np.asarray(B, float), np.asarray(xn, float), np.sqrt(np.asarray(w, float))
    A = np.zeros((2 * len(B), 3))
    b = np.zeros(2 * len(B))
    A[0::2, 0], A[0::2, 2], b[0::2] = 1.0, -xn[:, 0], xn[:, 0] * B[:, 2] - B[:, 0]
    A[1::2, 1], A[1::2, 2], b[1::2] = 1.0, -xn[:, 1], xn[:, 1] * B[:, 2] - B[:, 1]
    sw = np.repeat(w, 2)
    return np.linalg.lstsq(A * sw[:, None], b * sw, rcond=None)[0]


class BodyScale:
    """Metric scale of the MediaPipe body, from floor contact.

    One camera only sees the person up to a scale: a bigger person further away projects the same.
    MediaPipe assumes an average body, so the true size and the distance are both off by one factor.
    The factor that puts the lowest heel / toe on the floor fixes both; a running median over frames
    where the feet are clearly visible ignores frames where the person is not standing on the floor.
    """

    def __init__(self, fixed=None, window=300, min_samples=15, lo=0.6, hi=1.6):
        self.fixed, self.lo, self.hi, self.min_samples = fixed, lo, hi, min_samples
        self.samples = deque(maxlen=window)

    @property
    def value(self):
        if self.fixed is not None:
            return float(self.fixed)
        return float(np.median(self.samples)) if len(self.samples) >= self.min_samples else 1.0

    @property
    def converged(self):
        return self.fixed is not None or len(self.samples) >= self.min_samples

    def update(self, Xc, vis, cam, min_vis=0.7):
        """Xc: landmarks in the camera frame at scale 1."""
        feet = [i for i in body.FEET if vis[i] >= min_vis]
        if self.fixed is None and feet and cam.get("calibrated", False):
            m = (np.asarray(Xc, float)[feet] @ cam["R"][2]).min()   # room-z relative to the camera, per unit scale
            s = (body.FOOT_Z - cam["C"][2]) / m if m < -0.3 else 0.0
            if self.lo < s < self.hi:
                self.samples.append(s)
        return self.value


def lift_pose(uv, W, vis, cam, scale):
    """One MediaPipe pose -> its 33 landmarks in the room frame.

    uv: pixel landmarks (33, 2), W: world landmarks (33, 3), vis: visibility (33,), scale: BodyScale.
    Returns (P_room (33, 3), info).
    """
    uv, W, vis = (np.asarray(a, np.float64) for a in (uv, W, vis))
    xn = _undistort(uv, cam)
    use = [i for i in FIT_LANDMARKS if vis[i] > 0.5]
    if len(use) < 6:
        use = sorted(FIT_LANDMARKS, key=lambda i: -vis[i])[:8]
    anchor = body.HIPS if vis[body.HIPS].min() > 0.5 else [body.LM["left_shoulder"], body.LM["right_shoulder"]]
    R0 = ray_rotation(np.append(xn[anchor].mean(axis=0), 1.0))
    t0 = solve_translation(W[use] @ R0.T, xn[use], np.clip(vis[use], 0.05, 1.0))

    def reproj(R, t):
        X = W[use] @ R.T + t
        return float(np.sqrt(np.mean(np.sum((X[:, :2] / X[:, 2:] - xn[use]) ** 2, axis=1)))) * cam["K"][0, 0]

    R, t, e, refined = R0, t0, reproj(R0, t0), False
    rvec, tvec = cv2.solvePnPRefineLM(W[use].reshape(-1, 1, 3), xn[use].reshape(-1, 1, 2), np.eye(3), np.zeros(5),
                                      cv2.Rodrigues(R0)[0], t0.reshape(3, 1).copy())
    R1, t1 = cv2.Rodrigues(rvec)[0], tvec.ravel()
    e1 = reproj(R1, t1) if t1[2] > 0.3 else math.inf
    dev = math.degrees(np.linalg.norm(cv2.Rodrigues(R1 @ R0.T)[0]))
    if e1 < e and dev < 25.0:
        R, t, e, refined = R1, t1, e1, True
    Xc = W @ R.T + t
    s = scale.update(Xc, vis, cam)
    P = (s * Xc) @ cam["R"].T + cam["C"]
    return P, {"reproj_px": round(e, 1), "refined": refined, "ray_dev_deg": round(dev, 1), "scale": round(s, 3),
               "scale_converged": scale.converged}


# ---------------------------------------------------------------- --center mode (no calibration)

def center_placement(scene, webcam_xyz, center_xy=None, pitch_deg=None):
    """Where --center pins the person, and the rotation taking MediaPipe body axes into the room.

    The person stands at center_xy (default: middle of the room's bounding box), seen by a virtual
    webcam at the rough webcam position webcam_xyz, looking down at them by pitch_deg (default: towards
    1 m above the floor at center_xy). Returns (center_xy, R_room_body, pitch_deg).
    """
    P = np.asarray(scene["room"]["polygon"], float)
    c = (P.min(0) + P.max(0)) / 2 if center_xy is None else np.asarray(center_xy, float)
    eye = np.asarray(webcam_xyz, float)
    d = c - eye[:2]
    if pitch_deg is None:
        pitch_deg = math.degrees(math.atan2(eye[2] - 1.0, np.linalg.norm(d)))
    p = math.radians(pitch_deg)
    fwd = math.cos(p) * np.append(d / np.linalg.norm(d), 0.0) + np.array([0.0, 0.0, -math.sin(p)])
    return c, camera.look_at(np.zeros(3), fwd), pitch_deg


def place_body(W, R_room_body, center_xy, scale=1.0):
    """MediaPipe world landmarks -> room frame: pelvis above center_xy, lowest heel / toe on the floor."""
    P = scale * np.asarray(W, float) @ R_room_body.T
    P[:, :2] += np.asarray(center_xy, float) - body.pelvis(P)[:2]
    P[:, 2] += body.FOOT_Z - P[body.FEET, 2].min()
    return P


def level_rotation(W, R_room_body, vis, min_vis=0.5):
    """R_room_body tilted (no turn about the vertical) so that the body's long axis in W is vertical.
    Use while the person stands straight. Returns (new R_room_body, applied tilt [deg])."""
    W = np.asarray(W, float)
    ankles = [body.LM["left_ankle"], body.LM["right_ankle"]]
    base = ankles if min(vis[i] for i in ankles) >= min_vis else body.HIPS
    up = R_room_body @ (W[[body.LM["left_shoulder"], body.LM["right_shoulder"]]].mean(axis=0) - W[base].mean(axis=0))
    tilt = math.degrees(math.acos(np.clip(up[2] / np.linalg.norm(up), -1.0, 1.0)))
    return ray_rotation(up).T @ R_room_body, tilt


# ---------------------------------------------------------------- drawing

def draw_pose(img, uv, vis, min_vis=0.5):
    p = body.named_points(uv)
    v = body.named_visibility(vis)
    for a, b, _ in body.BONES:
        color = BGR[body.side(a) if body.side(a) == body.side(b) else "c"] if min(v[a], v[b]) >= min_vis else BGR["dim"]
        cv2.line(img, tuple(np.round(p[a]).astype(int)), tuple(np.round(p[b]).astype(int)), color, 3, cv2.LINE_AA)
    for name in body.SPHERES:
        color = BGR[body.side(name)] if v[name] >= min_vis else BGR["dim"]
        cv2.circle(img, tuple(np.round(p[name]).astype(int)), 5, color, -1, cv2.LINE_AA)


def put_lines(img, lines, org=(10, 10), color=(255, 255, 255), scale=0.55, bg=(0, 0, 0)):
    """Text block with a dark backdrop so it stays readable over any image; a line may be (text, colour)."""
    x, y = org
    for line in lines:
        text, c = line if isinstance(line, tuple) else (line, color)
        (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        cv2.rectangle(img, (x - 3, y - 2), (x + w + 3, y + h + base + 2), bg, -1)
        cv2.putText(img, text, (x, y + h), cv2.FONT_HERSHEY_SIMPLEX, scale, c, 1, cv2.LINE_AA)
        y += h + base + 6
    return y


# ---------------------------------------------------------------- ArUco markers in the room

def detect_markers(frames, dictionary="DICT_4X4_50"):
    """{id: mean corners (4, 2) px} of the markers found in at least half of the frames."""
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX       # sub-pixel corners for the pose solve
    params.perspectiveRemovePixelPerCell = 8                              # reads small (~30 px) markers reliably
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)), params)
    seen = {}
    for f in frames:
        corners, ids, _ = det.detectMarkers(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f)
        for c, i in zip(corners, [] if ids is None else ids.ravel()):
            seen.setdefault(int(i), []).append(c.reshape(4, 2))
    return {i: np.mean(c, axis=0) for i, c in seen.items() if len(c) >= max(1, len(frames) // 2)}


def detect_lines(img, min_len=50.0):
    """Straight segments (n, 4: x1, y1, x2, y2 px) longer than min_len, by OpenCV's line segment detector."""
    s = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                                                                 if img.ndim == 3 else img)[0]
    s = np.zeros((0, 4)) if s is None else s.reshape(-1, 4).astype(np.float64)
    return s[np.linalg.norm(s[:, 2:] - s[:, :2], axis=1) > min_len]


def _least_squares(fun, x, iters=100):
    """Levenberg-Marquardt with a central-difference Jacobian (small problems)."""
    r = fun(x)
    cost, lam = r @ r, 1e-3
    for _ in range(iters):
        J = np.empty((len(r), len(x)))
        for k in range(len(x)):
            h = 1e-6 * max(1.0, abs(x[k]))
            e = np.zeros_like(x)
            e[k] = h
            J[:, k] = (fun(x + e) - fun(x - e)) / (2 * h)
        A, g = J.T @ J, J.T @ r
        while lam < 1e10:
            dx = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), g)
            r2 = fun(x + dx)
            if r2 @ r2 < cost:
                x, r, cost, lam = x + dx, r2, r2 @ r2, lam * 0.3
                break
            lam *= 10
        else:
            break
        if np.linalg.norm(dx) < 1e-10 * (1 + np.linalg.norm(x)):
            break
    return x


def solve_markers(layout, observed, size, K=None, dist=None, refine=True, prior_m=0.15, edges=(), lines=None,
                  line_filter=None):
    """Webcam pose in the room from ArUco markers, and the lens unless K is given (focal length and k1; with
    lines also the principal point).

    layout: markers.json (corners in the room frame, OpenCV order); observed: detect_markers().
    refine: a bundle adjustment also estimates each marker's offset (prior prior_m) and rotation (prior 5 deg)
        within its plane (the twin's wall or floor) around markers.json, so markers stuck up by eye need no
        tape measure (markers flagged "measured" are held to 5 mm), and with edges the printed size (prior 5 %:
        printers often fit a page to the printable area) unless the layout says size_measured. Without refine the
        corners are taken as they are
        (corners_measured from an earlier refine when present).
    edges: [(a, b, uv)]: a real room edge (floor or ceiling line, wall corner) from a to b in the room frame and
        image points picked on it. They tie the solve to the scanned room, which also fixes the printed size.
    lines: detect_lines() segments. Those that run unambiguously along a room axis (assigned after a first
        solve) constrain the rotation and the lens through their vanishing points, under a robust loss.
    line_filter: (camera, segments) -> mask of the segments to use, e.g. only those on the room's own surfaces
        (furniture need not be square to the room).
    Returns (camera, {id: rms px}, {id: corners (4, 3)}, report).
    """
    marks = {m["id"]: m for m in layout["markers"] if m["id"] in observed}
    ids, n = sorted(marks), len(marks)
    plan = {i: np.array(marks[i]["corners"] if refine else marks[i].get("corners_measured", marks[i]["corners"]),
                        float) for i in ids}
    centre = {i: plan[i].mean(0) for i in ids}
    axes = {i: (_unit_rows(plan[i][1] - plan[i][0]), _unit_rows(plan[i][0] - plan[i][3])) for i in ids}
    local = {i: np.column_stack([(plan[i] - centre[i]) @ axes[i][0], (plan[i] - centre[i]) @ axes[i][1]]) for i in ids}
    sigma = np.array([0.005 if marks[i].get("measured") else prior_m for i in ids])
    img = np.vstack([observed[i] for i in ids])
    K0 = camera.intrinsics_guess(size) if K is None else np.asarray(K, float)
    d0 = np.zeros(5) if dist is None else np.asarray(dist, float).ravel()[:5]
    _, rvec, tvec = cv2.solvePnP(np.vstack([plan[i] for i in ids]), img, K0, d0, flags=cv2.SOLVEPNP_SQPNP)
    lens, edges = K is None, list(edges)
    scale = refine and bool(edges) and not layout.get("size_measured")
    j = 10 if lens else 6                                     # rvec, tvec, [log f, k1, principal point shift]

    def unpack(x):
        R = cv2.Rodrigues(x[:3])[0].T
        Kx, dx = K0.copy(), d0.copy()
        if lens:
            Kx[0, 0] = Kx[1, 1] = K0[0, 0] * math.exp(x[6])
            Kx[:2, 2] += x[8:10]
            dx[0] = x[7]
        p = x[j:j + 3 * n].reshape(-1, 3) if refine else np.zeros((n, 3))     # offset (2), rotation per marker
        s = math.exp(x[-1]) if scale else 1.0
        corners = {}
        for i, (du, dv, t) in zip(ids, p):
            q = s * local[i] @ np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])
            corners[i] = centre[i] + (du + q[:, :1]) * axes[i][0] + (dv + q[:, 1:]) * axes[i][1]
        return {"size": tuple(size), "K": Kx, "dist": dx, "R": R, "C": -R @ x[3:6], "calibrated": True}, corners, p

    def residuals(x, segs=None):
        cam, corners, p = unpack(x)
        r = [np.vstack([camera.project(corners[i], cam)[0] for i in ids]).ravel() - img.ravel()]
        if refine:
            r += [p[:, 0] / sigma, p[:, 1] / sigma, p[:, 2] / math.radians(5)]
        if scale:
            r.append(x[-1:] / 0.05)
        if lens:                                              # the principal point needs the vanishing points
            r.append(x[8:10] / (50.0 if segs is not None else 1e-3))
        if edges:
            r.append(_edge_residuals(cam, edges))
        if segs is not None:
            r.append(_huber(_line_residuals(cam, *segs), 2.0))
        return np.concatenate(r)

    x = _least_squares(residuals, np.r_[rvec.ravel(), tvec.ravel(), np.zeros(j - 6), np.zeros(3 * n if refine else 0),
                                        np.zeros(1 if scale else 0)])
    segs = None
    if lines is not None and len(lines):
        L = np.asarray(lines, float)
        mid = (L[:, :2] + L[:, 2:]) / 2
        for c in observed.values():                           # not the marker sheets themselves
            L, mid = (v[np.linalg.norm(mid - c.mean(0), axis=1) > 1.6 * np.linalg.norm(c - c.mean(0), axis=1).max()]
                      for v in (L, mid))
        cam = unpack(x)[0]
        axis = _line_axis(cam, L, max_deg=1.5)
        keep = (axis >= 0) & (line_filter(cam, L) if line_filter else True)
        segs = (L[keep], axis[keep])
        x = _least_squares(lambda x: residuals(x, segs), x)
    cam, corners, p = unpack(x)
    uv = {i: camera.project(corners[i], cam)[0] for i in ids}
    rms = {i: float(np.sqrt(np.mean(np.sum((uv[i] - observed[i]) ** 2, 1)))) for i in ids}
    cam["rms_px"] = float(np.sqrt(np.mean([v ** 2 for v in rms.values()])))
    report = {"rotation_deg": {i: float(np.degrees(t)) for i, t in zip(ids, p[:, 2])},
              "print_scale": float(math.exp(x[-1])) if scale else None,
              "edges_rms_px": float(np.sqrt(np.mean(_edge_residuals(cam, edges) ** 2))) if edges else None,
              "lines": 0 if segs is None else len(segs[0]),
              "lines_median_px": None if segs is None else float(np.median(np.abs(_line_residuals(cam, *segs))))}
    return cam, rms, corners, report


def rays(cam, uv):
    """Room-frame directions (n, 3) of the viewing rays through pixels uv (n, 2)."""
    return np.column_stack([_undistort(uv, cam), np.ones(len(np.reshape(uv, (-1, 2))))]) @ cam["R"].T


def _undistort(uv, cam):
    """Normalized image coordinates of pixels (a fixed iteration count keeps it smooth for the Jacobian)."""
    return cv2.undistortPoints(np.asarray(uv, np.float64).reshape(-1, 1, 2), cam["K"], cam["dist"],
                               criteria=(cv2.TERM_CRITERIA_COUNT, 20, 0.0)).reshape(-1, 2)


def _line_axis(cam, segs, max_deg):
    """Room axis (0 x, 1 y, 2 z) each segment runs along, i.e. the plane through the camera and the segment
    contains it within max_deg; -1 when none does, or when a second axis comes within 3 max_deg (a segment
    on the line through two vanishing points, e.g. near the horizon, fits both)."""
    a, b = (np.column_stack([_undistort(segs[:, k:k + 2], cam), np.ones(len(segs))]) for k in (0, 2))
    nrm = np.cross(a, b)
    off = np.degrees(np.arcsin(np.clip(np.abs(nrm @ cam["R"].T) / np.linalg.norm(nrm, axis=1, keepdims=True), 0, 1)))
    first, second = np.sort(off, 1)[:, :2].T
    return np.where((first < max_deg) & (second > 3 * max_deg), np.argmin(off, 1), -1)


def _line_residuals(cam, segs, axis):
    """Pixel distance of each segment's first end from the line through its midpoint and the vanishing point
    of its room axis (row k of R is room axis k in camera coordinates)."""
    a, b = _undistort(segs[:, :2], cam), _undistort(segs[:, 2:], cam)
    m = np.cross(cam["R"][axis], np.column_stack([(a + b) / 2, np.ones(len(a))]))
    return cam["K"][0, 0] * np.sum(m * np.column_stack([a, np.ones(len(a))]), 1) / np.linalg.norm(m[:, :2], axis=1)


def _edge_residuals(cam, edges, samples=200):
    """Pixel distance of each picked point from the projection of its room edge (the part in view)."""
    rmax = 1.25 * _max_field_radius(cam)
    out = []
    for a, b, uv in edges:
        a, b = np.asarray(a, float), np.asarray(b, float)
        P = a + (b - a) * np.linspace(0, 1, samples)[:, None]
        Xc = (P - cam["C"]) @ cam["R"]
        ok = (Xc[:, 2] > 0.05) & (np.linalg.norm(Xc[:, :2] / np.maximum(Xc[:, 2:], 1e-6), axis=1) < rmax)
        q = camera.project(P[ok], cam)[0]
        d = q[1:] - q[:-1]
        p = np.asarray(uv, float)[:, None, :]
        t = np.clip(np.sum((p - q[:-1]) * d, 2) / np.maximum(np.sum(d * d, 1), 1e-12), 0, 1)
        out.append(np.min(np.linalg.norm(q[:-1] + t[..., None] * d - p, axis=2), axis=1))
    return np.concatenate(out) if out else np.zeros(0)


def _huber(r, delta):
    """Residuals whose squares are the Huber loss (quadratic up to delta, then linear)."""
    a = np.abs(r)
    return np.where(a <= delta, r, np.sign(r) * np.sqrt(np.maximum(2 * delta * a - delta ** 2, 0.0)))


def _unit_rows(v):
    return v / np.linalg.norm(v)
