"""Virtual occupant: a scripted person in the twin, seen by a simulated webcam (numpy only).

It stands in for the real front end (webcam + MediaPipe + lifting) so that everything downstream
(recording, replay, REBA, overload events) runs on data with known ground truth.

Kinematics. A frame is the state vector Q: pelvis (hip-centre) position and heading, trunk / neck /
arm angles in exactly the definitions body.angles() reports, and the two ankle positions; the legs
follow by two-link IK, so feet stay planted on the floor. landmarks() maps states to MediaPipe's 33
landmarks.

Behaviour. Script strings activities together: walking along A* paths through the furniture's free
space with planned footsteps, and posture changes with minimum-jerk timing. Targets come from
room.Furniture (approach points, seats), so a rearranged twin changes paths and targets.

Perception. observe() does to the landmarks what one webcam does: drops points outside the field
of view or behind furniture (low visibility), adds noise that grows with distance and is largest
along the view ray, and applies the same One Euro filter as the live pipeline.
"""

import heapq
import math

import numpy as np

from . import body, camera, room, session

Q_NAMES = ["x", "y", "z", "yaw", "trunk_flex", "trunk_lat", "trunk_twist", "neck_flex",
           "shoulder_flex_l", "shoulder_abd_l", "elbow_flex_l", "shoulder_flex_r", "shoulder_abd_r", "elbow_flex_r",
           "ankle_l_x", "ankle_l_y", "ankle_l_z", "foot_l_yaw", "ankle_r_x", "ankle_r_y", "ankle_r_z", "foot_r_yaw"]
I = {n: i for i, n in enumerate(Q_NAMES)}
ANKLE = {"l": slice(14, 17), "r": slice(18, 21)}
FOOT_YAW = {"l": 17, "r": 21}
YAWS = [I["yaw"], 17, 21]
SIGN = {"l": -1.0, "r": 1.0}

# segment lengths of an average adult [m] (stature about 1.70 m)
TRUNK, NECK, SHOULDER, HIP = 0.50, 0.16, 0.19, 0.10
UPPER_ARM, FOREARM, THIGH, SHANK = 0.30, 0.26, 0.43, 0.43
ANKLE_Z = body.FOOT_Z + 0.06          # ankle height with the foot flat on the floor
STAND_Z = 0.948                       # pelvis height standing with soft knees (about 8 deg)
LEG_MAX = THIGH + SHANK - 1e-4

_Z = np.array([0.0, 0.0, 1.0])


_unit = body._unit


def _dir(yaw_deg):
    """Forward and right unit vectors (..., 3) of a heading."""
    a = np.radians(yaw_deg)
    z = np.zeros_like(a)
    return np.stack([-np.sin(a), np.cos(a), z], -1), np.stack([np.cos(a), np.sin(a), z], -1)


def landmarks(Q):
    """States (T, 22) -> MediaPipe landmarks (T, 33, 3) in the room frame."""
    Q = np.atleast_2d(np.asarray(Q, float))
    fwd_h, right_h = _dir(Q[:, I["yaw"]])
    tf, tl = np.radians(Q[:, I["trunk_flex"]]), np.radians(Q[:, I["trunk_lat"]])
    up = _unit(np.tan(tf)[:, None] * fwd_h + np.tan(tl)[:, None] * right_h + _Z)
    tw = np.radians(Q[:, I["yaw"]] + Q[:, I["trunk_twist"]])
    h = np.stack([np.cos(tw), np.sin(tw), np.zeros_like(tw)], -1)      # shoulder line seen from above
    right = _unit(h - (np.sum(h * up, -1) / up[:, 2])[:, None] * _Z)    # ... made perpendicular to the trunk
    fwd = np.cross(up, right)
    pel = Q[:, :3]
    neck = pel + TRUNK * up
    nf = np.radians(Q[:, I["neck_flex"]])[:, None]
    h_up, h_fwd = np.cos(nf) * up + np.sin(nf) * fwd, np.cos(nf) * fwd - np.sin(nf) * up
    head = neck + NECK * h_up
    P = np.zeros((len(Q), len(body.LANDMARKS), 3))

    def put(name, v):
        P[:, body.LM[name]] = v

    put("nose", head + 0.10 * h_fwd - 0.01 * h_up)
    for s, side in (("l", "left"), ("r", "right")):
        g = SIGN[s]
        out = g * right
        put(f"{side}_ear", head + g * 0.075 * right)
        for k, name in enumerate(("eye_inner", "eye", "eye_outer")):
            put(f"{side}_{name}", head + 0.085 * h_fwd + 0.025 * h_up + g * (0.015 + 0.015 * k) * right)
        put(f"mouth_{side}", head + 0.09 * h_fwd - 0.045 * h_up + g * 0.025 * right)
        shoulder = neck + g * SHOULDER * right
        arm, bend = body.swing(-up, fwd, out, Q[:, I[f"shoulder_flex_{s}"]], Q[:, I[f"shoulder_abd_{s}"]])
        elbow = shoulder + UPPER_ARM * arm
        e = np.radians(Q[:, I[f"elbow_flex_{s}"]])[:, None]
        fore = np.cos(e) * arm + np.sin(e) * bend
        wrist = elbow + FOREARM * fore
        lat = _unit(out - np.sum(out * fore, -1, keepdims=True) * fore)
        put(f"{side}_shoulder", shoulder)
        put(f"{side}_elbow", elbow)
        put(f"{side}_wrist", wrist)
        put(f"{side}_pinky", wrist + 0.08 * fore + 0.03 * lat)
        put(f"{side}_index", wrist + 0.09 * fore - 0.01 * lat)
        put(f"{side}_thumb", wrist + 0.05 * fore - 0.04 * lat)
        # leg: two-link IK from the hip to the ankle target, knee towards the foot's forward direction
        hip = pel + g * HIP * right_h
        d = Q[:, ANKLE[s]] - hip
        L = np.linalg.norm(d, axis=-1, keepdims=True)
        dh = d / np.maximum(L, 1e-9)
        L = np.clip(L, 0.2, LEG_MAX)
        ankle = hip + L * dh
        ffwd, _ = _dir(Q[:, FOOT_YAW[s]])
        k = ffwd - np.sum(ffwd * dh, -1, keepdims=True) * dh
        k = np.where(np.linalg.norm(k, axis=-1, keepdims=True) > 1e-6, _unit(k), fwd_h)
        knee = hip + 0.5 * L * dh + np.sqrt(np.maximum(THIGH ** 2 - (0.5 * L) ** 2, 0.0)) * k
        put(f"{side}_hip", hip)
        put(f"{side}_knee", knee)
        put(f"{side}_ankle", ankle)
        put(f"{side}_heel", ankle - 0.05 * ffwd - 0.06 * _Z)
        put(f"{side}_foot_index", ankle + 0.15 * ffwd - 0.06 * _Z)
    return P


def standing(xy, yaw, **angles):
    """Relaxed upright state at xy facing yaw, feet under the hips; angles override the defaults."""
    q = np.zeros(len(Q_NAMES))
    q[[I["x"], I["y"], I["z"], I["yaw"]]] = *xy, STAND_Z, yaw
    q[[I["trunk_flex"], I["neck_flex"]]] = 2.0, 6.0
    for s in "lr":
        q[[I[f"shoulder_flex_{s}"], I[f"shoulder_abd_{s}"], I[f"elbow_flex_{s}"]]] = 4.0, 7.0, 12.0
    q[ANKLE["l"].start:] = np.concatenate([np.r_[p, yaw] for p in feet(xy, yaw)])
    for k, v in angles.items():
        q[I[k]] = v
    return q


def feet(xy, yaw, forward=0.0, spread=HIP):
    """Ankle positions (left, right) of feet placed flat beside a pelvis at xy facing yaw."""
    f, r = _dir(yaw)
    c = np.r_[xy, ANKLE_Z] + forward * f
    return c - spread * r, c + spread * r


def _minjerk(u):
    u = np.clip(u, 0.0, 1.0)
    return u ** 3 * (10 - 15 * u + 6 * u * u)


def _lowpass(x, frames):
    """Zero-phase first-order low-pass (forward and backward exponential smoothing)."""
    a = 1.0 - math.exp(-1.0 / max(frames, 1e-9))
    y = np.array(x, float)
    for idx in (range(1, len(y)), range(len(y) - 2, -1, -1)):
        for i in idx:
            y[i] = y[i - 1 if idx.step == 1 else i + 1] + a * (y[i] - y[i - 1 if idx.step == 1 else i + 1])
    return y


def _wrap(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


# ---------------------------------------------------------------- path planning

def plan(free, F, start, goal):
    """Shortest 8-connected path over walkable cells (A*), shortcut by line of sight and rounded.
    Start and goal may lie off the walkable grid (e.g. at a chair): they connect to the nearest cell.
    If furniture cuts the goal off, the path ends at the reachable cell nearest to it.
    Returns (path (N, 2), goal reached)."""
    cells = F.cells[free]
    idx = np.argwhere(free)

    def snap(p):
        return tuple(idx[np.argmin(np.linalg.norm(cells - p, axis=1))])

    a, b = snap(start), snap(goal)
    g, prev, todo = {a: 0.0}, {}, [(0.0, a)]
    while todo:
        _, c = heapq.heappop(todo)
        if c == b:
            break
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                n = (c[0] + di, c[1] + dj)
                if (di or dj) and 0 <= n[0] < free.shape[0] and 0 <= n[1] < free.shape[1] and free[n]:
                    cost = g[c] + math.hypot(di, dj)
                    if cost < g.get(n, math.inf):
                        g[n], prev[n] = cost, c
                        heapq.heappush(todo, (cost + math.hypot(n[0] - b[0], n[1] - b[1]), n))
    reached = b in g
    if not reached:                                       # walled off: stop as close as the free space allows
        b = min(g, key=lambda c: math.hypot(c[0] - b[0], c[1] - b[1]))
        goal = F.cells[b]
    chain = [b]
    while chain[-1] != a:
        chain.append(prev[chain[-1]])
    pts = [F.cells[c] for c in chain[::-1]]

    def clear(p, q):
        u = np.linspace(0, 1, int(np.linalg.norm(q - p) / (0.5 * F.cell)) + 2)[:, None]
        i, j = F._index(p + u * (q - p))
        return bool(free[i, j].all())

    keep = [pts[0]]                                       # string pulling
    k = 0
    while k < len(pts) - 1:
        j = len(pts) - 1
        while j > k + 1 and not clear(pts[k], pts[j]):
            j -= 1
        keep.append(pts[j])
        k = j
    path = np.array([start, *keep, goal], float)
    path = path[np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-6]]
    for _ in range(2):                                    # Chaikin corner cutting, ends fixed
        if len(path) < 3:
            break
        a_, b_ = path[:-1], path[1:]
        path = np.vstack([path[:1], np.column_stack([0.75 * a_ + 0.25 * b_, 0.25 * a_ + 0.75 * b_]).reshape(-1, 2)[1:-1],
                          path[-1:]])
    return path, reached


# ---------------------------------------------------------------- scripted behaviour

class Script:
    """Builds a motion as a sequence of activities. Every method appends frames at `fps` and labels
    them with the activity and the handled load [kg] (an annotation, as an analyst would add)."""

    def __init__(self, furniture, start_xy, start_yaw, fps=30, seed=0):
        self.F, self.fps = furniture, fps
        self.free = furniture.walkable(clearance=0.22)          # half the shoulder width
        self.rng = np.random.default_rng(seed)
        self.Q, self.labels, self.load = [standing(start_xy, start_yaw)[None]], ["standing"], [0.0]
        self.notes = []

    @property
    def q(self):
        return self.Q[-1][-1].copy()

    def _add(self, Q, label, load):
        self.Q.append(Q)
        self.labels += [label] * len(Q)
        self.load += [float(load)] * len(Q)

    def _idle(self, n, idle):
        """Small periodic motions {name: (amplitude deg, frequency Hz)} with random phases."""
        out = np.zeros((n, len(Q_NAMES)))
        t = np.arange(1, n + 1) / self.fps
        for name, (amp, hz) in idle.items():
            out[:, I[name]] = amp * np.sin(2 * np.pi * hz * t + self.rng.uniform(0, 2 * np.pi))
        return out

    def hold(self, seconds, label, load=0.0, idle=None):
        n = int(round(seconds * self.fps))
        idle = {"trunk_flex": (0.6, 0.25), "neck_flex": (1.5, 0.12)} if idle is None else idle
        self._add(self.q + self._idle(n, idle), label, load)

    def move(self, seconds, label, load=0.0, **target):
        """Minimum-jerk change of the named state entries (and/or feet=(left, right) ankle positions);
        a foot that moves more than 3 cm is lifted on the way."""
        q0 = self.q
        q1 = q0.copy()
        new_feet = target.pop("feet", None)
        for k, v in target.items():
            q1[I[k]] = v
        if new_feet is not None:
            for s, foot in zip("lr", new_feet):                # a foot that would move < 3 cm stays planted
                if np.linalg.norm(np.asarray(foot)[:2] - q0[ANKLE[s]][:2]) >= 0.03:
                    q1[ANKLE[s]], q1[FOOT_YAW[s]] = foot, q1[I["yaw"]]
        dq = q1 - q0
        dq[YAWS] = _wrap(dq[YAWS])
        n = max(1, int(round(seconds * self.fps)))
        u = np.arange(1, n + 1) / n
        Q = q0 + _minjerk(u)[:, None] * dq
        for s in "lr":
            step = np.linalg.norm(dq[ANKLE[s]][:2])
            if step > 0.03:
                Q[:, ANKLE[s].start + 2] += min(0.08, 0.03 + 0.2 * step) * np.sin(np.pi * u)
        self._add(Q, label, load)

    def walk(self, goal, face=None, label="walking", speed=0.9, carry=False, load=0.0, turn_rate=150.0):
        """Walk along a planned path to goal (x, y), ending with the feet together facing `face` [deg].
        Large heading changes at the ends are turned on the spot at turn_rate [deg/s]."""
        fps, q0 = self.fps, self.q
        path, reached = plan(self.free, self.F, q0[:2], np.asarray(goal, float))
        if not reached:
            self.notes.append(f"{label}: target {np.round(goal, 2).tolist()} cut off by furniture, stopped "
                              f"{np.linalg.norm(path[-1] - goal):.2f} m short")
        seg = np.diff(path, axis=0)
        cum = np.r_[0.0, np.cumsum(np.linalg.norm(seg, axis=1))]
        S = cum[-1]
        T_step, T_swing = 0.5, 0.33

        def at(s):                                         # pelvis xy at arc length s
            return np.column_stack([np.interp(s, cum, path[:, 0]), np.interp(s, cum, path[:, 1])])

        def course(s):                                     # heading along the path, averaged over +-0.25 m
            d = at(np.minimum(s + 0.25, S)) - at(np.maximum(s - 0.25, 0.0))
            return np.degrees(np.arctan2(-d[:, 0], d[:, 1]))

        yaw0 = q0[I["yaw"]]
        start = yaw0 + _wrap(course(np.zeros(1))[0] - yaw0) if S > 0.05 else yaw0
        end = start + _wrap(course(np.full(1, S))[0] - start) if S > 0.05 else start
        face = end if face is None else end + _wrap(face - end)
        T0 = abs(start - yaw0) / turn_rate + 0.2 if abs(start - yaw0) > 30 else 0.0
        T2 = abs(face - end) / turn_rate + 0.2 if abs(face - end) > 30 else 0.4
        Ta = min(0.8, 0.5 * S / speed + 0.3)                 # smooth speed ramps
        T1 = S / speed + Ta if S > 0.05 else 0.0
        T = T0 + T1 + T2
        n = int(math.ceil((T + 2 * T_step) * fps))
        t = np.arange(1, n + 1) / fps
        if T1 > 0:
            tg = np.arange(0, int(math.ceil(T1 * fps)) + 1) / fps
            sg = np.cumsum(_minjerk(tg / Ta) * _minjerk((T1 - tg) / Ta))
            s_t = np.interp(t - T0, tg, S * sg / max(sg[-1], 1e-9))
        else:
            s_t = np.zeros(n)
        xy = at(s_t)
        moving = course(s_t) if S > 0.05 else np.full(n, start)
        yaw = np.where(t < T0, yaw0 + (start - yaw0) * _minjerk(t / max(T0, 1e-9)), 0.0)
        yaw = np.where((t >= T0) & (t < T0 + T1), start + np.cumsum(np.r_[0.0, _wrap(np.diff(moving))]) +
                       _wrap(moving[0] - start), yaw)
        yaw = np.where(t >= T0 + T1, end + (face - end) * _minjerk((t - T0 - T1) / T2), yaw)
        yaw = yaw0 + np.cumsum(np.r_[0.0, _wrap(np.diff(np.r_[yaw0, yaw]))])[1:]      # continuous heading

        # footsteps: alternate feet, each landing half a step ahead of the pelvis, then settle side by side
        f0, _ = _dir(yaw[0])
        foot = {s: (q0[ANKLE[s]].copy(), q0[FOOT_YAW[s]]) for s in "lr"}
        s = "l" if np.dot(q0[ANKLE["l"]] - q0[ANKLE["r"]], f0) < 0 else "r"
        swings = {"l": [], "r": []}
        tk, settled = 0.25 + T_swing, set()
        while len(settled) < 2 and tk < t[-1]:
            i = min(max(int(round((min(tk + 0.5 * T_step, T)) * fps)) - 1, 0), n - 1)
            target = feet(xy[i], yaw[i])[0 if s == "l" else 1]
            if tk >= T and np.linalg.norm(target[:2] - foot[s][0][:2]) < 0.02:
                settled.add(s)
            else:
                settled.discard(s)
                swings[s].append((tk - T_swing, tk, foot[s], (target, yaw[i])))
                foot[s] = (target, yaw[i])
            s = "r" if s == "l" else "l"
            tk += T_step
        Q = np.repeat(q0[None], n, axis=0)
        Q[:, I["x"]], Q[:, I["y"]], Q[:, I["yaw"]] = xy[:, 0], xy[:, 1], yaw
        for s in "lr":
            pos, fy = np.repeat(q0[ANKLE[s]][None], n, 0), np.full(n, q0[FOOT_YAW[s]])
            for t0, t1, (p0, y0), (p1, y1) in swings[s]:
                u = np.clip((t - t0) / (t1 - t0), 0.0, 1.0)
                m = _minjerk(u)[:, None]
                active = t >= t0
                lift = min(0.08, 0.03 + 0.1 * np.linalg.norm(p1[:2] - p0[:2])) * np.sin(np.pi * u) * (u < 1)
                pos[active] = (p0 + m * (p1 - p0) + np.outer(lift, _Z))[active]
                fy[active] = (y0 + m[:, 0] * _wrap(y1 - y0))[active]
            Q[:, ANKLE[s]], Q[:, FOOT_YAW[s]] = pos, fy
        last = max(t1 for s in "lr" for _, t1, _, _ in swings[s]) if any(swings.values()) else T
        n = min(n, int(math.ceil(max(last, T) * fps)) + 2)
        Q, t = Q[:n], t[:n]

        # pelvis height: as high as the planted feet allow, smoothed
        _, right_h = _dir(Q[:, I["yaw"]])
        z = np.full(n, STAND_Z - 0.012)
        for s in "lr":
            hip = Q[:, :2] + SIGN[s] * HIP * right_h[:, :2]
            dxy = np.linalg.norm(Q[:, ANKLE[s]][:, :2] - hip, axis=1)
            on_floor = Q[:, ANKLE[s].start + 2] < ANKLE_Z + 0.005
            z = np.where(on_floor, np.minimum(z, ANKLE_Z + np.sqrt(np.maximum(0.855 ** 2 - dxy ** 2, 0.0))), z)
        k = max(1, int(0.12 * fps))
        z = np.convolve(np.pad(z, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="valid")
        Q[:, I["z"]] = z + (q0[I["z"]] - z[0]) * (1.0 - _minjerk(t / 0.4))

        # upper body: arms swing against the feet (or hold a carried load), slight forward lean
        fwd_h, _ = _dir(Q[:, I["yaw"]])
        ramp = _minjerk(t / 0.5)[:, None]
        target = Q.copy()
        target[:, I["trunk_flex"]], target[:, I["trunk_lat"]], target[:, I["neck_flex"]] = (6.0 if carry else 3.0), 0.0, 8.0
        for s in "lr":
            lead = _lowpass(np.clip(np.sum((Q[:, ANKLE[s]] - Q[:, :3]) * fwd_h, -1) / 0.3, -1.0, 1.0), 0.12 * fps)
            if carry:
                flex, abd, elbow = np.full(n, 28.0), np.full(n, 12.0), np.full(n, 95.0)
            else:
                flex = -16.0 * lead
                abd, elbow = np.full(n, 7.0), 15.0 + 10.0 * np.maximum(flex, 0) / 16.0
            target[:, [I[f"shoulder_flex_{s}"], I[f"shoulder_abd_{s}"], I[f"elbow_flex_{s}"]]] = np.column_stack(
                [flex, abd, elbow])
        upper = slice(I["trunk_flex"], I["elbow_flex_r"] + 1)
        Q[:, upper] = Q[:, upper] + ramp * (target[:, upper] - Q[:, upper])
        Q[:, I["trunk_twist"]] = 4.0 * np.clip(np.sum((Q[:, ANKLE["r"]] - Q[:, ANKLE["l"]]) * fwd_h, -1) / 0.6, -1, 1)
        self._add(Q, label, load)

    # -------------------------------------------------------------- composite activities

    def stand_up(self, label="standing up", load=0.0):
        """Feet back under the knees, lean forward to load them, rise."""
        q = self.q
        yaw = q[I["yaw"]]
        f = _dir(yaw)[0][:2]
        stand = q[:2] + 0.15 * f
        self.move(0.7, label, load, feet=feet(stand, yaw))
        self.move(0.8, label, load, trunk_flex=38.0, neck_flex=10.0, z=q[I["z"]] + 0.06, x=q[0] + 0.07 * f[0],
                  y=q[1] + 0.07 * f[1])
        self.move(1.0, label, load, **_upright(self.q, stand, yaw))

    def sit(self, seat_xy, yaw, seat_z=0.52, knee_reach=0.40, label="sitting down"):
        f, _ = _dir(yaw)
        q = self.q
        half = (q[:2] + np.asarray(seat_xy)) / 2
        self.move(0.9, label, trunk_flex=32.0, z=0.5 * (q[I["z"]] + seat_z) + 0.05, x=half[0], y=half[1], yaw=yaw)
        self.move(0.9, label, trunk_flex=8.0, z=seat_z, x=seat_xy[0], y=seat_xy[1],
                  feet=feet(np.asarray(seat_xy) + knee_reach * f[:2], yaw))


def _upright(q, xy, yaw):
    """Targets for standing upright at xy (feet under the hips, arms relaxed)."""
    s = standing(xy, yaw)
    keys = ["x", "y", "z", "trunk_flex", "trunk_lat", "trunk_twist", "neck_flex"] + [
        f"{a}_{side}" for side in "lr" for a in ("shoulder_flex", "shoulder_abd", "elbow_flex")]
    out = {k: s[I[k]] for k in keys}
    out["feet"] = (s[ANKLE["l"]], s[ANKLE["r"]])
    return out


def _inward(scene, wall):
    P = room.polygon(scene)
    a, b = P[wall % len(P)], P[(wall + 1) % len(P)]
    u = (b - a) / np.linalg.norm(b - a)
    return a, u, np.array([-u[1], u[0]])                     # polygon counter-clockwise: inward is left


def _spot(F, xy, push, free):
    """The first walkable point from xy along `push` (up to 1 m)."""
    for d in np.arange(0.0, 1.0, F.cell):
        p = xy + d * push
        i, j = F._index(p)
        if 0 <= i < F.shape[0] and 0 <= j < F.shape[1] and free[i, j]:
            return p
    return xy


def roles(furniture, scene):
    """Where the routine's activities happen, from the room's own furniture and openings: the desk (largest
    table) and a chair next to it if there is one, low storage (top <= 1 m) to stoop and squat at, a low
    surface to put a box on, a window to reach up at, and the way in (a door, else the wall that closes an
    open side, else the free spot nearest the room centre)."""
    F, free = furniture, furniture.walkable(0.22)
    area = 4 * F.half.prod(1)
    pick = lambda mask, key: [F.names[i] for i in sorted(np.flatnonzero(mask), key=key)]   # noqa: E731
    tables = F.category == "table"
    desk = pick(tables if tables.any() else np.ones(len(area), bool), lambda i: -area[i])[0]
    k = F.index(desk)
    chairs = pick(np.isin(F.category, ["chair", "sofa"]), lambda i: F.footprint_distance(F.center[k:k + 1])[0, i])
    seat = chairs[0] if chairs and F.footprint_distance(F.center[k:k + 1])[0, F.index(chairs[0])] < 1.0 else None
    low = pick(np.isin(F.category, ["storage", "cabinet"]) & (F.top <= 1.0), lambda i: F.names[i])
    stoop = low[0] if low else desk
    squat = low[1] if len(low) > 1 else stoop
    place = pick(np.isin(F.category, ["table", "storage"]) & (F.top >= 0.35) & (F.top <= 0.95)
                 & ~np.isin(F.names, [desk, stoop, squat]), lambda i: F.top[i])
    out = {"desk": desk, "seat": seat, "stoop": stoop, "squat": squat, "place": place[0] if place else desk,
           "window": None, "entry": None}
    for i, o in enumerate(scene["openings"]):
        c0, c1 = room.opening_corners(scene, i)[:2]
        _, _, n = _inward(scene, int(o["wall"]))
        centre = (c0[:2] + c1[:2]) / 2
        if o["type"] == "window" and out["window"] is None:
            out["window"] = (_spot(F, centre + 0.38 * n, n, free), room.heading(-n))
        if o["type"] in ("door", "opening") and out["entry"] is None:
            out["entry"] = (_spot(F, centre + 0.45 * n, n, free), room.heading(n))
    if out["entry"] is None and scene["room"].get("closing_wall") is not None:
        a, u, n = _inward(scene, scene["room"]["closing_wall"])
        L = room.wall_lengths(scene)[scene["room"]["closing_wall"] % len(room.polygon(scene))]
        out["entry"] = (_spot(F, a + 0.5 * L * u + 0.6 * n, n, free), room.heading(n))
    if out["entry"] is None:
        c = room.polygon(scene).mean(0)
        out["entry"] = (F.cells[free][np.argmin(np.linalg.norm(F.cells[free] - c, axis=1))], 0.0)
    return out


def work_position(scene):
    """(seat xy, task xy on the desk, desk height [m], where from): the occupant's typing position in the webcam
    sessions, else the chair nearest a desk and the desk's nearest edge."""
    F = room.Furniture(scene)
    typed = session.typing_position()
    desks = [i for i, c in enumerate(F.category) if c in ("table", "desk")]
    if typed is not None:
        (seat, task), src = typed, "webcam sessions (typing)"
    else:                                             # the virtual occupant's desk and chair
        r = roles(F, scene)
        desk = F.center[F.index(r["desk"])]
        seat = F.center[F.index(r["seat"])] if r.get("seat") else desk + 0.6 * (
            (F.poly.mean(0) - desk) / np.linalg.norm(F.poly.mean(0) - desk))
        task, src = seat + 0.6 * (desk - seat), "desk and chair of the occupant model"
    j = desks[int(np.argmin(F.footprint_distance(task[None])[0, desks]))] if desks else None
    height = float(F.top[j]) if j is not None else 0.75
    return seat, task, height, src

def routine(furniture, scene, fps=30, seed=0):
    """About 90 s of everyday activities placed by roles(): desk work (seated, or standing without a
    chair), stooping to lift a box off the floor by low storage, carrying it to a low surface, reaching
    up at a window, squatting at storage, walking out. Returns {"t", "Q", "activity", "load", "notes",
    "roles"}; a rearranged twin moves the activities with the furniture."""
    F, r = furniture, roles(furniture, scene)
    s = Script(F, *r["entry"], fps, seed)
    s.hold(1.0, "standing")
    arms = {"shoulder_flex_l": 30.0, "shoulder_abd_l": 12.0, "elbow_flex_l": 95.0,
            "shoulder_flex_r": 30.0, "shoulder_abd_r": 12.0, "elbow_flex_r": 95.0}
    typing = {"elbow_flex_l": (2.5, 3.1), "elbow_flex_r": (2.5, 2.7), "neck_flex": (3.0, 0.15),
              "shoulder_flex_l": (1.5, 0.5), "trunk_flex": (0.6, 0.25)}
    if r["seat"]:
        chair, desk = F.center[F.index(r["seat"])], F.center[F.index(r["desk"])]
        to_desk = _unit(desk - chair)
        seat = chair - 0.20 * to_desk                              # chair pulled out from under the desk
        face_desk = room.heading(to_desk)
        s.walk(seat - 0.10 * to_desk, face=face_desk, label="walking to desk")
        s.sit(seat, face_desk)
        s.move(1.0, "typing", neck_flex=24.0, trunk_flex=8.0, **arms)
        s.hold(18.0, "typing", idle=typing)
        s.move(1.2, "reading", trunk_flex=26.0, neck_flex=35.0, shoulder_flex_l=22.0, shoulder_flex_r=22.0,
               elbow_flex_l=112.0, elbow_flex_r=112.0)
        s.hold(8.0, "reading", idle={"neck_flex": (2.0, 0.2), "trunk_flex": (1.0, 0.15)})
        s.stand_up()
    else:                                                          # no chair: work standing at the desk
        spot, face = F.approach(r["desk"], standoff=0.30)
        s.walk(spot, face=face, label="walking to desk")
        s.move(1.0, "writing (standing)", trunk_flex=18.0, neck_flex=34.0, **{**arms, "shoulder_flex_l": 38.0,
                                                                              "shoulder_flex_r": 38.0, "elbow_flex_l": 80.0,
                                                                              "elbow_flex_r": 80.0})
        s.hold(18.0, "writing (standing)", idle=typing)
        s.move(1.2, "reading (standing)", trunk_flex=32.0, neck_flex=35.0, shoulder_flex_l=30.0, shoulder_flex_r=30.0,
               elbow_flex_l=110.0, elbow_flex_r=110.0)
        s.hold(8.0, "reading (standing)", idle={"neck_flex": (2.0, 0.2), "trunk_flex": (1.0, 0.15)})
        s.move(1.2, "standing", **_upright(s.q, spot, face))

    spot, face = F.approach(r["stoop"])
    s.walk(spot, face=face, label="walking to cabinet")
    f, _ = _dir(face)
    back = spot - 0.10 * f[:2]
    s.move(1.6, "stoop to floor", trunk_flex=78.0, neck_flex=-15.0, z=0.90, x=back[0], y=back[1],
           shoulder_flex_l=74.0, shoulder_flex_r=74.0, shoulder_abd_l=8.0, shoulder_abd_r=8.0,
           elbow_flex_l=10.0, elbow_flex_r=10.0)
    s.hold(1.5, "stoop to floor", idle={})
    s.move(1.5, "lifting box", load=8.0, **_upright(s.q, spot, face))
    s.move(0.5, "lifting box", load=8.0, shoulder_flex_l=28.0, shoulder_flex_r=28.0, shoulder_abd_l=12.0,
           shoulder_abd_r=12.0, elbow_flex_l=95.0, elbow_flex_r=95.0)

    spot, face = F.approach(r["place"])
    s.walk(spot, face=face, label="carrying box", carry=True, load=8.0)
    f, _ = _dir(face)
    back = spot - 0.08 * f[:2]
    s.move(1.4, "placing box", load=8.0, trunk_flex=55.0, neck_flex=20.0, z=0.89,
           x=back[0], y=back[1], shoulder_flex_l=62.0, shoulder_flex_r=62.0, elbow_flex_l=40.0, elbow_flex_r=40.0)
    s.hold(1.2, "placing box", load=8.0, idle={})
    s.move(1.3, "standing", **_upright(s.q, spot, face))

    if r["window"] is not None:                                    # the blind cord / top latch
        spot, face = r["window"]
        s.walk(spot, face=face, label="walking to window")
        s.move(1.2, "overhead reach", trunk_flex=-4.0, neck_flex=-22.0, shoulder_flex_l=138.0,
               shoulder_flex_r=146.0, shoulder_abd_l=10.0, shoulder_abd_r=6.0, elbow_flex_l=18.0, elbow_flex_r=12.0)
        s.hold(4.0, "overhead reach", idle={"shoulder_flex_l": (4.0, 0.7), "shoulder_flex_r": (4.0, 0.9),
                                            "elbow_flex_r": (6.0, 1.1)})
        s.move(1.2, "standing", **_upright(s.q, spot, face))

    spot, face = F.approach(r["squat"])
    s.walk(spot, face=face, label="walking to drawers")
    f, _ = _dir(face)
    back = spot - 0.15 * f[:2]
    s.move(1.6, "squatting", z=0.43, x=back[0], y=back[1], trunk_flex=35.0, neck_flex=22.0,
           shoulder_flex_l=48.0, shoulder_flex_r=55.0, elbow_flex_l=30.0, elbow_flex_r=25.0)
    s.hold(5.0, "squatting", idle={"shoulder_flex_r": (5.0, 0.6), "elbow_flex_r": (8.0, 0.8)})
    s.move(1.5, "standing up", **_upright(s.q, spot, face))

    s.walk(r["entry"][0], face=r["entry"][1] + 180.0, label="walking out")
    s.hold(1.0, "standing")
    Q = np.vstack(s.Q)
    return {"t": np.arange(len(Q)) / fps, "Q": Q, "activity": np.array(s.labels), "load": np.array(s.load),
            "notes": s.notes, "roles": {k: v if isinstance(v, (str, type(None))) else [np.round(v[0], 3).tolist(),
                                                                                       round(float(v[1]), 1)]
                                        for k, v in r.items()}}


# ---------------------------------------------------------------- perception

def observe(P, fps, furniture, cam, noise=1.0, seed=0):
    """What a single webcam reports for true landmarks P (T, 33, 3): (filtered landmarks, visibility).

    A landmark is visible when it is inside the image and the line of sight clears the furniture.
    Noise is AR(1)-correlated in time, scales with distance, is ~3x larger along the view ray (the
    monocular depth error) and 3x larger for hidden landmarks; limbs get 1.5x. noise=0 returns P.
    """
    rng = np.random.default_rng(seed)
    P = np.asarray(P, float)
    seen = camera.in_view(P, cam, margin_px=4) & ~furniture.blocked(cam["C"], P)
    vis = np.where(seen, rng.uniform(0.85, 0.99, seen.shape), rng.uniform(0.05, 0.35, seen.shape))
    if noise <= 0:
        return P.copy(), vis
    ray = P - cam["C"]
    dist = np.linalg.norm(ray, axis=-1, keepdims=True)
    ray /= dist
    limb = np.ones(P.shape[1])
    limb[[body.LM[n] for n in body.LANDMARKS if any(k in n for k in ("wrist", "pinky", "index", "thumb",
                                                                        "ankle", "heel", "foot"))]] = 1.5
    scale = noise * (dist / 3.0) * limb[:, None] * np.where(seen, 1.0, 3.0)[..., None]
    rho = math.exp(-1.0 / (0.08 * fps))                 # ~80 ms correlation, like detector jitter
    w = rng.standard_normal(P.shape[:2] + (4,))          # 3 lateral components + 1 along the ray
    e = np.empty_like(w)
    e[0] = w[0]
    for i in range(1, len(P)):
        e[i] = rho * e[i - 1] + math.sqrt(1 - rho * rho) * w[i]
    lateral = e[..., :3] - np.sum(e[..., :3] * ray, -1, keepdims=True) * ray
    noisy = P + scale * (0.010 * lateral + 0.030 * e[..., 3:] * ray)
    f = body.OneEuro()
    out = np.empty_like(noisy)
    for i in range(len(P)):
        out[i] = f(noisy[i], i / fps)
    return out, vis


# ---------------------------------------------------------------- a whole simulated capture

def webcam_pose(scene):
    """(position, look-at point) of the room's webcam: scene["webcam"], else high in the corner
    farthest from the windows, looking at the room centre at 1 m."""
    P = room.polygon(scene)
    centre = np.r_[(P.min(0) + P.max(0)) / 2, 1.0]
    cam = scene.get("webcam") or {}
    if "position" in cam:
        return np.asarray(cam["position"], float), np.asarray(cam.get("look_at", centre), float)
    windows = [np.mean(room.opening_corners(scene, i)[:2], axis=0)[:2] for i, o in enumerate(scene["openings"])
               if o["type"] == "window"] or [P.mean(0)]
    corner = max(P, key=lambda c: min(np.linalg.norm(c - w) for w in windows))
    inset = corner + 0.15 * (P.mean(0) - corner) / np.linalg.norm(P.mean(0) - corner)
    return np.r_[inset, float(scene["room"]["height"]) - 0.20], centre


def simulate(scene, webcam=None, look_at=None, noise=1.0, seed=0, fps=30.0):
    """Run routine() in the scene's furniture layout and observe it with a virtual webcam at `webcam`
    looking at `look_at` (default: webcam_pose(scene))."""
    furniture = room.Furniture(scene)
    eye, target = webcam_pose(scene)
    eye = eye if webcam is None else np.asarray(webcam, float)
    target = target if look_at is None else np.asarray(look_at, float)
    cam = camera.virtual(eye, target)
    r = routine(furniture, scene, fps=fps, seed=seed)
    truth = landmarks(r["Q"])
    lm, vis = observe(truth, fps, furniture, cam, noise=noise, seed=seed)
    return {"t": r["t"], "activity": r["activity"], "load": r["load"], "truth": truth, "landmarks": lm, "vis": vis,
            "camera": cam, "meta": {"source": "virtual occupant", "scenario": "routine", "roles": r["roles"],
                                    "notes": r["notes"], "fps": fps, "seed": seed, "noise": noise, "calibrated": True,
                                    "body_scale": 1.0, "smoothing": True,
                                    "webcam": {"position": eye.tolist(), "look_at": target.tolist()}}}


def save(sim, out, t0=0.0, on_packet=None):
    """Write a simulated capture as a session (the format of pose_stream.py) plus annotations.csv and
    truth.csv. on_packet(pkt) is called before each frame is written, e.g. to stream it in real time."""
    t, lm, vis = sim["t"], sim["landmarks"], sim["vis"]
    with session.Writer(out, sim["meta"]) as writer:
        camera.save(writer.dir / "camera.json", sim["camera"], note="virtual webcam of hfetwin.occupant")
        for i in range(len(t)):
            person = {"id": 0, "p": np.round(lm[i], 4).tolist(), "vis": np.round(vis[i], 3).tolist(),
                      "angles": body.joint_angles(lm[i], vis[i]), "scale": 1.0, "scale_converged": True}
            pkt = {"v": 1, "seq": i, "t_capture": t0 + float(t[i]), "calibrated": True, "mode": "virtual",
                   "activity": str(sim["activity"][i]), "people": [person]}
            if on_packet is not None:
                on_packet(pkt)
            writer.write(pkt)
    seq = np.arange(len(t))
    session.write_table(writer.dir / "annotations.csv",
                        {"seq": seq, "t": t, "activity": sim["activity"], "load_kg": sim["load"]})
    pelvis = body.pelvis(sim["truth"])
    session.write_table(writer.dir / "truth.csv", {"seq": seq, "t": t, "pelvis_x": pelvis[:, 0], "pelvis_y": pelvis[:, 1],
                                                   "pelvis_z": pelvis[:, 2], **body.angles(sim["truth"])})
    return writer.dir
