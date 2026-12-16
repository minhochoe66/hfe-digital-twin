"""Body model shared by the webcam pipeline, the virtual occupant and the Isaac Sim extension (numpy only).

Landmarks are MediaPipe Pose's 33 points, here always in the room frame (+Z up, metres). The stick
figure (joint spheres, bone capsules) is drawn and collided with in the twin, and the posture angles
are what every later step (recording, REBA, replay) works with.
"""

import math

import numpy as np

LANDMARKS = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right", "left_shoulder", "right_shoulder", "left_elbow",
    "right_elbow", "left_wrist", "right_wrist", "left_pinky", "right_pinky", "left_index", "right_index",
    "left_thumb", "right_thumb", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_foot_index", "right_foot_index",
]
LM = {name: i for i, name in enumerate(LANDMARKS)}
HIPS = [LM["left_hip"], LM["right_hip"]]
FEET = [LM["left_heel"], LM["right_heel"], LM["left_foot_index"], LM["right_foot_index"]]
FOOT_Z = 0.03                       # height of the heel / toe landmarks above the floor [m]

# ---------------------------------------------------------------- stick figure

# named points: mean of these landmarks ("l_" / "r_" = the person's left / right)
POINTS = {"head": ("left_ear", "right_ear"), "neck": ("left_shoulder", "right_shoulder"),
          "pelvis": ("left_hip", "right_hip")}
for _s, _side in (("l", "left"), ("r", "right")):
    POINTS.update({
        f"{_s}_shoulder": (f"{_side}_shoulder",), f"{_s}_elbow": (f"{_side}_elbow",),
        f"{_s}_wrist": (f"{_side}_wrist",), f"{_s}_hand": (f"{_side}_wrist", f"{_side}_pinky", f"{_side}_index"),
        f"{_s}_hip": (f"{_side}_hip",), f"{_s}_knee": (f"{_side}_knee",), f"{_s}_ankle": (f"{_side}_ankle",),
        f"{_s}_heel": (f"{_side}_heel",), f"{_s}_toe": (f"{_side}_foot_index",),
    })
POINT_INDICES = {name: [LM[n] for n in lms] for name, lms in POINTS.items()}

# joint spheres and bone capsules, radius [m]; also the colliders a robot meets
SPHERES = {"head": 0.10}
BONES = [("pelvis", "neck", 0.12), ("l_shoulder", "r_shoulder", 0.05), ("l_hip", "r_hip", 0.07),
         ("neck", "head", 0.05)]
for _s in ("l", "r"):
    SPHERES.update({f"{_s}_shoulder": 0.05, f"{_s}_elbow": 0.045, f"{_s}_wrist": 0.04, f"{_s}_hip": 0.06,
                    f"{_s}_knee": 0.055, f"{_s}_ankle": 0.045})
    BONES += [(f"{_s}_shoulder", f"{_s}_elbow", 0.045), (f"{_s}_elbow", f"{_s}_wrist", 0.04),
              (f"{_s}_wrist", f"{_s}_hand", 0.035), (f"{_s}_hip", f"{_s}_knee", 0.07),
              (f"{_s}_knee", f"{_s}_ankle", 0.055), (f"{_s}_heel", f"{_s}_toe", 0.04)]


def side(name):
    return name[0] if name[:2] in ("l_", "r_") else "c"


def bone_name(a, b):
    return f"{a}__{b}"


def named_points(P):
    """{point name: (..., 3)} from landmarks (..., 33, 2 or 3)."""
    P = np.asarray(P, float)
    return {name: P[..., idx, :].mean(axis=-2) for name, idx in POINT_INDICES.items()}


def named_visibility(vis):
    vis = np.asarray(vis, float)
    return {name: vis[..., idx].min(axis=-1) for name, idx in POINT_INDICES.items()}


def pelvis(P):
    return np.asarray(P, float)[..., HIPS, :].mean(axis=-2)


# ---------------------------------------------------------------- posture angles

_TRUNK = ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]
ANGLE_LANDMARKS = {"trunk_flex": _TRUNK, "trunk_lat": _TRUNK, "trunk_twist": _TRUNK,
                   "neck_flex": _TRUNK + ["left_ear", "right_ear"]}
for _s, _side in (("l", "left"), ("r", "right")):
    ANGLE_LANDMARKS.update({
        f"shoulder_elev_{_s}": _TRUNK + [f"{_side}_elbow"],
        f"shoulder_flex_{_s}": _TRUNK + [f"{_side}_elbow"],
        f"shoulder_abd_{_s}": _TRUNK + [f"{_side}_elbow"],
        f"elbow_flex_{_s}": [f"{_side}_shoulder", f"{_side}_elbow", f"{_side}_wrist"],
        f"hip_flex_{_s}": _TRUNK + [f"{_side}_knee"],
        f"knee_flex_{_s}": [f"{_side}_hip", f"{_side}_knee", f"{_side}_ankle"],
    })
ANGLE_NAMES = list(ANGLE_LANDMARKS)
_ANGLE_INDICES = {name: [LM[n] for n in lms] for name, lms in ANGLE_LANDMARKS.items()}
ANGLE_HELP = {
    "trunk_flex": "trunk axis (hips -> shoulders) vs vertical, forward +, in the pelvis' sagittal plane",
    "trunk_lat": "trunk axis vs vertical, towards the person's right +",
    "trunk_twist": "shoulder line vs hip line about the vertical, shoulders turned left +",
    "neck_flex": "head (shoulders -> ears) vs trunk axis, forward +",
    "shoulder_elev": "upper arm vs trunk axis (0 hanging, 90 horizontal, 180 overhead), any direction",
    "shoulder_flex": "forward (+) / backward (-) part of the elevation: elev * cos(plane of elevation)",
    "shoulder_abd": "sideways-out (+) / across-the-body (-) part of the elevation: elev * sin(plane)",
    "elbow_flex": "0 straight arm",
    "hip_flex": "thigh vs trunk axis, forward + (about 90 when seated)",
    "knee_flex": "0 straight leg",
}


def _dot(a, b):
    return np.sum(a * b, axis=-1)


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def _between(a, b):
    """Angle [deg] between vectors (...)."""
    return np.degrees(np.arccos(np.clip(_dot(_unit(a), _unit(b)), -1.0, 1.0)))


def angles(P, vis=None, min_vis=0.5):
    """Posture angles [deg] of one or many frames: landmarks (..., 33, 3) -> {name: (...)}.

    Vector angles in body-fixed directions, not ISB joint coordinate systems: rotation of a limb about
    its own axis (forearm pronation, upper-arm rotation) is not observable from landmarks. The shoulder
    is split by swing decomposition, so flex / abd stay continuous overhead (no projection flips).
    An angle is NaN where one of its landmarks has visibility < min_vis.
    """
    p = named_points(P)
    Z = np.array([0.0, 0.0, 1.0])
    up = _unit(p["neck"] - p["pelvis"])
    hip_line, sh_line = p["r_hip"] - p["l_hip"], p["r_shoulder"] - p["l_shoulder"]
    lat_h = _unit(hip_line * [1.0, 1.0, 0.0])            # pelvis right, horizontal
    fwd_h = np.cross(Z, lat_h)                           # pelvis forward, horizontal
    right = _unit(sh_line - up * _dot(sh_line, up)[..., None])
    fwd = np.cross(up, right)                            # trunk frame: up, right, fwd
    head = p["head"] - p["neck"]
    a = {"trunk_flex": np.degrees(np.arctan2(_dot(up, fwd_h), up[..., 2])),
         "trunk_lat": np.degrees(np.arctan2(_dot(up, lat_h), up[..., 2])),
         "trunk_twist": np.degrees(np.arctan2(hip_line[..., 0] * sh_line[..., 1] - hip_line[..., 1] * sh_line[..., 0],
                                              _dot(hip_line[..., :2], sh_line[..., :2]))),
         "neck_flex": np.degrees(np.arctan2(_dot(head, fwd), _dot(head, up)))}
    for s, out in (("l", -right), ("r", right)):
        arm = _unit(p[f"{s}_elbow"] - p[f"{s}_shoulder"])
        a_f, a_o = _dot(arm, fwd), _dot(arm, out)
        elev = np.degrees(np.arccos(np.clip(-_dot(arm, up), -1.0, 1.0)))
        h = np.hypot(a_f, a_o)
        cos_plane = np.where(h > 1e-9, a_f / np.maximum(h, 1e-9), 1.0)
        sin_plane = np.where(h > 1e-9, a_o / np.maximum(h, 1e-9), 0.0)
        thigh = p[f"{s}_knee"] - p[f"{s}_hip"]
        a.update({f"shoulder_elev_{s}": elev, f"shoulder_flex_{s}": elev * cos_plane,
                  f"shoulder_abd_{s}": elev * sin_plane,
                  f"elbow_flex_{s}": 180.0 - _between(p[f"{s}_shoulder"] - p[f"{s}_elbow"],
                                                      p[f"{s}_wrist"] - p[f"{s}_elbow"]),
                  f"hip_flex_{s}": np.degrees(np.arctan2(_dot(thigh, fwd), -_dot(thigh, up))),
                  f"knee_flex_{s}": 180.0 - _between(p[f"{s}_hip"] - p[f"{s}_knee"], p[f"{s}_ankle"] - p[f"{s}_knee"])})
    if vis is not None:
        vis = np.asarray(vis, float)
        for name, idx in _ANGLE_INDICES.items():
            a[name] = np.where(vis[..., idx].min(axis=-1) >= min_vis, a[name], np.nan)
    return {name: a[name] for name in ANGLE_NAMES}


def joint_angles(P, vis=None, min_vis=0.5):
    """One frame -> {name: angle rounded to 0.1 deg, None if hidden}: the datagram / angles.csv format."""
    return {k: None if np.isnan(v) else round(float(v), 1) for k, v in angles(P, vis, min_vis).items()}


def swing(down, fwd, out, flex, abd):
    """Direction of a limb swung from `down` by the swing angles that angles() reports: flex towards
    `fwd`, abd towards `out` [deg]. Inverse of the shoulder decomposition, for the virtual occupant.
    Returns (limb direction, the rotated `fwd` direction) (..., 3)."""
    flex, abd = np.radians(flex)[..., None], np.radians(abd)[..., None]
    th = np.hypot(flex, abd)
    u = np.where(th > 1e-9, (flex * fwd + abd * out) / np.maximum(th, 1e-9), fwd)   # plane of elevation
    limb = np.cos(th) * down + np.sin(th) * u
    k = _unit(np.cross(down, u))                                                 # swing axis
    bend = fwd * np.cos(th) + np.cross(k, fwd) * np.sin(th) + k * _dot(k, fwd)[..., None] * (1 - np.cos(th))
    return limb, bend


# ---------------------------------------------------------------- landmark filter

class OneEuro:
    """One Euro filter (Casiez et al. 2012) on an array, for jitter-free but responsive landmarks."""

    def __init__(self, min_cutoff=1.5, beta=2.0, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        return 1.0 / (1.0 + 1.0 / (2 * math.pi * cutoff * dt))

    def __call__(self, x, t):
        x = np.asarray(x, float)
        if self.x is None or t <= self.t:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x
        dt = t - self.t
        self.dx = self.dx + self._alpha(self.d_cutoff, dt) * ((x - self.x) / dt - self.dx)
        speed = np.linalg.norm(self.dx, axis=-1, keepdims=True) if x.ndim > 1 else np.abs(self.dx)
        self.x = self.x + self._alpha(self.min_cutoff + self.beta * speed, dt) * (x - self.x)
        self.t = t
        return self.x.copy()
