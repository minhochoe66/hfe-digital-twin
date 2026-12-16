"""Pinhole camera model and the webcam calibration file (numpy only).

Camera frame: OpenCV convention (x right, y down, z forward), metres. A camera is a dict with
size (w, h), K (3x3), dist (k1 k2 p1 p2 k3), R (camera -> room rotation), C (centre in the room),
calibrated (bool). calib/camera.json stores image_size, K, dist, R_room_cam and C_room.
"""

import json
import math
from pathlib import Path

import numpy as np


def load(path):
    d = json.loads(Path(path).read_text())
    return {"size": tuple(d["image_size"]), "K": np.array(d["K"], float), "dist": np.array(d["dist"], float),
            "R": np.array(d["R_room_cam"], float), "C": np.array(d["C_room"], float), "calibrated": True,
            "rms_px": d.get("rms_px")}


def save(path, cam, **extra):
    d = {"image_size": list(cam["size"]), "K": np.asarray(cam["K"]).tolist(), "dist": np.ravel(cam["dist"]).tolist(),
         "R_room_cam": np.asarray(cam["R"]).tolist(), "C_room": np.asarray(cam["C"]).tolist(), **extra}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(d, indent=1))


def scale_K(K, src, dst):
    """Intrinsics for another image size with the same field of view (pixel centres at integers)."""
    sx, sy = dst[0] / src[0], dst[1] / src[1]
    K = np.array(K, float)
    return np.array([[K[0, 0] * sx, 0, (K[0, 2] + 0.5) * sx - 0.5], [0, K[1, 1] * sy, (K[1, 2] + 0.5) * sy - 0.5], [0, 0, 1]])


def intrinsics_guess(size, hfov_deg=82.2):
    """Pinhole guess; 82.2 deg is the horizontal FOV of the BRIO's 90 deg diagonal at 16:9."""
    w, h = size
    f = (w / 2) / math.tan(math.radians(hfov_deg / 2))
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """R (camera -> room) of an OpenCV camera at eye looking at target."""
    z = np.asarray(target, float) - np.asarray(eye, float)
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def virtual(eye, target, size=(1280, 720), hfov_deg=82.2):
    """An ideal (distortion-free) camera at eye looking at target."""
    return {"size": tuple(size), "K": intrinsics_guess(size, hfov_deg), "dist": np.zeros(5),
            "R": look_at(eye, target), "C": np.asarray(eye, float), "calibrated": True, "rms_px": 0.0}


def default(scene, size):
    """Uncalibrated stand-in (overview corner, 1.9 m): lets the pipeline run before calibration."""
    P = np.asarray(scene["room"]["polygon"], float)
    lo, hi = P.min(0), P.max(0)
    cam = virtual([hi[0] - 0.35, lo[1] + 0.35, 1.9], [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 1.0], size)
    cam["calibrated"], cam["rms_px"] = False, None
    return cam


def project(P_room, cam):
    """Room points (..., 3) -> (pixels (..., 2), depth along the optical axis (...)), with OpenCV's
    radial-tangential distortion."""
    Xc = (np.asarray(P_room, float) - cam["C"]) @ cam["R"]
    z = Xc[..., 2]
    x, y = Xc[..., 0] / np.where(np.abs(z) > 1e-9, z, 1e-9), Xc[..., 1] / np.where(np.abs(z) > 1e-9, z, 1e-9)
    k1, k2, p1, p2, k3 = np.ravel(cam["dist"])[:5]
    r2 = x * x + y * y
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    K = cam["K"]
    return np.stack([K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]], -1), z


def in_view(P_room, cam, margin_px=0.0, near=0.3):
    uv, z = project(P_room, cam)
    w, h = cam["size"]
    return (z > near) & (uv[..., 0] >= margin_px) & (uv[..., 0] < w - margin_px) & (uv[..., 1] >= margin_px) & (
        uv[..., 1] < h - margin_px)
