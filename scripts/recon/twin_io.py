"""Shared loaders and coordinate conventions for the digital-twin pipeline.

Frames
------
ARKit world   Stray Scanner and RoomPlan both record in an ARKit world frame:
              right-handed, +Y up (gravity aligned), metres. Origin and yaw are
              wherever that app's AR session started, so every recording has
              its own frame and they must be registered to each other.
Room frame    Output frame used by scene.json / Isaac Sim: right-handed, +Z up,
              metres, floor at z = 0, walls parallel to the X/Y axes, origin at
              the min corner of the floor polygon's bounding box.

Stray Scanner poses (odometry.csv) map an OpenCV camera frame (x right, y down,
z forward) to ARKit world. This was checked on recording 02991fb373: frames
that revisit the same view agree to ~3-5 cm under this convention and are
15-30 cm off under the ARKit (-Z forward) camera convention.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hfetwin.room import inside_polygon  # noqa: E402,F401  (re-exported for the recon scripts)

# ARKit world (+Y up) -> room/Isaac (+Z up): x -> x, y -> z, z -> -y
YUP_TO_ZUP = np.array([[1.0, 0.0, 0.0, 0.0],
                       [0.0, 0.0, -1.0, 0.0],
                       [0.0, 1.0, 0.0, 0.0],
                       [0.0, 0.0, 0.0, 1.0]])


def transform_points(T, P):
    return np.asarray(P) @ T[:3, :3].T + T[:3, 3]


def rot_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


def translation(t):
    T = np.eye(4)
    T[:3, 3] = t
    return T


class StrayScan:
    """One Stray Scanner recording (rgb.mp4, depth/, confidence/, odometry.csv)."""

    def __init__(self, root):
        self.root = Path(root)
        od = np.genfromtxt(self.root / "odometry.csv", delimiter=",", skip_header=1)
        self.frame_ids = od[:, 1].astype(int)
        self.positions = od[:, 2:5]
        self.quats = od[:, 5:9]          # qx, qy, qz, qw
        self.K_rgb = od[:, 9:13]         # fx, fy, cx, cy at RGB video resolution (per frame: autofocus changes fx ~1%)
        cap = cv2.VideoCapture(str(self.root / "rgb.mp4"))
        self.rgb_size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        cap.release()
        h, w = self.depth(0).shape
        self.depth_size = (w, h)

    def __len__(self):
        return len(self.frame_ids)

    def pose(self, i):
        """Camera (OpenCV convention) -> ARKit world, 4x4."""
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(self.quats[i]).as_matrix()
        T[:3, 3] = self.positions[i]
        return T

    def intrinsics(self, i, size):
        """fx, fy, cx, cy rescaled from the RGB video to an image of size (w, h), e.g. the depth map (pixel
        centres at integers)."""
        sx, sy = size[0] / self.rgb_size[0], size[1] / self.rgb_size[1]
        fx, fy, cx, cy = self.K_rgb[i]
        return fx * sx, fy * sy, (cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5

    def depth(self, i):
        """LiDAR depth in metres (0 = no data)."""
        path = self.root / "depth" / f"{self.frame_ids[i]:06d}.png"
        return cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0

    def confidence(self, i):
        """ARKit depth confidence: 0 low, 1 medium, 2 high."""
        path = self.root / "confidence" / f"{self.frame_ids[i]:06d}.png"
        return cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    def iter_rgb(self, indices):
        """Yield (i, BGR frame) for the given frame indices, decoding the video once in order."""
        wanted = sorted(set(int(i) for i in indices))
        cap = cv2.VideoCapture(str(self.root / "rgb.mp4"))
        k = 0
        for target in wanted:
            while k < target:
                if not cap.grab():
                    cap.release()
                    return
                k += 1
            ok, frame = cap.read()
            k += 1
            if not ok:
                break
            yield target, frame
        cap.release()


CATEGORY_GROUPS = ["walls", "doors", "windows", "openings", "floors", "objects"]


def load_roomplan(path):
    """Load a RoomPlan CapturedRoom JSON.

    `path` may be the JSON itself (OpenPlan3D's room.json / plan JSON) or an
    OpenPlan3D scan package directory, in which case manifest.json is used to
    find the original geometry JSON. Transforms are returned as row-major 4x4
    matrices in the RoomPlan session's ARKit world frame. Each surface's local
    frame has x along its width, y up and z along its normal; objects use
    x = width, y = height, z = depth.
    """
    path = Path(path)
    if path.is_dir():
        manifest = json.loads((path / "manifest.json").read_text())
        rel = next(f["archivePath"] for f in manifest["files"] if f["role"] == "original-geometry-json")
        path = path / rel
    raw = json.loads(path.read_text())

    def element(s):
        name = next(iter(s["category"]))
        return {
            "id": s["identifier"],
            "parent": s.get("parentIdentifier"),
            "category": name,
            "category_attrs": s["category"][name] or {},
            "attributes": s.get("attributes") or {},
            "confidence": next(iter(s["confidence"])),
            "T": np.array(s["transform"], dtype=float).reshape(4, 4).T,   # simd float4x4 is column-major
            "dims": np.array(s["dimensions"], dtype=float),
            "polygon": np.array(s.get("polygonCorners") or [], dtype=float).reshape(-1, 3),
        }

    rp = {group: [element(s) for s in raw.get(group, [])] for group in CATEGORY_GROUPS}
    rp["source"] = repo_path(path)
    return rp


def repo_path(path):
    """An input path as the recon files store it: relative to the repository root when inside it (raw/, data/),
    so the files work in any clone; read it back as ROOT / stored."""
    p = Path(path).resolve()
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)
