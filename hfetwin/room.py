"""Room geometry from scene.json (numpy only).

Frame: +Z up, metres, floor at z = 0. Wall k runs from polygon[k] to polygon[k + 1] (counter-clockwise).
An object's pos is the centre of its footprint and its local +X points along yaw_deg
(scripts/recon/extract_objects.py); its scan mesh is stored in that local frame.
"""

import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import ROOM


def polygon(scene):
    return np.asarray(scene["room"]["polygon"], float)


def wall_lengths(scene):
    P = polygon(scene)
    return np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1).tolist()


def inside_polygon(xy, poly):
    """Even-odd point-in-polygon test for points (N, 2)."""
    x, y = np.atleast_2d(xy).T
    inside = np.zeros(len(x), bool)
    for (x0, y0), (x1, y1) in zip(poly, np.roll(poly, -1, axis=0)):
        crosses = (y0 > y) != (y1 > y)
        inside ^= crosses & (x < (x1 - x0) * (y - y0) / np.where(y1 != y0, y1 - y0, 1e-12) + x0)
    return inside


def wall_distance(xy, poly):
    """Distance [m] from points (N, 2) to the nearest wall."""
    xy = np.atleast_2d(xy)
    d = np.full(len(xy), np.inf)
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        u = np.clip((xy - a) @ (b - a) / ((b - a) @ (b - a)), 0.0, 1.0)
        d = np.minimum(d, np.linalg.norm(xy - (a + u[:, None] * (b - a)), axis=1))
    return d


def opening_corners(scene, i):
    """Corners of opening i as seen from inside: bottom-right, bottom-left, top-left, top-right."""
    P, H = polygon(scene), float(scene["room"]["height"])
    o = scene["openings"][i]
    k = int(o["wall"]) % len(P)
    a, b = P[k], P[(k + 1) % len(P)]
    u = (b - a) / np.linalg.norm(b - a)
    s0, s1 = o["offset"], o["offset"] + o["width"]
    z0, z1 = max(o["sill"], 0.0), min(o["sill"] + o["height"], H)
    return [np.array([*(a + u * s), z]) for s, z in ((s0, z0), (s1, z0), (s1, z1), (s0, z1))]


def room_landmarks(scene):
    """Points with known room coordinates that can be picked in the webcam image (floor / ceiling
    corners, window and door corners)."""
    P, H = polygon(scene), float(scene["room"]["height"])
    n = len(P)
    out = []
    for k, (x, y) in enumerate(P):
        corner = f"corner W{(k - 1) % n}/W{k}"
        out += [{"name": f"floor {corner}", "xyz": [x, y, 0.0], "kind": "floor"},
                {"name": f"ceiling {corner}", "xyz": [x, y, H], "kind": "ceiling"}]
    for i, o in enumerate(scene["openings"]):
        labels = ("bottom-right", "bottom-left", "top-left", "top-right")
        for c, label in zip(opening_corners(scene, i), labels):
            out.append({"name": f"{o['type']} #{i} (W{int(o['wall']) % n}) {label}", "xyz": c.tolist(),
                        "kind": o["type"], "opening": i})
    return out


def room_wireframe(scene):
    """3D line segments (floor, ceiling, wall corners, openings) for overlays."""
    P, H = polygon(scene), float(scene["room"]["height"])
    segs = []
    for a, b in zip(P, np.roll(P, -1, axis=0)):
        segs += [((*a, 0.0), (*b, 0.0)), ((*a, H), (*b, H)), ((*a, 0.0), (*a, H))]
    for i in range(len(scene["openings"])):
        c = opening_corners(scene, i)
        segs += [(c[j], c[(j + 1) % 4]) for j in range(4)]
    return [(np.array(a, float), np.array(b, float)) for a, b in segs]


def sensor_points(scene, spacing):
    """Virtual lux-meter grid (N, 2) at `spacing` [m], keeping scene['sensors'] wall_margin from every wall."""
    cfg, P = scene["sensors"], polygon(scene)
    lo, hi = P.min(0) + cfg["wall_margin"], P.max(0) - cfg["wall_margin"]
    g = np.stack(np.meshgrid(np.arange(lo[0], hi[0] + 1e-6, spacing),
                             np.arange(lo[1], hi[1] + 1e-6, spacing)), -1).reshape(-1, 2)
    return g[inside_polygon(g, P) & (wall_distance(g, P) >= cfg["wall_margin"] - 1e-9)]


def heading(d):
    """Body heading [deg] facing along direction d (x, y): 0 = facing +Y, counter-clockwise positive."""
    return math.degrees(math.atan2(-d[0], d[1]))


# ---------------------------------------------------------------- furniture

@lru_cache(maxsize=None)
def _vertices(path):
    return np.load(path)["vertices"].astype(np.float32)


def grow(mask, radius):
    """Binary dilation of a 2D mask by a disk of `radius` cells."""
    out = mask.copy()
    r = int(math.ceil(radius))
    p = np.pad(mask, r)
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            if di * di + dj * dj <= radius * radius:
                out |= p[r + di:r + di + mask.shape[0], r + dj:r + dj + mask.shape[1]]
    return out


class Furniture:
    """The scanned objects as footprint boxes plus a floor height map built from their scan meshes.

    The height map (cell [m]) keeps the highest scan vertex above each cell; it
    drives walkable space, line-of-sight tests and support surfaces.
    """

    def __init__(self, scene, cell=0.05, root=ROOM):
        objs = scene["objects"]
        self.names = [o["name"] for o in objs]
        self.category = np.array([o["category"] for o in objs])
        pose = np.array([(*o["pos"][:2], o["yaw_deg"]) for o in objs], float)
        self.center, self.yaw = pose[:, :2], np.radians(pose[:, 2])
        self.half = np.array([o["size"][:2] for o in objs], float) / 2
        self.top = np.array([o["size"][2] for o in objs], float)
        self.poly, self.cell = polygon(scene), cell
        self.origin = self.poly.min(0)
        self.shape = tuple(np.ceil((self.poly.max(0) - self.origin) / cell).astype(int) + 1)
        H = np.zeros(self.shape, np.float32)
        for o, (x, y), a in zip(objs, self.center, self.yaw):
            V = _vertices(str(Path(root) / o["mesh"]))
            c, s = math.cos(a), math.sin(a)
            i, j = self._index(np.column_stack([x + c * V[:, 0] - s * V[:, 1], y + s * V[:, 0] + c * V[:, 1]]))
            ok = (i >= 0) & (i < self.shape[0]) & (j >= 0) & (j < self.shape[1])
            np.maximum.at(H, (i[ok], j[ok]), V[ok, 2])
        pad = np.pad(H, 1)                                   # 3x3 max: closes gaps between splatted vertices
        self.height = np.max([pad[1 + di:1 + di + H.shape[0], 1 + dj:1 + dj + H.shape[1]]
                              for di in (-1, 0, 1) for dj in (-1, 0, 1)], axis=0)
        ij = np.stack(np.meshgrid(np.arange(self.shape[0]), np.arange(self.shape[1]), indexing="ij"), -1)
        self.cells = self.origin + (ij + 0.5) * cell          # cell centres (nx, ny, 2)

    def index(self, name):
        return self.names.index(name)

    def _index(self, xy):
        ij = np.floor((np.asarray(xy, float) - self.origin) / self.cell).astype(int)
        return ij[..., 0], ij[..., 1]

    def height_at(self, xy):
        i, j = self._index(xy)
        ok = (i >= 0) & (i < self.shape[0]) & (j >= 0) & (j < self.shape[1])
        return np.where(ok, self.height[np.clip(i, 0, self.shape[0] - 1), np.clip(j, 0, self.shape[1] - 1)], 0.0)

    def footprint_distance(self, xy):
        """Distance [m] from points (N, 2) to every object's footprint box (N, n_objects); 0 inside."""
        d = np.atleast_2d(xy)[:, None, :] - self.center
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        lx, ly = d[..., 0] * c + d[..., 1] * s, -d[..., 0] * s + d[..., 1] * c
        return np.hypot(np.maximum(np.abs(lx) - self.half[:, 0], 0), np.maximum(np.abs(ly) - self.half[:, 1], 0))

    def nearest(self, xy, categories=None):
        """(object index, distance [m]) of the nearest footprint for each point (N, 2)."""
        D = self.footprint_distance(xy)
        if categories is not None:
            D = np.where(np.isin(self.category, categories), D, np.inf)
        k = D.argmin(1)
        return k, D[np.arange(len(D)), k]

    def walkable(self, clearance=0.25, floor_tol=0.04):
        """Cells where a body of radius `clearance` stands free of walls and furniture."""
        free = inside_polygon(self.cells.reshape(-1, 2), self.poly) & (
            wall_distance(self.cells.reshape(-1, 2), self.poly) > clearance)
        return free.reshape(self.shape) & ~grow(self.height > floor_tol, clearance / self.cell)

    def blocked(self, eye, points, step=0.03, skip=0.06, chunk=8192):
        """True where the line of sight from eye to a point dips below the height map (furniture in
        between, or the point itself is inside or under furniture). The last `skip` metres before the
        point are not tested, so a hand resting on a surface stays visible."""
        eye = np.asarray(eye, float)
        P = np.asarray(points, float).reshape(-1, 3)
        n = int(np.ceil(np.linalg.norm(P - eye, axis=1).max() / step)) + 1
        u = np.arange(1, n) / n
        out = np.zeros(len(P), bool)
        for k in range(0, len(P), chunk):
            d = P[k:k + chunk] - eye
            L = np.linalg.norm(d, axis=1, keepdims=True)
            S = eye + u[None, :, None] * d[:, None, :]
            test = u[None] * L < L - skip
            out[k:k + chunk] = (test & (S[..., 2] < self.height_at(S[..., :2]))).any(1)
        return out.reshape(np.shape(points)[:-1])

    def approach(self, name, standoff=0.35, clearance=0.25):
        """Where to stand to work at an object: (xy, heading [deg] facing it). Tries the four sides of its
        footprint and keeps a walkable one, preferring the side that faces the open room."""
        k = self.index(name)
        c, s = math.cos(self.yaw[k]), math.sin(self.yaw[k])
        free = self.walkable(clearance)
        middle = self.cells[free].mean(0)
        best = None
        for n, h in (((c, s), self.half[k, 0]), ((-c, -s), self.half[k, 0]),
                     ((-s, c), self.half[k, 1]), ((s, -c), self.half[k, 1])):
            n = np.array(n)
            p = self.center[k] + (h + standoff) * n
            i, j = self._index(p)
            ok = 0 <= i < self.shape[0] and 0 <= j < self.shape[1] and free[i, j]
            score = (not ok, np.linalg.norm(p - middle))
            if best is None or score < best[0]:
                best = (score, p, n)
        _, p, n = best
        if best[0][0]:                                        # no free side: nearest walkable cell
            p = self.cells[free][np.argmin(np.linalg.norm(self.cells[free] - p, axis=1))]
        return p, heading(-n)
