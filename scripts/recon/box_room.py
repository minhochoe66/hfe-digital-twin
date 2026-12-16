"""Close a partly scanned room into a rectangular box, for spaces recorded only in part (e.g. one end of a
long room, so one side is open in the scan).

The floor polygon becomes a rectangle whose sides sit on the scanned walls; the side that no scanned wall
covers (the open side) gets a wall where the scan ends and is recorded as room.closing_wall. Openings are
re-attached to the new walls, and wall jogs that stick into the room (a pillar) become static "column"
boxes, so their scan triangles end up as an object instead of being dropped with the walls. Rewrites
room_elements.json in place; the scan's version is kept as room_elements_scan.json.

Usage:
    .venv/bin/python scripts/recon/box_room.py rooms/lab/recon/room_elements.json \
        --mesh rooms/lab/recon/stray_5ba54b6b38/tsdf_mesh_room.ply
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy import ndimage

from twin_io import inside_polygon


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("elements")
    ap.add_argument("--mesh", required=True, help="the scan mesh in the room frame (moved with the origin)")
    ap.add_argument("--real", type=float, default=0.3, help="walls matched within this [m] count as scanned")
    args = ap.parse_args()
    path = Path(args.elements)
    scan_copy = path.with_name("room_elements_scan.json")
    if not scan_copy.exists():
        shutil.copy2(path, scan_copy)
    el = json.loads(scan_copy.read_text())
    poly = np.array(el["room"]["polygon"])
    walls = el["walls"]

    # rectangle sides on the scanned walls (length-weighted); unscanned sides on the polygon's extent
    real = [w for w in walls if w["match_error"] < args.real]
    sides = [w for w in real if w["length"] >= 0.5]           # jogs (a pillar's faces) do not place the sides
    lo, hi = poly.min(0), poly.max(0)
    side = {"x0": lo[0], "x1": hi[0], "y0": lo[1], "y1": hi[1]}
    for key, axis, lower in (("x0", 0, True), ("x1", 0, False), ("y0", 1, True), ("y1", 1, False)):
        mid = (lo[axis] + hi[axis]) / 2
        on = [w for w in sides if abs(w["inward_normal"][axis]) > 0.9 and
              ((np.mean([w["start"][axis], w["end"][axis]]) < mid) == lower)]
        if on:
            side[key] = float(np.average([np.mean([w["start"][axis], w["end"][axis]]) for w in on],
                                         weights=[w["length"] for w in on]))
    x0, x1, y0, y1 = 0.0, side["x1"] - side["x0"], 0.0, side["y1"] - side["y0"]
    shift = -np.array([side["x0"], side["y0"]])               # keep the origin at the min corner
    rect = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])

    def moved(p):
        return (np.asarray(p, float) + shift).tolist()

    new_walls, coverage = [], []
    for k in range(4):
        a, b = rect[k], rect[(k + 1) % 4]
        u = (b - a) / np.linalg.norm(b - a)
        n = np.array([-u[1], u[0]])
        along = [w for w in real if abs(np.dot(w["inward_normal"], n)) > 0.9 and
                 abs(np.dot(np.array(w["start"]) + shift - a, n)) < 0.3]
        coverage.append(sum(w["length"] for w in along) / np.linalg.norm(b - a))
        ref = max(along, key=lambda w: w["length"]) if along else max(walls, key=lambda w: w["length"])
        new_walls.append({"index": k, "start": a.tolist(), "end": b.tolist(), "length": float(np.linalg.norm(b - a)),
                          "inward_normal": n.tolist(), "wall_id": ref["wall_id"] if along else None,
                          "height": ref["height"], "bottom_z": ref["bottom_z"],
                          "confidence": ref["confidence"] if along else "none (closes the open side)",
                          "match_error": 0.0 if along else None, "scanned_fraction": round(coverage[-1], 3)})
    closing = int(np.argmin(coverage))

    openings = []
    for o in el["openings"]:
        w = walls[o["wall"]]
        u = (np.array(w["end"]) - np.array(w["start"])) / w["length"]
        c = np.array(w["start"]) + shift + u * (o["offset"] + o["width"] / 2)
        k = min(range(4), key=lambda k: abs(np.dot(c - rect[k], new_walls[k]["inward_normal"])))
        uk = (rect[(k + 1) % 4] - rect[k]) / new_walls[k]["length"]
        openings.append({**o, "wall": k, "offset": float(np.dot(c - rect[k], uk) - o["width"] / 2)})

    objects = []
    for ob in el["objects"]:
        objects.append({**ob, "center": [*moved(ob["center"][:2]), ob["center"][2]]})
    # jogs: parts of the rectangle outside the scanned polygon (a pillar), after removing the thin slivers
    # a slightly slanted scanned wall leaves along the rectangle's sides (morphological opening, 2 cm grid)
    g, r = 0.02, 3
    xs, ys = np.meshgrid(np.arange(x0 + g / 2, x1, g), np.arange(y0 + g / 2, y1, g), indexing="ij")
    out = ~inside_polygon(np.column_stack([xs.ravel(), ys.ravel()]) - shift, poly).reshape(xs.shape)

    def shifted(m):
        p = np.pad(m, r)
        return [p[r + i:r + i + m.shape[0], r + j:r + j + m.shape[1]] for i in range(-r, r + 1) for j in range(-r, r + 1)]

    inner = np.pad(np.ones_like(out[r:-r, r:-r]), r)                         # the border counts as outside
    core = np.logical_and.reduce(shifted(out | ~inner)) & out                # erosion
    kept = np.logical_or.reduce(shifted(core)) & out                         # dilation back
    labels, n_parts = ndimage.label(kept)                                    # connected components (4-neighbour)
    H = max(w["height"] for w in walls)
    for k in range(1, n_parts + 1):
        pts = np.column_stack([xs[labels == k], ys[labels == k]])
        if len(pts) * g * g < 0.02:
            continue
        c, size = (pts.min(0) + pts.max(0)) / 2, pts.max(0) - pts.min(0) + g
        objects.append({"name": f"column_{sum(o['category'] == 'column' for o in objects):02d}", "id": None,
                        "category": "column", "attributes": {}, "confidence": "scan wall jog", "parent": None,
                        "center": [float(c[0]), float(c[1]), H / 2], "size": [float(size[0]), float(size[1]), H],
                        "yaw_deg": 0.0, "tilt_deg": 0.0, "bottom_z": 0.0})

    T = np.eye(4)
    T[:2, 3] = shift
    el["room"].update(polygon=rect.round(5).tolist(), closing_wall=closing,
                      closing_wall_note=(f"wall {closing} closes the side the scan left open "
                                         f"({100 * coverage[closing]:.0f}% scanned); the space continues there in reality"),
                      polygon_scan=[moved(p) for p in poly])
    el["walls"], el["openings"], el["objects"] = new_walls, openings, objects
    el["transforms"] = {k: (T @ np.array(v)).tolist() for k, v in el["transforms"].items()}
    path.write_text(json.dumps(el, indent=1))
    mesh_scan = Path(args.mesh).with_name(Path(args.mesh).stem + "_scan.ply")
    if not mesh_scan.exists():
        shutil.copy2(args.mesh, mesh_scan)
    mesh = o3d.io.read_triangle_mesh(str(mesh_scan))
    mesh.translate([*shift, 0.0])
    o3d.io.write_triangle_mesh(str(args.mesh), mesh)
    print(f"boxed {path}: {x1:.3f} x {y1:.3f} m, closing wall {closing}, scanned fractions "
          f"{[round(c, 2) for c in coverage]}, {len(openings)} openings, "
          f"{sum(o['category'] == 'column' for o in objects)} column(s)")
    print(f"origin moved by {np.round(shift, 4).tolist()} m (transforms and {args.mesh} follow)")


if __name__ == "__main__":
    main()
