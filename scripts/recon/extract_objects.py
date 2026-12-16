"""Cut the fused scan into per-object meshes for the twin.

The parametric shell (walls, floor, ceiling) replaces the scanned room surfaces,
so scan triangles on the floor, walls and ceiling are dropped. The rest is
assigned to RoomPlan object boxes (whole connected pieces where possible) and
leftover pieces large enough to matter become misc_XX objects.

Each object is stored in its own local frame: origin on the floor at the centre
of its footprint, +X along its yaw. The scan floor is not perfectly flat (ARKit
drift, a few cm), so each object is dropped by the local scan floor height under
it so that it stands on the twin's z = 0 floor. A convex collision hull that
reaches the floor is stored next to the visual mesh.

Usage:
    .venv/bin/python scripts/recon/extract_objects.py --elements recon/room_elements.json \
        --mesh recon/stray_02991fb373/tsdf_mesh_room.ply --ceiling 2.70 --out objects

Writes objects/<name>/<name>.npz and objects/objects.json.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.interpolate import NearestNDInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull

from align_to_roomplan import normalized_box_depth
from twin_io import inside_polygon

DEFAULT_MASS_KG = {"table": 25.0, "chair": 8.0, "storage": 30.0, "sofa": 40.0, "bed": 50.0}


def local_floor_model(V, N, cell=0.25):
    """Nearest-neighbour model of the scan's floor height (the fused floor is not perfectly flat)."""
    sel = (np.abs(N[:, 2]) > 0.95) & (np.abs(V[:, 2]) < 0.15)
    keys = np.floor(V[sel, :2] / cell).astype(int)
    cells = {}
    for k, z in zip(map(tuple, keys), V[sel, 2]):
        cells.setdefault(k, []).append(z)
    centers = np.array([[(a + 0.5) * cell, (b + 0.5) * cell] for (a, b), zs in cells.items() if len(zs) >= 10])
    heights = np.array([np.median(zs) for zs in cells.values() if len(zs) >= 10])
    return NearestNDInterpolator(centers, heights)


def wall_distance(xy, walls):
    """Distance to the nearest wall segment (inside the segment's extent), +inf elsewhere."""
    best = np.full(len(xy), np.inf)
    for w in walls:
        a, b = np.array(w["start"]), np.array(w["end"])
        u = (b - a) / w["length"]
        rel = xy - a
        along = rel @ u
        dist = np.abs(rel @ np.array(w["inward_normal"]))
        within = (along > -0.05) & (along < w["length"] + 0.05)
        best = np.where(within, np.minimum(best, dist), best)
    return best


def triangle_components(F, mask):
    """Connected components of the triangles selected by mask (sharing a vertex)."""
    idx = np.where(mask)[0]
    tri = F[idx]
    n = len(idx)
    rows = np.repeat(np.arange(n), 3)
    graph = coo_matrix((np.ones(3 * n), (rows, tri.reshape(-1))), shape=(n, F.max() + 1)).tocsr()
    adj = graph @ graph.T
    _, labels = connected_components(adj, directed=False)
    out = np.full(len(F), -1)
    out[idx] = labels
    return out


def oriented_hull(points):
    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    centre = points[hull.vertices].mean(0)
    for k, (a, b, c) in enumerate(faces):              # make every face point outward
        n = np.cross(points[b] - points[a], points[c] - points[a])
        if np.dot(n, points[a] - centre) < 0:
            faces[k] = (a, c, b)
    used = np.unique(faces)
    remap = -np.ones(len(points), int)
    remap[used] = np.arange(len(used))
    return points[used], remap[faces]


def build_object(name, category, source, V, F, C, tri_idx, yaw_deg, floor_model, max_tris, extra=None):
    tri = F[tri_idx]
    used = np.unique(tri)
    remap = -np.ones(len(V), int)
    remap[used] = np.arange(len(used))
    verts, faces, colors = V[used], remap[tri], C[used]

    yaw = np.radians(yaw_deg)
    R = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])   # world -> local (rotate by -yaw)
    loc_xy = verts[:, :2] @ R.T
    lo, hi = loc_xy.min(0), loc_xy.max(0)
    centre_local = (lo + hi) / 2
    centre_world = centre_local @ R                                             # back to world
    floor_z = float(np.median(floor_model(verts[:, :2])))
    local = np.column_stack([loc_xy - centre_local, verts[:, 2] - floor_z])

    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(local), o3d.utility.Vector3iVector(faces))
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    if len(faces) > max_tris:
        mesh = mesh.simplify_quadric_decimation(max_tris)
    mesh.remove_unreferenced_vertices()
    local = np.asarray(mesh.vertices)
    footprint = np.column_stack([local[:, :2], np.zeros(len(local))])
    hull_v, hull_f = oriented_hull(np.vstack([local, footprint]))

    size = (local.max(0) - np.array([*local.min(0)[:2], 0.0])).tolist()
    mass = DEFAULT_MASS_KG.get(category, float(np.clip(np.prod(size) * 60.0, 0.5, 20.0)))
    record = {"name": name, "category": category, "source": source,
              "pos": [float(centre_world[0]), float(centre_world[1]), 0.0], "yaw_deg": float(yaw_deg),
              "size": [round(s, 3) for s in size], "mass_kg": round(mass, 2), "static": category == "column",
              "floor_correction_m": round(-floor_z, 4), "triangles": int(len(mesh.triangles))}
    if extra:
        record.update(extra)
    arrays = {"vertices": local.astype(np.float32), "faces": np.asarray(mesh.triangles, np.int32),
              "colors": np.asarray(mesh.vertex_colors, np.float32),
              "hull_vertices": hull_v.astype(np.float32), "hull_faces": hull_f.astype(np.int32)}
    return record, arrays


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--elements", required=True)
    ap.add_argument("--mesh", required=True, help="scan mesh in the room frame")
    ap.add_argument("--ceiling", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--floor-cut", type=float, default=0.035, help="drop triangles this close to the scan floor [m]")
    ap.add_argument("--wall-cut", type=float, default=0.06, help="drop triangles this close to a wall [m]")
    ap.add_argument("--ceiling-cut", type=float, default=0.08)
    ap.add_argument("--max-tris", type=int, default=40000, help="decimate objects above this")
    ap.add_argument("--min-misc-tris", type=int, default=600)
    args = ap.parse_args()

    elements = json.loads(Path(args.elements).read_text())
    poly = np.array(elements["room"]["polygon"])
    walls = elements["walls"]
    boxes = sorted(elements["objects"], key=lambda o: np.prod(o["size"]))      # small boxes claim first

    mesh = o3d.io.read_triangle_mesh(args.mesh)
    mesh.compute_vertex_normals()
    V, F = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    C, N = np.asarray(mesh.vertex_colors), np.asarray(mesh.vertex_normals)
    centroid = V[F].mean(1)

    floor_model = local_floor_model(V, N)
    height_above_floor = centroid[:, 2] - floor_model(centroid[:, :2])
    keep = (height_above_floor > args.floor_cut) & (centroid[:, 2] < args.ceiling - args.ceiling_cut)
    keep &= inside_polygon(centroid[:, :2], poly)
    keep &= wall_distance(centroid[:, :2], walls) > args.wall_cut
    print(f"scan triangles {len(F)}, after removing floor/walls/ceiling: {keep.sum()}")

    # RoomPlan objects take what lies in their (inflated) boxes. Where boxes
    # overlap (chair tucked under a desk) a triangle goes to the box it is
    # deepest in. Desks get extra headroom for monitors and other items on top.
    owner = np.full(len(F), -1)
    depth_in_box = np.full(len(F), np.inf)
    for b, box in enumerate(boxes):
        top = 0.45 if box["category"] == "table" else 0.10
        nd = normalized_box_depth(centroid, box, margin_xy=0.08, margin_bottom=0.05, margin_top=top)
        better = keep & (nd <= 1.0) & (nd < depth_in_box)
        owner[better], depth_in_box[better] = b, nd[better]

    rest = keep & (owner < 0)
    comp = triangle_components(F, rest)
    misc_groups = [np.where(comp == c)[0] for c in np.unique(comp[rest])]

    objects_dir = Path(args.out)
    objects_dir.mkdir(parents=True, exist_ok=True)
    records = []

    def save(record, arrays):
        d = objects_dir / record["name"]
        d.mkdir(exist_ok=True)
        np.savez_compressed(d / f"{record['name']}.npz", **arrays)
        records.append(record)

    for b, box in enumerate(boxes):
        tris = np.where(owner == b)[0]
        if len(tris) < 50:
            print(f"  {box['name']}: no scan geometry, skipped")
            continue
        save(*build_object(box["name"], box["category"], "roomplan", V, F, C, tris, box["yaw_deg"],
                           floor_model, args.max_tris,
                           {"roomplan_id": box["id"], "roomplan_confidence": box["confidence"],
                            "roomplan_size": box["size"]}))

    misc_groups.sort(key=lambda t: -len(t))
    k = 0
    for tris in misc_groups:
        pts = centroid[tris]
        extent = pts.max(0) - pts.min(0)
        if len(tris) < args.min_misc_tris or max(extent[:2]) < 0.15 or pts[:, 2].max() < 0.12:
            continue
        if pts[:, 2].min() > 1.5:
            continue                               # ceiling-mounted (luminaire bodies): modelled as lights
        (_, _), (_, _), angle = cv2.minAreaRect(pts[:, :2].astype(np.float32))
        record, arrays = build_object(f"misc_{k:02d}", "misc", "scan_cluster", V, F, C, tris, float(angle),
                                      floor_model, args.max_tris)
        # tall, thin pieces (pipes, curtains, poles) would just topple: keep them fixed
        record["static"] = record["size"][2] > 1.0 and min(record["size"][:2]) < 0.25
        save(record, arrays)
        k += 1

    records.sort(key=lambda r: r["name"])
    (objects_dir / "objects.json").write_text(json.dumps(records, indent=2))
    for r in records:
        print(f"  {r['name']:12s} {r['source']:12s} pos ({r['pos'][0]:.2f}, {r['pos'][1]:.2f})  yaw {r['yaw_deg']:7.1f}"
              f"  size {r['size']}  tris {r['triangles']}  floor_corr {r['floor_correction_m']:+.3f}")


if __name__ == "__main__":
    main()
