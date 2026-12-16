"""Register a fused Stray scan to the RoomPlan scan and express both in the room frame.

Usage:
    .venv/bin/python scripts/recon/align_to_roomplan.py \
        --roomplan data/openplan3d-scan-<...> --stray recon/stray_02991fb373 --out recon

Room frame: +Z up, metres, floor at z = 0, walls parallel to X/Y, origin at the
min corner of the floor polygon's bounding box (see twin_io.py).

Both apps record gravity-aligned ARKit frames, so the registration only solves
yaw + translation (4 DOF): floor height from the scan's lowest horizontal
plane, yaw candidates from the dominant wall direction (4 x 90 deg), then a
point-to-plane ICP against the RoomPlan walls and floor. Candidates are scored
by structural fit plus how well the scan's furniture falls into RoomPlan's
object boxes (this breaks the 180 deg symmetry of a near-rectangular room).

Outputs (in --out):
    room_elements.json               RoomPlan walls / openings / objects in the room frame
    <stray>/tsdf_mesh_room.ply       Stray mesh in the room frame
    <stray>/alignment.json           transform + quality metrics
    topdown.png                      overlay for visual checking
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from twin_io import ROOT, YUP_TO_ZUP, StrayScan, inside_polygon, load_roomplan, rot_z, transform_points, translation


# ---------------------------------------------------------------- RoomPlan -> room frame

def room_frame_from_roomplan(rp):
    """4x4 transform RoomPlan-ARKit -> room frame."""
    angles, weights = [], []
    for wall in rp["walls"]:
        d = (YUP_TO_ZUP @ wall["T"])[:3, 0]          # local x = along the wall
        angles.append(np.arctan2(d[1], d[0]))
        weights.append(wall["dims"][0])
    a, wt = np.array(angles), np.array(weights)
    phi = 0.25 * np.arctan2(np.sum(wt * np.sin(4 * a)), np.sum(wt * np.cos(4 * a)))
    R = rot_z(-phi) @ YUP_TO_ZUP
    floor = rp["floors"][0]
    corners = transform_points(R @ floor["T"], floor["polygon"])
    origin = np.array([corners[:, 0].min(), corners[:, 1].min(), corners[:, 2].mean()])
    return translation(-origin) @ R


def polygon_area(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


def roomplan_in_room_frame(rp, T):
    """Floor polygon (CCW), walls as polygon edges, openings and objects, all in the room frame."""
    floor = rp["floors"][0]
    poly = transform_points(T @ floor["T"], floor["polygon"])[:, :2]
    if polygon_area(poly) < 0:
        poly = poly[::-1]

    walls = []
    for wall in rp["walls"]:
        Tw = T @ wall["T"]
        c, u, half = Tw[:3, 3], Tw[:3, 0], wall["dims"][0] / 2
        walls.append({"id": wall["id"], "p0": (c - u * half)[:2], "p1": (c + u * half)[:2],
                      "height": float(wall["dims"][1]), "bottom_z": float(c[2] - wall["dims"][1] / 2),
                      "confidence": wall["confidence"]})

    edges = []
    for k in range(len(poly)):
        a, b = poly[k], poly[(k + 1) % len(poly)]

        def match(w):
            return min(np.linalg.norm(w["p0"] - a) + np.linalg.norm(w["p1"] - b),
                       np.linalg.norm(w["p0"] - b) + np.linalg.norm(w["p1"] - a))
        best = min(walls, key=match)
        u = (b - a) / np.linalg.norm(b - a)
        edges.append({"index": k, "start": a, "end": b, "length": float(np.linalg.norm(b - a)),
                      "dir": u, "inward_normal": np.array([-u[1], u[0]]), "wall_id": best["id"],
                      "height": best["height"], "bottom_z": best["bottom_z"],
                      "confidence": best["confidence"], "match_error": float(match(best) / 2)})

    openings = []
    for group, kind in [("doors", "door"), ("windows", "window"), ("openings", "opening")]:
        for o in rp[group]:
            c = (T @ o["T"])[:3, 3]
            on_parent = [e for e in edges if e["wall_id"] == o["parent"]]
            edge = on_parent[0] if on_parent else min(
                edges, key=lambda e: abs(np.dot(c[:2] - e["start"], e["inward_normal"])))
            along = float(np.dot(c[:2] - edge["start"], edge["dir"]))
            width, height = float(o["dims"][0]), float(o["dims"][1])
            openings.append({"type": kind, "id": o["id"], "wall": edge["index"],
                             "offset": along - width / 2, "width": width, "height": height,
                             "sill": float(c[2] - height / 2), "confidence": o["confidence"],
                             "is_open": o["category_attrs"].get("isOpen"),
                             "distance_to_wall": float(np.dot(c[:2] - edge["start"], edge["inward_normal"]))})

    objects, counter = [], Counter()
    for ob in rp["objects"]:
        To = T @ ob["T"]
        c, xa, ya = To[:3, 3], To[:3, 0], To[:3, 1]
        w, h, d = ob["dims"]
        name = f"{ob['category']}_{counter[ob['category']]:02d}"
        counter[ob["category"]] += 1
        objects.append({"name": name, "id": ob["id"], "category": ob["category"],
                        "attributes": ob["attributes"], "confidence": ob["confidence"],
                        "parent": ob["parent"], "center": c.tolist(), "size": [float(w), float(d), float(h)],
                        "yaw_deg": float(np.degrees(np.arctan2(xa[1], xa[0]))),
                        "tilt_deg": float(np.degrees(np.arccos(min(1.0, abs(ya[2]))))),
                        "bottom_z": float(c[2] - h / 2)})
    return poly, edges, openings, objects


def normalized_box_depth(P, box, margin_xy, margin_bottom, margin_top):
    """<= 1 inside the inflated box; smaller = deeper inside (max over axes of |offset| / half-extent)."""
    c = np.array(box["center"])
    yaw = np.radians(box["yaw_deg"])
    d = P - c
    lx = d[:, 0] * np.cos(yaw) + d[:, 1] * np.sin(yaw)
    ly = -d[:, 0] * np.sin(yaw) + d[:, 1] * np.cos(yaw)
    sx, sy, sz = box["size"]
    z0, z1 = c[2] - sz / 2 - margin_bottom, c[2] + sz / 2 + margin_top
    return np.max([np.abs(lx) / (sx / 2 + margin_xy), np.abs(ly) / (sy / 2 + margin_xy),
                   np.abs(P[:, 2] - (z0 + z1) / 2) / ((z1 - z0) / 2)], axis=0)


# ---------------------------------------------------------------- registration

def sample_model(poly, edges, height, step=0.02):
    """Dense points + normals on the RoomPlan walls and floor (room frame)."""
    pts, nrm = [], []
    for e in edges:
        s, z = np.meshgrid(np.arange(0.0, e["length"], step), np.arange(0.0, height, step))
        xy = e["start"] + s.reshape(-1, 1) * e["dir"]
        pts.append(np.column_stack([xy, z.reshape(-1)]))
        nrm.append(np.tile([e["inward_normal"][0], e["inward_normal"][1], 0.0], (s.size, 1)))
    lo, hi = poly.min(0), poly.max(0)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], step), np.arange(lo[1], hi[1], step))
    g = np.column_stack([gx.reshape(-1), gy.reshape(-1)])
    g = g[inside_polygon(g, poly)]
    pts.append(np.column_stack([g, np.zeros(len(g))]))
    nrm.append(np.tile([0.0, 0.0, 1.0], (len(g), 1)))
    return np.concatenate(pts), np.concatenate(nrm)


def horizontal_peaks(P, N, bin_size=0.01):
    """Heights of the floor (lowest) and ceiling (highest) dominant horizontal planes."""
    z = P[np.abs(N[:, 2]) > 0.95, 2]
    hist, edges = np.histogram(z, bins=np.arange(z.min(), z.max() + bin_size, bin_size))
    smooth = np.convolve(hist, np.ones(5) / 5, mode="same")
    peaks = [k for k in range(1, len(smooth) - 1)
             if smooth[k] >= smooth[k - 1] and smooth[k] >= smooth[k + 1] and smooth[k] > 0.15 * smooth.max()]
    centers = edges[:-1] + bin_size / 2

    def refine(z0):
        near = z[np.abs(z - z0) < 0.04]
        return float(np.median(near))
    return refine(centers[peaks[0]]), refine(centers[peaks[-1]])


def icp_4dof(src, model_pts, model_nrm, tree, T, thresholds=(0.25, 0.12, 0.06, 0.04), iters=20):
    """Point-to-plane ICP over yaw about +Z and a 3D translation."""
    for thr in thresholds:
        for _ in range(iters):
            p = transform_points(T, src)
            d, idx = tree.query(p, distance_upper_bound=thr)
            ok = np.isfinite(d)
            if ok.sum() < 100:
                break
            p, q, n = p[ok], model_pts[idx[ok]], model_nrm[idx[ok]]
            r = np.einsum("ij,ij->i", n, p - q)
            J = np.column_stack([n[:, 1] * p[:, 0] - n[:, 0] * p[:, 1], n[:, 0], n[:, 1], n[:, 2]])
            delta = thr / 3                                   # Huber weights
            wts = np.where(np.abs(r) <= delta, 1.0, delta / np.maximum(np.abs(r), 1e-9))
            JW = J * wts[:, None]
            dx = np.linalg.solve(JW.T @ J + 1e-6 * np.eye(4), -JW.T @ r)
            T = translation(dx[1:]) @ rot_z(dx[0]) @ T
            if np.abs(dx[0]) < 1e-5 and np.linalg.norm(dx[1:]) < 1e-5:
                break
    return T


def fit_quality(src, T, tree, inlier=0.04):
    d, _ = tree.query(transform_points(T, src))
    ok = d < inlier
    return float(ok.mean()), float(np.sqrt(np.mean(d[ok] ** 2))) if ok.any() else float("nan")


def furniture_score(P, objects, poly, edges):
    """Fraction of mid-height scan points away from walls that land inside RoomPlan object boxes."""
    sel = (P[:, 2] > 0.1) & (P[:, 2] < 1.3) & inside_polygon(P[:, :2], poly)
    Q = P[sel]
    wall_dist = np.min([np.abs((Q[:, :2] - e["start"]) @ e["inward_normal"]) for e in edges], axis=0)
    Q = Q[wall_dist > 0.25]
    if len(Q) == 0:
        return 0.0
    inside = np.zeros(len(Q), dtype=bool)
    for ob in objects:
        inside |= normalized_box_depth(Q, ob, 0.1, 0.1, 0.1) <= 1.0
    return float(inside.mean())


def register(P, N, poly, edges, objects, height):
    model_pts, model_nrm = sample_model(poly, edges, height)
    tree = cKDTree(model_pts)

    z_floor, z_ceiling = horizontal_peaks(P, N)
    P = P - [0.0, 0.0, z_floor]
    walls = (np.abs(N[:, 2]) < 0.2) & (P[:, 2] > 0.15) & (P[:, 2] < min(2.3, z_ceiling - z_floor - 0.2))
    floor = (np.abs(N[:, 2]) > 0.9) & (np.abs(P[:, 2]) < 0.08)
    structural = np.where(walls | floor)[0]
    rng = np.random.default_rng(0)
    src = P[rng.choice(structural, min(60000, len(structural)), replace=False)]

    beta = np.arctan2(N[walls, 1], N[walls, 0])
    phi_s = 0.25 * np.arctan2(np.sin(4 * beta).sum(), np.cos(4 * beta).sum())
    poly_center = (poly.min(0) + poly.max(0)) / 2

    candidates = []
    for k in range(4):
        psi = -phi_s + k * np.pi / 2
        W = transform_points(rot_z(psi), P[walls])
        lo, hi = np.percentile(W[:, :2], 1, axis=0), np.percentile(W[:, :2], 99, axis=0)
        t = np.append(poly_center - (lo + hi) / 2, 0.0)
        T = icp_4dof(src, model_pts, model_nrm, tree, translation(t) @ rot_z(psi))
        fitness, rmse = fit_quality(src, T, tree)
        furn = furniture_score(transform_points(T, P), objects, poly, edges)
        candidates.append({"k": k, "T": T, "fitness": fitness, "rmse": rmse, "furniture": furn,
                           "score": fitness + 0.5 * furn,
                           "yaw_deg": float(np.degrees(np.arctan2(T[1, 0], T[0, 0])))})
    candidates.sort(key=lambda c: -c["score"])
    best = candidates[0]
    T_total = best["T"] @ translation([0.0, 0.0, -z_floor])   # acts on Z-up scan points
    return T_total, candidates, z_floor, z_ceiling


# ---------------------------------------------------------------- quality metrics

def metrics(P, N, poly, edges, objects, roomplan_height):
    out = {}
    walls = (np.abs(N[:, 2]) < 0.2) & (P[:, 2] > 0.3) & (P[:, 2] < 2.2)
    per_wall = []
    for e in edges:
        rel = P[walls, :2] - e["start"]
        along, dist = rel @ e["dir"], rel @ e["inward_normal"]
        near = (along > 0.15) & (along < e["length"] - 0.15) & (np.abs(dist) < 0.2)
        if near.sum() < 50:
            per_wall.append({"edge": e["index"], "points": int(near.sum())})
            continue
        dd = dist[near]
        per_wall.append({"edge": e["index"], "length": round(e["length"], 3), "points": int(near.sum()),
                         "offset_median_m": round(float(np.median(dd)), 4),
                         "offset_mad_m": round(float(np.median(np.abs(dd - np.median(dd)))), 4)})
    out["walls"] = per_wall

    floor = (np.abs(N[:, 2]) > 0.95) & (np.abs(P[:, 2]) < 0.1)
    out["floor_z_p5_p50_p95"] = np.round(np.percentile(P[floor, 2], [5, 50, 95]), 4).tolist()

    _, z_ceiling = horizontal_peaks(P, N)
    ceil = (np.abs(N[:, 2]) > 0.95) & (np.abs(P[:, 2] - z_ceiling) < 0.12) & inside_polygon(P[:, :2], poly)
    out["ceiling_height_stray_m"] = round(z_ceiling, 4)
    out["ceiling_z_p10_p50_p90"] = np.round(np.percentile(P[ceil, 2], [10, 50, 90]), 4).tolist()
    out["wall_height_roomplan_m"] = round(float(roomplan_height), 4)
    cell = 0.1
    lo, hi = poly.min(0), poly.max(0)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], cell) + cell / 2, np.arange(lo[1], hi[1], cell) + cell / 2)
    g = np.column_stack([gx.reshape(-1), gy.reshape(-1)])
    g = g[inside_polygon(g, poly)]
    hit = set(map(tuple, np.floor((P[ceil, :2] - lo) / cell).astype(int)))
    cells = np.floor((g - lo) / cell).astype(int)
    out["ceiling_coverage"] = round(float(np.mean([tuple(c) in hit for c in cells])), 3)

    per_obj = []
    for ob in objects:
        inside = (normalized_box_depth(P, ob, 0.05, 0.05, 0.05) <= 1.0) & (P[:, 2] > 0.03)
        top = float(np.percentile(P[inside, 2], 98)) if inside.sum() > 20 else None
        per_obj.append({"name": ob["name"], "confidence": ob["confidence"], "points_in_box": int(inside.sum()),
                        "roomplan_top_z": round(ob["bottom_z"] + ob["size"][2], 3),
                        "scan_top_z_p98": None if top is None else round(top, 3)})
    out["objects"] = per_obj
    return out


# ---------------------------------------------------------------- top-down overlay

def draw_topdown(path, poly, edges, openings, objects, P, traj, scale=120, margin=0.5):
    lo, hi = poly.min(0) - margin, poly.max(0) + margin
    W, H = int((hi[0] - lo[0]) * scale), int((hi[1] - lo[1]) * scale)
    img = np.full((H, W, 3), 255, np.uint8)

    def px(xy):
        xy = np.atleast_2d(xy)
        return np.column_stack([(xy[:, 0] - lo[0]) * scale, (hi[1] - xy[:, 1]) * scale]).round().astype(np.int32)

    def splat(sel, color):
        q = px(P[sel, :2])
        ok = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
        img[q[ok, 1], q[ok, 0]] = color

    splat((P[:, 2] > 0.08) & (P[:, 2] < 1.5), (120, 190, 250))     # furniture band: orange
    splat((P[:, 2] > 1.6) & (P[:, 2] < 2.2), (90, 90, 90))         # upper walls: grey
    cv2.polylines(img, [px(traj)], False, (200, 80, 200), 1, cv2.LINE_AA)
    cv2.polylines(img, [px(poly)], True, (0, 0, 0), 2, cv2.LINE_AA)
    for e in edges:
        m = px((e["start"] + e["end"]) / 2 + e["inward_normal"] * 0.18)[0]
        cv2.putText(img, f"W{e['index']}", tuple(m - [12, -5]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    for o in openings:
        e = edges[o["wall"]]
        a = e["start"] + e["dir"] * o["offset"]
        b = a + e["dir"] * o["width"]
        color = (255, 120, 0) if o["type"] == "window" else (40, 80, 160)
        cv2.line(img, tuple(px(a)[0]), tuple(px(b)[0]), color, 6, cv2.LINE_AA)
    for ob in objects:
        c, (sx, sy, _), yaw = np.array(ob["center"][:2]), ob["size"], np.radians(ob["yaw_deg"])
        R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        corners = c + (np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [sx / 2, sy / 2]) @ R.T
        cv2.polylines(img, [px(corners)], True, (0, 150, 0), 2, cv2.LINE_AA)
        cv2.putText(img, ob["name"], tuple(px(c)[0] - [30, 0]), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 110, 0), 1, cv2.LINE_AA)
    x0, y0 = int(0.15 * scale), H - int(0.15 * scale)                # 1 m scale bar + axes
    cv2.line(img, (x0, y0), (x0 + scale, y0), (0, 0, 0), 3)
    cv2.putText(img, "1 m", (x0 + scale // 2 - 12, y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    o = px(np.zeros(2))[0]
    cv2.arrowedLine(img, tuple(o), tuple(o + [int(0.5 * scale), 0]), (0, 0, 255), 2, tipLength=0.2)
    cv2.arrowedLine(img, tuple(o), tuple(o - [0, int(0.5 * scale)]), (0, 160, 0), 2, tipLength=0.2)
    cv2.imwrite(str(path), img)


# ---------------------------------------------------------------- main

def to_jsonable(x):
    if isinstance(x, dict):
        return {k: to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return np.round(x, 5).tolist()
    if isinstance(x, (np.floating, float)):
        return round(float(x), 5)
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roomplan", required=True, help="OpenPlan3D scan package dir or RoomPlan JSON")
    ap.add_argument("--stray", required=True, help="output dir of fuse_stray.py")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out, stray_dir = Path(args.out), Path(args.stray)

    rp = load_roomplan(args.roomplan)
    T_room_rp = room_frame_from_roomplan(rp)
    poly, edges, openings, objects = roomplan_in_room_frame(rp, T_room_rp)
    rp_height = float(np.median([e["height"] for e in edges]))

    mesh = o3d.io.read_triangle_mesh(str(stray_dir / "tsdf_mesh_arkit.ply"))
    mesh.compute_vertex_normals()
    mesh_z = o3d.geometry.TriangleMesh(mesh).transform(YUP_TO_ZUP)
    pcd = o3d.geometry.PointCloud(mesh_z.vertices)
    pcd.normals = mesh_z.vertex_normals
    pcd = pcd.voxel_down_sample(0.03)
    P, N = np.asarray(pcd.points), np.asarray(pcd.normals)

    T_scan, candidates, z_floor, z_ceiling = register(P, N, poly, edges, objects, rp_height)
    T_room_stray = T_scan @ YUP_TO_ZUP
    P_room = transform_points(T_scan, P)
    N_room = N @ T_scan[:3, :3].T
    quality = metrics(P_room, N_room, poly, edges, objects, rp_height)

    mesh_room = o3d.geometry.TriangleMesh(mesh).transform(T_room_stray)
    o3d.io.write_triangle_mesh(str(stray_dir / "tsdf_mesh_room.ply"), mesh_room)

    meta = json.loads((stray_dir / "meta.json").read_text())
    traj = transform_points(T_room_stray, StrayScan(ROOT / meta["source"]).positions)[:, :2]
    draw_topdown(out / "topdown.png", poly, edges, openings, objects, P_room, traj)

    elements = {
        "frame": {"up": "+Z", "units": "m", "floor_z": 0.0,
                  "origin": "min corner of the floor polygon bounding box",
                  "axes": "walls parallel to X/Y (yaw chosen with |rotation| <= 45 deg from RoomPlan's ARKit frame)"},
        "source": {"roomplan": rp["source"], "stray": meta["source"]},
        "room": {"polygon": poly, "polygon_note": "counter-clockwise; edge k runs from polygon[k] to polygon[k+1]",
                 "wall_height_roomplan": rp_height, "ceiling_height_stray": quality["ceiling_height_stray_m"]},
        "walls": [{k: e[k] for k in ("index", "start", "end", "length", "inward_normal", "wall_id",
                                      "height", "bottom_z", "confidence", "match_error")} for e in edges],
        "openings": openings,
        "openings_note": "offset = distance along the wall from edge start to the opening's near side; sill = bottom height",
        "objects": objects,
        "transforms": {"room_from_roomplan_arkit": T_room_rp, "room_from_stray_arkit": T_room_stray},
    }
    (out / "room_elements.json").write_text(json.dumps(to_jsonable(elements), indent=2))

    report = {
        "T_room_from_stray_arkit": T_room_stray,
        "stray_floor_y_arkit": z_floor, "stray_ceiling_y_arkit": z_ceiling,
        "candidates": [{k: c[k] for k in ("k", "yaw_deg", "fitness", "rmse", "furniture", "score")} for c in candidates],
        "quality": quality,
    }
    (stray_dir / "alignment.json").write_text(json.dumps(to_jsonable(report), indent=2))

    print("yaw candidates (fitness@4cm, rmse, furniture, score):")
    for c in candidates:
        print(f"  k={c['k']} yaw={c['yaw_deg']:7.2f}  fit={c['fitness']:.3f}  rmse={c['rmse']*100:.2f}cm"
              f"  furn={c['furniture']:.3f}  score={c['score']:.3f}")
    print(json.dumps(to_jsonable(quality), indent=1))


if __name__ == "__main__":
    main()
