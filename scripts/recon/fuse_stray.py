"""Fuse a Stray Scanner recording into a coloured TSDF mesh (in that recording's ARKit frame).

Usage:
    .venv/bin/python scripts/recon/fuse_stray.py data/02991fb373 --out recon/stray_02991fb373

Writes tsdf_mesh_arkit.ply and meta.json to --out. The mesh stays in the
recording's own ARKit world frame (+Y up); align_to_roomplan.py moves it into
the room frame.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from twin_io import StrayScan, repo_path, transform_points


def scene_bounds(scan, args, step=30, margin=0.2):
    """Axis-aligned bounds of the back-projected depth (robust percentiles), in ARKit world."""
    pts = []
    for i in range(0, len(scan), step):
        depth = scan.depth(i)
        ok = (scan.confidence(i) >= args.min_conf) & (depth > 0) & (depth < args.max_depth)
        v, u = np.nonzero(ok)
        z = depth[ok]
        fx, fy, cx, cy = scan.intrinsics(i, scan.depth_size)
        cam = np.column_stack([(u - cx) / fx * z, (v - cy) / fy * z, z])
        pts.append(transform_points(scan.pose(i), cam[::7]))
    pts = np.concatenate(pts)
    return np.percentile(pts, 0.1, axis=0) - margin, np.percentile(pts, 99.9, axis=0) + margin


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stray_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=3, help="use every Nth frame")
    ap.add_argument("--voxel", type=float, default=0.02, help="TSDF voxel size [m]")
    ap.add_argument("--trunc", type=float, default=0.08, help="TSDF truncation distance [m]")
    ap.add_argument("--max-depth", type=float, default=3.5, help="ignore LiDAR depth beyond this [m]")
    ap.add_argument("--min-conf", type=int, default=2, help="minimum ARKit depth confidence (0-2)")
    args = ap.parse_args()

    scan = StrayScan(args.stray_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    w, h = scan.depth_size
    indices = list(range(0, len(scan), args.stride))
    print(f"{len(scan)} frames, fusing {len(indices)} (stride {args.stride}), depth {w}x{h}, rgb {scan.rgb_size}")

    # ScalableTSDFVolume returns empty meshes in open3d 0.20, so use a uniform
    # cube sized from a sparse pre-pass over the recording.
    lo, hi = scene_bounds(scan, args)
    length = float(np.max(hi - lo))
    resolution = int(np.ceil(length / args.voxel))
    print(f"volume origin {np.round(lo, 2)}, cube {length:.2f} m, {resolution}^3 voxels")
    volume = o3d.pipelines.integration.UniformTSDFVolume(
        length=resolution * args.voxel, resolution=resolution, sdf_trunc=args.trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8, origin=lo)

    t0 = time.time()
    used = 0
    for i, bgr in scan.iter_rgb(indices):
        depth = scan.depth(i)
        depth[scan.confidence(i) < args.min_conf] = 0.0
        rgb = cv2.cvtColor(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(rgb)), o3d.geometry.Image(depth),
            depth_scale=1.0, depth_trunc=args.max_depth, convert_rgb_to_intensity=False)
        fx, fy, cx, cy = scan.intrinsics(i, scan.depth_size)
        intrinsic = o3d.camera.PinholeCameraIntrinsic(w, h, fx, fy, cx, cy)
        volume.integrate(rgbd, intrinsic, np.linalg.inv(scan.pose(i)))
        used += 1
        if used % 300 == 0:
            print(f"  integrated {used}/{len(indices)}  ({time.time() - t0:.0f}s)")

    mesh = volume.extract_triangle_mesh()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    # drop small floating fragments (LiDAR noise through the window, etc.)
    clusters, counts, _ = mesh.cluster_connected_triangles()
    clusters, counts = np.asarray(clusters), np.asarray(counts)
    mesh.remove_triangles_by_mask(counts[clusters] < 500)
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(out / "tsdf_mesh_arkit.ply"), mesh)

    meta = {
        "source": repo_path(args.stray_dir),
        "frames_total": len(scan), "frames_fused": used, "stride": args.stride,
        "voxel": args.voxel, "trunc": args.trunc, "max_depth": args.max_depth, "min_conf": args.min_conf,
        "vertices": len(mesh.vertices), "triangles": len(mesh.triangles),
        "frame": "Stray ARKit world (+Y up, metres)",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"done in {time.time() - t0:.0f}s: {meta['vertices']} vertices, {meta['triangles']} triangles -> {out}")


if __name__ == "__main__":
    main()
