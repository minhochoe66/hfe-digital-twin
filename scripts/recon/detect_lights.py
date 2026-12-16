"""Locate ceiling luminaires in a Stray recording.

Saturated pixels are cast as camera rays onto the ceiling plane (room frame).
A hit is kept when the ray rises, lands inside the room polygon, and the LiDAR
depth at that pixel does not show a closer surface (rejects the window, glare
on walls and reflections). Hits from many frames are rasterised on the
ceiling, and each connected blob seen in enough frames becomes a luminaire
(min-area rectangle).

Usage:
    .venv/bin/python scripts/recon/detect_lights.py --stray recon/stray_02991fb373 \
        --elements recon/room_elements.json --ceiling 2.70 --out recon

Writes lights_detected.json and lights_topdown.png to --out.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from twin_io import ROOT, StrayScan, inside_polygon


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stray", required=True, help="output dir of fuse_stray.py (with alignment.json)")
    ap.add_argument("--elements", required=True, help="room_elements.json")
    ap.add_argument("--ceiling", type=float, required=True, help="ceiling height in the room frame [m]")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--threshold", type=int, default=250, help="grey level counted as saturated")
    ap.add_argument("--min-frames", type=int, default=8, help="frames a blob must be seen in")
    ap.add_argument("--cell", type=float, default=0.02, help="ceiling raster cell [m]")
    args = ap.parse_args()

    stray_dir, out = Path(args.stray), Path(args.out)
    meta = json.loads((stray_dir / "meta.json").read_text())
    elements = json.loads(Path(args.elements).read_text())
    T_room = np.array(elements["transforms"]["room_from_stray_arkit"])
    poly = np.array(elements["room"]["polygon"])
    scan = StrayScan(ROOT / meta["source"])

    work = (480, 360)                                   # processing resolution
    u, v = np.meshgrid(np.arange(work[0]), np.arange(work[1]))
    lo = poly.min(0)
    grid_shape = tuple(np.ceil((poly.max(0) - lo) / args.cell).astype(int)[::-1])   # rows = y, cols = x
    hits = np.zeros(grid_shape, np.float32)             # hits per cell, each frame counted once
    frames_seen = []

    for i, bgr in scan.iter_rgb(range(0, len(scan), args.stride)):
        grey = cv2.cvtColor(cv2.resize(bgr, work, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        bright = grey >= args.threshold
        if bright.sum() < 10:
            continue
        fx, fy, cx, cy = scan.intrinsics(i, work)
        pu, pv = u[bright], v[bright]
        rays = np.column_stack([(pu - cx) / fx, (pv - cy) / fy, np.ones(len(pu))])   # camera z = 1
        T = T_room @ scan.pose(i)
        d = rays @ T[:3, :3].T
        c = T[:3, 3]
        up = d[:, 2] > 0.05
        t = np.where(up, (args.ceiling - c[2]) / np.where(up, d[:, 2], 1.0), -1.0)     # = camera-z depth of the hit
        hit = c + t[:, None] * d
        # LiDAR depth at the same pixel: a clearly closer surface means the pixel is not the ceiling
        depth = scan.depth(i)
        du = np.clip(((pu + 0.5) * depth.shape[1] / work[0]).astype(int), 0, depth.shape[1] - 1)
        dv = np.clip(((pv + 0.5) * depth.shape[0] / work[1]).astype(int), 0, depth.shape[0] - 1)
        measured = depth[dv, du]
        keep = up & (t > 0.2) & ((measured == 0) | (measured > t - 0.35))
        keep &= inside_polygon(hit[:, :2], poly)
        if keep.sum() == 0:
            continue
        cells = np.floor((hit[keep, :2] - lo) / args.cell).astype(int)
        cells = np.unique(cells, axis=0)
        ok = (cells[:, 0] < grid_shape[1]) & (cells[:, 1] < grid_shape[0])
        hits[cells[ok, 1], cells[ok, 0]] += 1
        frames_seen.append(i)

    # blobs: cells hit in several frames, closed to merge panel interiors
    mask = (hits >= 3).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    lights = []
    for k in range(1, n):
        region = labels == k
        area = region.sum() * args.cell ** 2
        support = int(hits[region].max())
        if area < 0.01 or support < args.min_frames:
            continue
        ys, xs = np.nonzero(region)
        pts = (np.column_stack([xs, ys]) * args.cell + lo).astype(np.float32)
        (cx_, cy_), (w, h), angle = cv2.minAreaRect(pts)
        if w < h:
            w, h, angle = h, w, angle + 90.0
        lights.append({"name": f"luminaire_{len(lights):02d}", "center": [float(cx_), float(cy_), args.ceiling],
                       "size": [float(w), float(h)], "yaw_deg": float(((angle + 90) % 180) - 90),
                       "blob_area_m2": float(area), "max_frames": support})
    lights.sort(key=lambda L: (L["center"][1], L["center"][0]))
    for k, L in enumerate(lights):
        L["name"] = f"luminaire_{k:02d}"

    report = {"ceiling": args.ceiling, "frames_with_bright_ceiling_hits": len(frames_seen),
              "frames_scanned": len(range(0, len(scan), args.stride)), "lights": lights}
    (out / "lights_detected.json").write_text(json.dumps(report, indent=2))

    # visual check: hit heat map (flipped so +Y is up) with rectangles
    vis = cv2.applyColorMap(np.clip(hits / max(hits.max(), 1) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    scale = 3
    vis = cv2.resize(vis, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    def px(xy):
        return ((np.asarray(xy) - lo) / args.cell * scale).astype(np.int32)
    cv2.polylines(vis, [px(poly)], True, (255, 255, 255), 1)
    for L in lights:
        box = cv2.boxPoints(((L["center"][0], L["center"][1]), tuple(L["size"]), L["yaw_deg"]))
        cv2.polylines(vis, [px(box)], True, (0, 255, 0), 2)
    vis = cv2.flip(vis, 0)
    for L in lights:
        p = px(L["center"][:2])
        cv2.putText(vis, L["name"][-2:], (int(p[0]) - 8, vis.shape[0] - int(p[1]) + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.imwrite(str(out / "lights_topdown.png"), vis)

    print(f"frames with bright ceiling hits: {len(frames_seen)} / {report['frames_scanned']}")
    for L in lights:
        print(f"  {L['name']}: center ({L['center'][0]:.2f}, {L['center'][1]:.2f})  size {L['size'][0]:.2f} x {L['size'][1]:.2f} m"
              f"  yaw {L['yaw_deg']:.0f}  frames {L['max_frames']}")


if __name__ == "__main__":
    main()
