"""Assemble scene/scene.json, the single description of the twin, from the processing outputs.

Usage:
    .venv/bin/python scripts/recon/make_scene.py --elements recon/room_elements.json \
        --lights recon/lights_detected.json --objects objects/objects.json \
        --scan recon/stray_02991fb373/tsdf_mesh_room.ply --ceiling 2.70 --out scene/scene.json

Everything that was not measured is marked "assumed" so it can be replaced:
luminaire output / colour temperature / panel size, surface reflectances,
compass orientation, site location and daylight levels.

Also writes the reference scan (decimated) to scene/reference_scan.npz for the USD builder.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d

NOMINAL_PANEL = (1.2, 0.3)      # common 1200 x 300 mm LED flat panel; detection blobs include glare


def snap_yaw(yaw_deg, tol=6.0):
    nearest = round(yaw_deg / 90.0) * 90.0
    return nearest if abs(yaw_deg - nearest) <= tol else yaw_deg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--elements", required=True)
    ap.add_argument("--lights", required=True)
    ap.add_argument("--objects", required=True)
    ap.add_argument("--scan", required=True, help="room-frame scan mesh, kept as an optional reference layer")
    ap.add_argument("--ceiling", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scan-max-tris", type=int, default=250000)
    ap.add_argument("--force", action="store_true", help="overwrite an existing scene.json (and any hand edits in it)")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists and may contain hand edits; pass --force to regenerate it")
    out.parent.mkdir(parents=True, exist_ok=True)
    root = out.parent.parent                         # digital_twin/
    elements = json.loads(Path(args.elements).read_text())
    detected = json.loads(Path(args.lights).read_text())["lights"]
    objects = json.loads(Path(args.objects).read_text())

    lights = []
    for L in detected:
        size = list(NOMINAL_PANEL) if L["size"][0] > L["size"][1] else list(NOMINAL_PANEL[::-1])
        lights.append({"name": L["name"], "type": "rect", "center": [round(L["center"][0], 3), round(L["center"][1], 3)],
                       "size": size, "yaw_deg": snap_yaw(L["yaw_deg"]), "lumen": 4000.0, "cct": 5000.0, "on": True,
                       "assumed": ["size", "lumen", "cct"], "size_detected": [round(s, 3) for s in L["size"]],
                       "source": "detected from scan (saturated pixels on the ceiling)"})

    openings = []
    for o in elements["openings"]:
        entry = {k: (round(o[k], 4) if isinstance(o[k], float) else o[k])
                 for k in ("type", "wall", "offset", "width", "height", "sill")}
        if o["type"] == "door":
            entry["state"] = "closed" if not o.get("is_open") else "open"
        if o["type"] == "window":
            entry["glass"] = True
        entry["roomplan_confidence"] = o["confidence"]
        openings.append(entry)

    scene = {
        "version": 1,
        "units": "m",
        "up_axis": "Z",
        "frame": "room frame: floor z = 0, walls parallel to X/Y, origin at the floor polygon's bounding-box min corner",
        "room": {
            "polygon": [[round(x, 4) + 0.0, round(y, 4) + 0.0] for x, y in elements["room"]["polygon"]],
            "polygon_note": "counter-clockwise; wall k runs from polygon[k] to polygon[k+1]",
            "height": args.ceiling,
            "height_note": (f"LiDAR fused ceiling (Stray Scanner). RoomPlan reported "
                            f"{elements['room']['wall_height_roomplan']:.3f} m but never looked up - verify with a tape measure."),
            "wall_thickness": 0.12,
            "slab_thickness": 0.20,
            "room_y_bearing_deg": 0.0,
            "room_y_bearing_note": ("assumed: compass bearing (deg clockwise from north) of the room's +Y axis. "
                                    "Rotating it re-orients the window relative to the sun."),
            **{k: elements["room"][k] for k in ("closing_wall", "closing_wall_note") if k in elements["room"]},
        },
        "openings": openings,
        "materials": {
            "wall": {"reflectance": 0.70, "roughness": 0.90, "assumed": True},
            "ceiling": {"reflectance": 0.80, "roughness": 0.90, "assumed": True},
            "floor": {"reflectance": 0.30, "roughness": 0.70, "assumed": True},
            "door": {"color": [0.42, 0.30, 0.20], "roughness": 0.60, "assumed": True},
            "luminaire": {"reflectance": 0.85, "roughness": 0.40, "assumed": True},
            "glass": {"transmittance": 0.8, "assumed": True},
        },
        "lights": lights,
        "lights_note": ("Rect lights emit downward from the panel face. Isaac Sim 5.1 has no photometric light API, "
                        "so the builder converts lumen -> luminance L = lumen / (pi * w * h) [nits]; "
                        "this conversion is uncalibrated until the calibration scene is run."),
        "daylight": {
            "enabled": True,
            "latitude": 37.5665, "longitude": 126.9780, "utc_offset_h": 9,
            "datetime": "2026-10-15T12:00",
            "sun_illuminance_lux": 70000.0, "sky_illuminance_lux": 15000.0,
            "assumed": ["latitude", "longitude", "datetime", "sun_illuminance_lux", "sky_illuminance_lux"],
            "note": "placeholder site/time and clear-sky levels; set from the real site and conditions",
        },
        "objects": [{
            "name": o["name"], "category": o["category"], "source": o["source"],
            "asset": f"objects/{o['name']}/{o['name']}.usd", "mesh": f"objects/{o['name']}/{o['name']}.npz",
            "pos": [round(v, 4) for v in o["pos"]], "yaw_deg": round(o["yaw_deg"], 2),
            "size": o["size"], "mass_kg": o["mass_kg"], "static": o["static"], "dynamic": False,
        } for o in objects],
        "objects_note": ("static: fixed fixture (no rigid body). Otherwise kinematic by default: stays where scanned, "
                         "collides with its exact scan mesh, and is rearranged by editing pos/yaw (or moving it in "
                         "Isaac Sim). dynamic: true makes it fall/be pushed (convex-decomposition collider)."),
        "sensors": {"height": 0.80, "spacing": 0.50, "wall_margin": 0.30,
                    "note": "virtual lux-meter grid at work-plane height (positions only for now)"},
        "reference_scan": {"mesh": "scene/reference_scan.npz", "asset": "usd/reference_scan.usd", "visible": False},
    }
    out.write_text(json.dumps(scene, indent=2))

    mesh = o3d.io.read_triangle_mesh(args.scan)
    if len(mesh.triangles) > args.scan_max_tris:
        mesh = mesh.simplify_quadric_decimation(args.scan_max_tris)
    mesh.remove_unreferenced_vertices()
    np.savez_compressed(root / scene["reference_scan"]["mesh"],
                        vertices=np.asarray(mesh.vertices, np.float32), faces=np.asarray(mesh.triangles, np.int32),
                        colors=np.asarray(mesh.vertex_colors, np.float32))
    print(f"wrote {out}: {len(lights)} lights, {len(openings)} openings, {len(scene['objects'])} objects; "
          f"reference scan {len(mesh.triangles)} triangles")


if __name__ == "__main__":
    main()
