"""Plan where to stick ArUco markers so the webcam can be located in the room (camera-to-room calibration).

    HFE_ROOM=lab .venv-pose/bin/python scripts/plan_markers.py [--size 0.2] [--counts 2 3 2] [--first X Y Z]

Candidates on the room's real surfaces (window wall, side walls, floor; never on a wall that only closes an
unscanned side, nor on glass or the narrow piers between windows, where blinds hang) are kept when the room's webcam (scene.json "webcam") sees all four corners
(field of view, furniture occlusion), the marker faces it within 60 deg and spans at least 20 px at
1280 x 720, and nothing stands in front of it. A marker already in place (--first) becomes id 0; the rest
are picked per surface by farthest-point sampling in the image, so they spread over the view and over
three planes (a well-conditioned pose solve).

Writes rooms/<room>/calib/markers.json (dictionary, size, per marker: id, surface, corners in the room
frame in OpenCV's order, how to mount it), markers.png (plan and webcam view) and print-ready
markers/aruco_<dict>_id<N>.png (A4, 300 dpi, the black square exactly --size wide).
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hfetwin import ROOM, camera, load_scene, occupant, room  # noqa: E402

DICT = "DICT_4X4_50"


def surfaces(scene):
    """(name, wall index or None, origin, direction along the wall, up, normal) of every real surface."""
    P = room.polygon(scene)
    out = []
    for k in range(len(P)):
        if k == scene["room"].get("closing_wall"):
            continue                                          # not there in reality
        a, b = P[k], P[(k + 1) % len(P)]
        u = (b - a) / np.linalg.norm(b - a)
        n = np.array([-u[1], u[0], 0.0])
        has_window = any(o["type"] == "window" and int(o["wall"]) == k for o in scene["openings"])
        out.append((f"wall {k}" + (" (windows)" if has_window else ""), k, np.r_[a, 0.0], np.r_[u, 0.0],
                    np.array([0, 0, 1.0]), n))
    out.append(("floor", None, None, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])))
    return out


def corners(c, up, n, s):
    """OpenCV ArUco corner order (top-left, top-right, bottom-right, bottom-left) seen facing the marker, i.e.
    looking along -n: the viewer's right is up x n (on a wall of the counter-clockwise polygon, against u)."""
    right = np.cross(up, n)
    return np.array([c + s / 2 * (-right + up), c + s / 2 * (right + up), c + s / 2 * (right - up),
                     c + s / 2 * (-right - up)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", type=float, default=0.2, help="marker side (black square) [m]")
    ap.add_argument("--counts", type=int, nargs="+", default=None,
                    help="markers per surface in the order printed (default: 3 per wall with windows / side "
                         "walls that are usable, 2 on the floor)")
    ap.add_argument("--image", type=int, nargs=2, default=(1280, 720), help="webcam image size for the pixel check")
    ap.add_argument("--first", type=float, nargs=3, metavar=("X", "Y", "Z"), default=None,
                    help="centre of a marker already in place [m]: it becomes id 0")
    args = ap.parse_args()

    scene = load_scene()
    F = room.Furniture(scene)
    P, H = room.polygon(scene), float(scene["room"]["height"])
    eye, look = occupant.webcam_pose(scene)
    cam = camera.virtual(eye, look, tuple(args.image))
    s = args.size
    found = []
    for name, k, origin, along, up, n in surfaces(scene):
        if k is None:                                         # floor: a grid away from walls and furniture
            g = np.stack(np.meshgrid(np.arange(0.3, P[:, 0].max() - 0.2, 0.15), np.arange(0.3, P[:, 1].max() - 0.2, 0.15)),
                         -1).reshape(-1, 2)
            cents = [np.r_[p, 0.002] for p in g if room.inside_polygon(p[None], P)[0]
                     and F.footprint_distance(p[None]).min() > 0.3 and F.height_at(p[None])[0] < 0.02]
        else:
            L = room.wall_lengths(scene)[k]
            cents = [origin + d * along + z * up + 0.005 * n for d in np.arange(s / 2 + 0.05, L - s / 2 - 0.05, 0.1)
                     for z in (0.5, 1.5, 1.9)]
            ops = sorted((o for o in scene["openings"] if int(o["wall"]) == k), key=lambda o: o["offset"])
            glass = [(o["offset"] - s / 2, o["offset"] + o["width"] + s / 2, o["sill"] - s / 2, o["sill"] + o["height"] + s / 2)
                     for o in ops]
            glass += [(a["offset"] + a["width"], b["offset"], -1.0, H + 1.0) for a, b in zip(ops, ops[1:])
                      if b["offset"] - a["offset"] - a["width"] < 0.6]    # narrow pier between windows: blinds
            cents = [c for c in cents if not any(a < np.dot(c - origin, along) < b and lo < c[2] < hi
                                                 for a, b, lo, hi in glass)]
            reach = lambda c: 0.6 if c[2] < 1.2 else 0.25          # noqa: E731  low markers need open floor in front
            front = [c for c in cents if max(F.height_at((c + d * n)[None, :2])[0] for d in np.arange(0.05, reach(c), 0.05))
                     < c[2] - s / 2 - 0.05]
            cents = front
        for c in cents:
            C = corners(c, up, n, s)
            ray = c - eye
            inc = float(np.degrees(np.arccos(np.clip(-ray @ n / np.linalg.norm(ray), -1, 1))))
            uv, _ = camera.project(C, cam)
            side = float(np.mean(np.linalg.norm(uv - np.roll(uv, -1, 0), axis=1)))
            if (camera.in_view(C, cam, margin_px=20).all() and not F.blocked(eye, C, skip=0.03).any()
                    and inc <= 60 and side >= 20):
                found.append({"surface": name, "wall": k, "centre": c, "along": along, "up": up, "normal": n,
                              "corners": C, "uv": uv.mean(0), "incidence": inc, "px": side})
    names = list(dict.fromkeys(f["surface"] for f in found))
    counts = args.counts or [2 if "windows" in n else 3 if n.startswith("wall") else 2 for n in names]
    print("[markers] usable spots per surface: " + ", ".join(f"{n} {sum(f['surface'] == n for f in found)}" for n in names))

    chosen = []
    if args.first is not None:                                # the marker already on the wall keeps id 0:
        plane = min(names, key=lambda n: min(abs(np.dot(np.asarray(args.first) - f["centre"], f["normal"]))
                                             for f in found if f["surface"] == n))      # its surface, then the spot
        k = min((i for i, f in enumerate(found) if f["surface"] == plane),
                key=lambda i: np.linalg.norm(found[i]["centre"] - args.first))
        chosen.append(found.pop(k))
        counts = [c - (n == chosen[0]["surface"]) for n, c in zip(names, counts)]
    for name, count in zip(names, counts):                    # farthest-point sampling in the image
        pool = [f for f in found if f["surface"] == name]
        for _ in range(min(count, len(pool))):
            if not chosen:
                k = int(np.argmin([f["incidence"] for f in pool]))
            else:
                k = int(np.argmax([min(np.linalg.norm(f["uv"] - c["uv"]) for c in chosen) - f["incidence"] for f in pool]))
            chosen.append(pool.pop(k))
    for i, m in enumerate(chosen):
        m["id"] = i

    def mount(m):
        c = m["centre"]
        if m["wall"] is None:
            return (f"floor: centre {c[0]:.2f} m from the wall at x = 0 and {P[:, 1].max() - c[1]:.2f} m from the far wall "
                    f"(y = {P[:, 1].max():.2f}); top edge towards +Y")
        a = P[m["wall"]]
        return (f"{m['surface']}: centre {np.dot(c - np.r_[a, 0], m['along']):.2f} m along the wall from the corner at "
                f"({a[0]:.2f}, {a[1]:.2f}), {c[2]:.2f} m above the floor; upright")

    out = ROOM / "calib"
    (out / "markers").mkdir(parents=True, exist_ok=True)
    layout = {"dictionary": DICT, "size_m": s, "webcam": {"position": eye.tolist(), "look_at": look.tolist()},
              "frame": "room frame of scene.json; corners in OpenCV order (top-left, top-right, bottom-right, bottom-left)",
              "markers": [{"id": m["id"], "surface": m["surface"], "centre": np.round(m["centre"], 4).tolist(),
                           "normal": m["normal"].tolist(), "corners": np.round(m["corners"], 4).tolist(),
                           "incidence_deg": round(m["incidence"], 1), "side_px_1280x720": round(m["px"], 1),
                           "mount": mount(m)} for m in chosen]}
    (out / "markers.json").write_text(json.dumps(layout, indent=1))

    aruco = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT))
    dpi = 300
    px = int(round(s / 0.0254 * dpi))
    for m in chosen:                                          # A4 sheets, black square exactly s wide
        page = np.full((int(297 / 25.4 * dpi), int(210 / 25.4 * dpi)), 255, np.uint8)
        y0, x0 = (page.shape[0] - px) // 2 - 150, (page.shape[1] - px) // 2
        page[y0:y0 + px, x0:x0 + px] = cv2.aruco.generateImageMarker(aruco, m["id"], px)
        cv2.putText(page, f"{DICT}  id {m['id']}  ({s * 1000:.0f} mm)", (x0, y0 + px + 120), cv2.FONT_HERSHEY_SIMPLEX,
                    2.2, 0, 4, cv2.LINE_AA)
        cv2.putText(page, mount(m)[:70], (x0, y0 + px + 220), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 0, 3, cv2.LINE_AA)
        cv2.arrowedLine(page, (x0 + px // 2, y0 - 40), (x0 + px // 2, y0 - 200), 0, 6, tipLength=0.3)
        cv2.putText(page, "TOP", (x0 + px // 2 + 30, y0 - 110), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 0, 4, cv2.LINE_AA)
        cv2.imwrite(str(out / "markers" / f"aruco_4x4_50_id{m['id']}.png"), page)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1, 1.6]})
    ext = [F.origin[0], F.origin[0] + F.shape[0] * F.cell, F.origin[1], F.origin[1] + F.shape[1] * F.cell]
    a1.imshow(np.ma.masked_less(F.height.T, 0.03), origin="lower", extent=ext, cmap="Greys", vmin=-0.6, vmax=2.4)
    a1.plot(*np.vstack([P, P[:1]]).T, color="#52514e")
    if scene["room"].get("closing_wall") is not None:
        k = scene["room"]["closing_wall"]
        a1.plot(*np.array([P[k], P[(k + 1) % len(P)]]).T, color="#898781", ls="--", lw=2, label="closing wall (open in reality)")
    for i, o in enumerate(scene["openings"]):
        c = room.opening_corners(scene, i)
        a1.plot([c[0][0], c[1][0]], [c[0][1], c[1][1]], color="#2a78d6", lw=4)
    a1.plot(*eye[:2], "ks")
    for u in (0, args.image[0]):
        ray = cam["R"] @ np.linalg.solve(cam["K"], [u, args.image[1] / 2, 1.0])
        a1.plot(*np.array([eye[:2], eye[:2] + 3.5 * ray[:2] / np.linalg.norm(ray[:2])]).T, color="#898781", lw=0.8, ls=":")
    for m in chosen:
        c = m["centre"]
        a1.plot(*c[:2], "o", ms=12, mfc="#d03b3b", mec="white")
        a1.text(*c[:2], str(m["id"]), color="white", ha="center", va="center", fontsize=8, weight="bold")
    a1.set_aspect("equal")
    a1.set_title("Plan: markers (id), webcam, field of view", fontsize=9, loc="left")
    a1.legend(loc="lower left", fontsize=7, frameon=False)
    a2.set_xlim(0, args.image[0])
    a2.set_ylim(args.image[1], 0)
    a2.set_aspect("equal")
    for p, q in room.room_wireframe(scene):
        t = np.linspace(0, 1, 30)[:, None]
        pts = p + t * (q - p)
        uv, z = camera.project(pts, cam)
        ok = (z > 0.1) & camera.in_view(pts, cam, margin_px=-200)
        a2.plot(*np.where(ok[:, None], uv, np.nan).T, color="#898781", lw=0.8)
    for m in chosen:
        uv, _ = camera.project(m["corners"], cam)
        a2.fill(*uv.T, color="#d03b3b", alpha=0.8)
        a2.text(*uv.mean(0), str(m["id"]), color="white", ha="center", va="center", fontsize=8, weight="bold")
    a2.set_title(f"Webcam view ({args.image[0]} x {args.image[1]}, room wireframe and markers)", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(out / "markers.png", dpi=110)
    for m in layout["markers"]:
        print(f"[markers] id {m['id']}: {m['mount']}  (faces the webcam at {m['incidence_deg']:.0f} deg, "
              f"{m['side_px_1280x720']:.0f} px at 1280 x 720)")
    print(f"[markers] wrote {out / 'markers.json'}, markers.png and {len(chosen)} printable sheets in {out / 'markers'}")


if __name__ == "__main__":
    main()
