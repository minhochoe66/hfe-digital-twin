"""Calibrate the webcam against the twin: lens intrinsics (checkerboard) and its pose in the room frame.

Usage (.venv-pose):
    .venv-pose/bin/python scripts/calibrate_camera.py intrinsics --board 9x6 --square 0.025
    .venv-pose/bin/python scripts/calibrate_camera.py room
    .venv-pose/bin/python scripts/calibrate_camera.py aruco --device 0

intrinsics  Optional but recommended. Hold a checkerboard (printed, or shown full screen on a tablet)
            in front of the camera; SPACE captures a view (15+ at different distances and tilts,
            covering the image corners too), c calibrates and writes calib/intrinsics.json.
            --board counts inner corners (a board of 10 x 7 squares has 9 x 6), --square is in metres.
room        Mount the webcam where it will stay. SPACE freezes the live image. Then click the point
            named at the top (floor / ceiling corners, window and door corners; their coordinates
            come from scene/scene.json, the map on the right shows where it is). n skips a point that
            is not visible, b goes back, Enter solves (6+ points; 8+ spread over the image is better).
            The room wireframe is then drawn over the live image: if it sits on the real edges,
            s saves calib/camera.json; e goes back to clicking. Without calib/intrinsics.json the
            focal length (and with 10+ points the lens distortion) is estimated from the clicks too.
aruco       No clicking: the ArUco markers of calib/markers.json (scripts/plan_markers.py) are found in
            --frames frames at --capture size, and a bundle adjustment solves the pose and the lens together
            with where each marker really sits in its plane. Straight room-axis lines in the image (wall
            corners, window frames, panel seams) fix the lens; room edges in calib/room_edges.json (image
            points on real floor / ceiling lines and wall corners, picked once for this webcam position) tie
            the solve to the scanned room and fix the printed marker size. Writes calib/camera.json (at
            --size), the refined marker corners into markers.json and the overlay calib/aruco_check.jpg.

Runs again any time the webcam is moved; the live view shows the saved wireframe so a bumped camera
is easy to spot.
"""

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hfetwin import CAMERA, ROOM, camera, load_scene, room, webcam  # noqa: E402

GREEN, RED, YELLOW, WHITE = (90, 220, 90), (60, 60, 240), (60, 220, 255), (255, 255, 255)


# ---------------------------------------------------------------- intrinsics

def intrinsics(args, size):
    cols, rows = map(int, args.board.lower().split("x"))
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * args.square
    grab = webcam.LatestFrame(webcam.open_webcam(args.device, size))
    win = "calibrate_camera: intrinsics"
    views, result, n = [], None, 0
    try:
        while True:
            n, _, frame = grab.next(n)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(gray, (cols, rows), cv2.CALIB_CB_ADAPTIVE_THRESH
                                                       | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK)
            view = frame.copy()
            for v in views:                                            # coverage so far
                for c in v.reshape(-1, 2):
                    cv2.circle(view, tuple(np.round(c).astype(int)), 2, GREEN, -1)
            if found:
                cv2.drawChessboardCorners(view, (cols, rows), corners, found)
            lines = [f"board {cols}x{rows} inner corners, square {args.square * 1000:.0f} mm   views: {len(views)}",
                     "SPACE capture (board found)   c calibrate (10+ views)   q quit"]
            if result:
                lines.append((result, YELLOW))
            webcam.put_lines(view, lines)
            cv2.imshow(win, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" ") and found:
                corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                           (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
                views.append(corners)
            if key == ord("c") and len(views) >= 10:
                rms, K, dist, _, _ = cv2.calibrateCamera([objp] * len(views), views, size, None, None)
                out = ROOM / "calib" / "intrinsics.json"
                out.parent.mkdir(exist_ok=True)
                out.write_text(json.dumps({"image_size": list(size), "K": K.tolist(), "dist": dist.ravel()[:5].tolist(),
                                           "rms_px": rms, "views": len(views), "board": args.board,
                                           "square_m": args.square, "created": dt.datetime.now().isoformat()}, indent=1))
                result = f"rms {rms:.2f} px, fx {K[0, 0]:.0f}, k1 {dist.ravel()[0]:+.3f} -> wrote {out}"
                print(f"[calibrate] {result}")
    finally:
        grab.stop()
        cv2.destroyAllWindows()


# ---------------------------------------------------------------- room pose

def minimap(scene, highlight=None, done=(), size=250):
    """Top-down sketch of the room (+X right, +Y up) with the point to click highlighted."""
    img = np.full((size + 40, size, 3), 30, np.uint8)
    P = np.array(scene["room"]["polygon"], float)
    lo, hi = P.min(0), P.max(0)
    s = (size - 50) / max(hi - lo)

    def px(xy):
        return int(25 + (xy[0] - lo[0]) * s), int(size - 25 - (xy[1] - lo[1]) * s)

    n = len(P)
    for k in range(n):
        a, b = P[k], P[(k + 1) % n]
        cv2.line(img, px(a), px(b), (200, 200, 200), 2)
        m = px((a + b) / 2 + 0.25 * np.array([-(b - a)[1], (b - a)[0]]) / np.linalg.norm(b - a))
        cv2.putText(img, f"W{k}", (m[0] - 10, m[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1)
    for o in scene["openings"]:
        k = int(o["wall"]) % n
        a, b = P[k], P[(k + 1) % n]
        u = (b - a) / np.linalg.norm(b - a)
        color = (255, 160, 60) if o["type"] == "window" else (40, 90, 170)
        cv2.line(img, px(a + u * o["offset"]), px(a + u * (o["offset"] + o["width"])), color, 4)
    for xyz in done:
        cv2.circle(img, px(xyz), 4, GREEN, -1)
    if highlight is not None:
        cv2.circle(img, px(highlight["xyz"]), 7, RED, 2)
        z = highlight["xyz"][2]
        label = {"floor": "on the floor", "ceiling": "at the ceiling"}.get(highlight["kind"], f"z = {z:.2f} m")
        cv2.putText(img, label, (8, size + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
    cv2.putText(img, "top view, window blue, door brown", (8, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1)
    return img


def magnifier(frame, xy, half=24, zoom=5):
    pad = cv2.copyMakeBorder(frame, half, half, half, half, cv2.BORDER_CONSTANT)
    x, y = int(xy[0]), int(xy[1])
    crop = pad[y:y + 2 * half + 1, x:x + 2 * half + 1]
    big = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    c = big.shape[0] // 2
    cv2.line(big, (c, 0), (c, big.shape[0]), RED, 1)
    cv2.line(big, (0, c), (big.shape[1], c), RED, 1)
    return big


def paste(dst, src, corner):
    h, w = src.shape[:2]
    H, W = dst.shape[:2]
    x = 10 if "left" in corner else W - w - 10
    y = 10 if "top" in corner else H - h - 10
    dst[y:y + h, x:x + w] = src


def room_clicks(args, size):
    scene = load_scene()
    lms = room.room_landmarks(scene)
    segs = room.room_wireframe(scene)
    K = dist = None
    intr_path = ROOM / "calib" / "intrinsics.json"
    if intr_path.exists():
        d = json.loads(intr_path.read_text())
        if tuple(d["image_size"]) == tuple(size):
            K, dist = np.array(d["K"]), np.array(d["dist"])
            print(f"[calibrate] using {intr_path} (rms {d['rms_px']:.2f} px)")
        else:
            print(f"[calibrate] ignoring {intr_path}: calibrated at {d['image_size']}, not {size}")
    out_path = CAMERA
    saved = camera.load(out_path) if out_path.exists() else None
    if saved and tuple(saved["size"]) != tuple(size):
        saved = None

    grab = webcam.LatestFrame(webcam.open_webcam(args.device, size))
    win = "calibrate_camera: room"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    mouse = {"xy": (size[0] // 2, size[1] // 2), "click": None}

    def on_mouse(event, x, y, flags, param):
        mouse["xy"] = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            mouse["click"] = (x, y)

    cv2.setMouseCallback(win, on_mouse)
    mode, frozen, clicks, current, cam, err, n = "live", None, {}, 0, None, None, 0
    try:
        while True:
            if mode in ("live", "result"):
                n, _, frame = grab.next(n)
                view = frame.copy()
            else:
                view = frozen.copy()

            if mode == "live":
                if saved:
                    webcam.draw_room(view, saved, segs)
                webcam.put_lines(view, ["SPACE freeze the image and start clicking   q quit",
                                     ("yellow lines: saved calib/camera.json" if saved else "no calib/camera.json yet",
                                      YELLOW)])
            elif mode == "click":
                if mouse["click"] is not None and current < len(lms):
                    clicks[current] = mouse["click"]
                    current += 1
                mouse["click"] = None
                for i, uv in clicks.items():
                    cv2.drawMarker(view, uv, GREEN, cv2.MARKER_CROSS, 14, 2)
                    cv2.putText(view, str(i), (uv[0] + 6, uv[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREEN, 1)
                target = lms[current] if current < len(lms) else None
                head = (f"click [{current}] {target['name']}" if target else "all points visited: Enter solves")
                webcam.put_lines(view, [(head, YELLOW),
                                     f"{len(clicks)} clicked   n skip (not visible)   b back   Enter solve (6+)   q quit"],
                              scale=0.6)
                right, bottom = mouse["xy"][0] > size[0] / 2, mouse["xy"][1] > size[1] / 2   # keep insets off the cursor
                paste(view, minimap(scene, target, [lms[i]["xyz"] for i in clicks]),
                      "bottom-left" if right and not bottom else "top-right")
                paste(view, magnifier(frozen, mouse["xy"]), "bottom-left" if right and bottom else "bottom-right")
            else:                                                       # result
                webcam.draw_room(view, cam, segs)
                idx = sorted(clicks)
                proj = camera.project([lms[i]["xyz"] for i in idx], cam)[0]
                bad = err > max(3.0 * np.median(err), 4.0)
                for j, i in enumerate(idx):
                    color = RED if bad[j] else GREEN
                    cv2.drawMarker(view, clicks[i], color, cv2.MARKER_CROSS, 14, 2)
                    cv2.line(view, clicks[i], tuple(np.round(proj[j]).astype(int)), color, 1)
                    cv2.putText(view, f"{i}", (clicks[i][0] + 6, clicks[i][1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
                C = cam["C"]
                lines = [(f"rms {cam['rms_px']:.1f} px   camera at x {C[0]:.2f}  y {C[1]:.2f}  z {C[2]:.2f} m   "
                          f"f {cam['K'][0, 0]:.0f} px" + ("" if K is not None else " (estimated)"), YELLOW),
                         "yellow wireframe should sit on the real room edges (live image)",
                         "s save calib/camera.json   e edit clicks   q quit without saving"]
                lines += [(f"[{i}] {lms[i]['name']}: {err[j]:.1f} px - click again?", RED) for j, i in enumerate(idx) if bad[j]]
                webcam.put_lines(view, lines, scale=0.6)

            cv2.imshow(win, view)
            key = cv2.waitKey(15) & 0xFF
            if key in (ord("q"), 27):
                break
            if mode == "live" and key == ord(" "):
                frozen, mode = frame.copy(), "click"
            elif mode == "click":
                if key == ord("n"):
                    current = min(current + 1, len(lms))
                elif key == ord("b") and current > 0:
                    current -= 1
                    clicks.pop(current, None)
                elif key in (13, 10) and len(clicks) >= 6:
                    idx = sorted(clicks)
                    cam, err = webcam.solve_room_camera([lms[i]["xyz"] for i in idx], [clicks[i] for i in idx], size, K, dist)
                    mode = "result"
            elif mode == "result":
                if key == ord("e"):
                    mode, current = "click", 0
                elif key == ord("s"):
                    checks = {"camera in the room": in_room(cam["C"], scene), "rms < 3 px": cam["rms_px"] < 3.0,
                              "focal plausible": 0.4 * size[0] < cam["K"][0, 0] < 1.5 * size[0]}
                    if not all(checks.values()):                        # the aruco mode's checks
                        print(f"[calibrate] not saved: {checks}; e edits the clicks")
                        continue
                    idx = sorted(clicks)
                    camera.save(out_path, cam, rms_px=cam["rms_px"], intrinsics="checkerboard" if K is not None
                                   else "estimated from clicks", created=dt.datetime.now().isoformat(),
                                   points=[{"name": lms[i]["name"], "xyz": lms[i]["xyz"], "uv": list(clicks[i]),
                                            "error_px": round(float(err[j]), 2)} for j, i in enumerate(idx)])
                    print(f"[calibrate] wrote {out_path}: rms {cam['rms_px']:.2f} px, "
                          f"camera at {np.round(cam['C'], 3).tolist()}")
                    break
    finally:
        grab.stop()
        cv2.destroyAllWindows()


def room_edges(observed, size):
    """[(a, b, uv)] from calib/room_edges.json when its points belong to this webcam position (the markers must
    still be where they were seen when the points were picked)."""
    path = ROOM / "calib" / "room_edges.json"
    if not path.exists():
        return []
    d = json.loads(path.read_text())
    moved = [np.linalg.norm(observed[int(i)].mean(0) - np.asarray(c)) for i, c in d["marker_centres_px"].items()
             if int(i) in observed]
    if tuple(d["image_size"]) != tuple(size) or not moved or max(moved) > 5.0:
        print(f"[calibrate] ignoring {path.name}: picked at {d['image_size']} for another webcam position")
        return []
    return [(e["a"], e["b"], e["uv"]) for e in d["edges"]]


def in_room(C, scene, behind=1.5):
    """Inside the room, or up to behind [m] beyond the closing wall (which is not there in reality)."""
    P = room.polygon(scene)
    if room.inside_polygon(C[None, :2], P)[0]:
        return 0.3 < C[2] < scene["room"]["height"]
    k = scene["room"].get("closing_wall")
    if k is None:
        return False
    a, b = P[k], P[(k + 1) % len(P)]
    L = np.linalg.norm(b - a)
    u = (b - a) / L
    along, inward = (C[:2] - a) @ u, (C[:2] - a) @ np.array([-u[1], u[0]])
    return 0 <= along <= L and -behind < inward <= 0 and 0.3 < C[2] < scene["room"]["height"]


def on_room_shell(scene):
    """Line filter for webcam.solve_markers: segments whose middle is seen on the room's own walls, floor or
    ceiling with no furniture in front (the scanned height map); furniture need not be square to the room."""
    P, H = room.polygon(scene), float(scene["room"]["height"])
    lo, hi, F = np.r_[P.min(0), 0.0], np.r_[P.max(0), H], room.Furniture(scene)

    def keep(cam, segs):
        d = webcam.rays(cam, (segs[:, :2] + segs[:, 2:]) / 2)
        d = np.where(np.abs(d) < 1e-9, 1e-9, d)
        t = np.maximum((lo - cam["C"]) / d, (hi - cam["C"]) / d).min(1)      # where the ray leaves the room box
        return ~F.blocked(cam["C"], cam["C"] + t[:, None] * d, skip=0.05)
    return keep


def aruco(args, size):
    """Webcam pose from the ArUco markers of calib/markers.json, room-axis lines and room edges, no clicking."""
    layout = json.loads((ROOM / "calib" / "markers.json").read_text())
    out_size, size = size, tuple(map(int, args.capture.lower().split("x")))      # solve at the detection size
    if args.image:
        frames = [cv2.resize(cv2.imread(args.image), size)]
    else:
        grab = webcam.LatestFrame(webcam.open_webcam(args.device, size))
        n, frames = 0, []
        try:
            for _ in range(args.frames):
                n, _, f = grab.next(n)
                frames.append(f.copy())
        finally:
            grab.stop()
    observed = webcam.detect_markers(frames, layout["dictionary"])
    still = np.mean(frames[-10:], axis=0).astype(np.uint8)              # averaged: less noise for the lines
    if not args.image:                                                  # kept: --image re-runs it without the setup
        cv2.imwrite(str(ROOM / "calib" / "aruco_frame.png"), still)
    missing = sorted({m["id"] for m in layout["markers"]} - set(observed))
    print(f"[calibrate] markers seen: {sorted(observed)}" + (f", not seen: {missing}" if missing else ""))
    if len(observed) < 3:
        raise SystemExit("need at least 3 markers on at least two planes")
    K = dist = None
    intr_path = ROOM / "calib" / "intrinsics.json"
    if intr_path.exists():
        d = json.loads(intr_path.read_text())
        K, dist = camera.scale_K(d["K"], d["image_size"], size), np.array(d["dist"])
    edges = room_edges(observed, size)
    scene = load_scene()
    try:
        cam, rms, corners3, rep = webcam.solve_markers(layout, observed, size, K, dist, refine=not args.fixed_markers,
                                                        edges=edges, lines=webcam.detect_lines(still),
                                                        line_filter=on_room_shell(scene))
    except RuntimeError as exc:
        raise SystemExit(f"[calibrate] {exc}")
    inside = in_room(cam["C"], scene)
    f_ok = 0.4 * size[0] < cam["K"][0, 0] < 1.5 * size[0]
    for m in layout["markers"]:
        if m["id"] in observed:
            shift = corners3[m["id"]].mean(0) - np.mean(m["corners"], axis=0)
            print(f"[calibrate]   id {m['id']}: reprojection {rms[m['id']]:.2f} px, centre "
                  f"{np.round(corners3[m['id']].mean(0), 3).tolist()} ({100 * np.linalg.norm(shift):.1f} cm from the plan, "
                  f"turned {rep['rotation_deg'][m['id']]:+.1f} deg)")
    if rep["print_scale"] is not None:
        print(f"[calibrate] printed marker side {1000 * layout['size_m'] * rep['print_scale']:.0f} mm "
              f"({100 * rep['print_scale']:.1f} % of {1000 * layout['size_m']:.0f} mm; measure it and set size_m, "
              f"size_measured in markers.json)")
    print(f"[calibrate] room edges: {len(edges)}" + (f", rms {rep['edges_rms_px']:.2f} px" if edges else
                                                    " (no calib/room_edges.json for this webcam position)")
          + f"; room-axis lines: {rep['lines']}" + (f", median {rep['lines_median_px']:.2f} px" if rep["lines"] else ""))
    fwd = cam["R"][:, 2]
    print(f"[calibrate] camera at {np.round(cam['C'], 3).tolist()} m, looking {np.degrees(np.arcsin(-fwd[2])):.1f} deg down, "
          f"f {cam['K'][0, 0]:.0f} px (hfov {2 * np.degrees(np.arctan(size[0] / 2 / cam['K'][0, 0])):.1f} deg), "
          f"principal point ({cam['K'][0, 2]:.0f}, {cam['K'][1, 2]:.0f}), k1 {cam['dist'][0]:+.3f}, rms {cam['rms_px']:.2f} px")
    view = still.copy()
    webcam.draw_room(view, cam, room.room_wireframe(scene), color=(0, 220, 255))
    for a, b, uv in edges:
        for p in uv:
            cv2.circle(view, tuple(np.int32(np.round(p))), 4, (255, 0, 255), 1)
    for i, c in observed.items():
        cv2.polylines(view, [np.int32(c)], True, (0, 255, 0), 2)
        if i in corners3:
            cv2.polylines(view, [np.int32(camera.project(corners3[i], cam)[0])], True, (0, 0, 255), 1)
            cv2.putText(view, str(i), tuple(np.int32(c.mean(0)) + [-8, 8]), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.imwrite(str(ROOM / "calib" / "aruco_check.jpg"), view)
    if not (inside and f_ok and cam["rms_px"] < 3.0):
        raise SystemExit(f"[calibrate] not saved: camera in the room {inside}, focal plausible {f_ok}, rms "
                         f"{cam['rms_px']:.2f} px (< 3 needed); see {ROOM / 'calib' / 'aruco_check.jpg'}")
    cam = {**cam, "K": camera.scale_K(cam["K"], size, out_size), "size": out_size}   # the size pose_stream.py runs at
    camera.save(CAMERA, cam, rms_px=cam["rms_px"], created=dt.datetime.now().isoformat(),
                intrinsics="checkerboard" if K is not None else "estimated (markers, room-axis lines, room edges)",
                markers={str(i): round(v, 2) for i, v in rms.items()}, room_edges=len(edges), room_axis_lines=rep["lines"],
                solved_at=list(size))
    if not args.fixed_markers:
        for m in layout["markers"]:
            if m["id"] in corners3:
                m["corners_measured"] = np.round(corners3[m["id"]], 4).tolist()
        layout["corners_measured_note"] = ("re-estimated by calibrate_camera.py aruco (offset and rotation within each "
                                           "marker's plane" + (", printed size" if rep["print_scale"] else "") + ")")
        if rep["print_scale"] is not None:
            layout["print_scale_estimate"] = rep["print_scale"]
        (ROOM / "calib" / "markers.json").write_text(json.dumps(layout, indent=1))
    print(f"[calibrate] wrote {CAMERA} (overlay: {ROOM / 'calib' / 'aruco_check.jpg'})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["intrinsics", "room", "aruco"])
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--size", default="1280x720", help="capture size; must match pose_stream.py")
    ap.add_argument("--board", default="9x6", help="checkerboard inner corners, cols x rows")
    ap.add_argument("--square", type=float, default=0.025, help="checkerboard square size [m]")
    ap.add_argument("--frames", type=int, default=30, help="aruco: frames averaged")
    ap.add_argument("--capture", default="1920x1080", help="aruco: detection size (same field of view as --size)")
    ap.add_argument("--image", help="aruco: use this image instead of the webcam (resized to --capture)")
    ap.add_argument("--fixed-markers", action="store_true",
                    help="aruco: take the marker corners as they are (corners_measured from an earlier run when "
                         "present), e.g. after the webcam moved (default: refine each marker within its plane)")
    args = ap.parse_args()
    size = tuple(map(int, args.size.lower().split("x")))
    {"intrinsics": intrinsics, "room": room_clicks, "aruco": aruco}[args.mode](args, size)


if __name__ == "__main__":
    main()
