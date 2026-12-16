"""Figures of the webcam calibration for a report: what the solve used and how well it fits.

    .venv-pose/bin/python scripts/calibration_figure.py [--twin <render of the empty twin from the webcam>.jpg]

From calib/aruco_frame.png (kept by calibrate_camera.py aruco) and calib/camera.json, writes
rooms/<room>/results/calibration/:
    calibration_steps.png   markers (detected, and where the solve puts them), room-axis lines by axis (furniture
                            and ambiguous lines left out), picked room edges with the projected room wireframe,
                            and the fit (reprojection, edge and line residuals, camera, lens, printed size)
    real_vs_twin.png        with --twin: the webcam frame undistorted to the twin camera's pinhole model, the
                            twin's render, a checkerboard mosaic of the two and the twin's edges on the real frame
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from hfetwin import CAMERA, ROOM, camera, load_scene, room, webcam  # noqa: E402
from hfetwin.report import INK, INK2, SURFACE  # noqa: E402
from calibrate_camera import on_room_shell, room_edges  # noqa: E402

AXIS_BGR = [(52, 72, 227), (0, 131, 0), (214, 120, 42)]               # room x, y, z (red, green, blue in RGB)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--twin", help="render of the empty twin from /World/Cameras/Webcam")
    args = ap.parse_args()
    out = ROOM / "results" / "calibration"
    out.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(ROOM / "calib" / "aruco_frame.png"))
    size = (img.shape[1], img.shape[0])
    layout = json.loads((ROOM / "calib" / "markers.json").read_text())
    saved = json.loads(CAMERA.read_text())
    cam = camera.load(CAMERA)
    cam = {**cam, "K": camera.scale_K(cam["K"], cam["size"], size), "size": size}
    scene = load_scene()
    observed = webcam.detect_markers([img], layout["dictionary"])
    edges = room_edges(observed, size)

    # 1. markers: detected (green) and where the solve puts them (red)
    a = img.copy()
    for m in layout["markers"]:
        i = m["id"]
        if i in observed:
            cv2.polylines(a, [np.int32(observed[i])], True, (0, 220, 0), 3)
            q = camera.project(np.array(m.get("corners_measured", m["corners"])), cam)[0]
            cv2.polylines(a, [np.int32(q)], True, (40, 40, 230), 2)
            c = observed[i].mean(0)
            cv2.putText(a, str(i), tuple(np.int32(c + [-14, -40])), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (20, 20, 20), 8, cv2.LINE_AA)
            cv2.putText(a, str(i), tuple(np.int32(c + [-14, -40])), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3, cv2.LINE_AA)

    # 2. room-axis lines used by the solve
    b = img.copy()
    L = webcam.detect_lines(img)
    mid = (L[:, :2] + L[:, 2:]) / 2
    for c in observed.values():
        keep = np.linalg.norm(mid - c.mean(0), axis=1) > 1.6 * np.linalg.norm(c - c.mean(0), axis=1).max()
        L, mid = L[keep], mid[keep]
    axis = webcam._line_axis(cam, L, 1.5)
    shell = on_room_shell(scene)(cam, L)
    for s_, k, ok in zip(L, axis, shell):
        colour = AXIS_BGR[k] if k >= 0 and ok else (160, 160, 160)
        cv2.line(b, tuple(np.int32(s_[:2])), tuple(np.int32(s_[2:])), colour, 4 if k >= 0 and ok else 2, cv2.LINE_AA)
    used = (axis >= 0) & shell

    # 3. room edges picked in the image and the room wireframe through the solved camera
    c3 = img.copy()
    webcam.draw_room(c3, cam, room.room_wireframe(scene), color=(0, 215, 255))
    for _, _, uv in edges:
        for p in uv:
            cv2.circle(c3, tuple(np.int32(p)), 7, (255, 0, 255), 2, cv2.LINE_AA)
    lres = np.abs(webcam._line_residuals(cam, L[used], axis[used])) if used.any() else np.zeros(0)
    eres = webcam._edge_residuals(cam, edges) if edges else np.zeros(0)
    rms = {i: float(np.sqrt(np.mean(np.sum((camera.project(np.array(m.get("corners_measured", m["corners"])), cam)[0]
                                            - observed[m["id"]]) ** 2, 1))))
           for m in layout["markers"] for i in [m["id"]] if i in observed}

    fwd = cam["R"][:, 2]
    text = [f"camera  ({cam['C'][0]:.2f}, {cam['C'][1]:.2f}, {cam['C'][2]:.2f}) m in the room frame, "
            f"{np.degrees(np.arcsin(-fwd[2])):.1f} deg down",
            f"lens    f {cam['K'][0, 0]:.0f} px (hfov {2 * np.degrees(np.arctan(size[0] / 2 / cam['K'][0, 0])):.1f} deg), "
            f"principal point ({cam['K'][0, 2]:.0f}, {cam['K'][1, 2]:.0f}), k1 {cam['dist'][0]:+.3f}  ({size[0]} x {size[1]})",
            f"markers {len(rms)} x 4 corners, reprojection rms {np.sqrt(np.mean(np.square(list(rms.values())))):.2f} px "
            f"(per marker {min(rms.values()):.2f}-{max(rms.values()):.2f} px)",
            f"edges   {sum(len(e[2]) for e in edges)} points on {len(edges)} room edges, rms {np.sqrt(np.mean(eres ** 2)):.2f} px",
            f"lines   {int(used.sum())} room-axis segments, median residual {np.median(lres):.2f} px",
            f"size    printed marker side: solve 190 mm, ruler 190 mm ({1000 * layout['size_m']:.0f} mm set as measured)"]
    fig = plt.figure(figsize=(16, 10.4), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 2, left=0.01, right=0.99, top=0.95, bottom=0.01, wspace=0.02, hspace=0.08)
    for g, im, title in ((gs[0, 0], a, "1  ArUco markers: detected (green) and placed by the solve (red)"),
                         (gs[0, 1], b, "2  room-axis lines along x (red), y (green), z (blue); grey: furniture / ambiguous"),
                         (gs[1, 0], c3, "3  picked room edges (magenta) and the room wireframe through the solved camera")):
        ax = fig.add_subplot(g)
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_axis_off()
        ax.set_title(title, fontsize=10.5, color=INK, loc="left")
    ax = fig.add_subplot(gs[1, 1])
    ax.set_axis_off()
    ax.set_title("4  joint fit: pose, lens, marker placement and print scale", fontsize=10.5, color=INK, loc="left")
    ax.text(0.02, 0.92, "\n\n".join(text), va="top", ha="left", family="monospace", fontsize=10, color=INK2,
            transform=ax.transAxes)
    fig.savefig(out / "calibration_steps.png", dpi=120, facecolor=SURFACE)
    plt.close(fig)
    print(f"[calibration] wrote {out / 'calibration_steps.png'}; " + " | ".join(text[2:5]))

    if args.twin:
        twin = cv2.imread(args.twin)
        tw, th = twin.shape[1], twin.shape[0]
        Kc = camera.scale_K(saved["K"], saved["image_size"], (tw, th))
        f = Kc[0, 0]
        Kt = np.array([[f, 0, tw / 2], [0, f * Kc[0, 0] / Kc[1, 1], th / 2], [0, 0, 1.0]])   # the twin camera: centred
        real = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        und = cv2.undistort(real, Kc, np.array(saved["dist"]), None, Kt)
        yy, xx = np.mgrid[0:th, 0:tw]
        tile = 96
        mosaic = np.where((((xx // tile) + (yy // tile)) % 2 == 0)[..., None], und, twin)
        edges = cv2.dilate(cv2.Canny(cv2.cvtColor(twin, cv2.COLOR_BGR2GRAY), 40, 120), np.ones((2, 2), np.uint8))
        overlay = und.copy()
        overlay[edges > 0] = (0, 220, 255)
        fig, axes = plt.subplots(2, 2, figsize=(16, 9.4), facecolor=SURFACE)
        for ax, im, title in zip(axes.ravel(), (und, twin, mosaic, overlay),
                                 ("real webcam, undistorted to the twin camera", "digital twin through the same camera",
                                  "checkerboard of the two: edges continue across the tiles",
                                  "the twin's edges (yellow) on the real frame")):
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            ax.set_axis_off()
            ax.set_title(title, fontsize=11, color=INK, loc="left")
        fig.tight_layout()
        fig.savefig(out / "real_vs_twin.png", dpi=120, facecolor=SURFACE)
        plt.close(fig)
        cv2.imwrite(str(out / "real_vs_twin_mosaic.jpg"), mosaic)
        print(f"[calibration] wrote {out / 'real_vs_twin.png'}")


if __name__ == "__main__":
    main()
