"""System overview diagram (for a report or slides): scan -> twin, webcam -> posture analysis, lighting what-if.

    .venv-pose/bin/python scripts/overview_figure.py         # -> rooms/<room>/results/overview.png
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hfetwin import ROOM  # noqa: E402
from hfetwin.report import INK, INK2, MUTED, SURFACE  # noqa: E402

ROW = {"twin": "#2a78d6", "webcam": "#eb6834", "light": "#1baf7a"}          # categorical slots 1-3


def box(ax, x, y, w, h, title, body, colour, bar=0.028):
    """A card: coloured title bar (rounded top only) over a white body."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.008", fc="white", ec=colour, lw=1.6))
    ax.add_patch(FancyBboxPatch((x, y + h - bar), w, bar, boxstyle="round,pad=0,rounding_size=0.008", fc=colour,
                                ec=colour, lw=1.6))
    ax.add_patch(Rectangle((x, y + h - bar), w, bar / 2, fc=colour, ec=colour, lw=1.6))
    ax.text(x + 0.01, y + h - bar / 2, title, color="white", fontsize=9.5, weight="bold", va="center")
    ax.text(x + 0.01, y + h - bar - 0.012, body, color=INK2, fontsize=8.3, va="top", linespacing=1.5)
    return (x, y, w, h)


def arrow(ax, a, b, colour=MUTED, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, lw=1.4, color=colour,
                                 connectionstyle=f"arc3,rad={rad}"))


def main():
    fig = plt.figure(figsize=(16, 8.6), facecolor=SURFACE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.54)
    ax.set_axis_off()
    ax.text(0.015, 0.522, "Indoor digital twin for human factors: lighting what-if and webcam posture analysis",
            fontsize=14, color=INK, va="center")
    ax.text(0.015, 0.497, "one room, a phone scan, one webcam and a laptop (Isaac Sim 5.1, RTX 5070)", fontsize=9.5,
            color=MUTED, va="center")
    w, h = 0.172, 0.105
    # row 1: the twin
    y1 = 0.355
    a1 = box(ax, 0.015, y1, w, h, "1  Phone scan", "RoomPlan: walls, windows, objects\nStray Scanner: LiDAR + RGB video", ROW["twin"])
    a2 = box(ax, 0.215, y1, w, h, "2  Reconstruction", "TSDF fusion, scan alignment\npartial scan closed to a box\nper-object meshes, luminaires", ROW["twin"])
    a3 = box(ax, 0.415, y1, w + 0.02, h, "3  Digital twin (USD)", "walls, glazing (tau 0.8), luminaires\nfurniture with colliders\nscene.json: one editable definition", ROW["twin"])
    # row 2: webcam
    y2 = 0.19
    b1 = box(ax, 0.015, y2, w, h, "4  Webcam + ArUco", "Logitech BRIO, 1920 x 1080\n7 markers (190 mm) on 2 walls\nand the floor", ROW["webcam"])
    b2 = box(ax, 0.215, y2, w, h, "5  Calibration", "markers + room-axis lines +\nroom edges, one bundle adjustment\nrms 1.15 px, printed size 190 mm", ROW["webcam"])
    b3 = box(ax, 0.415, y2, w + 0.02, h, "6  Pose in the room", "MediaPipe 33 landmarks, 26 fps\nlifted into the room frame\nneutral-stance bias calibration", ROW["webcam"])
    b4 = box(ax, 0.635, y2, w, h, "7  Ergonomics", "REBA per frame, 5 body regions\noverload events (>= 1 s), where:\nnearest furniture / window", ROW["webcam"])
    b5 = box(ax, 0.835, y2, 0.15, h, "8  Replay in the twin", "colour-coded skeleton\nre-analysis after moving\nfurniture (what-if)", ROW["webcam"])
    # row 3: lighting
    y3 = 0.025
    c1 = box(ax, 0.415, y3, w + 0.02, h, "9  Lighting what-if", "window size / position, luminaire\ncount / CCT, date and time,\nday vs night", ROW["light"])
    c2 = box(ax, 0.635, y3, w, h, "10  Path-traced photometry", "calibrated render units (cd/m2)\nwork-plane illuminance grid\ntask illuminance, eye luminance", ROW["light"])
    c3 = box(ax, 0.835, y3, 0.15, h, "11  Person x light", "illuminance where the person\nactually worked (webcam)\nvs EN 12464-1 (500 lx)", ROW["light"])
    v = box(ax, 0.015, y3, w + 0.2, h, "Virtual occupant (validation)", "scripted person + simulated webcam at the calibrated pose:\nfield of view, furniture occlusion, depth noise, same filter\n-> ground truth for angles, REBA and overload events", MUTED)
    mid = lambda r, side: (r[0] + (r[2] if side == "r" else 0), r[1] + r[3] / 2)  # noqa: E731
    for a, b in ((a1, a2), (a2, a3), (b1, b2), (b2, b3), (b3, b4), (b4, b5), (c1, c2), (c2, c3)):
        arrow(ax, mid(a, "r"), mid(b, "l"))
    arrow(ax, (a3[0] + a3[2] / 2, a3[1]), (b3[0] + b3[2] / 2, b3[1] + b3[3] + 0.002), ROW["twin"])        # twin -> pose frame
    arrow(ax, (a3[0] + a3[2], a3[1] + 0.02), (b4[0] + b4[2] / 2, b4[1] + b4[3] + 0.002), ROW["twin"], rad=-0.2)
    arrow(ax, (a3[0] + a3[2], a3[1] + 0.06), (b5[0] + b5[2] / 2, b5[1] + b5[3] + 0.002), ROW["twin"], rad=-0.25)
    arrow(ax, (b4[0] + b4[2] / 2, b4[1]), (c3[0] + 0.03, c3[1] + c3[3] + 0.002), ROW["webcam"], rad=0.25)      # work position
    arrow(ax, (v[0] + v[2], v[1] + v[3] * 0.75), (b3[0], b3[1] + 0.02), MUTED, rad=0.15)
    ax.text(0.528, 0.338, "room frame", fontsize=7.5, color=ROW["twin"], ha="left", va="center")
    ax.text(0.655, 0.318, "furniture, chairs", fontsize=7.5, color=ROW["twin"], ha="left", va="center")
    ax.text(0.822, 0.155, "work position", fontsize=7.5, color=ROW["webcam"], ha="right")
    out = ROOM / "results" / "overview.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print(f"[overview] wrote {out}")


if __name__ == "__main__":
    main()
