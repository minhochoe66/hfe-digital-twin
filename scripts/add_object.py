"""Add an object the scan does not have to a room's twin, e.g. the chair brought in for a session.

    .venv/bin/python scripts/add_object.py chair --name chair_00 --at 1.0 2.38 --yaw -140 [--seat 0.43]
    .venv/bin/python scripts/add_object.py box --name box_00 --at 2.0 2.5 --size 0.4 0.3 0.3

chair: a parametric office chair (five-star base, seat at --seat [m], backrest), facing +x before --yaw;
box: a plain box of --size. Writes rooms/<room>/objects/<name>/<name>.npz (vertices, faces, colours and a hull,
like a scanned object) and the scene.json entry (replacing one of the same name). The stage build
(./isaac_python.sh scripts/build_scene.py ...) then writes its USD asset; analyses use scene.json directly.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hfetwin import ROOM, SCENE  # noqa: E402

FABRIC, FRAME, METAL = (0.10, 0.10, 0.11), (0.04, 0.04, 0.04), (0.35, 0.35, 0.37)
_FACES = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                   [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])


def cuboid(centre, size, colour, yaw_deg=0.0):
    """(vertices (8, 3), faces (12, 3), colours (8, 3)) of a box turned by yaw about its centre."""
    h = np.asarray(size, float) / 2
    V = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float) * h
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    V = V @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]]) + np.asarray(centre, float)
    return V, _FACES.copy(), np.tile(colour, (8, 1))


def chair(seat=0.43):
    parts = [cuboid((0.0, 0.0, seat - 0.035), (0.48, 0.47, 0.07), FABRIC),                  # seat
             cuboid((-0.235, 0.0, seat + 0.32), (0.05, 0.45, 0.52), FABRIC),                # backrest
             cuboid((-0.215, 0.0, seat + 0.01), (0.03, 0.07, 0.14), FRAME),                 # back support
             cuboid((0.0, 0.0, (seat - 0.07 + 0.09) / 2), (0.05, 0.05, seat - 0.16), METAL)]  # gas column
    for side in (-1, 1):                                                                   # armrests
        parts += [cuboid((0.02, side * 0.255, seat + 0.21), (0.26, 0.05, 0.03), FRAME),
                  cuboid((-0.04, side * 0.255, seat + 0.10), (0.03, 0.03, 0.20), FRAME)]
    for k in range(5):                                                                     # five-star base
        a = 72.0 * k
        parts.append(cuboid((0.16 * math.cos(math.radians(a)), 0.16 * math.sin(math.radians(a)), 0.07),
                            (0.32, 0.04, 0.03), METAL, a))
    return parts


def merge(parts):
    V, F, C, n = [], [], [], 0
    for v, f, c in parts:
        V.append(v)
        F.append(f + n)
        C.append(c)
        n += len(v)
    return np.vstack(V), np.vstack(F), np.vstack(C)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["chair", "box"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--at", type=float, nargs=2, required=True, metavar=("X", "Y"), help="floor position [m]")
    ap.add_argument("--yaw", type=float, default=0.0, help="[deg], counter-clockwise; a chair faces +x at 0")
    ap.add_argument("--seat", type=float, default=0.43, help="chair: seat height [m]")
    ap.add_argument("--size", type=float, nargs=3, default=(0.4, 0.3, 0.3), help="box: x y z [m]")
    ap.add_argument("--category", default=None, help="default: the kind ('chair' makes the seated test use it)")
    ap.add_argument("--note", default="", help="where it comes from, e.g. the session it was used in")
    args = ap.parse_args()

    if args.kind == "chair":
        V, F, C = merge(chair(args.seat))
        mass = 12.0
    else:
        V, F, C = merge([cuboid((0, 0, args.size[2] / 2), args.size, (0.62, 0.48, 0.32))])
        mass = 3.0
    hull_V, _, _ = cuboid((V.min(0) + V.max(0)) / 2, V.max(0) - V.min(0), (0, 0, 0))
    folder = ROOM / "objects" / args.name
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"{args.name}.npz", vertices=V.astype(np.float32), faces=F.astype(np.int32),
                        colors=C.astype(np.float32), hull_vertices=hull_V.astype(np.float32),
                        hull_faces=_FACES.astype(np.int32))
    scene = json.loads(SCENE.read_text())
    entry = {"name": args.name, "category": args.category or args.kind,
             "source": f"added (parametric {args.kind})" + (f": {args.note}" if args.note else ""),
             "asset": f"objects/{args.name}/{args.name}.usd", "mesh": f"objects/{args.name}/{args.name}.npz",
             "pos": [round(args.at[0], 4), round(args.at[1], 4), 0.0], "yaw_deg": round(args.yaw, 2),
             "size": np.round(V.max(0) - V.min(0), 3).tolist(), "mass_kg": mass, "static": False, "dynamic": False}
    scene["objects"] = [o for o in scene["objects"] if o["name"] != args.name] + [entry]
    SCENE.write_text(json.dumps(scene, indent=2))
    print(f"[add_object] {args.name} ({entry['category']}, {entry['size']} m) at {entry['pos'][:2]}, yaw {args.yaw:g} deg "
          f"-> {SCENE}; rebuild the stage to see it in Isaac Sim")


if __name__ == "__main__":
    main()
