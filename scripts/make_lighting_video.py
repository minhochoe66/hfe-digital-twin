"""One recording replayed in the twin under several lightings, side by side (for slides).

    .venv-pose/bin/python scripts/make_lighting_video.py <session id> [--lights night night_warm ...] [--view fixed]

Tiles the frames of `scripts/render_replay.py <id> --light <name> --views <view>` (frames/<id>/<light>/<view>/)
in a grid, each tile labelled with its lighting, under a banner with the time, the protocol step and the REBA
score, and writes rooms/<room>/results/videos/<id>_<protocol>_lighting.mp4 (H.264 when imageio-ffmpeg is there).
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hfetwin import RECORDINGS, ROOM, ergonomics as erg, load_scene, room, session  # noqa: E402
from make_videos import caption, h264  # noqa: E402

DEFAULT = ["night", "night_warm", "night_desk_lamp", "day", "sun_left", "sun_right"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--lights", nargs="+", default=DEFAULT)
    ap.add_argument("--view", default="fixed")
    ap.add_argument("--cols", type=int, default=3)
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    scene = load_scene()
    s = session.Session(RECORDINGS / args.session)
    a = erg.analyze(s, room.Furniture(scene), scene, neutral=erg.neutral_for(s))
    proto = s.meta.get("protocol", {}).get("name", "session")
    frames = ROOM / "results" / "videos" / "frames" / args.session
    lights = [x for x in args.lights if (frames / x / "times.json").exists()]
    if not lights:
        raise SystemExit(f"no renders in {frames}/<light>/ (scripts/render_replay.py --light ... --views {args.view})")
    meta = {x: json.loads((frames / x / "times.json").read_text()) for x in lights}
    times = np.array(meta[lights[0]]["t"])
    fps = meta[lights[0]]["fps"]
    tw, th = meta[lights[0]]["size"]
    cols = min(args.cols, len(lights))
    rows = int(np.ceil(len(lights) / cols))
    banner = 56
    size = (cols * tw, rows * th + banner)
    path = ROOM / "results" / "videos" / f"{args.session}_{proto}_lighting.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i, t in enumerate(times):
        k = int(np.clip(np.searchsorted(s.t, t), 0, len(s.t) - 1))
        canvas = np.full((size[1], size[0], 3), 250, np.uint8)
        for j, x in enumerate(lights):
            tile = cv2.imread(str(frames / x / args.view / f"{i:05d}.jpg"))
            tile = tile if tile is not None else np.zeros((th, tw, 3), np.uint8)
            caption(tile, [meta[x]["label"] or x], origin=(8, th - 38), scale=0.55)
            r, c = divmod(j, cols)
            canvas[banner + r * th:banner + (r + 1) * th, c * tw:(c + 1) * tw] = tile
        step = s.activity[k] or "-"
        text = (f"{t:5.1f} s   the same recording ({proto}) replayed under {len(lights)} lightings   step: {step}   "
                + (f"REBA {int(a['frame']['reba'][k])} ({erg.RISK[int(a['frame']['risk'][k])]})" if s.present[k] else "nobody in view"))
        cv2.putText(canvas, text, (16, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
        out.write(canvas)
    out.release()
    h264(path)
    print(f"[lighting video] {len(times)} frames, {len(lights)} lightings -> {path}")


if __name__ == "__main__":
    main()
