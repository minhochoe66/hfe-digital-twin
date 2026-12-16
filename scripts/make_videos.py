"""Presentation videos of recorded sessions: the real webcam with the skeleton coloured by load level, side by
side with the twin's replay (scripts/render_replay.py) and the REBA timeline.

    .venv-pose/bin/python scripts/make_videos.py <session id> [...]

Per session, in rooms/<room>/results/videos/:
    <id>_<protocol>_webcam.mp4   the webcam video (needs pose_stream.py --video) with the skeleton drawn in its
                                 regions' load levels (green / amber / red; grey: not seen), the room wireframe
                                 from the calibration, the protocol step and the REBA score
    <id>_<protocol>.mp4          1920 x 1080: that webcam view | the twin from the webcam | the twin from a
                                 camera following the person | REBA and region levels over time with a moving cursor
Both run in real time at the twin renders' rate (frames/<id>/times.json), else at --fps, and are H.264 (plays in
PowerPoint, Keynote and browsers) when imageio-ffmpeg is installed, else MPEG-4 part 2.
"""

import argparse
import json
import subprocess
import sys
import warnings
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hfetwin import RECORDINGS, ROOM, camera, ergonomics as erg, load_scene, room, session, webcam  # noqa: E402
from hfetwin.report import GRID, INK, INK2, MUTED, RISK_COLOR, STATUS, SURFACE, _style  # noqa: E402

LEVEL_BGR = {-1: (130, 130, 130), 0: (12, 163, 12), 1: (25, 178, 250), 2: (59, 59, 208)}
LEVEL_HEX = {0: STATUS["good"], 1: STATUS["warning"], 2: STATUS["critical"]}
SEGMENTS = [((11, 12), "trunk"), ((23, 24), "trunk"), ((11, 23), "trunk"), ((12, 24), "trunk"),
            ((11, 13), "upper_arm_l"), ((12, 14), "upper_arm_r"), ((13, 15), None), ((14, 16), None),
            ((23, 25), "legs"), ((25, 27), "legs"), ((24, 26), "legs"), ((26, 28), "legs"),
            ((27, 29), "legs"), ((29, 31), "legs"), ((27, 31), "legs"), ((28, 30), "legs"), ((30, 32), "legs"),
            ((28, 32), "legs")]
REGION_NAME = {"trunk": "trunk", "neck": "neck", "upper_arm_l": "upper arm L", "upper_arm_r": "upper arm R", "legs": "legs"}


def draw_skeleton(img, uv, vis, levels):
    """MediaPipe landmarks (pixels) drawn by region load level; the neck from mid-shoulder to the nose."""
    for (a, b), region in SEGMENTS:
        if vis[a] > 0.3 and vis[b] > 0.3:
            colour = LEVEL_BGR[levels.get(region, -1)] if region else (215, 215, 215)
            cv2.line(img, tuple(np.int32(uv[a])), tuple(np.int32(uv[b])), (20, 20, 20), 7, cv2.LINE_AA)
            cv2.line(img, tuple(np.int32(uv[a])), tuple(np.int32(uv[b])), colour, 4, cv2.LINE_AA)
    if min(vis[0], vis[11], vis[12]) > 0.3:
        neck = (uv[11] + uv[12]) / 2
        cv2.line(img, tuple(np.int32(neck)), tuple(np.int32(uv[0])), (20, 20, 20), 7, cv2.LINE_AA)
        cv2.line(img, tuple(np.int32(neck)), tuple(np.int32(uv[0])), LEVEL_BGR[levels.get("neck", -1)], 4, cv2.LINE_AA)
    for j in (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
        if vis[j] > 0.3:
            cv2.circle(img, tuple(np.int32(uv[j])), 4, (245, 245, 245), -1, cv2.LINE_AA)


def caption(img, lines, origin=(14, 14), scale=0.75):
    """White text on a translucent dark box."""
    sizes = [cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0] for t in lines]
    w, h = max(s[0] for s in sizes) + 20, sum(s[1] + 12 for s in sizes) + 12
    x, y = origin
    roi = img[y:y + h, x:x + w]
    roi[:] = (0.35 * roi).astype(np.uint8)
    yy = y + 6
    for t, s in zip(lines, sizes):
        yy += s[1] + 12
        cv2.putText(img, t, (x + 10, yy - 4), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)


def timeline(s, a, size=(960, 540)):
    """Static REBA / region-level panel and the pixel x of the time axis ends."""
    t = s.t
    here = a["frame"]["present"].astype(bool)
    fig = plt.figure(figsize=(size[0] / 100, size[1] / 100), dpi=100, facecolor=SURFACE)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 1], hspace=0.45, left=0.13, right=0.97, top=0.9, bottom=0.11)
    ax = fig.add_subplot(gs[0])
    _style(ax)
    ax.scatter(t[here], a["frame"]["reba"][here], c=np.array(RISK_COLOR)[a["frame"]["risk"][here]], s=5, lw=0)
    for y in (1.5, 3.5, 7.5, 10.5):
        ax.axhline(y, color=GRID, lw=0.8)
    ax.set_ylim(0, 13)
    ax.set_xlim(0, t[-1])
    ax.set_ylabel("REBA", fontsize=9, color=MUTED)
    ax.set_title("REBA per frame (green negligible / low, amber medium, orange high)", fontsize=9, color=INK, loc="left")
    act = np.asarray(s.activity, dtype=str)
    starts = np.flatnonzero(np.r_[True, act[1:] != act[:-1]])
    for k, i in enumerate(starts):
        j = starts[k + 1] if k + 1 < len(starts) else len(t) - 1
        if act[i] and t[j] - t[i] > 0.15 * len(act[i]) * t[-1] / 60:
            ax.text((t[i] + t[j]) / 2, 12.2, act[i], ha="center", va="center", fontsize=7, color=INK2, clip_on=True)
    ax.tick_params(labelbottom=False)
    lv = fig.add_subplot(gs[1], sharex=ax)
    _style(lv)
    lv.grid(False)
    for r, region in enumerate(erg.REGIONS):
        v = a["levels"][region]
        for level, colour in LEVEL_HEX.items():
            m = (v == level) & here
            lv.scatter(t[m], np.full(m.sum(), r), c=colour, s=10, marker="|", lw=2)
    lv.set_yticks(range(len(erg.REGIONS)), [REGION_NAME[r] for r in erg.REGIONS], fontsize=8, color=INK)
    lv.set_ylim(len(erg.REGIONS) - 0.5, -0.5)
    lv.set_xlabel("time [s]", fontsize=8, color=MUTED)
    lv.set_title("load level per region", fontsize=9, color=INK, loc="left")
    fig.canvas.draw()
    img = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[..., :3], cv2.COLOR_RGB2BGR)
    x0 = ax.transData.transform((0, 0))[0]
    x1 = ax.transData.transform((t[-1], 0))[0]
    plt.close(fig)
    return img, x0, x1


def h264(path):
    """Re-encode an OpenCV mp4 (MPEG-4 part 2) as H.264 in place, with the ffmpeg of imageio-ffmpeg."""
    try:
        import imageio_ffmpeg
    except ImportError:
        return False
    tmp = path.with_suffix(".h264.mp4")
    done = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(path), "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "medium", "-movflags", "+faststart", str(tmp)])
    if done.returncode == 0:
        tmp.replace(path)
    return done.returncode == 0


def label(img, text):
    cv2.putText(img, text, (12, img.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 4, cv2.LINE_AA)
    cv2.putText(img, text, (12, img.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--fps", type=float, default=15.0, help="when there are no twin renders")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    scene = load_scene()
    furniture = room.Furniture(scene)
    segs = room.room_wireframe(scene)
    out_dir = ROOM / "results" / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.sessions:
        path = RECORDINGS / name
        s = session.Session(path)
        a = erg.analyze(s, furniture, scene, neutral=erg.neutral_for(s))
        cam = camera.load(path / "camera.json")
        raw = [json.loads(line).get("raw") for line in (path / "frames.jsonl").read_text().splitlines()]
        proto = s.meta.get("protocol", {}).get("name", "session")
        frames = out_dir / "frames" / name
        if (frames / "times.json").exists():
            times = np.array(json.loads((frames / "times.json").read_text())["t"])
            fps = json.loads((frames / "times.json").read_text())["fps"]
        else:
            fps = args.fps
            times = np.arange(0.0, s.t[-1], 1.0 / fps)
        panel, x0, x1 = timeline(s, a)
        video = cv2.VideoCapture(str(path / "webcam.mp4"))
        size = (int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        solo = cv2.VideoWriter(str(out_dir / f"{name}_{proto}_webcam.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        both = cv2.VideoWriter(str(out_dir / f"{name}_{proto}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1920, 1080)) \
            if (frames / "webcam").exists() else None
        k_read, img = -1, None
        for i, t in enumerate(times):
            k = int(np.clip(np.searchsorted(s.t, t), 0, len(s.t) - 1))
            while k_read < k:                                         # the webcam frame recorded at t
                ok, nxt = video.read()
                if not ok:
                    break
                img, k_read = nxt, k_read + 1
            view = img.copy()
            webcam.draw_room(view, cam, segs, color=(170, 170, 170))
            levels = {r: int(a["levels"][r][k]) for r in erg.REGIONS}
            if s.present[k] and raw[k]:
                draw_skeleton(view, np.array(raw[k][0]["uv"]), np.array(s.vis[k]), levels)
            reba = int(a["frame"]["reba"][k])
            step = s.activity[k] or "-"
            caption(view, [f"{t:5.1f} s   {proto}   step: {step}",
                           f"REBA {reba} ({erg.RISK[int(a['frame']['risk'][k])]})" if s.present[k] else "nobody in view"])
            solo.write(view)
            if both is not None:
                tiles = [cv2.resize(view, (960, 540), interpolation=cv2.INTER_AREA)]
                for key in ("webcam", "follow"):
                    f = cv2.imread(str(frames / key / f"{i:05d}.jpg"))
                    tiles.append(f if f is not None else np.zeros((540, 960, 3), np.uint8))
                info = panel.copy()
                x = int(round(x0 + (x1 - x0) * t / s.t[-1]))
                cv2.line(info, (x, 40), (x, 500), (40, 40, 40), 2)
                label(tiles[0], "real webcam + skeleton (load level per region)")
                label(tiles[1], "digital twin replay - webcam view")
                label(tiles[2], "digital twin replay - camera following the person")
                both.write(np.vstack([np.hstack(tiles[:2]), np.hstack([tiles[2], info])]))
        solo.release()
        if both is not None:
            both.release()
        for f in [out_dir / f"{name}_{proto}_webcam.mp4"] + ([out_dir / f"{name}_{proto}.mp4"] if both is not None else []):
            h264(f)
        print(f"[videos] {name} {proto}: {len(times)} frames at {fps:g} fps -> {out_dir}/{name}_{proto}"
              + ("{,_webcam}.mp4" if both is not None else "_webcam.mp4 (no twin renders yet)"))


if __name__ == "__main__":
    main()
