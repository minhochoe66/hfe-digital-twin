"""Virtual occupant in the twin: the stand-in for webcam capture (.venv-pose, or any Python with numpy).

    .venv-pose/bin/python scripts/simulate_occupant.py               # record and analyse a session (seconds)
    .venv-pose/bin/python scripts/simulate_occupant.py --stream      # ... while playing it live into Isaac Sim

A scripted person (hfetwin.occupant.routine: desk work, lifting a box off the floor, carrying it, an
overhead reach, squatting; about 90 s) moves through the furniture layout of --scene and is seen by a
simulated webcam at --webcam (default: the room's webcam, hfetwin.occupant.webcam_pose): field of view,
furniture occlusion, depth-heavy noise and the same One Euro filter as pose_stream.py. --stream sends every frame to the twin.mocap extension in real time
(udp://HOST:PORT), exactly like pose_stream.py.

Writes recordings/<time>_virtual/ in pose_stream.py's format (meta.json, frames.jsonl, angles.csv,
camera.json) plus annotations.csv (activity, handled load) and truth.csv (true pelvis and angles), then
runs scripts/analyze_session.py on it.
"""

import argparse
import datetime as dt
import json
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hfetwin import RECORDINGS, SCENE, load_scene, occupant  # noqa: E402
from analyze_session import describe, run  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", default=str(SCENE), help="twin definition with the furniture layout")
    ap.add_argument("--webcam", type=float, nargs=3, metavar=("X", "Y", "Z"), default=None,
                    help="webcam position [m] (default: scene.json 'webcam', else high in a corner)")
    ap.add_argument("--look-at", type=float, nargs=3, metavar=("X", "Y", "Z"), default=None,
                    help="where the webcam points (default: with the position)")
    ap.add_argument("--noise", type=float, default=1.0, help="perception noise scale (0: perfect landmarks)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--stream", action="store_true", help="play the session into Isaac Sim in real time")
    ap.add_argument("--speed", type=float, default=1.0, help="--stream playback speed")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9870)
    ap.add_argument("--name", help="session folder name (default: <time>_virtual)")
    args = ap.parse_args()

    scene = load_scene(args.scene)
    sim = occupant.simulate(scene, args.webcam, args.look_at, args.noise, args.seed, args.fps)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    sim["meta"].update(started=stamp, scene=str(Path(args.scene).resolve()))
    t0, on_packet = time.time(), None
    if args.stream:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        def on_packet(pkt):                              # real-time pacing, then the datagram
            pkt["t_capture"] = t0 + (pkt["t_capture"] - t0) / args.speed
            time.sleep(max(0.0, pkt["t_capture"] - time.time()))
            pkt["t_sent"] = time.time()
            sock.sendto(json.dumps(pkt, separators=(",", ":")).encode(), (args.host, args.port))
    print(f"[occupant] {sim['t'][-1]:.0f} s routine, webcam at {tuple(round(float(v), 2) for v in sim['camera']['C'])}, "
          f"{100 * (sim['vis'] > 0.5).mean():.0f}% of landmarks visible"
          + (f" -> udp://{args.host}:{args.port} at {args.speed}x" if args.stream else ""))
    out = occupant.save(sim, RECORDINGS / (args.name or f"{stamp}_virtual"), t0, on_packet)
    print(f"[occupant] wrote {out} ({len(sim['t'])} frames)")
    describe(*run(out, scene, cam=sim["camera"]))


if __name__ == "__main__":
    main()
