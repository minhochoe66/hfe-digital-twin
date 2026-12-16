"""Stream the webcam skeleton into the twin: MediaPipe pose -> room frame -> UDP (twin.mocap extension).

Usage (.venv-pose):
    .venv-pose/bin/python scripts/pose_stream.py                 # preview window, records to recordings/<time>/
    .venv-pose/bin/python scripts/pose_stream.py --model heavy   # more accurate, ~33 ms per frame on the CPU
    .venv-pose/bin/python scripts/pose_stream.py --center        # no calibration: pinned to the room centre
    .venv-pose/bin/python scripts/pose_stream.py --device 0 --video --protocol rooms/lab/protocols/2_lifting.json

Per frame: MediaPipe Pose Landmarker (33 landmarks in the image plus metric "world" coordinates) ->
webcam.lift_pose (webcam pose from calib/camera.json, body scale from floor contact) -> One Euro
smoothing -> joint angles (body.joint_angles) -> one JSON datagram to udp://HOST:PORT, which the
twin.mocap extension turns into the stick figure. Without calib/camera.json the webcam is assumed at
the Overview corner and everything is marked uncalibrated: fine for trying it out, not for measuring.

Recording (on unless --no-record) in recordings/<time>/ (hfetwin.session): frames.jsonl (every datagram
plus the raw MediaPipe output, so a session can be re-lifted after a better calibration), angles.csv,
camera.json, meta.json. q / Esc in the preview window or Ctrl+C stops; scripts/analyze_session.py then
scores it.

--video also writes webcam.mp4: the raw frames, one per line of frames.jsonl (exact times there), so overlays
and side-by-side videos can be rendered afterwards. --protocol runs a guided session: each step of the
protocol file is spoken (spd-say) and shown in the preview with a countdown, its activity (and handled load)
goes to annotations.csv, and the recording stops after the last step.

--center skips the webcam calibration: MediaPipe's body (metric, average size) is stood on the floor in
the middle of the room and turned as seen from --webcam-xyz, a rough webcam position (default: high in
the window-side corner W2/W3). Only the joint motion is live; walking does not move the figure. If the
figure leans, stand straight and press l in the preview window (or pass --pitch).
"""

import argparse
import datetime as dt
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from mediapipe import Image, ImageFormat
from mediapipe.tasks.python import BaseOptions, vision

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hfetwin import CAMERA, RECORDINGS, body, camera, load_scene, room, session, webcam  # noqa: E402

SHOWN_ANGLES = [("trunk", "trunk_flex"), ("neck", "neck_flex"), ("sh L", "shoulder_elev_l"), ("sh R", "shoulder_elev_r"),
                ("elb L", "elbow_flex_l"), ("elb R", "elbow_flex_r"), ("hip L", "hip_flex_l"), ("hip R", "hip_flex_r"),
                ("knee L", "knee_flex_l"), ("knee R", "knee_flex_r")]


class Guide:
    """A guided session: steps with a spoken prompt and a duration; the current step labels each frame."""

    def __init__(self, path):
        self.spec = json.loads(Path(path).read_text())
        self.steps = self.spec["steps"]
        self.ends = np.cumsum([s["seconds"] for s in self.steps])
        self.t0, self.k, self.finished = None, -1, False

    def update(self, now):
        """The step at time now (None once the protocol is over)."""
        if self.t0 is None:
            self.t0 = now
        k = int(np.searchsorted(self.ends, now - self.t0, side="right"))
        if k != self.k:
            self.k = k
            if k < len(self.steps):
                s = self.steps[k]
                print(f"[pose_stream] step {k + 1}/{len(self.steps)} ({s['seconds']} s): {s['say']}", flush=True)
                say(s["say"])
            else:
                say("Done. Thank you.")
                self.finished = True
        return self.steps[k] if k < len(self.steps) else None

    def draw(self, img):
        if not 0 <= self.k < len(self.steps):
            return
        h, w = img.shape[:2]
        left = self.ends[self.k] - (time.time() - self.t0)
        cv2.rectangle(img, (0, h - 92), (w, h), (30, 30, 30), -1)
        cv2.putText(img, f"{self.k + 1}/{len(self.steps)}  {self.steps[self.k]['say']}", (16, h - 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, f"{left:4.1f} s", (w - 130, h - 52), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60, 220, 255), 2, cv2.LINE_AA)
        if self.k + 1 < len(self.steps):
            cv2.putText(img, f"next: {self.steps[self.k + 1]['say']}", (16, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (190, 190, 190), 1, cv2.LINE_AA)


def say(text):
    """Speak a prompt without blocking (speech-dispatcher); silent where it is not installed."""
    try:
        subprocess.Popen(["spd-say", "-r", "-15", text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default=str(CAMERA))
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--size", default="1280x720", help="capture size; must match the calibration")
    ap.add_argument("--model", choices=["full", "heavy"], default="full")
    ap.add_argument("--num-poses", type=int, default=1)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9870)
    ap.add_argument("--body-scale", type=float, default=None,
                    help="fix the body scale instead of estimating it from floor contact (1.0 = MediaPipe's average body)")
    ap.add_argument("--center", action="store_true",
                    help="ignore calib/camera.json and pin the person to the room centre (joint motion only)")
    ap.add_argument("--center-xy", type=float, nargs=2, metavar=("X", "Y"), default=None,
                    help="--center: where to stand the person [m] (default: middle of the room)")
    ap.add_argument("--webcam-xyz", type=float, nargs=3, metavar=("X", "Y", "Z"), default=(0.25, 4.45, 2.4),
                    help="--center: rough webcam position in the room [m] (default: high in the window-side "
                         "corner W2/W3); sets which way the figure faces")
    ap.add_argument("--pitch", type=float, default=None,
                    help="--center: how far the webcam looks down at the person [deg] (default: from --webcam-xyz); "
                         "l in the preview levels the figure instead")
    ap.add_argument("--no-smooth", action="store_true", help="disable the One Euro filter")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--seconds", type=float, default=None, help="stop after this many seconds")
    ap.add_argument("--video", action="store_true", help="also record the raw webcam frames (webcam.mp4)")
    ap.add_argument("--protocol", default=None, help="guided session: JSON with steps (activity, say, seconds[, load_kg])")
    args = ap.parse_args()
    guide = Guide(args.protocol) if args.protocol else None

    size = tuple(map(int, args.size.lower().split("x")))
    scene = load_scene()
    cam_path = Path(args.camera)
    if args.center:
        cam = camera.default(scene, size)                          # only for the preview; placement ignores it
        center_xy, R_body, pitch = webcam.center_placement(scene, args.webcam_xyz, args.center_xy, args.pitch)
        print(f"[pose_stream] CENTER mode: person pinned at ({center_xy[0]:.2f}, {center_xy[1]:.2f}), webcam at "
              f"{tuple(args.webcam_xyz)} looking down {pitch:.0f} deg; {cam_path} is not used")
    elif cam_path.exists():
        cam = camera.load(cam_path)
        if tuple(cam["size"]) != size:
            raise SystemExit(f"{cam_path} was calibrated at {cam['size']}, not {size}: use --size or recalibrate")
    else:
        cam = camera.default(scene, size)
        print(f"[pose_stream] {cam_path} not found: UNCALIBRATED stand-in camera (run scripts/calibrate_camera.py room)")
    segs = room.room_wireframe(scene)

    landmarker = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ROOT / "models" / f"pose_landmarker_{args.model}.task")),
        running_mode=vision.RunningMode.VIDEO, num_poses=args.num_poses))
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    grab = webcam.LatestFrame(webcam.open_webcam(args.device, size))          # before the recorder: no empty recordings
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    rec = None if args.no_record else session.Writer(RECORDINGS / stamp, {
        "source": "webcam", "started": stamp, "model": args.model, "size": list(size), "calibrated": cam["calibrated"],
        "placement": f"pinned at {center_xy.round(3).tolist()} (--center)" if args.center else "webcam pose",
        "body_scale": args.body_scale or (1.0 if args.center else "floor contact"), "smoothing": not args.no_smooth,
        **({"video": "webcam.mp4: raw frames, one per line of frames.jsonl"} if args.video else {}),
        **({"protocol": guide.spec} if guide else {})},
        None if args.center else cam_path)
    video = cv2.VideoWriter(str(rec.dir / "webcam.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, size) \
        if rec and args.video else None
    print(f"[pose_stream] {args.model} model -> udp://{args.host}:{args.port}" + (f", recording {rec.dir}" if rec else ""))

    state, n, seq, last_ts, fps, t_prev, t_start, t_log = {}, 0, 0, -1, 0.0, None, time.time(), time.time()
    try:
        while (args.seconds is None or time.time() - t_start < args.seconds) and not (guide and guide.finished):
            n_prev = n
            n, t_cap, frame = grab.next(n)
            ts = max(int((t_cap - t_start) * 1000), last_ts + 1)       # VIDEO mode needs increasing timestamps
            last_ts = ts
            t0 = time.perf_counter()
            res = landmarker.detect_for_video(Image(image_format=ImageFormat.SRGB,
                                                    data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), ts)
            det_ms = 1000 * (time.perf_counter() - t0)

            people, raw = [], []
            for k, (norm, world) in enumerate(zip(res.pose_landmarks, res.pose_world_landmarks)):
                uv = np.array([[lm.x * size[0], lm.y * size[1]] for lm in norm])
                vis = np.array([lm.visibility or 0.0 for lm in norm])
                W = np.array([[lm.x, lm.y, lm.z] for lm in world])
                st = state.setdefault(k, {"scale": webcam.BodyScale(fixed=args.body_scale), "filter": body.OneEuro()})
                if args.center:
                    s = args.body_scale or 1.0
                    P, info = webcam.place_body(W, R_body, center_xy, s), {"scale": s, "scale_converged": True}
                else:
                    P, info = webcam.lift_pose(uv, W, vis, cam, st["scale"])
                if not args.no_smooth:
                    P = st["filter"](P, t_cap)
                people.append({"id": k, "p": np.round(P, 4).tolist(), "vis": np.round(vis, 3).tolist(),
                               "angles": body.joint_angles(P, vis), **info})
                raw.append({"uv": np.round(uv, 2).tolist(), "world": np.round(W, 4).tolist()})
            for k, st in state.items():
                if k >= len(people):
                    st["filter"] = body.OneEuro()                     # person lost: do not smooth across the gap

            pkt = {"v": 1, "seq": seq, "t_capture": t_cap, "t_sent": time.time(), "calibrated": cam["calibrated"],
                   "people": people}
            if args.center:
                pkt["mode"] = "center"
            sock.sendto(json.dumps(pkt, separators=(",", ":")).encode(), (args.host, args.port))
            step = guide.update(time.time()) if guide else None
            if rec:
                rec.write(pkt, raw)
                if video is not None:
                    video.write(frame)
                if step is not None:
                    rec.annotate(seq, step["activity"], step.get("load_kg", 0.0))
            seq += 1
            if t_prev is not None:
                inst = 1.0 / max(t_cap - t_prev, 1e-3)
                fps = 0.9 * fps + 0.1 * inst if fps else inst
            t_prev = t_cap
            dropped = n - n_prev - 1

            status = [f"{fps:4.1f} fps  pose {det_ms:3.0f} ms  dropped {dropped}  -> udp {args.host}:{args.port}"
                      + (f"  REC {rec.dir.name}" if rec else "")]
            if args.center:
                status.append(("CENTER mode: pinned to the room centre, joint motion only   "
                               "l: level the figure (stand straight)", (60, 220, 255)))
            elif not cam["calibrated"]:
                status.append(("UNCALIBRATED: calib/camera.json missing, positions are a guess", (60, 60, 240)))
            for person in people:
                P = np.array(person["p"])
                pel = body.pelvis(P)
                status.append(f"person {person['id']}: pelvis ({pel[0]:.2f}, {pel[1]:.2f}, {pel[2]:.2f}) m   scale "
                              f"{person['scale']:.2f}{'' if person['scale_converged'] else ' (feet not seen yet)'}"
                              + (f"   fit {person['reproj_px']:.0f} px" if "reproj_px" in person else ""))
                a = person["angles"]
                status.append("  ".join(f"{label} {'-' if a[key] is None else f'{a[key]:.0f}'}" for label, key in SHOWN_ANGLES))

            if not args.no_preview:
                view = frame.copy()
                if cam["calibrated"]:
                    webcam.draw_room(view, cam, segs, color=(60, 160, 200))
                for person, r in zip(people, raw):
                    webcam.draw_pose(view, r["uv"], person["vis"])
                webcam.put_lines(view, status)
                if guide:
                    guide.draw(view)
                cv2.imshow("pose_stream (q quits)", view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("l") and args.center and raw:
                    R_body, tilt = webcam.level_rotation(raw[0]["world"], R_body, np.array(people[0]["vis"]))
                    print(f"[pose_stream] levelled: tilted the figure by {tilt:.1f} deg")
            elif time.time() - t_log > 2.0:
                t_log = time.time()
                print("[pose_stream] " + " | ".join(s if isinstance(s, str) else s[0] for s in status), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        grab.stop()
        landmarker.close()
        if video is not None:
            video.release()
        if rec:
            rec.close()
            print(f"[pose_stream] {seq} frames, recording in {rec.dir}")
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
