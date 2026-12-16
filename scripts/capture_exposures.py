"""Capture an exposure bracket of the room with the calibrated webcam, for comparing the real room's luminance
pattern with the twin's (scripts/measure_light.py renders the same view).

    .venv-pose/bin/python scripts/capture_exposures.py --device 0 [--label night_lights_on]

Focus, white balance and gain are fixed and auto exposure is off; each exposure is the mean of --frames frames.
Writes rooms/<room>/captures/<time>_<label>/exp_<exposure>.png and capture.json (exposure times [s], settings,
the camera calibration). Camera responses and radiance maps come later (cv2.createCalibrateDebevec / MergeDebevec).
"""

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hfetwin import CAMERA, ROOM, webcam  # noqa: E402

UVC_UNIT_S = 1e-4                         # V4L2 exposure_time_absolute is in 100 us


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--exposures", type=int, nargs="+", default=[3, 5, 10, 20, 39, 78, 156, 312, 625, 1250],
                    help="V4L2 exposure values (x 100 us)")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--wb", type=int, default=4000, help="fixed white balance [K]")
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    size = tuple(map(int, args.size.lower().split("x")))
    out = ROOM / "captures" / (dt.datetime.now().strftime("%Y%m%d_%H%M%S") + (f"_{args.label}" if args.label else ""))
    out.mkdir(parents=True, exist_ok=True)
    cap = webcam.open_webcam(args.device, size)
    cap.set(cv2.CAP_PROP_AUTO_WB, 0)
    cap.set(cv2.CAP_PROP_WB_TEMPERATURE, args.wb)
    cap.set(cv2.CAP_PROP_GAIN, 0)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)                         # V4L2: 1 manual, 3 aperture priority (auto)
    shots = []
    try:
        for e in args.exposures:
            cap.set(cv2.CAP_PROP_EXPOSURE, e)
            time.sleep(0.3)
            for _ in range(6):                                     # let the new exposure reach the stream
                cap.read()
            acc = np.zeros((size[1], size[0], 3))
            for _ in range(args.frames):
                ok, f = cap.read()
                acc += f
            img = np.round(acc / args.frames).astype(np.uint8)
            got = cap.get(cv2.CAP_PROP_EXPOSURE)
            cv2.imwrite(str(out / f"exp_{e:04d}.png"), img)
            shots.append({"file": f"exp_{e:04d}.png", "exposure_set": e, "exposure_read": got,
                          "exposure_s": e * UVC_UNIT_S, "mean": round(float(img.mean()), 1),
                          "saturated_pct": round(100 * float((img.max(2) >= 250).mean()), 2)})
            print(f"[exposures] {e:5d} x 100 us: mean {img.mean():6.1f}, saturated {shots[-1]['saturated_pct']:5.2f} %")
    finally:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)
        cap.set(cv2.CAP_PROP_AUTO_WB, 1)
        cap.release()
    (out / "capture.json").write_text(json.dumps({
        "time": dt.datetime.now().isoformat(), "size": list(size), "white_balance_K": args.wb, "gain": 0,
        "focus": "fixed (webcam.open_webcam)", "frames_averaged": args.frames, "shots": shots,
        "camera": json.loads(CAMERA.read_text()) if CAMERA.exists() else None,
        "camera_note": "calibration at its own size (scale K to this size; same field of view)"}, indent=1))
    print(f"[exposures] wrote {len(shots)} exposures to {out}")


if __name__ == "__main__":
    main()
