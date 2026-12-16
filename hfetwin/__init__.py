"""HF/E digital twin of an indoor room: lighting what-if analysis and occupant posture analysis.

Modules (numpy only unless noted, so they also run inside Isaac Sim's Kit Python):
    room        scene.json geometry: walls, openings, furniture boxes and height map, free space
    body        33-landmark body model: stick figure, posture angles, landmark filter
    camera      pinhole camera model and the calibrated-webcam file
    webcam      OpenCV side of the real webcam: capture, calibration solve, pose lifting   (cv2)
    occupant    virtual occupant: kinematics, path planning, scripted activities, perception model
    ergonomics  REBA scores, per-region load levels, overload events, location context
    session     recording format (writer / reader)
    usd_scene   USD authoring of the twin                                                   (pxr, Kit)
    photometry  illuminance / luminance measurement with the RTX path tracer                (Kit)
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# One folder per scanned room: rooms/<name>/{scene/scene.json, objects/, recon/, usd/, calib/, recordings/};
# the paths inside scene.json are relative to the room folder. HFE_ROOM selects the room (default: lab).
ROOM = ROOT / "rooms" / os.environ.get("HFE_ROOM", "lab")
SCENE = ROOM / "scene" / "scene.json"
STAGE = ROOM / "usd" / "room_twin.usd"
CAMERA = ROOM / "calib" / "camera.json"
RECORDINGS = ROOM / "recordings"


def load_scene(path=SCENE):
    return json.loads(Path(path).read_text())


def log(msg):
    """print() output is lost when Isaac Sim's SimulationApp.close() exits the process: write and flush directly."""
    sys.__stdout__.write(msg + "\n")
    sys.__stdout__.flush()
