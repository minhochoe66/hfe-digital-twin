"""Build the Isaac Sim stage for the twin from scene/scene.json.

Run with Isaac Sim's Python (pxr is only importable inside Kit):
    ./isaac_python.sh scripts/build_scene.py scene/scene.json --out usd/room_twin.usd

Writes
    usd/room_twin.usd                  the room (shell, openings, lights, daylight, cameras, physics scene)
    objects/<name>/<name>.usd          one asset per object, referenced by the room (move them to rearrange)
    usd/reference_scan.usd             the fused LiDAR scan, hidden by default (toggle to check alignment)

The authoring code lives in hfetwin/usd_scene.py and is shared with the live-editing
panel (exts/twin.control). Light units: see hfetwin/usd_scene.py.
"""

import argparse
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("scene")
ap.add_argument("--out", default="usd/room_twin.usd")
args = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hfetwin import log, usd_scene  # noqa: E402


scene_path = Path(args.scene).resolve()
root = scene_path.parent.parent                       # digital_twin/
out = Path(args.out) if Path(args.out).is_absolute() else (root / args.out)
scene = json.loads(scene_path.read_text())

summary = usd_scene.build_stage(scene, root, out)
log(f"[build_scene] wrote {out}")
log(f"[build_scene] {len(scene['objects'])} objects, {len(scene['lights'])} luminaires, "
      f"sun azimuth {summary['sun_azimuth_deg']:.1f} deg / elevation {summary['sun_elevation_deg']:.1f} deg")
app.close()
