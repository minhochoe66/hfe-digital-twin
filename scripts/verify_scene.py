"""Open the twin in Isaac Sim and render the preset cameras.

Run with Isaac Sim's Python:
    ./isaac_python.sh scripts/verify_scene.py rooms/lab/usd/room_twin.usd     # -> rooms/lab/usd/renders/

Writes <out>/<camera>.png (Top is rendered with the ceiling hidden and daylight off) and
<out>/overview_scan.png (reference scan shown instead of the twin objects, for an alignment check).
"""

import argparse
import sys
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("stage")
ap.add_argument("--out", default=None, help="default: renders/ next to the stage")
ap.add_argument("--width", type=int, default=1280)
args = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import carb.settings  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import UsdGeom, UsdLux  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hfetwin import log  # noqa: E402

stage_path = Path(args.stage).resolve()
out = Path(args.out) if args.out else stage_path.parent / "renders"
out.mkdir(parents=True, exist_ok=True)

ctx = omni.usd.get_context()
ctx.open_stage(str(stage_path))
for _ in range(20):
    app.update()
while ctx.get_stage_loading_status()[2] > 0:
    app.update()
stage = ctx.get_stage()

settings = carb.settings.get_settings()
settings.set("/rtx/post/histogram/enabled", True)          # auto exposure for viewing (not for measurement)
settings.set("/rtx/post/dlss/execMode", 2)

counts = {}
for prim in stage.Traverse():
    counts[prim.GetTypeName()] = counts.get(prim.GetTypeName(), 0) + 1
log(f"[verify] prim types: { {k: v for k, v in counts.items() if k} }")


def render(camera, name, warmup=30):
    rp = rep.create.render_product(camera, (args.width, args.width * 9 // 16))
    annot = rep.AnnotatorRegistry.get_annotator("rgb")
    annot.attach(rp)
    for _ in range(warmup):
        app.update()
    for _ in range(10):                               # a new render product can return empty data at first
        rep.orchestrator.step(rt_subframes=16)
        data = np.asarray(annot.get_data())
        if data.ndim == 3 and data.shape[0] > 0:
            break
    Image.fromarray(data[..., :3].astype(np.uint8)).save(out / f"{name}.png")
    annot.detach()
    rp.destroy()
    log(f"[verify] rendered {name}")


def set_visible(path, visible):
    img = UsdGeom.Imageable(stage.GetPrimAtPath(path))
    img.MakeVisible() if visible else img.MakeInvisible()


rep.orchestrator.set_capture_on_play(False)
for cam in ("Overview", "WindowWall", "DoorWall"):
    render(f"/World/Cameras/{cam}", cam.lower())

# alignment check: the raw scan in place of the twin objects
set_visible("/World/Reference/StrayScan", True)
set_visible("/World/Objects", False)
render("/World/Cameras/Overview", "overview_scan")
set_visible("/World/Reference/StrayScan", False)
set_visible("/World/Objects", True)

# top view: no ceiling, no daylight, lit by the luminaires only
sun, sky = UsdLux.DistantLight(stage.GetPrimAtPath("/World/Daylight/Sun")), UsdLux.DomeLight(stage.GetPrimAtPath("/World/Daylight/Sky"))
saved = (sun.GetIntensityAttr().Get(), sky.GetIntensityAttr().Get())
sun.GetIntensityAttr().Set(0.0)
sky.GetIntensityAttr().Set(0.0)
set_visible("/World/Room/Ceiling", False)
for prim in stage.GetPrimAtPath("/World/Lights").GetChildren():
    set_visible(f"{prim.GetPath()}/Panel", False)
render("/World/Cameras/Top", "top")
set_visible("/World/Room/Ceiling", True)
for prim in stage.GetPrimAtPath("/World/Lights").GetChildren():
    set_visible(f"{prim.GetPath()}/Panel", True)
sun.GetIntensityAttr().Set(saved[0])
sky.GetIntensityAttr().Set(saved[1])
log(f"[verify] wrote {out}")
app.close()
