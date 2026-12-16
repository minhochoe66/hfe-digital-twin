"""Headless check of the Digital Twin panel (exts/twin.control).

Enables the extension, makes edits through its controller the way the panel's
widgets do, edits the stage the way the viewport gizmo / Ctrl+D / Delete do,
checks the stage, saves to a scratch scene.json (the real scene.json and
room_twin.usd are not modified), renders the edited room and reloads scene.json.

    ./isaac_python.sh tests/isaac_control.py 
"""

import argparse
import json
import math
import tempfile
from pathlib import Path

import isaac_harness as harness
from isaac_harness import check, pump

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", default=None, help="default: rooms/<room>/usd/renders")
args = ap.parse_args()

stage = harness.start("twin.control")

import numpy as np  # noqa: E402
import omni.ui  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade  # noqa: E402

from hfetwin import ROOM, SCENE, usd_scene  # noqa: E402
import twin.control as tc  # noqa: E402

ctrl = tc.get_instance().ctrl


def translate_op(prim):
    return next(op for op in UsdGeom.Xformable(prim).GetOrderedXformOps() if op.GetOpName() == "xformOp:translate")


check("panel window exists", omni.ui.Workspace.get_window("Digital Twin") is not None)
check("twin stage opened by the extension", ctrl.stage_is_twin())

# window geometry (panel: Windows and doors)
wi = next(i for i, o in enumerate(ctrl.scene["openings"]) if o["type"] == "window")
wall = ctrl.scene["openings"][wi]["wall"]
width = round(0.8 * ctrl.scene["openings"][wi]["width"], 4)       # narrower: never overlaps a neighbour
ctrl.set_opening(wi, width=width)
pump(3)
panes = [q for q in stage.GetPrimAtPath("/World/Room/Openings").GetChildren() if q.GetName().startswith(f"Window_{wall:02d}")]
scales = [UsdGeom.Xformable(q).GetOrderedXformOps()[-1].Get()[0] for q in panes]
check("window width applied live", any(abs(x - width) < 1e-4 for x in scales), f"pane widths {np.round(scales, 4)}")

# lumen -> luminance (panel: Luminaires)
L0 = ctrl.scene["lights"][0]["name"]
n_lights = len(ctrl.scene["lights"])
ctrl.set_light(L0, lumen=2000.0)
emitter = UsdLux.RectLight(stage.GetPrimAtPath(f"/World/Lights/{L0}/Emitter"))
expected = 2000.0 / (math.pi * ctrl.scene["lights"][0]["size"][0] * ctrl.scene["lights"][0]["size"][1])
check("lumen converted to nits", abs(emitter.GetIntensityAttr().Get() - expected) < 1e-2,
      f"{emitter.GetIntensityAttr().Get():.1f} nits")

# move a luminaire with the "gizmo", then add one: the moved position must survive the rebuild
lum = stage.GetPrimAtPath(f"/World/Lights/{L0}")
t = translate_op(lum).Get()
translate_op(lum).Set(Gf.Vec3d(t[0] + 0.3, t[1], t[2]))
added = ctrl.add_light()
pump(3)
check("luminaire added", len(stage.GetPrimAtPath("/World/Lights").GetChildren()) == n_lights + 1, added)
x01 = usd_scene.planar_pose(stage.GetPrimAtPath(f"/World/Lights/{L0}"))[0]
check("viewport move of a luminaire kept", abs(x01 - (t[0] + 0.3)) < 1e-4, f"x {x01:.3f}")

# orientation (panel: Orientation and daylight)
sun_before = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Daylight/Sun")).GetOrderedXformOps()[0].Get()
facing0 = dict(ctrl.window_facings())[wi]
ctrl.set_room(room_y_bearing_deg=ctrl.scene["room"].get("room_y_bearing_deg", 0.0) + 180.0)
ctrl.set_datetime(month=6, hour=15.0)
pump(3)
sun_after = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Daylight/Sun")).GetOrderedXformOps()[0].Get()
check("bearing / time re-aim the sun", sun_before != sun_after, f"sun az/el {ctrl.sun[0]:.0f}/{ctrl.sun[1]:.0f}")
facing = dict(ctrl.window_facings())[wi]
check("window facing follows bearing", abs((facing - facing0) % 360 - 180.0) < 1e-6, f"{facing0:.0f} -> {facing:.0f} deg")

# surfaces and room
ctrl.set_reflectance("wall", 0.5)
albedo = UsdShade.Shader.Get(stage, "/World/Looks/Wall/Shader").GetInput("diffuse_color_constant").Get()
check("wall reflectance live", abs(albedo[0] - 0.5) < 1e-6, str(albedo))
ctrl.set_room(height=2.8)
pump(3)
ceiling_z = translate_op(stage.GetPrimAtPath("/World/Room/Ceiling")).Get()[2]
light_z = usd_scene.planar_pose(stage.GetPrimAtPath(f"/World/Lights/{L0}"))[2]
check("ceiling height moves ceiling and luminaires", abs(ceiling_z - 2.9) < 1e-6 and abs(light_z - 2.8) < 1e-6,
      f"ceiling centre {ceiling_z:.3f}, luminaire {light_z:.3f}")

# objects edited in the viewport: move, duplicate (Ctrl+D), delete
names = [o["name"] for o in ctrl.scene["objects"]]
moved, copied, deleted = names[0], names[1], names[-1]
table = stage.GetPrimAtPath(f"/World/Objects/{moved}")
p = translate_op(table).Get()
translate_op(table).Set(Gf.Vec3d(p[0] + 0.5, p[1], p[2]))
layer = stage.GetRootLayer()
Sdf.CopySpec(layer, f"/World/Objects/{copied}", layer, f"/World/Objects/{copied}_copy")
translate_op(stage.GetPrimAtPath(f"/World/Objects/{copied}_copy")).Set(Gf.Vec3d(2.0, 2.0, 0.0))
stage.RemovePrim(f"/World/Objects/{deleted}")
pump(3)

scratch = Path(tempfile.mkdtemp()) / "scene.json"
ctrl.save(scene_path=scratch, save_stage=False)
saved = json.loads(scratch.read_text())
objs = {o["name"]: o for o in saved["objects"]}
check("moved object saved", abs(objs[moved]["pos"][0] - (p[0] + 0.5)) < 1e-3, str(objs[moved]["pos"]))
check("duplicated object saved", f"{copied}_copy" in objs and objs[f"{copied}_copy"]["asset"] == objs[copied]["asset"]
      and objs[f"{copied}_copy"]["pos"][:2] == [2.0, 2.0])
check("deleted object dropped", deleted not in objs)
check("window / lights / bearing saved", saved["openings"][wi]["width"] == width and len(saved["lights"]) == n_lights + 1
      and saved["room"]["room_y_bearing_deg"] == ctrl.scene["room"]["room_y_bearing_deg"])
real = json.loads(SCENE.read_text())
check("real scene.json untouched", real["openings"][wi]["width"] != width)

# render the edited room
out = Path(args.out) if args.out else ROOM / "usd" / "renders"
out.mkdir(parents=True, exist_ok=True)
harness.render("/World/Cameras/Overview", out / "live_edit_test.png", warmup=30)

# Reload drops unsaved edits, also a luminaire moved in the viewport
ctrl.reload()
pump(3)
x0 = usd_scene.planar_pose(stage.GetPrimAtPath(f"/World/Lights/{L0}"))[0]
check("reload puts a moved luminaire back", abs(x0 - real["lights"][0]["center"][0]) < 1e-4,
      f"x {x0:.3f}, scene.json {real['lights'][0]['center'][0]:.3f}")
harness.finish(out / "test_twin_control.json")
