"""Headless check of replay, posture analysis and twin changes in the twin.mocap extension.

Records a virtual-occupant session, loads it in the "Webcam Skeleton" panel and checks that the replayed
skeleton matches the recording frame by frame, that joints are coloured by their load level at an
overload event, that the path / event-pin overlays live only in the session layer, and that the twin
can be changed afterwards: moving a cabinet in the stage re-locates the analysis, and the virtual
occupant re-simulated in the changed twin takes a different path. Renders what the panel shows into
usd/renders/replay_*.png. The test sessions are deleted again; room_twin.usd is not modified.

    ./isaac_python.sh tests/isaac_replay.py 
"""

import argparse
import shutil
from pathlib import Path

import isaac_harness as harness
from isaac_harness import check, pump

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", default=None, help="default: rooms/<room>/usd/renders")
ap.add_argument("--port", type=int, default=9872, help="test port, so a running Isaac Sim on 9870 does not interfere")
args = ap.parse_args()

stage = harness.start("twin.control", "twin.mocap", port=args.port)          # twin.control opens room_twin.usd

import carb.settings  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
from pxr import Gf, Usd, UsdGeom  # noqa: E402

from hfetwin import ROOM, RECORDINGS, body, load_scene, occupant, room  # noqa: E402
import twin.mocap as tm  # noqa: E402
from twin.mocap import rig  # noqa: E402

mocap = tm.get_instance()
made = []
out = Path(args.out) if args.out else ROOM / "usd" / "renders"
out.mkdir(parents=True, exist_ok=True)
rep.orchestrator.set_capture_on_play(False)
carb.settings.get_settings().set("rtx/post/dlss/execMode", 2)


def color(part):
    return tuple(UsdGeom.Gprim(stage.GetPrimAtPath(f"{rig.HUMAN}/Person_0/{part}")).GetDisplayColorAttr().Get()[0])


def joint(name):
    m = UsdGeom.Xformable(stage.GetPrimAtPath(f"{rig.HUMAN}/Person_0/{name}")).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default())
    return np.array(m.ExtractTranslation())


def free_spot(name):
    """Open floor for an object, at least 1.5 m from where it is, where the occupant's routine still runs
    through (no notes about unreachable targets)."""
    scene = load_scene()
    o = next(o for o in scene["objects"] if o["name"] == name)
    F = room.Furniture({**scene, "objects": [x for x in scene["objects"] if x["name"] != name]})
    free = F.walkable(max(o["size"][:2]) / 2 + 0.5)
    for xy in sorted(F.cells[free], key=lambda c: -np.linalg.norm(c - o["pos"][:2])):
        if np.linalg.norm(xy - o["pos"][:2]) > 1.5:
            moved = {**scene, "objects": [dict(x, pos=[*xy, 0.0]) if x["name"] == name else x for x in scene["objects"]]}
            if not occupant.routine(room.Furniture(moved), moved)["notes"]:
                return xy
    raise RuntimeError(f"no open spot for {name}")


def main():
    global op, home
    # record a virtual session and load it ----------------------------------------------------
    sim = occupant.simulate(load_scene())
    name = "_isaac_replay_test"
    occupant.save(sim, RECORDINGS / name)
    made.append(RECORDINGS / name)
    mocap.win.rebuild()
    mocap.load_session(name)
    pump(3)
    p = mocap.player
    events = p.analysis["events"]
    check("session loaded with its analysis", p is not None and p.name == name and len(events) >= 4,
          f"{p.duration:.0f} s, {len(events)} overload events: " + ", ".join(f"{e['region']}@{e['start']:.0f}s" for e in events))
    check("replay controls built in the panel", mocap.win._slider is not None and mocap.win._now is not None)
    paths = [str(q.GetPath()) for q in Usd.PrimRange(stage.GetPrimAtPath(rig.OVERLAY))] if stage.GetPrimAtPath(rig.OVERLAY) else []
    check("path and event pins drawn, only in the session layer",
          f"{rig.OVERLAY}/Path" in paths and sum(q.endswith("/Disc") for q in paths) == len(events)
          and stage.GetRootLayer().GetPrimAtPath(rig.OVERLAY) is None, f"{len(paths)} overlay prims")

    # the replayed skeleton is the recording ------------------------------------------------------
    errs = []
    for t in np.linspace(1.0, p.duration - 1.0, 12):
        mocap.seek(t, pause=True)
        pump(2)
        pts = body.named_points(p.session.P[p.index])
        errs.append(max(np.linalg.norm(joint(n) - pts[n]) for n in ("head", "r_wrist", "l_ankle")))
    check("replayed skeleton follows the recording", max(errs) < 1e-3, f"worst joint offset {1000 * max(errs):.2f} mm")
    t0 = p.time
    mocap.toggle_play()
    for _ in range(30):
        pump()
    mocap.toggle_play()
    check("play advances the cursor", p.time > t0, f"{t0:.2f} -> {p.time:.2f} s")

    # overload events in the twin: jump, colour, render ------------------------------------------------
    PART = {"trunk": "pelvis__neck", "neck": "neck__head", "upper_arm_l": "l_shoulder__l_elbow",
            "upper_arm_r": "r_shoulder__r_elbow", "legs": "l_knee__l_ankle"}
    red = [rig.LEVEL[2], tuple(rig.DIM * c for c in rig.LEVEL[2])]            # seen / not seen by the camera
    for e in events:
        mocap.seek(e["t_peak"], pause=True)
        pump(3)
        c = color(PART[e["region"]])
        check(f"event {e['region']} at {e['t_peak']:.1f} s: joint drawn red", any(np.allclose(c, r, atol=1e-3) for r in red),
              f"{PART[e['region']]} {np.round(c, 3)}, near {e['near']}")
        if e["region"] != "upper_arm_l":
            mocap.update_follow()
            harness.render(rig.FOLLOW, out / f"replay_event_{e['region']}.png")

    mocap.set_overlay(show_heat=True)
    mocap.set_plan(True)
    pump(3)
    mocap.seek(events[0]["t_peak"], pause=True)
    pump(3)
    harness.render("/World/Cameras/Top", out / "replay_top.png")
    mocap.seek(20.0, pause=True)                                  # typing, seen through the (virtual) webcam
    mocap.load_webcam_camera()
    pump(3)
    harness.render(rig.WEBCAM, out / "replay_webcam_typing.png")

    # change the twin afterwards: move the low cabinet, re-analyse, re-simulate ------------------------
    target = p.session.meta["roles"]["stoop"]                       # what the occupant stooped at
    first = next(e for e in events if e["region"] == "trunk")
    cabinet = stage.GetPrimAtPath(f"/World/Objects/{target}")
    op = next(o for o in UsdGeom.Xformable(cabinet).GetOrderedXformOps() if o.GetOpName() == "xformOp:translate")
    home = op.Get()
    op.Set(Gf.Vec3d(*free_spot(target), home[2]))                 # into open floor that keeps the room passable
    mocap.reanalyze()
    pump(3)
    moved = next(e for e in mocap.player.analysis["events"] if e["region"] == "trunk")
    check("moved cabinet: the same recording is re-located", first["near"] == target and moved["near"] != target,
          f"stoop event near {first['near']} -> {moved['near']}")
    mocap.simulate()
    pump(3)
    made.append(mocap.player.session.path)
    again = next((e for e in mocap.player.analysis["events"] if e["region"] == "trunk"), None)
    shift = np.linalg.norm(np.subtract(again["where"][:2], first["where"][:2])) if again else 0.0
    check("re-simulated in the changed twin: the occupant goes to the cabinet's new place",
          again is not None and again["near"] == target and shift > 0.8,
          f"stoop event moved {shift:.2f} m, now near {again and again['near']}")
    mocap.seek(again["t_peak"] if again else 0.0, pause=True)
    pump(3)
    harness.render("/World/Cameras/Top", out / "replay_top_moved_cabinet.png")



op = home = None
try:
    main()
except Exception as exc:                                     # report, then still clean up and close Kit
    import traceback
    check("no exception", False, "".join(traceback.format_exception(exc))[-600:])
finally:
    if op is not None:
        op.Set(home)
    mocap.set_plan(False)
    mocap.unload()
    pump(3)
    check("back to live: overlays removed", not stage.GetPrimAtPath(rig.OVERLAY).IsValid() and mocap.player is None)
    for d in made:
        shutil.rmtree(d, ignore_errors=True)

harness.finish(out / "test_twin_replay.json")
