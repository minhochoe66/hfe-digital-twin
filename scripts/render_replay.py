"""Render the twin replaying recorded sessions, frame by frame, for videos (scripts/make_videos.py).

    ./isaac_python.sh scripts/render_replay.py <session id> [...] [--fps 15] [--size 960x540]
    ./isaac_python.sh scripts/render_replay.py --empty [--size 1280x720]      # the empty twin through the webcam
    ./isaac_python.sh scripts/render_replay.py <id> --light sun_right --views fixed --size 640x360

Each session is loaded in the "Webcam Skeleton" panel's player (posture analysis, joints coloured by load
level, path and event pins), and every 1/fps seconds of the recording the replayed skeleton is rendered from
the calibrated webcam (/World/Cameras/Webcam) and from a camera gliding after the person, lit by the luminaires only
(the sessions were recorded at night). The linear HDR render is exposed
once per session from the webcam view (its median luminance to mid-grey; the same lights, so the same exposure
for both views) and tone-mapped, so a dim room still reads. Frames go to
rooms/<room>/results/videos/frames/<id>/{webcam,follow}/<n>.jpg with times.json (recording time of each).

--light replays the same recording under other lighting (LIGHTS: night as recorded, warm 2700 K, an extra
luminaire over where the person typed, day, the windows turned south with the sun from the left or the right)
into frames/<id>/<light>/; --views fixed adds a still camera that sees the luminaire, the windows and the floor
(the one of scripts/render_whatif.py), where the luminaires' emitting faces are visible.
"""

import argparse
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("sessions", nargs="*")
ap.add_argument("--fps", type=float, default=15.0)
ap.add_argument("--size", default="960x540")
ap.add_argument("--subframes", type=int, default=4, help="RTX subframes per rendered frame")
ap.add_argument("--port", type=int, default=9873, help="UDP port of the extension (not 9870: a running Isaac Sim)")
ap.add_argument("--light", default=None, help="lighting condition (see LIGHTS); default: night as recorded")
ap.add_argument("--views", nargs="+", default=["webcam", "follow"], choices=["webcam", "follow", "fixed"])
ap.add_argument("--exposure", type=float, default=None,
                help="fixed exposure (from another run's times.json), so conditions compare in brightness")
ap.add_argument("--eye", type=float, nargs=3, default=(3.3, 0.4, 1.7), help="fixed view")
ap.add_argument("--target", type=float, nargs=3, default=(1.4, 3.3, 1.2), help="fixed view")
ap.add_argument("--hfov", type=float, default=95.0, help="fixed view")
ap.add_argument("--empty", action="store_true",
                help="render the empty twin from calib/camera.json to results/calibration/twin_webcam_view.jpg")
args = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import carb.settings  # noqa: E402
import numpy as np  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, Usd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hfetwin import ROOM, load_scene, log, occupant, photometry, room, usd_scene  # noqa: E402

carb.settings.get_settings().set("/exts/twin.mocap/port", args.port)
manager = omni.kit.app.get_app().get_extension_manager()
manager.add_path(str(ROOT / "exts"))
manager.set_extension_enabled_immediate("twin.control", True)          # opens room_twin.usd
manager.set_extension_enabled_immediate("twin.mocap", True)
import twin.control as tc  # noqa: E402
import twin.mocap as tm  # noqa: E402
from twin.mocap import rig  # noqa: E402

FOLLOW, FIXED = "/World/Cameras/RenderFollow", "/World/Cameras/RenderFixed"


def _sun(hour):
    return lambda s: (s["daylight"].update(enabled=True), usd_scene.turn(s, 180.0, hour))   # window wall facing south


LIGHTS = {  # name: (label, edit of scene.json)
    "night": ("night, as recorded (luminaire 4000 lm, 5000 K)", lambda s: s["daylight"].update(enabled=False)),
    "night_warm": ("night, warm 2700 K",
                   lambda s: (s["daylight"].update(enabled=False), usd_scene.set_lights(s, cct=2700.0))),
    "night_desk_lamp": ("night, extra luminaire over the desk",
                        lambda s: (s["daylight"].update(enabled=False),
                                   usd_scene.add_luminaire(s, occupant.work_position(s)[1]))),
    "day": ("day, sky through the north-facing windows", lambda s: s["daylight"].update(enabled=True)),
    "sun_left": ("windows facing south, 10:00: sun from the left", _sun(10)),
    "sun_right": ("windows facing south, 15:00: sun from the right", _sun(15)),
}


def light_up(ctrl, stage, name):
    """The open stage lit as LIGHTS[name]. The edit goes into the Digital Twin panel's own scene (in memory;
    scene.json is not saved), else its pending rebuilds would put the original light back."""
    ctrl.flush()                                                      # what the panel had queued (daylight at start)
    LIGHTS[name][1](ctrl.scene)
    ctrl.dirty.add("daylight")
    ctrl.flush()
    usd_scene.build_lights(stage, ctrl.scene, usd_scene.ensure_materials(stage, ctrl.scene))
    usd_scene.show_emitters(stage, ctrl.scene)                        # emitting faces visible in the fixed view


def fixed_camera(stage, size):
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        usd_scene.camera(stage, FIXED, usd_scene.look_at(np.array(args.eye), np.array(args.target)),
                         usd_scene.focal_for(args.hfov), aspect=size[1] / size[0])


def mid_grey(hdr):
    """Exposure that brings the median luminance to mid-grey."""
    return 0.22 / max(float(np.percentile(photometry.luminance(hdr), 50)), 1e-6)


def pump(n=1):
    for _ in range(n):
        app.update()


class Follower:
    """A camera (session layer) 2.4 m from the person on the room-centre side: the point it looks at and the
    direction it looks from are smoothed, so it neither shakes with the pose nor swings when the person passes
    the centre, and it never ends up too close."""

    def __init__(self, stage, centre):
        self.stage, self.centre, self.target, self.dir = stage, np.asarray(centre, float), None, None
        with Usd.EditContext(stage, stage.GetSessionLayer()):                # defined again for every session
            self.op = usd_scene.camera(stage, FOLLOW, Gf.Matrix4d(1.0), 13.0)

    def update(self, pelvis):
        if np.isfinite(pelvis).all():
            self.target = pelvis.copy() if self.target is None else 0.85 * self.target + 0.15 * pelvis
        if self.target is None:
            return
        d = self.centre - self.target[:2]
        if np.linalg.norm(d) > 0.3:
            d = d / np.linalg.norm(d)
        else:                                                         # near the centre: keep the last direction
            d = self.dir if self.dir is not None else np.array([0.0, 1.0])
        self.dir = d if self.dir is None else (0.93 * self.dir + 0.07 * d) / np.linalg.norm(0.93 * self.dir + 0.07 * d)
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            self.op.Set(usd_scene.look_at(np.r_[self.target[:2] + 2.4 * self.dir, 1.75], np.r_[self.target[:2], 0.85]))


def main():
    for _ in range(3000):
        pump()
        ext = tc.get_instance()
        if ext and ext.ctrl.stage_is_twin() and omni.usd.get_context().get_stage_loading_status()[2] == 0:
            break
    stage = omni.usd.get_context().get_stage()
    mocap = tm.get_instance()
    mocap.set_color_by_risk(True)
    mocap.overlays.show_events = False                                # event pins hide the person in close-ups
    centre = room.polygon(load_scene()).mean(0)
    if args.light:                                                    # in this process only; scene.json is not saved
        light_up(tc.get_instance().ctrl, stage, args.light)
    else:
        ctrl = tc.get_instance().ctrl
        ctrl.set_daylight(enabled=False)
        ctrl.flush()
    rep.orchestrator.set_capture_on_play(False)
    carb.settings.get_settings().set("rtx/post/dlss/execMode", 2)
    size = tuple(map(int, args.size.lower().split("x")))
    pump(5)
    if args.empty:                                                    # for calibration_figure.py --twin
        rig.set_webcam_camera(stage)
        pump(3)
        rp = rep.create.render_product(rig.WEBCAM, size)
        annot = rep.AnnotatorRegistry.get_annotator("HdrColor")
        annot.attach(rp)
        for _ in range(3):
            rep.orchestrator.step(rt_subframes=max(args.subframes, 16))
        hdr = np.asarray(annot.get_data(), np.float32)
        out = ROOM / "results" / "calibration"
        out.mkdir(parents=True, exist_ok=True)
        Image.fromarray(photometry.tonemap(hdr, mid_grey(hdr), 4.0)).save(out / "twin_webcam_view.jpg", quality=92)
        log(f"[render] empty twin through the webcam -> {out / 'twin_webcam_view.jpg'}")
    for name in args.sessions:
        mocap.load_session(name)
        pump(3)
        p = mocap.player
        out = ROOM / "results" / "videos" / "frames" / name / (args.light or "")
        follower = Follower(stage, centre)
        first = next((q for q in p.session.pelvis if np.isfinite(q).all()), None)
        if first is not None:
            follower.update(first)
        if "fixed" in args.views:
            fixed_camera(stage, size)
        cams = {k: v for k, v in (("webcam", rig.WEBCAM), ("follow", FOLLOW), ("fixed", FIXED)) if k in args.views}
        products, annots = {}, {}
        for key, path in cams.items():
            (out / key).mkdir(parents=True, exist_ok=True)
            products[key] = rep.create.render_product(path, size)
            annots[key] = rep.AnnotatorRegistry.get_annotator("HdrColor")
            annots[key].attach(products[key])
        times = np.arange(0.0, p.duration, 1.0 / args.fps)
        exposure = args.exposure
        for i, t in enumerate(times):
            mocap.seek(float(t), pause=True)
            follower.update(p.session.pelvis[p.index])
            pump(1)
            rep.orchestrator.step(rt_subframes=args.subframes)
            for key in cams:                                          # webcam first: it sets the exposure
                hdr = np.asarray(annots[key].get_data(), np.float32)
                if exposure is None:                                  # fixed for the session: no flicker
                    exposure = mid_grey(hdr)
                Image.fromarray(photometry.tonemap(hdr, exposure, 4.0)).save(out / key / f"{i:05d}.jpg", quality=90)
            if i % 150 == 0:
                log(f"[render] {name}: {i}/{len(times)} frames")
        (out / "times.json").write_text(json.dumps({"fps": args.fps, "t": times.round(4).tolist(), "size": list(size),
                                                    "light": args.light, "label": LIGHTS[args.light][0] if args.light else None,
                                                    "exposure": exposure}))
        for key in cams:                                              # two annotators of one type share nodes:
            for release in (annots[key].detach, products[key].destroy):   # the second detach can fail
                try:
                    release()
                except Exception:
                    pass
        log(f"[render] {name}: {len(times)} frames x {len(cams)} views -> {out}")
    app.close()


try:
    main()
except Exception as exc:                                              # an uncaught error would hang Kit
    import traceback
    log("[render] FAILED: " + "".join(traceback.format_exception(exc)))
    app.close()
