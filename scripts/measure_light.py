"""Lighting measurement in the twin (Isaac Sim): calibration, work-plane illuminance, what-if variants.

    ./isaac_python.sh scripts/measure_light.py --calibrate     # render units vs analytic cases -> calib/photometry.json
    ./isaac_python.sh scripts/measure_light.py                 # the twin as defined in scene/scene.json
    ./isaac_python.sh scripts/measure_light.py --variants      # ... and conditions that cannot be tried in the real room

Each condition is built on the open stage with the same code as the Digital Twin panel (hfetwin.usd_scene) and
measured with hfetwin.photometry: illuminance on a grid at the work-plane height (scene sensors.height), on the
desk where the occupant actually worked, and the luminance seen from their eyes. The work position comes from
the webcam sessions (pelvis and hands while annotated "type"), else from the chair nearest a desk. Writes
rooms/<room>/results/lighting/<condition>/ (illuminance.csv, .png, luminance.png, summary.json) and, with
--variants, variants.csv and variants.png there.
"""

import argparse
import copy
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--calibrate", action="store_true", help="measure the render-unit constant first")
ap.add_argument("--variants", action="store_true", help="also measure the what-if variants")
ap.add_argument("--spp", type=int, default=256, help="path-tracing samples per pixel per subframe")
ap.add_argument("--spacing", type=float, default=0.25, help="grid spacing [m]")
ap.add_argument("--webcam-view", action="store_true",
                help="also render the luminance the twin shows through the calibrated webcam at night "
                     "(webcam_view_night.npy, for scripts/compare_luminance.py)")
args = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import numpy as np  # noqa: E402
import omni.usd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hfetwin import CAMERA, ROOM, STAGE, camera, load_scene, log, occupant, photometry, report, room, session, usd_scene  # noqa: E402


def variants(base, task):
    """What-if conditions: {name: scene}."""
    out = {"baseline": base}

    def edit(fn):
        s = copy.deepcopy(base)
        fn(s)
        return s

    def wider(s):
        w = next(o for o in s["openings"] if o["type"] == "window")
        length = room.wall_lengths(s)[int(w["wall"])]
        w["width"] = min(1.5 * w["width"], length - w["offset"] - 0.05)

    out["night (lights only)"] = edit(lambda s: s["daylight"].update(enabled=False))
    out["night + luminaire over the desk"] = edit(lambda s: (s["daylight"].update(enabled=False),
                                                             usd_scene.add_luminaire(s, task)))
    out["lights off (daylight)"] = edit(lambda s: usd_scene.set_lights(s, on=False))
    if any(o["type"] == "window" for o in base["openings"]):
        out["window x1.5"] = edit(wider)
        out["windows facing south, noon"] = edit(lambda s: usd_scene.turn(s, 180.0))     # bearing of the window wall
        out["windows facing south, winter 09:00"] = edit(lambda s: usd_scene.turn(s, 180.0, 9, 1))
        out["windows facing west, 16:00"] = edit(lambda s: usd_scene.turn(s, 270.0, 16))
    out["warm 3000 K (same lux, other colour)"] = edit(lambda s: usd_scene.set_lights(s, cct=3000.0))
    return out


def apply(stage, scene):
    usd_scene.apply_lighting(stage, scene)
    for _ in range(5):
        app.update()


def eye_camera(stage, seat, task, desk_height):
    """/World/Cameras/Eye: the seated occupant's eyes (1.18 m above the floor over the seat), looking at the task."""
    usd_scene.camera(stage, "/World/Cameras/Eye", usd_scene.look_at(np.r_[seat, 1.18], np.r_[task, desk_height]),
                     9.0, near=0.02)                  # about 100 deg horizontal field of view
    return "/World/Cameras/Eye"


ctx = omni.usd.get_context()
ctx.open_stage(str(STAGE))
for _ in range(20):
    app.update()
while ctx.get_stage_loading_status()[2] > 0:
    app.update()
stage = ctx.get_stage()
out = ROOM / "results" / "lighting"
out.mkdir(parents=True, exist_ok=True)

if args.calibrate or not photometry.CALIBRATION.exists():
    cal = photometry.run(photometry.calibrate(stage), app)
    photometry.CALIBRATION.write_text(json.dumps(cal, indent=1))
    c = cal["checks"]
    log(f"[light] calibration: {cal['hdr_per_nit']:.4e} HdrColor per cd/m^2; rect light {c['rect_error_pct']:+.1f}%, "
        f"sun {c['sun_error_pct']:+.1f}% against the analytic illuminance -> {photometry.CALIBRATION}")
cal = photometry.load_calibration()

base = load_scene()
seat, task, desk_height, source = occupant.work_position(base)
log(f"[light] work position from {source}: seat ({seat[0]:.2f}, {seat[1]:.2f}), task ({task[0]:.2f}, {task[1]:.2f}) "
    f"on a desk {desk_height:.2f} m high")
task_pts = task + 0.1 * np.stack(np.meshgrid([-1, 0, 1], [-1, 0, 1]), -1).reshape(-1, 2)      # 3 x 3, 10 cm apart
conditions = variants(base, task) if args.variants else {"baseline": base}
results, rows = {}, []
for name, scene in conditions.items():
    apply(stage, scene)
    m = photometry.run(photometry.illuminance(stage, scene, spacing=args.spacing, spp=args.spp, calibration=cal), app)
    L = photometry.run(photometry.luminance_image(eye_camera(stage, seat, task, desk_height), spp=args.spp,
                                                  calibration=cal), app)
    T = photometry.run(photometry.illuminance(stage, scene, height=desk_height + 0.01, spp=args.spp, calibration=cal,
                                              points=task_pts), app)
    folder = out / name.replace(" ", "_").replace("(", "").replace(")", "").replace(".", "")
    folder.mkdir(parents=True, exist_ok=True)
    session.write_table(folder / "illuminance.csv", {"x": m["points"][:, 0], "y": m["points"][:, 1], "lux": m["E"]}, "{:.2f}")
    report.illuminance_figure(scene, {**m, "task": task}, folder / "illuminance.png",
                              f"Work-plane illuminance: {name}")
    report.luminance_figure(L, folder / "luminance.png", f"Luminance from the desk ({name})")
    summary = {**m["stats"], "task_lux": float(np.nanmean(T["E"])), "task_xy": np.round(task, 3).tolist(),
               "task_source": source, "eye_luminance_mean": float(np.nanmean(L)),
               "eye_luminance_p95": float(np.nanpercentile(L, 95)), "eye_luminance_max": float(np.nanmax(L)), "spp": args.spp}
    (folder / "summary.json").write_text(json.dumps(summary, indent=1))
    results[name] = {**m, "scene": scene, "task": task, "task_lux": summary["task_lux"]}
    rows.append({"condition": name, **{k: round(v, 3) if isinstance(v, float) else v for k, v in summary.items()}})
    log(f"[light] {name:24s} E mean {m['stats']['E_mean_lux']:7.0f} lx  min {m['stats']['E_min_lux']:6.0f}  "
        f"max {m['stats']['E_max_lux']:7.0f}  U0 {m['stats']['U0']:.2f}  >=500 lx {m['stats']['share_500lux_pct']:5.1f}%  "
        f"task {summary['task_lux']:6.0f} lx  eye luminance mean {summary['eye_luminance_mean']:6.0f} cd/m2")
if args.webcam_view:                                  # the real room was captured at night with the lights on
    night = copy.deepcopy(base)
    night["daylight"]["enabled"] = False
    apply(stage, night)
    view = usd_scene.webcam_camera(stage, camera.load(CAMERA), night)
    Lw = photometry.run(photometry.luminance_image(view, size=(960, 540), spp=args.spp, calibration=cal), app)
    np.save(out / "webcam_view_night.npy", Lw.astype(np.float32))
    log(f"[light] twin through the webcam at night: median {np.nanmedian(Lw):.1f} cd/m2 -> {out / 'webcam_view_night.npy'}")
apply(stage, base)                                    # leave the stage as scene.json defines it (not saved)
if args.variants:
    session.write_table(out / "variants.csv", {k: [r[k] for r in rows] for k in rows[0]}, "{:.3f}")
    report.variants_figure(results, out / "variants.png")
log(f"[light] wrote {out}")
app.close()
