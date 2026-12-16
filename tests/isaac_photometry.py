"""Headless check of the lighting measurement (hfetwin.photometry) and its Digital Twin panel button.

1. render units: the calibration reproduces analytic illuminance (rect light, sun) and leaves the stage as it was
2. the panel's measurement: plausible work-plane illuminance, the map drawn in the session layer, files saved
3. twin changes are measured: switching the luminaires off in the panel lowers the illuminance, and
   daylight-only + luminaires-only adds up to both (light is linear)
Renders the light map into usd/renders/light_map.png. calib/photometry.json is only written if missing.

    ./isaac_python.sh tests/isaac_photometry.py 
"""

import argparse
import json
import shutil
from pathlib import Path

import isaac_harness as harness
from isaac_harness import check

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", default=None, help="default: rooms/<room>/usd/renders")
ap.add_argument("--spp", type=int, default=64)
args = ap.parse_args()

stage = harness.start("twin.control")          # opens room_twin.usd

import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
from pxr import Usd  # noqa: E402

from hfetwin import ROOM, photometry  # noqa: E402
import twin.control as tc  # noqa: E402

ctrl = tc.get_instance().ctrl
out = Path(args.out) if args.out else ROOM / "usd" / "renders"
out.mkdir(parents=True, exist_ok=True)
made = []


def prims():
    return sorted(str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath("/World")))


def measure():
    result, folder = photometry.run(ctrl.measure_light(spp=args.spp), harness.app)
    made.append(folder)
    return result


try:
    before = prims()
    cal = photometry.run(photometry.calibrate(stage), harness.app)
    c = cal["checks"]
    check("calibration reproduces analytic illuminance", abs(c["rect_error_pct"]) < 5 and abs(c["sun_error_pct"]) < 5,
          f"{cal['hdr_per_nit']:.4e} HdrColor per cd/m^2; rect light {c['rect_error_pct']:+.1f}%, sun {c['sun_error_pct']:+.1f}%")
    after = prims()
    check("calibration leaves the stage as it was", after == before,
          f"added {sorted(set(after) - set(before))[:5]}, removed {sorted(set(before) - set(after))[:5]}")
    if not photometry.CALIBRATION.exists():
        photometry.CALIBRATION.write_text(json.dumps(cal, indent=1))

    both = measure()
    st = both["stats"]
    check("panel measurement: plausible work-plane illuminance", 100 < st["E_mean_lux"] < 5000 and st["points"] > 100,
          f"mean {st['E_mean_lux']:.0f} lx, min {st['E_min_lux']:.0f}, max {st['E_max_lux']:.0f}, U0 {st['U0']:.2f}, "
          f"{st['points']} points")
    check("light map drawn in the session layer only, results saved",
          stage.GetPrimAtPath(photometry.LIGHT_MAP).IsValid() and stage.GetRootLayer().GetPrimAtPath(photometry.LIGHT_MAP)
          is None and (made[-1] / "illuminance.png").exists() and not stage.GetPrimAtPath(photometry.METER).IsValid())

    rep.orchestrator.set_capture_on_play(False)
    harness.render("/World/Cameras/Overview", out / "light_map.png")

    for L in ctrl.scene["lights"]:                                   # the panel's luminaire switches
        ctrl.set_light(L["name"], on=False)
    day = measure()
    check("luminaires switched off in the panel: less light",
          day["stats"]["E_mean_lux"] < 0.98 * st["E_mean_lux"], f"mean {st['E_mean_lux']:.0f} -> {day['stats']['E_mean_lux']:.0f} lx")
    for L in ctrl.scene["lights"]:
        ctrl.set_light(L["name"], on=True)
    ctrl.set_daylight(enabled=False)
    harness.pump(5)
    night = measure()
    ctrl.set_daylight(enabled=True)
    ok = np.isfinite(both["E"]) & np.isfinite(day["E"]) & np.isfinite(night["E"])
    err = np.abs(day["E"][ok] + night["E"][ok] - both["E"][ok]) / both["E"][ok]
    check("daylight-only + luminaires-only = both (linearity)", np.median(err) < 0.05,
          f"median deviation {100 * np.median(err):.1f}%, 90th percentile {100 * np.percentile(err, 90):.1f}% "
          f"({args.spp} samples per pixel)")
except Exception as exc:
    import traceback
    check("no exception", False, "".join(traceback.format_exception(exc))[-800:])
finally:
    ctrl.clear_light_map()
    for d in made:
        shutil.rmtree(d, ignore_errors=True)

harness.finish(out / "test_twin_photometry.json")
