"""Same viewpoint, different light: renders of the twin that show what can be changed (for slides).

    ./isaac_python.sh scripts/render_whatif.py [--spp 512] [--size 1600x900]

Path traced (and denoised) from one camera that sees the luminaire, the windows and the floor in front of them:
    luminaire  size (small / as scanned / large, same luminous flux), output (2000 / 4000 / 8000 lm) and colour
               (2700 / 5000 / 6500 K), at night with one exposure for all, so brightness and colour differences
               are what the light does
    daylight   day (sky through the windows as the room is oriented), night, and the room turned so that the
               windows face south with the sun coming in from the left (10:00) and from the right (15:00); one
               exposure for the daylight views, the night view exposed on its own (its offset in EV is labelled)
Writes rooms/<room>/results/lighting/whatif_views/<name>.png and the grids whatif_luminaire.png and
whatif_daylight.png. The stage file is not modified.
"""

import argparse
import copy
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--spp", type=int, default=512)
ap.add_argument("--size", default="1600x900")
ap.add_argument("--eye", type=float, nargs=3, default=(3.3, 0.4, 1.7))
ap.add_argument("--target", type=float, nargs=3, default=(1.4, 3.3, 1.2))
ap.add_argument("--hfov", type=float, default=95.0)
args = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import carb.settings  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hfetwin import ROOM, STAGE, load_scene, log, photometry, usd_scene  # noqa: E402
from hfetwin.report import INK, SURFACE  # noqa: E402

CAMERA = "/World/Cameras/WhatIf"


def apply(stage, scene):
    """Rebuild what a condition changes, with the emitting faces visible so a luminaire's size and colour show."""
    usd_scene.apply_lighting(stage, scene, emitters_visible=True)
    for _ in range(5):
        app.update()


async def render_hdr(size, spp):
    """Linear RGB of the what-if camera, path traced with the denoiser on (for viewing, not for measuring)."""
    with photometry._Settings(spp) as pt:
        carb.settings.get_settings().set("/rtx/pathtracing/optixDenoiser/enabled", True)
        d = await photometry._render(CAMERA, size, ["HdrColor"], pt.frames)
    return d["HdrColor"][..., :3].astype(np.float32)


def conditions(base):
    """[(group, file name, label, scene)]."""
    night = copy.deepcopy(base)
    night["daylight"]["enabled"] = False

    def lum(**fields):
        s = copy.deepcopy(night)
        usd_scene.set_lights(s, **fields)
        return s

    w, h = base["lights"][0]["size"]
    flux = base["lights"][0]["lumen"]
    cct = base["lights"][0]["cct"]
    out = [("luminaire", "size_small", f"size {w / 2:g} x {h / 2:g} m ({flux:.0f} lm)", lum(size=[w / 2, h / 2])),
           ("luminaire", "default", f"as scanned: {w:g} x {h:g} m, {flux:.0f} lm, {cct:.0f} K", night),
           ("luminaire", "size_large", f"size {2 * w:g} x {2 * h:g} m ({flux:.0f} lm)", lum(size=[2 * w, 2 * h])),
           ("luminaire", "flux_2000", "output 2000 lm", lum(lumen=2000.0)),
           ("luminaire", "default", f"output {flux:.0f} lm", night),
           ("luminaire", "flux_8000", "output 8000 lm", lum(lumen=8000.0)),
           ("luminaire", "cct_2700", "colour 2700 K (warm)", lum(cct=2700.0)),
           ("luminaire", "default", f"colour {cct:.0f} K", night),
           ("luminaire", "cct_6500", "colour 6500 K (cool)", lum(cct=6500.0))]

    def sunny(hour):
        s = copy.deepcopy(base)
        usd_scene.turn(s, 180.0, hour)                             # window wall facing south
        return s

    out += [("daylight", "day", "day: sky through the north-facing windows", copy.deepcopy(base)),
            ("daylight", "default", "night: luminaire only", night),
            ("daylight", "sun_left", "windows facing south, 10:00: sun from the left", sunny(10)),
            ("daylight", "sun_right", "windows facing south, 15:00: sun from the right", sunny(15))]
    return out


def grid(images, labels, path, title, cols):
    rows = int(np.ceil(len(images) / cols))
    h, w = images[0].shape[:2]
    fig, axes = plt.subplots(rows, cols, figsize=(5.6 * cols, 5.6 * h / w * rows + 0.5 * rows + 0.4),
                             facecolor=SURFACE, squeeze=False)
    for ax, im, lab in zip(axes.ravel(), images, labels):
        ax.imshow(im)
        ax.set_axis_off()
        ax.set_title(lab, fontsize=10, color=INK, loc="left")
    for ax in axes.ravel()[len(images):]:
        ax.axis("off")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=110, facecolor=SURFACE)
    plt.close(fig)


def main():
    ctx = omni.usd.get_context()
    ctx.open_stage(str(STAGE))
    for _ in range(20):
        app.update()
    while ctx.get_stage_loading_status()[2] > 0:
        app.update()
    stage = ctx.get_stage()
    size = tuple(map(int, args.size.lower().split("x")))
    usd_scene.camera(stage, CAMERA, usd_scene.look_at(np.array(args.eye), np.array(args.target)),
                     usd_scene.focal_for(args.hfov), aspect=size[1] / size[0])
    out = ROOM / "results" / "lighting" / "whatif_views"
    out.mkdir(parents=True, exist_ok=True)
    base = load_scene()
    hdr, meta = {}, {}
    for group, name, label, scene in conditions(base):
        if name in hdr:
            continue
        apply(stage, scene)
        hdr[name] = photometry.run(render_hdr(size, args.spp), app)
        meta[name] = label
        log(f"[whatif] {name}: {label}")
    apply(stage, base)
    lum = {k: photometry.luminance(v) for k, v in hdr.items()}
    exposure = {"luminaire": 0.18 / float(np.median(lum["default"])), "daylight": 0.18 / float(np.median(lum["day"]))}
    night_ev = float(np.log2(exposure["luminaire"] / exposure["daylight"]))
    groups = {"luminaire": [], "daylight": []}
    for group, name, label, scene in conditions(base):
        e = exposure[group] if not (group == "daylight" and name == "default") else exposure["luminaire"]
        img = photometry.tonemap(hdr[name], e, 6.0)
        file = f"{group}_{name}.png"
        Image.fromarray(img).save(out / file)
        if group == "daylight" and name == "default":
            label = f"{label} (exposure +{night_ev:.1f} EV)"
        groups[group].append((img, label))
    grid([g[0] for g in groups["luminaire"]], [g[1] for g in groups["luminaire"]], out.parent / "whatif_luminaire.png",
         "Same view, changed luminaire: size (row 1), output (row 2), colour (row 3); night, one exposure", 3)
    grid([g[0] for g in groups["daylight"]], [g[1] for g in groups["daylight"]], out.parent / "whatif_daylight.png",
         "Same view, changed daylight: day and night, sun from the left and from the right", 2)
    (out / "conditions.json").write_text(json.dumps({"camera": {"eye": list(args.eye), "target": list(args.target),
                                                                "hfov_deg": args.hfov}, "spp": args.spp,
                                                     "exposure": exposure, "night_ev": night_ev, "labels": meta}, indent=1))
    log(f"[whatif] wrote {out} and {out.parent}/whatif_luminaire.png, whatif_daylight.png")
    app.close()


try:
    main()
except Exception as exc:
    import traceback
    log("[whatif] FAILED: " + "".join(traceback.format_exception(exc)))
    app.close()
