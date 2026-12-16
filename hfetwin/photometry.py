"""Illuminance and luminance in the twin, measured with the RTX path tracer (Kit / Isaac Sim).

Units. A light's intensity is luminance in nits (rect lights, the dome) or, for the sun (DistantLight),
illuminance / pi at normal incidence (usd_scene). The path tracer's linear output (HdrColor) is
luminance times a constant set by the tonemapper's exposure (auto exposure must be off).
calibrate() measures that constant against analytic cases: a diffuse plane under a uniform dome of
radiance L receives E = pi L, and under a rectangular source the configuration-factor solution.

Work-plane illuminance. A grid of small horizontal patches (PATCH metres square, about 1 % of the
floor area) at the work-plane height, perfectly diffuse with reflectance RHO (OmniPBR: Lambertian base,
specular off), is rendered from just below the ceiling looking down; a patch's luminance is
L = RHO E / pi, so E = pi L / RHO. The patches cast no shadows and are too small to change the light
they measure (a full measurement plane hidden from secondary rays would be ideal, but RTX then hides
it from the camera as well). Patches that the camera cannot see (inside or under furniture) give NaN.

Luminance. HdrColor from any camera divided by the constant gives cd/m^2 (e.g. the occupant's view).

The measurement edits live in an anonymous sublayer of the session layer that is dropped afterwards,
so the stage is left exactly as it was. The functions are coroutines (Kit's event loop renders while
they wait); headless scripts drive them with run().
"""

import asyncio
import json
import math

import carb.settings
import numpy as np
import omni.replicator.core as rep
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

from . import ROOT, room
from .usd_scene import APERTURE, camera, look_at

CALIBRATION = ROOT / "calib" / "photometry.json"
RHO = 0.5                                       # reflectance of the measurement patches
PATCH = 0.04                                    # patch side [m]
METER = "/World/LightMeter"
EXPOSURE_KEYS = ["/rtx/post/tonemap/filmIso", "/rtx/post/tonemap/fNumber", "/rtx/post/tonemap/exposureTime",
                 "/rtx/post/tonemap/cameraShutter"]
# Unbiased path tracing. Isaac Sim's defaults clamp every sample above 3200 nits (firefly filter) and cache
# lighting; both bias illuminance low here (sky and luminaires are brighter than the clamp) and make it
# depend on the sample count (daylight-only mean 736 / 642 / 586 lx at 64 / 256 / 1024 spp, against a
# converged 1156 lx with them off).
PATH_TRACING = {"/rtx/rendermode": "PathTracing", "/rtx/pathtracing/optixDenoiser/enabled": False,
                "/rtx/pathtracing/fireflyFilter/enabled": False, "/rtx/pathtracing/lightcache/cached/enabled": False,
                "/rtx/pathtracing/cached/enabled": False, "/rtx/pathtracing/nrc/enabled": False,
                "/rtx/pathtracing/adaptiveSampling/enabled": False, "/rtx/pathtracing/maxBounces": 16,
                "/rtx/pathtracing/maxSpecularAndTransmissionBounces": 16, "/rtx/post/histogram/enabled": False,
                "/rtx/pathtracing/fractionalCutoutOpacity": True}                  # glazing (usd_scene)


def luminance(rgb):
    """Photometric luminance of linear Rec.709 RGB."""
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def tonemap(rgb, exposure, white):
    """Linear RGB (extra channels ignored) -> 8-bit sRGB for viewing: exposure, extended Reinhard (white: the
    exposed value shown as white), gamma."""
    x = np.clip(np.asarray(rgb, np.float32)[..., :3], 0, None) * exposure
    y = x * (1 + x / white ** 2) / (1 + x)
    return (255 * np.clip(y, 0, 1) ** (1 / 2.2)).astype(np.uint8)


def run(coro, app):
    """Drive a coroutine from a headless script: Kit's loop advances with app.update()."""
    task = asyncio.ensure_future(coro)
    while not task.done():
        app.update()
    return task.result()


class _Settings:
    """Unbiased path tracing accumulating `spp` samples per pixel, auto exposure off; restores the previous
    settings on exit. Samples per frame are capped by /rtx/pathtracing/clampSpp, so `frames` subframes
    are rendered to reach the total."""

    def __init__(self, spp):
        per_frame = min(int(spp), int(carb.settings.get_settings().get("/rtx/pathtracing/clampSpp") or spp))
        self.frames = int(math.ceil(spp / per_frame)) + 1
        self.values = {**PATH_TRACING, "/rtx/pathtracing/spp": per_frame, "/rtx/pathtracing/totalSpp": int(spp)}

    def __enter__(self):
        s = carb.settings.get_settings()
        self.saved = {k: s.get(k) for k in self.values}
        for k, v in self.values.items():
            s.set(k, v)
        return self

    def __exit__(self, *exc):
        s = carb.settings.get_settings()
        for k, v in self.saved.items():
            if v is not None:
                s.set(k, v)


def exposure_settings():
    s = carb.settings.get_settings()
    return {k: s.get(k) for k in EXPOSURE_KEYS}


async def _render(camera, size, annotators, frames):
    """Path-traced frame(s) of `camera`: {annotator name: array}. Waits a few updates first, so that
    edits made just before (a light switched off) have reached the renderer."""
    import omni.kit.app
    for _ in range(4):
        await omni.kit.app.get_app().next_update_async()
    rp = rep.create.render_product(camera, size)
    annots = {}
    for name in annotators:
        annots[name] = rep.AnnotatorRegistry.get_annotator(name)
        annots[name].attach(rp)
    data = {}
    for _ in range(10):                                   # a new render product can return empty data at first
        await rep.orchestrator.step_async(rt_subframes=frames)
        data = {k: np.asarray(a.get_data()) for k, a in annots.items()}
        if all(d.ndim >= 2 and d.shape[0] > 0 for d in data.values()):
            break
    for a in annots.values():
        a.detach()
    rp.destroy()
    return data


def _diffuse_material(stage, path, rho):
    from .usd_scene import _mdl_material
    F, C = Sdf.ValueTypeNames.Float, Sdf.ValueTypeNames.Color3f
    return _mdl_material(stage, path, "OmniPBR", {"diffuse_color_constant": (C, Gf.Vec3f(rho)), "specular_level": (F, 0.0),
                                                  "metallic_constant": (F, 0.0), "reflection_roughness_constant": (F, 1.0)})


def _patches(stage, path, xy, z, side, rho):
    """One mesh of square diffuse patches centred on xy (N, 2) at height z, casting no shadows."""
    c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * side / 2
    v = np.zeros((4 * len(xy), 3))
    v[:, :2] = (np.asarray(xy, float)[:, None, :] + c).reshape(-1, 2)
    v[:, 2] = z
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(xy), 4, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(4 * len(xy), dtype=np.int32)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr([Gf.Vec3f(*map(float, v.min(0))), Gf.Vec3f(*map(float, v.max(0)))])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(_diffuse_material(stage, f"{path}_Look", rho))
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
    return mesh


def _down_camera(stage, path, centre, height, half_extent, size):
    """Pinhole camera at (centre, height) looking straight down; image right = +X, image up = +Y.
    Returns the plane-size of one pixel per metre of distance (tan of the half angle / half pixels)."""
    camera(stage, path, look_at((centre[0], centre[1], height), (centre[0], centre[1], 0.0), up=(0, 1, 0)),
           APERTURE / 2 / half_extent, aspect=size[1] / size[0], near=0.01)   # half_extent = tan(horizontal half angle)
    return 2 * half_extent / size[0]


class _Scratch:
    """An anonymous sublayer of the session layer for temporary edits, dropped on exit."""

    def __init__(self, stage):
        self.stage = stage

    def __enter__(self):
        self.layer = Sdf.Layer.CreateAnonymous("lightmeter")
        self.stage.GetSessionLayer().subLayerPaths.insert(0, self.layer.identifier)
        self.ctx = Usd.EditContext(self.stage, self.layer)
        self.ctx.__enter__()
        return self

    def __exit__(self, *exc):
        self.ctx.__exit__(*exc)
        self.stage.GetSessionLayer().subLayerPaths.remove(self.layer.identifier)


def load_calibration():
    if not CALIBRATION.exists():
        raise RuntimeError(f"{CALIBRATION} missing: run ./isaac_python.sh scripts/measure_light.py --calibrate")
    cal = json.loads(CALIBRATION.read_text())
    if cal["exposure_settings"] != exposure_settings():
        carb.log_warn(f"[photometry] tonemapper exposure differs from the calibration ({CALIBRATION}); re-calibrate")
    return cal


async def calibrate(stage, spp=512, size=(128, 128)):
    """Render-unit constant (HdrColor per cd/m^2) from a uniform dome, checked against a rect light
    (configuration factor) and a distant light (E = pi * intensity). The stage is left unchanged."""
    out = {}
    with _Scratch(stage), _Settings(spp) as pt:
        root = f"{METER}_Calibration"
        UsdGeom.Xform.Define(stage, root)
        for child in stage.GetPrimAtPath("/World").GetChildren():  # an empty world: only the calibration rig
            if child.GetPath() != Sdf.Path(root) and child.IsA(UsdGeom.Imageable):
                child.SetActive(False)                            # (dropped with the scratch layer)
        _patches(stage, f"{root}/Plane", np.zeros((1, 2)), 0.0, 60.0, RHO)       # one big patch
        _down_camera(stage, f"{root}/Camera", (0.0, 0.0), 5.0, 0.04, size)
        lights = {"dome": UsdLux.DomeLight.Define(stage, f"{root}/Dome"),
                  "sun": UsdLux.DistantLight.Define(stage, f"{root}/Sun"),
                  "rect": UsdLux.RectLight.Define(stage, f"{root}/Rect")}
        for light in lights.values():
            light.CreateIntensityAttr(1000.0)
            light.CreateExposureAttr(0.0)
        lights["sun"].CreateAngleAttr(0.53)
        lights["rect"].AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 1.5))
        lights["rect"].CreateWidthAttr(0.5)
        lights["rect"].CreateHeightAttr(0.5)
        lights["rect"].CreateNormalizeAttr(False)
        X = Y = 0.25 / 1.5                                    # rect half-sides / height
        e_rect = 2000.0 * (X / math.hypot(1, X) * math.atan(Y / math.hypot(1, X)) + Y / math.hypot(1, Y) * math.atan(
            X / math.hypot(1, Y)))
        for name in lights:
            for other, light in lights.items():
                light.GetPrim().SetActive(other == name)
            d = await _render(f"{root}/Camera", size, ["HdrColor"], pt.frames)
            out[name] = float(luminance(d["HdrColor"][..., :3].astype(np.float64)).mean())
    k = out["dome"] / (RHO * 1000.0)                          # HdrColor per cd/m^2
    cal = {"hdr_per_nit": k, "rho": RHO, "exposure_settings": exposure_settings(),
           "checks": {"dome_E_lux": math.pi * out["dome"] / k / RHO, "dome_expected_lux": math.pi * 1000.0,
                      "rect_E_lux": math.pi * out["rect"] / k / RHO, "rect_expected_lux": e_rect,
                      "sun_E_lux": math.pi * out["sun"] / k / RHO, "sun_expected_lux": math.pi * 1000.0}}
    cal["checks"]["rect_error_pct"] = 100 * (cal["checks"]["rect_E_lux"] / e_rect - 1)
    cal["checks"]["sun_error_pct"] = 100 * (cal["checks"]["sun_E_lux"] / (math.pi * 1000.0) - 1)
    return cal


async def illuminance(stage, scene, spacing=0.25, height=None, spp=256, calibration=None, points=None):
    """Work-plane illuminance [lux] at grid points of the room (or at `points` (N, 2)) as it is on the stage.

    Returns {"points": (N, 2), "E": (N,) lux (NaN: inside / under furniture), "height", "spacing", "stats"}.
    """
    cal = calibration or load_calibration()
    height = float(scene["sensors"]["height"] if height is None else height)
    pts = room.sensor_points(scene, spacing) if points is None else np.atleast_2d(np.asarray(points, float))
    P = room.polygon(scene)
    lo, hi = P.min(0) - 0.05, P.max(0) + 0.05
    centre, half = (lo + hi) / 2, (hi - lo).max() / 2
    cam_z = float(scene["room"]["height"]) - 0.12             # under the luminaires' emitters
    n = int(math.ceil(2 * half / (PATCH / 4)))                # >= 4 x 4 pixels per patch
    with _Scratch(stage), _Settings(spp) as pt:
        _patches(stage, f"{METER}/Patches", pts, height, PATCH, RHO)
        _down_camera(stage, f"{METER}/Camera", centre, cam_z, half / (cam_z - height), (n, n))
        d = await _render(f"{METER}/Camera", (n, n), ["HdrColor", "distance_to_image_plane"], pt.frames)
    L = luminance(d["HdrColor"][..., :3].astype(np.float64)) / cal["hdr_per_nit"]
    on_patch = np.abs(d["distance_to_image_plane"].astype(np.float64).reshape(L.shape) - (cam_z - height)) < 0.005
    px = 2 * half / n                                         # pixel size on the work plane
    col = (pts[:, 0] - (centre[0] - half)) / px                # image right = +X, image up = +Y
    row = ((centre[1] + half) - pts[:, 1]) / px
    r = np.arange(-1, 2)                                      # the central 3 x 3 pixels of each patch
    rr = np.clip(np.floor(row)[:, None, None].astype(int) + r[None, :, None], 0, n - 1)
    cc = np.clip(np.floor(col)[:, None, None].astype(int) + r[None, None, :], 0, n - 1)
    seen = on_patch[rr, cc]
    E = np.where(seen.mean((1, 2)) > 0.5, math.pi * np.nanmean(np.where(seen, L[rr, cc], np.nan), axis=(1, 2)) / RHO,
                 np.nan)
    near = room.Furniture(scene)                              # grid points within 10 cm of furniture taller than the
    tall = room.grow(near.height > height, 0.10 / near.cell)  # work plane are not task area (and scans have holes)
    i, j = near._index(pts)
    E = np.where(tall[np.clip(i, 0, near.shape[0] - 1), np.clip(j, 0, near.shape[1] - 1)], np.nan, E)
    ok = np.isfinite(E)
    stats = {"E_mean_lux": float(np.mean(E[ok])), "E_min_lux": float(np.min(E[ok])), "E_max_lux": float(np.max(E[ok])),
             "U0": float(np.min(E[ok]) / np.mean(E[ok])), "points": int(ok.sum()), "spacing_m": spacing,
             "share_500lux_pct": float(100 * np.mean(E[ok] >= 500.0))}
    return {"points": pts, "E": E, "height": height, "spacing": spacing, "stats": stats}


async def luminance_image(camera, size=(640, 360), spp=256, calibration=None):
    """Luminance [cd/m^2] seen by a camera on the stage."""
    cal = calibration or load_calibration()
    with _Settings(spp) as pt:
        d = await _render(camera, size, ["HdrColor"], pt.frames)
    return luminance(d["HdrColor"][..., :3].astype(np.float64)) / cal["hdr_per_nit"]


# ---------------------------------------------------------------- display in the twin

LIGHT_MAP = "/World/LightMap"
_INFERNO = np.array([[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]]) / 255.0


def false_color(E, vmax):
    """sRGB colours of illuminance values on the inferno ramp (0 .. vmax)."""
    u = np.clip(np.asarray(E, float) / vmax, 0.0, 1.0) * (len(_INFERNO) - 1)
    return np.stack([np.interp(u, np.arange(len(_INFERNO)), _INFERNO[:, k]) for k in range(3)], -1)


def draw(stage, result, vmax=None):
    """The measured grid as coloured tiles at the work-plane height (session layer). The tiles cast no
    shadows and are invisible to secondary rays, so they do not change the lighting."""
    from .usd_scene import srgb_to_linear
    clear(stage)
    ok = np.isfinite(result["E"])
    pts, E, s = result["points"][ok], result["E"][ok], 0.96 * result["spacing"]
    vmax = vmax or float(np.percentile(E, 98))
    c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * s / 2
    v = np.zeros((4 * len(pts), 3))
    v[:, :2] = (pts[:, None, :] + c).reshape(-1, 2)
    v[:, 2] = result["height"] + 0.003
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        mesh = UsdGeom.Mesh.Define(stage, LIGHT_MAP)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(pts), 4, np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(4 * len(pts), dtype=np.int32)))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateExtentAttr([Gf.Vec3f(*map(float, v.min(0))), Gf.Vec3f(*map(float, v.max(0)))])
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.uniform).Set(
            Vt.Vec3fArray.FromNumpy(srgb_to_linear(false_color(E, vmax)).astype(np.float32)))
        for name in ("doNotCastShadows", "invisibleToSecondaryRays"):
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(name, Sdf.ValueTypeNames.Bool).Set(True)
    return vmax


def clear(stage):
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        stage.RemovePrim(LIGHT_MAP)
