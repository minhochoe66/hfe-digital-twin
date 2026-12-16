"""USD authoring for the digital twin (needs pxr, so it runs inside Kit / Isaac Sim).

Shared by scripts/build_scene.py (batch build) and the twin.control extension
(live editing in the Isaac Sim UI). Each build_* function removes the subtree
it owns before re-creating it, so it can be re-run on an open stage to apply
a change. read_back() copies edits made in the UI (moved / duplicated /
deleted objects, moved luminaires) into the scene dict so they can be saved
to scene.json.

Units: metres, +Z up, kilograms. Isaac Sim 5.1 has no photometric light API:
rect lights get luminance L = lumen / (pi * w * h) [nits], the sun E / pi and
the sky dome E / pi. These conversions are uncalibrated.
"""

import datetime as dt
import math
import os
from pathlib import Path

import numpy as np
from pxr import Gf, Kind, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

LOOKS = "/World/Looks"
FRACTIONAL_CUTOUT = ["/rtx/raytracing/fractionalCutoutOpacity", "/rtx/pathtracing/fractionalCutoutOpacity"]
APERTURE = 20.955                                     # horizontal film aperture [mm] of every twin camera


# ---------------------------------------------------------------- generic helpers

def new_stage(path):
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    return stage


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def box(stage, path, center, size, yaw_deg=0.0, material=None, collider=True):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.CreateExtentAttr([Gf.Vec3f(-0.5), Gf.Vec3f(0.5)])
    xf = UsdGeom.Xformable(cube)
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    xf.AddRotateZOp().Set(float(yaw_deg))
    xf.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    if material is not None:
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)
    if collider:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube


def mesh_prim(stage, path, vertices, faces, colors=None):
    mesh = UsdGeom.Mesh.Define(stage, path)
    v = np.asarray(vertices, np.float32)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(faces, np.int32).reshape(-1)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)                  # scan surfaces are open shells
    mesh.CreateExtentAttr([Gf.Vec3f(*map(float, v.min(0))), Gf.Vec3f(*map(float, v.max(0)))])
    if colors is not None:
        pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray,
                                                     UsdGeom.Tokens.vertex)
        pv.Set(Vt.Vec3fArray.FromNumpy(srgb_to_linear(colors).astype(np.float32)))
    return mesh


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return Gf.Matrix4d(*r, 0.0, *u, 0.0, *(-f), 0.0, *eye, 1.0)   # camera looks down -Z, row-vector convention


def camera(stage, path, transform, focal, aspect=9 / 16, near=0.05):
    """Pinhole camera at `transform` (looks down its -Z), focal length [mm] on APERTURE, height / width `aspect`.
    Returns its transform op, for cameras that move."""
    cam = UsdGeom.Camera.Define(stage, path)
    cam.ClearXformOpOrder()
    op = cam.AddTransformOp()
    op.Set(transform)
    cam.CreateFocalLengthAttr(float(focal))
    cam.CreateHorizontalApertureAttr(APERTURE)
    cam.CreateVerticalApertureAttr(float(APERTURE * aspect))
    cam.CreateClippingRangeAttr(Gf.Vec2f(near, 100.0))
    return op


def focal_for(hfov_deg):
    """Focal length [mm] on APERTURE for a horizontal field of view."""
    return APERTURE / 2 / math.tan(math.radians(hfov_deg / 2))


def planar_pose(prim):
    """(x, y, z, yaw_deg) of a prim's world transform."""
    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    t = m.ExtractTranslation()
    return float(t[0]), float(t[1]), float(t[2]), float(math.degrees(math.atan2(m[0][1], m[0][0])))


def solar_position(lat, lon, utc_offset_h, when):
    """NOAA approximation: (azimuth deg clockwise from north, elevation deg)."""
    doy = when.timetuple().tm_yday
    hour = when.hour + when.minute / 60.0
    g = 2 * math.pi / 365.0 * (doy - 1 + (hour - 12) / 24.0)
    eqtime = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                       - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    true_solar_min = hour * 60 + eqtime + 4 * lon - 60 * utc_offset_h
    ha = math.radians(true_solar_min / 4.0 - 180.0)
    phi = math.radians(lat)
    cos_zen = math.sin(phi) * math.sin(decl) + math.cos(phi) * math.cos(decl) * math.cos(ha)
    elevation = 90.0 - math.degrees(math.acos(max(-1.0, min(1.0, cos_zen))))
    azimuth = (math.degrees(math.atan2(math.sin(ha), math.cos(ha) * math.sin(phi) - math.tan(decl) * math.cos(phi)))
               + 180.0) % 360.0
    return azimuth, elevation


# ---------------------------------------------------------------- materials

def _mdl_material(stage, path, mdl, inputs):
    """MDL material the way Isaac Sim authors them (OmniPBR / OmniGlass from the core library)."""
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(Sdf.AssetPath(f"{mdl}.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier(mdl, "mdl")
    for name, (type_name, value) in inputs.items():
        shader.CreateInput(name, type_name).Set(value)
    out = shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    for output in (mat.CreateSurfaceOutput("mdl"), mat.CreateVolumeOutput("mdl"), mat.CreateDisplacementOutput("mdl")):
        output.ConnectToSource(out)
    return mat


def ensure_materials(stage, scene):
    """Define the room materials, or update their inputs if they already exist.

    Glazing is a thin, non-refracting pane with visible transmittance tau (materials.glass.transmittance,
    as daylight tools model it): a cutout-opacity surface of opacity 1 - tau. Light then reaches the
    room by direct sampling through the pane, instead of only by rare paths through refractive glass
    (which leaves path-traced sun patches with ~2x noise peaks); the renderers need fractional cutout
    opacity on (FRACTIONAL_CUTOUT)."""
    m = scene["materials"]
    F, C, B = Sdf.ValueTypeNames.Float, Sdf.ValueTypeNames.Color3f, Sdf.ValueTypeNames.Bool

    def pbr(color, roughness):
        return "OmniPBR", {"diffuse_color_constant": (C, Gf.Vec3f(*map(float, color))),
                           "reflection_roughness_constant": (F, float(roughness)),
                           "metallic_constant": (F, 0.0)}

    def grey(r):
        return (r, r, r)                              # reflectance as a linear grey albedo

    spec = {
        "Wall": pbr(grey(m["wall"]["reflectance"]), m["wall"]["roughness"]),
        "Ceiling": pbr(grey(m["ceiling"]["reflectance"]), m["ceiling"]["roughness"]),
        "Floor": pbr(grey(m["floor"]["reflectance"]), m["floor"]["roughness"]),
        "Door": pbr(m["door"]["color"], m["door"]["roughness"]),
        "Luminaire": pbr(grey(m["luminaire"]["reflectance"]), m["luminaire"]["roughness"]),
        "Glass": ("OmniPBR", {"diffuse_color_constant": (C, Gf.Vec3f(0.02)), "specular_level": (F, 0.5),
                              "reflection_roughness_constant": (F, 0.0), "metallic_constant": (F, 0.0),
                              "enable_opacity": (B, True),
                              "opacity_constant": (F, 1.0 - float(m["glass"].get("transmittance", 0.8)))}),
    }
    UsdGeom.Scope.Define(stage, LOOKS)
    mats = {}
    for name, (mdl, inputs) in spec.items():
        path = f"{LOOKS}/{name}"
        shader = UsdShade.Shader.Get(stage, f"{path}/Shader")
        if shader and shader.GetSourceAssetSubIdentifier("mdl") != mdl:       # material model changed: recreate
            stage.RemovePrim(path)
        if stage.GetPrimAtPath(path).IsValid():
            shader = UsdShade.Shader.Get(stage, f"{path}/Shader")
            for key, (type_name, value) in inputs.items():
                (shader.GetInput(key) or shader.CreateInput(key, type_name)).Set(value)
            mats[name.lower()] = UsdShade.Material.Get(stage, path)
        else:
            mats[name.lower()] = _mdl_material(stage, path, mdl, inputs)
    return mats


# ---------------------------------------------------------------- room shell

def build_shell(stage, scene, mats):
    """Walls with openings cut out, door panels, window glass, floor and ceiling slabs."""
    stage.RemovePrim("/World/Room")
    room = scene["room"]
    P = np.array(room["polygon"], float)
    H, t, slab = room["height"], room["wall_thickness"], room["slab_thickness"]
    n = len(P)

    def convex(k):        # CCW polygon: left turn at vertex k
        a, b, c = P[k - 1], P[k], P[(k + 1) % n]
        return (b - a)[0] * (c - b)[1] - (b - a)[1] * (c - b)[0] > 0

    by_wall = {}
    for o in scene["openings"]:
        by_wall.setdefault(int(o["wall"]) % n, []).append(o)

    UsdGeom.Xform.Define(stage, "/World/Room")
    UsdGeom.Xform.Define(stage, "/World/Room/Openings")
    for k in range(n):
        a, b = P[k], P[(k + 1) % n]
        length = float(np.linalg.norm(b - a))
        u = (b - a) / length
        inward = np.array([-u[1], u[0]])
        yaw = math.degrees(math.atan2(u[1], u[0]))
        lo = -t if convex(k) else 0.0                 # extend into the outer corner, never into the room
        hi = length + (t if convex((k + 1) % n) else 0.0)

        def place(s0, s1, z0, z1, path, thickness, material, collider=True):
            mid = a + u * (s0 + s1) / 2 - inward * (t / 2)
            box(stage, path, (mid[0], mid[1], (z0 + z1) / 2), (s1 - s0, thickness, z1 - z0), yaw, material, collider)

        wall_path = f"/World/Room/Walls/Wall_{k:02d}"
        UsdGeom.Xform.Define(stage, wall_path)
        pieces, cur = [], lo
        for j, o in enumerate(sorted(by_wall.get(k, []), key=lambda o: o["offset"])):
            s0, s1 = max(o["offset"], max(cur, 0.0)), min(o["offset"] + o["width"], length)
            z0, z1 = max(o["sill"], 0.0), min(o["sill"] + o["height"], H)
            if s1 - s0 < 0.02 or z1 - z0 < 0.02:
                continue                              # overlapping or degenerate opening
            if s0 > cur:
                pieces.append((cur, s0, 0.0, H))
            if z0 > 0.005:
                pieces.append((s0, s1, 0.0, z0))
            if H - z1 > 0.005:
                pieces.append((s0, s1, z1, H))
            cur = s1
            fill = f"/World/Room/Openings/{o['type'].capitalize()}_{k:02d}_{j}"
            if o["type"] == "door" and o.get("state", "closed") == "closed":
                place(s0, s1, z0, z1, fill, 0.04, mats["door"])
            elif o["type"] == "window" and o.get("glass", True):
                place(s0, s1, z0, z1, fill, 0.01, mats["glass"])
        if hi > cur:
            pieces.append((cur, hi, 0.0, H))
        for j, (s0, s1, z0, z1) in enumerate(pieces):
            place(s0, s1, z0, z1, f"{wall_path}/Seg_{j}", t, mats["wall"])

    lo_xy, hi_xy = P.min(0) - t, P.max(0) + t
    c, size = (lo_xy + hi_xy) / 2, hi_xy - lo_xy
    box(stage, "/World/Room/Floor", (c[0], c[1], -slab / 2), (size[0], size[1], slab), 0.0, mats["floor"])
    box(stage, "/World/Room/Ceiling", (c[0], c[1], H + slab / 2), (size[0], size[1], slab), 0.0, mats["ceiling"])


# ---------------------------------------------------------------- lights

PANEL_THICKNESS = 0.02


def light_nits(light):
    w, h = light["size"]
    return light["lumen"] / (math.pi * w * h) if light.get("on", True) else 0.0


def build_lights(stage, scene, mats):
    stage.RemovePrim("/World/Lights")
    H = scene["room"]["height"]
    UsdGeom.Xform.Define(stage, "/World/Lights")
    for L in scene["lights"]:
        w, h = L["size"]
        root = UsdGeom.Xform.Define(stage, f"/World/Lights/{L['name']}")
        root.AddTranslateOp().Set(Gf.Vec3d(L["center"][0], L["center"][1], H))
        root.AddRotateZOp().Set(float(L["yaw_deg"]))
        box(stage, f"/World/Lights/{L['name']}/Panel", (0, 0, -PANEL_THICKNESS / 2), (w, h, PANEL_THICKNESS), 0.0,
            mats["luminaire"], collider=False)
        light = UsdLux.RectLight.Define(stage, f"/World/Lights/{L['name']}/Emitter")
        light.AddTranslateOp().Set(Gf.Vec3d(0, 0, -PANEL_THICKNESS - 0.002))   # just below the panel, emitting -Z (down)
        light.CreateWidthAttr(float(w))
        light.CreateHeightAttr(float(h))
        light.CreateExposureAttr(0.0)
        light.CreateNormalizeAttr(False)
        light.CreateEnableColorTemperatureAttr(True)
        update_light(stage, L)


def update_light(stage, light):
    """Apply lumen / colour temperature / on-off to an existing luminaire in place."""
    emitter = UsdLux.RectLight(stage.GetPrimAtPath(f"/World/Lights/{light['name']}/Emitter"))
    emitter.CreateIntensityAttr().Set(float(light_nits(light)))
    emitter.CreateColorTemperatureAttr().Set(float(light["cct"]))
    prim = emitter.GetPrim()
    prim.CreateAttribute("twin:lumen", Sdf.ValueTypeNames.Float).Set(float(light["lumen"]))
    prim.CreateAttribute("twin:on", Sdf.ValueTypeNames.Bool).Set(bool(light.get("on", True)))


def sun_direction(scene):
    day = scene["daylight"]
    when = dt.datetime.fromisoformat(day["datetime"])
    az, el = solar_position(day["latitude"], day["longitude"], day["utc_offset_h"], when)
    bearing = scene["room"].get("room_y_bearing_deg", 0.0)
    theta = math.radians(90.0 - (az - bearing))                     # compass azimuth -> room-frame angle from +X
    s = np.array([math.cos(math.radians(el)) * math.cos(theta),
                  math.cos(math.radians(el)) * math.sin(theta), math.sin(math.radians(el))])
    return az, el, s


def build_daylight(stage, scene):
    stage.RemovePrim("/World/Daylight")
    day = scene["daylight"]
    UsdGeom.Xform.Define(stage, "/World/Daylight")
    az, el, s = sun_direction(scene)
    lit = day["enabled"] and el > 0

    sun = UsdLux.DistantLight.Define(stage, "/World/Daylight/Sun")
    q = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*s)).GetQuat()       # light travels along local -Z
    sun.AddOrientOp().Set(Gf.Quatf(float(q.GetReal()), *map(float, q.GetImaginary())))
    sun.CreateAngleAttr(0.53)
    sun.CreateIntensityAttr(float(day["sun_illuminance_lux"] / math.pi if lit else 0.0))
    sun.CreateEnableColorTemperatureAttr(True)
    sun.CreateColorTemperatureAttr(5800.0)
    for name, value in (("twin:sun_azimuth_deg", az), ("twin:sun_elevation_deg", el)):
        sun.GetPrim().CreateAttribute(name, Sdf.ValueTypeNames.Float).Set(float(value))

    sky = UsdLux.DomeLight.Define(stage, "/World/Daylight/Sky")
    sky.CreateIntensityAttr(float(day["sky_illuminance_lux"] / math.pi if lit else 0.0))
    sky.CreateEnableColorTemperatureAttr(True)
    sky.CreateColorTemperatureAttr(6500.0)
    return az, el


# ---------------------------------------------------------------- objects

def write_object_asset(root, obj):
    """objects/<name>/<name>.usd: scan mesh + collider + physics (kinematic unless obj['dynamic'])."""
    asset_path = Path(root) / obj["asset"]
    data = np.load(Path(root) / obj["mesh"])
    stage = new_stage(asset_path)
    name = Path(obj["asset"]).stem
    xf = UsdGeom.Xform.Define(stage, f"/{name}")
    stage.SetDefaultPrim(xf.GetPrim())
    Usd.ModelAPI(xf.GetPrim()).SetKind(Kind.Tokens.component)
    visual = mesh_prim(stage, f"/{name}/visual", data["vertices"], data["faces"], data["colors"])

    if obj["static"] or not obj.get("dynamic", False):
        # exact scan mesh as collider: open space under desks stays free for the robot
        UsdPhysics.CollisionAPI.Apply(visual.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(visual.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.none)
        if not obj["static"]:
            # kinematic: never falls or drifts, still follows any transform you give it
            UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim()).CreateKinematicEnabledAttr(True)
    else:
        UsdPhysics.CollisionAPI.Apply(visual.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(visual.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexDecomposition)
        UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())
        UsdPhysics.MassAPI.Apply(xf.GetPrim()).CreateMassAttr(float(obj["mass_kg"]))
        # scan meshes touch their neighbours; separate them gently instead of launching them
        PhysxSchema.PhysxRigidBodyAPI.Apply(xf.GetPrim()).CreateMaxDepenetrationVelocityAttr(0.3)
    for key in ("category", "source"):
        xf.GetPrim().CreateAttribute(f"twin:{key}", Sdf.ValueTypeNames.String).Set(obj[key])
    stage.GetRootLayer().Save()
    return asset_path


def place_objects(stage, scene, root, write_assets=False):
    """(Re)create /World/Objects from scene['objects'], referencing each object's asset."""
    stage.RemovePrim("/World/Objects")
    UsdGeom.Xform.Define(stage, "/World/Objects")
    stage_dir = Path(stage.GetRootLayer().realPath).parent
    for obj in scene["objects"]:
        asset = write_object_asset(root, obj) if write_assets else Path(root) / obj["asset"]
        prim = stage.DefinePrim(f"/World/Objects/{obj['name']}", "Xform")
        prim.GetReferences().AddReference(Path(os.path.relpath(asset, stage_dir)).as_posix())
        xf = UsdGeom.Xformable(prim)
        xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, obj["pos"])))
        xf.AddRotateZOp().Set(float(obj["yaw_deg"]))


def build_reference_scan(stage, scene, root):
    ref = scene["reference_scan"]
    stage.RemovePrim("/World/Reference")
    data = np.load(Path(root) / ref["mesh"])
    asset_path = Path(root) / ref["asset"]
    scan_stage = new_stage(asset_path)
    xf = UsdGeom.Xform.Define(scan_stage, "/StrayScan")
    scan_stage.SetDefaultPrim(xf.GetPrim())
    mesh_prim(scan_stage, "/StrayScan/mesh", data["vertices"], data["faces"], data["colors"])
    scan_stage.GetRootLayer().Save()
    prim = stage.DefinePrim("/World/Reference/StrayScan", "Xform")
    stage_dir = Path(stage.GetRootLayer().realPath).parent
    prim.GetReferences().AddReference(Path(os.path.relpath(asset_path, stage_dir)).as_posix())
    if not ref.get("visible", False):
        UsdGeom.Imageable(prim).MakeInvisible()


def build_cameras(stage, scene):
    stage.RemovePrim("/World/Cameras")
    P = np.array(scene["room"]["polygon"], float)
    H = scene["room"]["height"]
    lo, hi = P.min(0), P.max(0)
    centre = (lo + hi) / 2
    UsdGeom.Xform.Define(stage, "/World/Cameras")
    views = {
        "Overview": ((hi[0] - 0.35, lo[1] + 0.35, 1.9), (lo[0] + 1.0, hi[1] - 1.2, 0.7)),
        "WindowWall": ((hi[0] - 0.4, centre[1] + 0.3, 1.6), (lo[0], centre[1] + 0.6, 1.3)),
        "DoorWall": ((centre[0], hi[1] - 0.5, 1.7), (centre[0], lo[1], 1.0)),
        "Top": ((centre[0], centre[1], H + 7.0), (centre[0], centre[1] + 1e-3, 0.0)),
    }
    for name, (eye, target) in views.items():
        camera(stage, f"/World/Cameras/{name}", look_at(eye, target, up=(0, 1, 0) if name == "Top" else (0, 0, 1)),
               18.0 if name == "Top" else 12.0)


def webcam_camera(stage, cam, scene, path="/World/Cameras/Webcam"):
    """`path` at a calibrated webcam (hfetwin.camera.load), as a centred pinhole without distortion. Walls the
    webcam sits behind (it may be mounted beyond the wall that only closes an unscanned side) are hidden so the
    view is not blocked (they keep colliding); the other walls are shown."""
    (w, _), K, C = cam["size"], cam["K"], cam["C"]
    Ru = cam["R"] @ np.diag([1.0, -1.0, -1.0])              # OpenCV axes (y down, looks +z) -> USD camera (y up, looks -z)
    stage.RemovePrim(path)
    camera(stage, path, Gf.Matrix4d(*Ru[:, 0], 0.0, *Ru[:, 1], 0.0, *Ru[:, 2], 0.0, *map(float, C), 1.0),
           K[0, 0] * APERTURE / w, aspect=cam["size"][1] / w * K[0, 0] / K[1, 1])
    P = np.asarray(scene["room"]["polygon"], float)
    for k in range(len(P)):
        prim = stage.GetPrimAtPath(f"/World/Room/Walls/Wall_{k:02d}")
        if prim.IsValid():
            u = (P[(k + 1) % len(P)] - P[k]) / np.linalg.norm(P[(k + 1) % len(P)] - P[k])
            behind = float((C[:2] - P[k]) @ np.array([-u[1], u[0]])) < 0.0     # outside, past wall k
            UsdGeom.Imageable(prim).MakeInvisible() if behind else UsdGeom.Imageable(prim).MakeVisible()
    return path


# ---------------------------------------------------------------- whole stage

def build_stage(scene, root, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stage = new_stage(out_path)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    mats = ensure_materials(stage, scene)
    physics = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
    physics.CreateGravityMagnitudeAttr(9.81)

    build_shell(stage, scene, mats)
    build_lights(stage, scene, mats)
    az, el = build_daylight(stage, scene)
    place_objects(stage, scene, root, write_assets=True)
    build_reference_scan(stage, scene, root)
    build_cameras(stage, scene)
    stage.GetRootLayer().Save()
    return {"sun_azimuth_deg": az, "sun_elevation_deg": el}


# ---------------------------------------------------------------- what-if lighting (scripts/measure_light.py,
# render_whatif.py, render_replay.py --light): edits of a scene dict, then apply_lighting() on the open stage

def set_lights(scene, **fields):
    for L in scene["lights"]:
        L.update(fields)


def add_luminaire(scene, xy):
    """One more luminaire like the first, centred over xy (e.g. where the occupant works)."""
    scene["lights"] = scene["lights"] + [{**scene["lights"][0], "name": "luminaire_desk",
                                          "center": [round(float(v), 3) for v in xy]}]


def turn(scene, bearing, hour=None, month=None):
    """Turn the room so that its +Y axis faces compass `bearing` (180: the lab's window wall faces south),
    optionally at another hour (and month) of the scene's day."""
    scene["room"]["room_y_bearing_deg"] = float(bearing)
    if hour is not None:
        when = dt.datetime.fromisoformat(scene["daylight"]["datetime"]).replace(hour=hour, minute=0)
        scene["daylight"]["datetime"] = (when.replace(month=month) if month else when).isoformat(timespec="minutes")


def show_emitters(stage, scene):
    """Make the luminaires' emitting faces visible to cameras, so their size and colour show in a render."""
    for L in scene["lights"]:
        stage.GetPrimAtPath(f"/World/Lights/{L['name']}/Emitter").CreateAttribute(
            "visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(True)


def apply_lighting(stage, scene, emitters_visible=False):
    """Rebuild what a lighting condition changes (shell with its windows, luminaires, daylight), as the Digital
    Twin panel does."""
    mats = ensure_materials(stage, scene)
    build_shell(stage, scene, mats)
    build_lights(stage, scene, mats)
    build_daylight(stage, scene)
    if emitters_visible:
        show_emitters(stage, scene)


# ---------------------------------------------------------------- UI edits -> scene

def _referenced_asset(prim, root):
    """Root-relative asset path of the first reference on a prim (e.g. objects/x/x.usd)."""
    for spec in prim.GetPrimStack():
        refs = spec.referenceList
        for item in list(refs.prependedItems) + list(refs.explicitItems) + list(refs.addedItems):
            if item.assetPath:
                absolute = os.path.normpath(os.path.join(os.path.dirname(spec.layer.realPath), item.assetPath))
                return Path(os.path.relpath(absolute, root)).as_posix()
    return None


def read_back(stage, scene, root):
    """Copy UI edits into scene: object poses (incl. duplicated / deleted objects) and luminaire placement."""
    templates = {}
    for o in scene["objects"]:
        templates.setdefault(o["asset"], o)
    by_name = {o["name"]: o for o in scene["objects"]}
    objects = []
    container = stage.GetPrimAtPath("/World/Objects")
    for prim in (container.GetChildren() if container.IsValid() else []):
        name = prim.GetName()
        if name in by_name:
            entry = dict(by_name[name])
        else:                                          # duplicated in the UI: inherit from the asset's original
            template = templates.get(_referenced_asset(prim, root))
            if template is None:
                continue
            entry = dict(template, name=name)
        x, y, z, yaw = planar_pose(prim)
        entry["pos"], entry["yaw_deg"] = [round(x, 4), round(y, 4), round(z, 4)], round(yaw, 2)
        objects.append(entry)
    scene["objects"] = objects
    read_back_lights(stage, scene)


def read_back_lights(stage, scene):
    for L in scene["lights"]:
        prim = stage.GetPrimAtPath(f"/World/Lights/{L['name']}")
        if prim.IsValid():
            x, y, _, yaw = planar_pose(prim)
            L["center"], L["yaw_deg"] = [round(x, 4), round(y, 4)], round(yaw, 2)
