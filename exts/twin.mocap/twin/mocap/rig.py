"""Stick figure and analysis overlays on the open stage, all authored in the session layer.

The session layer is never written into room_twin.usd (neither by File > Save nor by the Digital Twin
panel's Save) and survives the panel's rebuilds.

Person: each joint is a sphere and each bone a capsule (hfetwin.body.SPHERES / BONES), every part a
kinematic rigid body with its own collider: it follows the pose exactly and pushes dynamic bodies (a
robot, a ball) while the simulation runs; static and kinematic scene parts do not collide with it.
Parts are coloured by side (blue left, orange right) or by the load level of their body region
(green / amber / red, grey: not judged); darkened parts are joints the camera did not see.

Overlays: the session's path on the floor coloured by REBA risk, a pin at every overload event and,
optionally, a floor heat map of time spent at medium or higher REBA risk. They cast no shadows and are
invisible to secondary rays, so they do not change the lighting or its measurement.
"""

import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from hfetwin import CAMERA, body, camera, load_scene, usd_scene  # noqa: E402

HUMAN, OVERLAY, WEBCAM, FOLLOW = "/World/Human", "/World/Analysis", "/World/Cameras/Webcam", "/World/Cameras/Follow"
MIN_VIS = 0.5
LENGTH_STEP = 0.02      # re-author a capsule's length only when its bone changes this much (the collider is rebuilt)


def _linear(hex_rgb):
    return tuple(float(v) for v in usd_scene.srgb_to_linear([int(hex_rgb[i:i + 2], 16) / 255 for i in (1, 3, 5)]))


SIDE = {"l": (0.15, 0.40, 0.95), "r": (0.95, 0.40, 0.10), "c": (0.85, 0.85, 0.85)}
LEVEL = {None: (0.80, 0.80, 0.80), -1: (0.45, 0.45, 0.45), 0: _linear("#0ca30c"), 1: _linear("#fab219"),
         2: _linear("#d03b3b")}
RISK = [_linear(c) for c in ("#0ca30c", "#0ca30c", "#fab219", "#ec835a", "#d03b3b")]   # REBA risk bands
DIM = 0.3               # brightness of parts whose landmarks were not seen


def part_region(name):
    """Body region whose load level colours a part (None: forearm / hand, not judged)."""
    if name in ("pelvis__neck", "l_shoulder__r_shoulder", "l_hip__r_hip"):
        return "trunk"
    if name in ("neck__head", "head"):
        return "neck"
    s = name[0]
    if name in (f"{s}_shoulder", f"{s}_shoulder__{s}_elbow"):
        return f"upper_arm_{s}"
    if any(k in name for k in ("hip", "knee", "ankle", "heel", "toe")):
        return "legs"
    return None


def _render_only(prim):
    """No shadows, not seen by secondary rays (reflections, GI, light measurement)."""
    pv = UsdGeom.PrimvarsAPI(prim)
    for name in ("doNotCastShadows", "invisibleToSecondaryRays"):
        pv.CreatePrimvar(name, Sdf.ValueTypeNames.Bool).Set(True)


class Person:
    def __init__(self, stage, path):
        layer = stage.GetSessionLayer()
        self.parts = {}
        with Usd.EditContext(stage, layer):
            UsdGeom.Xform.Define(stage, path).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
            for name, r in body.SPHERES.items():
                g = UsdGeom.Sphere.Define(stage, f"{path}/{name}")
                g.CreateRadiusAttr(r)
                g.CreateExtentAttr([Gf.Vec3f(-r), Gf.Vec3f(r)])
                self._setup(g, name, (name,), orient=False)
            for a, b, r in body.BONES:
                g = UsdGeom.Capsule.Define(stage, f"{path}/{body.bone_name(a, b)}")
                g.CreateAxisAttr(UsdGeom.Tokens.z)
                g.CreateRadiusAttr(r)
                g.CreateHeightAttr(0.1)
                g.CreateExtentAttr([Gf.Vec3f(-r, -r, -0.05 - r), Gf.Vec3f(r, r, 0.05 + r)])
                self._setup(g, body.bone_name(a, b), (a, b), orient=True, radius=r)

        def spec(p, attr):
            return layer.GetAttributeAtPath(Sdf.Path(p).AppendProperty(attr))

        self.visibility = spec(path, "visibility")
        for part in self.parts.values():
            p = part["path"]
            part.update(translate=spec(p, "xformOp:translate"), orient=spec(p, "xformOp:orient"),
                        height=spec(p, "height"), extent=spec(p, "extent"), color=spec(p, "primvars:displayColor"),
                        collision=spec(p, "physics:collisionEnabled"))
        self.shown = self.colliding = None

    def _setup(self, gprim, name, names, orient, radius=None):
        xf = UsdGeom.Xformable(gprim)
        xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -10.0))            # parked under the floor until the first pose
        if orient:
            xf.AddOrientOp().Set(Gf.Quatf.GetIdentity())
        gprim.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*SIDE["c"])]))
        prim = gprim.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(False)
        UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(True)
        self.parts[name] = {"path": prim.GetPath(), "names": names, "radius": radius, "length": None, "tint": None,
                            "region": part_region(name)}

    def update(self, P, vis, levels=None):
        """Pose the parts; colour by side, or by region load level when levels {region: level} is given."""
        pts = body.named_points(P)
        v = body.named_visibility(vis)
        with Sdf.ChangeBlock():
            for part in self.parts.values():
                names = part["names"]
                if len(names) == 1:
                    part["translate"].default = Gf.Vec3d(*map(float, pts[names[0]]))
                else:
                    a, b = pts[names[0]], pts[names[1]]
                    d = b - a
                    length = float(np.linalg.norm(d))
                    part["translate"].default = Gf.Vec3d(*map(float, (a + b) / 2))
                    if length > 1e-4:
                        q = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*map(float, d / length))).GetQuat()
                        part["orient"].default = Gf.Quatf(float(q.GetReal()), *map(float, q.GetImaginary()))
                    if part["length"] is None or abs(length - part["length"]) > LENGTH_STEP:
                        h, r = max(length, 0.01), part["radius"]
                        part["height"].default = h
                        part["extent"].default = Vt.Vec3fArray([Gf.Vec3f(-r, -r, -h / 2 - r), Gf.Vec3f(r, r, h / 2 + r)])
                        part["length"] = length
                if levels is None:
                    sides = {body.side(n) for n in names}
                    rgb = SIDE[sides.pop() if len(sides) == 1 else "c"]
                else:
                    rgb = LEVEL[levels.get(part["region"]) if part["region"] else None]
                seen = min(v[n] for n in names) >= MIN_VIS
                tint = rgb if seen else tuple(DIM * c for c in rgb)
                if tint != part["tint"]:
                    part["color"].default = Vt.Vec3fArray([Gf.Vec3f(*tint)])
                    part["tint"] = tint

    def set_state(self, shown, colliding):
        colliding = bool(colliding and shown)
        if (shown, colliding) == (self.shown, self.colliding):
            return
        with Sdf.ChangeBlock():
            self.visibility.default = UsdGeom.Tokens.inherited if shown else UsdGeom.Tokens.invisible
            for part in self.parts.values():
                part["collision"].default = colliding
        self.shown, self.colliding = shown, colliding


class HumanRig:
    """Keeps one Person per tracked id on the current stage (re-created after a stage change)."""

    def __init__(self):
        self.stage, self.persons = None, {}
        self.visible = self.collide = True
        self.dirty = False

    def _reset(self, stage):
        self.stage, self.persons = stage, {}
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            if not stage.GetPrimAtPath("/World").IsDefined():
                UsdGeom.Xform.Define(stage, "/World")
            UsdGeom.Xform.Define(stage, HUMAN)
        if CAMERA.exists():
            set_webcam_camera(stage)

    def apply(self, stage, people, levels=None):
        """Show and move the people of one frame (levels: {person id: {region: level}}); hide everyone else."""
        if stage is None:
            return
        if stage != self.stage or not stage.GetPrimAtPath(HUMAN).IsValid():
            self._reset(stage)
        seen = set()
        for person in people:
            k = int(person["id"])
            if k not in self.persons:
                self.persons[k] = Person(stage, f"{HUMAN}/Person_{k}")
            self.persons[k].update(np.asarray(person["p"], float), np.asarray(person["vis"], float),
                                   None if levels is None else levels.get(k))
            self.persons[k].set_state(self.visible, self.collide)
            seen.add(k)
        for k, p in self.persons.items():
            if k not in seen:
                p.set_state(False, False)
        self.dirty = False


# ---------------------------------------------------------------- analysis overlays

def _mesh(stage, path, vertices, faces, colors, interpolation):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(vertices, np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), np.shape(faces)[1], np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(faces, np.int32).reshape(-1)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    v = np.asarray(vertices, float)
    mesh.CreateExtentAttr([Gf.Vec3f(*map(float, v.min(0))), Gf.Vec3f(*map(float, v.max(0)))])
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, interpolation).Set(
        Vt.Vec3fArray.FromNumpy(np.asarray(colors, np.float32)))
    _render_only(mesh.GetPrim())
    return mesh


def path_ribbon(xy, colors, width=0.05, z=0.006):
    """Flat strip along a 2D path: (vertices (2N, 3), quads (N-1, 4), vertex colours (2N, 3))."""
    d = np.gradient(xy, axis=0)
    n = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    v = np.empty((2 * len(xy), 3))
    v[0::2, :2], v[1::2, :2], v[:, 2] = xy + 0.5 * width * n, xy - 0.5 * width * n, z
    i = 2 * np.arange(len(xy) - 1)
    return v, np.column_stack([i, i + 1, i + 3, i + 2]), np.repeat(colors, 2, axis=0)


class Overlays:
    """/World/Analysis: path, event pins, heat map of the loaded session."""

    def __init__(self):
        self.show_path, self.show_events, self.show_heat = True, True, False

    def clear(self, stage):
        if stage is not None:
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                stage.RemovePrim(OVERLAY)

    def build(self, stage, analysis, heat=None):
        self.clear(stage)
        if stage is None or analysis is None:
            return
        f = analysis["frame"]
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            UsdGeom.Scope.Define(stage, OVERLAY)
            xy = np.column_stack([f["pelvis_x"], f["pelvis_y"]])
            keep = np.isfinite(xy).all(1)
            idx = np.flatnonzero(keep)
            if self.show_path and len(idx) > 2:
                step = np.r_[True, np.linalg.norm(np.diff(xy[idx], axis=0), axis=1) > 0.01]   # drop standing still
                idx = idx[step]
                if len(idx) > 2:
                    v, quads, c = path_ribbon(xy[idx], np.array(RISK)[f["risk"][idx]])
                    _mesh(stage, f"{OVERLAY}/Path", v, quads, c, UsdGeom.Tokens.vertex)
            if self.show_events:
                for k, e in enumerate(analysis["events"], 1):
                    x, y = e["where"][:2]
                    root = f"{OVERLAY}/Events/E{k:02d}"
                    UsdGeom.Xform.Define(stage, root).AddTranslateOp().Set(Gf.Vec3d(float(x), float(y), 0.0))
                    for name, (gprim, r, h, z) in {"Disc": (UsdGeom.Cylinder, 0.13, 0.01, 0.006),
                                                   "Pole": (UsdGeom.Cylinder, 0.005, 1.2, 0.6),
                                                   "Head": (UsdGeom.Sphere, 0.035, None, 1.22)}.items():
                        g = gprim.Define(stage, f"{root}/{name}")
                        g.CreateRadiusAttr(r)
                        if h is not None:
                            g.CreateHeightAttr(h)
                            g.CreateAxisAttr(UsdGeom.Tokens.z)
                        g.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, z))
                        red = LEVEL[2] if e["confirmed"] else tuple(DIM * c for c in LEVEL[2])   # dark: estimated
                        g.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*red)]))
                        _render_only(g.GetPrim())
            if self.show_heat and heat is not None and heat["medium_risk_s"].max() > 0:
                m, c, lo = heat["medium_risk_s"], heat["cell"], np.array(heat["origin"])
                cells = np.argwhere(m > 0)
                corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
                v = np.zeros((4 * len(cells), 3))
                v[:, :2] = (lo + c * (cells[:, None, :] + corners)).reshape(-1, 2)
                v[:, 2] = 0.003
                w = np.clip(m[tuple(cells.T)] / max(m.max(), 1e-9), 0, 1)[:, None]
                colors = (1 - w) * np.array(LEVEL[1]) + w * np.array(LEVEL[2])
                _mesh(stage, f"{OVERLAY}/Heat", v, np.arange(4 * len(cells)).reshape(-1, 4), colors,
                      UsdGeom.Tokens.uniform)


def plan_view(stage, on):
    """Ceiling and luminaire panels hidden from the camera only (they still block and reflect light), so
    /World/Cameras/Top looks into the lit room. RTX reads hideForCamera when a prim is populated, so the
    prims are deactivated here; call reactivate() with the returned paths on the next update."""
    paths = ["/World/Room/Ceiling"] + [f"{p.GetPath()}/Panel" for p in stage.GetPrimAtPath("/World/Lights").GetChildren()]
    paths = [p for p in paths if stage.GetPrimAtPath(p).IsValid()]
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for path in paths:
            prim = stage.GetPrimAtPath(path)
            UsdGeom.PrimvarsAPI(prim).CreatePrimvar("hideForCamera", Sdf.ValueTypeNames.Bool).Set(bool(on))
            prim.SetActive(False)
    return paths


def reactivate(stage, paths):
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for path in paths:
            stage.GetPrimAtPath(path).ClearActive()


def follow_camera(stage, target, centre, distance=2.6, height=1.7):
    """/World/Cameras/Follow looking at target (a point on the person) from the room-centre side."""
    d = np.asarray(centre, float)[:2] - np.asarray(target, float)[:2]
    d = d / np.linalg.norm(d) if np.linalg.norm(d) > 0.3 else np.array([0.0, 1.0])
    eye = np.r_[np.asarray(target, float)[:2] + distance * d, height]
    view = usd_scene.look_at(eye, np.r_[np.asarray(target)[:2], 0.9])
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        prim = stage.GetPrimAtPath(FOLLOW)
        if prim.IsValid():
            prim.GetAttribute("xformOp:transform").Set(view)
        else:
            usd_scene.camera(stage, FOLLOW, view, 14.0)
    return FOLLOW


def set_webcam_camera(stage, path=CAMERA):
    """/World/Cameras/Webcam at a calibrated (or virtual) webcam pose, to look through the webcam. Walls the
    webcam sits behind (it may be mounted beyond the wall that only closes an unscanned side) are hidden in the
    session layer, so the view is not blocked; they keep colliding."""
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        return usd_scene.webcam_camera(stage, camera.load(path), load_scene(), WEBCAM)
