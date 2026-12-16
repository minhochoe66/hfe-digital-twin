"""Non-UI logic of the Digital Twin panel.

Edits change the scene dict (the in-memory scene.json) and are applied to the
open stage through hfetwin.usd_scene, the same code scripts/build_scene.py uses. Cheap
edits (lumen, colour temperature, reflectance) are applied immediately;
geometry edits mark parts dirty and are rebuilt once per frame by flush().
save() first reads back what was changed directly in the viewport (moved,
duplicated or deleted objects, moved luminaires), then writes scene.json.
"""

import calendar
import copy
import datetime as dt
import json
import shutil
import sys
from pathlib import Path

import omni.usd

ROOT = Path(__file__).resolve().parents[4]           # repository root (for the hfetwin package)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from hfetwin import ROOM, SCENE, STAGE, usd_scene  # noqa: E402


class TwinController:
    def __init__(self):
        self.root, self.scene_path, self.stage_path = ROOM, SCENE, STAGE    # the room chosen by HFE_ROOM
        self.scene = json.loads(self.scene_path.read_text())
        self.dirty = set()
        self.sun = (None, None)
        self.light_result = None

    # ------------------------------------------------------------ stage

    @property
    def stage(self):
        return omni.usd.get_context().get_stage()

    def stage_is_twin(self):
        stage = self.stage
        if stage is None or not stage.GetRootLayer().realPath:
            return False
        return Path(stage.GetRootLayer().realPath).resolve() == self.stage_path.resolve()

    def open_twin(self):
        omni.usd.get_context().open_stage(str(self.stage_path))
        self.dirty.add("daylight")

    def flush(self):
        """Rebuild the dirty parts of the open stage."""
        if not self.dirty or not self.stage_is_twin():
            return
        stage = self.stage
        mats = usd_scene.ensure_materials(stage, self.scene)
        if "lights" in self.dirty:
            usd_scene.read_back_lights(stage, self.scene)        # keep luminaires moved in the viewport
        if "shell" in self.dirty:
            usd_scene.build_shell(stage, self.scene, mats)
        if "lights" in self.dirty:
            usd_scene.build_lights(stage, self.scene, mats)
        if "daylight" in self.dirty:
            self.sun = usd_scene.build_daylight(stage, self.scene)
        self.dirty.clear()

    # ------------------------------------------------------------ luminaires

    def light(self, name):
        return next(L for L in self.scene["lights"] if L["name"] == name)

    def set_light(self, name, **fields):
        light = self.light(name)
        light.update(fields)
        if self.stage_is_twin():
            usd_scene.update_light(self.stage, light)

    def add_light(self):
        self._sync_lights()
        lights = self.scene["lights"]
        new = copy.deepcopy(lights[0]) if lights else {
            "type": "rect", "size": [1.2, 0.3], "yaw_deg": 0.0, "lumen": 4000.0, "cct": 5000.0}
        names = {L["name"] for L in lights}
        k = 0
        while f"luminaire_{k:02d}" in names:
            k += 1
        P = self.scene["room"]["polygon"]
        xs, ys = [p[0] for p in P], [p[1] for p in P]
        new.update(name=f"luminaire_{k:02d}", center=[(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2],
                   on=True, source="added in the UI", assumed=["size", "lumen", "cct"])
        new.pop("size_detected", None)
        lights.append(new)
        self.dirty.add("lights")
        return new["name"]

    def remove_light(self, name):
        self._sync_lights()
        self.scene["lights"] = [L for L in self.scene["lights"] if L["name"] != name]
        self.dirty.add("lights")

    def _sync_lights(self):
        if self.stage_is_twin():
            usd_scene.read_back_lights(self.stage, self.scene)

    # ------------------------------------------------------------ openings, room, daylight, surfaces

    def set_opening(self, index, **fields):
        self.scene["openings"][index].update(fields)
        self.dirty.add("shell")

    def add_window(self, wall=0):
        self.scene["openings"].append({"type": "window", "wall": int(wall), "offset": 0.5, "width": 1.0,
                                       "height": 1.2, "sill": 0.9, "glass": True, "source": "added in the UI"})
        self.dirty.add("shell")

    def remove_opening(self, index):
        self.scene["openings"].pop(index)
        self.dirty.add("shell")

    def set_room(self, **fields):
        self.scene["room"].update(fields)
        if "height" in fields:
            self.dirty |= {"shell", "lights"}
        if "room_y_bearing_deg" in fields:
            self.dirty.add("daylight")

    def set_daylight(self, **fields):
        self.scene["daylight"].update(fields)
        self.dirty.add("daylight")

    def set_datetime(self, month=None, day=None, hour=None):
        when = dt.datetime.fromisoformat(self.scene["daylight"]["datetime"])
        month = int(month) if month is not None else when.month
        day = min(int(day) if day is not None else when.day, calendar.monthrange(when.year, month)[1])
        minutes = int(round((hour if hour is not None else when.hour + when.minute / 60.0) * 60))
        minutes = max(0, min(minutes, 24 * 60 - 1))
        when = dt.datetime(when.year, month, day, minutes // 60, minutes % 60)
        self.scene["daylight"]["datetime"] = when.strftime("%Y-%m-%dT%H:%M")
        self.dirty.add("daylight")

    def set_reflectance(self, surface, value):
        self.scene["materials"][surface]["reflectance"] = float(value)
        if self.stage_is_twin():
            usd_scene.ensure_materials(self.stage, self.scene)

    def window_facings(self):
        """Compass direction each window faces (outward), given the current room bearing."""
        import math
        P = self.scene["room"]["polygon"]
        bearing = self.scene["room"].get("room_y_bearing_deg", 0.0)
        out = []
        for i, o in enumerate(self.scene["openings"]):
            if o["type"] != "window":
                continue
            k = int(o["wall"]) % len(P)
            (x0, y0), (x1, y1) = P[k], P[(k + 1) % len(P)]
            outward = math.degrees(math.atan2(-(x1 - x0), (y1 - y0)))      # room-frame angle of the outward normal
            out.append((i, (bearing + 90.0 - outward) % 360.0))
        return out

    # ------------------------------------------------------------ objects, files

    def reset_objects(self):
        if self.stage_is_twin():
            usd_scene.place_objects(self.stage, self.scene, self.root, write_assets=False)

    def reload(self):
        """Back to scene.json, dropping unsaved edits (also luminaires and objects moved in the viewport)."""
        self.scene = json.loads(self.scene_path.read_text())
        self.dirty |= {"shell", "lights", "daylight"}
        if self.stage_is_twin():
            mats = usd_scene.ensure_materials(self.stage, self.scene)
            usd_scene.build_lights(self.stage, self.scene, mats)     # not in flush(): it reads moved ones back
            self.dirty.discard("lights")
            self.reset_objects()

    # ------------------------------------------------------------ lighting measurement

    async def measure_light(self, spacing=0.25, spp=128):
        """Work-plane illuminance of the twin as it is now (path tracing): drawn on the stage and saved to
        results/lighting/panel_<time>/. Calibrates the render units first if calib/photometry.json is missing."""
        from hfetwin import photometry, report, session    # Replicator / matplotlib: imported on use
        stage = self.stage
        photometry.clear(stage)
        if not photometry.CALIBRATION.exists():
            photometry.CALIBRATION.write_text(json.dumps(await photometry.calibrate(stage), indent=1))
        result = await photometry.illuminance(stage, self.scene, spacing=spacing, spp=spp)
        vmax = photometry.draw(stage, result)
        out = self.root / "results" / "lighting" / f"panel_{dt.datetime.now():%Y%m%d_%H%M%S}"   # per room
        out.mkdir(parents=True, exist_ok=True)
        session.write_table(out / "illuminance.csv", {"x": result["points"][:, 0], "y": result["points"][:, 1],
                                                       "lux": result["E"]}, "{:.2f}")
        (out / "summary.json").write_text(json.dumps(result["stats"], indent=1))
        report.illuminance_figure(self.scene, result, out / "illuminance.png", "Work-plane illuminance (Digital Twin panel)",
                                  vmax)
        self.light_result = result
        return result, out

    def clear_light_map(self):
        from hfetwin import photometry
        photometry.clear(self.stage)

    def save(self, scene_path=None, save_stage=True):
        if self.stage_is_twin():
            usd_scene.read_back(self.stage, self.scene, self.root)
        path = Path(scene_path) if scene_path else self.scene_path
        if path.exists():
            shutil.copy2(path, path.with_name(path.name + ".bak"))
        path.write_text(json.dumps(self.scene, indent=2))
        if save_stage and self.stage_is_twin():
            self.stage.GetRootLayer().Save()
        return path
