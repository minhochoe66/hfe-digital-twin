"""The "Digital Twin" panel (omni.ui). All logic lives in TwinController."""

import asyncio
import datetime as dt

import carb
import omni.ui as ui

from hfetwin import room

HINT = {"color": 0xFF9A9A9A}
COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


class TwinWindow:
    def __init__(self, ctrl):
        self.ctrl = ctrl
        self._status = None
        self._sun_label = None
        self._light_label = None
        self._spacing, self._spp = 0.25, 128
        self.window = ui.Window("Digital Twin", width=460, height=820)
        self.window.frame.set_build_fn(self._build)

    def destroy(self):
        if self.window:
            self.window.destroy()
            self.window = None

    def rebuild(self):
        self.window.frame.rebuild()

    def refresh(self):
        if self._sun_label is None:
            return
        az, el = self.ctrl.sun
        sun = "sun: below horizon" if el is not None and el <= 0 else (
            f"sun: azimuth {az:.0f} deg, elevation {el:.0f} deg" if az is not None else "sun: -")
        facings = ", ".join(f"window #{i} faces {b:.0f} deg ({COMPASS[int((b + 22.5) // 45) % 8]})"
                            for i, b in self.ctrl.window_facings())
        self._sun_label.text = f"{sun}\n{facings}"

    # ------------------------------------------------------------ widget helpers

    @staticmethod
    def _float(label, value, lo, hi, fn, step=0.01, width=150):
        with ui.HStack(height=22, spacing=4):
            ui.Label(label, width=width)
            w = ui.FloatDrag(min=lo, max=hi, step=step)
            w.model.set_value(float(value))
            w.model.add_value_changed_fn(lambda m: fn(m.get_value_as_float()))

    @staticmethod
    def _int(label, value, lo, hi, fn, width=150):
        with ui.HStack(height=22, spacing=4):
            ui.Label(label, width=width)
            w = ui.IntDrag(min=lo, max=hi)
            w.model.set_value(int(value))
            w.model.add_value_changed_fn(lambda m: fn(m.get_value_as_int()))

    @staticmethod
    def _check(label, value, fn, width=150):
        with ui.HStack(height=22, spacing=4):
            ui.Label(label, width=width)
            w = ui.CheckBox()
            w.model.set_value(bool(value))
            w.model.add_value_changed_fn(lambda m: fn(m.get_value_as_bool()))

    def _act(self, fn, rebuild=True):
        def run():
            fn()
            if rebuild:
                self.rebuild()
        return run

    # ------------------------------------------------------------ layout

    def _build(self):
        c, s = self.ctrl, self.ctrl.scene
        with ui.ScrollingFrame():
            with ui.VStack(spacing=4, height=0):
                ui.Label(f"scene: {c.scene_path}", word_wrap=True, height=0, style=HINT)
                with ui.HStack(height=26, spacing=4):
                    ui.Button("Open twin stage", clicked_fn=c.open_twin)
                    ui.Button("Reload scene.json", clicked_fn=self._act(c.reload))
                    ui.Button("Save to scene.json", clicked_fn=self._save)
                self._status = ui.Label("Edits apply live. Save also stores what you moved in the viewport.",
                                        word_wrap=True, height=0, style=HINT)

                with ui.CollapsableFrame("Luminaires", height=0):
                    with ui.VStack(spacing=2, height=0):
                        for L in s["lights"]:
                            name = L["name"]
                            with ui.HStack(height=22, spacing=4):
                                on = ui.CheckBox(width=20)
                                on.model.set_value(bool(L.get("on", True)))
                                on.model.add_value_changed_fn(lambda m, n=name: c.set_light(n, on=m.get_value_as_bool()))
                                ui.Label(name, width=100)
                                ui.Label("lm", width=18)
                                lm = ui.FloatDrag(min=0.0, max=20000.0, step=10.0, width=75)
                                lm.model.set_value(float(L["lumen"]))
                                lm.model.add_value_changed_fn(lambda m, n=name: c.set_light(n, lumen=m.get_value_as_float()))
                                ui.Label("K", width=12)
                                k = ui.FloatDrag(min=1800.0, max=10000.0, step=50.0, width=60)
                                k.model.set_value(float(L["cct"]))
                                k.model.add_value_changed_fn(lambda m, n=name: c.set_light(n, cct=m.get_value_as_float()))
                                ui.Button("x", width=22, clicked_fn=self._act(lambda n=name: c.remove_light(n)))
                        ui.Button("Add luminaire (room centre)", height=24, clicked_fn=self._act(c.add_light))
                        ui.Label("Move or rotate a luminaire: select /World/Lights/<name>, then W (move) / E (rotate).",
                                 word_wrap=True, height=0, style=HINT)

                with ui.CollapsableFrame("Windows and doors", height=0):
                    with ui.VStack(spacing=2, height=0):
                        lengths = room.wall_lengths(s)
                        H = s["room"]["height"]
                        for i, o in enumerate(s["openings"]):
                            with ui.HStack(height=22, spacing=4):
                                ui.Label(f"{o['type']} #{i}", width=150)
                                ui.Button("remove", width=70, clicked_fn=self._act(lambda i=i: c.remove_opening(i)))
                            self._int("   wall (W0..)", o["wall"], 0, len(lengths) - 1,
                                      lambda v, i=i: c.set_opening(i, wall=int(v)))
                            self._float("   offset [m]", o["offset"], 0.0, max(lengths), lambda v, i=i: c.set_opening(i, offset=v))
                            self._float("   width [m]", o["width"], 0.1, max(lengths), lambda v, i=i: c.set_opening(i, width=v))
                            self._float("   height [m]", o["height"], 0.1, H, lambda v, i=i: c.set_opening(i, height=v))
                            self._float("   sill [m]", o["sill"], 0.0, H, lambda v, i=i: c.set_opening(i, sill=v))
                        ui.Button("Add window", height=24, clicked_fn=self._act(lambda: c.add_window(wall=0)))
                        ui.Label("Walls follow the floor polygon: W0, W1, ... ; offset is measured from the wall's start "
                                 "corner. Wall lengths: " + ", ".join(f"W{k} {L:.2f} m" for k, L in enumerate(lengths)),
                                 word_wrap=True, height=0, style=HINT)

                with ui.CollapsableFrame("Orientation and daylight", height=0):
                    with ui.VStack(spacing=2, height=0):
                        day = s["daylight"]
                        when = dt.datetime.fromisoformat(day["datetime"])
                        self._float("room +Y bearing [deg]", s["room"].get("room_y_bearing_deg", 0.0), 0.0, 360.0,
                                    lambda v: c.set_room(room_y_bearing_deg=v), step=1.0)
                        self._check("daylight on", day["enabled"], lambda v: c.set_daylight(enabled=v))
                        self._int("month", when.month, 1, 12, lambda v: c.set_datetime(month=v))
                        self._int("day", when.day, 1, 31, lambda v: c.set_datetime(day=v))
                        self._float("hour", when.hour + when.minute / 60.0, 0.0, 23.99, lambda v: c.set_datetime(hour=v),
                                    step=0.05)
                        self._float("sun [lux]", day["sun_illuminance_lux"], 0.0, 150000.0,
                                    lambda v: c.set_daylight(sun_illuminance_lux=v), step=500.0)
                        self._float("sky [lux]", day["sky_illuminance_lux"], 0.0, 60000.0,
                                    lambda v: c.set_daylight(sky_illuminance_lux=v), step=100.0)
                        self._sun_label = ui.Label("", word_wrap=True, height=0)

                with ui.CollapsableFrame("Surfaces and room", height=0):
                    with ui.VStack(spacing=2, height=0):
                        for surface in ("wall", "ceiling", "floor"):
                            self._float(f"{surface} reflectance", s["materials"][surface]["reflectance"], 0.0, 1.0,
                                        lambda v, srf=surface: c.set_reflectance(srf, v))
                        self._float("ceiling height [m]", s["room"]["height"], 2.0, 4.0, lambda v: c.set_room(height=v),
                                    step=0.005)

                with ui.CollapsableFrame("Lighting measurement (path tracing)", height=0):
                    with ui.VStack(spacing=2, height=0):
                        self._float("grid spacing [m]", self._spacing, 0.1, 1.0, lambda v: setattr(self, "_spacing", v),
                                    step=0.05)
                        self._int("samples per pixel", self._spp, 16, 2048, lambda v: setattr(self, "_spp", v))
                        with ui.HStack(height=26, spacing=4):
                            ui.Button("Measure work-plane illuminance", clicked_fn=self._measure)
                            ui.Button("Clear map", width=90, clicked_fn=c.clear_light_map)
                        self._light_label = ui.Label(self._light_text(), word_wrap=True, height=0)
                        ui.Label("Illuminance at the work-plane height (scene sensors.height) on a grid, calibrated "
                                 "against analytic cases (calib/photometry.json). The viewport path-traces while it "
                                 "measures (about 10-30 s). Change windows, luminaires or daylight above and measure again.",
                                 word_wrap=True, height=0, style=HINT)

                with ui.CollapsableFrame("Objects", height=0):
                    with ui.VStack(spacing=2, height=0):
                        ui.Label("Select an object under /World/Objects and use W (move) / E (rotate). Ctrl+D duplicates, "
                                 "Delete removes. 'Save to scene.json' stores the new layout.",
                                 word_wrap=True, height=0, style=HINT)
                        ui.Button("Reset objects to scene.json", height=24, clicked_fn=c.reset_objects)
        self.refresh()

    def _light_text(self):
        r = self.ctrl.light_result
        if r is None:
            return "no measurement yet"
        st = r["stats"]
        return (f"mean {st['E_mean_lux']:.0f} lx, min {st['E_min_lux']:.0f}, max {st['E_max_lux']:.0f}, U0 {st['U0']:.2f}; "
                f">= 500 lx at {st['share_500lux_pct']:.0f}% of {st['points']} points")

    def _measure(self):
        async def run():
            self._light_label.text = "measuring (path tracing) ..."
            try:
                _, out = await self.ctrl.measure_light(spacing=self._spacing, spp=self._spp)
                self._light_label.text = self._light_text() + f"\nsaved {out.relative_to(self.ctrl.root)}"
            except Exception as exc:                                      # report in the panel, keep the UI alive
                carb.log_error(f"[twin.control] light measurement failed: {exc}")
                self._light_label.text = f"measurement failed: {exc}"
        asyncio.ensure_future(run())

    def _save(self):
        path = self.ctrl.save()
        self._status.text = f"saved {path.name} (+ room_twin.usd) at {dt.datetime.now():%H:%M:%S}"
