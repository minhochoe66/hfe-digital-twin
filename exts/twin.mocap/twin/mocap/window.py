"""The "Webcam Skeleton" panel (omni.ui): live status, replay of recorded sessions with their posture
analysis, joint angles. All logic lives in the extension (TwinMocapExtension)."""

import omni.ui as ui

from hfetwin import body, ergonomics, session

HINT = {"color": 0xFF9A9A9A}
LEVEL_WORD = {-1: "not seen", 0: "ok", 1: "caution", 2: "OVERLOAD"}
REGION_WORD = {"trunk": "trunk flexion", "neck": "neck flexion", "upper_arm_l": "upper arm L",
               "upper_arm_r": "upper arm R", "legs": "knee flexion"}
SPEEDS = [0.25, 0.5, 1.0, 2.0, 4.0]


class MocapWindow:
    def __init__(self, ext):
        self.ext = ext
        self.window = ui.Window("Webcam Skeleton", width=440, height=860)
        self.rebuild()

    def destroy(self):
        if self.window:
            self.window.destroy()
            self.window = None

    def rebuild(self):
        """Build the layout now (not lazily), so the widgets also exist in a headless app."""
        self._status = self._now = self._slider = self._play = None
        self._angles = {}
        self.window.frame.clear()
        with self.window.frame:
            self._build()
        self.refresh()

    # ------------------------------------------------------------ widget helpers

    @staticmethod
    def _check(label, value, fn, width=230):
        with ui.HStack(height=22, spacing=4):
            ui.Label(label, width=width)
            w = ui.CheckBox()
            w.model.set_value(bool(value))
            w.model.add_value_changed_fn(lambda m: fn(m.get_value_as_bool()))

    @staticmethod
    def _combo(items, index, fn):
        combo = ui.ComboBox(index, *items)
        combo.model.add_item_changed_fn(lambda m, _: fn(m.get_item_value_model().as_int))
        return combo

    # ------------------------------------------------------------ layout

    def _build(self):
        ext, rig, p = self.ext, self.ext.rig, self.ext.player
        with ui.ScrollingFrame():
            with ui.VStack(spacing=4, height=0):
                self._status = ui.Label("", word_wrap=True, height=0)
                self._check("show skeleton", rig.visible, ext.set_visible)
                self._check("colliders (robots are pushed by it)", rig.collide, ext.set_collide)
                self._check("colour joints by load level (else left / right)", ext.color_by_risk, ext.set_color_by_risk)
                self._check("follow the person (/World/Cameras/Follow)", ext.follow, ext.set_follow)
                self._check("plan view (Top camera, see-through ceiling)", ext.plan, ext.set_plan)
                ui.Button("Look-through camera at the webcam (/World/Cameras/Webcam)", height=24,
                          clicked_fn=ext.load_webcam_camera)
                ui.Label("Green ok, amber caution, red overload (REBA band edges); dark = joint not seen by the camera.",
                         word_wrap=True, height=0, style=HINT)

                with ui.CollapsableFrame("Replay and posture analysis", height=0):
                    with ui.VStack(spacing=4, height=0):
                        found = session.sessions()
                        names = [s.name for s in found]
                        self._pick = names.index(p.name) if p is not None and p.name in names else 0
                        with ui.HStack(height=24, spacing=4):
                            ui.Label("session", width=60)
                            if names:
                                self._combo([session.title(s) for s in found], self._pick,
                                            lambda i: setattr(self, "_pick", i))
                            else:
                                ui.Label("none in recordings/", style=HINT)
                            ui.Button("Load", width=50, clicked_fn=lambda: names and ext.load_session(names[self._pick]))
                            ui.Button("Refresh", width=60, clicked_fn=self.rebuild)
                        ui.Button("Simulate the virtual occupant in the twin as it is now", height=24,
                                  clicked_fn=ext.simulate)
                        if p is not None:
                            self._build_replay(ext, p)
                        self._message = ui.Label(ext.message, word_wrap=True, height=0, style=HINT)

                with ui.CollapsableFrame("Joint angles [deg]", height=0, collapsed=p is not None):
                    with ui.VStack(spacing=1, height=0):
                        for name in body.ANGLE_NAMES:
                            with ui.HStack(height=18):
                                ui.Label(name, width=150)
                                self._angles[name] = ui.Label("-", width=60)
                        ui.Label("Vector angles from the 3D landmarks (hfetwin.body.ANGLE_HELP); '-' when a landmark "
                                 "is hidden. Twist about a limb's own axis is not measured.",
                                 word_wrap=True, height=0, style=HINT)

    def _build_replay(self, ext, p):
        with ui.HStack(height=26, spacing=4):
            self._play = ui.Button("Play", clicked_fn=ext.toggle_play)
            ui.Button("|< event", width=70, clicked_fn=lambda: ext.jump(-1))
            ui.Button("event >|", width=70, clicked_fn=lambda: ext.jump(+1))
            ui.Button("Back to live", width=90, clicked_fn=ext.unload)
        with ui.HStack(height=22, spacing=4):
            ui.Label("speed", width=60)
            self._combo([f"{s:g}x" for s in SPEEDS], SPEEDS.index(p.speed) if p.speed in SPEEDS else 2,
                        lambda i: ext.set_speed(SPEEDS[i]))
        self._slider = ui.FloatSlider(min=0.0, max=max(p.duration, 0.01), step=0.05, height=22)
        self._slider.model.add_value_changed_fn(self._on_slider)
        self._now = ui.Label("", word_wrap=True, height=0)
        s = p.analysis["summary"]
        ui.Label((f"A person in view {s['present_s']:.0f} of {s['duration_s']:.0f} s: REBA mean {s['reba']['mean']:.1f}, max "
                  f"{s['reba']['max']}; time per risk band: "
                  + ", ".join(f"{k} {v:.0f}%" for k, v in s["reba"]["time_pct"].items() if v > 0)
                  + f". All REBA inputs seen in {s['complete_pct']:.0f}% of frames.") if s["reba"]["mean"] is not None
                 else "Nobody was in view in this session.", word_wrap=True, height=0)
        if "validation" in s:
            v = s["validation"]
            ui.Label(f"Against the virtual ground truth: REBA within 1 point {v['reba_within1_pct']:.0f}%, risk band "
                     f"{v['risk_exact_pct']:.0f}%; overload events {v['detected_true_events']}/{v['true_events']} found, "
                     f"{v['false_events']} false ({v['false_confirmed_events']} confirmed).", word_wrap=True, height=0,
                     style=HINT)
        ui.Label(f"Overload events ({len(p.analysis['events'])}): click to jump", height=0)
        for k, e in enumerate(p.analysis["events"], 1):
            ui.Button(f"#{k}  {e['start']:5.1f} s  {REGION_WORD[e['region']]} {e['peak_deg']:.0f} deg, {e['duration']:.1f} s, "
                      f"near {e['near']}" + (f" ({e['activity']})" if e["activity"] else "")
                      + ("" if e["confirmed"] else " - estimated, joint not seen"),
                      height=22, alignment=ui.Alignment.LEFT_CENTER,
                      clicked_fn=lambda t=e["start"]: ext.seek(t - 0.5, pause=True))
        with ui.HStack(height=22, spacing=4):
            for label, key in (("path", "show_path"), ("event pins", "show_events"), ("heat map", "show_heat")):
                ui.Label(label, width=70)
                w = ui.CheckBox(width=30)
                w.model.set_value(getattr(ext.overlays, key))
                w.model.add_value_changed_fn(lambda m, k=key: ext.set_overlay(**{k: m.get_value_as_bool()}))
        ui.Button("Re-analyse against the twin as it is now (moved furniture, edited windows)", height=24,
                  clicked_fn=ext.reanalyze)

    def _on_slider(self, model):
        p = self.ext.player
        if p is not None and abs(model.get_value_as_float() - p.time) > 1e-3:
            self.ext.seek(model.get_value_as_float())

    # ------------------------------------------------------------ periodic refresh

    def refresh(self):
        if self._status is None:
            return
        ext, p = self.ext, self.ext.player
        self._status.text = ext.status_text()
        angles, levels, info = ext.current()
        for name, label in self._angles.items():
            v = angles.get(name) if angles else None
            label.text = "-" if v is None else f"{v:6.1f}"
        if p is not None and self._now is not None:
            self._play.text = "Pause" if p.playing else "Play"
            if abs(self._slider.model.get_value_as_float() - p.time) > 1e-3:
                self._slider.model.set_value(p.time)
            if info and "reba" in info:
                rows = [f"t {info['t']:5.1f} s   {info['activity'] or '-'}"
                        + (f"   load {info['load']:.0f} kg" if info["load"] else "") + ("   seated" if info["seated"] else ""),
                        f"REBA {info['reba']} ({info['risk']} risk), hands near {info['near']}"]
                rows += [f"  {REGION_WORD[r]:14s} {info['angles_used'][r]:6.1f} deg  {LEVEL_WORD[levels[r]]}"
                         for r in ergonomics.REGIONS]
                self._now.text = "\n".join(rows)
            else:
                self._now.text = f"t {p.time:5.1f} s   (no person in this frame)"
        self._message.text = ext.message
