import asyncio
import datetime as dt
import json
import socket
import time
from collections import deque

import carb
import numpy as np
import omni.ext
import omni.kit.app
import omni.usd

from .player import Player, current_scene, live_levels
from .rig import CAMERA, FOLLOW, HumanRig, Overlays, follow_camera, plan_view, reactivate, set_webcam_camera
from .window import MocapWindow
from hfetwin import RECORDINGS, body, ergonomics, load_scene, occupant, room  # noqa: E402

TIMEOUT_S = 1.0             # hide the live skeleton (and switch its colliders off) after this long without a person

_instance = None


def get_instance():
    return _instance


def show_in_viewport(camera_path):
    """Look through a camera in the active viewport (no-op without a viewport, e.g. headless)."""
    try:
        from omni.kit.viewport.utility import get_active_viewport
    except ImportError:
        return
    viewport = get_active_viewport()
    if viewport is not None:
        viewport.camera_path = camera_path


class Receiver:
    """Non-blocking UDP socket; poll() drains it and returns the newest datagram."""

    def __init__(self, host, port):
        self.address = f"udp://{host}:{port}"
        self.error = None
        self.arrivals = deque(maxlen=60)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.sock.bind((host, port))
        except OSError as exc:
            self.error = f"cannot listen on {self.address}: {exc}"
            carb.log_error(f"[twin.mocap] {self.error}")
        self.sock.setblocking(False)

    def poll(self):
        latest = None
        while self.error is None:
            try:
                data = self.sock.recv(65535)
            except (BlockingIOError, InterruptedError):
                break
            try:
                latest = json.loads(data)
            except ValueError:
                continue
            self.arrivals.append(time.time())
        return latest

    @property
    def rate(self):
        a = self.arrivals
        return (len(a) - 1) / (a[-1] - a[0]) if len(a) > 1 and a[-1] > a[0] and time.time() - a[-1] < TIMEOUT_S else 0.0

    def close(self):
        self.sock.close()


class TwinMocapExtension(omni.ext.IExt):
    """Live skeleton from tools streaming datagrams (webcam or virtual occupant), and replay of recorded
    sessions with their posture analysis (REBA, overload events) in the twin."""

    def on_startup(self, ext_id):
        global _instance
        _instance = self
        settings = carb.settings.get_settings()
        self.receiver = Receiver(settings.get("/exts/twin.mocap/host"), int(settings.get("/exts/twin.mocap/port")))
        self.rig, self.overlays, self.player = HumanRig(), Overlays(), None
        self.color_by_risk, self.follow, self.plan = True, False, False
        self.follow_target, self.reactivate = None, []
        self.furniture = room.Furniture(load_scene())
        self.last, self.last_rx, self.latency_ms, self.was_live = None, 0.0, None, False
        self.ui_t = self.tick_t = time.time()
        self.overlay_stage, self.message = None, ""
        self.win = MocapWindow(self)
        self._task = asyncio.ensure_future(self._loop())

    async def _loop(self):
        app = omni.kit.app.get_app()
        while True:
            await app.next_update_async()
            try:
                self.tick()
            except Exception as exc:                              # keep running after a bad datagram / frame
                carb.log_error(f"[twin.mocap] {exc}")

    @property
    def stage(self):
        return omni.usd.get_context().get_stage()

    def live_people(self):
        live = self.last is not None and time.time() - self.last_rx < TIMEOUT_S
        return self.last["people"] if live else []

    def tick(self):
        now = time.time()
        dt_s, self.tick_t = now - self.tick_t, now
        pkt = self.receiver.poll()                                # drained in both modes
        if pkt is not None:
            self.last, self.last_rx = pkt, now
            self.latency_ms = 1000 * (now - pkt.get("t_capture", now))
        stage = self.stage
        if self.reactivate and stage is not None:                # second half of plan_view()
            reactivate(stage, self.reactivate)
            self.reactivate = []
        if self.player is not None:
            if self.player.step(dt_s) or self.rig.dirty or self.rig.stage != stage:
                self.show_frame()
            if self.overlay_stage is not stage:
                self.build_overlays()
        else:
            people = self.live_people()
            live = bool(people)
            if pkt is not None or live != self.was_live or self.rig.dirty:
                levels = {int(p["id"]): live_levels(p, self.furniture) for p in people} if self.color_by_risk else None
                self.rig.apply(stage, people, levels)
            self.was_live = live
        if self.follow:
            self.update_follow()
        if now - self.ui_t > 0.1:
            self.ui_t = now
            self.win.refresh()

    # ------------------------------------------------------------ what the panel shows

    def status_text(self):
        r = self.receiver
        if self.player is not None:
            p = self.player
            return (f"REPLAY {p.name}: {p.time:5.1f} / {p.duration:.1f} s, "
                    f"{'playing' if p.playing else 'paused'} at {p.speed:g}x (live datagrams are ignored)")
        if r.error:
            return r.error
        if self.last is None:
            return f"waiting for scripts/pose_stream.py or scripts/simulate_occupant.py --stream on {r.address}"
        lines = [f"LIVE {r.address}: {r.rate:.1f} datagrams/s, capture -> here {self.latency_ms:.0f} ms"]
        mode = self.last.get("mode")
        if mode == "center":
            lines.append("CENTER mode (pose_stream.py --center): pinned to the room centre, joint motion only")
        elif mode == "virtual":
            lines.append(f"VIRTUAL occupant: {self.last.get('activity', '')}")
        elif not self.last.get("calibrated", False):
            lines.append("UNCALIBRATED webcam (calib/camera.json missing): positions are a guess")
        people = self.live_people()
        if not people:
            lines.append("no person in view")
        for p in people:
            pel = body.pelvis(p["p"])
            lines.append(f"person {p['id']}: pelvis ({pel[0]:.2f}, {pel[1]:.2f}, {pel[2]:.2f}) m")
        return "\n".join(lines)

    def current(self):
        """(angles {name: deg or None}, levels {region: level} or None, replay info or None) of person 0."""
        if self.player is not None:
            people, levels, info = self.player.frame()
            return (people[0]["angles"] if people else None), levels.get(0), info
        people = self.live_people()
        if not people:
            return None, None, None
        return people[0]["angles"], live_levels(people[0], self.furniture), None

    # ------------------------------------------------------------ live / display switches

    def set_visible(self, value):
        self.rig.visible, self.rig.dirty = bool(value), True

    def set_collide(self, value):
        self.rig.collide, self.rig.dirty = bool(value), True

    def set_color_by_risk(self, value):
        self.color_by_risk, self.rig.dirty = bool(value), True

    def set_overlay(self, **flags):
        for k, v in flags.items():
            setattr(self.overlays, k, bool(v))
        self.build_overlays()

    def set_follow(self, value):
        self.follow, self.follow_target = bool(value), None
        if self.follow and self.update_follow():
            show_in_viewport(FOLLOW)

    def update_follow(self):
        """Keep /World/Cameras/Follow on the person (smoothed; snaps after a jump). False without a person."""
        if self.player is not None:
            pelvis = self.player.session.pelvis[self.player.index]
        else:
            people = self.live_people()
            pelvis = body.pelvis(people[0]["p"]) if people else np.full(3, np.nan)
        stage = self.stage
        if stage is None or not np.isfinite(pelvis).all():
            return False
        self.follow_target = pelvis if self.follow_target is None else 0.85 * self.follow_target + 0.15 * pelvis
        follow_camera(stage, self.follow_target, self.furniture.poly.mean(0))
        return True

    def set_plan(self, value):
        self.plan = bool(value)
        if self.stage is not None:
            self.reactivate = plan_view(self.stage, self.plan)
            show_in_viewport("/World/Cameras/Top" if self.plan else "/OmniverseKit_Persp")

    def load_webcam_camera(self):
        stage = self.stage
        path = self.player.session.path / "camera.json" if self.player is not None else CAMERA
        if stage is None or not path.exists():
            carb.log_warn(f"[twin.mocap] {path} not found: run scripts/calibrate_camera.py room")
            return None
        return set_webcam_camera(stage, path)

    # ------------------------------------------------------------ replay

    def base_scene(self):
        """The twin definition being edited in the Digital Twin panel (unsaved edits included), else scene.json."""
        try:
            import twin.control as tc
            ext = tc.get_instance()
            if ext is not None:
                return ext.ctrl.scene
        except ImportError:
            pass
        return load_scene()

    def load_session(self, name):
        path = RECORDINGS / name
        self.player = Player(path, current_scene(self.stage, self.base_scene()))
        if (path / "camera.json").exists() and self.stage is not None:
            set_webcam_camera(self.stage, path / "camera.json")
        self.message = f"loaded {name}: {len(self.player.analysis['events'])} overload events"
        self.build_overlays()
        self.show_frame()
        self.win.rebuild()

    def unload(self):
        self.player = None
        self.overlays.clear(self.stage)
        self.overlay_stage, self.rig.dirty, self.message = None, True, ""
        self.win.rebuild()

    def show_frame(self):
        people, levels, _ = self.player.frame()
        self.rig.apply(self.stage, people, levels if self.color_by_risk else None)

    def build_overlays(self):
        self.overlay_stage = self.stage
        if self.player is not None:
            self.overlays.build(self.stage, self.player.analysis, self.player.heat)

    def toggle_play(self):
        p = self.player
        if p.time >= p.duration:
            p.seek(0.0)
        p.playing = not p.playing

    def seek(self, t, pause=False):
        if self.player is not None:
            self.player.seek(t)
            self.follow_target = None
            self.player.playing = self.player.playing and not pause
            self.show_frame()

    def jump(self, direction):
        t = self.player.event_time(direction)
        if t is not None:
            self.seek(t, pause=True)

    def set_speed(self, speed):
        self.player.speed = float(speed)

    def reanalyze(self):
        """Analyse the loaded session again against the twin as it is now (furniture moved in the viewport,
        windows edited in the Digital Twin panel) and save it to <session>/analysis."""
        self.player.analyze(current_scene(self.stage, self.base_scene()))
        self.furniture = self.player.furniture
        ergonomics.save(self.player.analysis, self.player.session.path / "analysis")
        self.message = f"re-analysed against the current layout: {len(self.player.analysis['events'])} overload events"
        self.build_overlays()
        self.rig.dirty = True
        self.win.rebuild()

    def simulate(self):
        """Run the virtual occupant through the twin as it is now and replay the new session."""
        scene = current_scene(self.stage, self.base_scene())
        sim = occupant.simulate(scene)
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        sim["meta"].update(started=stamp, scene="current twin layout (Isaac Sim)")
        out = occupant.save(sim, RECORDINGS / f"{stamp}_virtual", t0=time.time())
        self.load_session(out.name)
        ergonomics.save(self.player.analysis, out / "analysis")

    def on_shutdown(self):
        global _instance
        if self._task:
            self._task.cancel()
        self.receiver.close()
        self.win.destroy()
        _instance = None
