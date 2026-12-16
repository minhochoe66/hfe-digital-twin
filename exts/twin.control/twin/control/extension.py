import asyncio
import time

import carb
import omni.ext
import omni.kit.app
import omni.usd

from .controller import TwinController, usd_scene
from .window import TwinWindow

_instance = None


def get_instance():
    return _instance


async def _wait_for_app_and_viewport(timeout_s=180.0):
    """Wait until Isaac Sim has finished its own startup stage and the viewport renders.

    Isaac Sim creates a new stage at startup and waits for a viewport frame before it
    reports "App is loaded". Swapping the stage before that crashes the RTX Hydra
    engine (HdxFreeCameraSceneDelegate during closeUsd/reopenUsd), so only open the
    twin once the app is ready, the startup stage is loaded and the viewport has
    rendered for a while. Returns False if that never happens (e.g. no viewport).
    """
    app = omni.kit.app.get_app()
    ctx = omni.usd.get_context()
    deadline = time.time() + timeout_s
    while not app.is_app_ready():
        if time.time() > deadline:
            return False
        await app.next_update_async()
    try:
        from omni.kit.viewport.utility import get_active_viewport, next_viewport_frame_async
    except ImportError:
        return True                                    # no viewport in this app: nothing to race with
    no_viewport_deadline = time.time() + 20.0
    while True:
        viewport = get_active_viewport()
        if viewport is not None and ctx.get_stage() is not None and ctx.get_stage_loading_status()[2] == 0:
            break
        if viewport is None and time.time() > no_viewport_deadline:
            return ctx.get_stage_loading_status()[2] == 0   # headless without a viewport: nothing to race with
        if time.time() > deadline:
            return False
        await app.next_update_async()
    await next_viewport_frame_async(viewport, 30)
    for _ in range(30):
        await app.next_update_async()
    return True


class TwinControlExtension(omni.ext.IExt):
    """Opens the twin stage once the app is ready and runs the Digital Twin panel."""

    def on_startup(self, ext_id):
        global _instance
        _instance = self
        for key in usd_scene.FRACTIONAL_CUTOUT:        # the glazing is a partly transparent (cutout) pane
            carb.settings.get_settings().set(key, True)
        self.ctrl = TwinController()
        self.win = TwinWindow(self.ctrl)
        self._task = asyncio.ensure_future(self._loop())

    async def _loop(self):
        app = omni.kit.app.get_app()
        if await _wait_for_app_and_viewport():
            if not self.ctrl.stage_is_twin():
                await omni.usd.get_context().open_stage_async(str(self.ctrl.stage_path))
                carb.log_warn(f"[twin.control] opened {self.ctrl.stage_path}")
        else:
            carb.log_warn("[twin.control] app/viewport not ready; use 'Open twin stage' in the panel")
        self.ctrl.dirty.add("daylight")               # fills in the sun / window-facing readout
        while True:
            await app.next_update_async()
            if self.ctrl.dirty:
                try:
                    self.ctrl.flush()
                except Exception as exc:              # keep the panel alive on a bad edit
                    carb.log_error(f"[twin.control] {exc}")
                self.win.refresh()

    def on_shutdown(self):
        global _instance
        if self._task:
            self._task.cancel()
        self.win.destroy()
        _instance = None
