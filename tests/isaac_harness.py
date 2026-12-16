"""Start-up, checks and renders shared by the headless Isaac Sim tests (tests/isaac_*.py).

    stage = isaac_harness.start("twin.control", "twin.mocap", port=9871)   # before any omni / pxr import
    check("name", ok, "detail")
    ...
    isaac_harness.finish(out / "test_twin_x.json")
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
app = None
results = []


def start(*extensions, port=None):
    """Kit headless (isaac_harness.app) with the extensions enabled; returns the stage once twin.control has
    opened room_twin.usd. port: UDP port of twin.mocap, so a running Isaac Sim on 9870 does not interfere."""
    global app
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})
    sys.path.insert(0, str(ROOT))                     # hfetwin
    import carb.settings
    import omni.kit.app
    import omni.usd
    if port is not None:
        carb.settings.get_settings().set("/exts/twin.mocap/port", port)
    manager = omni.kit.app.get_app().get_extension_manager()
    manager.add_path(str(ROOT / "exts"))
    for name in extensions:
        manager.set_extension_enabled_immediate(name, True)
    import twin.control as tc
    for _ in range(3000):
        pump()
        ext = tc.get_instance()
        if ext and ext.ctrl.stage_is_twin() and omni.usd.get_context().get_stage_loading_status()[2] == 0:
            break
    pump(5)
    return omni.usd.get_context().get_stage()


def log(msg):
    """print() output is lost when SimulationApp.close() exits the process; write and flush directly."""
    sys.__stdout__.write(msg + "\n")
    sys.__stdout__.flush()


def pump(n=1):
    for _ in range(n):
        app.update()


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    log(f"[test] {'PASS' if ok else 'FAIL'}  {name}  {detail}")


def render(camera, path, size=(1280, 720), warmup=0, each=None):
    """Save the camera's RGB image to path; each() runs before every update (e.g. to keep a stream alive)."""
    import numpy as np
    import omni.replicator.core as rep
    from PIL import Image
    rp = rep.create.render_product(camera, size)
    annot = rep.AnnotatorRegistry.get_annotator("rgb")
    annot.attach(rp)
    for _ in range(warmup):
        if each:
            each()
        pump()
    for _ in range(10):                               # a new render product can return empty data at first
        if each:
            each()
        rep.orchestrator.step(rt_subframes=16)
        data = np.asarray(annot.get_data())
        if data.ndim == 3 and data.shape[0] > 0:
            break
    annot.detach()
    rp.destroy()
    Image.fromarray(data[..., :3].astype(np.uint8)).save(path)
    return path


def finish(json_path):
    """Write the results, print the summary and close Kit."""
    failed = [name for name, ok, _ in results if not ok]
    Path(json_path).write_text(json.dumps([{"check": n, "ok": ok, "detail": d} for n, ok, d in results], indent=1))
    log(f"[test] {len(results) - len(failed)}/{len(results)} passed" + (f"; failed: {failed}" if failed else ""))
    app.close()
