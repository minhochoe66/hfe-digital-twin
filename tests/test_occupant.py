"""Virtual occupant and the whole offline pipeline (occupant -> session files -> analysis).

    .venv-pose/bin/python tests/test_occupant.py

1. the scripted routine is physically plausible: planted feet do not slide, feet stay on / above the
   floor, the pelvis never passes through furniture
2. the webcam model: field of view and furniture occlusion
3. with perfect perception (noise 0) the recorded session analyses back to the ground truth exactly;
   with the default noise every true overload event is still found and no event from seen joints is false
4. a layout that blocks the way does not break the path planning
"""

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hfetwin import body, camera, ergonomics, load_scene, occupant as oc, room, session  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok)))
    print(f"[test] {'PASS' if ok else 'FAIL'}  {name}  {detail}")


scene = load_scene()
F = room.Furniture(scene)
r = oc.routine(F, scene)
t, Q, labels = r["t"], r["Q"], r["activity"]
P = oc.landmarks(Q)
check("routine length and activities", 60 < t[-1] < 120 and len(set(labels)) >= 10 and not r["notes"],
      f"{t[-1]:.0f} s, {len(set(labels))} activities; roles {r['roles']}")

slide, depth = 0.0, 0.0
for s, side in (("l", "left"), ("r", "right")):
    a = Q[:, oc.ANKLE[s]]
    planted = (a[1:, 2] < oc.ANKLE_Z + 1e-3) & (a[:-1, 2] < oc.ANKLE_Z + 1e-3)
    slide = max(slide, (np.linalg.norm(np.diff(a[:, :2], axis=0), axis=1)[planted] * 30).max())
    depth = min(depth, P[:, [body.LM[f"{side}_heel"], body.LM[f"{side}_foot_index"]], 2].min() - body.FOOT_Z)
check("planted feet do not slide, feet never below the floor", slide < 0.02 and depth > -1e-3,
      f"max planted foot speed {slide * 100:.1f} cm/s, lowest heel / toe {depth * 1000:+.1f} mm")

pelvis = body.pelvis(P)
no_chairs = room.Furniture({**scene, "objects": [o for o in scene["objects"] if o["category"] != "chair"]})
over = no_chairs.height_at(pelvis[:, :2])
check("pelvis never passes through furniture (chairs are sat on)", (over < 0.05).all(),
      f"highest furniture under the pelvis: {over.max():.2f} m")

eye, look = oc.webcam_pose(scene)
cam = camera.virtual(eye, look)
behind = np.array([eye - 0.5 * (look - eye) / np.linalg.norm(look - eye), look])
check("webcam model: field of view", camera.in_view(behind, cam).tolist() == [False, True])
desk = F.center[F.index(r["roles"]["desk"])]
check("webcam model: furniture occlusion", F.blocked(cam["C"], np.array([[*desk, 0.2], [*desk, 2.2]])).tolist()
      == [True, False])

free = F.walkable(0.22)
split = free.copy()
split[split.shape[0] // 2 - 1:split.shape[0] // 2 + 1, :] = False  # a wall of furniture across the room
a, b = F.cells[split][0], F.cells[split][-1]
path, reached = oc.plan(split, F, a, b)
check("a layout that cuts the room in two: the path stops short instead of failing",
      not reached and np.linalg.norm(path[-1] - b) > 0.1, f"stopped {np.linalg.norm(path[-1] - b):.2f} m short")

with tempfile.TemporaryDirectory() as tmp:
    for noise, name in ((0.0, "exact"), (1.0, "noisy")):
        sim = oc.simulate(scene, noise=noise)
        out = oc.save(sim, Path(tmp) / name)
        s = session.Session(out)
        a = ergonomics.analyze(s, F, scene)
        v = a["summary"]["validation"]
        ok = v["detected_true_events"] == v["true_events"] > 0 and v["false_confirmed_events"] == 0
        if noise == 0:
            mae = max(v["angle_mae_deg"].values())
            check("noise 0: session files analyse back to the ground truth (0.1 mm landmark rounding)",
                  ok and v["reba_exact_pct"] >= 99.5 and mae < 0.05,
                  f"REBA exact {v['reba_exact_pct']}%, worst angle MAE {mae:.3f} deg, "
                                  f"events {v['detected_true_events']}/{v['true_events']}")
            check("session round trip keeps frames, annotations and angles",
                  len(s.t) == len(sim["t"]) and (s.activity == sim["activity"]).all()
                  and np.allclose(s.load, sim["load"]) and np.allclose(s.P, np.round(sim["landmarks"], 4)))
        else:
            check("default noise: all true overload events found, no false one among those the camera saw", ok,
                  f"REBA within 1 point {v['reba_within1_pct']}%, events {v['detected_true_events']}/{v['true_events']}, "
                  f"false {v['false_events']} (confirmed {v['false_confirmed_events']})")

failed = [n for n, ok in results if not ok]
print(f"[test] {len(results) - len(failed)}/{len(results)} passed" + (f"; failed: {failed}" if failed else ""))
sys.exit(1 if failed else 0)
