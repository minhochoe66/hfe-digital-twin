"""Body model and webcam geometry, offline (no webcam, no Isaac Sim).

    .venv-pose/bin/python tests/test_body.py

1. posture angles: exact round trip through the occupant kinematics, knee angle from the leg IK,
   continuous shoulder angles overhead, hidden landmarks
2. webcam pose from clicked room points (synthetic camera, 1 px click noise), with and without intrinsics
3. MediaPipe-like output (hip-centred, ray-aligned, average-size body, 1 px noise) lifted back into the room
4. --center mode: pinned placement, levelling
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hfetwin import body, camera, load_scene, occupant as oc, room, webcam  # noqa: E402

rng = np.random.default_rng(0)
results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok)))
    print(f"[test] {'PASS' if ok else 'FAIL'}  {name}  {detail}")


def pose(xy=(2.0, 2.4), yaw=0.0, **angles):
    return oc.landmarks(oc.standing(xy, yaw, **angles))[0]


scene = load_scene()

# 1. posture angles -------------------------------------------------------------
Q = np.repeat(oc.standing((2.0, 2.4), 0.0)[None], 200, 0)
upper = ["trunk_flex", "trunk_lat", "trunk_twist", "neck_flex", "shoulder_flex_l", "shoulder_abd_l", "elbow_flex_l",
         "shoulder_flex_r", "shoulder_abd_r", "elbow_flex_r"]
lo = np.array([-20, -25, -40, -30, -60, -20, 0, -60, -20, 0])
hi = np.array([85, 25, 40, 60, 170, 120, 150, 170, 120, 150])
Q[:, [oc.I[k] for k in upper]] = rng.uniform(lo, hi, (len(Q), len(upper)))
for s in "lr":                                                      # elevation (swing magnitude) up to 170 deg
    f, a = Q[:, oc.I[f"shoulder_flex_{s}"]], Q[:, oc.I[f"shoulder_abd_{s}"]]
    k = np.minimum(1.0, 170.0 / np.hypot(f, a))
    Q[:, oc.I[f"shoulder_flex_{s}"]], Q[:, oc.I[f"shoulder_abd_{s}"]] = f * k, a * k
Q[:, oc.I["yaw"]] = rng.uniform(-180, 180, len(Q))
A = body.angles(oc.landmarks(Q))
err = max(np.abs(A[k] - Q[:, oc.I[k]]).max() for k in upper)
check("angles reproduce the kinematic state (200 random postures)", err < 1e-6, f"worst {err:.1e} deg")

q = oc.standing((2.0, 2.4), 30.0)
q[oc.I["z"]] = 0.80
L = np.hypot(0.80 - oc.ANKLE_Z, 0.0)
want = 2 * np.degrees(np.arccos(L / 2 / oc.THIGH))
got = body.angles(oc.landmarks(q))["knee_flex_l"][0]
check("knee angle of the leg IK", abs(got - want) < 1e-6, f"{got:.2f} deg for a 0.80 m pelvis")

a = body.joint_angles(pose(shoulder_flex_r=150.0, shoulder_abd_r=0.0))
b = body.joint_angles(pose(shoulder_flex_r=0.0, shoulder_abd_r=150.0))
check("overhead arms: flexion and abduction stay apart (no projection flips)",
      abs(a["shoulder_flex_r"] - 150) < 0.1 and abs(a["shoulder_abd_r"]) < 0.1 and abs(b["shoulder_abd_r"] - 150) < 0.1
      and abs(b["shoulder_flex_r"]) < 0.1 and abs(a["shoulder_elev_r"] - 150) < 0.1,
      f"forward: flex {a['shoulder_flex_r']}, abd {a['shoulder_abd_r']}; sideways: flex {b['shoulder_flex_r']}, "
      f"abd {b['shoulder_abd_r']}")
vis = np.ones(33)
vis[body.LM["left_knee"]] = 0.2
check("hidden landmark -> angle None", body.joint_angles(pose(), vis)["knee_flex_l"] is None)

# 2. webcam pose from clicked room points -----------------------------------------
size = (1280, 720)
K_true = camera.intrinsics_guess(size)
K_true[0, 0] = K_true[1, 1] = 0.97 * K_true[0, 0]                  # real lens differs from the FOV guess
eye, look = oc.webcam_pose(scene)                                  # the room's webcam, aimed a little off
true = {"size": size, "K": K_true, "dist": np.array([-0.06, 0.0, 0.0, 0.0, 0.0]), "calibrated": True,
        "C": eye, "R": camera.look_at(eye, look + [0.2, -0.1, 0.3])}
obj = np.array([m["xyz"] for m in room.room_landmarks(scene)])
uv, depth = camera.project(obj, true)
seen = camera.in_view(obj, {**true, "dist": np.zeros(5)}, margin_px=5)   # judged without distortion, which folds
                                                                          # points far outside the view back into it
clicks = uv[seen] + rng.normal(0, 1.0, (seen.sum(), 2))
for label, K, dist in (("with intrinsics", true["K"], true["dist"]), ("focal + k1 from clicks", None, None)):
    cam, _ = webcam.solve_room_camera(obj[seen], clicks, size, K, dist)
    dpos = np.linalg.norm(cam["C"] - true["C"])
    drot = np.degrees(np.arccos(np.clip((np.trace(cam["R"].T @ true["R"]) - 1) / 2, -1, 1)))
    check(f"camera pose from {seen.sum()} clicked points, {label}", dpos < (0.05 if K is not None else 0.10) and drot < 1.0,
          f"position error {100 * dpos:.1f} cm, rotation error {drot:.2f} deg, rms {cam['rms_px']:.2f} px")

# 3. MediaPipe-like output lifted into the room ------------------------------------
s_true, scale, errs = 1.08, webcam.BodyScale(), []
for frame in range(40):
    P = pose(look[:2] + [0.01 * frame, 0.0], -120.0 + frame, trunk_flex=10.0, shoulder_flex_l=20.0, shoulder_flex_r=60.0,
             elbow_flex_l=10.0, elbow_flex_r=80.0)
    ground = body.pelvis(P) * [1, 1, 0]
    P = ground + s_true * (P - ground)                                # the person is 8 % larger than average
    P[:, 2] += body.FOOT_Z - P[body.FEET, 2].min()
    uv = camera.project(P, true)[0] + rng.normal(0, 1.0, (33, 2))
    Xc = (P - true["C"]) @ true["R"]
    hip = Xc[body.HIPS].mean(0)
    W = ((Xc - hip) @ webcam.ray_rotation(hip)) / s_true             # body axes along the view ray, average size
    P_est, _ = webcam.lift_pose(uv, W, np.full(33, 0.95), true, scale)
    errs.append(np.linalg.norm(P_est - P, axis=1).mean())
check("body scale from floor contact", abs(scale.value - s_true) < 0.02, f"{scale.value:.3f} (true {s_true})")
check("lifted landmarks match the room position", errs[-1] < 0.03,
      f"mean landmark error first frame {100 * errs[0]:.1f} cm (scale not converged), last {100 * errs[-1]:.1f} cm")
a_est, a_true = body.joint_angles(P_est), body.joint_angles(P)
worst = max(abs(a_est[k] - a_true[k]) for k in body.ANGLE_NAMES)
check("angles survive the lifting", worst < 3.0, f"worst angle error {worst:.1f} deg")

# 4. --center: no calibration, pinned to the room centre ---------------------------
eye, _ = oc.webcam_pose(scene)
center, R_body, pitch = webcam.center_placement(scene, eye)
P = pose(center, 40.0, trunk_flex=15.0, shoulder_flex_l=30.0, shoulder_flex_r=90.0, elbow_flex_l=45.0)
cam = {"C": eye, "R": camera.look_at(eye, [center[0], center[1], 1.0])}
Xc = (P - cam["C"]) @ cam["R"]
W = (Xc - Xc[body.HIPS].mean(0)) @ webcam.ray_rotation(Xc[body.HIPS].mean(0))
P_est = webcam.place_body(W, R_body, center)
err = np.linalg.norm(P_est - P, axis=1).mean()
check("--center: pelvis at the centre, feet on the floor, same posture and heading",
      np.allclose(body.pelvis(P_est)[:2], center) and abs(P_est[body.FEET, 2].min() - body.FOOT_Z) < 1e-9 and err < 0.02,
      f"pitch {pitch:.1f} deg, mean landmark error {100 * err:.1f} cm")
P = pose(center, -30.0)
Xc = (P - cam["C"]) @ cam["R"]
W = (Xc - Xc[body.HIPS].mean(0)) @ webcam.ray_rotation(Xc[body.HIPS].mean(0))
_, R_flat, _ = webcam.center_placement(scene, eye, pitch_deg=0.0)
before = body.joint_angles(webcam.place_body(W, R_flat, center))["trunk_flex"]
R_lev, tilt = webcam.level_rotation(W, R_flat, np.ones(33))
after = body.joint_angles(webcam.place_body(W, R_lev, center))["trunk_flex"]
check("--center: levelling fixes a figure tilted by a wrong pitch", abs(after - 2.0) < 1.0,
      f"trunk_flex {before:.1f} -> {after:.1f} deg (true 2.0, tilt {tilt:.1f} deg)")

failed = [n for n, ok in results if not ok]
print(f"[test] {len(results) - len(failed)}/{len(results)} passed" + (f"; failed: {failed}" if failed else ""))
sys.exit(1 if failed else 0)
