"""Headless check of the live skeleton of the twin.mocap extension.

Sends pose datagrams the way scripts/pose_stream.py does and checks that the stick figure follows
them, is coloured by load level (or by side), lives only in the session layer (never saved into
room_twin.usd), pushes a dynamic ball while the simulation runs (stand-in for a robot), disappears
when the stream stops, and that the webcam camera prim matches a camera file. Renders the person
into usd/renders/mocap_test.png.

    ./isaac_python.sh tests/isaac_mocap.py 
"""

import argparse
import json
import socket
import tempfile
import time
from pathlib import Path

import isaac_harness as harness
from isaac_harness import check, pump

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", default=None, help="default: rooms/<room>/usd/renders")
ap.add_argument("--port", type=int, default=9871, help="test port, so a running Isaac Sim on 9870 does not interfere")
args = ap.parse_args()

stage = harness.start("twin.control", "twin.mocap", port=args.port)          # twin.control opens room_twin.usd

import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.ui  # noqa: E402
from omni.physx import get_physx_interface  # noqa: E402
from pxr import Gf, Usd, UsdGeom, UsdPhysics  # noqa: E402

from hfetwin import ROOM, body, camera, occupant  # noqa: E402
import twin.mocap as tm  # noqa: E402
from twin.mocap import rig as tm_rig  # noqa: E402

mocap = tm.get_instance()


host, port = mocap.receiver.address.replace("udp://", "").split(":")
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
seq = 0


def pose(xy, yaw=0.0, **angles):
    return occupant.landmarks(occupant.standing(xy, yaw, **angles))[0]


def send(P, vis=None):
    global seq
    vis = np.ones(33) if vis is None else vis
    person = {"id": 0, "p": np.round(P, 5).tolist(), "vis": vis.tolist(), "angles": body.joint_angles(P, vis), "scale": 1.0,
              "scale_converged": True, "reproj_px": 0.0, "refined": True, "ray_dev_deg": 0.0}
    sock.sendto(json.dumps({"v": 1, "seq": seq, "t_capture": time.time(), "t_sent": time.time(), "calibrated": True,
                            "people": [person]}).encode(), (host, int(port)))
    seq += 1


def world_pose(path):
    m = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return np.array(m.ExtractTranslation()), np.array(m.ExtractRotationMatrix())   # rows: local axes in world


check("panel window exists", omni.ui.Workspace.get_window("Webcam Skeleton") is not None)
check("listening", mocap.receiver.error is None, mocap.receiver.address)

# follows a pose ------------------------------------------------------------------
mocap.set_color_by_risk(False)
P = pose((2.0, 2.4), 30.0, shoulder_flex_l=10.0, shoulder_flex_r=40.0, elbow_flex_l=20.0, elbow_flex_r=90.0)
send(P)
pump(3)
pts = body.named_points(P)
person = "/World/Human/Person_0"
pos, _ = world_pose(f"{person}/r_wrist")
check("joint sphere follows the landmark", np.linalg.norm(pos - pts["r_wrist"]) < 1e-4, f"r_wrist at {np.round(pos, 3)}")
pos, rot = world_pose(f"{person}/r_elbow__r_wrist")
d = pts["r_wrist"] - pts["r_elbow"]
capsule = UsdGeom.Capsule(stage.GetPrimAtPath(f"{person}/r_elbow__r_wrist"))
check("bone capsule spans its bone", np.dot(rot[2], d / np.linalg.norm(d)) > 0.9999
      and abs(capsule.GetHeightAttr().Get() - np.linalg.norm(d)) < 1e-4
      and np.linalg.norm(pos - (pts["r_wrist"] + pts["r_elbow"]) / 2) < 1e-4,
      f"length {capsule.GetHeightAttr().Get():.3f} m")
check("shown", UsdGeom.Imageable(stage.GetPrimAtPath(person)).ComputeVisibility() == UsdGeom.Tokens.inherited)
prim = stage.GetPrimAtPath(f"{person}/l_hip__l_knee")
check("kinematic collider", UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is True
      and UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get() is True)
check("only in the session layer", stage.GetRootLayer().GetPrimAtPath("/World/Human") is None
      and stage.GetSessionLayer().GetPrimAtPath("/World/Human") is not None)
time.sleep(0.25)
pump(2)
label = mocap.win._angles["elbow_flex_r"].text.strip()
check("panel shows joint angles", abs(float(label) - 90.0) < 0.5, f"elbow_flex_r {label}")


def color(part):
    return tuple(UsdGeom.Gprim(stage.GetPrimAtPath(f"{person}/{part}")).GetDisplayColorAttr().Get()[0])


check("coloured by side: left blue, right orange", np.allclose(color("l_knee"), tm_rig.SIDE["l"], atol=1e-3)
      and np.allclose(color("r_knee"), tm_rig.SIDE["r"], atol=1e-3))
mocap.set_color_by_risk(True)
send(pose((2.0, 2.4), 30.0, trunk_flex=70.0, neck_flex=30.0, shoulder_flex_r=100.0))
pump(3)
check("coloured by load level: trunk red, neck amber, right upper arm red, forearm neutral",
      np.allclose(color("pelvis__neck"), tm_rig.LEVEL[2], atol=1e-3) and np.allclose(color("neck__head"), tm_rig.LEVEL[1],
                                                                                    atol=1e-3)
      and np.allclose(color("r_shoulder__r_elbow"), tm_rig.LEVEL[2], atol=1e-3)
      and np.allclose(color("l_shoulder__l_elbow"), tm_rig.LEVEL[0], atol=1e-3)
      and np.allclose(color("r_elbow__r_wrist"), tm_rig.LEVEL[None], atol=1e-3))

# robot stand-in: walking into a ball must push it ----------------------------------
# (the ball is read from PhysX: its results go to the root layer, under the session layer's opinion)


def ball_position():
    return np.array(list(get_physx_interface().get_rigidbody_transformation("/World/TestBall")["position"]))


with Usd.EditContext(stage, stage.GetSessionLayer()):
    ball = UsdGeom.Sphere.Define(stage, "/World/TestBall")
    ball.CreateRadiusAttr(0.06)
    ball.AddTranslateOp().Set(Gf.Vec3d(2.1, 2.70, 0.065))
    UsdPhysics.CollisionAPI.Apply(ball.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(ball.GetPrim())
    UsdPhysics.MassAPI.Apply(ball.GetPrim()).CreateMassAttr(0.4)
timeline = omni.timeline.get_timeline_interface()
timeline.play()
send(pose((2.0, 2.4)))
pump(20)
start = ball_position()
for i in range(60):                                    # walk 0.5 m forward (+Y) in one simulated second
    send(pose((2.0, 2.4 + 0.5 * (i + 1) / 60)))
    pump(1)
for _ in range(30):
    send(pose((2.0, 2.9)))
    pump(1)
end = ball_position()
check("walking skeleton pushes a dynamic body", end[1] - start[1] > 0.1,
      f"ball moved {100 * (end[1] - start[1]):.0f} cm along +Y")
timeline.stop()
pump(5)
for layer in (stage.GetSessionLayer(), stage.GetRootLayer()):      # physics may have written overs to the root layer
    with Usd.EditContext(stage, layer):
        stage.RemovePrim("/World/TestBall")

# stream stops -> skeleton hidden, colliders off ---------------------------------------
t0 = time.time()
while time.time() - t0 < tm.extension.TIMEOUT_S + 0.3:
    pump(1)
    time.sleep(0.02)
check("hidden after the stream stops", UsdGeom.Imageable(stage.GetPrimAtPath(person)).ComputeVisibility()
      == UsdGeom.Tokens.invisible and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False)

# webcam camera prim from a camera file ------------------------------------------------
size = (1280, 720)
fake = camera.virtual([4.0, 0.3, 2.2], [1.0, 3.5, 0.9], size)
cam_file = Path(tempfile.mkdtemp()) / "camera.json"
camera.save(cam_file, fake)
tm_rig.set_webcam_camera(stage, cam_file)
pos, rot = world_pose(tm_rig.WEBCAM)
check("webcam camera at the calibrated pose", np.linalg.norm(pos - fake["C"]) < 1e-6 and np.dot(-rot[2], fake["R"][:, 2]) > 0.9999)
with Usd.EditContext(stage, stage.GetSessionLayer()):
    stage.RemovePrim(tm_rig.WEBCAM)

# render the person in the room ----------------------------------------------------------
out = Path(args.out) if args.out else ROOM / "usd" / "renders"
out.mkdir(parents=True, exist_ok=True)
shown = pose((2.3, 2.0), -135.0, trunk_flex=10.0, shoulder_flex_l=20.0, shoulder_flex_r=100.0, elbow_flex_l=70.0,
             elbow_flex_r=10.0)
harness.render("/World/Cameras/Overview", out / "mocap_test.png", warmup=30, each=lambda: send(shown))
harness.finish(out / "test_twin_mocap.json")
