"""REBA scoring, region levels and event detection, offline.

    .venv-pose/bin/python tests/test_ergonomics.py

Expected REBA scores are worked by hand from the published worksheet (Hignett & McAtamney 2000).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hfetwin import body, ergonomics as erg, load_scene, room  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok)))
    print(f"[test] {'PASS' if ok else 'FAIL'}  {name}  {detail}")


def angles(n=1, **a):
    """Angle arrays of n frames: neutral defaults, overridden by a."""
    base = {k: 0.0 for k in body.ANGLE_NAMES}
    base.update(elbow_flex_l=80.0, elbow_flex_r=80.0, knee_flex_l=5.0, knee_flex_r=5.0)
    base.update(a)
    return {k: np.full(n, v, float) for k, v in base.items()}


# REBA worked examples: (angles, seated, load [kg]) -> (trunk, neck, legs, upper arm, lower arm, A, B, REBA)
cases = {
    "neutral standing": (dict(trunk_flex=2, neck_flex=6, shoulder_elev_l=8, shoulder_flex_l=4, shoulder_abd_l=7,
                              shoulder_elev_r=8, shoulder_flex_r=4, shoulder_abd_r=7, elbow_flex_l=12, elbow_flex_r=12),
                         False, 0, (1, 1, 1, 1, 2, 1, 1, 1)),
    "seated typing": (dict(trunk_flex=8, neck_flex=24, shoulder_elev_l=32.3, shoulder_flex_l=30, shoulder_abd_l=12,
                           shoulder_elev_r=32.3, shoulder_flex_r=30, shoulder_abd_r=12, elbow_flex_l=95, elbow_flex_r=95,
                           knee_flex_l=94, knee_flex_r=94), True, 0, (2, 2, 1, 2, 1, 3, 1, 2)),
    "stoop lift, 8 kg": (dict(trunk_flex=78, neck_flex=-15, shoulder_elev_l=80.4, shoulder_flex_l=80, shoulder_abd_l=8,
                              shoulder_elev_r=80.4, shoulder_flex_r=80, shoulder_abd_r=8, elbow_flex_l=10, elbow_flex_r=10,
                              knee_flex_l=37, knee_flex_r=37), False, 8, (4, 2, 2, 3, 2, 7, 4, 8)),
    "overhead reach": (dict(trunk_flex=-4, neck_flex=-22, shoulder_elev_l=146.1, shoulder_flex_l=146, shoulder_abd_l=6,
                            shoulder_elev_r=146.1, shoulder_flex_r=146, shoulder_abd_r=6, elbow_flex_l=12, elbow_flex_r=12),
                       False, 0, (1, 2, 1, 4, 2, 1, 5, 3)),
    "squat": (dict(trunk_flex=35, neck_flex=22, shoulder_elev_l=55, shoulder_flex_l=55, shoulder_elev_r=55,
                   shoulder_flex_r=55, elbow_flex_l=28, elbow_flex_r=28, knee_flex_l=129, knee_flex_r=129),
              False, 0, (3, 2, 3, 3, 2, 6, 4, 7)),
}
for name, (a, sit, load, want) in cases.items():
    R = erg.reba(angles(**a), np.array([sit]), np.array([float(load)]), 30.0)
    got = tuple(int(R[k][0]) for k in ("trunk", "neck", "legs", "upper_arm_r", "lower_arm_r", "a", "b", "reba"))
    check(f"REBA {name}", got == want, f"(trunk, neck, legs, upper arm, lower arm, A, B, REBA) = {got}, "
                                       f"risk {erg.RISK[int(R['risk'][0])]}")

R = erg.reba(angles(trunk_flex=10, trunk_twist=25), np.array([False]), np.zeros(1), 30.0)
check("twisted trunk adds 1", int(R["trunk"][0]) == 3)
R = erg.reba(angles(shoulder_elev_r=60, shoulder_flex_r=30, shoulder_abd_r=52), np.array([False]), np.zeros(1), 30.0)
check("abducted upper arm adds 1", int(R["upper_arm_r"][0]) == 4)

n = int(70 * 30)
R = erg.reba(angles(n, trunk_flex=25), np.zeros(n, bool), np.zeros(n), 30.0)
check("posture held over a minute: activity +1 from 60 s on", R["activity"][: 60 * 30 - 1].sum() == 0
      and R["activity"][60 * 30:].all(), f"first +1 at {np.argmax(R['activity']) / 30:.1f} s")

lv = erg.levels(angles(2, trunk_flex=65, neck_flex=-10, shoulder_elev_r=50, knee_flex_l=100, knee_flex_r=100),
                np.array([False, True]))
check("region levels and seating", lv["trunk"].tolist() == [2, 2] and lv["neck"].tolist() == [1, 1]
      and lv["upper_arm_r"].tolist() == [1, 1] and lv["legs"].tolist() == [2, 0],
      str({k: v.tolist() for k, v in lv.items()}))
lv = erg.levels(angles(trunk_flex=np.nan), np.array([False]))
check("unseen angle -> level -1", lv["trunk"][0] == -1)

check("runs: minimum length and bridged gaps",
      erg.runs([0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1], min_len=2, merge=1) == [(1, 7)]
      and erg.runs([1, 1, 0, 0, 1], min_len=2) == [(0, 2)])
check("gap filling carries the last value, not across long gaps",
      np.allclose(erg.fill_gaps([1, np.nan, np.nan, 4, np.nan, np.nan, np.nan], 2),
                  [1, 1, 1, 4, 4, 4, np.nan], equal_nan=True))

class _Stub:                                                       # the attributes neutral_offsets reads
    def __init__(self, name, activity, angles):
        self.path, self.activity, self.angles = Path(name), np.array(activity, dtype=object), angles
        self.present = np.ones(len(activity), bool)


stand = angles(60, knee_flex_l=21.0, knee_flex_r=16.0, shoulder_elev_l=20.0, trunk_flex=-4.0)
stoop = angles(40, knee_flex_l=10.0, trunk_flex=70.0)
cal = erg.neutral_offsets([_Stub("a", ["neutral"] * 60 + ["stoop"] * 40,
                                 {k: np.r_[stand[k], stoop[k]] for k in body.ANGLE_NAMES})])
o = cal["offsets_deg"]
check("neutral calibration: median over 'neutral' frames minus the nominal angle",
      (o["knee_flex_l"], o["knee_flex_r"], o["shoulder_elev_l"], o["trunk_flex"]) == (21.0, 16.0, 12.0, -4.0), str(o))
check("neutral calibration needs enough frames", erg.neutral_offsets([_Stub("b", ["neutral"] * 10, angles(10))]) is None)
hidden = angles(60, knee_flex_l=21.0)
hidden["shoulder_elev_l"] = np.full(60, np.nan)                  # the elbow never seen while standing
o = erg.neutral_offsets([_Stub("c", ["neutral"] * 60, hidden)])["offsets_deg"]
check("neutral calibration skips an angle never seen (no NaN offset)",
      "shoulder_elev_l" not in o and o["knee_flex_l"] == 21.0 and all(np.isfinite(list(o.values()))), str(o))

scene = load_scene()
seats = {**scene, "objects": [dict(o, category="chair") if i == 0 else o for i, o in enumerate(scene["objects"])]}
F = room.Furniture(seats)                                         # the room's first object stands in for a chair
chair = F.center[0]
away = F.cells[F.walkable(0.4)][0]
sit = erg.seated(np.array([[*chair, 0.5], [*chair, 0.95], [*away, 0.5]]), F)
check("seated: low and over a chair only", sit.tolist() == [True, False, False])

failed = [n for n, ok in results if not ok]
print(f"[test] {len(results) - len(failed)}/{len(results)} passed" + (f"; failed: {failed}" if failed else ""))
sys.exit(1 if failed else 0)
