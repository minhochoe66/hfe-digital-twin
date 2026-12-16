"""Postural load from posture angles: REBA, per-region levels, overload events, location (numpy only).

REBA (Hignett & McAtamney 2000, Applied Ergonomics 31(2):201-205) scores each frame; TABLE_A-C are the
published tables. Inputs a single webcam cannot observe are fixed and reported: wrists neutral (score
1), shoulders not raised, arms unsupported, coupling good (0), no repetition / instability bonus. The
handled load comes from the session's annotations, as an analyst would enter it. Trunk / neck twist
or side bend counts when trunk_twist or trunk_lat exceeds TWIST_DEG.

Angles of hidden landmarks are still used (MediaPipe's estimates, like a rater guessing an occluded
limb); `complete` marks frames where every REBA input was actually visible. An event whose joint was
seen in less than half of its frames is kept but marked unconfirmed: it rests on estimates only.

Region levels (0 acceptable, 1 caution, 2 overload) use the REBA band edges of each region's angle
(LIMITS), so a red joint in the twin means that joint is in its top REBA band. An overload event is
a region at level 2 for at least min_s seconds, located by the pelvis and by what the hands are near:
the closest furniture footprint or window / door of the twin. Seating comes from the twin as well:
pelvis low and over a chair's footprint.

A single webcam's 3D pose has static biases (from above, standing knees come out flexed by 15-30 deg). With
a neutral calibration (neutral_offsets: frames annotated "neutral", i.e. standing upright with the arms down,
pooled over a subject's sessions and kept in recordings/neutral.json) those offsets are subtracted from the
angles before scoring, as body-worn systems zero their sensors in an N-pose.
"""

import json
from pathlib import Path

import numpy as np

from . import body, room
from .session import write_table

TABLE_A = np.array([  # [trunk 1-5][neck 1-3][legs 1-4]
    [[1, 2, 3, 4], [1, 2, 3, 4], [3, 3, 5, 6]],
    [[2, 3, 4, 5], [3, 4, 5, 6], [4, 5, 6, 7]],
    [[2, 4, 5, 6], [4, 5, 6, 7], [5, 6, 7, 8]],
    [[3, 5, 6, 7], [5, 6, 7, 8], [6, 7, 8, 9]],
    [[4, 6, 7, 8], [6, 7, 8, 9], [7, 8, 9, 9]]])
TABLE_B = np.array([  # [upper arm 1-6][lower arm 1-2][wrist 1-3]
    [[1, 2, 2], [1, 2, 3]], [[1, 2, 3], [2, 3, 4]], [[3, 4, 5], [4, 5, 5]],
    [[4, 5, 5], [5, 6, 7]], [[6, 7, 8], [7, 8, 8]], [[7, 8, 8], [8, 9, 9]]])
TABLE_C = np.array([  # [score A 1-12][score B 1-12]
    [1, 1, 1, 2, 3, 3, 4, 5, 6, 7, 7, 7], [1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 7, 8],
    [2, 3, 3, 3, 4, 5, 6, 7, 7, 8, 8, 8], [3, 4, 4, 4, 5, 6, 7, 8, 8, 9, 9, 9],
    [4, 4, 4, 5, 6, 7, 8, 8, 9, 9, 9, 9], [6, 6, 6, 7, 8, 8, 9, 9, 10, 10, 10, 10],
    [7, 7, 7, 8, 9, 9, 9, 10, 10, 11, 11, 11], [8, 8, 8, 9, 10, 10, 10, 10, 10, 11, 11, 11],
    [9, 9, 9, 10, 10, 10, 11, 11, 11, 12, 12, 12], [10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 12],
    [11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12], [12] * 12])
RISK = ["negligible", "low", "medium", "high", "very high"]          # REBA 1, 2-3, 4-7, 8-10, 11-15
TWIST_DEG = 15.0
STATIC_S, STATIC_RANGE_DEG = 60.0, 10.0                            # REBA activity: part held static > 1 min

REGIONS = ["trunk", "neck", "upper_arm_l", "upper_arm_r", "legs"]
REGION_ANGLE = {"trunk": "trunk_flex", "neck": "neck_flex", "upper_arm_l": "shoulder_elev_l",
                "upper_arm_r": "shoulder_elev_r", "legs": "knee_flex"}
REBA_INPUTS = ["trunk_flex", "trunk_lat", "trunk_twist", "neck_flex"] + [
    f"{k}_{s}" for s in "lr" for k in ("shoulder_elev", "shoulder_flex", "shoulder_abd", "elbow_flex", "knee_flex")]
LIMITS = {"trunk": (20.0, 60.0), "neck": (20.0, 45.0), "upper_arm_l": (45.0, 90.0), "upper_arm_r": (45.0, 90.0),
          "legs": (30.0, 60.0)}                                    # (caution, overload) [deg]
NEUTRAL = {"trunk_flex": 0.0, "trunk_lat": 0.0, "neck_flex": 0.0, "shoulder_elev_l": 8.0, "shoulder_elev_r": 8.0,
           "hip_flex_l": 0.0, "hip_flex_r": 0.0, "knee_flex_l": 0.0, "knee_flex_r": 0.0}   # standing upright, arms down
NEUTRAL_FILE = "neutral.json"


def neutral_offsets(sessions, label="neutral", min_frames=30):
    """Static bias of the pose estimate, pooled over sessions: per angle in NEUTRAL, the median over the frames
    annotated `label` minus the angle's nominal value there. None with fewer than min_frames such frames."""
    picked = {k: [] for k in NEUTRAL}
    used = []
    for s in sessions:
        m = (np.asarray(s.activity) == label) & s.present
        if m.any():
            used.append(s.path.name)
            for k in NEUTRAL:
                picked[k].append(s.angles[k][m])
    n = sum(len(v) for v in picked["trunk_flex"])
    if n < min_frames:
        return None
    pooled = {k: np.concatenate(v) for k, v in picked.items()}
    return {"offsets_deg": {k: round(float(np.nanmedian(v)) - NEUTRAL[k], 1) for k, v in pooled.items()
                            if np.isfinite(v).any()},        # never seen: no offset, rather than NaN for the session
            "frames": int(n), "sessions": used, "nominal_deg": NEUTRAL}


def neutral_for(session):
    """The neutral calibration kept next to a webcam session (recordings/neutral.json), or None: it describes
    the webcam's pose estimate, not a virtual occupant's."""
    if session.meta.get("source", "webcam") != "webcam":
        return None
    path = Path(session.path).parent / NEUTRAL_FILE
    return json.loads(path.read_text()) if path.exists() else None


def fill_gaps(x, max_gap):
    """Carry the last observed value over NaN gaps of up to max_gap frames (leading NaNs stay)."""
    x = np.asarray(x, float).copy()
    idx = np.where(~np.isnan(x), np.arange(len(x)), -1)
    last = np.maximum.accumulate(idx)
    ok = (last >= 0) & (np.arange(len(x)) - last <= max_gap)
    x[ok] = x[last[ok]]
    return x


def seated(pelvis, furniture, margin=0.10, max_z=0.75):
    """Pelvis low and above a chair of the twin (footprint + margin)."""
    k, d = furniture.nearest(np.nan_to_num(pelvis[:, :2]), categories=["chair", "sofa", "bed"])
    return (d <= margin) & (pelvis[:, 2] < max_z) & np.isfinite(d)


def region_angle(A, region):
    """The angle a region's level is judged on (legs: the more flexed knee)."""
    return np.fmax(A["knee_flex_l"], A["knee_flex_r"]) if region == "legs" else A[REGION_ANGLE[region]]


def _band(x, edges):
    """Index of the band x falls into (edges ascending), as int; NaN -> 0."""
    return np.searchsorted(edges, np.nan_to_num(x), side="right")


def reba(A, is_seated, load_kg, fps):
    """REBA scores per frame from angle arrays {name: (T,)} (gaps filled). Returns {name: int array}."""
    twist = (np.abs(np.nan_to_num(A["trunk_twist"])) > TWIST_DEG) | (np.abs(np.nan_to_num(A["trunk_lat"])) > TWIST_DEG)
    tf, nf = np.nan_to_num(A["trunk_flex"]), np.nan_to_num(A["neck_flex"])
    trunk = np.minimum(np.select([np.abs(tf) < 5, tf < -20, tf <= 20, tf <= 60], [1, 3, 2, 3], 4) + twist, 5)
    neck = np.where((nf > 20) | (nf < -5), 2, 1)                  # head twist / side bend: not observed
    knee = np.fmax(A["knee_flex_l"], A["knee_flex_r"])
    legs = 1 + np.where(is_seated, 0, _band(knee, [30.0, 60.0]))
    out = {"trunk": trunk, "neck": neck, "legs": legs}
    for s in "lr":
        flex, elev, abd = (np.nan_to_num(A[f"shoulder_{k}_{s}"]) for k in ("flex", "elev", "abd"))
        ua = np.where(flex < -20, 2, 1 + _band(elev, [20.0, 45.0, 90.0])) + (abd > 30)
        el = np.nan_to_num(A[f"elbow_flex_{s}"], nan=80.0)
        out[f"upper_arm_{s}"], out[f"lower_arm_{s}"] = np.minimum(ua, 6), np.where((el >= 60) & (el <= 100), 1, 2)
    wrist = np.ones_like(trunk)                                   # not observable: neutral
    load = _band(load_kg, [5.0, 10.0])                            # <5 kg: 0, 5-10: 1, >10: 2
    score_a = TABLE_A[trunk - 1, neck - 1, legs - 1] + load
    score_b = np.maximum(*(TABLE_B[out[f"upper_arm_{s}"] - 1, out[f"lower_arm_{s}"] - 1, wrist - 1]
                           for s in "lr"))                         # the worse arm; coupling good (0)
    score_c = TABLE_C[np.clip(score_a, 1, 12) - 1, np.clip(score_b, 1, 12) - 1]
    activity = static(A, fps).astype(int)
    total = score_c + activity
    out.update(wrist=wrist, load=load, a=score_a, b=score_b, c=score_c, activity=activity, reba=total,
               risk=np.searchsorted([1, 3, 7, 10], total, side="left"))
    return out


def static(A, fps, seconds=STATIC_S, span=STATIC_RANGE_DEG):
    """True where trunk, neck or an upper arm has stayed within `span` degrees for the last `seconds`."""
    w = int(round(seconds * fps))
    T = len(A["trunk_flex"])
    out = np.zeros(T, bool)
    if T < w:
        return out
    for name in ("trunk_flex", "neck_flex", "shoulder_elev_l", "shoulder_elev_r"):
        x = np.lib.stride_tricks.sliding_window_view(np.asarray(A[name], float), w)
        with np.errstate(all="ignore"):
            ok = (np.nanmax(x, 1) - np.nanmin(x, 1) < span) & (np.isnan(x).mean(1) < 0.5)
        out[w - 1:] |= ok
    return out


def levels(A, is_seated):
    """{region: (T,) int} 0 acceptable / 1 caution / 2 overload, -1 where the angle is not observed."""
    out = {}
    for region in REGIONS:
        x = region_angle(A, region)
        lo, hi = LIMITS[region]
        lv = np.where(x >= hi, 2, np.where(x >= lo, 1, 0))
        if region == "neck":
            lv = np.where(x < -5, np.maximum(lv, 1), lv)            # extension: caution
        if region == "legs":
            lv = np.where(is_seated, 0, lv)
        out[region] = np.where(np.isnan(x), -1, lv)
    return out


def runs(mask, min_len=1, merge=0):
    """[(start, end)) index ranges where mask is True, gaps of <= merge frames bridged."""
    m = np.r_[False, np.asarray(mask, bool), False]
    edges = np.flatnonzero(m[1:] != m[:-1])
    out = []
    for a, b in zip(edges[::2], edges[1::2]):
        if out and a - out[-1][1] <= merge:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return [(int(a), int(b)) for a, b in out if b - a >= min_len]


def nearby(scene, furniture, xy):
    """(name, distance [m]) of the closest furniture footprint or window / door to points (N, 2)."""
    k, d = furniture.nearest(np.nan_to_num(xy))
    names = np.array(furniture.names, dtype=object)[k]
    for i, o in enumerate(scene["openings"]):
        a, b = (np.array(c[:2]) for c in room.opening_corners(scene, i)[:2])
        u = np.clip((xy - a) @ (b - a) / ((b - a) @ (b - a)), 0.0, 1.0)
        dd = np.linalg.norm(xy - (a + u[:, None] * (b - a)), axis=1)
        names, d = np.where(dd < d, f"{o['type']} #{i}", names), np.minimum(dd, d)
    return names, d


def analyze(session, furniture, scene, min_s=1.0, gap_s=1.0, neutral=None):
    """Frame-wise REBA and region levels, overload events and a summary for a session; neutral: a
    neutral_offsets() calibration whose offsets are subtracted from the angles first."""
    fps, t = session.fps, session.t
    seen = session.angles
    est = body.angles(session.P)                                   # including hidden landmarks' estimates
    off = (neutral or {}).get("offsets_deg", {})
    A = {k: fill_gaps(np.where(np.isnan(seen[k]), est[k], seen[k]) - off.get(k, 0.0), int(gap_s * fps))
         for k in body.ANGLE_NAMES}
    pelvis = np.column_stack([fill_gaps(c, int(gap_s * fps)) for c in session.pelvis.T])
    here = np.isfinite(pelvis).all(1)                              # a person in view (short dropouts bridged)
    hands = np.nanmean(session.P[:, [body.LM["left_wrist"], body.LM["right_wrist"]], :2], axis=1)
    hands = np.column_stack([fill_gaps(c, int(gap_s * fps)) for c in hands.T])
    sit = seated(pelvis, furniture)
    R = reba(A, sit, session.load, fps)
    lv = levels(A, sit)
    near, near_d = nearby(scene, furniture, np.where(np.isfinite(hands), hands, pelvis[:, :2]))
    complete = np.all([~np.isnan(seen[k]) for k in REBA_INPUTS], axis=0)

    events = []
    for region in REGIONS:
        name, x = REGION_ANGLE[region], region_angle(A, region)
        observed = ~np.isnan(region_angle(seen, region))
        for a, b in runs(lv[region] == 2, int(round(min_s * fps)), int(round(0.3 * fps))):
            k = a + int(np.nanargmax(x[a:b]))
            seen_pct = round(100 * float(observed[a:b].mean()))
            events.append({"region": region, "angle": name, "start": round(float(t[a]), 2), "end": round(float(t[b - 1]), 2),
                           "duration": round(float(t[b - 1] - t[a]), 2), "peak_deg": round(float(x[k]), 1),
                           "t_peak": round(float(t[k]), 2), "where": np.round(pelvis[k], 3).tolist(),
                           "near": str(near[k]), "near_m": round(float(near_d[k]), 2), "seen_pct": seen_pct,
                           "confirmed": seen_pct >= 50, "activity": str(session.activity[k]),
                           "reba_max": int(R["reba"][a:b].max())})
    events.sort(key=lambda e: e["start"])

    dt = np.r_[np.diff(t), 1.0 / fps]
    step = np.linalg.norm(np.diff(np.nan_to_num(pelvis[:, :2]), axis=0), axis=1)
    summary = {
        "session": session.path.name, "source": session.meta.get("source", "webcam"), "frames": len(t),
        "duration_s": round(float(t[-1]), 1), "fps": round(fps, 1), "present_s": round(float(dt[here].sum()), 1),
        "present_pct": round(100 * session.present.mean(), 1), "complete_pct": round(100 * complete.mean(), 1),
        "seated_s": round(float(dt[sit].sum()), 1), "walked_m": round(float(step[step < 0.5].sum()), 1),
        "reba": {"mean": round(float(R["reba"][here].mean()), 2) if here.any() else None,      # while in view
                 "max": int(R["reba"][here].max()) if here.any() else None,
                 "time_pct": {RISK[i]: round(100 * float(dt[here & (R["risk"] == i)].sum() / max(dt[here].sum(), 1e-9)), 1)
                              for i in range(5)}},
        "regions": {r: {"caution_s": round(float(dt[lv[r] == 1].sum()), 1), "overload_s": round(float(dt[lv[r] == 2].sum()), 1),
                        "max_deg": round(float(np.nanmax(np.r_[region_angle(A, r), -np.inf])), 1),
                        "events": sum(e["region"] == r for e in events)} for r in REGIONS},
        "assumptions": "wrist neutral, shoulders not raised, arms unsupported, coupling good; load from annotations",
        "neutral_offsets_deg": off or None,
    }
    frame = {"t": t, "present": here.astype(int), "pelvis_x": pelvis[:, 0], "pelvis_y": pelvis[:, 1], "pelvis_z": pelvis[:, 2],
             "seated": sit.astype(int), "complete": complete.astype(int), "load_kg": session.load,
             "activity": session.activity, "near": near, "reba": R["reba"], "risk": R["risk"],
             **{f"score_{k}": R[k] for k in ("trunk", "neck", "legs", "upper_arm_l", "upper_arm_r", "lower_arm_l",
                                             "lower_arm_r", "load", "a", "b", "c", "activity")},
             **{f"level_{r}": lv[r] for r in REGIONS}}
    if session.truth is not None:
        summary["validation"] = validate(session, A, R, events, furniture, min_s, here)
    return {"frame": frame, "events": events, "summary": summary, "angles": A, "levels": lv, "reba": R}


def validate(session, A, R, events, furniture, min_s, here):
    """Observed vs ground truth (virtual occupant): angle errors, REBA agreement while in view, event recall."""
    truth = session.truth
    At = {k: truth[k] for k in body.ANGLE_NAMES}
    sit_t = seated(np.column_stack([truth["pelvis_x"], truth["pelvis_y"], truth["pelvis_z"]]), furniture)
    Rt = reba(At, sit_t, session.load, session.fps)
    lvt = levels(At, sit_t)
    err = {k: np.abs(A[k] - At[k]) for k in body.ANGLE_NAMES}
    out = {"angle_mae_deg": {k: round(float(np.nanmean(v)), 2) for k, v in err.items()},
           "angle_p95_deg": {k: round(float(np.nanpercentile(v, 95)), 2) for k, v in err.items()},
           "reba_exact_pct": round(100 * float((R["reba"] == Rt["reba"])[here].mean()), 1),
           "reba_within1_pct": round(100 * float((np.abs(R["reba"] - Rt["reba"]) <= 1)[here].mean()), 1),
           "risk_exact_pct": round(100 * float((R["risk"] == Rt["risk"])[here].mean()), 1)}
    fps, t = session.fps, session.t
    hits, total = 0, 0
    for region in REGIONS:
        for a, b in runs(lvt[region] == 2, int(round(min_s * fps)), int(round(0.3 * fps))):
            total += 1
            hits += any(e["region"] == region and e["start"] <= t[b - 1] and e["end"] >= t[a] for e in events)
    false = [not np.any(lvt[e["region"]][(t >= e["start"]) & (t <= e["end"])] == 2) for e in events]
    out.update(true_events=total, detected_true_events=hits, false_events=int(sum(false)),
               false_confirmed_events=int(sum(f and e["confirmed"] for f, e in zip(false, events))))
    return out


def heatmap(analysis, furniture, cell=0.25):
    """Seconds spent per floor cell at REBA medium risk or higher (>= 4)."""
    f = analysis["frame"]
    xy = np.column_stack([f["pelvis_x"], f["pelvis_y"]])
    ok = np.isfinite(xy).all(1)
    lo = furniture.poly.min(0)
    shape = tuple(np.ceil((furniture.poly.max(0) - lo) / cell).astype(int))
    ij = np.clip(np.floor((xy[ok] - lo) / cell).astype(int), 0, np.array(shape) - 1)
    dt = np.r_[np.diff(f["t"]), 0.0][ok]
    m = np.zeros(shape)
    np.add.at(m, (ij[:, 0], ij[:, 1]), dt * (f["reba"][ok] >= 4))
    return {"origin": lo.tolist(), "cell": cell, "medium_risk_s": m}


def save(analysis, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_table(out_dir / "risk.csv", analysis["frame"])
    (out_dir / "events.json").write_text(json.dumps(analysis["events"], indent=1))
    (out_dir / "summary.json").write_text(json.dumps(analysis["summary"], indent=1))
    return out_dir
