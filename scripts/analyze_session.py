"""Analyse a recorded session: REBA per frame, overload events with their location, report figure.

    .venv-pose/bin/python scripts/analyze_session.py                    # newest session in recordings/
    .venv-pose/bin/python scripts/analyze_session.py recordings/<id> [--scene other_scene.json]
    .venv-pose/bin/python scripts/analyze_session.py --calibrate-neutral      # then --all

Writes <session>/analysis/: risk.csv (per frame: REBA and its parts, region levels, seated, nearest
furniture), events.json (overload events), summary.json (time per risk band, exposure per region and,
for virtual sessions, the comparison with the ground truth) and report.png. The furniture layout comes
from --scene, so re-running after rearranging the twin re-locates the events.

--calibrate-neutral pools the frames annotated "neutral" (guided protocols start with 5 s of standing upright,
arms down) over all sessions into recordings/neutral.json; from then on the analyses subtract those static
offsets of the pose estimate (--raw does not).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hfetwin import RECORDINGS, SCENE, camera, ergonomics, load_scene, report, room, session  # noqa: E402


def run(path, scene=None, furniture=None, cam=None, raw=False):
    path = Path(path)
    scene = scene or load_scene()
    furniture = furniture or room.Furniture(scene)
    if cam is None and (path / "camera.json").exists():
        cam = camera.load(path / "camera.json")
    s = session.Session(path)
    analysis = ergonomics.analyze(s, furniture, scene, neutral=None if raw else ergonomics.neutral_for(s))
    out = ergonomics.save(analysis, path / "analysis")
    report.figure(analysis, scene, furniture, cam, out / "report.png")
    return analysis, out


def describe(analysis, out):
    s = analysis["summary"]
    print(f"[analyze] {s['session']}: {s['duration_s']} s, a person in view {s['present_s']} s, "
          f"all REBA inputs observed in {s['complete_pct']}% of frames")
    if s.get("neutral_offsets_deg"):
        print("[analyze] neutral offsets subtracted [deg]: "
              + ", ".join(f"{k} {v:+.1f}" for k, v in s["neutral_offsets_deg"].items()))
    print(f"[analyze] while in view: REBA mean {s['reba']['mean']} max {s['reba']['max']}; time per risk band "
          + ", ".join(f"{k} {v}%" for k, v in s["reba"]["time_pct"].items()))
    for k, e in enumerate(analysis["events"], 1):
        print(f"[analyze]   #{k} {e['start']:6.1f}-{e['end']:6.1f} s {e['region']:12s} peak {e['peak_deg']:6.1f} deg "
              f"near {e['near']} ({e['near_m']} m)" + (f"  [{e['activity']}]" if e["activity"] else "")
              + ("" if e["confirmed"] else f"  ESTIMATED: joint seen in {e['seen_pct']:.0f}% of its frames"))
    if "validation" in s:
        v = s["validation"]
        print(f"[analyze] vs truth: REBA exact {v['reba_exact_pct']}%, within 1 {v['reba_within1_pct']}%, risk band "
              f"{v['risk_exact_pct']}%; events "
              f"{v['detected_true_events']}/{v['true_events']} found, {v['false_events']} false "
              f"({v['false_confirmed_events']} confirmed); angle MAE "
              + json.dumps({k: v["angle_mae_deg"][k] for k in ("trunk_flex", "neck_flex", "shoulder_elev_r", "knee_flex_l")}))
    print(f"[analyze] wrote {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", nargs="?", help="recordings/<id> (default: the newest)")
    ap.add_argument("--scene", default=str(SCENE), help="twin definition with the furniture layout")
    ap.add_argument("--all", action="store_true", help="analyse every session in recordings/")
    ap.add_argument("--raw", action="store_true", help="do not subtract the neutral calibration")
    ap.add_argument("--calibrate-neutral", action="store_true",
                    help="pool the 'neutral' frames of all sessions into recordings/neutral.json")
    args = ap.parse_args()
    if args.calibrate_neutral:
        cal = ergonomics.neutral_offsets(session.Session(p) for p in session.sessions())
        if cal is None:
            raise SystemExit("no frames annotated 'neutral' (record a guided protocol first)")
        (RECORDINGS / ergonomics.NEUTRAL_FILE).write_text(json.dumps(cal, indent=1))
        print(f"[analyze] neutral calibration from {cal['frames']} frames of {len(cal['sessions'])} sessions: "
              + ", ".join(f"{k} {v:+.1f}" for k, v in cal["offsets_deg"].items()) + f" deg -> {RECORDINGS / ergonomics.NEUTRAL_FILE}")
        return
    paths = session.sessions() if args.all else [Path(args.session) if args.session else next(iter(session.sessions()), None)]
    if not paths or paths[0] is None:
        raise SystemExit("no sessions in recordings/")
    scene = load_scene(args.scene)
    furniture = room.Furniture(scene)
    for path in paths:
        describe(*run(path, scene, furniture, raw=args.raw))


if __name__ == "__main__":
    main()
