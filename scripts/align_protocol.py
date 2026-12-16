"""Re-time the steps of guided sessions to when they were performed.

The spoken prompts reached the participant late (speaking a prompt plus the reaction took about as long as a
short step), and a repetition was sometimes done late or left out, so the step boundaries in annotations.csv
(the prompt times) do not mark the actions. This is a forced alignment, as of a known transcript to speech: the
steps keep the protocol's order, each starts between its prompt and --max-delay seconds after it, may be
followed by an unlabelled transition (a posture given up before the next prompt), and dynamic programming
picks the boundaries that best fit each step's posture class (standing, stooping: trunk flexed
with straight legs, squatting: knees deeply flexed with the pelvis low, arms overhead, seated, ...), defined
from the textbook descriptions and used only to place the steps in time. A step whose frames fit standing
better than its own posture class (left out, or not done) is unlabelled, so it stays out of the per-task
statistics.
annotations_prompted.csv keeps the prompt timing; re-running starts from it again. --load-kg sets the handled
load of the steps the protocol marks as loaded (its assumed weight) to the weight actually handled.

    .venv-pose/bin/python scripts/align_protocol.py [recordings/<id> ...] [--load-kg 12]   # default: every guided session
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hfetwin import body, ergonomics, session  # noqa: E402

FEATURES = ["trunk", "neck", "upper arm", "knee", "pelvis z", "speed"]
CLASSES = {  # posture class: (target, tolerance) per feature: trunk, neck, upper arm, knee [deg], pelvis z [m], speed [m/s]
    "free": None,
    "stand": ((0, 15), (0, 25), (15, 20), (5, 25), (0.88, 0.10), (0.0, 0.15)),
    "walk": ((5, 15), (0, 25), (20, 25), (20, 30), (0.88, 0.10), (0.7, 0.4)),
    "walk, carrying": ((10, 20), (0, 25), (40, 35), (20, 30), (0.88, 0.10), (0.6, 0.4)),
    "stand, using the arms": ((5, 20), (0, 25), (50, 35), (5, 25), (0.88, 0.10), (0.0, 0.3)),
    "reach, standing": ((5, 20), (0, 25), (90, 50), (5, 25), (0.88, 0.10), (0.0, 0.3)),
    "t-pose": ((0, 15), (0, 25), (90, 20), (5, 25), (0.88, 0.10), (0.0, 0.2)),
    "overhead": ((0, 15), (-10, 25), (140, 25), (5, 25), (0.88, 0.10), (0.0, 0.3)),
    "stoop": ((75, 20), (0, 30), (70, 40), (15, 25), (0.78, 0.10), (0.0, 0.3)),
    "squat": ((40, 30), (0, 30), (50, 40), (120, 25), (0.45, 0.10), (0.0, 0.3)),
    "crouch": ((60, 25), (0, 30), (50, 40), (70, 30), (0.70, 0.12), (0.0, 0.3)),
    "kneel": ((40, 30), (0, 30), (50, 40), (115, 25), (0.35, 0.12), (0.0, 0.3)),
    "seated": ((5, 15), (5, 15), (35, 25), (75, 25), (0.50, 0.10), (0.0, 0.2)),
    "seated, looking down": ((5, 15), (35, 15), (40, 25), (75, 25), (0.50, 0.10), (0.0, 0.2)),
    "seated, hunched": ((30, 15), (10, 20), (50, 30), (75, 25), (0.50, 0.10), (0.0, 0.2)),
}
CLASS_OF = {"": "free", "sit": "free", "neutral": "stand", "stand": "stand", "on marker 5": "stand",
            "on marker 6": "stand", "walk": "walk", "carry": "walk, carrying", "place": "stand, using the arms",
            "window": "reach, standing", "side reach": "reach, standing", "t-pose": "t-pose", "arms up": "overhead",
            "reach overhead": "overhead", "stoop": "stoop", "squat": "squat", "lift": "squat", "crouch": "crouch",
            "kneel": "kneel", "type": "seated", "reach desk": "seated", "phone": "seated, looking down",
            "hunch": "seated, hunched"}


def features(s):
    """(T, 6) posture features (NaN where the person is not in view), neutral-calibrated when there is one."""
    est = body.angles(s.P)
    A = {k: np.where(np.isnan(s.angles[k]), est[k], s.angles[k]) for k in body.ANGLE_NAMES}
    off = (ergonomics.neutral_for(s) or {}).get("offsets_deg", {})
    A = {k: v - off.get(k, 0.0) for k, v in A.items()}
    xy = np.column_stack([ergonomics.fill_gaps(c, int(s.fps)) for c in s.pelvis[:, :2].T])
    w = max(1, int(round(0.5 * s.fps)))                               # speed over half a second
    speed = np.r_[np.full(w, np.nan), np.linalg.norm(xy[w:] - xy[:-w], axis=1) / (s.t[w:] - s.t[:-w])]
    X = np.column_stack([A["trunk_flex"], A["neck_flex"], np.fmax(A["shoulder_elev_l"], A["shoulder_elev_r"]),
                         np.fmax(A["knee_flex_l"], A["knee_flex_r"]), s.pelvis[:, 2], speed])
    X[~s.present] = np.nan
    return X


def class_cost(X, cls):
    """(T,) mismatch of each frame with a posture class: mean squared z over the features (clipped at 3 sd);
    features missing in a frame are skipped, frames without any cost 0."""
    if CLASSES[cls] is None:
        return np.zeros(len(X))
    target, tol = np.array(CLASSES[cls], float).T
    z2 = np.minimum(((X - target) / tol) ** 2, 9.0)
    n = np.isfinite(z2).sum(1)
    return np.where(n > 0, np.nansum(z2, 1) / np.maximum(n, 1), 0.0)


def align(X, t, starts, classes, max_delay, early=3.0, gap_cost=1.5):
    """Per frame: (step index, in a step's posture rather than the transition after it). Steps in order, step k
    entered within [starts[k] - early, starts[k] + max_delay]; transitions and 'free' steps cost gap_cost per frame."""
    T, K = len(t), len(starts)
    C = np.column_stack([class_cost(X, c) for c in classes])
    C[:, [c == "free" for c in classes]] = gap_cost
    cost = np.empty((T, 2 * K))                                       # state 2k: step k, 2k + 1: transition after it
    cost[:, 0::2], cost[:, 1::2] = C, gap_cost
    V = np.full(2 * K, np.inf)
    V[0] = cost[0, 0]
    back = np.zeros((T, 2 * K), int)
    for i in range(1, T):
        new, arg = V.copy(), np.arange(2 * K)                         # stay
        into_gap = V[0::2] < new[1::2]                                # step k -> its transition
        new[1::2] = np.where(into_gap, V[0::2], new[1::2])
        arg[1::2] = np.where(into_gap, np.arange(0, 2 * K, 2), arg[1::2])
        for k in np.flatnonzero((t[i] >= starts - early) & (t[i] <= starts + max_delay)):
            if k > 0:                                                 # step k - 1 or its transition -> step k
                p = 2 * k - 2 + int(V[2 * k - 1] < V[2 * k - 2])
                if V[p] < new[2 * k]:
                    new[2 * k], arg[2 * k] = V[p], p
        for k in np.flatnonzero(t[i] > starts[1:] + max_delay):      # nothing outlasts the next step's window
            new[2 * k] = new[2 * k + 1] = np.inf
        V = cost[i] + new
        back[i] = arg
    s = int(np.argmin(V))
    state = np.zeros(T, int)
    for i in range(T - 1, -1, -1):
        state[i] = s
        s = back[i, s]
    return state // 2, state % 2 == 0, C


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="*")
    ap.add_argument("--max-delay", type=float, default=10.0, help="latest start of a step after its prompt [s]")
    ap.add_argument("--load-kg", type=float, default=None, help="weight handled in the loaded steps [kg]")
    args = ap.parse_args()
    for path in [Path(p) for p in args.sessions] or session.sessions():
        s = session.Session(path)
        steps = s.meta.get("protocol", {}).get("steps")
        if not steps or not (path / "annotations.csv").exists():
            continue
        raw = path / "annotations_prompted.csv"
        if not raw.exists():
            shutil.copy2(path / "annotations.csv", raw)
        prompted = session.read_table(raw)
        first = s.t[np.searchsorted(s.seq, prompted["seq"][0])]           # the first prompt
        starts = first + np.r_[0.0, np.cumsum([st["seconds"] for st in steps])[:-1]]
        if not s.present.any():
            print(f"[align] {path.name}: nobody in view, left as prompted")
            continue
        classes = [CLASS_OF.get(st["activity"], "free") for st in steps]
        state, held, C = align(features(s), s.t, starts, classes, args.max_delay)
        label = [steps[k]["activity"] if h else "" for k, h in zip(state, held)]
        poor = []
        stand = class_cost(features(s), "stand")
        for k in range(len(steps)):                                   # posture steps that look like standing
            m = (state == k) & held & s.present
            if m.any() and not classes[k].startswith(("free", "stand")) and C[m, k].mean() >= stand[m].mean():
                poor.append(steps[k]["activity"])
                for i in np.flatnonzero((state == k) & held):
                    label[i] = ""
        load = [float(steps[k].get("load_kg", 0.0)) for k in state]
        if args.load_kg is not None:
            load = [args.load_kg if v > 0 else 0.0 for v in load]
        rows = {"seq": s.seq, "activity": label, "load_kg": load}
        session.write_table(path / "annotations.csv", rows, fmt="{:g}")
        entered = [s.t[np.argmax((state == k) & held)] - starts[k] for k in range(1, len(steps)) if ((state == k) & held).any()]
        print(f"[align] {path.name} {s.meta['protocol']['name']}: steps start {np.median(entered):.1f} s after their prompt "
              f"(median; range {min(entered):.1f}-{max(entered):.1f} s)"
              + (f"; unlabelled (do not fit their posture): {', '.join(poor)}" if poor else ""))


if __name__ == "__main__":
    main()
