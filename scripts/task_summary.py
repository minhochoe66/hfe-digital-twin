"""Posture load per task over the guided sessions of a room (protocol steps as task labels).

    .venv-pose/bin/python scripts/task_summary.py                  # sessions with a person in view >= 80 % of the time
    .venv-pose/bin/python scripts/task_summary.py recordings/<id> ...

A step done with a load is its own task ("lift +12 kg"). Writes rooms/<room>/results/postures/: tasks.csv
(per protocol step: time in view, REBA median / IQR, time per
risk band, median angles), task_risk.png (time per REBA risk band for every task) and task_comparison.png
(the same job done in different postures: lifting from the floor, reaching a low drawer, desk work, reaching).
Angles are relative to the neutral calibration (recordings/neutral.json) when there is one.
"""

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hfetwin import ROOM, ergonomics as erg, load_scene, room, session  # noqa: E402
from hfetwin.report import GRID, INK, INK2, MUTED, STATUS, SURFACE, _style  # noqa: E402

SKIP = {"", "stand", "sit"}                          # transitions between the held postures
SERIES = ("#2a78d6", "#eb6834")                      # categorical slots 1-2 (two angles per task)
COMPARE = [("Lifting a box from the floor", "2_lifting", ["stoop", "squat"], ["trunk_flex", "knee"]),
           ("Reaching the lowest drawer", "5_floor", ["kneel", "crouch", "stoop"], ["trunk_flex", "knee"]),
           ("Seated desk work", "4_desk", ["type", "phone", "hunch"], ["neck_flex", "trunk_flex"]),
           ("Reaching up and sideways", "3_reach", ["neutral", "reach overhead", "side reach"], ["upper_arm", "trunk_lat"])]
LABEL = {"trunk_flex": "trunk flexion", "knee": "knee flexion (more bent)", "neck_flex": "neck flexion",
         "upper_arm": "upper-arm elevation (higher arm)", "trunk_lat": "trunk side bend (abs)"}


def angle(A, name):
    if name == "knee":
        return np.fmax(A["knee_flex_l"], A["knee_flex_r"])
    if name == "upper_arm":
        return np.fmax(A["shoulder_elev_l"], A["shoulder_elev_r"])
    if name == "trunk_lat":
        return np.abs(A["trunk_lat"])
    return A[name]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="*")
    ap.add_argument("--min-present", type=float, default=0.8)
    ap.add_argument("--min-seconds", type=float, default=2.0, help="tasks with less time in view are left out")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    scene = load_scene()
    furniture = room.Furniture(scene)
    rows, picked = [], []
    for path in [Path(p) for p in args.sessions] or session.sessions():
        s = session.Session(path)
        proto = s.meta.get("protocol", {}).get("name")
        if proto is None or s.present.mean() < args.min_present:
            continue
        a = erg.analyze(s, furniture, scene, neutral=erg.neutral_for(s))
        here = a["frame"]["present"].astype(bool)
        dt = np.r_[np.diff(s.t), 1.0 / s.fps]
        picked.append(f"{path.name} {proto}")
        for k in range(len(s.t)):
            if here[k] and s.activity[k] not in SKIP:
                name = s.activity[k] + (f" +{s.load[k]:g} kg" if s.load[k] > 0 else "")
                rows.append((proto, name, dt[k], a["reba"]["reba"][k], a["reba"]["risk"][k],
                             *(angle(a["angles"], n)[k] for n in ("trunk_flex", "neck_flex", "upper_arm", "knee", "trunk_lat")),
                             a["frame"]["seated"][k]))
    if not rows:
        raise SystemExit("no guided sessions with a person in view")
    print("[tasks] sessions: " + ", ".join(picked))
    R = np.array(rows, dtype=object)
    proto, task = R[:, 0].astype(str), R[:, 1].astype(str)
    dt, reba, risk = R[:, 2].astype(float), R[:, 3].astype(float), R[:, 4].astype(int)
    ang = {n: R[:, 5 + i].astype(float) for i, n in enumerate(("trunk_flex", "neck_flex", "upper_arm", "knee", "trunk_lat"))}
    seated = R[:, 10].astype(float)

    out = ROOM / "results" / "postures"
    out.mkdir(parents=True, exist_ok=True)
    tasks = sorted((t for t in set(task) if dt[task == t].sum() >= args.min_seconds), key=lambda t: np.median(reba[task == t]))
    table = {"task": [], "seconds": [], "reba_median": [], "reba_q25": [], "reba_q75": [],
             "negligible_low_pct": [], "medium_pct": [], "high_pct": [], "very_high_pct": [],
             "trunk_flex_deg": [], "neck_flex_deg": [], "upper_arm_deg": [], "knee_flex_deg": [], "seated_pct": []}
    for t in tasks:
        m = task == t
        w = dt[m] / dt[m].sum()
        table["task"].append(t)
        table["seconds"].append(round(float(dt[m].sum()), 1))
        for q, key in ((50, "reba_median"), (25, "reba_q25"), (75, "reba_q75")):
            table[key].append(float(np.percentile(reba[m], q)))
        for bands, key in (((0, 1), "negligible_low_pct"), ((2,), "medium_pct"), ((3,), "high_pct"), ((4,), "very_high_pct")):
            table[key].append(round(100 * float(w[np.isin(risk[m], bands)].sum()), 1))
        for n, key in (("trunk_flex", "trunk_flex_deg"), ("neck_flex", "neck_flex_deg"), ("upper_arm", "upper_arm_deg"),
                       ("knee", "knee_flex_deg")):
            table[key].append(round(float(np.nanmedian(ang[n][m])), 1))
        table["seated_pct"].append(round(100 * float(seated[m].mean()), 0))
    session.write_table(out / "tasks.csv", table, fmt="{:.1f}")

    # time per risk band for every task, ordered by median REBA
    fig, ax = plt.subplots(figsize=(8.5, 0.32 * len(tasks) + 1.4), facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="y", visible=False)
    bands = [("negligible_low_pct", "negligible / low (REBA 1-3)", STATUS["good"]),
             ("medium_pct", "medium (4-7)", STATUS["warning"]), ("high_pct", "high (8-10)", STATUS["serious"]),
             ("very_high_pct", "very high (11+)", STATUS["critical"])]
    left = np.zeros(len(tasks))
    for key, label, colour in bands:
        v = np.array(table[key])
        ax.barh(range(len(tasks)), v, left=left, color=colour, edgecolor=SURFACE, linewidth=2, height=0.72, label=label)
        left += v
    for i, t in enumerate(tasks):
        ax.text(101.5, i, f"REBA {table['reba_median'][i]:.0f}  ({table['seconds'][i]:.0f} s)", va="center",
                fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(tasks)), tasks, fontsize=8, color=INK)
    ax.set_xlim(0, 100)
    ax.set_xlabel("time in view [%]", fontsize=8, color=MUTED)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.09 - 0.6 / len(tasks)), ncol=4, fontsize=7.5, frameon=False,
              labelcolor=INK2)
    ax.set_title("REBA risk per task (webcam, all guided sessions; median REBA and time in view on the right)",
                 fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out / "task_risk.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)

    # the same job in different postures
    fig, axes = plt.subplots(1, len(COMPARE), figsize=(15, 4.9), facecolor=SURFACE)
    for ax, (title, p, ts, names) in zip(axes, COMPARE):
        _style(ax)
        ax.grid(axis="x", visible=False)
        present = [t for t in ts if ((proto == p) & (task == t)).any()]
        for j, n in enumerate(names):
            data = [ang[n][(proto == p) & (task == t)] for t in present]
            data = [d[~np.isnan(d)] for d in data]
            pos = np.arange(len(present)) + (j - 0.5) * 0.36
            bp = ax.boxplot(data, positions=pos, widths=0.3, patch_artist=True, showfliers=False,
                            medianprops={"color": SURFACE, "linewidth": 1.6}, whiskerprops={"color": SERIES[j]},
                            capprops={"color": SERIES[j]})
            for box in bp["boxes"]:
                box.set(facecolor=SERIES[j], edgecolor=SERIES[j])
            ax.plot([], [], color=SERIES[j], lw=6, label=LABEL[n])
        top = ax.get_ylim()[1]
        for i, t in enumerate(present):
            r = reba[(proto == p) & (task == t)]
            ax.text(i, top, f"REBA {np.median(r):.0f}", ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xticks(range(len(present)), present, fontsize=8.5, color=INK)
        ax.set_ylabel("angle [deg]", fontsize=8, color=MUTED)
        ax.set_title(title, fontsize=9.5, color=INK, loc="left", pad=16)
        ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.11), ncol=1, fontsize=7.5, frameon=False, labelcolor=INK2)
        ax.axhline(0, color=GRID, lw=0.8)
    fig.suptitle("Same job, different posture: joint angles per held posture (box: quartiles; webcam, neutral-calibrated)",
                 x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(out / "task_comparison.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)
    for i, t in enumerate(tasks):
        print(f"[tasks] {t:15s} {table['seconds'][i]:5.1f} s  REBA {table['reba_median'][i]:4.1f}  trunk {table['trunk_flex_deg'][i]:6.1f}"
              f"  neck {table['neck_flex_deg'][i]:6.1f}  arm {table['upper_arm_deg'][i]:6.1f}  knee {table['knee_flex_deg'][i]:6.1f}"
              f"  seated {table['seated_pct'][i]:3.0f}%")
    print(f"[tasks] wrote {out}/tasks.csv, task_risk.png, task_comparison.png")


if __name__ == "__main__":
    main()
