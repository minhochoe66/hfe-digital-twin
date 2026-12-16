"""Recording format of a capture session (numpy only; also read inside Isaac Sim).

recordings/<id>/
    meta.json        what produced the session (source, camera, settings, landmark / angle definitions)
    frames.jsonl     one line per datagram exactly as streamed to Isaac Sim (t_capture, people: p, vis, angles,
                     ...), plus the raw detector output where there is one, so a session can be re-processed
    angles.csv       per person and frame: time, pelvis position, posture angles (blank = landmark hidden)
    annotations.csv  optional, per frame (seq): activity label and handled load [kg]; an analyst's input, or the
                     script of the virtual occupant
    truth.csv        optional, per frame (seq): true pelvis position and angles (virtual occupant only)
    analysis/        written by ergonomics.analyze: risk.csv, events.json, summary.json, report.png
"""

import csv
import json
import shutil
from pathlib import Path

import numpy as np

from . import RECORDINGS, body


def write_table(path, columns, fmt="{:.4f}"):
    """CSV from {name: sequence}: floats formatted with fmt, NaN / None written blank."""
    names = list(columns)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(names)
        for row in zip(*(columns[n] for n in names)):
            w.writerow(["" if v is None or (isinstance(v, float) and v != v) else
                        fmt.format(v) if isinstance(v, (float, np.floating)) else v for v in row])


def read_table(path):
    """{name: array}: numeric columns as float arrays (blank = NaN), others as string arrays."""
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    out = {}
    for k, name in enumerate(rows[0]):
        col = [r[k] for r in rows[1:]]
        try:
            out[name] = np.array([float(v) if v != "" else np.nan for v in col])
        except ValueError:
            out[name] = np.array(col)
    return out


class Writer:
    """Writes a session while it is captured (pose_stream.py, simulate_occupant.py)."""

    def __init__(self, out_dir, meta, camera_file=None):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        if camera_file is not None and Path(camera_file).exists():
            shutil.copy2(camera_file, self.dir / "camera.json")
        (self.dir / "meta.json").write_text(json.dumps(
            {**meta, "frame": "room frame of scene/scene.json (+Z up, metres)", "landmarks": body.LANDMARKS,
             "angles": body.ANGLE_HELP}, indent=1))
        self.frames = open(self.dir / "frames.jsonl", "w")
        self.csv_file = open(self.dir / "angles.csv", "w", newline="")
        self.csv = csv.writer(self.csv_file)
        self.csv.writerow(["t_capture", "seq", "person", "scale", "pelvis_x", "pelvis_y", "pelvis_z"] + body.ANGLE_NAMES)
        self.count, self.ann_file = 0, None

    def write(self, pkt, raw=None):
        self.frames.write(json.dumps(pkt if raw is None else {**pkt, "raw": raw}, separators=(",", ":")) + "\n")
        for person in pkt["people"]:
            a = person["angles"]
            self.csv.writerow([f"{pkt['t_capture']:.3f}", pkt["seq"], person["id"], person.get("scale", 1.0)]
                              + [f"{v:.4f}" for v in body.pelvis(person["p"])]
                              + ["" if a[k] is None else a[k] for k in body.ANGLE_NAMES])
        self.count += 1
        if self.count % 30 == 0:
            self.frames.flush()
            self.csv_file.flush()

    def annotate(self, seq, activity, load_kg=0.0):
        """One row of annotations.csv (e.g. the step of a guided protocol the frame was captured in)."""
        if self.ann_file is None:
            self.ann_file = open(self.dir / "annotations.csv", "w", newline="")
            self.ann = csv.writer(self.ann_file)
            self.ann.writerow(["seq", "activity", "load_kg"])
        self.ann.writerow([seq, activity, f"{load_kg:g}"])

    def close(self):
        self.frames.close()
        self.csv_file.close()
        if self.ann_file is not None:
            self.ann_file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Session:
    """A recorded session as arrays over its frames (one person).

    t (T,) seconds from the first frame; P (T, 33, 3) landmarks, NaN where the person is absent;
    vis (T, 33); present (T,); activity (T,) and load (T,) from annotations.csv (empty / 0 without);
    truth: {name: (T,)} from truth.csv or None.
    """

    def __init__(self, path, person=0):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text()) if (self.path / "meta.json").exists() else {}
        lines = (self.path / "frames.jsonl").read_text().splitlines()
        T = len(lines)
        self.seq, self.t = np.zeros(T, int), np.zeros(T)
        self.P, self.vis = np.full((T, len(body.LANDMARKS), 3), np.nan), np.zeros((T, len(body.LANDMARKS)))
        for i, line in enumerate(lines):
            pkt = json.loads(line)
            self.seq[i], self.t[i] = pkt["seq"], pkt["t_capture"]
            for p in pkt["people"]:
                if int(p["id"]) == person:
                    self.P[i], self.vis[i] = p["p"], p["vis"]
                    break
        self.t0 = self.t[0] if T else 0.0
        self.t = self.t - self.t0
        self.present = ~np.isnan(self.P[:, 0, 0])
        self.activity, self.load, self.truth = np.full(T, "", dtype=object), np.zeros(T), None
        for name, target in (("annotations.csv", "annotations"), ("truth.csv", "truth")):
            if (self.path / name).exists():
                table = read_table(self.path / name)
                rows = np.searchsorted(table["seq"], self.seq).clip(0, len(table["seq"]) - 1)
                table = {k: v[rows] for k, v in table.items()}
                if target == "annotations":
                    self.activity, self.load = table["activity"].astype(object), np.nan_to_num(table["load_kg"])
                else:
                    self.truth = table
        self._angles = None

    @property
    def fps(self):
        return (len(self.t) - 1) / self.t[-1] if len(self.t) > 1 and self.t[-1] > 0 else 30.0

    @property
    def angles(self):
        """Posture angles recomputed from the landmarks (current definitions), NaN where hidden."""
        if self._angles is None:
            self._angles = body.angles(self.P, self.vis)
        return self._angles

    @property
    def pelvis(self):
        return body.pelvis(self.P)


def sessions(root=RECORDINGS):
    """Recorded sessions, newest first."""
    return sorted((p for p in Path(root).glob("*") if (p / "frames.jsonl").exists()), reverse=True)


def typing_position(root=RECORDINGS, label="type", min_frames=30):
    """(seat xy, hands xy) where the person typed in the guided sessions under root (median pelvis and wrists
    over frames annotated `label`), or None."""
    seat, hands = [], []
    for path in sessions(root):
        try:
            s = Session(path)
        except (OSError, ValueError, KeyError):
            continue
        m = (np.asarray(s.activity) == label) & s.present
        if m.sum() > min_frames:
            seat.append(np.nanmedian(s.pelvis[m, :2], 0))
            hands.append(np.nanmedian(np.nanmean(s.P[m][:, [body.LM["left_wrist"], body.LM["right_wrist"]], :2], 1), 0))
    return (np.median(seat, 0), np.median(hands, 0)) if seat else None


def title(path):
    """'<id>  <protocol or source>' for lists of sessions."""
    try:
        meta = json.loads((Path(path) / "meta.json").read_text())
    except (OSError, ValueError):
        return Path(path).name
    return f"{Path(path).name}  {meta.get('protocol', {}).get('name') or meta.get('source', '')}"
