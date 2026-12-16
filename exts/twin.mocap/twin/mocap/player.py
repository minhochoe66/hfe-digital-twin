"""Replay of a recorded session: a time cursor over its frames, plus the session's analysis."""

import copy
import math

import numpy as np

from .rig import ROOT  # noqa: F401  (puts the repository on sys.path)
from hfetwin import ROOM, body, ergonomics, room, session, usd_scene  # noqa: E402


def current_scene(stage, scene):
    """The twin as it is now: scene dict with the furniture layout read back from the open stage
    (moved, duplicated or deleted objects), so an analysis follows edits made in the viewport."""
    scene = copy.deepcopy(scene)
    if stage is not None and stage.GetPrimAtPath("/World/Objects").IsValid():
        usd_scene.read_back(stage, scene, ROOM)
    return scene


class Player:
    def __init__(self, path, scene):
        self.session = session.Session(path)
        self.time, self.playing, self.speed = 0.0, False, 1.0
        self.analyze(scene)

    def analyze(self, scene):
        """(Re-)run the analysis against a furniture layout."""
        self.furniture = room.Furniture(scene)
        self.analysis = ergonomics.analyze(self.session, self.furniture, scene, neutral=ergonomics.neutral_for(self.session))
        self.heat = ergonomics.heatmap(self.analysis, self.furniture)

    @property
    def name(self):
        return self.session.path.name

    @property
    def duration(self):
        return float(self.session.t[-1])

    @property
    def index(self):
        return int(np.clip(np.searchsorted(self.session.t, self.time, side="right") - 1, 0, len(self.session.t) - 1))

    def step(self, dt):
        """Advance while playing; True when the shown frame changed."""
        if not self.playing:
            return False
        i = self.index
        self.time = min(self.time + dt * self.speed, self.duration)
        if self.time >= self.duration:
            self.playing = False
        return self.index != i

    def seek(self, t):
        self.time = float(np.clip(t, 0.0, self.duration))

    def event_time(self, direction):
        """Start of the next (+1) / previous (-1) overload event from the cursor, or None."""
        starts = [e["start"] for e in self.analysis["events"]]
        later = [s for s in starts if (s - self.time) * direction > 0.05]
        return (min if direction > 0 else max)(later) if later else None

    def frame(self):
        """(people as in a datagram, {person id: {region: level}}, info) at the cursor."""
        i, s, f = self.index, self.session, self.analysis["frame"]
        if not s.present[i]:
            return [], {}, {"t": s.t[i]}
        angles = {k: None if math.isnan(v[i]) else float(v[i]) for k, v in s.angles.items()}
        person = {"id": 0, "p": s.P[i], "vis": s.vis[i], "angles": angles}
        levels = {r: int(self.analysis["levels"][r][i]) for r in ergonomics.REGIONS}
        info = {"t": s.t[i], "activity": str(f["activity"][i]), "reba": int(f["reba"][i]),
                "risk": ergonomics.RISK[int(f["risk"][i])], "seated": bool(f["seated"][i]), "near": str(f["near"][i]),
                "load": float(f["load_kg"][i]), "angles_used": {r: float(ergonomics.region_angle(
                    self.analysis["angles"], r)[i]) for r in ergonomics.REGIONS}}
        return [person], {0: levels}, info


def live_levels(person, furniture):
    """Region levels of one live datagram person (hidden angles: -1)."""
    A = {k: np.array([np.nan if v is None else v], float) for k, v in person["angles"].items()}
    sit = ergonomics.seated(body.pelvis(np.asarray(person["p"], float))[None], furniture)
    return {r: int(v[0]) for r, v in ergonomics.levels(A, sit).items()}
