"""One-page figure of an analysed session (matplotlib): where the person went and where joints were
overloaded (floor plan), how each region's angle evolved against its REBA bands, and the REBA score."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

from . import ergonomics as erg  # noqa: E402
from . import room  # noqa: E402

INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
STATUS = {"good": "#0ca30c", "warning": "#fab219", "serious": "#ec835a", "critical": "#d03b3b"}
RISK_COLOR = [STATUS["good"], STATUS["good"], STATUS["warning"], STATUS["serious"], STATUS["critical"]]
TITLES = {"trunk": "Trunk flexion", "neck": "Neck flexion", "upper_arm_l": "Left upper-arm elevation",
          "upper_arm_r": "Right upper-arm elevation", "legs": "Knee flexion (not seated)"}


def _style(ax):
    ax.set_facecolor(SURFACE)
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        ax.spines[k].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, labelsize=7, length=2)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def figure(analysis, scene, furniture, cam, path):
    f, A, events, summary = analysis["frame"], analysis["angles"], analysis["events"], analysis["summary"]
    t = f["t"]
    fig = plt.figure(figsize=(16, 9.6), facecolor=SURFACE)
    gs = fig.add_gridspec(len(erg.REGIONS) + 2, 2, width_ratios=[1.0, 1.35], hspace=0.55, wspace=0.12,
                          left=0.04, right=0.98, top=0.93, bottom=0.05)
    rb = summary["reba"]
    fig.suptitle(f"Session {summary['session']}: {summary['duration_s']:.0f} s, a person in view {summary['present_s']:.0f} s"
                 + (f", REBA mean {rb['mean']:.1f} / max {rb['max']}" if rb["mean"] is not None else "")
                 + f", {len(events)} overload events", x=0.04, ha="left", color=INK, fontsize=12)

    # floor plan: furniture height, webcam, path coloured by REBA risk, numbered overload events
    ax = fig.add_subplot(gs[:-2, 0])
    _style(ax)
    ax.grid(False)
    P = room.polygon(scene)
    ext = [furniture.origin[0], furniture.origin[0] + furniture.shape[0] * furniture.cell,
           furniture.origin[1], furniture.origin[1] + furniture.shape[1] * furniture.cell]
    ax.imshow(np.ma.masked_less(furniture.height.T, 0.03), origin="lower", extent=ext, cmap="Greys", vmin=-0.6, vmax=2.4)
    ax.plot(*np.vstack([P, P[:1]]).T, color=INK2, lw=1.2)
    for i, o in enumerate(scene["openings"]):
        c = room.opening_corners(scene, i)
        ax.plot([c[0][0], c[1][0]], [c[0][1], c[1][1]], color="#2a78d6" if o["type"] == "window" else INK2, lw=4,
                solid_capstyle="butt")
        mid = (c[0] + c[1]) / 2
        ax.annotate(o["type"], mid[:2], color=INK2, fontsize=7, ha="center", va="center",
                    xytext=(0, -9 if mid[1] < 0.1 else 9), textcoords="offset points")
    for name, c in zip(furniture.names, furniture.center):
        ax.text(*c, name, fontsize=6, color=MUTED, ha="center", va="center")
    xy = np.column_stack([f["pelvis_x"], f["pelvis_y"]])
    seg = np.stack([xy[:-1], xy[1:]], 1)
    ok = np.isfinite(seg).all((1, 2))
    lc = LineCollection(seg[ok], colors=np.array(RISK_COLOR)[f["risk"][:-1][ok]], linewidths=2.2, capstyle="round")
    ax.add_collection(lc)
    if cam is not None:
        C = cam["C"]
        ax.plot(*C[:2], marker="s", color=INK, ms=7)
        ax.annotate("webcam", C[:2], xytext=(6, 4), textcoords="offset points", fontsize=7, color=INK)
        w = cam["size"][0]
        for u in (0, w):                                  # horizontal field of view on the floor plan
            ray = cam["R"] @ np.linalg.solve(cam["K"], [u, cam["size"][1] / 2, 1.0])
            ax.plot(*np.array([C[:2], C[:2] + 2.5 * ray[:2] / np.linalg.norm(ray[:2])]).T, color=MUTED, lw=0.8, ls="--")
    spots = []                                            # events at the same place share one marker
    for k, e in enumerate(events, 1):
        p = np.array(e["where"][:2])
        j = next((j for j, (q, _) in enumerate(spots) if np.linalg.norm(q - p) < 0.25), None)
        spots.append((p, [k])) if j is None else spots[j][1].append(k)
    for p, ks in spots:
        ax.plot(*p, "o", ms=11 + 4 * len(ks), mfc=STATUS["critical"], mec="white", mew=2)
        ax.text(*p, ",".join(map(str, ks)), color="white", fontsize=7, ha="center", va="center", weight="bold")
    ax.set_xlim(P[:, 0].min() - 0.3, P[:, 0].max() + 0.3)
    ax.set_ylim(P[:, 1].min() - 0.3, P[:, 1].max() + 0.3)
    ax.set_aspect("equal")
    ax.set_title("Path coloured by REBA risk, overload events", fontsize=9, color=INK, loc="left")

    # event list
    ax = fig.add_subplot(gs[-2:, 0])
    ax.axis("off")
    handles = [plt.Line2D([], [], color=RISK_COLOR[i + 1], lw=3) for i in range(4)] + [
        plt.Line2D([], [], ls="", marker="o", ms=9, mfc=STATUS["critical"], mec="white")]
    ax.legend(handles, ["REBA negligible / low", "REBA medium", "REBA high", "REBA very high", "overload event (#)"],
              loc="upper left", bbox_to_anchor=(0, 1.12), ncol=5, fontsize=7, frameon=False, labelcolor=INK2,
              handlelength=1.5, columnspacing=1.2)
    lines = [f"#{k}  {e['start']:5.1f}-{e['end']:5.1f} s  {TITLES[e['region']].lower():26s} peak {e['peak_deg']:5.1f} deg"
             f"  near {e['near']}" + (f"  ({e['activity']})" if e["activity"] else "")
             + ("" if e["confirmed"] else f"  [estimated: joint seen {e['seen_pct']:.0f}%]") for k, e in enumerate(events, 1)]
    off = summary.get("neutral_offsets_deg")
    if off:
        lines += ["", "angles relative to the neutral stance (static pose-estimate offsets subtracted, deg): "
                  + ", ".join(f"{k.replace('_flex', '').replace('shoulder_elev', 'upper arm')} {v:+.0f}" for k, v in off.items()
                              if abs(v) >= 1)]
    v = summary.get("validation")
    if v:
        mae = v["angle_mae_deg"]
        lines += ["", f"vs ground truth: angle MAE trunk {mae['trunk_flex']:.1f}, neck {mae['neck_flex']:.1f}, upper arm "
                      f"{mae['shoulder_elev_l']:.1f}/{mae['shoulder_elev_r']:.1f}, knee {mae['knee_flex_l']:.1f}/"
                      f"{mae['knee_flex_r']:.1f} deg",
                  f"                 REBA exact {v['reba_exact_pct']:.0f}%, within 1: {v['reba_within1_pct']:.0f}%, "
                  f"risk band {v['risk_exact_pct']:.0f}%; overload events {v['detected_true_events']}/{v['true_events']} "
                  f"found, {v['false_events']} false ({v['false_confirmed_events']} of them confirmed)"]
    ax.text(0, 0.88, "\n".join(lines) or "no overload events", va="top", ha="left", family="monospace", fontsize=7,
            color=INK2, wrap=True)

    # activity track (a webcam session has no annotations: when a person was in view instead)
    ax = fig.add_subplot(gs[0, 1])
    _style(ax)
    ax.grid(False)
    act = np.asarray(f["activity"], dtype=str)
    here = np.asarray(f["present"], bool)
    if not (act != "").any():
        for a, b in erg.runs(here):
            ax.axvspan(t[a], t[b - 1], color="#d9d8d2", lw=0)
    starts = np.flatnonzero(np.r_[True, act[1:] != act[:-1]])
    for k, a in enumerate(starts):
        b = starts[k + 1] if k + 1 < len(starts) else len(t) - 1
        if act[a]:
            ax.axvspan(t[a], t[b], color=GRID if k % 2 else "#f0efec", lw=0)
            if t[b] - t[a] > 0.2 * len(act[a]):
                ax.text((t[a] + t[b]) / 2, 0.72 if k % 2 else 0.28, act[a], ha="center", va="center", fontsize=6.5,
                        color=INK2, clip_on=True)
    ax.set_yticks([])
    ax.set_xlim(t[0], t[-1])
    ax.set_title("Activity" if (act != "").any() else "Person in view (no activity annotations)", fontsize=8, color=INK,
                 loc="left")
    ax.tick_params(labelbottom=False)

    # one panel per region: angle, REBA band edges, overload spans
    for k, region in enumerate(erg.REGIONS):
        ax = fig.add_subplot(gs[k + 1, 1], sharex=fig.axes[-1])
        _style(ax)
        x = erg.region_angle(A, region)
        lo, hi = erg.LIMITS[region]
        for e in events:
            if e["region"] == region:
                ax.axvspan(e["start"], e["end"], color=STATUS["critical"], alpha=0.18, lw=0)
        for y, c in ((lo, STATUS["warning"]), (hi, STATUS["critical"])):
            ax.axhline(y, color=c, lw=0.8, ls="--")
        ax.plot(t, x, color=INK, lw=1.0)
        top = max(np.nanmax(np.r_[x, hi]) * 1.1, hi * 1.25)
        ax.set_ylim(min(np.nanmin(np.r_[x, 0.0]) - 5, -5), top)
        ax.set_title(f"{TITLES[region]} [deg]  (caution {lo:.0f}, overload {hi:.0f})", fontsize=8, color=INK, loc="left")
        ax.tick_params(labelbottom=False)

    ax = fig.add_subplot(gs[-1, 1], sharex=fig.axes[-1])
    _style(ax)
    ax.scatter(t[here], f["reba"][here], c=np.array(RISK_COLOR)[f["risk"][here]], s=2, lw=0)
    for y in (1.5, 3.5, 7.5, 10.5):
        ax.axhline(y, color=GRID, lw=0.8)
    ax.set_ylim(0, 13)
    ax.set_title("REBA score per frame (colour = risk band)", fontsize=8, color=INK, loc="left")
    ax.set_xlabel("time [s]", fontsize=8, color=MUTED)
    fig.savefig(path, dpi=110, facecolor=SURFACE)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- lighting

def _lux_axes(ax, scene, result, vmax, norm=None):
    """Illuminance at the grid points as square cells over the floor plan (and the work position, if given)."""
    _style(ax)
    ax.grid(False)
    P = room.polygon(scene)
    pts, E, s = result["points"], result["E"], result["spacing"]
    cells = [plt.Rectangle(p - s / 2, s, s) for p in pts]
    from matplotlib.collections import PatchCollection
    ok = np.isfinite(E)
    for p in pts[~ok]:                                    # no reading: inside or under furniture
        ax.add_patch(plt.Rectangle(p - s / 2, s, s, color=GRID, lw=0))
    pc = PatchCollection([c for c, k in zip(cells, ok) if k], cmap="inferno", lw=0)
    pc.set_array(E[ok])
    if norm is not None:
        pc.set_norm(norm)
    else:
        pc.set_clim(0, vmax)
    ax.add_collection(pc)
    ax.plot(*np.vstack([P, P[:1]]).T, color=INK2, lw=1.2)
    for i, o in enumerate(scene["openings"]):
        c = room.opening_corners(scene, i)
        ax.plot([c[0][0], c[1][0]], [c[0][1], c[1][1]], color="#2a78d6" if o["type"] == "window" else INK2, lw=4,
                solid_capstyle="butt")
    for L in scene["lights"]:
        w, h = L["size"]
        a = np.radians(L["yaw_deg"])
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        box = (R @ (np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]) * [w / 2, h / 2]).T).T + L["center"]
        ax.plot(*box.T, color="#c3c2b7" if L.get("on", True) else MUTED, lw=0.8, ls="-" if L.get("on", True) else ":")
    if result.get("task") is not None:
        ax.plot(*result["task"], marker="*", ms=13, mfc="white", mec=INK, mew=1.0)
    ax.set_xlim(P[:, 0].min() - 0.2, P[:, 0].max() + 0.2)
    ax.set_ylim(P[:, 1].min() - 0.2, P[:, 1].max() + 0.2)
    ax.set_aspect("equal")
    return pc


def illuminance_figure(scene, result, path, title, vmax=None):
    st = result["stats"]
    vmax = vmax or float(np.nanpercentile(result["E"], 98))
    fig, ax = plt.subplots(figsize=(6.4, 6.6), facecolor=SURFACE)
    pc = _lux_axes(ax, scene, result, vmax)
    cb = fig.colorbar(pc, ax=ax, shrink=0.8, pad=0.02)
    cb.set_label("work-plane illuminance [lux]", color=INK2, fontsize=8)
    cb.ax.tick_params(colors=MUTED, labelsize=7)
    ax.set_title(f"{title}\nmean {st['E_mean_lux']:.0f} lx, min {st['E_min_lux']:.0f}, max {st['E_max_lux']:.0f}, "
                 f"U0 {st['U0']:.2f}, >= 500 lx at {st['share_500lux_pct']:.0f}% of points "
                 f"({result['height']:.2f} m, {result['spacing']:.2f} m grid)", fontsize=8, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=120, facecolor=SURFACE)
    plt.close(fig)
    return path


def variants_figure(results, path):
    """Small multiples of illuminance maps on one logarithmic colour scale, one per what-if variant; the star is the
    work position (task illuminance in the title) and 500 lx (EN 12464-1, office tasks) is marked on the scale."""
    from matplotlib.colors import LogNorm
    names = list(results)
    top = float(np.nanpercentile(np.concatenate([r["E"] for r in results.values()]), 99.5))
    norm = LogNorm(vmin=50, vmax=max(1000.0, top))
    cols = 3 if len(names) in (5, 6, 9) else min(4, len(names))
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.8 * cols, 4.0 * rows), facecolor=SURFACE, squeeze=False)
    for ax, name in zip(axes.ravel(), names):
        pc = _lux_axes(ax, results[name]["scene"], results[name], None, norm=norm)
        st = results[name]["stats"]
        task = f", task {results[name]['task_lux']:.0f} lx" if results[name].get("task_lux") is not None else ""
        ax.set_title(f"{name}\nmean {st['E_mean_lux']:.0f} lx, U0 {st['U0']:.2f}{task}", fontsize=8, color=INK, loc="left")
        ax.tick_params(labelleft=False, labelbottom=False)
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    cb = fig.colorbar(pc, ax=axes, shrink=0.6, pad=0.01)
    cb.set_label("work-plane illuminance [lux], log scale; line: 500 lx; star: where the person worked", color=INK2,
                 fontsize=8)
    cb.ax.axhline(500, color="white", lw=1.5)
    cb.ax.tick_params(colors=MUTED, labelsize=7)
    fig.savefig(path, dpi=110, facecolor=SURFACE)
    plt.close(fig)
    return path


def luminance_figure(L, path, title):
    """Luminance image in false colour on a log scale [cd/m^2]."""
    from matplotlib.colors import LogNorm
    fig, ax = plt.subplots(figsize=(8, 4.8), facecolor=SURFACE)
    im = ax.imshow(np.clip(L, 1e-2, None), cmap="inferno", norm=LogNorm(vmin=1, vmax=max(10.0, float(np.nanmax(L)))))
    ax.axis("off")
    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.01)
    cb.set_label("luminance [cd/m²]", color=INK2, fontsize=8)
    cb.ax.tick_params(colors=MUTED, labelsize=7)
    ax.set_title(f"{title}: mean {np.nanmean(L):.0f}, 95th percentile {np.nanpercentile(L, 95):.0f}, max "
                 f"{np.nanmax(L):.0f} cd/m²", fontsize=8, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110, facecolor=SURFACE)
    plt.close(fig)
    return path
