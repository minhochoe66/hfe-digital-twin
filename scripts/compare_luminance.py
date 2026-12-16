"""Real room vs twin: relative luminance seen by the calibrated webcam (exposure bracket) and by the twin.

    .venv-pose/bin/python scripts/compare_luminance.py <captures/<id>> [--twin <results/lighting/webcam_view.npy>]

The bracket of scripts/capture_exposures.py is merged into a radiance map (OpenCV: Debevec response and
merge), turned into luminance and undistorted to the twin webcam's pinhole model. With --twin (the luminance
the twin renders through /World/Cameras/Webcam, scripts/measure_light.py --webcam-view) both are normalised by
their median, since the webcam is not calibrated in cd/m2, and compared pixel by pixel (log10 ratio, Pearson r
of log luminance). Writes rooms/<room>/results/lighting/real_vs_twin_luminance.png and the merged map
(<capture>/luminance.npy).
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hfetwin import ROOM, camera  # noqa: E402
from hfetwin.report import INK, MUTED, SURFACE, _style  # noqa: E402


def merge(capture):
    """Linear luminance (relative) of an exposure bracket."""
    meta = json.loads((capture / "capture.json").read_text())
    shots = meta["shots"]                                             # the darkest frames hold the luminaire
    imgs = [cv2.imread(str(capture / s["file"])) for s in shots]
    times = np.array([s["exposure_s"] for s in shots], np.float32)
    response = cv2.createCalibrateDebevec(samples=120).process(imgs, times)
    hdr = cv2.createMergeDebevec().process(imgs, times, response)    # BGR, relative radiance
    lum = hdr[..., 2] * 0.2126 + hdr[..., 1] * 0.7152 + hdr[..., 0] * 0.0722
    return lum.astype(np.float32), meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("capture")
    ap.add_argument("--twin", help="twin luminance through the webcam (.npy, cd/m2)")
    args = ap.parse_args()
    capture = Path(args.capture)
    lum, meta = merge(capture)
    np.save(capture / "luminance.npy", lum)
    cam = meta["camera"]
    size = tuple(meta["size"])
    K = camera.scale_K(cam["K"], cam["image_size"], size)
    print(f"[luminance] merged {len(meta['shots'])} exposures: median {np.median(lum):.3g}, 99th pct "
          f"{np.percentile(lum, 99):.3g} (relative), dynamic range {np.percentile(lum, 99.9) / max(np.percentile(lum, 1), 1e-9):.0f}:1")
    if not args.twin:
        return
    twin = np.load(args.twin).astype(np.float32)
    th, tw = twin.shape
    Kc = camera.scale_K(K, size, (tw, th))
    Kt = np.array([[Kc[0, 0], 0, tw / 2], [0, Kc[0, 0], th / 2], [0, 0, 1.0]])            # the twin's centred camera
    real = cv2.undistort(cv2.resize(lum, (tw, th), interpolation=cv2.INTER_AREA), Kc, np.array(cam["dist"]), None, Kt)
    valid = (real > 0) & np.isfinite(twin) & (twin > 0)
    r = np.log10(np.where(valid, real / np.median(real[valid]), np.nan))
    t = np.log10(np.where(valid, twin / np.median(twin[valid]), np.nan))
    ok = np.isfinite(r) & np.isfinite(t)
    pearson = float(np.corrcoef(r[ok], t[ok])[0, 1])
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.6), facecolor=SURFACE,
                             gridspec_kw={"hspace": 0.22, "wspace": 0.16, "left": 0.03, "right": 0.97, "top": 0.9,
                                          "bottom": 0.06})
    lim = (-1.5, 1.5)
    for ax, img, title in ((axes[0, 0], r, "real room (webcam HDR), log10 L / median"),
                           (axes[0, 1], t, "twin (path traced, same camera), log10 L / median")):
        im = ax.imshow(img, cmap="inferno", vmin=lim[0], vmax=lim[1])
        ax.set_axis_off()
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    ax = axes[1, 0]
    d = ax.imshow(t - r, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_axis_off()
    ax.set_title("twin minus real (log10): red = twin brighter, blue = real brighter", fontsize=10, color=INK, loc="left")
    fig.colorbar(d, ax=ax, fraction=0.03, pad=0.01)
    ax = axes[1, 1]
    _style(ax)
    sel = np.flatnonzero(ok.ravel())[:: max(1, ok.sum() // 20000)]
    ax.scatter(r.ravel()[sel], t.ravel()[sel], s=1, alpha=0.25, color="#2a78d6", lw=0)
    ax.plot(lim, lim, color=MUTED, lw=1, ls="--")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel("real, log10 L / median", fontsize=9, color=MUTED)
    ax.set_ylabel("twin, log10 L / median", fontsize=9, color=MUTED)
    ax.set_title(f"per pixel: Pearson r = {pearson:.2f}, median |difference| = {np.median(np.abs((t - r)[ok])):.2f}",
                 fontsize=10, color=INK, loc="left")
    fig.suptitle("Luminance pattern seen by the calibrated webcam: real room at night vs digital twin (luminaires only)",
                 x=0.03, ha="left", fontsize=12, color=INK)
    out = ROOM / "results" / "lighting"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "real_vs_twin_luminance.png", dpi=120, facecolor=SURFACE)
    plt.close(fig)
    print(f"[luminance] Pearson r of log luminance {pearson:.2f}; median |log10 ratio| "
          f"{np.median(np.abs((t - r)[ok])):.2f} -> {out / 'real_vs_twin_luminance.png'}")


if __name__ == "__main__":
    main()
