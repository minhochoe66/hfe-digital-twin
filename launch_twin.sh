#!/usr/bin/env bash
# Open the twin in Isaac Sim with the "Digital Twin" panel (exts/twin.control) and the "Webcam Skeleton"
# panel (exts/twin.mocap: live skeleton, replay and posture analysis). Isaac Sim is found like isaac_python.sh.
HERE="$(cd "$(dirname "$0")" && pwd)"
ARGS=(--ext-folder "$HERE/exts" --enable twin.control --enable twin.mocap)
if [ -x "${ISAACSIM_DIR:-$HOME/isaacsim}/isaac-sim.sh" ]; then
    exec "${ISAACSIM_DIR:-$HOME/isaacsim}/isaac-sim.sh" "${ARGS[@]}" "$@"
fi
BIN="${ISAACSIM_VENV:+$ISAACSIM_VENV/bin/isaacsim}"
BIN="${BIN:-$(command -v isaacsim)}"
[ -x "$BIN" ] || { echo "Isaac Sim not found: set ISAACSIM_DIR (standalone) or ISAACSIM_VENV (pip install)" >&2; exit 1; }
OMNI_KIT_ACCEPT_EULA=YES exec "$BIN" "${ARGS[@]}" "$@"
