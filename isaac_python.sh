#!/usr/bin/env bash
# Isaac Sim's Python for the headless scripts and tests, e.g. ./isaac_python.sh scripts/build_scene.py ...
# Uses a standalone install ($ISAACSIM_DIR, default ~/isaacsim) or a pip install ($ISAACSIM_VENV, or the
# `isaacsim` package of the active Python).
if [ -x "${ISAACSIM_DIR:-$HOME/isaacsim}/python.sh" ]; then
    exec "${ISAACSIM_DIR:-$HOME/isaacsim}/python.sh" "$@"
fi
PY="${ISAACSIM_VENV:+$ISAACSIM_VENV/bin/python}"
PY="${PY:-$(command -v python3)}"
export OMNI_KIT_ACCEPT_EULA=YES
"$PY" -c "import importlib.util, sys; sys.exit(importlib.util.find_spec('isaacsim') is None)" 2>/dev/null ||
    { echo "Isaac Sim not found: set ISAACSIM_DIR (standalone) or ISAACSIM_VENV (pip install)" >&2; exit 1; }
exec "$PY" "$@"
