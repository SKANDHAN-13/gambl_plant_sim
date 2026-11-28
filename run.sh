#!/usr/bin/env bash
# Launch the GAMBL plant visualisation with an Isaac Sim 4.5 Python environment.
# Override the interpreter with:  ISAAC_PYTHON=/path/to/venv/bin/python ./run.sh ...
export OMNI_KIT_ACCEPT_EULA=YES
PY="${ISAAC_PYTHON:-$HOME/marl_isaac_venv/bin/python}"
exec "$PY" "$(dirname "$0")/app.py" "$@"
