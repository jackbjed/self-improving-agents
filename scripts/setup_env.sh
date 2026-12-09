#!/usr/bin/env bash
# Creates (or recreates) an environment with uv, inside this repository (Python and uv's cache under .uv/; nothing
# global is touched).
#   scripts/setup_env.sh             .venv            the core environment: simulator, sessions, evaluation, tests
#   scripts/setup_env.sh sam3        envs/.sam3       the SAM3 text service (envs/sam3.txt)
#   scripts/setup_env.sh maniskill   envs/.maniskill  the Sim2Sim target simulator (envs/maniskill.txt), with this package
#   scripts/setup_env.sh usd         envs/.usd        the one-time conversion of RoboDojo's objects (envs/usd.txt)
#   scripts/setup_env.sh robot       envs/.robot      the real robot's episode server (envs/robot.txt)
# With --locked after the name, every package is installed at the version listed in envs/locks/<name>.txt (the full
# set of a tested installation; the requirement files pin the direct dependencies only).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
unset VIRTUAL_ENV VIRTUAL_ENV_PROMPT CONDA_PREFIX || true
export UV_PYTHON_INSTALL_DIR="$ROOT/.uv/python" UV_CACHE_DIR="$ROOT/.uv/cache" PYTHONNOUSERSITE=1

NAME="${1:-core}"
LOCK=()
if [ "${2:-}" = "--locked" ]; then
    [ -f "$ROOT/envs/locks/$NAME.txt" ] || { echo "no lock file: envs/locks/$NAME.txt" >&2; exit 2; }
    LOCK=(--constraint "$ROOT/envs/locks/$NAME.txt")
fi

venv() {                                                           # venv DIR PYTHON_VERSION REQUIREMENTS
    uv venv --clear --python-preference only-managed --python "$2" "$ROOT/$1"           # (re-running recreates it)
    [ -z "$3" ] || uv pip install --python "$ROOT/$1/bin/python" "${LOCK[@]}" -r "$ROOT/$3"
}

case "$NAME" in
    core)
        venv .venv 3.11 ""
        uv pip install --python "$ROOT/.venv/bin/python" "${LOCK[@]}" -e "$ROOT[dev]"
        "$ROOT/.venv/bin/python" -I -c "import mujoco; print('core environment ok: mujoco', mujoco.__version__)" ;;
    sam3)
        venv envs/.sam3 3.12 envs/sam3.txt ;;
    maniskill)
        venv envs/.maniskill 3.11 envs/maniskill.txt
        uv pip install --python "$ROOT/envs/.maniskill/bin/python" --no-deps -e "$ROOT" ;;
    usd)
        venv envs/.usd 3.11 envs/usd.txt ;;
    robot)
        venv envs/.robot 3.11 envs/robot.txt ;;
    *)
        sed -n '4,10p' "$0"; exit 2 ;;
esac
