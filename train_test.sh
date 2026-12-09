#!/usr/bin/env bash
set -euo pipefail

script_directory=${0%/*}
if [[ $script_directory != "$0" ]]; then
  cd -- "${script_directory:-/}"
fi
case ${OSTYPE:-} in
  msys*)
    project_root=$(pwd -W)
    export PYTHONPATH="$project_root${PYTHONPATH:+;$PYTHONPATH}" ;;
  cygwin*)
    project_root=$(cmd.exe /d /c cd)
    project_root=${project_root%$'\r'}
    export PYTHONPATH="$project_root${PYTHONPATH:+;$PYTHONPATH}" ;;
  *)
    project_root=$PWD
    export PYTHONPATH="$project_root${PYTHONPATH:+:$PYTHONPATH}" ;;
esac

usage() {
  printf '%s\n' \
    'Usage: bash train_test.sh COMMAND [OPTIONS]' \
    '' \
    '  train               Retrain the four paper networks on eight development sites' \
    '  replay-development  Recompute Tables 6, 8 and 9 with the released checkpoints' \
    '  evaluate-unseen      Recompute Table 7 on eligible YA and MRK windows' \
    '  audit-horizons       Audit observation matching at 20, 60 and 120 minutes' \
    '  sampling             Retrain both sampling variants for Table 10' \
    '  replay-sampling      Rebuild Table 10 exactly from the archived sampling results' \
    '' \
    'Use COMMAND --help for its Python options. Set PHOTO_PYTHON to use a specific interpreter.'
}

if [[ $# -eq 0 || $1 == --help || $1 == -h || $1 == help ]]; then
  usage
  exit 0
fi

export PYTHONDONTWRITEBYTECODE=1
python_bin=${PHOTO_PYTHON:-python}
exec "$python_bin" -u scripts/run_release.py "$@"
