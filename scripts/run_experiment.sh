#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ -z "${VIRTUAL_ENV:-}" ]]; then
    source "${VENV_PATH:-$HOME/.venvs/mai-physical-ai}/bin/activate"
fi

export MUJOCO_GL=osmesa OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2
export PYTHONUNBUFFERED=1

mkdir -p runs
exec 9>runs/experiment.lock
flock -n 9 || { echo "Experiment already running"; exit 1; }

if [[ ! -f runs/experiment/expert.json ]]; then
    python -m scripts.compare_ppo 2>&1 | tee -a runs/ppo.log
fi

python -m scripts.experiment 2>&1 | tee -a runs/experiment.log

python -m scripts.results
