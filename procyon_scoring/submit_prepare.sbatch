#!/usr/bin/env bash
#SBATCH --job-name=procyon-map-v2
#SBATCH --partition=hov,general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-procyon-map-%j.out
#SBATCH --error=slurm-procyon-map-%j.err
set -Eeuo pipefail
BENCH_DIR="${BENCH_DIR:-${SLURM_SUBMIT_DIR}}"
PROCYON_DIR="${PROCYON_DIR:-/users/c/l/cleber/procyon/code/ProCyon}"
PROCYON_ENV="${PROCYON_ENV:-${PROCYON_DIR}/.venv}"
PROCYON_DATA="${PROCYON_DATA:-/users/c/l/cleber/procyon/assets/ProCyon-Instruct}"
ROBO_RUN_DIR="${ROBO_RUN_DIR:-/users/c/l/cleber/robokop_focused_protein_pairs/human_v2}"
BENCH_OUT="${BENCH_OUT:-/users/c/l/cleber/procyon/runs/robokop_human_v2}"
test -f "${BENCH_DIR}/prepare.py"
test -r "${ROBO_RUN_DIR}/train.csv" && test -r "${ROBO_RUN_DIR}/heldout.csv"
source "${PROCYON_ENV}/bin/activate"
export PYTHONUNBUFFERED=1
python "${BENCH_DIR}/prepare.py" --train "${ROBO_RUN_DIR}/train.csv" --heldout "${ROBO_RUN_DIR}/heldout.csv" --data-dir "${PROCYON_DATA}" --out-dir "${BENCH_OUT}/prepare"
python "${BENCH_DIR}/select_smoke.py" --prepared "${BENCH_OUT}/prepare/heldout_prepared.csv" --out "${BENCH_OUT}/smoke/smoke_input.csv" --size "${SMOKE_SIZE:-10}"
printf 'Prepared data and smoke input: %s\n' "${BENCH_OUT}"
