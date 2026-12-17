#!/usr/bin/env bash
#SBATCH --job-name=procyon-human-v2
#SBATCH --partition=l40-gpu
#SBATCH --qos=gpu_access
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=slurm-procyon-human-%j.out
#SBATCH --error=slurm-procyon-human-%j.err
set -Eeuo pipefail
BENCH_DIR="${BENCH_DIR:-${SLURM_SUBMIT_DIR}}"
PROCYON_DIR="${PROCYON_DIR:-/users/c/l/cleber/procyon/code/ProCyon}"
PROCYON_ENV="${PROCYON_ENV:-${PROCYON_DIR}/.venv}"
PROCYON_DATA="${PROCYON_DATA:-/users/c/l/cleber/procyon/assets/ProCyon-Instruct}"
PROCYON_CHECKPOINT="${PROCYON_CHECKPOINT:-/users/c/l/cleber/procyon/assets/ProCyon-Full}"
BENCH_OUT="${BENCH_OUT:-/users/c/l/cleber/procyon/runs/robokop_human_v2}"
MODE="${BENCH_MODE:-smoke}"
case "${MODE}" in
 smoke) INPUT="${BENCH_OUT}/smoke/smoke_input.csv" ;;
 full) INPUT="${BENCH_OUT}/prepare/heldout_prepared.csv" ;;
 *) echo 'BENCH_MODE must be smoke or full' >&2; exit 2 ;;
esac
test -r "${INPUT}" || { echo "Missing input: ${INPUT}; complete preparation first" >&2; exit 2; }
test -f "${PROCYON_DIR}/.env"
module purge
module load cuda/12.2
source "${PROCYON_ENV}/bin/activate"
set -a
source "${PROCYON_DIR}/.env"
set +a
export DATA_DIR="${PROCYON_DATA}" HOME_DIR="${PROCYON_DIR}" PYTHONUNBUFFERED=1
export PYTHONPATH="${PROCYON_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
echo "Input: ${INPUT}; results: ${BENCH_OUT}/${MODE}"
nvidia-smi
python "${BENCH_DIR}/predict.py" --prepared "${INPUT}" --checkpoint "${PROCYON_CHECKPOINT}" --out-dir "${BENCH_OUT}/${MODE}/inference" --retry-errors
if [[ "${MODE}" == full ]]; then
 python "${BENCH_DIR}/analyze.py" --predictions "${BENCH_OUT}/${MODE}/inference/predictions.csv" --out-dir "${BENCH_OUT}/${MODE}/analysis"
fi
