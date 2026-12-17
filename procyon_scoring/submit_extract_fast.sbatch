#!/usr/bin/env bash
#SBATCH --job-name=robokop-fast
#SBATCH --partition=hov,general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=2-24:00:00
#SBATCH --output=slurm-robokop-fast-%j.out
#SBATCH --error=slurm-robokop-fast-%j.err
set -Eeuo pipefail
PROJECT_DIR="${ROBO_PROJECT_DIR:-${SLURM_SUBMIT_DIR}}"
ENV_PREFIX="${ROBO_CONDA_ENV:-/nas/longleaf/home/cleber/conda-envs/robokop-proteome}"
ROBO_RUN_DIR="${ROBO_RUN_DIR:-/users/c/l/cleber/robokop_focused_protein_pairs/human_v2}"
test -f "${PROJECT_DIR}/extract_human_fast.py" || { echo 'Submit from the directory containing extract_human_fast.py' >&2; exit 2; }
test -f "${ROBO_RUN_DIR}/extraction_state.sqlite3" || { echo "Missing state database in ${ROBO_RUN_DIR}; set ROBO_RUN_DIR to the original output directory" >&2; exit 2; }
if ! command -v conda >/dev/null 2>&1; then module purge; module load miniforge 2>/dev/null || module load anaconda; fi
CONDA_BASE="$(conda info --base)"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${ENV_PREFIX}"
export PYTHONUNBUFFERED=1
printf 'Resuming output directory: %s\n' "${ROBO_RUN_DIR}"
python "${PROJECT_DIR}/extract_human_fast.py" --out-dir "${ROBO_RUN_DIR}" --heldout-fraction "${ROBO_HELDOUT_FRACTION:-0.20}" --negatives-per-positive "${ROBO_NEGATIVES_PER_POSITIVE:-1}" --absence-batch-size "${ROBO_ABSENCE_BATCH_SIZE:-100}" --timeout "${ROBO_TIMEOUT:-120}"
