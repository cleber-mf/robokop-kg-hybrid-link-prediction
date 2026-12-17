#!/usr/bin/env bash
#SBATCH --job-name=robokop-human-v2
#SBATCH --partition=hov,general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-robokop-human-%j.out
#SBATCH --error=slurm-robokop-human-%j.err
set -Eeuo pipefail
PROJECT_DIR="${ROBO_PROJECT_DIR:-${SLURM_SUBMIT_DIR}}"
ENV_PREFIX="${ROBO_CONDA_ENV:-/nas/longleaf/home/cleber/conda-envs/robokop-proteome}"
ROBO_RUN_DIR="${ROBO_RUN_DIR:-/users/c/l/cleber/robokop_focused_protein_pairs/human_v2}"
test -f "${PROJECT_DIR}/extract.py" || { echo 'Submit from the human_v2 code directory' >&2; exit 2; }
if ! command -v conda >/dev/null 2>&1; then module purge; module load miniforge 2>/dev/null || module load anaconda; fi
CONDA_BASE="$(conda info --base)"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${ENV_PREFIX}"
export PYTHONUNBUFFERED=1
mkdir -p "${ROBO_RUN_DIR}"
printf 'Output: %s\n' "${ROBO_RUN_DIR}"
python "${PROJECT_DIR}/extract.py" --out-dir "${ROBO_RUN_DIR}" --heldout-fraction "${ROBO_HELDOUT_FRACTION:-0.20}" --negatives-per-positive "${ROBO_NEGATIVES_PER_POSITIVE:-1}" --timeout 300
