#!/usr/bin/env bash
#SBATCH --job-name=hybrid-procyon-train
#SBATCH --partition=l40-gpu
#SBATCH --qos=gpu_access
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=hybrid-procyon-train-%j.out
#SBATCH --error=hybrid-procyon-train-%j.err
set -Eeuo pipefail
PROCYON_DIR=/users/c/l/cleber/procyon/code/ProCyon
PROCYON_DATA=/users/c/l/cleber/procyon/assets/ProCyon-Instruct
PROCYON_CHECKPOINT=/users/c/l/cleber/procyon/assets/ProCyon-Full
PREPARED=/users/c/l/cleber/procyon/runs/robokop_human_v2/prepare/train_prepared.csv
OUT=/users/c/l/cleber/procyon/runs/robokop_human_v2/train/inference
module purge
module load cuda/12.2
source "${PROCYON_DIR}/.venv/bin/activate"
set -a
source "${PROCYON_DIR}/.env"
set +a
export DATA_DIR="${PROCYON_DATA}" HOME_DIR="${PROCYON_DIR}" PYTHONUNBUFFERED=1
export PYTHONPATH="${PROCYON_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
nvidia-smi
python /users/c/l/cleber/robokop_human_v2/predict.py --prepared "${PREPARED}" --checkpoint "${PROCYON_CHECKPOINT}" --out-dir "${OUT}" --retry-errors
