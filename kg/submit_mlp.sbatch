#!/bin/bash
#SBATCH --job-name=robokop-kg-mlp
#SBATCH --partition=tropshalab,l40-gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=1-24:00:00
#SBATCH --output=slurm-kg-mlp-%j.out
#SBATCH --error=slurm-kg-mlp-%j.err
set -euo pipefail
module load cuda/12.2
PYTHON=/users/c/l/cleber/procyon/code/ProCyon/.venv/bin/python
DATA=/users/c/l/cleber/robokop_focused_protein_pairs/human_v2
OUT=/users/c/l/cleber/procyon/runs/robokop_kg_mlp_${SLURM_JOB_ID}
"$PYTHON" "${SLURM_SUBMIT_DIR}/run_mlp.py" --data "$DATA" --out "$OUT"
