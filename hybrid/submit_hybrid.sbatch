#!/usr/bin/env bash
#SBATCH --job-name=robokop-consensus-mlp
#SBATCH --partition=general
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=hybrid-train-%j.out
#SBATCH --error=hybrid-train-%j.err
set -euo pipefail
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
P=/users/c/l/cleber/procyon
PY=$P/code/ProCyon/.venv/bin/python
RUN=$P/runs/robokop_hybrid_preparation
DATA=/users/c/l/cleber/robokop_focused_protein_pairs/human_v2
OUT=$P/runs/robokop_hybrid_consensus_$SLURM_JOB_ID
"$PY" "$P/robokop_hybrid_20261213/train_hybrid.py" \
 --train "$DATA/train.csv" --heldout "$DATA/heldout.csv" \
 --mapping "$RUN/canonical_mapping/canonical_protein_mapping.csv" \
 --fasta "$RUN/uniprot_canonical/human_canonical.fasta" \
 --kg-oof "$RUN/kg_oof" --kg-heldout "$P/runs/robokop_kg_mlp_cpu_13118673/heldout_predictions.csv" \
 --procyon-train "$P/runs/robokop_human_v2/train/inference/predictions.csv" \
 --procyon-heldout "$P/runs/robokop_human_v2/full/inference/predictions.csv" --out "$OUT"
