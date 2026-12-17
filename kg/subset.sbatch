#!/bin/bash
#SBATCH --job-name=kg-procyon-subset
#SBATCH --partition=general
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=subset-%j.out
#SBATCH --error=subset-%j.err
set -euo pipefail
/users/c/l/cleber/procyon/code/ProCyon/.venv/bin/python compare_procyon_mapped.py
