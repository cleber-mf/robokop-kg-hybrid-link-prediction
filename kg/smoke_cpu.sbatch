#!/bin/bash
#SBATCH --job-name=kg-mlp-smoke
#SBATCH --partition=general
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=cpu-smoke-%j.out
#SBATCH --error=cpu-smoke-%j.err
set -euo pipefail
module load cuda/12.2
PY=/users/c/l/cleber/procyon/code/ProCyon/.venv/bin/python
D=smoke_data_${SLURM_JOB_ID}
mkdir -p "$D"
"$PY" - "$D" <<'PYCODE'
import csv,sys
from pathlib import Path
d=Path(sys.argv[1]); types=['protein_disease','protein_drug','protein_protein']
for split, start, stop in [('train',0,600),('heldout',600,720)]:
    with (d/(split+'.csv')).open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['pair_id','pair_type','protein_id','partner_id','label'])
        for kind in types:
            for i in range(start,stop):
                w.writerow([kind+str(i),kind,'P'+str(i%12),('NEW' if split=='heldout' and i%5==0 else 'Q'+str((i//12)%50)),i%2])
PYCODE
"$PY" smoke_cpu.py --data "$D" --out smoke_result_${SLURM_JOB_ID} --dim 8 --batch 128 --kge-epochs 1 --mlp-epochs 2 --patience 2
