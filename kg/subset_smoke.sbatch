#!/bin/bash
#SBATCH --job-name=subset-smoke
#SBATCH --partition=general
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=subset-smoke-%j.out
#SBATCH --error=subset-smoke-%j.err
set -euo pipefail
PY=/users/c/l/cleber/procyon/code/ProCyon/.venv/bin/python
$PY - <<'PYCODE'
import json,pandas as pd
from pathlib import Path
r=Path('smoke_result_13117945').resolve(); p=Path('smoke_mapping').resolve(); p.mkdir(exist_ok=True)
d=pd.read_csv(r/'heldout_predictions.csv'); d[['pair_id']].assign(pair_mapping_status='mapped').to_csv(p/'heldout_prepared.csv',index=False)
h=json.loads((r/'manifest.json').read_text())['heldout_sha256']; (p/'preparation.json').write_text(json.dumps({'inputs_sha256':{'heldout':h}}))
s=Path('compare_procyon_mapped.py').read_text().replace('/users/c/l/cleber/procyon/runs/robokop_kg_mlp_13117984',str(r)).replace('/users/c/l/cleber/procyon/runs/robokop_human_v2/prepare',str(p))
exec(compile(s,'compare_smoke','exec'))
PYCODE
