#!/bin/bash
#SBATCH --job-name=kg-data-audit
#SBATCH --partition=general
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=data-audit-%j.out
#SBATCH --error=data-audit-%j.err
set -euo pipefail
/users/c/l/cleber/procyon/code/ProCyon/.venv/bin/python - <<'PY'
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import train_test_split
from run_mlp import read_pairs
p=Path('/users/c/l/cleber/robokop_focused_protein_pairs/human_v2')
t=read_pairs(p/'train.csv'); h=read_pairs(p/'heldout.csv')
print('rows',len(t),len(h),'pair id overlap',int(t.pair_id.isin(h.pair_id).sum()),flush=True)
strata=t.pair_type.astype(str)+'|'+t.label.astype(str)
g,r=train_test_split(np.arange(len(t)),test_size=.5,random_state=20261213,stratify=strata)
nodes=pd.Index(pd.unique(pd.concat([t.protein_id.iloc[g],t.partner_id.iloc[g]],ignore_index=True)))
h['coverage']=h.protein_id.isin(nodes)&h.partner_id.isin(nodes)
print('graph nodes',len(nodes),flush=True)
print(h.groupby(['pair_type','label','coverage'],observed=True).size().to_string(),flush=True)
PY
