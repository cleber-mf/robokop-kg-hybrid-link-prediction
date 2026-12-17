#!/usr/bin/env python3
"""Select reproducible mapped held-out examples by pair type and label."""
import argparse, hashlib
from pathlib import Path
import pandas as pd

def select(df, size, seed):
    kinds=['protein_drug','protein_disease','protein_protein']
    if size<6: raise ValueError('Need at least six examples, one per type and label')
    if set(df['split'])!={'heldout'} or df.pair_id.duplicated().any(): raise ValueError('Expected unique held-out rows')
    available=df[df.pair_mapping_status=='mapped'].copy()
    available['_sort']=[hashlib.sha256(f'{seed}|{x}'.encode()).hexdigest() for x in available.pair_id]
    available=available.sort_values('_sort')
    chosen=[]
    for kind in kinds:
        for label in ('0','1'):
            subset=available[(available.pair_type==kind)&(available.label==label)]
            if subset.empty: raise ValueError(f'No mapped held-out pair for {kind} label {label}; inspect mapping_coverage.csv')
            chosen.append(subset.index[0])
    rest=[i for i in available.index if i not in set(chosen)]
    chosen+=rest[:max(0,size-len(chosen))]
    return available.loc[chosen].drop(columns=['_sort'])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--size',type=int,default=10); p.add_argument('--seed',type=int,default=20261210)
    a=p.parse_args(); df=pd.read_csv(a.prepared,dtype=str,keep_default_na=False)
    selected=select(df,a.size,a.seed); a.out.parent.mkdir(parents=True,exist_ok=True)
    selected.to_csv(a.out,index=False); print(selected.groupby(['pair_type','label']).size().to_string()); print(f'Selected {len(selected)} rows')
if __name__=='__main__': main()
