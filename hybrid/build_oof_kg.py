#!/usr/bin/env python3
"""Build group-disjoint train/validation splits and out-of-fold KG MLP predictions."""
import argparse, hashlib, json, random, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'kg'))
from run_mlp_cpu import read_pairs, kge_train, mlp_train, evaluate_mlp, MLP, KINDS, sha
p=argparse.ArgumentParser()
p.add_argument('--data',type=Path,required=True)
p.add_argument('--mapping',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--mode',choices=['plan','fold0','fold1','validation'],required=True)
p.add_argument('--dim',type=int,default=64); p.add_argument('--batch',type=int,default=4096)
p.add_argument('--kge-epochs',type=int,default=15); p.add_argument('--mlp-epochs',type=int,default=30)
p.add_argument('--patience',type=int,default=5); p.add_argument('--seed',type=int,default=20261213)
args=p.parse_args(); args.kge_lr=.001; args.mlp_lr=.001; args.out.mkdir(parents=True,exist_ok=True)
train=read_pairs(args.data)
if args.mode=='plan':
    mp=pd.read_csv(args.mapping,dtype=str,keep_default_na=False)
    if mp.protein_id.duplicated().any(): raise ValueError('Duplicate mapping for protein ID')
    mp=mp.loc[mp.mapping_status.eq('mapped') & mp.uniprot_id.ne('')]
    lookup=dict(zip(mp.protein_id,'uniprot:'+mp.uniprot_id))
    a=train.protein_id.map(lookup).fillna('raw:'+train.protein_id).astype(str)
    b0=train.partner_id.astype(str)
    isppi=train.pair_type.eq('protein_protein').to_numpy()
    mappedb=train.partner_id.map(lookup).fillna('raw:'+train.partner_id).astype(str)
    b=np.where(isppi,mappedb,'raw:'+b0)
    av=a.to_numpy(dtype=str); first=np.where(isppi & (av>b),b,av); second=np.where(isppi & (av>b),av,b)
    group=train.pair_type.astype('string')+'|'+pd.Series(first,dtype='string')+'|'+pd.Series(second,dtype='string')
    conflict=pd.DataFrame({'group':group,'label':train.label}).groupby('group',sort=False).label.nunique()
    if (conflict>1).any(): raise ValueError(f'{int((conflict>1).sum())} canonical pair groups have conflicting labels; inspect before splitting')
    hashv=pd.util.hash_pandas_object(group,index=False).to_numpy(dtype=np.uint64)
    partition=np.where(hashv%5==0,'validation','fit')
    fold=((hashv//5)%2).astype(np.int8)
    inner=((hashv//10)%10).astype(np.int8)
    out=pd.DataFrame({'pair_id':train.pair_id,'partition':partition,'fold':fold,'inner':inner,'group_hash':hashv})
    out.to_csv(args.out/'hybrid_splits.csv',index=False)
    meta={'input_sha256':sha(args.data),'mapping_sha256':sha(args.mapping),'seed':args.seed,
          'grouping':'UniProt IDs for mapped proteins; unordered protein-protein pairs; original partner IDs for other types. Nonprotein aliases are not collapsed.',
          'fit_rows':int((partition=='fit').sum()),'validation_rows':int((partition=='validation').sum()),
          'fold_counts':{str(i):int(((partition=='fit')&(fold==i)).sum()) for i in (0,1)}}
    (args.out/'split_manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta),flush=True); sys.exit()
plan=pd.read_csv(args.out/'hybrid_splits.csv',dtype={'pair_id':'string'})
manifest=json.loads((args.out/'split_manifest.json').read_text())
if manifest['input_sha256']!=sha(args.data) or len(plan)!=len(train) or not plan.pair_id.equals(train.pair_id): raise ValueError('Split plan does not match input')
fitmask=plan.partition.eq('fit').to_numpy(); valmask=plan.partition.eq('validation').to_numpy()
if args.mode=='validation': scoring=valmask; pool=fitmask
else:
    fold=int(args.mode[-1]); scoring=fitmask&(plan.fold.to_numpy()==fold); pool=fitmask&(plan.fold.to_numpy()!=fold)
inner=plan.inner.to_numpy(); graph=np.flatnonzero(pool&(inner<5)); fit=np.flatnonzero(pool&(inner>=5)&(inner<9)); val=np.flatnonzero(pool&(inner==9)); target=np.flatnonzero(scoring)
if not all(len(x) for x in (graph,fit,val,target)): raise ValueError('Empty split')
if set(plan.group_hash.iloc[target]) & set(plan.group_hash.iloc[np.concatenate([graph,fit,val])]): raise AssertionError('Target group leaked')
for labelset in (train.label.iloc[graph],train.label.iloc[fit],train.label.iloc[val]):
    if labelset.nunique()!=2: raise ValueError('A training split lacks both classes')
nodes=pd.Index(pd.unique(pd.concat([train.protein_id.iloc[graph],train.partner_id.iloc[graph]],ignore_index=True)))
node_map=pd.Series(np.arange(len(nodes),dtype=np.int64),index=nodes)
a=train.protein_id.map(node_map).fillna(-1).to_numpy(dtype=np.int64)
b=train.partner_id.map(node_map).fillna(-1).to_numpy(dtype=np.int64)
r=pd.Categorical(train.pair_type,categories=KINDS).codes.astype(np.int64)
arr=[a,b,r,train.label.to_numpy(dtype=np.int64)]
fit_cov=fit[(a[fit]>=0)&(b[fit]>=0)]
if not len(fit_cov): raise ValueError('No covered model-fitting pairs')
folder=args.out/args.mode; folder.mkdir(exist_ok=False)
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(args.mode, 'device',dev,'graph',len(graph),'fit',len(fit_cov),'val',len(val),'target',len(target),flush=True)
emb_np=kge_train('DistMult',arr,graph,len(nodes),args,dev,folder)
score=mlp_train(emb_np,arr,fit_cov,val,args,dev,folder)
emb=torch.as_tensor(np.vstack([emb_np,np.zeros((1,emb_np.shape[1]),dtype=emb_np.dtype)]),device=dev)
net=MLP(emb_np.shape[1]).to(dev); ck=torch.load(folder/'mlp.pt',map_location=dev,weights_only=True); net.load_state_dict(ck['model'])
pred=evaluate_mlp(net,emb,arr,target,dev,args.batch)
status=np.where((a[target]>=0)&(b[target]>=0),'scored','fallback')
pd.DataFrame({'pair_id':train.pair_id.iloc[target].to_numpy(),'kg_score':pred,'kg_status':status,'kg_fold':args.mode}).to_csv(folder/'predictions.csv',index=False)
info={'mode':args.mode,'graph_rows':len(graph),'mlp_train_covered':len(fit_cov),'model_validation_rows':len(val),'target_rows':len(target),'fallback_rows':int((status=='fallback').sum()),'validation_average_precision':score,'selected_mlp_epoch':ck['epoch'],'input_sha256':sha(args.data),'split_sha256':sha(args.out/'hybrid_splits.csv')}
(folder/'manifest.json').write_text(json.dumps(info,indent=2)+'\n'); print('COMPLETE',json.dumps(info),flush=True)
