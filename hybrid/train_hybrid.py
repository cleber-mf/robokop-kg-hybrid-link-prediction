#!/usr/bin/env python3
"""Fit a leak-controlled sequence and score consensus MLP."""
import argparse,json,sys,hashlib,random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'kg'))
from run_mlp_cpu import read_pairs,metrics,sha,KINDS
p=argparse.ArgumentParser()
for name in ['train','heldout','mapping','fasta','kg-oof','kg-heldout','procyon-train','procyon-heldout','out']:
 p.add_argument('--'+name,type=Path,required=True)
p.add_argument('--batch',type=int,default=4096); p.add_argument('--epochs',type=int,default=30)
p.add_argument('--patience',type=int,default=5); p.add_argument('--seed',type=int,default=20261213)
args=p.parse_args(); args.out.mkdir(parents=True,exist_ok=False)
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
train=read_pairs(args.train); held=read_pairs(args.heldout)
if train.pair_id.isin(held.pair_id).any(): raise ValueError('Train/heldout pair overlap')
mp=pd.read_csv(args.mapping,dtype=str,keep_default_na=False)
if mp.protein_id.duplicated().any(): raise ValueError('Duplicate protein ID mappings')
node_candidates={}; ambiguous_nodes=set()
for row in mp.itertuples(index=False):
 if row.mapping_status=='mapped' and str(row.uniprot_id):
  candidates=[str(row.uniprot_id)]
  if getattr(row,'candidate_count',1) not in (None,'') and int(getattr(row,'candidate_count',1))>1: ambiguous_nodes.add(row.protein_id)
 elif row.mapping_status=='ambiguous':
  candidates=[x for x in str(getattr(row,'candidate_uniprot_ids','')).split(';') if x]
  if len(candidates)>1: ambiguous_nodes.add(row.protein_id)
 else: candidates=[]
 node_candidates[row.protein_id]=candidates
wanted={acc for candidates in node_candidates.values() for acc in candidates}; alphabet='ACDEFGHIKLMNPQRSTVWY'; aa={a:i for i,a in enumerate(alphabet)}
seqs={}; current=None; parts=[]
def save():
 if current is not None:
  if current in seqs: raise ValueError('Duplicate canonical accession '+current)
  seqs[current]=''.join(parts)
with args.fasta.open() as f:
 for line in f:
  if line.startswith('>'):
   save(); fields=line[1:].split()[0].split('|'); current=(fields[1] if len(fields)>1 else fields[0]); parts=[]
   if current not in wanted: current=None
  elif current is not None: parts.append(line.strip().upper())
save()
if not seqs: raise ValueError('No mapped sequences found in the supplied FASTA')
features=np.zeros((len(seqs)+1,422),dtype=np.float32); acc_to_index={}
for index,(acc,s) in enumerate(seqs.items()):
 acc_to_index[acc]=index
 if not s: continue
 valid=np.array([aa.get(x,-1) for x in s],dtype=np.int16); hit=valid[valid>=0]
 if len(hit): features[index,:20]=np.bincount(hit,minlength=20)/len(s)
 if len(valid)>1:
  a,b=valid[:-1],valid[1:]; ok=(a>=0)&(b>=0)
  if ok.any(): features[index,20:420]=np.bincount(a[ok]*20+b[ok],minlength=400)/(len(s)-1)
 features[index,420]=np.log1p(len(s)); features[index,421]=1.-len(hit)/len(s)
features=features[:len(seqs)]; aggregates=[]; cache={}; seq_index={}
for node,candidates in node_candidates.items():
 indices=tuple(sorted({acc_to_index[acc] for acc in candidates if acc in acc_to_index}))
 if not indices: continue
 if len(indices)==1: seq_index[node]=indices[0]
 else:
  if indices not in cache:
   cache[indices]=len(seqs)+len(aggregates); aggregates.append(features[list(indices)].mean(axis=0))
  seq_index[node]=cache[indices]
features=np.vstack([features,np.asarray(aggregates,dtype=np.float32).reshape(-1,422),np.zeros((1,422),dtype=np.float32)])
zero=len(features)-1
pd.DataFrame({'protein_id':list(seq_index),'feature_index':list(seq_index.values()),'ambiguous':[n in ambiguous_nodes for n in seq_index]}).to_csv(args.out/'sequence_node_index.csv',index=False)
np.savez_compressed(args.out/'sequence_features.npz',features=features,accessions=np.array(list(seqs.keys())))

def join_inputs(frame,kg,procyon):
 if kg.pair_id.duplicated().any() or procyon.pair_id.duplicated().any(): raise ValueError('Duplicate prediction IDs')
 cols=['pair_id','status','score_yes_vs_no','label']; pp=procyon[cols].rename(columns={'status':'procyon_status','label':'procyon_label'})
 joined=frame.merge(kg[['pair_id','kg_score','kg_status']],on='pair_id',how='left',validate='one_to_one',indicator='kg_join')
 joined=joined.merge(pp,on='pair_id',how='left',validate='one_to_one',indicator='procyon_join')
 if not joined.kg_join.eq('both').all() or not joined.procyon_join.eq('both').all(): raise ValueError('Missing score rows; complete inference before training')
 if not np.array_equal(joined.label.to_numpy(),pd.to_numeric(joined.procyon_label,errors='raise').to_numpy()): raise ValueError('ProCyon labels differ from input')
 k=pd.to_numeric(joined.kg_score,errors='coerce').to_numpy(dtype=np.float32)
 if not np.isfinite(k).all() or ((k<0)|(k>1)).any(): raise ValueError('Invalid KG scores')
 prob=pd.to_numeric(joined.score_yes_vs_no,errors='coerce').to_numpy(dtype=np.float32)
 available=joined.procyon_status.eq('scored').to_numpy() & np.isfinite(prob) & (prob>=0) & (prob<=1)
 if (joined.procyon_status.eq('scored').to_numpy() & ~available).any(): raise ValueError('Invalid scored ProCyon probability')
 filled=np.where(available,prob,.5)
 sa=joined.protein_id.map(seq_index).fillna(zero).to_numpy(dtype=np.int64)
 sb=joined.partner_id.map(seq_index).fillna(zero).to_numpy(dtype=np.int64)
 kind=pd.Categorical(joined.pair_type,categories=KINDS).codes.astype(np.int64)
 sb=np.where(kind==2,sb,zero)
 amb_a=joined.protein_id.isin(ambiguous_nodes).to_numpy(dtype=np.float32); amb_b=(joined.partner_id.isin(ambiguous_nodes).to_numpy() & (kind==2)).astype(np.float32)
 return joined,[sa,sb,amb_a,amb_b,kind,k,filled.astype(np.float32),available.astype(np.float32),joined.kg_status.eq('scored').to_numpy(dtype=np.float32),joined.label.to_numpy(dtype=np.float32)]

splits=pd.read_csv(args.kg_oof/'hybrid_splits.csv',dtype={'pair_id':'string'})
if len(splits)!=len(train) or not splits.pair_id.equals(train.pair_id): raise ValueError('Hybrid split does not match training data')
split_sha=sha(args.kg_oof/'hybrid_splits.csv'); train_sha=sha(args.train); split_meta=json.loads((args.kg_oof/'split_manifest.json').read_text())
if split_meta['input_sha256']!=train_sha: raise ValueError('Split input hash mismatch')
for mode in ['fold0','fold1','validation']:
 provenance=json.loads((args.kg_oof/mode/'manifest.json').read_text())
 if provenance['input_sha256']!=train_sha or provenance['split_sha256']!=split_sha or provenance['mode']!=mode: raise ValueError('KG fold provenance mismatch: '+mode)
kg_train=pd.concat([pd.read_csv(args.kg_oof/m/'predictions.csv',dtype={'pair_id':'string'}) for m in ['fold0','fold1','validation']],ignore_index=True)
expect=splits[['pair_id','partition','fold']].merge(kg_train[['pair_id','kg_fold']],on='pair_id',how='left',validate='one_to_one')
if expect.kg_fold.isna().any() or not (np.where(expect.partition.eq('validation'),'validation','fold'+expect.fold.astype(str))==expect.kg_fold).all(): raise ValueError('Out-of-fold provenance mismatch')
kg_h=pd.read_csv(args.kg_heldout,dtype={'pair_id':'string'}).rename(columns={'score':'kg_score','status':'kg_status'})
proc_t=pd.read_csv(args.procyon_train,usecols=['pair_id','status','score_yes_vs_no','label'],dtype={'pair_id':'string'})
proc_h=pd.read_csv(args.procyon_heldout,usecols=['pair_id','status','score_yes_vs_no','label'],dtype={'pair_id':'string'})
tr,ta=join_inputs(train,kg_train,proc_t); te,ha=join_inputs(held,kg_h,proc_h)
fit=np.flatnonzero(splits.partition.eq('fit').to_numpy()); val=np.flatnonzero(splits.partition.eq('validation').to_numpy()); test=np.arange(len(held))
if not len(fit) or not len(val): raise ValueError('Empty fit or validation set')
class Consensus(nn.Module):
 def __init__(self):
  super().__init__(); self.net=nn.Sequential(nn.Linear(2*422+2+2+2+2+len(KINDS),256),nn.ReLU(),nn.Dropout(.2),nn.Linear(256,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,1))
 def forward(self,a,b,amb_a,amb_b,r,kg,pro,pro_ok,kg_ok):
  ppi=r.eq(2).unsqueeze(-1); av=seqtensor[a]; bv=seqtensor[b]
  x=torch.where(ppi,av+bv,av); y=torch.where(ppi,(av-bv).abs(),bv)
  ka=(a!=zero).float(); kb=(b!=zero).float(); k1=torch.where(ppi.squeeze(-1),torch.maximum(ka,kb),ka); k2=torch.where(ppi.squeeze(-1),torch.minimum(ka,kb),kb)
  am1=torch.where(ppi.squeeze(-1),torch.maximum(amb_a,amb_b),amb_a); am2=torch.where(ppi.squeeze(-1),torch.minimum(amb_a,amb_b),amb_b)
  return self.net(torch.cat((x,y,k1[:,None],k2[:,None],am1[:,None],am2[:,None],kg[:,None],pro[:,None],pro_ok[:,None],kg_ok[:,None],nn.functional.one_hot(r,len(KINDS))),1)).squeeze(-1)
def loader(arr,indices,shuffle=False): return DataLoader(TensorDataset(*[torch.as_tensor(x[indices]) for x in arr]),batch_size=args.batch,shuffle=shuffle,num_workers=0)
dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); seqtensor=torch.tensor(features,device=dev); net=Consensus().to(dev); opt=torch.optim.Adam(net.parameters(),lr=.001); lossfn=nn.BCEWithLogitsLoss()
def evaluate(arr,indices):
 net.eval(); out=[]
 with torch.no_grad():
  for batch in loader(arr,indices):
   x=[t.to(dev) for t in batch]; out.append(torch.sigmoid(net(*x[:-1])).cpu().numpy())
 return np.concatenate(out)
best=-1; stale=0; history=[]
for epoch in range(args.epochs):
 net.train(); losses=[]
 for batch in loader(ta,fit,True):
  x=[t.to(dev) for t in batch]; opt.zero_grad(); loss=lossfn(net(*x[:-1]),x[-1]); loss.backward(); opt.step(); losses.append(loss.item())
 probs=evaluate(ta,val); stat=metrics(ta[-1][val],probs); ap=stat['average_precision']; history.append({'epoch':epoch+1,'loss':float(np.mean(losses)),**stat})
 print('epoch',epoch+1,'validation AP',ap,flush=True)
 if ap is not None and ap>best+1e-5:
  best=ap; stale=0; torch.save({'model':net.state_dict(),'epoch':epoch+1,'features':'canonical amino-acid and dipeptide frequencies','seed':args.seed},args.out/'hybrid_mlp.pt')
 else:
  stale+=1
  if stale>=args.patience: break
pd.DataFrame(history).to_csv(args.out/'training_history.csv',index=False)
if best<0: raise ValueError('Validation lacks both classes')
ck=torch.load(args.out/'hybrid_mlp.pt',map_location=dev,weights_only=True); net.load_state_dict(ck['model'])
rows=[]; comparison=[]
for name,frame,arr,idx in [('train_fit',tr,ta,fit),('validation',tr,ta,val),('heldout',te,ha,test)]:
 prob=evaluate(arr,idx); result=frame.iloc[idx][['pair_id','pair_type','protein_id','partner_id','label','kg_score','kg_status','procyon_status','score_yes_vs_no']].copy()
 result['protein_sequence_available']=arr[0][idx]!=zero; result['partner_sequence_available']=np.where(arr[4][idx]==2,arr[1][idx]!=zero,False)
 result['protein_sequence_ambiguous']=arr[2][idx].astype(bool); result['partner_sequence_ambiguous']=arr[3][idx].astype(bool)
 seq_ok=(arr[0][idx]!=zero) & ((arr[4][idx]!=2) | (arr[1][idx]!=zero))
 all_ok=seq_ok & arr[7][idx].astype(bool) & arr[8][idx].astype(bool)
 result['all_required_sequence_features_available']=seq_ok; result['all_modalities_available']=all_ok
 result['hybrid_score']=prob; result['hybrid_prediction']=(prob>=.5).astype(np.int8)
 result.to_csv(args.out/(name+'_predictions.csv'),index=False)
 for kind in ['overall']+KINDS:
  select=np.ones(len(idx),dtype=bool) if kind=='overall' else result.pair_type.eq(kind).to_numpy()
  if select.any(): rows.append({'split':name,'pair_type':kind,**metrics(arr[-1][idx][select],prob[select])})
  if name=='heldout':
   for group,gmask in [('all_modalities',all_ok),('partial_modalities',~all_ok)]:
    both=select & gmask
    if both.any(): rows.append({'split':name,'pair_type':kind+'_'+group,**metrics(arr[-1][idx][both],prob[both])})
   for subset,base in [('procyon_scored',arr[7][idx].astype(bool)),('all_modalities',all_ok)]:
    both=select & base
    if both.any():
     for method,values in [('hybrid',prob),('kg_mlp',arr[5][idx]),('procyon',arr[6][idx])]:
      comparison.append({'split':name,'subset':subset,'pair_type':kind,'method':method,**metrics(arr[-1][idx][both],values[both])})
pd.DataFrame(rows).to_csv(args.out/'metrics.csv',index=False)
pd.DataFrame(comparison).to_csv(args.out/'comparison_metrics.csv',index=False)
meta={'seed':args.seed,'winner_validation_average_precision':best,'selected_epoch':ck['epoch'],'training_sha256':sha(args.train),'heldout_sha256':sha(args.heldout),'canonical_fasta_sha256':sha(args.fasta),'sequence_mapping_sha256':sha(args.mapping),'procyon_training_sha256':sha(args.procyon_train),'procyon_heldout_sha256':sha(args.procyon_heldout),'kg_split_sha256':sha(args.kg_oof/'hybrid_splits.csv'),'kg_heldout_sha256':sha(args.kg_heldout),'mapped_protein_nodes_with_sequence':len(seq_index),'canonical_accessions_used':len(seqs),'ambiguous_protein_nodes':len(ambiguous_nodes),'aggregate_feature_rows':len(aggregates),'sequence_features':'20 amino-acid frequencies, 400 adjacent dipeptide frequencies, log length and unknown-residue fraction; unordered symmetric representation for protein-protein; ambiguous unmapped nodes use mean features of candidate canonical sequences','notes':['Missing score and sequence modalities use explicit flags and zero or neutral placeholders.','Pair groups use mapped protein accessions; nonprotein aliases may remain.','ProCyon pretraining overlap is unknown.','Sampling-defined negatives are unobserved links, not verified negatives.']}
(args.out/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n'); print('COMPLETE',json.dumps({'output':str(args.out),'best_validation_ap':best}),flush=True)
