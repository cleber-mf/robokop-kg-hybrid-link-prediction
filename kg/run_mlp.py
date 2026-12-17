#!/usr/bin/env python3
"""Train leakage-controlled transductive KG + MLP baselines on Longleaf."""
import argparse, csv, hashlib, json, os, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
    f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

KINDS = ['protein_disease', 'protein_drug', 'protein_protein']

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()

def read_pairs(path):
    cols = ['pair_id','pair_type','protein_id','partner_id','label']
    df = pd.read_csv(path, usecols=cols, dtype={'pair_id':'string','pair_type':'string',
        'protein_id':'string','partner_id':'string','label':'int8'})
    if df[cols].isna().any().any() or not df.label.isin([0,1]).all():
        raise ValueError(f'Invalid missing data or labels in {path}')
    if not df.pair_type.isin(KINDS).all(): raise ValueError('Unknown pair type')
    if df.pair_id.duplicated().any(): raise ValueError(f'Duplicate pair_id in {path}')
    return df

def metrics(y, p):
    y = np.asarray(y, dtype=int); p = np.asarray(p, dtype=float); pred = p >= .5
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    out = dict(n=int(len(y)), n_positive=int(y.sum()), n_negative=int((1-y).sum()),
        prevalence=float(y.mean()), threshold=.5, tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
        accuracy=float(accuracy_score(y,pred)), precision=float(precision_score(y,pred,zero_division=0)),
        recall=float(recall_score(y,pred,zero_division=0)), specificity=float(tn/(tn+fp)) if tn+fp else None,
        f1=float(f1_score(y,pred,zero_division=0)), mcc=float(matthews_corrcoef(y,pred)))
    out['auroc'] = float(roc_auc_score(y,p)) if len(np.unique(y)) == 2 else None
    out['average_precision'] = float(average_precision_score(y,p)) if len(np.unique(y)) == 2 else None
    return out

class KGE(nn.Module):
    def __init__(self, method, n, d):
        super().__init__(); self.method = method
        self.entity = nn.Embedding(n, 2*d if method == 'RotatE' else d)
        self.relation = nn.Embedding(len(KINDS), d)
        nn.init.xavier_uniform_(self.entity.weight); nn.init.uniform_(self.relation.weight,-.1,.1)
        self.bias = nn.Parameter(torch.zeros(len(KINDS)))
    def forward(self, a, b, r):
        h, t, rel = self.entity(a), self.entity(b), self.relation(r)
        if self.method == 'DistMult': score = (h*rel*t).sum(-1)
        elif self.method == 'TransE': score = -torch.linalg.vector_norm(h+rel-t, ord=1, dim=-1)
        else:
            hr, hi = h.chunk(2,-1); tr, ti = t.chunk(2,-1)
            c, s = torch.cos(rel), torch.sin(rel)
            score = -torch.sqrt((hr*c-hi*s-tr)**2+(hr*s+hi*c-ti)**2+1e-9).sum(-1)
        return score + self.bias[r]

class MLP(nn.Module):
    def __init__(self, d):
        super().__init__(); self.net = nn.Sequential(nn.Linear(4*d+len(KINDS)+2,256),nn.ReLU(),
            nn.Dropout(.2),nn.Linear(256,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,1))
    def forward(self, a, b, r, known_a, known_b):
        # PPI order-invariant; concatenate only symmetric features for that relation.
        ppi = (r == 2).unsqueeze(-1)
        h = torch.where(ppi, a+b, a); t = torch.where(ppi, (a-b).abs(), b)
        ka = torch.where(ppi.squeeze(-1), torch.maximum(known_a,known_b), known_a)
        kb = torch.where(ppi.squeeze(-1), torch.minimum(known_a,known_b), known_b)
        return self.net(torch.cat((h,t,(a-b).abs(),a*b,nn.functional.one_hot(r,3),ka[:,None],kb[:,None]),dim=1)).squeeze(-1)

def loader(arr, indices, batch, shuffle):
    ds=TensorDataset(*[torch.as_tensor(x[indices]) for x in arr])
    return DataLoader(ds,batch_size=batch,shuffle=shuffle,num_workers=0)

def kge_train(method, arr, idx, n, args, dev, folder):
    model=KGE(method,n,args.dim).to(dev); opt=torch.optim.Adam(model.parameters(),lr=args.kge_lr)
    criterion=nn.BCEWithLogitsLoss(); history=[]
    for epoch in range(args.kge_epochs):
        model.train(); losses=[]
        for a,b,r,y in loader(arr,idx,args.batch,True):
            a,b,r,y = a.to(dev),b.to(dev),r.to(dev),y.to(dev).float()
            opt.zero_grad(); loss=criterion(model(a,b,r),y); loss.backward(); opt.step(); losses.append(loss.item())
        history.append({'epoch':epoch+1,'binary_loss':float(np.mean(losses))})
        print(method,'KGE epoch',epoch+1,'loss',history[-1]['binary_loss'],flush=True)
    torch.save({'method':method,'model':model.state_dict(),'dim':args.dim,'n_entities':n},folder/'kge.pt')
    pd.DataFrame(history).to_csv(folder/'kge_history.csv',index=False)
    return model.entity.weight.detach().cpu().numpy()

def evaluate_mlp(model, emb, arr, idx, dev, batch):
    model.eval(); result=[]
    with torch.no_grad():
        for a,b,r,y in loader(arr,idx,batch,False):
            a,b,r=a.to(dev),b.to(dev),r.to(dev)
            ka=(a>=0).float(); kb=(b>=0).float()
            va=emb[torch.where(a>=0,a,emb.shape[0]-1)]; vb=emb[torch.where(b>=0,b,emb.shape[0]-1)]
            result.append(torch.sigmoid(model(va,vb,r,ka,kb)).cpu().numpy())
    return np.concatenate(result) if result else np.array([])

def mlp_train(emb_np,arr,fit,val,args,dev,folder):
    emb=torch.as_tensor(np.vstack([emb_np,np.zeros((1,emb_np.shape[1]),dtype=emb_np.dtype)]),device=dev); model=MLP(emb.shape[1]).to(dev)
    opt=torch.optim.Adam(model.parameters(),lr=args.mlp_lr)
    yy=arr[3][fit]; weight=float((yy==0).sum()/max((yy==1).sum(),1))
    lossfn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight,device=dev))
    best=-1.; stale=0; history=[]
    for epoch in range(args.mlp_epochs):
        model.train(); losses=[]
        for a,b,r,y in loader(arr,fit,args.batch,True):
            a,b,r,y=a.to(dev),b.to(dev),r.to(dev),y.to(dev).float()
            ka=(torch.rand(len(a),device=dev)>=.10).float(); kb=(torch.rand(len(b),device=dev)>=.10).float()
            va=emb[a]*ka[:,None]; vb=emb[b]*kb[:,None]
            opt.zero_grad(); loss=lossfn(model(va,vb,r,ka,kb),y); loss.backward(); opt.step(); losses.append(loss.item())
        p=evaluate_mlp(model,emb,arr,val,dev,args.batch); m=metrics(arr[3][val],p)
        score=m['average_precision']; history.append({'epoch':epoch+1,'loss':float(np.mean(losses)),**m})
        print('MLP epoch',epoch+1,'validation AP',score,flush=True)
        if score is not None and score>best+1e-5:
            best=score; stale=0; torch.save({'model':model.state_dict(),'embedding_dim':emb.shape[1],'epoch':epoch+1},folder/'mlp.pt')
        else:
            stale+=1
            if stale>=args.patience: break
    pd.DataFrame(history).to_csv(folder/'mlp_history.csv',index=False)
    if best<0: raise ValueError('Validation requires both classes.')
    return best

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,required=True); ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--dim',type=int,default=64); ap.add_argument('--batch',type=int,default=4096)
    ap.add_argument('--kge-epochs',type=int,default=15); ap.add_argument('--mlp-epochs',type=int,default=30)
    ap.add_argument('--patience',type=int,default=5); ap.add_argument('--kge-lr',type=float,default=.001)
    ap.add_argument('--mlp-lr',type=float,default=.001); ap.add_argument('--seed',type=int,default=20261213)
    args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=False)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print('device:',dev,flush=True)
    if dev.type!='cuda': raise RuntimeError('Expected a GPU allocation for the full run')
    start=time.time(); train=read_pairs(args.data/'train.csv'); held=read_pairs(args.data/'heldout.csv')
    if train.pair_id.isin(held.pair_id).any(): raise ValueError('Train/heldout overlap')
    # Keep every kind/label represented in the graph-fitting, MLP-fitting and validation partitions.
    ids=np.arange(len(train)); strata=train.pair_type.astype(str)+'|'+train.label.astype(str)
    graph,rest=train_test_split(ids,test_size=.5,random_state=args.seed,stratify=strata)
    fit,val=train_test_split(rest,test_size=.2,random_state=args.seed,stratify=strata.iloc[rest])
    # Entity vocabulary is learned exclusively from graph-fitting pairs, never held-out rows.
    graph_nodes=pd.Index(pd.unique(pd.concat([train.protein_id.iloc[graph],train.partner_id.iloc[graph]],ignore_index=True)))
    def encode(df):
        a=graph_nodes.get_indexer(df.protein_id).astype(np.int64); b=graph_nodes.get_indexer(df.partner_id).astype(np.int64)
        r=pd.Categorical(df.pair_type,categories=KINDS).codes.astype(np.int64)
        return [a,b,r,df.label.to_numpy(dtype=np.int64)]
    arr=encode(train); harr=encode(held)
    def covered(a,idx): return idx[(a[0][idx]>=0)&(a[1][idx]>=0)]
    fit_cov=covered(arr,fit); val_cov=covered(arr,val); held_cov=covered(harr,np.arange(len(held)))
    if not len(fit_cov) or not len(val_cov) or not len(held_cov): raise ValueError('No usable covered pairs')
    pd.DataFrame({'entity_id':graph_nodes}).to_csv(args.out/'entity_mapping.csv',index_label='entity_index')
    pd.DataFrame({'pair_id':train.pair_id,'partition':np.where(np.isin(ids,graph),'embedding',np.where(np.isin(ids,fit),'mlp_train','validation'))}).to_csv(args.out/'training_partitions.csv',index=False)
    coverage={}
    for name,df,indices,selected in [('mlp_train',train,fit,fit_cov),('validation',train,val,val_cov),('heldout',held,np.arange(len(held)),held_cov)]:
        used=np.zeros(len(df),dtype=bool); used[selected]=True
        frame=df.iloc[indices].copy(); frame['covered']=used[indices]
        coverage[name]={'total':len(indices),'covered':len(selected),'by_type_label':frame.groupby(['pair_type','label','covered'],observed=True).size().to_dict().__str__()}
    print('coverage',coverage,flush=True)
    scores={}; embeddings={}
    for method in ['TransE','DistMult','RotatE']:
        folder=args.out/method; folder.mkdir(); t=time.time()
        emb=kge_train(method,arr,graph,len(graph_nodes),args,dev,folder); embeddings[method]=emb
        scores[method]=mlp_train(emb,arr,fit_cov,val,args,dev,folder)
        print(method,'seconds',time.time()-t,flush=True)
    winner=max(scores,key=scores.get); folder=args.out/winner; emb_np=embeddings[winner]
    np.save(args.out/'entity_embeddings.npy',emb_np)
    torch_emb=torch.as_tensor(np.vstack([emb_np,np.zeros((1,emb_np.shape[1]),dtype=emb_np.dtype)]),device=dev); net=MLP(emb_np.shape[1]).to(dev)
    ck=torch.load(folder/'mlp.pt',map_location=dev,weights_only=True); net.load_state_dict(ck['model'])
    held_all=np.arange(len(held)); held_p=evaluate_mlp(net,torch_emb,harr,held_all,dev,args.batch)
    pred=held[['pair_id','pair_type','protein_id','partner_id','label']].copy()
    pred['status']=np.where((harr[0]<0)&(harr[1]<0),'both_endpoints_unseen',np.where(harr[0]<0,'protein_unseen',np.where(harr[1]<0,'partner_unseen','scored')))
    pred['score']=held_p
    pred['prediction']=(held_p>=.5).astype(np.int8)
    pred.to_csv(args.out/'heldout_predictions.csv',index=False)
    # Efficient held-out feature reconstruction: endpoint index per pair plus a compact lookup table.
    np.savez_compressed(args.out/'heldout_embedding_indices.npz',protein_index=harr[0],partner_index=harr[1],relation_index=harr[2])
    reports=[]
    for part, data, ii in [('mlp_train',arr,fit_cov),('validation',arr,val),('heldout',harr,held_all)]:
        pp=held_p if part=='heldout' else evaluate_mlp(net,torch_emb,data,ii,dev,args.batch)
        for k in ['overall']+KINDS:
            mask=np.ones(len(ii),dtype=bool) if k=='overall' else data[2][ii]==KINDS.index(k)
            if mask.any(): reports.append({'split':part,'pair_type':k,**metrics(data[3][ii][mask],pp[mask])})
    is_covered=(harr[0]>=0)&(harr[1]>=0)
    for kind in ['overall']+KINDS:
        kindmask=np.ones(len(held),dtype=bool) if kind=='overall' else harr[2]==KINDS.index(kind)
        for group, mask in [('graph_covered',is_covered),('fallback',~is_covered)]:
            select=kindmask & mask
            if select.any(): reports.append({'split':'heldout','pair_type':kind+'_'+group,**metrics(harr[3][select],held_p[select])})
    pd.DataFrame(reports).to_csv(args.out/'metrics.csv',index=False)
    manifest={'seed':args.seed,'train_sha256':sha(args.data/'train.csv'),'heldout_sha256':sha(args.data/'heldout.csv'),
        'methods':scores,'winner_by_validation_average_precision':winner,'coverage':coverage,'device':str(dev),
        'embedding_dim':args.dim,'embedding_epochs':args.kge_epochs,'selected_mlp_epoch':ck['epoch'],
        'seconds':time.time()-start,'torch':torch.__version__,
        'notes':['Embedding model sees only embedding-partition labels; MLP trains on disjoint pairs.',
          'Unseen endpoints use a zero vector plus a missingness flag. This fallback is not an entity-specific KG embedding; -1 index indicates missing.',
          'Zeros are sampled unobserved links, not verified negatives.',
          'These are pair-disjoint transductive metrics; repeated entities may occur across splits.',
          'Selection and early stopping use validation; held-out labels are used only for final metrics. MLP training randomly masks endpoints to learn fallback behavior.',
          'No external full KG used; relations represent three binary pair types.']}
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('COMPLETE',json.dumps({'winner':winner,'validation_average_precision':scores,'output':str(args.out)}),flush=True)

if __name__=='__main__': main()
