from pathlib import Path
import subprocess,os,sys
import pandas as pd
root=Path('/users/c/l/cleber/procyon/robokop_hybrid_20261213'); d=root/'smoke_data_interactive'; d.mkdir(exist_ok=True)
rows=[]
for kind in ['protein_disease','protein_drug','protein_protein']:
 for i in range(1500):
  a='P'+str(i%50); b='Q'+str((i//50)%30)
  rows.append({'pair_id':kind+'|'+a+'|'+b,'pair_type':kind,'protein_id':a,'partner_id':b,'label':(i%50+i//50)%2})
pd.DataFrame(rows).to_csv(d/'train.csv',index=False)
mp=[{'protein_id':x,'mapping_status':'mapped','uniprot_id':'U'+x} for x in ['P'+str(i) for i in range(50)]+['Q'+str(i) for i in range(30)]]
pd.DataFrame(mp).to_csv(d/'mapping.csv',index=False)
out=d/'result'; script=root/'build_oof_kg.py'
for mode in ['plan','fold0','fold1','validation']:
 cmd=[sys.executable,str(script),'--data',str(d/'train.csv'),'--mapping',str(d/'mapping.csv'),'--out',str(out),'--mode',mode,'--dim','8','--batch','256','--kge-epochs','1','--mlp-epochs','2','--patience','2']
 subprocess.run(cmd,check=True)
split=pd.read_csv(out/'hybrid_splits.csv'); frames=[pd.read_csv(out/m/'predictions.csv') for m in ['fold0','fold1','validation']]; predictions=pd.concat(frames)
assert len(predictions)==len(split)==4500 and predictions.pair_id.is_unique and predictions.kg_score.notna().all()
for mode in ('fold0','fold1'):
 ids=set(predictions.loc[predictions.kg_fold.eq(mode),'pair_id']); expected=set(split.loc[split.partition.eq('fit') & split.fold.eq(int(mode[-1])),'pair_id']); assert ids==expected
ids=set(predictions.loc[predictions.kg_fold.eq('validation'),'pair_id']); assert ids==set(split.loc[split.partition.eq('validation'),'pair_id'])
print('SMOKE PASSED',len(predictions),flush=True)
