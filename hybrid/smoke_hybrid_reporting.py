from pathlib import Path
import subprocess,sys
import numpy as np
import pandas as pd
root=Path('/users/c/l/cleber/procyon/robokop_hybrid_20261213'); d=root/'smoke_data_interactive'
train=pd.read_csv(d/'train.csv'); held=train.iloc[:300].copy(); held['pair_id']='held|'+held.pair_id; held.to_csv(d/'heldout.csv',index=False)
mp=pd.read_csv(d/'mapping.csv')
mp['candidate_uniprot_ids']=mp.uniprot_id; mp['candidate_count']=1
mp.loc[0,'mapping_status']='ambiguous'; mp.loc[0,'candidate_uniprot_ids']=mp.loc[0,'uniprot_id']+';'+mp.loc[1,'uniprot_id']; mp.loc[0,'candidate_count']=2; mp.loc[0,'uniprot_id']=''
mp.to_csv(d/'mapping_hybrid.csv',index=False)
alphabet='ACDEFGHIKLMNPQRSTVWY'
with (d/'canonical.fasta').open('w') as f:
 for n,acc in enumerate(mp.uniprot_id): f.write('>sp|'+acc+'|SYNTHETIC\n'+(alphabet[n%20:]+alphabet[:n%20])*4+'\n')
for name,df in [('procyon_train.csv',train),('procyon_heldout.csv',held)]:
 result=df[['pair_id','label']].copy(); result['status']=np.where(np.arange(len(df))%13==0,'inference_error','scored'); result['score_yes_vs_no']=np.where(result.status.eq('scored'),.2+.6*result.label,np.nan); result.to_csv(d/name,index=False)
pd.DataFrame({'pair_id':held.pair_id,'score':.2+.6*held.label,'status':'scored'}).to_csv(d/'kg_heldout.csv',index=False)
cmd=[sys.executable,str(root/'train_hybrid.py'),'--train',str(d/'train.csv'),'--heldout',str(d/'heldout.csv'),'--mapping',str(d/'mapping_hybrid.csv'),'--fasta',str(d/'canonical.fasta'),'--kg-oof',str(d/'result'),'--kg-heldout',str(d/'kg_heldout.csv'),'--procyon-train',str(d/'procyon_train.csv'),'--procyon-heldout',str(d/'procyon_heldout.csv'),'--out',str(d/'hybrid_result_v3'),'--batch','256','--epochs','2','--patience','2']
subprocess.run(cmd,check=True)
pred=pd.read_csv(d/'hybrid_result_v3'/'heldout_predictions.csv')
assert len(pred)==len(held) and pred.pair_id.is_unique and pred.hybrid_score.between(0,1).all()
assert (d/'hybrid_result_v3'/'metrics.csv').exists()
assert (d/'hybrid_result_v3'/'comparison_metrics.csv').exists()
assert pred.protein_sequence_ambiguous.any()
print('HYBRID SMOKE PASSED',len(pred),flush=True)
