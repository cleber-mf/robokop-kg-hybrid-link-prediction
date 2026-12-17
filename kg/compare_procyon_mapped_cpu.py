import json
from pathlib import Path
import pandas as pd
from run_mlp import metrics, KINDS
run=Path('/users/c/l/cleber/procyon/runs/robokop_kg_mlp_cpu_13118673')
prep=Path('/users/c/l/cleber/procyon/runs/robokop_human_v2/prepare')
manifest=json.loads((run/'manifest.json').read_text())
provenance=json.loads((prep/'preparation.json').read_text())
if manifest['heldout_sha256']!=provenance['inputs_sha256']['heldout']: raise ValueError('ProCyon and KG heldout inputs differ')
pred=pd.read_csv(run/'heldout_predictions.csv',dtype={'pair_id':str})
mapping=pd.read_csv(prep/'heldout_prepared.csv',usecols=['pair_id','pair_mapping_status'],dtype=str)
if mapping.pair_id.duplicated().any() or pred.pair_id.duplicated().any(): raise ValueError('duplicate IDs')
j=pred.merge(mapping,on='pair_id',how='left',validate='one_to_one',indicator=True)
if (j['_merge']!='both').any() or len(j)!=len(mapping): raise ValueError('mapping pairs differ')
j['procyon_mapping_status']=j.pop('pair_mapping_status'); j=j.drop(columns='_merge')
j.to_csv(run/'heldout_predictions_with_procyon_mapping.csv',index=False)
rows=[]
for kind in ['overall']+KINDS:
    sub=j[j.procyon_mapping_status.eq('mapped')]
    if kind!='overall': sub=sub[sub.pair_type.eq(kind)]
    if len(sub): rows.append({'subset':'procyon_mapped','pair_type':kind,**metrics(sub.label,sub.score)})
pd.DataFrame(rows).to_csv(run/'metrics_procyon_mapped.csv',index=False)
print('COMPLETE mapped',sum(j.procyon_mapping_status.eq('mapped')),'of',len(j),'This is eligibility, not actual successful ProCyon predictions.',flush=True)
