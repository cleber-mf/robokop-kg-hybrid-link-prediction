from pathlib import Path
import json
import pandas as pd
root=Path('/users/c/l/cleber/procyon/runs/robokop_hybrid_preparation'); m=pd.read_csv(root/'canonical_mapping/canonical_protein_mapping.csv',dtype=str,keep_default_na=False); lookup=dict(zip(m.protein_id,m.mapping_status))
result={}
for split in ['train','heldout']:
 stats={}
 path=Path('/users/c/l/cleber/robokop_focused_protein_pairs/human_v2')/(split+'.csv')
 for df in pd.read_csv(path,usecols=['pair_type','protein_id','partner_id'],dtype=str,chunksize=100000):
  a=df.protein_id.map(lookup).fillna('unmapped'); b=df.partner_id.map(lookup).fillna('unmapped')
  for kind in df.pair_type.unique():
   mask=df.pair_type.eq(kind); present=a.ne('unmapped') & (b.ne('unmapped') if kind=='protein_protein' else True)
   ambiguous=a.eq('ambiguous') | (b.eq('ambiguous') if kind=='protein_protein' else False)
   z=stats.setdefault(kind,{'pairs':0,'all_sequence_features_available':0,'one_or_more_ambiguous':0,'one_or_more_missing':0})
   z['pairs']+=int(mask.sum()); z['all_sequence_features_available']+=int((mask&present).sum()); z['one_or_more_ambiguous']+=int((mask&ambiguous).sum()); z['one_or_more_missing']+=int((mask&~present).sum())
 result[split]=stats
(root/'canonical_mapping/feature_coverage.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2),flush=True)
