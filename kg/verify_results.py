from pathlib import Path
import json
import numpy as np
import pandas as pd
p=Path('/users/c/l/cleber/procyon/runs/robokop_kg_mlp_cpu_13118673')
data=Path('/users/c/l/cleber/robokop_focused_protein_pairs/human_v2/heldout.csv')
src=pd.read_csv(data, usecols=['pair_id','label'], dtype={'pair_id':str})
pred=pd.read_csv(p/'heldout_predictions.csv', dtype={'pair_id':str})
mapped=pd.read_csv(p/'heldout_predictions_with_procyon_mapping.csv', usecols=['pair_id'], dtype={'pair_id':str})
idx=np.load(p/'heldout_embedding_indices.npz')
emb=np.load(p/'entity_embeddings.npy', mmap_mode='r')
entity=pd.read_csv(p/'entity_mapping.csv')
manifest=json.loads((p/'manifest.json').read_text())
assert len(src)==len(pred)==len(mapped)==len(idx['protein_index'])==len(idx['partner_index'])
assert src.pair_id.equals(pred.pair_id) and pred.pair_id.equals(mapped.pair_id)
assert src.label.equals(pred.label) and pred.pair_id.is_unique
assert np.isfinite(pred.score).all() and pred.score.between(0,1).all()
assert len(entity)==len(emb)
assert np.all((idx['protein_index']>=-1)&(idx['protein_index']<len(emb)))
assert np.all((idx['partner_index']>=-1)&(idx['partner_index']<len(emb)))
covered=(idx['protein_index']>=0)&(idx['partner_index']>=0)
assert np.array_equal(covered,pred.status.eq('scored').to_numpy())
assert manifest['winner_by_validation_average_precision']==max(manifest['methods'],key=manifest['methods'].get)
assert (p/'metrics.csv').exists() and (p/'metrics_procyon_mapped.csv').exists()
r={'rows':len(pred),'finite_scores':int(np.isfinite(pred.score).sum()),'covered':int(covered.sum()),'fallback':int((~covered).sum()),'entities':len(emb),'embedding_dimension':emb.shape[1],'winner':manifest['winner_by_validation_average_precision'],'checks':'passed'}
(p/'verification.json').write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(r),flush=True)
