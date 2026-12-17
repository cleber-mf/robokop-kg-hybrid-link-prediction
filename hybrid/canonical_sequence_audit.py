from pathlib import Path
import collections, hashlib, json
import numpy as np
import pandas as pd
root=Path('/users/c/l/cleber/procyon')
prep=root/'runs/robokop_human_v2/prepare'
fasta=root/'runs/robokop_hybrid_preparation/uniprot_canonical/human_canonical.fasta'
out=root/'runs/robokop_hybrid_preparation/canonical_sequence_audit'
out.mkdir(parents=True,exist_ok=True)
seqs={}; duplicate=[]; current=None
for line in fasta.open():
    line=line.strip()
    if line.startswith('>'):
        fields=line[1:].split()[0].split('|'); current=fields[1] if len(fields)>1 else fields[0]
        if current in seqs: duplicate.append(current)
        seqs.setdefault(current,[])
    elif current is not None: seqs[current].append(line)
if duplicate: raise ValueError('Duplicate FASTA accessions')
seqs={k:''.join(v) for k,v in seqs.items()}
mp=pd.read_csv(prep/'protein_mapping.csv', dtype=str,keep_default_na=False)
if mp.protein_id.duplicated().any(): raise ValueError('duplicate protein mappings')
mp['sequence_available']=mp.apply(lambda x: x.mapping_status=='mapped' and bool(seqs.get(x.uniprot_id)),axis=1)
mp['sequence_length']=mp.uniprot_id.map(lambda x:len(seqs.get(x,'')))
mp['sequence_sha256']=mp.uniprot_id.map(lambda x: hashlib.sha256(seqs[x].encode()).hexdigest() if x in seqs else '')
mp.to_csv(out/'sequence_mapping_audit.csv',index=False)
lookup=mp.set_index('protein_id').sequence_available.to_dict()
stats={}
for split in ['train','heldout']:
    counter=collections.Counter()
    path=Path('/users/c/l/cleber/robokop_focused_protein_pairs/human_v2')/(split+'.csv')
    for frame in pd.read_csv(path,usecols=['pair_type','protein_id','partner_id','label'],dtype={'protein_id':str,'partner_id':str},chunksize=100000):
        a=frame.protein_id.map(lookup).fillna(False).astype(bool)
        b=frame.partner_id.map(lookup).fillna(False).astype(bool)
        for kind in frame.pair_type.unique():
            k=frame.pair_type.eq(kind)
            counter[(kind,'rows')]+=int(k.sum())
            counter[(kind,'protein_sequence')]+=int((k&a).sum())
            counter[(kind,'both_required_sequences')]+=int((k&a&(b if kind=='protein_protein' else True)).sum())
    stats[split]={kind:{key:int(counter[(kind,key)]) for key in ['rows','protein_sequence','both_required_sequences']} for kind in ['protein_protein','protein_drug','protein_disease']}
summary={'fasta_path':str(fasta),'fasta_sha256':hashlib.sha256(fasta.read_bytes()).hexdigest(),'fasta_entries':len(seqs),'duplicate_headers':duplicate[:10],'mapping_counts':mp.mapping_status.value_counts().to_dict(),'mapped_with_sequence':int(mp.sequence_available.sum()),'mapped_missing_sequence':int(((mp.mapping_status=='mapped')&(~mp.sequence_available)).sum()),'canonicality_note':'UniProtKB canonical FASTA, Homo sapiens, response headers and hash stored alongside FASTA.','pairs':stats}
(out/'sequence_audit.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2),flush=True)
