from pathlib import Path
import collections,hashlib,json
import pandas as pd
root=Path('/users/c/l/cleber/procyon'); prep=root/'runs/robokop_human_v2/prepare'; data=Path('/users/c/l/cleber/robokop_focused_protein_pairs/human_v2')
out=root/'runs/robokop_hybrid_preparation/canonical_mapping'; out.mkdir(parents=True,exist_ok=True)
fasta=root/'runs/robokop_hybrid_preparation/uniprot_canonical/human_canonical.fasta'
accessions=set()
with fasta.open() as f:
 for line in f:
  if line.startswith('>'):
   h=line[1:].split()[0].split('|'); accessions.add((h[1] if len(h)>1 else h[0]).upper())
mp=pd.read_csv(prep/'protein_mapping.csv',dtype=str,keep_default_na=False)
if mp.protein_id.duplicated().any(): raise ValueError('duplicate protein ID')
aliases={ident:set([ident]) for ident in mp.protein_id}
cache=json.loads((prep/'nodenorm_cache.json').read_text())['results']
for ident, entry in cache.items():
 if ident in aliases and entry:
  aliases[ident].update(x.get('identifier','') for x in entry.get('equivalent_identifiers',[]))
for name in ['train.csv','heldout.csv']:
 cols=['pair_type','protein_id','protein_equivalent_ids','partner_id','partner_equivalent_ids']
 for frame in pd.read_csv(data/name,usecols=cols,dtype=str,chunksize=100000,keep_default_na=False):
  for ident,values in frame[['protein_id','protein_equivalent_ids']].drop_duplicates().itertuples(index=False,name=None):
   if ident in aliases: aliases[ident].update(json.loads(values))
  pair=frame.loc[frame.pair_type.eq('protein_protein'),['partner_id','partner_equivalent_ids']].drop_duplicates()
  for ident,values in pair.itertuples(index=False,name=None):
   if ident in aliases: aliases[ident].update(json.loads(values))
rows=[]
for row in mp.itertuples(index=False):
 found=sorted({x.split(':',1)[1].upper() for x in aliases[row.protein_id] if x.startswith('UniProtKB:') and x.split(':',1)[1].upper() in accessions})
 existing=row.uniprot_id.upper()
 if row.mapping_status=='mapped' and existing in accessions:
  status='mapped'; selected=existing; how='procyon_preferred' if len(found)>1 else 'procyon'
 elif len(found)==1: status='mapped'; selected=found[0]; how='unique_canonical_alias'
 else: status='ambiguous' if found else 'unmapped'; selected=''; how='unresolved'
 rows.append({'protein_id':row.protein_id,'mapping_status':status,'uniprot_id':selected,'candidate_uniprot_ids':';'.join(found),'candidate_count':len(found),'resolution_method':how,'procyon_mapping_status':row.mapping_status})
result=pd.DataFrame(rows); result.to_csv(out/'canonical_protein_mapping.csv',index=False)
lookup=result.set_index('protein_id').mapping_status.eq('mapped').to_dict(); stats={}
for split in ['train','heldout']:
 counts=collections.Counter()
 for frame in pd.read_csv(data/(split+'.csv'),usecols=['pair_type','protein_id','partner_id'],dtype=str,chunksize=100000):
  a=frame.protein_id.map(lookup).fillna(False).astype(bool); b=frame.partner_id.map(lookup).fillna(False).astype(bool)
  for kind in frame.pair_type.unique():
   x=frame.pair_type.eq(kind); counts[(kind,'n')]+=int(x.sum()); counts[(kind,'required_sequences_mapped')]+=int((x&a&(b if kind=='protein_protein' else True)).sum())
 stats[split]={k:{name:int(counts[(k,name)]) for name in ['n','required_sequences_mapped']} for k in ['protein_protein','protein_drug','protein_disease']}
summary={'fasta_sha256':hashlib.sha256(fasta.read_bytes()).hexdigest(),'counts':result.mapping_status.value_counts().to_dict(),'resolution_methods':result.resolution_method.value_counts().to_dict(),'previously_unmapped_now_mapped':int((~result.procyon_mapping_status.eq('mapped') & result.mapping_status.eq('mapped')).sum()),'pairs':stats,'note':'Existing mapped ProCyon accession is preferred for consistency; a unique canonical UniProt alias is used only where ProCyon had no mapping. Multiple candidates remain visible; unresolved IDs are not guessed.'}
(out/'mapping_summary.json').write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary,indent=2),flush=True)
