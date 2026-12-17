#!/usr/bin/env python3
"""Validate both splits, map human proteins, and report leakage/coverage."""
import argparse, collections, csv, hashlib, json, sys, time, urllib.error, urllib.request
from pathlib import Path
import pandas as pd
from extract import HUMAN, PROTEIN_TYPES, NONPROTEIN_TYPES, CHEMICAL_TYPES, DISEASE_TYPES, MIXTURE_TYPES, KNOWN_MIXTURE_IDS, id_supported, canonical_components, pairkey

NORMALIZER = 'https://nodenormalization-sri.renci.org/1.5/get_normalized_nodes'

def aliases(row, prefix):
    value = row[prefix + '_equivalent_ids']
    try: result = json.loads(value)
    except (ValueError, TypeError) as e: raise ValueError('Invalid equivalent ID list for ' + row['pair_id']) from e
    if not isinstance(result,list) or not all(isinstance(x,str) for x in result): raise ValueError('Invalid alias list')
    return set(result) | {row[prefix + '_id']}

def labels(row,prefix):
    v=json.loads(row[prefix+'_categories'])
    if not isinstance(v,list): raise ValueError('Invalid category list')
    return set(v)

def validate_row(row, split):
    kind=row['pair_type']
    if row['split']!=split or row['label'] not in ('0','1'): raise ValueError('Wrong split or label: '+row['pair_id'])
    if kind not in ('protein_drug','protein_disease','protein_protein'): raise ValueError('Unknown pair type')
    pl=labels(row,'protein'); ql=labels(row,'partner')
    if aliases(row,'protein') & KNOWN_MIXTURE_IDS or aliases(row,'partner') & KNOWN_MIXTURE_IDS or ql & MIXTURE_TYPES: raise ValueError('Drug or chemical mixture: '+row['pair_id'])
    if row['protein_taxon']!=HUMAN or not pl & PROTEIN_TYPES or pl & NONPROTEIN_TYPES or not any(map(id_supported,aliases(row,'protein'))):
        raise ValueError('Invalid human protein anchor: '+row['pair_id'])
    if kind=='protein_protein':
        if row['partner_taxon']!=HUMAN or not ql & PROTEIN_TYPES or ql & NONPROTEIN_TYPES or not any(map(id_supported,aliases(row,'partner'))): raise ValueError('Invalid human PPI partner: '+row['pair_id'])
    elif kind=='protein_drug' and (not ql & CHEMICAL_TYPES or ql & DISEASE_TYPES): raise ValueError('Invalid drug partner: '+row['pair_id'])
    elif kind=='protein_disease' and (not ql & DISEASE_TYPES or ql & CHEMICAL_TYPES): raise ValueError('Invalid disease partner: '+row['pair_id'])

def read_splits(paths):
    frames=[]
    needed={'pair_id','pair_type','protein_id','protein_name','protein_categories','protein_taxon','protein_equivalent_ids','partner_id','partner_name','partner_categories','partner_taxon','partner_equivalent_ids','label','split'}
    for split,path in paths.items():
        df=pd.read_csv(path,dtype=str,keep_default_na=False)
        if needed-set(df): raise ValueError(f'{split} missing columns: {sorted(needed-set(df))}; use freshly extracted v2 files')
        if df.empty or df.pair_id.duplicated().any(): raise ValueError(f'{split} is empty or has duplicated pair IDs')
        for row in df.to_dict('records'): validate_row(row,split)
        frames.append(df)
    df=pd.concat(frames,ignore_index=True)
    roles={'protein':{},'protein_drug':{},'protein_disease':{}}
    for row in df.to_dict('records'):
        for role,prefix in [('protein','protein'),(('protein' if row['pair_type']=='protein_protein' else row['pair_type']),'partner')]:
            i=row[prefix+'_id']; entry=roles[role].setdefault(i,{'id':i,'equivalents':[]}); entry['equivalents']=sorted(set(entry['equivalents']) | aliases(row,prefix))
    maps={role:canonical_components(ns)[0] for role,ns in roles.items()}
    seen={}
    for r in df.to_dict('records'):
        role='protein' if r['pair_type']=='protein_protein' else r['pair_type']
        key=pairkey(r['pair_type'],maps['protein'][r['protein_id']],maps[role][r['partner_id']])
        if key[1]==key[2]: raise ValueError(f'Self-equivalent pair: {r["pair_id"]}')
        if key in seen: raise ValueError(f'Duplicate or split leakage after alias resolution: {seen[key]} and {r["pair_id"]}')
        seen[key]=r['split']+':'+r['pair_id']
    return df,roles,maps

def normalizer(ids,url):
    req=urllib.request.Request(url,json.dumps({'curies':ids,'conflate':True}).encode(),{'Content-Type':'application/json'})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req,timeout=120) as resp: result=json.load(resp)
            if not isinstance(result,dict) or set(ids)-set(result): raise ValueError('Node Normalizer returned incomplete results')
            return result
        except (urllib.error.URLError,TimeoutError) as e:
            if attempt==3: raise RuntimeError(f'Node Normalizer failed: {e}') from e
            time.sleep(2**attempt)

def map_proteins(nodes, lookup, cache):
    result={}
    for ident,node in nodes.items():
        ids=set(node['equivalents']) | {ident}
        normalized=cache.get(ident) or {}
        ids.update(x.get('identifier','') for x in normalized.get('equivalent_identifiers',[]))
        candidates=sorted({x.split(':',1)[1].upper() for x in ids if x.startswith('UniProtKB:') and x.split(':',1)[1].upper() in lookup})
        status='mapped' if len(candidates)==1 else ('ambiguous' if candidates else 'unmapped')
        accession=candidates[0] if status=='mapped' else ''
        result[ident]={'mapping_status':status,'uniprot_id':accession,'procyon_index':lookup.get(accession,''),'candidate_uniprot_ids':';'.join(candidates)}
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train',type=Path,required=True); p.add_argument('--heldout',type=Path,required=True)
    p.add_argument('--data-dir',type=Path,required=True); p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--node-normalizer',default=NORMALIZER); p.add_argument('--batch-size',type=int,default=200)
    a=p.parse_args()
    if a.batch_size<1: p.error('batch size must be positive')
    a.out_dir.mkdir(parents=True,exist_ok=True)
    paths={'train':a.train,'heldout':a.heldout}; df,roles,maps=read_splits(paths)
    info=pd.read_pickle(a.data_dir/'integrated_data/v1/protein/protein_info_filtered.pkl')
    if not {'protein_id','index'}.issubset(info.columns) or info.protein_id.duplicated().any() or info['index'].duplicated().any(): raise ValueError('Invalid ProCyon protein index')
    lookup={str(r.protein_id).upper():int(r['index']) for _,r in info.iterrows()}
    cachefile=a.out_dir/'nodenorm_cache.json'
    cache=json.loads(cachefile.read_text()) if cachefile.exists() else {'endpoint':a.node_normalizer,'results':{}}
    if cache['endpoint']!=a.node_normalizer: raise ValueError('Normalizer endpoint changed; use new output directory')
    # Normalize every protein ID, even when ROBOKOP already supplies an accession:
    # extra candidates make ambiguities visible rather than silently picking one.
    missing=sorted(set(roles['protein'])-set(cache['results']))
    for i in range(0,len(missing),a.batch_size):
        chunk=missing[i:i+a.batch_size]; cache['results'].update(normalizer(chunk,a.node_normalizer))
        cachefile.write_text(json.dumps(cache)); print(f'Normalized {min(i+len(chunk),len(missing))}/{len(missing)} proteins',file=sys.stderr,flush=True)
    mapping=map_proteins(roles['protein'],lookup,cache['results'])
    mapped_seen={}; rows=[]
    for row in df.to_dict('records'):
        anchor=mapping[row['protein_id']]; partner=mapping[row['partner_id']] if row['pair_type']=='protein_protein' else None
        for k,v in anchor.items(): row[k]=v
        for k in ('mapping_status','uniprot_id','procyon_index','candidate_uniprot_ids'): row['partner_'+k]=partner[k] if partner else ''
        row['pair_mapping_status']='mapped' if anchor['mapping_status']=='mapped' and (partner is None or partner['mapping_status']=='mapped') and (partner is not None or row['partner_name'].strip()) else 'unavailable'
        if row['pair_mapping_status']=='mapped':
            b=partner['uniprot_id'] if partner else maps[row['pair_type']][row['partner_id']]
            key=pairkey(row['pair_type'],anchor['uniprot_id'],b)
            if key[1]==key[2]: raise ValueError(f'PPI maps to the same protein: {row["pair_id"]}')
            if key in mapped_seen: raise ValueError(f'Duplicate or leakage after ProCyon mapping: {mapped_seen[key]} and {row["split"]}:{row["pair_id"]}')
            mapped_seen[key]=row['split']+':'+row['pair_id']
        rows.append(row)
    out=pd.DataFrame(rows)
    for split in paths: out[out['split']==split].to_csv(a.out_dir/(split+'_prepared.csv'),index=False,quoting=csv.QUOTE_MINIMAL)
    pd.DataFrame([{'protein_id':k,**v} for k,v in sorted(mapping.items())]).to_csv(a.out_dir/'protein_mapping.csv',index=False)
    counts=out.groupby(['split','pair_type','label','pair_mapping_status'],dropna=False).size().rename('n').reset_index()
    counts.to_csv(a.out_dir/'mapping_coverage.csv',index=False)
    manifest={'inputs_sha256':{k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in paths.items()},'node_normalizer':a.node_normalizer,'protein_nodes':len(mapping),'protein_mapping_counts':dict(collections.Counter(x['mapping_status'] for x in mapping.values())),'data_dir':str(a.data_dir.resolve()),'train_heldout_overlap_after_alias_and_mapping_checks':0}
    (a.out_dir/'preparation.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(counts.to_string(index=False)); print(json.dumps(manifest,indent=2))

if __name__=='__main__': main()
