import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import pandas as pd
import extract
import prepare
import select_smoke

def protein(identifier, taxon=extract.HUMAN, extra=None, aliases=None):
    return {'id':identifier,'name':identifier,'labels':['biolink:Gene']+(extra or []),'taxon':taxon,'equivalents':aliases or [identifier]}

def row(kind='protein_drug', label='1', split='train', aid='NCBIGene:1', bid='CHEBI:1', a_alias=None,b_alias=None):
    ppi=kind=='protein_protein'
    return {'pair_id':f'{kind}|{aid}|{bid}', 'pair_type':kind,'protein_id':aid,'protein_name':'protein',
      'protein_categories':json.dumps(['biolink:Gene']),'protein_taxon':extract.HUMAN,
      'protein_equivalent_ids':json.dumps(a_alias or [aid]),'partner_id':bid,'partner_name':'partner',
      'partner_categories':json.dumps(['biolink:Protein'] if ppi else ['biolink:Drug'] if kind=='protein_drug' else ['biolink:Disease']),
      'partner_taxon':extract.HUMAN if ppi else '', 'partner_equivalent_ids':json.dumps(b_alias or [bid]),'label':label,'split':split}

class Checks(unittest.TestCase):
    def test_human_and_mixture(self):
        self.assertTrue(extract.validate_human_node(protein('NCBIGene:1'),'property')[0])
        self.assertFalse(extract.validate_human_node(protein('NCBIGene:1','NCBITaxon:10090'),'property')[0])
        self.assertFalse(extract.validate_human_node(protein('MESH:C001816',None),'property')[0])
        self.assertFalse(extract.validate_human_node(protein('NCBIGene:1',extra=['biolink:ChemicalEntity']),'property')[0])

    def test_alias_components_and_ppi_order(self):
        nodes={'NCBIGene:1':protein('NCBIGene:1',aliases=['UniProtKB:P11111']), 'UniProtKB:P11111':protein('UniProtKB:P11111')}
        lookup,members=extract.canonical_components(nodes)
        self.assertEqual(lookup['NCBIGene:1'],lookup['UniProtKB:P11111'])
        self.assertEqual(extract.pairkey('protein_protein','A','B'),extract.pairkey('protein_protein','B','A'))

    def test_mapping_ambiguous(self):
        nodes={'NCBIGene:1':protein('NCBIGene:1',aliases=['UniProtKB:P11111','UniProtKB:Q22222'])}
        mapping=prepare.map_proteins(nodes,{'P11111':1,'Q22222':2},{})
        self.assertEqual(mapping['NCBIGene:1']['mapping_status'],'ambiguous')
        self.assertEqual(mapping['NCBIGene:1']['uniprot_id'],'')

    def test_detect_alias_and_reverse_leakage(self):
        with tempfile.TemporaryDirectory() as d:
            train=Path(d)/'train.csv'; held=Path(d)/'heldout.csv'
            a=row('protein_protein','1','train','NCBIGene:1','NCBIGene:2',['NCBIGene:1','UniProtKB:P11111'])
            b=row('protein_protein','0','heldout','NCBIGene:2','UniProtKB:P11111')
            pd.DataFrame([a]).to_csv(train,index=False); pd.DataFrame([b]).to_csv(held,index=False)
            with self.assertRaisesRegex(ValueError,'leakage'): prepare.read_splits({'train':train,'heldout':held})

    def test_smoke_all_types_and_labels(self):
        rows=[]
        for kind in ('protein_drug','protein_disease','protein_protein'):
            for label in ('0','1'):
                x=row(kind,label,'heldout',bid='NCBIGene:2' if kind=='protein_protein' else ('CHEBI:1' if kind=='protein_drug' else 'MONDO:1'))
                x['pair_id']+='|'+label; x['pair_mapping_status']='mapped'; rows.append(x)
        chosen=select_smoke.select(pd.DataFrame(rows),6,10)
        self.assertEqual(len(chosen),6)
        self.assertEqual(len(chosen.groupby(['pair_type','label'])),6)
        rows[0]['pair_mapping_status']='unavailable'
        with self.assertRaisesRegex(ValueError,'No mapped'): select_smoke.select(pd.DataFrame(rows),6,10)

    def test_extraction_writes_disjoint_splits_for_all_types(self):
        nodes={f'NCBIGene:{i}':protein(f'NCBIGene:{i}') for i in range(1,5)}
        edge_specs=[('NCBIGene:1','NCBIGene:2','biolink:Protein','biolink:directly_physically_interacts_with'),
                    ('NCBIGene:3','NCBIGene:4','biolink:Protein','biolink:directly_physically_interacts_with'),
                    ('NCBIGene:1','CHEBI:1','biolink:Drug','biolink:target_for'),('NCBIGene:2','CHEBI:2','biolink:Drug','biolink:target_for'),
                    ('NCBIGene:1','MONDO:1','biolink:Disease','biolink:causes'),('NCBIGene:2','MONDO:2','biolink:Disease','biolink:causes')]
        def fake_nodes(db,timeout):
            db.execute("INSERT OR REPLACE INTO state VALUES ('node_rejections','{}')"); db.commit(); return nodes
        def fake_edges(db,nodes,batch,timeout):
            for i,(a,b,category,pred) in enumerate(edge_specs):
                item={'edge_id':str(i),'protein_id':a,'partner_id':b,'partner_name':b,'partner_labels':[category],
                      'partner_taxon':extract.HUMAN if category=='biolink:Protein' else None,'partner_equivalents':[b],
                      'predicate':pred,'subject_id':a,'object_id':b,'properties':{}}
                db.execute('INSERT INTO raw VALUES (?,?,?,?)',(str(i),a,b,json.dumps(item)))
            db.commit()
        with tempfile.TemporaryDirectory() as d, patch.object(extract,'fetch_metadata',return_value={'release':'fixture'}), \
             patch.object(extract,'load_nodes',side_effect=fake_nodes), patch.object(extract,'fetch_edges',side_effect=fake_edges), \
             patch.object(extract,'post',return_value=[]), patch('sys.argv',['extract.py','--out-dir',d]):
            extract.main()
            a=pd.read_csv(Path(d)/'train.csv',dtype=str,keep_default_na=False)
            b=pd.read_csv(Path(d)/'heldout.csv',dtype=str,keep_default_na=False)
            self.assertFalse(set(a.pair_id)&set(b.pair_id))
            self.assertEqual(len(a.groupby(['pair_type','label'])),6)
            self.assertEqual(len(b.groupby(['pair_type','label'])),6)
            prepare.read_splits({'train':Path(d)/'train.csv','heldout':Path(d)/'heldout.csv'})

if __name__=='__main__': unittest.main()
