#!/usr/bin/env python3
"""Human gene/protein-centered ROBOKOP pairs, with audited pair-level splits.

Uses a conservative human and identity policy. The original ROBOKOP graph is
unchanged. Sampled zero labels mean absent in the queried graph snapshot, not
experimentally established negatives.
"""
from __future__ import annotations
import argparse
import collections
import csv
import datetime
import hashlib
import json
import random
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ENDPOINT = "https://robokop-automat.apps.renci.org/robokopkg/cypher"
METADATA = "https://robokop-automat.apps.renci.org/robokopkg/metadata"
HUMAN = "NCBITaxon:9606"
PROTEIN_TYPES = {"biolink:Gene", "biolink:Protein", "biolink:GeneOrGeneProduct", "biolink:GeneOrProtein"}
CHEMICAL_TYPES = {"biolink:Drug", "biolink:SmallMolecule", "biolink:ChemicalEntity"}
DISEASE_TYPES = {"biolink:DiseaseOrPhenotypicFeature", "biolink:Disease", "biolink:PhenotypicFeature"}
MIXTURE_TYPES = {"biolink:ChemicalMixture", "biolink:MolecularMixture", "biolink:ComplexMolecularMixture", "biolink:DrugMixture"}
KNOWN_MIXTURE_IDS = {"MESH:C001816", "MESH:C014118"}
NONPROTEIN_TYPES = CHEMICAL_TYPES | DISEASE_TYPES | MIXTURE_TYPES
PREDICATES = {
    "protein_drug": ["biolink:directly_physically_interacts_with", "biolink:physically_interacts_with", "biolink:target_for"],
    "protein_disease": ["biolink:causes", "biolink:contributes_to", "biolink:disease_has_basis_in", "biolink:predisposes_to_condition"],
    "protein_protein": ["biolink:directly_physically_interacts_with", "biolink:physically_interacts_with"],
}
FIELDS = ["pair_id", "pair_type", "protein_id", "protein_name", "protein_categories", "protein_taxon",
          "protein_equivalent_ids", "partner_id", "partner_name", "partner_categories", "partner_taxon",
          "partner_equivalent_ids", "label", "positive_predicates", "evidence_edge_count", "edge_ids", "split"]
RAW_FIELDS = ["edge_id", "pair_id", "pair_type", "protein_id", "partner_id", "predicate", "subject_id", "object_id", "properties", "split"]

def j(x): return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
def h(seed, x): return hashlib.sha256(f"{seed}|{x}".encode()).hexdigest()
def id_supported(x):
    return bool(re.match(r"^(NCBIGene:\d+|HGNC:\d+|UniProtKB:[A-Za-z0-9]+(?:-\d+)?|ENSEMBL:ENS(?:G|P)\d+(?:\.\d+)?|PR:P[A-Za-z0-9]+)$", x))

def post(query, timeout=180, tries=3):
    req = urllib.request.Request(ENDPOINT, data=j({"query": query}).encode(), headers={"Content-Type": "application/json"})
    for n in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r: body = json.load(r)
            if body.get("errors"): raise RuntimeError("ROBOKOP query: " + j(body["errors"]))
            if not body.get("results"): raise RuntimeError("ROBOKOP returned no result envelope")
            result = body["results"][0]
            return [dict(zip(result["columns"], x["row"], strict=True)) for x in result.get("data", [])]
        except (urllib.error.URLError, TimeoutError) as e:
            if n == tries - 1: raise RuntimeError(f"ROBOKOP request failed: {e}") from e
            time.sleep(2 ** n)

def fetch_metadata():
    with urllib.request.urlopen(METADATA, timeout=60) as r: return json.load(r)

def node_query(mode):
    ret = 'RETURN p.id AS id, p.name AS name, labels(p) AS labels, p.taxon AS taxon, p.equivalent_identifiers AS equivalents'
    if mode == "property":
        return 'MATCH (p) WHERE p.taxon = "NCBITaxon:9606" AND any(x IN labels(p) WHERE x IN '+j(sorted(PROTEIN_TYPES))+') '+ret
    return ('MATCH (p)-[:`biolink:in_taxon`]->(t {id:"NCBITaxon:9606"}) '
            'WHERE (p.taxon IS NULL OR p.taxon = "NCBITaxon:9606") AND any(x IN labels(p) WHERE x IN '+j(sorted(PROTEIN_TYPES))+') '+ret)

def validate_human_node(row, via):
    labels = set(row.get("labels") or [])
    aliases = set(row.get("equivalents") or []) | {row.get("id") or ""}
    if aliases & KNOWN_MIXTURE_IDS: return False, "known_drug_mixture"
    if not labels & PROTEIN_TYPES: return False, "not_gene_or_protein"
    if labels & NONPROTEIN_TYPES: return False, "conflicting_chemical_or_disease_type"
    if row.get("taxon") not in (None, "", HUMAN): return False, "conflicting_taxon"
    if via == "property" and row.get("taxon") != HUMAN: return False, "missing_human_taxon"
    if not any(id_supported(x) for x in aliases): return False, "no_recognized_gene_or_protein_identifier"
    if not row.get("id"): return False, "missing_identifier"
    return True, "accepted"

def edge_query(ids):
    preds = sorted(set(sum(PREDICATES.values(), [])))
    # Start from indexed node IDs; batches bound the result size.
    types = "|".join("`"+x+"`" for x in preds)
    return ("MATCH (p)-[e:"+types+"]-(q) WHERE p.id IN "+j(ids)+" AND q.id IS NOT NULL AND "
            "any(x IN labels(q) WHERE x IN "+j(sorted(PROTEIN_TYPES|CHEMICAL_TYPES|DISEASE_TYPES))+") RETURN elementId(e) AS edge_id, p.id AS protein_id, q.id AS partner_id, q.name AS partner_name, "
            "labels(q) AS partner_labels, q.taxon AS partner_taxon, q.equivalent_identifiers AS partner_equivalents, "
            "type(e) AS predicate, startNode(e).id AS subject_id, endNode(e).id AS object_id, properties(e) AS properties")

def absence_query(a_ids, b_ids):
    return ("MATCH (a)-[e]-(b) WHERE a.id IN "+j(sorted(a_ids))+" AND b.id IN "+j(sorted(b_ids))+
            " RETURN DISTINCT a.id AS a, b.id AS b")

def blocked_candidates(batch, prot_members, members, prot_lookup, lookups, timeout):
    """Find candidate pairs with any graph edge; recursively split failed requests.

    A successful empty response means no returned edges. A failed request is
    NEVER treated as empty. Both endpoint alias sets and both edge directions
    are checked exactly as in the earlier resume script.
    """
    kind=batch[0][0]
    if any(key[0]!=kind for key in batch): raise ValueError("Mixed pair types in absence batch")
    left=set(); right=set()
    for _,x,y in batch:
        left.update(prot_members[x]); right.update(prot_members[y] if kind=="protein_protein" else members[kind][y])
    try:
        edges=post(absence_query(left,right),timeout,tries=2)
    except RuntimeError:
        if len(batch)==1: raise
        middle=len(batch)//2
        log(f"Absence query for {len(batch)} candidates failed; checking smaller batches")
        return (blocked_candidates(batch[:middle],prot_members,members,prot_lookup,lookups,timeout) |
                blocked_candidates(batch[middle:],prot_members,members,prot_lookup,lookups,timeout))
    blocked=set()
    target_lookup=prot_lookup if kind=="protein_protein" else lookups[kind]
    for e in edges:
        x=prot_lookup.get(e["a"]); y=target_lookup.get(e["b"])
        if x and y: blocked.add(pairkey(kind,x,y))
    return blocked.intersection(batch)

class UnionFind:
    def __init__(self): self.parent = {}
    def find(self, x):
        if x not in self.parent: self.parent[x] = x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb: self.parent[max(ra,rb)] = min(ra,rb)
    def add(self, identifier, aliases):
        self.find(identifier)
        for alias in aliases or []: self.union(identifier, alias)

def canonical_components(nodes):
    uf = UnionFind()
    for node in nodes.values(): uf.add(node["id"], node.get("equivalents") or [])
    groups = collections.defaultdict(set)
    for x in uf.parent: groups[uf.find(x)].add(x)
    # Use an actual ROBOKOP node ID as representative, deterministically.
    graph_ids = collections.defaultdict(list)
    for x in nodes: graph_ids[uf.find(x)].append(x)
    canonical = {root: min(ids) for root, ids in graph_ids.items()}
    lookup = {x: canonical[uf.find(x)] for x in uf.parent if uf.find(x) in canonical}
    members = {canonical[root]: sorted(groups[root]) for root in graph_ids}
    return lookup, members

def pairkey(kind, a, b):
    if kind == "protein_protein" and b < a: a,b = b,a
    return (kind,a,b)

def log(message):
    print(message, file=sys.stderr, flush=True)

def restore_random_state(value):
    """Restore Python random.getstate() after JSON serialization."""
    if isinstance(value, list): return tuple(restore_random_state(x) for x in value)
    return value

def label_partner(row, human_lookup):
    labels = set(row.get("partner_labels") or [])
    pid = row["partner_id"]
    if labels & MIXTURE_TYPES or ({pid} | set(row.get("partner_equivalents") or [])) & KNOWN_MIXTURE_IDS:
        return None, "drug_or_chemical_mixture"
    matches = []
    if pid in human_lookup: matches.append("protein_protein")
    if labels & CHEMICAL_TYPES: matches.append("protein_drug")
    if labels & DISEASE_TYPES: matches.append("protein_disease")
    # Mixed-type candidates are not silently assigned an arbitrary class.
    if len(matches) != 1: return None, "ambiguous_or_unrequested_partner_category"
    kind = matches[0]
    if row["predicate"] not in PREDICATES[kind]: return None, "predicate_not_in_task_policy"
    return kind, "accepted"

def load_nodes(db, timeout):
    if db.execute("SELECT v FROM state WHERE k='nodes_done'").fetchone():
        return {x["id"]: x for x in map(json.loads, (r[0] for r in db.execute("SELECT value FROM nodes")))}
    rejected = collections.Counter()
    nodes = {}
    for via in ("property", "edge"):
        rows = post(node_query(via), timeout)
        for row in rows:
            good, reason = validate_human_node(row, via)
            if good:
                row["human_evidence"] = via
                if row["id"] not in nodes or via == "property": nodes[row["id"]] = row
            else: rejected[reason] += 1
    with db:
        db.executemany("INSERT OR REPLACE INTO nodes VALUES (?,?)", [(k,j(v)) for k,v in nodes.items()])
        db.execute("INSERT OR REPLACE INTO state VALUES ('node_rejections',?)", (j(rejected),))
        db.execute("INSERT INTO state VALUES ('nodes_done','1')")
    return nodes

def fetch_edges(db, nodes, batch_size, timeout):
    pending = [x for x in sorted(nodes) if not db.execute("SELECT 1 FROM processed WHERE id=?",(x,)).fetchone()]
    log(f"Saved node-query progress: {len(nodes)-len(pending)}/{len(nodes)}; remaining: {len(pending)}")
    def run(batch):
        try: rows = post(edge_query(batch), timeout)
        except RuntimeError:
            if len(batch) == 1: raise
            mid = len(batch)//2
            print(f"Splitting failed batch of {len(batch)}", file=sys.stderr)
            run(batch[:mid]); run(batch[mid:]); return
        with db:
            db.executemany("INSERT OR IGNORE INTO raw VALUES (?,?,?,?)", [(r["edge_id"],r["protein_id"],r["partner_id"],j(r)) for r in rows])
            db.executemany("INSERT OR IGNORE INTO processed VALUES (?)", [(x,) for x in batch])
    for start in range(0,len(pending),batch_size):
        run(pending[start:start+batch_size])
        print(f"Protein nodes completed: {min(start+batch_size,len(pending))}/{len(pending)}", file=sys.stderr, flush=True)

def csvout(path, fields, rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore"); w.writeheader(); w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir",type=Path,required=True)
    p.add_argument("--heldout-fraction",type=float,default=.2)
    p.add_argument("--negatives-per-positive",type=int,default=1)
    p.add_argument("--seed",type=int,default=20261210)
    p.add_argument("--batch-size",type=int,default=20)
    p.add_argument("--absence-batch-size",type=int,default=100)
    p.add_argument("--timeout",type=int,default=180)
    a=p.parse_args()
    if not 0<a.heldout_fraction<1 or min(a.batch_size,a.absence_batch_size,a.timeout)<1 or a.negatives_per_positive<0: p.error("Invalid parameter")
    a.out_dir.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(a.out_dir/"extraction_state.sqlite3")
    db.executescript("CREATE TABLE IF NOT EXISTS state(k TEXT PRIMARY KEY,v TEXT); CREATE TABLE IF NOT EXISTS nodes(id TEXT PRIMARY KEY,value TEXT); CREATE TABLE IF NOT EXISTS processed(id TEXT PRIMARY KEY); CREATE TABLE IF NOT EXISTS raw(edge_id TEXT,protein_id TEXT,partner_id TEXT,value TEXT,PRIMARY KEY(edge_id,protein_id,partner_id));")
    signature = j({"version":2,"predicates":PREDICATES,"human":HUMAN,"protein_types":sorted(PROTEIN_TYPES)})
    previous=db.execute("SELECT v FROM state WHERE k='signature'").fetchone()
    if previous and previous[0]!=signature: raise ValueError("Existing state has a different policy; use a new output directory")
    with db: db.execute("INSERT OR IGNORE INTO state VALUES ('signature',?)",(signature,))
    metadata=fetch_metadata()
    meta_hash=hashlib.sha256(j(metadata).encode()).hexdigest()
    saved=db.execute("SELECT v FROM state WHERE k='metadata_sha256'").fetchone()
    if saved and saved[0]!=meta_hash: raise RuntimeError("ROBOKOP metadata changed during extraction/resume; use a fresh output directory and investigate release consistency")
    with db: db.execute("INSERT OR IGNORE INTO state VALUES ('metadata_sha256',?)",(meta_hash,))
    nodes=load_nodes(db,a.timeout)
    if not nodes: raise RuntimeError("No verified human gene/protein nodes found")
    fetch_edges(db,nodes,a.batch_size,a.timeout)
    log("Stage: building protein equivalence groups from saved nodes")
    # Build equivalence components separately by biological endpoint role.
    prot_lookup, prot_members=canonical_components(nodes)
    partner_nodes={"protein_drug":{},"protein_disease":{}}
    accepted=[]; rejects=collections.Counter()
    log("Stage: reading and classifying cached edges (this may use substantial memory)")
    edge_count=0
    for (value,) in db.execute("SELECT value FROM raw ORDER BY edge_id,protein_id,partner_id"):
        edge_count+=1
        if edge_count % 100000 == 0: log(f"Cached edge records classified: {edge_count:,}; accepted so far: {len(accepted):,}")
        row=json.loads(value); kind,reason=label_partner(row,prot_lookup)
        if not kind: rejects[reason]+=1; continue
        if kind=="protein_protein" and row["partner_id"] not in nodes:
            rejects["ppi_partner_not_verified_human"]+=1; continue
        row["kind"]=kind; accepted.append(row)
        if kind!="protein_protein":
            partner_nodes[kind][row["partner_id"]]={"id":row["partner_id"],"name":row.get("partner_name"),"labels":row.get("partner_labels"),"taxon":row.get("partner_taxon"),"equivalents":row.get("partner_equivalents") or []}
    lookups={}; members={}
    log(f"Cached edge records read: {edge_count:,}; accepted records: {len(accepted):,}; grouping partner aliases")
    for kind in partner_nodes: lookups[kind],members[kind]=canonical_components(partner_nodes[kind])
    pos=collections.defaultdict(list)
    log("Stage: canonicalizing accepted positive pairs")
    for r in accepted:
        aa=prot_lookup[r["protein_id"]]; bb=prot_lookup[r["partner_id"]] if r["kind"]=="protein_protein" else lookups[r["kind"]][r["partner_id"]]
        key=pairkey(r["kind"],aa,bb)
        if aa==bb: rejects["self_or_same_equivalent_entity"]+=1; continue
        pos[key].append(r)
    bykind=collections.defaultdict(list)
    for key in pos: bykind[key[0]].append(key)
    log("Distinct positive pairs: " + j({k:len(v) for k,v in bykind.items()}))
    missing_types = sorted(set(PREDICATES) - set(bykind))
    if missing_types:
        raise RuntimeError(f"No eligible positive pairs for {missing_types}; inspect categories/predicates before benchmarking")
    splits={}
    for kind, keys in bykind.items():
        if len(keys)<2: raise RuntimeError(f"Not enough {kind} positive pairs for both splits")
        keys.sort(key=lambda k:h(a.seed,"|".join(k)))
        n=min(max(1,round(len(keys)*a.heldout_fraction)),len(keys)-1)
        splits.update({k:("heldout" if i<n else "train") for i,k in enumerate(keys)})
    # The original extractor saved query batches but not sampled negatives.
    # These new tables are additive and retain compatibility with its database.
    db.execute("CREATE TABLE IF NOT EXISTS resume_negatives (kind TEXT NOT NULL, a TEXT NOT NULL, b TEXT NOT NULL, split TEXT NOT NULL, PRIMARY KEY(kind,a,b))")
    config=j({"version":1,"seed":a.seed,"heldout_fraction":a.heldout_fraction,
              "negatives_per_positive":a.negatives_per_positive,"absence_batch_size":a.absence_batch_size,
              "metadata_sha256":meta_hash,"positive_counts":{k:len(v) for k,v in sorted(bykind.items())}})
    saved_config=db.execute("SELECT v FROM state WHERE k='resume_sampler_config'").fetchone()
    if saved_config:
        old_config=json.loads(saved_config[0]); new_config=json.loads(config)
        old_batch=old_config.pop("absence_batch_size",None); new_batch=new_config.pop("absence_batch_size",None)
        if old_config!=new_config:
            raise RuntimeError("Existing negative-sampling checkpoint uses different biological parameters or graph metadata; use the same settings or a new output directory")
        if old_batch!=new_batch:
            log(f"Resuming existing checkpoint with absence batch size {new_batch} (previously {old_batch}); saved pairs are retained")
    with db: db.execute("INSERT OR IGNORE INTO state VALUES ('resume_sampler_config',?)",(config,))
    negatives=[]; used=set(pos)
    for kind,x,y,split in db.execute("SELECT kind,a,b,split FROM resume_negatives ORDER BY rowid"):
        key=pairkey(kind,x,y)
        if kind not in bykind or split not in ('train','heldout') or key in used:
            raise RuntimeError("Negative checkpoint conflicts with positives or contains invalid rows")
        negatives.append(key); used.add(key); splits[key]=split
    rng=random.Random(a.seed)
    rng_state=db.execute("SELECT v FROM state WHERE k='resume_sampler_rng'").fetchone()
    if rng_state: rng.setstate(restore_random_state(json.loads(rng_state[0])))
    elif negatives: raise RuntimeError("Negative checkpoint exists without random-generator state")
    log(f"Stage: sampling missing graph links; restored {len(negatives):,} saved negatives")
    for kind, keys in sorted(bykind.items()):
        proteins=sorted({k[1] for k in keys}); partners=sorted({k[2] for k in keys})
        if kind=="protein_protein": proteins=partners=sorted({x for k in keys for x in k[1:]})
        for split in ("train","heldout"):
            need=sum(splits[k]==split for k in keys)*a.negatives_per_positive
            got=sum(k[0]==kind and splits[k]==split for k in negatives); tries=0; attempted=set()
            if got>need: raise RuntimeError(f"Negative checkpoint exceeds expected count for {kind}/{split}")
            log(f"Negative sampling {kind}/{split}: {got:,}/{need:,}")
            last_report=time.monotonic(); last_report_count=got
            while got<need:
                batch=[]
                while len(batch)<min(a.absence_batch_size,max(1,need-got)*2) and tries<max(10000,need*1000):
                    tries+=1; x,y=rng.choice(proteins),rng.choice(partners); key=pairkey(kind,x,y)
                    if x==y or key in used or key in attempted: continue
                    attempted.add(key); batch.append(key)
                if not batch: raise RuntimeError(f"Insufficient verified negatives for {kind}/{split}: {got}/{need}")
                blocked=blocked_candidates(batch,prot_members,members,prot_lookup,lookups,a.timeout)
                selected=[]
                for key in batch:
                    if key not in blocked and key not in used and got+len(selected)<need:
                        selected.append(key)
                # Persist accepted rows and RNG state in the same transaction.
                with db:
                    db.executemany("INSERT INTO resume_negatives(kind,a,b,split) VALUES (?,?,?,?)",
                                   [(k,x,y,split) for k,x,y in selected])
                    db.execute("INSERT OR REPLACE INTO state VALUES ('resume_sampler_rng',?)",(j(rng.getstate()),))
                for key in selected:
                    negatives.append(key); used.add(key); splits[key]=split
                got+=len(selected)
                if got==need or got-last_report_count>=1000 or time.monotonic()-last_report>=30:
                    log(f"Negative sampling {kind}/{split}: {got:,}/{need:,} (last batch: {len(selected)} saved)")
                    last_report=time.monotonic(); last_report_count=got
    log("Stage: building final CSV files and audit")
    def row_for(key,label):
        kind,x,y=key; pn=nodes[x]; q=nodes[y] if kind=="protein_protein" else partner_nodes[kind][y]
        raw=pos.get(key,[])
        return {"pair_id":"|".join(key),"pair_type":kind,"protein_id":x,"protein_name":pn.get("name") or "",
                "protein_categories":j(pn.get("labels") or []),"protein_taxon":HUMAN,"protein_equivalent_ids":j(prot_members[x]),
                "partner_id":y,"partner_name":q.get("name") or "","partner_categories":j(q.get("labels") or []),
                "partner_taxon":HUMAN if kind=="protein_protein" else (q.get("taxon") or ""),
                "partner_equivalent_ids":j(prot_members[y] if kind=="protein_protein" else members[kind][y]),
                "label":label,"positive_predicates":";".join(sorted({v["predicate"] for v in raw})),
                "evidence_edge_count":len({v["edge_id"] for v in raw}),"edge_ids":";".join(sorted({v["edge_id"] for v in raw})),"split":splits[key]}
    examples=[row_for(k,1) for k in pos]+[row_for(k,0) for k in negatives]
    examples.sort(key=lambda r:(r["split"],r["pair_type"],r["label"],r["pair_id"]))
    train={r["pair_id"] for r in examples if r["split"]=="train"}; held={r["pair_id"] for r in examples if r["split"]=="heldout"}
    if train&held: raise AssertionError("Train/held-out pair leakage")
    seen=set(); rawrows=[]
    for key, records in pos.items():
        for r in records:
            ident=(key,r["edge_id"])
            if ident in seen: continue
            seen.add(ident); rawrows.append({"edge_id":r["edge_id"],"pair_id":"|".join(key),"pair_type":key[0],"protein_id":key[1],"partner_id":key[2],"predicate":r["predicate"],"subject_id":r["subject_id"],"object_id":r["object_id"],"properties":j(r.get("properties") or {}),"split":splits[key]})
    for split in ("train","heldout"):
        csvout(a.out_dir/(split+".csv"),FIELDS,(r for r in examples if r["split"]==split))
    csvout(a.out_dir/"examples.csv",FIELDS,examples)
    csvout(a.out_dir/"positive_edges.csv",RAW_FIELDS,rawrows)
    csvout(a.out_dir/"heldout_positive_edges_to_remove_from_kg.csv",RAW_FIELDS,(r for r in rawrows if r["split"]=="heldout"))
    audit={"retrieved_at_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"metadata_sha256":meta_hash,
           "human_taxon":HUMAN,"strict_protein_node_types":sorted(PROTEIN_TYPES),"chemical_types":sorted(CHEMICAL_TYPES),"disease_types":sorted(DISEASE_TYPES),"predicates":PREDICATES,
           "human_nodes":len(nodes),"node_rejections":json.loads(db.execute("SELECT v FROM state WHERE k='node_rejections'").fetchone()[0]),
           "edge_rejections":dict(rejects),"counts":dict(collections.Counter(f"{r['split']}:{r['pair_type']}:{r['label']}" for r in examples)),
           "train_heldout_pair_overlap":len(train&held),"negative_definition":"No edge of any predicate between recorded aliases in queried graph; not an experimentally verified negative",
           "sampling": {"seed":a.seed,"heldout_fraction":a.heldout_fraction,"negatives_per_positive":a.negatives_per_positive,
                        "absence_batch_size_this_run":a.absence_batch_size,
                        "checkpoint_config":json.loads(db.execute("SELECT v FROM state WHERE k='resume_sampler_config'").fetchone()[0]),
                        "resume_note":"Changing batch size preserves completed pairs and split safety, but may change the subsequent sampled pairs compared with an uninterrupted run using the original batch size"},
           "split_scope":"canonical pair, not protein-disjoint; equivalent identifiers as provided in ROBOKOP node properties"}
    (a.out_dir/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit,indent=2)); db.close()

if __name__=="__main__": main()
