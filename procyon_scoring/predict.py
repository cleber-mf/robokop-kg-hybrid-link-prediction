#!/usr/bin/env python3
"""Run frozen ProCyon QA for prepared RoboKOP pairs; resume per pair."""
import argparse
import csv
import hashlib
import json
import os
import sqlite3
import sys
import traceback
from pathlib import Path

import pandas as pd


def ppi_input(index_a, index_b, home, device, torch):
    # Build the PPI variant of ProCyon's documented QA input. It has two
    # protein tokens and no text descriptions. Zero ICL examples avoids
    # accidentally supplying a held-out pair as a worked example.
    from procyon.data.instruct_tune.instruct_constructor import get_prompt
    task = json.loads((Path(home) / 'procyon/data/instruct_tune/tasks/protein_experiments_qa.json').read_text())
    prompt, _, _, text_ids, example_ids = get_prompt(task=task, num_examples=0,
        is_special_definition=False, is_ppi=True, aaseq_type='protein')
    if text_ids or example_ids or prompt.count('<|protein|>') != 2 or '[EXT]' in prompt:
        raise ValueError('Unexpected ProCyon PPI template; inspect installed version')
    seq = torch.LongTensor([int(index_a), int(index_b)]).to(device)
    return {'data': {'seq': seq, 'seq_idx': seq, 'text': [], 'drug': None},
            'input': {'seq': [[0, 1]], 'text': [[]], 'drug': None},
            'target': {'seq': None, 'text': None, 'drug': None},
            'instructions': [prompt.replace('[CONTEXT]', '').format(answer='null')]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--retry-errors", action="store_true")
    a = p.parse_args()
    if not os.environ.get("DATA_DIR") or not os.environ.get("HOME_DIR"):
        raise RuntimeError("Set DATA_DIR to ProCyon-Instruct and HOME_DIR to the ProCyon source checkout before running")
    import torch
    from procyon.data.inference_utils import create_qa_input_simple, ProCyonQAInference
    from procyon.model.model_unified import UnifiedProCyon

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required by this Longleaf benchmark")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected GPU does not support bfloat16. Request a compatible GPU.")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.prepared, dtype=str, keep_default_na=False)
    signature = {"prepared_sha256": hashlib.sha256(a.prepared.read_bytes()).hexdigest(),
                 "checkpoint": str(a.checkpoint.resolve()),
                 "protocol": "procyon_qa_preset_ids_v2", "icl_examples": {"protein_drug": 1, "protein_disease": 1, "protein_protein": 0}}
    db = sqlite3.connect(a.out_dir / "inference.sqlite3")
    db.execute("CREATE TABLE IF NOT EXISTS metadata(k TEXT PRIMARY KEY, v TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS scores(pair_id TEXT PRIMARY KEY, status TEXT, yes REAL, no REAL, error TEXT)")
    saved = db.execute("SELECT v FROM metadata WHERE k='signature'").fetchone()
    if saved and json.loads(saved[0]) != signature:
        raise ValueError("Inference output belongs to a different input/checkpoint/configuration; use a new directory")
    db.execute("INSERT OR REPLACE INTO metadata VALUES ('signature', ?)", (json.dumps(signature, sort_keys=True),))
    db.commit()
    data_args = torch.load(a.checkpoint / "data_args.pt", map_location="cpu")
    device = torch.device("cuda")
    model, _ = UnifiedProCyon.from_pretrained(checkpoint_dir=str(a.checkpoint))
    model = model.bfloat16().to(device).eval()
    qa = ProCyonQAInference(model, device=device)
    for i, row in df.iterrows():
        prior = db.execute("SELECT status FROM scores WHERE pair_id=?", (row.pair_id,)).fetchone()
        if prior and (prior[0] != "inference_error" or not a.retry_errors):
            continue
        status, yes, no, error = "", None, None, ""
        if row.mapping_status != "mapped":
            status = "protein_" + row.mapping_status
        elif row.pair_type == "protein_protein" and row.partner_mapping_status != "mapped":
            status = "partner_protein_" + row.partner_mapping_status
        elif row.pair_type != "protein_protein" and not row.partner_name.strip():
            status = "missing_partner_name"
        else:
            try:
                if row.pair_type == "protein_protein":
                    inputs = ppi_input(row.procyon_index, row.partner_procyon_index, os.environ['HOME_DIR'], device, torch)
                else:
                    dataset, relation = ("drugbank", "drug_target") if row.pair_type == "protein_drug" else ("disgenet", "all")
                    description = ("Drug: " if row.pair_type == "protein_drug" else "Disease: ") + row.partner_name.strip()
                    inputs = create_qa_input_simple(input_aaseq_ids=[int(row.procyon_index)], data_args=data_args,
                        input_description=description, instruction_source_dataset=dataset,
                        instruction_source_relation=relation, aaseq_type="protein", icl_example_number=1, device=device)
                out = qa(inputs)["pred"]
                yes, no = float(out[0, qa.yes_token]), float(out[0, qa.no_token])
                if not (0 <= yes <= 1 and 0 <= no <= 1 and yes + no > 0):
                    raise ValueError("Invalid yes/no token probabilities")
                status = "scored"
            except Exception as e:
                status, error = "inference_error", f"{type(e).__name__}: {e}"
                print(f"{row.pair_id}: {error}", file=sys.stderr, flush=True)
                if isinstance(e, torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()
        db.execute("INSERT OR REPLACE INTO scores VALUES (?,?,?,?,?)", (row.pair_id, status, yes, no, error))
        db.commit()
        if (i + 1) % 50 == 0:
            print(f"Processed {i + 1}/{len(df)}", flush=True)
    score_df = pd.read_sql_query("SELECT * FROM scores", db)
    db.close()
    result = df.merge(score_df, how="left", on="pair_id", validate="one_to_one")
    denom = pd.to_numeric(result.yes) + pd.to_numeric(result.no)
    result["score_yes_vs_no"] = pd.to_numeric(result.yes) / denom.replace(0, float("nan"))
    result.to_csv(a.out_dir / "predictions.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    (a.out_dir / "inference_manifest.json").write_text(json.dumps({**signature, "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0), "data_dir": os.environ["DATA_DIR"],
        "home_dir": os.environ["HOME_DIR"], "status_counts": result.status.value_counts().to_dict()}, indent=2) + "\n")
    print(result.status.value_counts().to_string())


if __name__ == "__main__":
    main()
