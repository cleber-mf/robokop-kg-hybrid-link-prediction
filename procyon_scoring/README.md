# Human ROBOKOP pairs and ProCyon-Full benchmark, v2

This is a new, separate workflow. It does not overwrite the old extraction or
benchmark directories. It produces human protein–drug, protein–disease/phenotype,
and protein–protein pairs, validates both splits, maps proteins to the actual
ProCyon-Instruct index, and selects a balanced technical smoke test.

## Data policy

* Protein endpoints: `biolink:Gene`, `biolink:Protein`, `biolink:GeneOrProtein`,
  or ROBOKOP's equivalent `biolink:GeneOrGeneProduct`. Each protein endpoint
  must have explicit human evidence (`taxon` or `in_taxon` is `NCBITaxon:9606`),
  no conflicting taxon property, a recognized gene/protein identifier, and no
  conflicting explicit chemical/disease/mixture label. Two known misclassified
  mixtures (MESH:C001816 and MESH:C014118) are explicitly rejected too.
* Drug partners: `Drug`, `SmallMolecule`, or `ChemicalEntity`. Disease partners:
  `DiseaseOrPhenotypicFeature`, `Disease`, or `PhenotypicFeature`. Drug/chemical
  mixture labels and the two known mixture IDs are excluded as partners too.
  Other mixtures that lack a mixture label cannot be guaranteed to be detected.
  Human filtering applies to protein endpoints, not to chemicals or diseases.
* Allowed positive predicates: protein–protein uses `directly_physically_interacts_with`
  and `physically_interacts_with`; protein–drug additionally uses `target_for`;
  protein–disease uses `causes`, `contributes_to`, `disease_has_basis_in`, and
  `predisposes_to_condition`. The latter are specific disease associations, not
  necessarily physical interactions. Broad `related_to` and similar predicates
  do not count as positives. This restrictive list may omit many disease links.
* A sampled zero means no edge **of any predicate in either direction** was
  found between the recorded aliases in the graph consulted during extraction.
  This is an unobserved pair, not proof of no interaction. Positives and zeros
  are sampled 1:1 by default, so performance depends on this sampling policy.
* PPI pairs are unordered. Pairs are split, not proteins: the same protein may
  occur in both splits. ROBOKOP's equivalent identifiers are grouped before
  the split. Preparation checks for duplicate pairs again using both ROBOKOP
  aliases and mapped UniProt accessions, and stops on overlaps or conflicts.
  It preserves both original sets; it does not reassign rows across them.
* A unique UniProt accession must occur in the local ProCyon protein index.
  ROBOKOP equivalent IDs and Node Normalizer are both consulted. Multiple
  indexed accessions are marked ambiguous, not arbitrarily selected. Each PPI
  needs **both** proteins mapped. `mapping_coverage.csv` reports missing data.
* The split cannot establish independence from ProCyon's pretraining data.
  Training/held-out pairs might already have appeared in ProCyon-Instruct or
  underlying public databases. Investigate this before claiming generalization
  to truly unseen interactions. The model itself is frozen here, not trained on
  the ROBOKOP training split.
* For a future KG embedding model, remove **all** edges for held-out pairs and
  their aliases, including other predicates and directions, before learning
  embeddings. `heldout_positive_edges_to_remove_from_kg.csv` contains the
  selected positive edges only and is **not** a complete removal list.

## Transfer and run

The package is a zip containing the directory `robokop_human_v2`. From a local
Mac terminal, transfer the zip to the same Longleaf account you normally use:

```bash
scp /path/to/robokop_human_v2.zip cleber@longleaf.unc.edu:/users/c/l/cleber/
```

On Longleaf:

```bash
cd /users/c/l/cleber
unzip robokop_human_v2.zip
cd /users/c/l/cleber/robokop_human_v2
sbatch submit_extract.sbatch
```

The extraction uses the existing environment
`/nas/longleaf/home/cleber/conda-envs/robokop-proteome` and writes to
`/users/c/l/cleber/robokop_focused_protein_pairs/human_v2`. It needs access to
the public ROBOKOP endpoint from a compute node. Network/API performance and
dataset size determine runtime; a complete real run has not been timed.
Individual protein-query batches are checkpointed in SQLite. A resumed run
requires the same output directory and matching metadata; it recomputes the
final negative sampling and split stage. Do not run two jobs on the same
output directory concurrently. A release metadata hash is recorded, but is
not proof the remote graph stayed unchanged throughout the run.

After the extraction job finishes **successfully**, run preparation:

```bash
cd /users/c/l/cleber/robokop_human_v2
sbatch submit_prepare.sbatch
```

This checks `train.csv` and `heldout.csv`, calls the public Node Normalizer, and
creates these files under `/users/c/l/cleber/procyon/runs/robokop_human_v2`:

* `prepare/train_prepared.csv`, `prepare/heldout_prepared.csv`
* `prepare/protein_mapping.csv`, `prepare/mapping_coverage.csv`
* `prepare/preparation.json` and a resumable Node Normalizer cache
* `smoke/smoke_input.csv`, a reproducible selection from mapped held-out rows.

The selector requires at least one mapped positive and negative for each pair
type (six minimum); if a group is absent it stops and reports which group.
The default target is 10 examples, if 10 mapped examples are available.
Review coverage, the extraction `audit.json`, and any errors before proceeding.

Run the short GPU check:

```bash
cd /users/c/l/cleber/robokop_human_v2
sbatch submit_predict.sbatch
```

The smoke outputs are in `smoke/inference/predictions.csv` and
`smoke/inference/inference_manifest.json`. Look at `status` and `error` for
every row. Successful predictions have `status=scored`; investigate any other
status before submitting the full run. The smoke subset is for technical
testing only and is not an independent validation set.

Only after the smoke test works:

```bash
cd /users/c/l/cleber/robokop_human_v2
BENCH_MODE=full sbatch submit_predict.sbatch
```

Full predictions go under `full/inference`, and figures, per-type metrics and
coverage reports under `full/analysis`. Scores are conditional yes/(yes+no),
not calibrated probabilities. The default fixed decision threshold is 0.5.
Protein–protein QA uses ProCyon's experimental-interaction template with two
protein inputs and zero worked examples; drug and disease QA use the existing
templates with one positive and one negative example. Drug/disease partner
names are passed as text; this is not a molecular-structure or KG-embedding
benchmark. Prompt differences and model pretraining overlap affect interpretation.

Watch any job from the submission directory, using the actual job ID:

```bash
squeue -u cleber
sacct -j JOBID --format=JobID,JobName%25,State%20,ReqMem,MaxRSS,Elapsed,ExitCode
ls -lt slurm-*.out slurm-*.err | head
tail -n 40 slurm-robokop-human-JOBID.err
```

`.out` contains normal progress; `.err` contains warnings and errors. Submission
defaults can be overridden with `ROBO_RUN_DIR`, `BENCH_OUT`, `ROBO_CONDA_ENV`,
`PROCYON_DIR`, `PROCYON_ENV`, `PROCYON_DATA`, and `PROCYON_CHECKPOINT`.
Use a fresh directory for a different data release or filtering policy. Never
mix files from old and new versions. The full GPU job has not been tested on
your Longleaf installation; resources are starting requests, not guarantees.
