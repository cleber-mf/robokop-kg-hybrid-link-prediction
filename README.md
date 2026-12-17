# ROBOKOP KG embeddings and hybrid link prediction

Code for extracting and scoring ROBOKOP protein-centered pairs, comparing knowledge graph (KG) embedding models, and training an MLP that combines KG predictions, ProCyon predictions, and canonical protein sequence features. The work was run on UNC Longleaf.

## Workflow

1. Extract human protein–protein, protein–drug, and protein–disease pairs from ROBOKOP and prepare pair-disjoint training and held-out sets.
2. Train and compare TransE, DistMult, and RotatE embeddings on a partition of the supplied training-pair graph. Fit an MLP using frozen embeddings and select a model by validation average precision.
3. Score prepared train and held-out pairs with a separately installed ProCyon checkpoint. The scoring script stores per-pair progress in SQLite and can resume the same input and configuration.
4. Build group-aware out-of-fold DistMult MLP scores for hybrid fitting, obtain canonical UniProt protein sequences, and fit a second MLP using KG scores, ProCyon yes-versus-no scores, pair type, and sequence-derived features.
5. Evaluate binary link predictions on the held-out set and compare methods on the same successfully scored pairs.

## Files

| Directory | Contents |
| --- | --- |
| `kg/` | KG training and model comparison, including `run_mlp_cpu.py`; validation and held-out reporting; historical Slurm scripts |
| `hybrid/` | Grouped splits, out-of-fold KG predictions, sequence mapping and coverage, hybrid training and synthetic smoke checks |
| `procyon_scoring/` | ROBOKOP pair extraction and preparation, resumable ProCyon scoring, benchmark analysis, and Slurm examples |

The code was copied from the Longleaf workflow. `hybrid/build_oof_kg.py` and `hybrid/train_hybrid.py` have been adjusted to locate the local `kg/` directory. The original component READMEs and Slurm scripts are retained as historical run records: they contain cluster-specific paths, settings, and job IDs and must be adapted before reuse. In particular, avoid using the historical status statements as current job status.

## Inputs and environment

The source data, trained checkpoints, generated predictions, ProCyon code and model weights, UniProt FASTA, caches, and credentials are **not included**. Obtain them separately, respecting their terms of use. Never commit `.env` files or credentials. The repository does not bundle third-party ProCyon code; install it separately following the [ProCyon project](https://github.com/mims-harvard/ProCyon) instructions, with compatible checkpoint and data assets. Its inference script requires a CUDA GPU supporting bfloat16.

KG and hybrid code require Python, PyTorch, NumPy, pandas, and scikit-learn. Benchmark plots use Matplotlib. `requirements.txt` is an unpinned list of direct dependencies, not a verified lockfile; select compatible versions for your environment and ProCyon installation.

The KG script reads `train.csv` and `heldout.csv` from a directory; required columns are validated by `kg/run_mlp_cpu.py`. For example:

```bash
python kg/run_mlp_cpu.py --data /path/to/pairs --out /path/to/new/kg_run
```

The output directory must not already exist. For hybrid inputs and commands, review the arguments in `hybrid/build_oof_kg.py`, `hybrid/train_hybrid.py`, and `hybrid/submit_hybrid.sbatch`. Edit the historical Slurm paths, environment activation, partitions, QoS, and resource limits for your system before submitting jobs. Training the hybrid requires completed KG fold predictions, matched ProCyon train and held-out prediction files, a canonical accession mapping, and a canonical FASTA.

## Interpretation and validation

The KG graph is built from the supplied pair dataset, with pair types as relations; it is not the full ROBOKOP knowledge graph. Held-out pairs do not enter KG training, although entities may occur in both splits. Missing graph endpoints use zero-vector fallback and flags. Negative labels are sampled unobserved links rather than experimentally verified negatives; scores should not be interpreted as calibrated probabilities of biological truth. The hybrid sequence representation uses amino-acid and dipeptide frequencies, sequence length, and unknown-residue fraction; it does not preserve complete sequence order. ProCyon pretraining overlap with benchmark links is unknown.

The completed KG experiment selected DistMult on validation. The separately scored held-out set had AUROC **0.932** and average precision **0.933** across 299,470 balanced pairs; these are dataset-specific results. The hybrid workflow was prepared and exercised with synthetic checks; this repository does not assert that the production hybrid has finished or provide its held-out results. Historical job numbers, times, and progress in the component READMEs are snapshots, not live status.

## Reproducibility note

Check input provenance and licenses, record package versions and model hashes, and run the smoke checks before full production. The Longleaf result snapshots are not bundled here. Recreate them using the source inputs and scripts, then validate coverage, split provenance, and matched-subset comparisons before interpreting metrics.
