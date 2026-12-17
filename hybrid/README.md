# ROBOKOP ProCyon / KG / sequence hybrid

## Current status

As of 2026-12-13, this is a prepared and tested workflow, not a finished production model. The original ProCyon job 13109815 is pending. Its latest scheduler estimate was December 16, 2026 at 19:10 Eastern, which is only an estimate. Full ProCyon scoring for held-out data (13128979) and training data (13125011) wait for job 13109815 to succeed. The held-out scoring job explicitly sets BENCH_MODE=full. A prior job can itself be either smoke or full depending on its exported environment; its submission did not record the mode in the command line.

The ProCyon inference program processes one pair at a time and stores per-pair progress in SQLite. Its Slurm jobs have a 24-hour wall limit. The training set has 1,197,886 pairs, so a run could time out before its final predictions.csv is written. A timed-out job does not satisfy an afterok dependency. Resubmit the relevant scoring job with the same input and output paths to resume the SQLite database, then submit a new hybrid job with dependencies on the successful replacement job IDs. Do not assume the existing hybrid job will repair a failed dependency.

The grouped split was produced by job 13128382. KG score jobs 13128646 (fold0), 13128647 (fold1), and 13128648 (hybrid validation) are queued. The hybrid job is 13129015, waiting for all three KG jobs and both ProCyon scoring jobs. If successful, its output directory will be /users/c/l/cleber/procyon/runs/robokop_hybrid_consensus_13129015. That directory does not exist until the job starts. Check the scheduler and logs before interpreting results:

    squeue -u cleber
    sacct -j 13109815,13125011,13128979,13128646,13128647,13128648,13129015 --format=JobID,JobName,State,Elapsed,ExitCode

Logs are hybrid-kg-*-JOBID.out/.err, hybrid-procyon-train-JOBID.out/.err, hybrid-train-JOBID.out/.err, and /users/c/l/cleber/robokop_human_v2/slurm-procyon-human-JOBID.out/.err. ProCyon outputs are /users/c/l/cleber/procyon/runs/robokop_human_v2/train/inference/ and /users/c/l/cleber/procyon/runs/robokop_human_v2/full/inference/.

## Design and testing

The hybrid combines the ProCyon yes-vs-no score, the KG-MLP score, pair type, and canonical protein sequence features. Features use amino-acid and adjacent-dipeptide frequencies across each full sequence, plus length and unknown-residue fraction; this is a lossy representation and does not preserve full sequence order. For protein-protein pairs, the sequence representation is symmetric in the two endpoints. Missing scores and sequences have flags. Where a protein maps to multiple canonical accessions without an existing ProCyon-selected accession, the model averages candidate feature vectors and flags ambiguity; where ProCyon selected an accession, it uses that accession and flags multiple candidates.

The heldout.csv pairs are reserved for final evaluation. The training data was grouped by mapped protein accession and unordered protein-protein pair, then split into 958,988 hybrid-fit and 238,898 hybrid-validation rows. Out-of-fold KG predictions for hybrid-fit pairs are produced by models that did not train on their target group. A separate KG model trained on hybrid-fit rows supplies the hybrid-validation KG inputs. The original KG held-out scores are used for final evaluation. Non-protein aliases are not collapsed by this split script; the earlier dataset preparation performed additional alias overlap checks. ProCyon pretraining overlap with benchmark links is unknown. The sampled negative labels are unobserved links, not verified negatives.

Synthetic integration job 13126590 completed successfully and exercised the split, out-of-fold scores, missing inputs, and hybrid training. Follow-up synthetic job 13128202 completed successfully and tested multiple candidate canonical sequences. These tests do not establish real-data model performance.

## Canonical sequence source and coverage

Human canonical FASTA was downloaded from UniProtKB as release 2026_04, with response headers, download time, and SHA-256 in /users/c/l/cleber/procyon/runs/robokop_hybrid_preparation/uniprot_canonical/. The expanded mapping uses benchmark-provided aliases and node-normalizer cache, prefers the ProCyon accession where available, and records all other candidate accessions in /users/c/l/cleber/procyon/runs/robokop_hybrid_preparation/canonical_mapping/.

Coverage audit 13128665 found sequence features for all required protein endpoints in 299,337 of 299,470 held-out pairs; 133 pairs have at least one missing protein sequence. At least 17,266 held-out pairs involve one or more previously unresolved multi-accession proteins; candidate feature vectors for those proteins are averaged and flagged. Some additional ProCyon-preferred proteins also have multiple UniProt candidates and are flagged. No sequence is invented for an unresolved node. See feature_coverage.json and canonical_protein_mapping.csv for details.

## Principal files

- build_oof_kg.py: grouped splits and out-of-fold DistMult MLP score generation.
- train_hybrid.py: consensus MLP training, prediction, metrics, saved model and provenance.
- score_procyon_train.sbatch: resumable ProCyon scoring for training pairs.
- submit_hybrid.sbatch: hybrid training command and expected input files.
- expand_canonical_mapping.py and audit_feature_coverage.py: sequence mapping and coverage.

The final results, once completed, include train_fit_predictions.csv (in-sample hybrid scores), validation_predictions.csv, heldout_predictions.csv, metrics.csv, training_history.csv, hybrid_mlp.pt, sequence_features.npz, sequence_node_index.csv, and manifest.json.


## Additional reporting and provenance

Synthetic job 13129338 also completed successfully after adding fold-provenance validation, sequence-ambiguity flags, and matched comparisons. The final hybrid run will write comparison_metrics.csv, comparing the hybrid, KG MLP, and ProCyon on the same actually scored held-out pairs, as well as the fully available-modality subset. metrics.csv also separates held-out pairs by complete versus partial modalities.

DistMult was selected in the earlier KG benchmark using a validation split drawn from the overall training file, before this hybrid split was created. Thus the hybrid validation set is not independent of that earlier model-family selection; final held-out pairs were excluded from both selections. External ProCyon pretraining exposure remains unknown.
