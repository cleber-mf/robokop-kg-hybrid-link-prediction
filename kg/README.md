# ROBOKOP KG embeddings + MLP

Data: /users/c/l/cleber/robokop_focused_protein_pairs/human_v2/{train,heldout}.csv.
Original extraction audit has seed 20261210 and unobserved graph pairs as zeros.
Train/heldout pairs are disjoint, while entities can recur in each split.

The pipeline splits the provided training pairs into 50% embedding fitting,
40% MLP fitting, and 10% validation, stratified by pair type and label.
Embedding models use the provided positive and sampled unobserved pair labels
with the three pair types as relations; they do not use a full ROBOKOP KG.
The MLP uses frozen entity vectors, symmetric PPI features, and endpoint
masking. Models are selected by average precision on validation, not heldout.

A zero vector and a missingness indicator are used for an endpoint absent from
the embedding-fitting partition. Those rows are flagged in the prediction file;
the zero is a fallback, not an embedding learned specifically for that entity.
The report separates fallback and graph-covered heldout performance. Scores are
not calibrated probabilities of biological truth; zero labels denote sampled
unobserved graph links, not proven negatives. No claim is made of independence
from the pretraining data of ProCyon-Full.

Jobs: GPU smoke 13117536; model training 13117984 after successful smoke;
mapped-subset report 13118299 after successful model training. Check with:
  squeue -j 13117536,13117984,13118299
  sacct -j 13117984 --format=JobID,State,Elapsed,MaxRSS,ExitCode
Output path: /users/c/l/cleber/procyon/runs/robokop_kg_mlp_13117984

Expected results after success:
  heldout_predictions.csv: pair IDs, labels, scores, 0.5 predictions, coverage.
  metrics.csv: MLP-training, validation, heldout and covered/fallback statistics.
  metrics_procyon_mapped.csv: model statistics on ProCyon-eligible mapped pairs.
  heldout_predictions_with_procyon_mapping.csv: prediction plus eligibility.
  entity_mapping.csv and entity_embeddings.npy: row-aligned learned vectors.
  heldout_embedding_indices.npz: pair-aligned row indices; -1 means unavailable.
  TransE/, DistMult/, RotatE/: model checkpoints and learning histories.
  manifest.json: inputs' SHA-256, validation selection, parameters and coverage.

Eligibility is not proof of successful ProCyon inference. A direct comparison
requires joining the KG predictions to the pairs ProCyon actually scored and
calculating metrics for the common rows. The separately queued ProCyon job is
13109815; verify its outputs and states before comparing.
CPU full run: Slurm job 13118673; output /users/c/l/cleber/procyon/runs/robokop_kg_mlp_cpu_13118673. The mapped-subset report is job 13118678 and runs after successful completion. Logs are slurm-kg-cpu-13118673.out and .err in this directory. CPU and GPU runs use separate result directories and the same settings. A full job must complete before its held-out outputs are available.GPU smoke 13117536 completed successfully. Full GPU job 13117984 is a backup scheduled only if CPU job 13118673 fails; its reporting job 13118299 follows it.
