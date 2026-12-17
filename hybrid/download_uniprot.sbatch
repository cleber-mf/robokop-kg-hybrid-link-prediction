#!/usr/bin/env bash
#SBATCH --job-name=hybrid-uniprot-canonical
#SBATCH --partition=general
#SBATCH --qos=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:45:00
#SBATCH --output=uniprot-%j.out
#SBATCH --error=uniprot-%j.err
set -euo pipefail
out=/users/c/l/cleber/procyon/runs/robokop_hybrid_preparation/uniprot_canonical
mkdir -p "$out"
test ! -e "$out/human_canonical.fasta" || { echo 'canonical FASTA already exists; preserve previous release' >&2; exit 1; }
curl --fail --location --silent --show-error --retry 2 --max-time 2400 --get --data-urlencode 'query=(organism_id:9606)' --data-urlencode 'format=fasta' --dump-header "$out/response_headers.tmp" --output "$out/human_canonical.fasta.tmp" 'https://rest.uniprot.org/uniprotkb/stream'
test -s "$out/human_canonical.fasta.tmp"
head -c 1 "$out/human_canonical.fasta.tmp" | grep -q '>'
mv "$out/human_canonical.fasta.tmp" "$out/human_canonical.fasta"
mv "$out/response_headers.tmp" "$out/response_headers.txt"
sha256sum "$out/human_canonical.fasta" > "$out/human_canonical.sha256"
date -u '+%Y-%m-%dT%H:%M:%SZ' > "$out/downloaded_utc.txt"
grep -ci '^>' "$out/human_canonical.fasta"
