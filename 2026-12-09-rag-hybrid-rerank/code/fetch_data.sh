#!/usr/bin/env bash
set -euo pipefail
mkdir -p "$(dirname "$0")/../data"
cd "$(dirname "$0")/../data"
for d in scifact nfcorpus; do
  [ -f "$d/corpus.jsonl" ] && continue
  curl -sSL -o "$d.zip" "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/$d.zip"
  unzip -q -o "$d.zip" && rm "$d.zip"
done
sha256sum scifact/corpus.jsonl nfcorpus/corpus.jsonl
