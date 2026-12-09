#!/usr/bin/env bash
# Full pipeline. Outputs go to ../results (never to out/, build/, dist/: those names get wiped on the box).
# Usage: bash code/run_all.sh            (MiniLM reranker only)
#        WITH_BGE_RERANKER=1 bash code/run_all.sh   (also the optional bge-reranker-base step, SciFact only)
#        REUSE_EMB=1 ...   reuse data/<ds>_bge_small.npy if present (a fixed 512-doc sample is re-encoded and checked)
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 THREADS=3 HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
mkdir -p ../results ../logs
WT=../results/wall_times.tsv
step() { local name=$1; shift; local t0=$(date +%s); "$@" 2>&1 | tee "../logs/${name}.log"; echo -e "${name}\t$(( $(date +%s) - t0 ))" >> "$WT"; }
bash fetch_data.sh | tee ../results/data_sha256.txt
for ds in scifact nfcorpus; do step "retrieve_${ds}" python retrieve.py "$ds"; done
for ds in scifact nfcorpus; do step "rerank_${ds}_minilm" python rerank.py "$ds"; done
if [ "${WITH_BGE_RERANKER:-0}" = "1" ]; then step rerank_scifact_bge_base python rerank.py scifact BAAI/bge-reranker-base 50 rrf; fi
python - <<'PY'
import json
d = {}
for line in open("../results/wall_times.tsv"):
    k, v = line.split("\t"); d[k] = int(v)
json.dump(d, open("../results/wall_times.json", "w"), indent=1)
PY
step analyze python analyze.py
step charts python charts.py
step tables python tables.py
