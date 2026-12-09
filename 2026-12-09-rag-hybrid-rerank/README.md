# Hybrid BM25 + vectors vs pure vector search, and when a reranker is worth its latency

**Question.** On public BEIR retrieval sets, does hybrid BM25 + dense retrieval beat pure dense (vector) retrieval, and when is a cross-encoder reranker worth the latency it adds on a CPU?

The design and the comparisons were written down before any counted run (`design.md`, 2026-11-18). Counted runs: 2026-12-02/03. Independent review: `REVIEW.md` (2026-12-09). Full write-up with every table: `results.md`.

## Setup

- **Data.** BEIR SciFact (5,183 docs, 300 test queries; train split used for tuning) and NFCorpus (3,633 docs, 323 test queries, graded qrels; dev split used for tuning). The data is downloaded by `code/fetch_data.sh` from the BEIR mirror and is not copied into this repo. Check the BEIR project for each dataset's licence. Expected `corpus.jsonl` sha256 values are in `results/data_sha256.txt`.
- **Systems.** BM25 (bm25s, k1 = 1.2, b = 0.75, stemming + stopwords). Dense: bge-small-en-v1.5 (quantized ONNX via fastembed), exact cosine search. Hybrid RRF (k = 60, BM25 top-100 + dense top-100). Hybrid weighted (min-max, alpha tuned on train/dev only). Reranker: ms-marco-MiniLM-L-6-v2 cross-encoder over the top 100 (and top 50) of BM25, dense and hybrid.
- **Stats.** nDCG@10 is the primary metric (also Recall@10, Recall@100, MRR@10). 10,000 bootstrap resamples of queries, paired bootstrap for every comparison. A result counts as "better" only if the paired 95% CI excludes 0.
- **Hardware.** CPU only, 3 threads, on a shared 8-core Linux box. Python 3.13.5. Cost: $0, no API calls.

## Reproduce

```bash
python3.13 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
bash code/run_all.sh        # downloads SciFact + NFCorpus (code/fetch_data.sh), the models via fastembed, then runs everything
```

- `run_all.sh` runs retrieval, reranking, analysis, charts and tables, writing to `results/` and `logs/`. The retrieval steps take minutes. The reranker steps are slow on a CPU: they took 5.5 h (SciFact) and 16.1 h (NFCorpus) on the shared box (see caveats).
- `WITH_BGE_RERANKER=1 bash code/run_all.sh` also runs the optional bge-reranker-base step. It was **not** run for the published results.
- The per-query run files (`results/runs/`, ~31 MB) and cached cross-encoder scores (`results/ce_scores/`) are not in the repo because of their size. `run_all.sh` regenerates them. `code/analyze.py`, `code/verify.py` and `code/charts.py` need them. `code/holm.py` and `code/results_md_tables.py` only read `results/results.json`, so they run straight from a clone.

## Results (test splits, nDCG@10, mean [95% bootstrap CI])

| System | SciFact (n = 300) | NFCorpus (n = 323) |
|---|---|---|
| BM25 | 0.679 [0.634, 0.723] | 0.318 [0.285, 0.353] |
| Dense (bge-small) | 0.713 [0.668, 0.755] | 0.344 [0.310, 0.379] |
| Hybrid RRF | 0.724 [0.681, 0.765] | 0.361 [0.327, 0.397] |
| Hybrid weighted (alpha tuned on train/dev) | 0.734 [0.690, 0.775] | 0.361 [0.326, 0.396] |
| BM25 + rerank@100 | 0.688 [0.642, 0.732] | 0.350 [0.316, 0.386] |
| Dense + rerank@100 | 0.695 [0.650, 0.739] | 0.349 [0.315, 0.383] |
| Hybrid RRF + rerank@50 | 0.697 [0.652, 0.740] | 0.357 [0.323, 0.391] |
| Hybrid RRF + rerank@100 | 0.687 [0.640, 0.731] | 0.352 [0.318, 0.387] |

Pre-registered comparisons (paired nDCG@10 difference [95% CI]):

| Hypothesis | SciFact | NFCorpus | Verdict |
|---|---|---|---|
| H1 hybrid RRF vs dense | +0.0115 [-0.0107, +0.0341] | +0.0177 [+0.0044, +0.0317] | Better on NFCorpus only |
| H2 hybrid + rerank@100 vs hybrid | -0.0373 [-0.0664, -0.0088] | -0.0091 [-0.0234, +0.0048] | Worse on SciFact, no detectable difference on NFCorpus |
| H3a dense + rerank@100 vs dense | -0.0173 [-0.0449, +0.0105] | +0.0052 [-0.0112, +0.0215] | No detectable difference |
| H3b BM25 + rerank@100 vs BM25 | +0.0089 [-0.0191, +0.0368] | +0.0319 [+0.0186, +0.0467] | Better on NFCorpus only |
| H4 hybrid rerank@50 vs rerank@100 | +0.0097 [+0.0036, +0.0164] | +0.0044 [+0.0015, +0.0075] | Top-50 better on both |
| (secondary) hybrid RRF vs BM25 | +0.0451 [+0.0247, +0.0656] | +0.0430 [+0.0289, +0.0588] | Hybrid better on both |

Latency per query (p50, ms, one query at a time, 3 threads):

| Pipeline | SciFact | NFCorpus |
|---|---|---|
| BM25 | 0.9 | 0.7 |
| Dense (query encode + exact search) | 6.7 | 3.6 |
| Hybrid RRF | 7.8 | 4.4 |
| Hybrid RRF + rerank@50 | 2,364.5 | 2,579.3 |
| Hybrid RRF + rerank@100 | 4,733.7 | 5,057.6 |

**In short**

- Hybrid RRF beat BM25 on both datasets and beat dense on NFCorpus only. Its mean was never below either retriever alone, and it cost about 1 ms more than dense.
- The MiniLM cross-encoder never improved the hybrid pipeline's nDCG@10. It made it worse on SciFact and added about 2.4 s (top-50) to 4.7-5.1 s (top-100) per query on 3 CPU threads. It did help the weakest first stage (BM25 on NFCorpus, +0.032).
- If you rerank, top-50 beat top-100 on both datasets at about half the latency.
- Sanity check: BM25 + this cross-encoder matches the BEIR paper (0.688 / 0.350), and dense is within 0.001 of the MTEB leaderboard values for bge-small-en-v1.5 (`results.md` section 7).

Charts: `results/charts/ndcg10_bars.png`, `results/charts/latency_vs_ndcg.png`, `results/charts/per_query_deltas.png`.

## Caveats (read these before quoting a number)

- **Multiple comparisons.** No correction was pre-registered. `code/holm.py` -> `results/holm.txt` adds Holm. With Holm over the 5 primary tests per dataset, every better/worse verdict above survives. Pooled over all 10 primary tests, only H4 (both datasets) and H3b NFCorpus survive. **The SciFact reranker loss (H2, p = 0.009) and the NFCorpus hybrid-vs-dense win (H1, p = 0.007) fall just short.** Read those two as likely, not settled.
- **One small reranker.** Only ms-marco-MiniLM-L-6-v2, trained on MS MARCO web queries, was tested. The optional bge-reranker-base run was skipped because of the wall-time overrun. This study says nothing about larger or domain-tuned rerankers. Why the reranker hurt on SciFact was not tested. Domain mismatch is a guess, and the same model slightly raised BM25 on SciFact here and in the BEIR paper.
- **Two datasets.** Both are small and scientific/biomedical (300 and 323 test queries), with whole short documents and no chunking. One-dataset results are labelled as such and should not be generalised.
- **Wall time overran badly.** The budget was about 1.5 h. The run took about 21.7 h (78,006 s), almost all in the rerank steps, and roughly 70,000 s of that is unexplained. The most likely cause is contention from other jobs on the shared box, but it was not diagnosed. Quality metrics are deterministic and unaffected. Latency is affected.
- **Latency is box-specific.** CPU-only, shared, loaded machine. NFCorpus rerank p95 and means are noisy (single queries up to 241 s), so use p50. The depth-50 pass always ran before the depth-100 pass, so box-load drift is confounded with depth in the latency numbers (not in quality). The ratio between stages carries over to other machines better than the absolute ms.
- **Design details.** Rerank@50 reuses the depth-100 pointwise scores (by design). The weighted-fusion alpha was tuned on train/dev only. The test-set alpha sweep in `results.md` is optimistic and is not a result. The bucket analysis has a built-in ceiling/floor effect (`results.md` section 9).

## Files

```
README.md            this file
design.md            pre-registered design (written before the counted runs)
results.md           full results, deviations from the design, caveats
REVIEW.md            independent review: re-runs, number tracing, fixes
requirements.txt     pinned versions
code/                fetch_data.sh, run_all.sh, retrieve.py, rerank.py, analyze.py, metrics.py,
                     tables.py, charts.py, verify.py, holm.py, results_md_tables.py, common.py
results/             results.json (all metrics, CIs, paired tests), tables, holm.txt, verify.txt,
                     per-dataset retrieve/rerank summaries, wall times, charts/
logs/, run_all_2026-12-02.log   logs from the counted run
```

Code and text: MIT (see the repo `LICENSE`).
