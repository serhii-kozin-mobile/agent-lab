# Design (pre-registered 2026-11-18 ~09:50 CET, before any counted run)

Study R2 of /workspace/lab/research_agenda.md, slug `rag-hybrid-rerank`.
Question: on public BEIR retrieval sets, does hybrid BM25 + dense retrieval beat pure dense (vector) retrieval, and when is a cross-encoder reranker worth the latency it adds on a CPU?

Before this file was written, only a load/speed smoke test ran (64 dummy docs through bge-small, 100 dummy pairs through the MiniLM cross-encoder; `out/smoke/smoke1.log`). No retrieval metric was computed before this file. Nothing from the smoke test is counted.

## Data (public, free)
- **SciFact** (BEIR): 5,183 abstracts, 300 test queries with qrels (binary). Train split: 809 queries with qrels, used only to tune the fusion weight.
- **NFCorpus** (BEIR): 3,633 docs, 323 test queries with graded qrels (1, 2). Dev split (324 queries) used only to tune the fusion weight.
- Source: https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{scifact,nfcorpus}.zip (downloaded by `code/fetch_data.sh`, sha256 of corpus.jsonl recorded in results.json).
- Document text = `title + " " + text` for every retriever and the reranker. Test queries with no positive qrel are dropped (none expected).

## Retrievers (all local CPU, 3 threads)
1. **BM25**: `bm25s` 0.3.16, Lucene variant, k1=1.2, b=0.75 (BEIR's Elasticsearch defaults), English stopwords, PyStemmer English stemmer. Top-100.
2. **Dense**: `BAAI/bge-small-en-v1.5` via fastembed 0.9.1 ONNX (the cached `Qdrant/bge-small-en-v1.5-onnx-Q` build, i.e. a quantized export; noted as a caveat), max 512 tokens, batch 32, 3 threads. Queries get the BGE retrieval instruction "Represent this sentence for searching relevant passages: ". Exact cosine search with numpy (no ANN, so no ANN recall loss). Top-100.
3. **Hybrid RRF**: reciprocal rank fusion of BM25 top-100 and dense top-100, k=60, equal weights. Top-100. (Primary hybrid.)
4. **Hybrid weighted (secondary)**: per-query min-max normalised scores over each top-100 list (a doc missing from a list gets 0 for it), score = a*dense + (1-a)*bm25. `a` chosen on the train (SciFact) / dev (NFCorpus) split from {0.0, 0.1, ..., 1.0} by nDCG@10, then frozen for test. The test-set sweep is also reported, labelled "tuned on test = optimistic, not a result".
5. **Rerank**: cross-encoder `Xenova/ms-marco-MiniLM-L-6-v2` (fastembed TextCrossEncoder, ONNX, 3 threads) over the top-100 of BM25, dense and hybrid-RRF. Rerank of top-50 = the same pointwise scores over the first 50 candidates. Primary pipeline: hybrid RRF + rerank top-100.
6. **Optional (only if wall time allows, decided after the primary runs)**: `BAAI/bge-reranker-base` on hybrid-RRF top-50 for SciFact only.

## Metrics
- nDCG@10 (linear gain = qrel grade, as in trec_eval/pytrec_eval, which BEIR uses), Recall@10, Recall@100 (share of positive docs found), MRR@10.
- Per-query bootstrap 95% CI (10,000 resamples of queries, percentile, seed 0) for each system's mean.
- Paired bootstrap of per-query differences (same resampled queries) for the pre-registered comparisons below.
- Per-query wins / losses / ties (|diff| < 1e-9 is a tie) on nDCG@10.
- Latency per query, measured one query at a time (not batched): BM25 search, dense query encode + search, fusion, and rerank of 50 and of 100 candidates (separate timed passes over every test query of hybrid-RRF candidates). p50 and p95 in ms. Box load average logged; the box is shared, so latency is indicative.
- Index time: BM25 indexing time; dense corpus encode time (docs/s). Peak RSS per process (`resource.getrusage` ru_maxrss).

## Pre-registered comparisons (per dataset, primary metric nDCG@10)
- H1: hybrid RRF vs dense.
- H2: hybrid RRF + rerank@100 vs hybrid RRF (rerank vs no rerank).
- H3: dense + rerank@100 vs dense; BM25 + rerank@100 vs BM25.
- H4: rerank@50 vs rerank@100 on hybrid candidates (does the extra latency buy anything?).
- Secondary: weighted fusion (train/dev-tuned a) vs RRF; hybrid vs BM25.
A difference is called "better" only if the paired 95% CI excludes 0 on that dataset; otherwise "no detectable difference at this n". Claims that hold on both datasets are called general; one-dataset results are labelled as such. No multiple-testing correction beyond that (descriptive study); stated in the README.

## Where it helps / hurts (descriptive)
- Per-query nDCG@10 deltas, histogram; list worst losses for hybrid and rerank with query text.
- Bucket queries by which first stage was better (BM25 > dense, dense > BM25, tie) and report the hybrid and rerank gain in each bucket.
- Rerank gain vs the first-stage nDCG@10 of that query.

## Sanity check against published numbers
Compare BM25 and bge-small nDCG@10 to the BEIR paper (Thakur et al. 2021) and the bge-small-en-v1.5 MTEB numbers, with URLs verified on the web. This is a sanity check only (different BM25 implementation, quantized ONNX model).

## Budget
Target total wall time under ~1.5 h. Memory: one process per dataset step, corpus embeddings in float32 (5,183 x 384 = 8 MB). Threads capped at 3 (ONNX intra-op) and OMP/MKL=3.
