# Peer review: R2 rag-hybrid-rerank (2026-12-09, CET)

Reviewer stance: skeptical, no prior context. Scope: design.md, code/, results/, logs/, results.md, x_thread.md, short_script.md and the Medium draft `medium/drafts/2026-12-10-rag-hybrid-rerank.md`.

## Verdict: ready after fixes

Every fix listed below is in the files. The numbers trace to results files and the scripts reproduce them byte for byte. The pre-registered conclusions hold, with one honest weakening: two of the four "better/worse" verdicts on the primary tests survive Holm per dataset but not when pooled over all 10 primary tests. That is now stated in results.md, the Medium Limits section and thread post 6. Publishing the Medium piece is still blocked on `[REPO LINK]` and the repo README (already listed as to-dos in the draft header and in results.md section 8).

## 1. Re-runs (no model runs)

- `analyze.py`, `tables.py`, `results_md_tables.py`, `verify.py`, `charts.py` were re-run from the saved runs in `results/runs/`. The regenerated `results.json` matched the original in every field except the `generated` timestamp, so I put the original file back. `tables.md`, `main_table_ci.md`, `paired_table.md` and `verify.txt` came out byte-identical. Pre-review copies are in `review_bak/`.
- The section 3 and 4 tables in results.md contain every block of `main_table_ci.md` / `paired_table.md` verbatim (checked by script).
- New: `code/holm.py` writes `results/holm.txt` (Holm correction plus a paired sign-flip permutation test, 20,000 flips, seed 1). It reads results.json only.

## 2. Number tracing

I traced every number in results.md, x_thread.md, short_script.md and the Medium draft against results.json, the rerank/retrieve JSONs, wall_times.json, the logs and verify.txt: system means, CIs, paired diffs, W/L/T, buckets, worst cases, the alpha sweep, latency p50/p95, per-pair cost, RSS, index times and wall time (78,006 s = 21.7 h). All match after rounding. Mismatches found and fixed:

1. results.md section 8.3: the NFCorpus rerank@50 noise line mixed pipeline p50/p95 (2,579 / 5,302 ms) with the rerank-only mean and max. It now gives rerank-only p50/p95 (2,575 / 5,297) and says how they relate to the pipeline figures.
2. results.md section 9: said "~40 paired tests". results.json has 70 (35 per dataset). Fixed.
3. results.md section 7 said dense matched MTEB "to the third decimal". NFCorpus is 0.3436 vs 34.26, a gap of 0.001. The text now says "within 0.001". The Medium draft said "matching", now also "within 0.001".
4. Medium: "Each reranked query took about 4.7 seconds" was the SciFact median presented as general. It now reads 4.7 s SciFact / 5.1 s NFCorpus. The depth latency sentence is labelled SciFact.
5. X post 1: "added 4.7 s per query" became "about 5 s per query (median)", which covers both datasets.

## 3. Statistics

- Bootstrap: 10,000 query resamples with percentile CIs. The paired bootstrap reuses the same resample indices for both systems (correct pairing). A different seed (verify.txt, 12345) moved CI bounds by at most 0.001. A sign-flip permutation test gives the same verdicts (p within about 0.003 of the bootstrap p).
- Sample sizes: 300 / 323 queries. Test queries with no positive qrel are filtered (none dropped).
- Multiple comparisons (main new caveat), from `results/holm.txt`:
  - Holm per dataset (5 primary nDCG@10 tests each): every "better/worse" verdict in section 4 survives.
  - Holm pooled over all 10: only H4 (rerank@50 > @100, both datasets) and H3b NFCorpus (BM25 + rerank) survive. **H2 SciFact (reranker hurts the hybrid, p = 0.009) and H1 NFCorpus (hybrid > dense, p = 0.007) fall just short.**
  - Added to results.md (caveats + bottom line), Medium Limits and X post 6. The secondary "hybrid beats BM25 on both" claim has p < 0.001 and is robust.
  - The secondary SciFact "hybrid+rerank lost to dense+rerank" (p = 0.049, CI upper bound -0.0000) was already flagged as weak.
- Leakage: alpha for the weighted arm is tuned on train (SciFact) / dev (NFCorpus) only. The test sweep is reported as optimistic. Tuning and test splits share no query ids. 2 SciFact and 1 NFCorpus query texts appear in both splits (case-insensitive). That only affects the secondary arm and is negligible; noted in results.md. RRF has no tuned parameter (k = 60 fixed in advance). Depths 50/100 were fixed in advance.
- Overfitting: none beyond the single alpha, and the tuned alpha (0.6) equals the test optimum on SciFact.
- Bucket analysis: the "perfect queries can only go down / zero queries can only go up" pattern is a mechanical ceiling/floor effect of any reordering. I added a caveat that the size of the drop and the (0.5, 1) bucket carry the information, not the sign at the extremes.
- Overreach: none of the texts says "rerankers don't help". All of them limit the claim to one small MS MARCO MiniLM, two biomedical/scientific sets and CPU. Fixes: "tied on SciFact" became "no detectable difference / not clearly" (Medium, X post 3), since a null is not a tie. "which is why" became "which likely explains why" (Medium). In results.md, "likely domain mismatch" is now marked as an untested guess. It also notes that the same model improves BM25 on SciFact in BEIR, so the hypothesis is not obviously right. The Short's opening line ("the results got worse") now says "on one of two benchmarks".

## 4. Code check

- `metrics.py`: nDCG@10 uses linear gain = qrel grade, log2(rank+1) discount, and an ideal DCG built from all judged positives. This matches trec_eval/pytrec_eval as used by BEIR (BEIR does not use 2^rel - 1). Recall uses positives only, MRR@10 the first positive. verify.py re-implements nDCG and gets max |diff| = 0.
- qrels: header skipped, grades parsed as int, queries without positives dropped. NFCorpus grades are {1, 2} and SciFact {1}.
- RRF: 1/(k + rank) with 1-based rank (k = 60), summed over the BM25 and dense top-100 lists. Docs missing from a list get no term (standard). Ties are broken by insertion order, which is deterministic.
- Weighted fusion: `wsum(bm25, dense, a)` gives a*dense + (1-a)*bm25 as documented. The argument names inside the function are confusing but the result is correct. Min-max is per query, and a doc missing from a list gets 0.
- Rerank slicing: candidates = first `depth` docs of the base run, sorted by cached CE score, then the base run's tail is appended, so Recall@100 is unchanged by design (visible in the main table). Depth 50 reuses the depth-100 pointwise scores, as pre-registered. fastembed `rerank` returns scores in input order.
- Latency: each query is timed alone with perf_counter after a warm-up call. BM25 time includes query tokenisation. Dense time includes query encoding plus exact search. Hybrid latency = BM25 + dense + mean fusion time (sequential, as stated in the chart footer). One confound was not noted before and is now in results.md: the depth-50 pass always ran before the depth-100 pass, so box-load drift is confounded with depth in the latency numbers. Quality is not affected.
- Throughput plausibility: about 47-50 ms per CE pair and about 8 docs/s for bge-small corpus encoding at 3 threads fit the FLOP count for ~350-token inputs on 3 CPU cores, so the per-query numbers look like real compute rather than an artefact. The ~70,000 s of unexplained step wall time is still undiagnosed (already disclosed).
- No bugs that change any metric were found.
- Cosmetic, not fixed: the chart footer on latency_vs_ndcg.png says "95% bootstrap CI over queries", but that chart draws p50-p95 latency lines, not CIs.

## 5. External facts (checked on the web 2026-12-09)

- BEIR paper (arXiv 2104.08663), Table 2 nDCG@10: SciFact BM25 0.665, BM25+CE 0.688; NFCorpus BM25 0.325, BM25+CE 0.350. The CE is the 6-layer MiniLM (cross-encoder/ms-marco-MiniLM-L-6-v2) reranking the BM25 top-100. All match the texts.
- MTEB leaderboard: bge-small-en-v1.5 SciFact 71.27, NFCorpus 34.26 (leaderboard.mteb.org/tasks/SciFact, /tasks/NFCorpus). These match the cited values; ours are 0.7127 / 0.3436.
- BM25 k1 = 1.2, b = 0.75 and RRF k = 60 are the standard values as described.

## 6. Wording / policy

- No employer or client mentions. Nationality: none. Location: a city name appeared in design.md (timestamp label), results.md (status line) and the human_check notes in x_thread.md and short_script.md. Since the folder will be pushed to a public repo, all four were changed to "CET". In design.md only the timezone label changed, nothing in the design.
- `.gitignore` now excludes `hc/` (judge inputs and outputs with box paths), `review_bak/` and `review_second_opinion/` from the public repo.
- No invented numbers. Caveats on wall-time overrun, skipped bge-reranker-base, NFCorpus latency noise and the shared box are present in results.md and the Medium Limits section. The thread and Short keep a short version.
- human_check on the edited public text (default Muse judge returned HTTP 402, so JUDGE=composer per the documented fallback; outputs in `hc/review_*_composer*.out`):
  - Medium sections 1/2/3 (incl. title/dek): PASS 2, 2, 1.
  - X post 1: PASS 1. Post 3: PASS 2. Post 6: precheck length fails (no judge call), then PASS 2.
  - Short VO: PASS 1.
  - X post 5: a "(on SciFact)" edit failed C2 twice. The second call was wasted on unchanged text because of a bug in my edit script. Following the 2-call cap, I reverted post 5 to its earlier text that already passed (1/10). Its "2.4 s vs 4.7 s" are the SciFact medians and unlabelled (NFCorpus 2.6 vs 5.1 is also "half the time"), which I accept as a minor imprecision.

## 7. Second opinion (local model)

No ollama on PATH. I used llama.cpp b11966 (`llama-completion`) with Qwen2.5-3B-Instruct Q4_K_M on the box, 3 threads, no API. Prompt and output are in `review_second_opinion/`. It flagged multiple testing, generalisation from two datasets and one reranker, the unexplained wall time / latency reliability, and headline overreach. All are covered above. Its claim that "BM25+RRF" was the only reranking approach misreads the setup. A 3B model is a weak reviewer, so I treat this as a sanity check only.

## 8. Remaining caveats / open issues

- The Medium draft must not ship until `[REPO LINK]` works and the repo README exists.
- The optional `[NEEDS SERHII]` first-person line in the Medium draft is still open (ship without it if there is no answer).
- No larger or domain-tuned reranker was tested (bge-reranker-base skipped), so nothing here generalises to "rerankers".
- The wall time (21.7 h vs the 1.5 h budget, ~70,000 s unexplained) is undiagnosed. Absolute latency is specific to this shared box.
- H2 SciFact and H1 NFCorpus are borderline under pooled multiple-comparison correction.
- The chart footer CI wording on latency_vs_ndcg.png is cosmetic and not fixed.

## Post-review (2026-12-09, CET, publishing pass)

- Chart footer fixed: `code/charts.py` now prints "95% bootstrap CI over queries" only under `ndcg10_bars.png`, the one chart that draws CIs. `latency_vs_ndcg.png` and `per_query_deltas.png` were regenerated without it. No data or numbers changed.
- `code/fetch_data.sh` now creates `data/` first, so it works on a fresh clone (`data/` is not in the repo).
- `README.md` written for the public repo folder.
