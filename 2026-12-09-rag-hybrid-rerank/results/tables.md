
### scifact (test, n=300 queries, corpus sha256 dec31c8182f3...)

| System | nDCG@10 [95% CI] | Recall@10 | Recall@100 | MRR@10 |
|---|---|---|---|---|
| BM25 | 0.679 [0.634, 0.723] | 0.808 | 0.913 | 0.643 |
| Dense bge-small | 0.713 [0.668, 0.755] | 0.836 | 0.942 | 0.682 |
| Hybrid RRF | 0.724 [0.681, 0.765] | 0.858 | 0.968 | 0.689 |
| Hybrid weighted (tuned a) | 0.734 [0.690, 0.775] | 0.853 | 0.967 | 0.701 |
| BM25 + rerank@100 | 0.688 [0.642, 0.732] | 0.804 | 0.913 | 0.660 |
| BM25 + rerank@50 | 0.685 [0.638, 0.729] | 0.804 | 0.913 | 0.655 |
| Dense + rerank@100 | 0.695 [0.650, 0.739] | 0.822 | 0.942 | 0.665 |
| Dense + rerank@50 | 0.696 [0.651, 0.739] | 0.823 | 0.942 | 0.664 |
| Hybrid + rerank@50 | 0.697 [0.652, 0.740] | 0.829 | 0.968 | 0.664 |
| Hybrid + rerank@100 | 0.687 [0.640, 0.731] | 0.806 | 0.968 | 0.658 |

| Comparison (a - b) | metric | mean diff [paired 95% CI] | W/L/T | verdict |
|---|---|---|---|---|
| H1_rrf_vs_dense (rrf - dense) | ndcg10 | +0.0115 [-0.0107, +0.0341] | 61/42/197 | no detectable difference |
| H1_rrf_vs_dense (rrf - dense) | recall10 | +0.0217 [-0.0092, +0.0525] | 16/11/273 | no detectable difference |
| H1_rrf_vs_dense (rrf - dense) | mrr10 | +0.0064 [-0.0200, +0.0329] | 57/39/204 | no detectable difference |
| H1_rrf_vs_dense (rrf - dense) | recall100 | +0.0267 [+0.0067, +0.0500] | 10/2/288 | a better |
| H2_rrf_rerank100_vs_rrf (rrf+ms-marco-MiniLM-L-6-v2@100 - rrf) | ndcg10 | -0.0373 [-0.0664, -0.0088] | 48/69/183 | b better |
| H2_rrf_rerank100_vs_rrf (rrf+ms-marco-MiniLM-L-6-v2@100 - rrf) | recall10 | -0.0523 [-0.0918, -0.0136] | 14/30/256 | b better |
| H2_rrf_rerank100_vs_rrf (rrf+ms-marco-MiniLM-L-6-v2@100 - rrf) | mrr10 | -0.0311 [-0.0633, +0.0016] | 44/62/194 | no detectable difference |
| H3a_dense_rerank100_vs_dense (dense+ms-marco-MiniLM-L-6-v2@100 - dense) | ndcg10 | -0.0173 [-0.0449, +0.0105] | 48/62/190 | no detectable difference |
| H3a_dense_rerank100_vs_dense (dense+ms-marco-MiniLM-L-6-v2@100 - dense) | recall10 | -0.0140 [-0.0457, +0.0182] | 12/17/271 | no detectable difference |
| H3a_dense_rerank100_vs_dense (dense+ms-marco-MiniLM-L-6-v2@100 - dense) | mrr10 | -0.0175 [-0.0501, +0.0154] | 43/55/202 | no detectable difference |
| H3b_bm25_rerank100_vs_bm25 (bm25+ms-marco-MiniLM-L-6-v2@100 - bm25) | ndcg10 | +0.0089 [-0.0191, +0.0368] | 54/48/198 | no detectable difference |
| H3b_bm25_rerank100_vs_bm25 (bm25+ms-marco-MiniLM-L-6-v2@100 - bm25) | recall10 | -0.0039 [-0.0375, +0.0292] | 17/16/267 | no detectable difference |
| H3b_bm25_rerank100_vs_bm25 (bm25+ms-marco-MiniLM-L-6-v2@100 - bm25) | mrr10 | +0.0168 [-0.0149, +0.0488] | 51/46/203 | no detectable difference |
| H4_rrf_rerank50_vs_rerank100 (rrf+ms-marco-MiniLM-L-6-v2@50 - rrf+ms-marco-MiniLM-L-6-v2@100) | ndcg10 | +0.0097 [+0.0036, +0.0164] | 17/1/282 | a better |
| H4_rrf_rerank50_vs_rerank100 (rrf+ms-marco-MiniLM-L-6-v2@50 - rrf+ms-marco-MiniLM-L-6-v2@100) | recall10 | +0.0233 [+0.0067, +0.0433] | 8/1/291 | a better |
| H4_rrf_rerank50_vs_rerank100 (rrf+ms-marco-MiniLM-L-6-v2@50 - rrf+ms-marco-MiniLM-L-6-v2@100) | mrr10 | +0.0065 [+0.0021, +0.0120] | 16/1/283 | a better |
| S_wsum_vs_rrf (wsum - rrf) | ndcg10 | +0.0098 [-0.0056, +0.0252] | 38/27/235 | no detectable difference |
| S_wsum_vs_rrf (wsum - rrf) | recall10 | -0.0050 [-0.0292, +0.0183] | 8/8/284 | no detectable difference |
| S_wsum_vs_rrf (wsum - rrf) | mrr10 | +0.0125 [-0.0057, +0.0309] | 33/27/240 | no detectable difference |
| S_rrf_vs_bm25 (rrf - bm25) | ndcg10 | +0.0451 [+0.0247, +0.0656] | 71/19/210 | a better |
| S_rrf_vs_bm25 (rrf - bm25) | recall10 | +0.0501 [+0.0212, +0.0806] | 22/4/274 | a better |
| S_rrf_vs_bm25 (rrf - bm25) | mrr10 | +0.0455 [+0.0221, +0.0696] | 61/17/222 | a better |
| S_rrf_vs_bm25 (rrf - bm25) | recall100 | +0.0557 [+0.0313, +0.0823] | 18/0/282 | a better |
| S_dense_vs_bm25 (dense - bm25) | ndcg10 | +0.0336 [+0.0019, +0.0649] | 73/51/176 | a better |
| S_dense_vs_bm25 (dense - bm25) | recall10 | +0.0284 [-0.0089, +0.0671] | 27/15/258 | no detectable difference |
| S_dense_vs_bm25 (dense - bm25) | mrr10 | +0.0391 [+0.0018, +0.0758] | 67/49/184 | a better |
| S_rrf_rerank100_vs_dense (rrf+ms-marco-MiniLM-L-6-v2@100 - dense) | ndcg10 | -0.0259 [-0.0542, +0.0024] | 51/66/183 | no detectable difference |
| S_rrf_rerank100_vs_dense (rrf+ms-marco-MiniLM-L-6-v2@100 - dense) | recall10 | -0.0307 [-0.0686, +0.0077] | 15/25/260 | no detectable difference |
| S_rrf_rerank100_vs_dense (rrf+ms-marco-MiniLM-L-6-v2@100 - dense) | mrr10 | -0.0246 [-0.0570, +0.0074] | 46/59/195 | no detectable difference |
| S_rrf_rerank50_vs_rrf (rrf+ms-marco-MiniLM-L-6-v2@50 - rrf) | ndcg10 | -0.0277 [-0.0558, +0.0001] | 49/68/183 | no detectable difference |
| S_rrf_rerank50_vs_rrf (rrf+ms-marco-MiniLM-L-6-v2@50 - rrf) | recall10 | -0.0290 [-0.0655, +0.0076] | 15/24/261 | no detectable difference |
| S_rrf_rerank50_vs_rrf (rrf+ms-marco-MiniLM-L-6-v2@50 - rrf) | mrr10 | -0.0246 [-0.0573, +0.0084] | 45/62/193 | no detectable difference |
| S_rrf_rerank100_vs_dense_rerank100 (rrf+ms-marco-MiniLM-L-6-v2@100 - dense+ms-marco-MiniLM-L-6-v2@100) | ndcg10 | -0.0086 [-0.0174, -0.0000] | 6/21/273 | b better |
| S_rrf_rerank100_vs_dense_rerank100 (rrf+ms-marco-MiniLM-L-6-v2@100 - dense+ms-marco-MiniLM-L-6-v2@100) | recall10 | -0.0167 [-0.0433, +0.0067] | 5/10/285 | no detectable difference |
| S_rrf_rerank100_vs_dense_rerank100 (rrf+ms-marco-MiniLM-L-6-v2@100 - dense+ms-marco-MiniLM-L-6-v2@100) | mrr10 | -0.0071 [-0.0137, -0.0013] | 6/20/274 | b better |

| Pipeline (per query, one at a time) | p50 ms | p95 ms |
|---|---|---|
| bm25 | 0.9 | 1.5 |
| dense | 6.7 | 10.5 |
| rrf | 7.8 | 11.8 |
| rrf+ms-marco-MiniLM-L-6-v2@50 | 2364.5 | 2688.7 |
| rrf+ms-marco-MiniLM-L-6-v2@100 | 4733.7 | 5664.8 |

| Stage latency | p50 ms | p95 ms | mean ms |
|---|---|---|---|
| bm25_ms | 0.89 | 1.48 | 1.07 |
| dense_ms | 6.68 | 10.48 | 7.18 |
| rrf_fusion_mean (mean only) | | | 0.068 |
| ms-marco-MiniLM-L-6-v2:rrf_top50 | 2358.42 | 2678.77 | 2450.27 |
| ms-marco-MiniLM-L-6-v2:rrf_top100 | 4726.13 | 5656.15 | 4988.73 |

Other timing: bm25_index_s=0.6699, dense_docs_per_s=8.128, dense_encode_mode=cached corpus embeddings reused; fresh encode of first 512 docs timed, dense_encode_sample_docs=512, dense_encode_sample_s=62.99, dense_encode_s_extrapolated=637.7, cache_check_min_cosine=1, cache_check_mean_cosine=1, n_docs=5183, peak_rss_mb_retrieve=1326, loadavg_end_retrieve=[3.20068359375, 1.75732421875, 1.1796875], peak_rss_mb_rerank_ms-marco-MiniLM-L-6-v2=2526, loadavg_end_rerank_ms-marco-MiniLM-L-6-v2=[4.53955078125, 4.5322265625, 4.53564453125], extra_pairs_scored_ms-marco-MiniLM-L-6-v2=20929

Weighted fusion: a tuned on tune split = 0.6. Sweep (nDCG@10):

| a (dense weight) | train | test |
|---|---|---|
| 0.0 | 0.696 | 0.679 |
| 0.1 | 0.712 | 0.697 |
| 0.2 | 0.727 | 0.706 |
| 0.3 | 0.744 | 0.718 |
| 0.4 | 0.756 | 0.728 |
| 0.5 | 0.765 | 0.732 |
| 0.6 | 0.773 | 0.734 |
| 0.7 | 0.767 | 0.729 |
| 0.8 | 0.762 | 0.724 |
| 0.9 | 0.756 | 0.720 |
| 1.0 | 0.747 | 0.713 |

Buckets by which first stage was better on nDCG@10 (mean nDCG@10 in bucket):

| bucket | n | bm25 | dense | rrf | rrf+ms-marco-MiniLM-L-6-v2@100 | wsum |
|---|---|---|---|---|---|---|
| bm25_better | 51 | 0.708 | 0.337 | 0.592 | 0.498 | 0.544 |
| dense_better | 73 | 0.378 | 0.775 | 0.604 | 0.590 | 0.695 |
| tie | 176 | 0.796 | 0.796 | 0.812 | 0.781 | 0.805 |

(tie bucket with both BM25 and dense at 0: 32)

Rerank@100 gain over hybrid RRF, by the query's hybrid nDCG@10:

| hybrid nDCG@10 range | n | mean gain | wins | losses |
|---|---|---|---|---|
| (-0.01, 0.0] | 39 | +0.0977 | 10 | 0 |
| (0.0, 0.5] | 46 | +0.0307 | 23 | 20 |
| (0.5, 0.999] | 46 | -0.1004 | 15 | 25 |
| (0.999, 1.01] | 169 | -0.0699 | 0 | 24 |

rerank_worst5:
- 1245: "The one-child policy has been successful in lowering population growth." hybrid 1.000 -> reranked 0.000
- 659: "Ivermectin is used to treat lymphatic filariasis." hybrid 1.000 -> reranked 0.000
- 198: "CCL19 is absent within dLNs." hybrid 1.000 -> reranked 0.000
- 94: "Albendazole is used to treat lymphatic filariasis." hybrid 1.000 -> reranked 0.000
- 70: "Activation of PPM1D suppresses p53 function." hybrid 0.877 -> reranked 0.000

rerank_best5:
- 1088: "Silencing of Bcl2 is important for the maintenance and progression of tumors." hybrid 0.315 -> reranked 1.000
- 690: "Less than 10% of the gabonese children with Schimmelpenning-Feuerstein-Mims syndrome (SFM) had a plasma lactate of more than 5mmol/L." hybrid 0.333 -> reranked 1.000
- 452: "Gene expression does not vary appreciably across genetically identical cells." hybrid 0.000 -> reranked 0.591
- 628: "Infection of human T-cell lymphotropic virus type 1 is most frequent in individuals of African origin." hybrid 0.431 -> reranked 1.000
- 1368: "Vitamin D deficiency effects the term of delivery." hybrid 0.431 -> reranked 1.000

hybrid_worst5 (vs dense):
- 1088: "Silencing of Bcl2 is important for the maintenance and progression of tumors." dense 1.000, bm25 0.000, hybrid 0.315
- 535: "Hypertension is frequently observed in type 1 diabetes patients." dense 0.631, bm25 0.000, hybrid 0.000
- 452: "Gene expression does not vary appreciably across genetically identical cells." dense 0.613, bm25 0.000, hybrid 0.000
- 628: "Infection of human T-cell lymphotropic virus type 1 is most frequent in individuals of African origin." dense 1.000, bm25 0.356, hybrid 0.431
- 1368: "Vitamin D deficiency effects the term of delivery." dense 1.000, bm25 0.000, hybrid 0.431

### nfcorpus (test, n=323 queries, corpus sha256 10cc83ef1826...)

| System | nDCG@10 [95% CI] | Recall@10 | Recall@100 | MRR@10 |
|---|---|---|---|---|
| BM25 | 0.318 [0.285, 0.353] | 0.145 | 0.247 | 0.523 |
| Dense bge-small | 0.344 [0.310, 0.379] | 0.162 | 0.311 | 0.530 |
| Hybrid RRF | 0.361 [0.327, 0.397] | 0.170 | 0.312 | 0.569 |
| Hybrid weighted (tuned a) | 0.361 [0.326, 0.396] | 0.169 | 0.316 | 0.560 |
| BM25 + rerank@100 | 0.350 [0.316, 0.386] | 0.162 | 0.247 | 0.583 |
| BM25 + rerank@50 | 0.350 [0.316, 0.385] | 0.160 | 0.247 | 0.581 |
| Dense + rerank@100 | 0.349 [0.315, 0.383] | 0.164 | 0.311 | 0.571 |
| Dense + rerank@50 | 0.350 [0.315, 0.384] | 0.164 | 0.311 | 0.571 |
| Hybrid + rerank@50 | 0.357 [0.323, 0.391] | 0.169 | 0.312 | 0.581 |
| Hybrid + rerank@100 | 0.352 [0.318, 0.387] | 0.166 | 0.312 | 0.578 |

| Comparison (a - b) | metric | mean diff [paired 95% CI] | W/L/T | verdict |
|---|---|---|---|---|
| H1_rrf_vs_dense (rrf - dense) | ndcg10 | +0.0177 [+0.0044, +0.0317] | 113/84/126 | a better |
| H1_rrf_vs_dense (rrf - dense) | recall10 | +0.0079 [-0.0009, +0.0178] | 63/53/207 | no detectable difference |
| H1_rrf_vs_dense (rrf - dense) | mrr10 | +0.0393 [+0.0096, +0.0697] | 59/35/229 | a better |
| H1_rrf_vs_dense (rrf - dense) | recall100 | +0.0010 [-0.0113, +0.0123] | 92/61/170 | no detectable difference |
| H2_rrf_rerank100_vs_rrf (rrf+ms-marco-MiniLM-L-6-v2@100 - rrf) | ndcg10 | -0.0091 [-0.0234, +0.0048] | 97/87/139 | no detectable difference |
| H2_rrf_rerank100_vs_rrf (rrf+ms-marco-MiniLM-L-6-v2@100 - rrf) | recall10 | -0.0033 [-0.0144, +0.0082] | 44/69/210 | no detectable difference |
| H2_rrf_rerank100_vs_rrf (rrf+ms-marco-MiniLM-L-6-v2@100 - rrf) | mrr10 | +0.0093 [-0.0181, +0.0368] | 47/36/240 | no detectable difference |
| H3a_dense_rerank100_vs_dense (dense+ms-marco-MiniLM-L-6-v2@100 - dense) | ndcg10 | +0.0052 [-0.0112, +0.0215] | 106/99/118 | no detectable difference |
| H3a_dense_rerank100_vs_dense (dense+ms-marco-MiniLM-L-6-v2@100 - dense) | recall10 | +0.0022 [-0.0114, +0.0163] | 61/75/187 | no detectable difference |
| H3a_dense_rerank100_vs_dense (dense+ms-marco-MiniLM-L-6-v2@100 - dense) | mrr10 | +0.0412 [+0.0106, +0.0716] | 69/40/214 | a better |
| H3b_bm25_rerank100_vs_bm25 (bm25+ms-marco-MiniLM-L-6-v2@100 - bm25) | ndcg10 | +0.0319 [+0.0186, +0.0467] | 107/59/157 | a better |
| H3b_bm25_rerank100_vs_bm25 (bm25+ms-marco-MiniLM-L-6-v2@100 - bm25) | recall10 | +0.0174 [+0.0081, +0.0291] | 65/35/223 | a better |
| H3b_bm25_rerank100_vs_bm25 (bm25+ms-marco-MiniLM-L-6-v2@100 - bm25) | mrr10 | +0.0602 [+0.0305, +0.0902] | 65/28/230 | a better |
| H4_rrf_rerank50_vs_rerank100 (rrf+ms-marco-MiniLM-L-6-v2@50 - rrf+ms-marco-MiniLM-L-6-v2@100) | ndcg10 | +0.0044 [+0.0015, +0.0075] | 33/7/283 | a better |
| H4_rrf_rerank50_vs_rerank100 (rrf+ms-marco-MiniLM-L-6-v2@50 - rrf+ms-marco-MiniLM-L-6-v2@100) | recall10 | +0.0022 [+0.0000, +0.0045] | 17/7/299 | a better |
| H4_rrf_rerank50_vs_rerank100 (rrf+ms-marco-MiniLM-L-6-v2@50 - rrf+ms-marco-MiniLM-L-6-v2@100) | mrr10 | +0.0024 [-0.0010, +0.0067] | 10/2/311 | no detectable difference |
| S_wsum_vs_rrf (wsum - rrf) | ndcg10 | -0.0007 [-0.0104, +0.0089] | 91/81/151 | no detectable difference |
| S_wsum_vs_rrf (wsum - rrf) | recall10 | -0.0012 [-0.0076, +0.0051] | 52/49/222 | no detectable difference |
| S_wsum_vs_rrf (wsum - rrf) | mrr10 | -0.0087 [-0.0317, +0.0140] | 33/34/256 | no detectable difference |
| S_rrf_vs_bm25 (rrf - bm25) | ndcg10 | +0.0430 [+0.0289, +0.0588] | 125/52/146 | a better |
| S_rrf_vs_bm25 (rrf - bm25) | recall10 | +0.0253 [+0.0141, +0.0391] | 79/24/220 | a better |
| S_rrf_vs_bm25 (rrf - bm25) | mrr10 | +0.0462 [+0.0197, +0.0737] | 63/33/227 | a better |
| S_rrf_vs_bm25 (rrf - bm25) | recall100 | +0.0650 [+0.0496, +0.0818] | 151/26/146 | a better |
| S_dense_vs_bm25 (dense - bm25) | ndcg10 | +0.0252 [+0.0048, +0.0470] | 122/88/113 | a better |
| S_dense_vs_bm25 (dense - bm25) | recall10 | +0.0174 [+0.0022, +0.0336] | 92/56/175 | a better |
| S_dense_vs_bm25 (dense - bm25) | mrr10 | +0.0068 [-0.0329, +0.0465] | 72/56/195 | no detectable difference |
| S_rrf_rerank100_vs_dense (rrf+ms-marco-MiniLM-L-6-v2@100 - dense) | ndcg10 | +0.0086 [-0.0094, +0.0264] | 109/103/111 | no detectable difference |
| S_rrf_rerank100_vs_dense (rrf+ms-marco-MiniLM-L-6-v2@100 - dense) | recall10 | +0.0045 [-0.0096, +0.0194] | 66/78/179 | no detectable difference |
| S_rrf_rerank100_vs_dense (rrf+ms-marco-MiniLM-L-6-v2@100 - dense) | mrr10 | +0.0486 [+0.0158, +0.0818] | 73/43/207 | a better |
| S_rrf_rerank50_vs_rrf (rrf+ms-marco-MiniLM-L-6-v2@50 - rrf) | ndcg10 | -0.0048 [-0.0188, +0.0091] | 102/85/136 | no detectable difference |
| S_rrf_rerank50_vs_rrf (rrf+ms-marco-MiniLM-L-6-v2@50 - rrf) | recall10 | -0.0012 [-0.0124, +0.0104] | 50/68/205 | no detectable difference |
| S_rrf_rerank50_vs_rrf (rrf+ms-marco-MiniLM-L-6-v2@50 - rrf) | mrr10 | +0.0117 [-0.0156, +0.0389] | 49/35/239 | no detectable difference |
| S_rrf_rerank100_vs_dense_rerank100 (rrf+ms-marco-MiniLM-L-6-v2@100 - dense+ms-marco-MiniLM-L-6-v2@100) | ndcg10 | +0.0033 [-0.0027, +0.0099] | 26/43/254 | no detectable difference |
| S_rrf_rerank100_vs_dense_rerank100 (rrf+ms-marco-MiniLM-L-6-v2@100 - dense+ms-marco-MiniLM-L-6-v2@100) | recall10 | +0.0023 [-0.0035, +0.0082] | 21/24/278 | no detectable difference |
| S_rrf_rerank100_vs_dense_rerank100 (rrf+ms-marco-MiniLM-L-6-v2@100 - dense+ms-marco-MiniLM-L-6-v2@100) | mrr10 | +0.0074 [-0.0041, +0.0208] | 9/16/298 | no detectable difference |

| Pipeline (per query, one at a time) | p50 ms | p95 ms |
|---|---|---|
| bm25 | 0.7 | 1.1 |
| dense | 3.6 | 4.7 |
| rrf | 4.4 | 5.7 |
| rrf+ms-marco-MiniLM-L-6-v2@50 | 2579.3 | 5302.4 |
| rrf+ms-marco-MiniLM-L-6-v2@100 | 5057.6 | 6445.8 |

| Stage latency | p50 ms | p95 ms | mean ms |
|---|---|---|---|
| bm25_ms | 0.68 | 1.06 | 0.76 |
| dense_ms | 3.62 | 4.74 | 3.74 |
| rrf_fusion_mean (mean only) | | | 0.095 |
| ms-marco-MiniLM-L-6-v2:rrf_top50 | 2575.23 | 5296.93 | 4082.94 |
| ms-marco-MiniLM-L-6-v2:rrf_top100 | 5053.32 | 6440.96 | 5722.09 |

Other timing: bm25_index_s=0.4697, dense_docs_per_s=8.897, dense_encode_mode=cached corpus embeddings reused; fresh encode of first 512 docs timed, dense_encode_sample_docs=512, dense_encode_sample_s=57.55, dense_encode_s_extrapolated=408.3, cache_check_min_cosine=1, cache_check_mean_cosine=1, n_docs=3633, peak_rss_mb_retrieve=1298, loadavg_end_retrieve=[3.232421875, 2.01953125, 1.30712890625], peak_rss_mb_rerank_ms-marco-MiniLM-L-6-v2=2484, loadavg_end_rerank_ms-marco-MiniLM-L-6-v2=[3.4833984375, 3.72607421875, 4.35205078125], extra_pairs_scored_ms-marco-MiniLM-L-6-v2=14772

Weighted fusion: a tuned on tune split = 0.7. Sweep (nDCG@10):

| a (dense weight) | dev | test |
|---|---|---|
| 0.0 | 0.282 | 0.313 |
| 0.1 | 0.310 | 0.337 |
| 0.2 | 0.321 | 0.345 |
| 0.3 | 0.328 | 0.354 |
| 0.4 | 0.335 | 0.360 |
| 0.5 | 0.341 | 0.364 |
| 0.6 | 0.340 | 0.363 |
| 0.7 | 0.341 | 0.361 |
| 0.8 | 0.338 | 0.355 |
| 0.9 | 0.332 | 0.351 |
| 1.0 | 0.328 | 0.344 |

Buckets by which first stage was better on nDCG@10 (mean nDCG@10 in bucket):

| bucket | n | bm25 | dense | rrf | rrf+ms-marco-MiniLM-L-6-v2@100 | wsum |
|---|---|---|---|---|---|---|
| bm25_better | 88 | 0.514 | 0.348 | 0.486 | 0.478 | 0.419 |
| dense_better | 122 | 0.295 | 0.482 | 0.428 | 0.401 | 0.473 |
| tie | 113 | 0.191 | 0.191 | 0.193 | 0.201 | 0.193 |

(tie bucket with both BM25 and dense at 0: 79)

Rerank@100 gain over hybrid RRF, by the query's hybrid nDCG@10:

| hybrid nDCG@10 range | n | mean gain | wins | losses |
|---|---|---|---|---|
| (-0.01, 0.0] | 89 | +0.0197 | 8 | 0 |
| (0.0, 0.5] | 126 | +0.0056 | 56 | 42 |
| (0.5, 0.999] | 88 | -0.0472 | 33 | 43 |
| (0.999, 1.01] | 20 | -0.0629 | 0 | 2 |

rerank_worst5:
- PLAIN-1679: "myelopathy" hybrid 1.000 -> reranked 0.000
- PLAIN-1453: "junk food" hybrid 0.905 -> reranked 0.303
- PLAIN-977: "crib death" hybrid 0.469 -> reranked 0.000
- PLAIN-1288: "grapes" hybrid 0.780 -> reranked 0.384
- PLAIN-882: "Chernobyl" hybrid 0.870 -> reranked 0.527

rerank_best5:
- PLAIN-3026: "Vitamin C-Enriched Bacon" hybrid 0.500 -> reranked 1.000
- PLAIN-1320: "Harvard Physicians’ Study II" hybrid 0.101 -> reranked 0.562
- PLAIN-2281: "turnips" hybrid 0.000 -> reranked 0.431
- PLAIN-1721: "NIH-AARP study" hybrid 0.208 -> reranked 0.636
- PLAIN-33: "What’s Driving America’s Obesity Problem?" hybrid 0.098 -> reranked 0.522

hybrid_worst5 (vs dense):
- PLAIN-531: "alternative medicine" dense 0.652, bm25 0.310, hybrid 0.335
- PLAIN-1537: "low-carb diets" dense 0.691, bm25 0.095, hybrid 0.379
- PLAIN-3231: "Meat & Multiple Myeloma" dense 0.392, bm25 0.000, hybrid 0.108
- PLAIN-33: "What’s Driving America’s Obesity Problem?" dense 0.374, bm25 0.143, hybrid 0.098
- PLAIN-3472: "How Doctors Responded to Being Named a Leading Killer" dense 0.257, bm25 0.000, hybrid 0.000

env: {'python': '3.13.5', 'cpu_count': 8, 'threads': 3, 'packages': {'fastembed': '0.9.1', 'bm25s': '0.3.16', 'PyStemmer': '3.1.0', 'onnxruntime': '1.32.0', 'numpy': '2.5.5'}}

wall times (s): {'retrieve_scifact': 73, 'retrieve_nfcorpus': 62, 'rerank_scifact_minilm': 19957, 'rerank_nfcorpus_minilm': 57914}
