
### scifact

| Comparison (a - b) | metric | mean diff [paired 95% CI] | boot p | W/L/T | verdict |
|---|---|---|---|---|---|
| H1_rrf_vs_dense:ndcg10 | ndcg10 | +0.0115 [-0.0107, +0.0341] | 0.305 | 61/42/197 | no detectable difference |
| H1_rrf_vs_dense:recall10 | recall10 | +0.0217 [-0.0092, +0.0525] | 0.171 | 16/11/273 | no detectable difference |
| H1_rrf_vs_dense:mrr10 | mrr10 | +0.0064 [-0.0200, +0.0329] | 0.635 | 57/39/204 | no detectable difference |
| H1_rrf_vs_dense:recall100 | recall100 | +0.0267 [+0.0067, +0.0500] | 0.021 | 10/2/288 | a better |
| H2_rrf_rerank100_vs_rrf:ndcg10 | ndcg10 | -0.0373 [-0.0664, -0.0088] | 0.009 | 48/69/183 | b better |
| H2_rrf_rerank100_vs_rrf:recall10 | recall10 | -0.0523 [-0.0918, -0.0136] | 0.007 | 14/30/256 | b better |
| H2_rrf_rerank100_vs_rrf:mrr10 | mrr10 | -0.0311 [-0.0633, +0.0016] | 0.062 | 44/62/194 | no detectable difference |
| H3a_dense_rerank100_vs_dense:ndcg10 | ndcg10 | -0.0173 [-0.0449, +0.0105] | 0.228 | 48/62/190 | no detectable difference |
| H3a_dense_rerank100_vs_dense:recall10 | recall10 | -0.0140 [-0.0457, +0.0182] | 0.396 | 12/17/271 | no detectable difference |
| H3a_dense_rerank100_vs_dense:mrr10 | mrr10 | -0.0175 [-0.0501, +0.0154] | 0.298 | 43/55/202 | no detectable difference |
| H3b_bm25_rerank100_vs_bm25:ndcg10 | ndcg10 | +0.0089 [-0.0191, +0.0368] | 0.526 | 54/48/198 | no detectable difference |
| H3b_bm25_rerank100_vs_bm25:recall10 | recall10 | -0.0039 [-0.0375, +0.0292] | 0.816 | 17/16/267 | no detectable difference |
| H3b_bm25_rerank100_vs_bm25:mrr10 | mrr10 | +0.0168 [-0.0149, +0.0488] | 0.303 | 51/46/203 | no detectable difference |
| H4_rrf_rerank50_vs_rerank100:ndcg10 | ndcg10 | +0.0097 [+0.0036, +0.0164] | 0.001 | 17/1/282 | a better |
| H4_rrf_rerank50_vs_rerank100:recall10 | recall10 | +0.0233 [+0.0067, +0.0433] | 0.017 | 8/1/291 | a better |
| H4_rrf_rerank50_vs_rerank100:mrr10 | mrr10 | +0.0065 [+0.0021, +0.0120] | 0.000 | 16/1/283 | a better |
| S_wsum_vs_rrf:ndcg10 | ndcg10 | +0.0098 [-0.0056, +0.0252] | 0.209 | 38/27/235 | no detectable difference |
| S_wsum_vs_rrf:recall10 | recall10 | -0.0050 [-0.0292, +0.0183] | 0.688 | 8/8/284 | no detectable difference |
| S_wsum_vs_rrf:mrr10 | mrr10 | +0.0125 [-0.0057, +0.0309] | 0.178 | 33/27/240 | no detectable difference |
| S_rrf_vs_bm25:ndcg10 | ndcg10 | +0.0451 [+0.0247, +0.0656] | 0.000 | 71/19/210 | a better |
| S_rrf_vs_bm25:recall10 | recall10 | +0.0501 [+0.0212, +0.0806] | 0.000 | 22/4/274 | a better |
| S_rrf_vs_bm25:mrr10 | mrr10 | +0.0455 [+0.0221, +0.0696] | 0.000 | 61/17/222 | a better |
| S_rrf_vs_bm25:recall100 | recall100 | +0.0557 [+0.0313, +0.0823] | 0.000 | 18/0/282 | a better |
| S_dense_vs_bm25:ndcg10 | ndcg10 | +0.0336 [+0.0019, +0.0649] | 0.037 | 73/51/176 | a better |
| S_dense_vs_bm25:recall10 | recall10 | +0.0284 [-0.0089, +0.0671] | 0.143 | 27/15/258 | no detectable difference |
| S_dense_vs_bm25:mrr10 | mrr10 | +0.0391 [+0.0018, +0.0758] | 0.040 | 67/49/184 | a better |
| S_rrf_rerank100_vs_dense:ndcg10 | ndcg10 | -0.0259 [-0.0542, +0.0024] | 0.076 | 51/66/183 | no detectable difference |
| S_rrf_rerank100_vs_dense:recall10 | recall10 | -0.0307 [-0.0686, +0.0077] | 0.116 | 15/25/260 | no detectable difference |
| S_rrf_rerank100_vs_dense:mrr10 | mrr10 | -0.0246 [-0.0570, +0.0074] | 0.130 | 46/59/195 | no detectable difference |
| S_rrf_rerank50_vs_rrf:ndcg10 | ndcg10 | -0.0277 [-0.0558, +0.0001] | 0.051 | 49/68/183 | no detectable difference |
| S_rrf_rerank50_vs_rrf:recall10 | recall10 | -0.0290 [-0.0655, +0.0076] | 0.125 | 15/24/261 | no detectable difference |
| S_rrf_rerank50_vs_rrf:mrr10 | mrr10 | -0.0246 [-0.0573, +0.0084] | 0.145 | 45/62/193 | no detectable difference |
| S_rrf_rerank100_vs_dense_rerank100:ndcg10 | ndcg10 | -0.0086 [-0.0174, -0.0000] | 0.049 | 6/21/273 | b better |
| S_rrf_rerank100_vs_dense_rerank100:recall10 | recall10 | -0.0167 [-0.0433, +0.0067] | 0.219 | 5/10/285 | no detectable difference |
| S_rrf_rerank100_vs_dense_rerank100:mrr10 | mrr10 | -0.0071 [-0.0137, -0.0013] | 0.014 | 6/20/274 | b better |

### nfcorpus

| Comparison (a - b) | metric | mean diff [paired 95% CI] | boot p | W/L/T | verdict |
|---|---|---|---|---|---|
| H1_rrf_vs_dense:ndcg10 | ndcg10 | +0.0177 [+0.0044, +0.0317] | 0.007 | 113/84/126 | a better |
| H1_rrf_vs_dense:recall10 | recall10 | +0.0079 [-0.0009, +0.0178] | 0.085 | 63/53/207 | no detectable difference |
| H1_rrf_vs_dense:mrr10 | mrr10 | +0.0393 [+0.0096, +0.0697] | 0.008 | 59/35/229 | a better |
| H1_rrf_vs_dense:recall100 | recall100 | +0.0010 [-0.0113, +0.0123] | 0.853 | 92/61/170 | no detectable difference |
| H2_rrf_rerank100_vs_rrf:ndcg10 | ndcg10 | -0.0091 [-0.0234, +0.0048] | 0.205 | 97/87/139 | no detectable difference |
| H2_rrf_rerank100_vs_rrf:recall10 | recall10 | -0.0033 [-0.0144, +0.0082] | 0.539 | 44/69/210 | no detectable difference |
| H2_rrf_rerank100_vs_rrf:mrr10 | mrr10 | +0.0093 [-0.0181, +0.0368] | 0.505 | 47/36/240 | no detectable difference |
| H3a_dense_rerank100_vs_dense:ndcg10 | ndcg10 | +0.0052 [-0.0112, +0.0215] | 0.521 | 106/99/118 | no detectable difference |
| H3a_dense_rerank100_vs_dense:recall10 | recall10 | +0.0022 [-0.0114, +0.0163] | 0.775 | 61/75/187 | no detectable difference |
| H3a_dense_rerank100_vs_dense:mrr10 | mrr10 | +0.0412 [+0.0106, +0.0716] | 0.007 | 69/40/214 | a better |
| H3b_bm25_rerank100_vs_bm25:ndcg10 | ndcg10 | +0.0319 [+0.0186, +0.0467] | 0.000 | 107/59/157 | a better |
| H3b_bm25_rerank100_vs_bm25:recall10 | recall10 | +0.0174 [+0.0081, +0.0291] | 0.000 | 65/35/223 | a better |
| H3b_bm25_rerank100_vs_bm25:mrr10 | mrr10 | +0.0602 [+0.0305, +0.0902] | 0.000 | 65/28/230 | a better |
| H4_rrf_rerank50_vs_rerank100:ndcg10 | ndcg10 | +0.0044 [+0.0015, +0.0075] | 0.003 | 33/7/283 | a better |
| H4_rrf_rerank50_vs_rerank100:recall10 | recall10 | +0.0022 [+0.0000, +0.0045] | 0.046 | 17/7/299 | a better |
| H4_rrf_rerank50_vs_rerank100:mrr10 | mrr10 | +0.0024 [-0.0010, +0.0067] | 0.181 | 10/2/311 | no detectable difference |
| S_wsum_vs_rrf:ndcg10 | ndcg10 | -0.0007 [-0.0104, +0.0089] | 0.883 | 91/81/151 | no detectable difference |
| S_wsum_vs_rrf:recall10 | recall10 | -0.0012 [-0.0076, +0.0051] | 0.717 | 52/49/222 | no detectable difference |
| S_wsum_vs_rrf:mrr10 | mrr10 | -0.0087 [-0.0317, +0.0140] | 0.457 | 33/34/256 | no detectable difference |
| S_rrf_vs_bm25:ndcg10 | ndcg10 | +0.0430 [+0.0289, +0.0588] | 0.000 | 125/52/146 | a better |
| S_rrf_vs_bm25:recall10 | recall10 | +0.0253 [+0.0141, +0.0391] | 0.000 | 79/24/220 | a better |
| S_rrf_vs_bm25:mrr10 | mrr10 | +0.0462 [+0.0197, +0.0737] | 0.001 | 63/33/227 | a better |
| S_rrf_vs_bm25:recall100 | recall100 | +0.0650 [+0.0496, +0.0818] | 0.000 | 151/26/146 | a better |
| S_dense_vs_bm25:ndcg10 | ndcg10 | +0.0252 [+0.0048, +0.0470] | 0.017 | 122/88/113 | a better |
| S_dense_vs_bm25:recall10 | recall10 | +0.0174 [+0.0022, +0.0336] | 0.024 | 92/56/175 | a better |
| S_dense_vs_bm25:mrr10 | mrr10 | +0.0068 [-0.0329, +0.0465] | 0.724 | 72/56/195 | no detectable difference |
| S_rrf_rerank100_vs_dense:ndcg10 | ndcg10 | +0.0086 [-0.0094, +0.0264] | 0.337 | 109/103/111 | no detectable difference |
| S_rrf_rerank100_vs_dense:recall10 | recall10 | +0.0045 [-0.0096, +0.0194] | 0.536 | 66/78/179 | no detectable difference |
| S_rrf_rerank100_vs_dense:mrr10 | mrr10 | +0.0486 [+0.0158, +0.0818] | 0.004 | 73/43/207 | a better |
| S_rrf_rerank50_vs_rrf:ndcg10 | ndcg10 | -0.0048 [-0.0188, +0.0091] | 0.502 | 102/85/136 | no detectable difference |
| S_rrf_rerank50_vs_rrf:recall10 | recall10 | -0.0012 [-0.0124, +0.0104] | 0.820 | 50/68/205 | no detectable difference |
| S_rrf_rerank50_vs_rrf:mrr10 | mrr10 | +0.0117 [-0.0156, +0.0389] | 0.400 | 49/35/239 | no detectable difference |
| S_rrf_rerank100_vs_dense_rerank100:ndcg10 | ndcg10 | +0.0033 [-0.0027, +0.0099] | 0.297 | 26/43/254 | no detectable difference |
| S_rrf_rerank100_vs_dense_rerank100:recall10 | recall10 | +0.0023 [-0.0035, +0.0082] | 0.426 | 21/24/278 | no detectable difference |
| S_rrf_rerank100_vs_dense_rerank100:mrr10 | mrr10 | +0.0074 [-0.0041, +0.0208] | 0.235 | 9/16/298 | no detectable difference |
