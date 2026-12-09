"""Review add-on (2026-12-09): Holm correction over the 10 pre-registered nDCG@10 tests (H1-H4 x 2 datasets),
per dataset (5 tests) and pooled (10 tests), using the bootstrap p from results.json plus a paired sign-flip
permutation p (20,000 flips, seed 1) as a cross-check. Reads results/results.json only -> results/holm.txt"""
import os, json, numpy as np
R = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "results.json")))
C = "ms-marco-MiniLM-L-6-v2"
H = {"H1_rrf_vs_dense": ("rrf", "dense"), "H2_rrf_rerank100_vs_rrf": (f"rrf+{C}@100", "rrf"),
     "H3a_dense_rerank100_vs_dense": (f"dense+{C}@100", "dense"), "H3b_bm25_rerank100_vs_bm25": (f"bm25+{C}@100", "bm25"),
     "H4_rrf_rerank50_vs_rerank100": (f"rrf+{C}@50", f"rrf+{C}@100")}
rows = []
for ds, d in R["datasets"].items():
    rng = np.random.default_rng(1)
    for h, (a, b) in H.items():
        x = np.array(d["per_query_ndcg10"][a]) - np.array(d["per_query_ndcg10"][b])
        s = rng.choice([-1, 1], size=(20000, len(x)))
        pp = ((np.abs((s * x).mean(1)) >= abs(x.mean()) - 1e-12).sum() + 1) / 20001
        rows.append({"ds": ds, "h": h, "diff": x.mean(), "p_boot": d["paired"][h + ":ndcg10"]["p_boot_two_sided"], "p_perm": float(pp)})
def holm(ps, alpha=0.05):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); rej = [False] * len(ps)
    for r, i in enumerate(order):
        if ps[i] <= alpha / (len(ps) - r): rej[i] = True
        else: break
    return rej
out = ["Holm (alpha 0.05) over pre-registered nDCG@10 tests. reject = difference survives correction.",
       f"{'dataset':9} {'test':30} {'diff':>8} {'p_boot':>7} {'p_perm':>8}  per-dataset(5): boot/perm  pooled(10): boot/perm"]
for key in ("p_boot", "p_perm"):
    pooled = holm([r[key] for r in rows])
    for r, v in zip(rows, pooled): r["pooled_" + key] = v
    for ds in R["datasets"]:
        idx = [i for i, r in enumerate(rows) if r["ds"] == ds]
        for i, v in zip(idx, holm([rows[i][key] for i in idx])): rows[i]["perds_" + key] = v
for r in rows:
    out.append(f"{r['ds']:9} {r['h']:30} {r['diff']:+.4f} {r['p_boot']:7.4f} {r['p_perm']:8.5f}  {str(r['perds_p_boot']):5}/{str(r['perds_p_perm']):5}               {str(r['pooled_p_boot']):5}/{str(r['pooled_p_perm']):5}")
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "holm.txt"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
