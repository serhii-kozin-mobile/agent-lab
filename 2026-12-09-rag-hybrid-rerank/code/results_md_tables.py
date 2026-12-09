"""Build the number tables for results.md straight from results.json (no hand-typed numbers)."""
import json, os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
res = json.load(open(os.path.join(R, "results.json")))
C = "ms-marco-MiniLM-L-6-v2"
NAMES = [("bm25", "BM25"), ("dense", "Dense (bge-small)"), ("rrf", "Hybrid RRF"), ("wsum", "Hybrid weighted (a tuned on train/dev)"),
         (f"bm25+{C}@100", "BM25 + rerank@100"), (f"bm25+{C}@50", "BM25 + rerank@50"), (f"dense+{C}@100", "Dense + rerank@100"),
         (f"dense+{C}@50", "Dense + rerank@50"), (f"rrf+{C}@100", "Hybrid RRF + rerank@100"), (f"rrf+{C}@50", "Hybrid RRF + rerank@50")]
M = [("ndcg10", "nDCG@10"), ("recall10", "R@10"), ("recall100", "R@100"), ("mrr10", "MRR@10")]
f = lambda m: f"{m['mean']:.3f} [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}]"
out = []
for ds, d in res["datasets"].items():
    out.append(f"\n### {ds} (test split, n = {d['n_queries']} queries)\n")
    out.append("| System | " + " | ".join(h for _, h in M) + " |"); out.append("|---|" + "---|" * len(M))
    for k, lab in NAMES:
        s = d["systems"][k]; out.append(f"| {lab} | " + " | ".join(f(s[m]) for m, _ in M) + " |")
open(os.path.join(R, "main_table_ci.md"), "w").write("\n".join(out) + "\n")
P = []
for ds, d in res["datasets"].items():
    P.append(f"\n### {ds}\n"); P.append("| Comparison (a - b) | metric | mean diff [paired 95% CI] | boot p | W/L/T | verdict |"); P.append("|---|---|---|---|---|---|")
    for k, v in d["paired"].items():
        if v is None: continue
        for row in (v if isinstance(v, list) else [v]):
            if row is None: continue
            lo, hi = row["ci95"]; verdict = "a better" if lo > 0 else ("b better" if hi < 0 else "no detectable difference")
            P.append(f"| {k} | {row['metric']} | {row['mean_diff']:+.4f} [{lo:+.4f}, {hi:+.4f}] | {row['p_boot_two_sided']:.3f} | {row['wins']}/{row['losses']}/{row['ties']} | {verdict} |")
open(os.path.join(R, "paired_table.md"), "w").write("\n".join(P) + "\n")
print(open(os.path.join(R, "main_table_ci.md")).read()); print("\n".join(P[:12]))
