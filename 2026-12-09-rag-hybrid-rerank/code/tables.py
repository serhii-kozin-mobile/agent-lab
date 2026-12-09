"""Markdown tables from results/results.json -> results/tables.md (so the write-up copies numbers, never retypes them)."""
import os
from common import OUT, load
R = load(os.path.join(OUT, "results.json"))
C = "ms-marco-MiniLM-L-6-v2"
NAMES = [("bm25", "BM25"), ("dense", "Dense bge-small"), ("rrf", "Hybrid RRF"), ("wsum", "Hybrid weighted (tuned a)"),
         (f"bm25+{C}@100", "BM25 + rerank@100"), (f"bm25+{C}@50", "BM25 + rerank@50"),
         (f"dense+{C}@100", "Dense + rerank@100"), (f"dense+{C}@50", "Dense + rerank@50"),
         (f"rrf+{C}@50", "Hybrid + rerank@50"), (f"rrf+{C}@100", "Hybrid + rerank@100"),
         ("rrf+bge-reranker-base@50", "Hybrid + bge-reranker-base@50")]
L = []
f3 = lambda x: f"{x:.3f}"
f4 = lambda x: f"{x:+.4f}"
for ds, d in R["datasets"].items():
    L.append(f"\n### {ds} ({d['split']}, n={d['n_queries']} queries, corpus sha256 {d['corpus_sha256'][:12]}...)\n")
    L.append("| System | nDCG@10 [95% CI] | Recall@10 | Recall@100 | MRR@10 |")
    L.append("|---|---|---|---|---|")
    for k, lab in NAMES:
        if k not in d["systems"]: continue
        s = d["systems"][k]
        L.append(f"| {lab} | {f3(s['ndcg10']['mean'])} [{f3(s['ndcg10']['ci95'][0])}, {f3(s['ndcg10']['ci95'][1])}] | {f3(s['recall10']['mean'])} | {f3(s['recall100']['mean'])} | {f3(s['mrr10']['mean'])} |")
    L.append("\n| Comparison (a - b) | metric | mean diff [paired 95% CI] | W/L/T | verdict |")
    L.append("|---|---|---|---|---|")
    for k, p in d["paired"].items():
        lo, hi = p["ci95"]
        v = ("a better" if lo > 0 else "b better" if hi < 0 else "no detectable difference")
        L.append(f"| {k.split(':')[0]} ({p['a']} - {p['b']}) | {p['metric']} | {f4(p['mean_diff'])} [{f4(lo)}, {f4(hi)}] | {p['wins']}/{p['losses']}/{p['ties']} | {v} |")
    t = d["timing"]
    L.append("\n| Pipeline (per query, one at a time) | p50 ms | p95 ms |")
    L.append("|---|---|---|")
    for k, v in t["pipeline_latency_ms"].items():
        L.append(f"| {k} | {v['p50']:.1f} | {v['p95']:.1f} |")
    L.append("\n| Stage latency | p50 ms | p95 ms | mean ms |")
    L.append("|---|---|---|---|")
    for k, v in t["latency_ms"].items():
        if isinstance(v, dict): L.append(f"| {k} | {v['p50']:.2f} | {v['p95']:.2f} | {v['mean']:.2f} |")
        else: L.append(f"| {k} (mean only) | | | {v:.3f} |")
    L.append("\nOther timing: " + ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in t.items() if k not in ("latency_ms", "pipeline_latency_ms")))
    if "fusion" in d:
        fz = d["fusion"]; L.append(f"\nWeighted fusion: a tuned on tune split = {fz['alpha_tuned']}. Sweep (nDCG@10):\n")
        sp = list(fz["alpha_sweep"].keys())
        L.append("| a (dense weight) | " + " | ".join(sp) + " |"); L.append("|---|" + "---|" * len(sp))
        for a in fz["alpha_sweep"][sp[0]]:
            L.append(f"| {a} | " + " | ".join(f3(fz['alpha_sweep'][s][a]) for s in sp) + " |")
    L.append("\nBuckets by which first stage was better on nDCG@10 (mean nDCG@10 in bucket):\n")
    names = sorted({k for b in d["buckets"].values() for k in b if k != "n"})
    L.append("| bucket | n | " + " | ".join(names) + " |"); L.append("|---|---|" + "---|" * len(names))
    for bn, b in d["buckets"].items():
        L.append(f"| {bn} | {b['n']} | " + " | ".join("-" if b.get(x) is None else f3(b[x]) for x in names) + " |")
    L.append(f"\n(tie bucket with both BM25 and dense at 0: {d['tie_bucket_both_zero']})")
    if "rerank_gain_by_rrf_ndcg" in d:
        L.append("\nRerank@100 gain over hybrid RRF, by the query's hybrid nDCG@10:\n")
        L.append("| hybrid nDCG@10 range | n | mean gain | wins | losses |"); L.append("|---|---|---|---|---|")
        for b in d["rerank_gain_by_rrf_ndcg"]:
            g = "-" if b["mean_gain"] is None else f4(b["mean_gain"])
            L.append(f"| ({b['rrf_ndcg_range'][0]}, {b['rrf_ndcg_range'][1]}] | {b['n']} | {g} | {b['wins']} | {b['losses']} |")
        for key in ("rerank_worst5", "rerank_best5"):
            L.append(f"\n{key}:")
            for x in d[key]: L.append(f"- {x['qid']}: \"{x['query'][:140]}\" hybrid {f3(x['rrf'])} -> reranked {f3(x['reranked'])}")
    L.append("\nhybrid_worst5 (vs dense):")
    for x in d["hybrid_worst5"]: L.append(f"- {x['qid']}: \"{x['query'][:140]}\" dense {f3(x['dense'])}, bm25 {f3(x['bm25'])}, hybrid {f3(x['rrf'])}")
L.append(f"\nenv: {R['env']}")
if "wall_times_s" in R: L.append(f"\nwall times (s): {R['wall_times_s']}")
open(os.path.join(OUT, "tables.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
