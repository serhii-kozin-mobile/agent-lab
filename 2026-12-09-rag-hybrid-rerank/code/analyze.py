"""Metrics, bootstrap CIs, paired diffs, buckets, latency -> results/results.json"""
import os, glob, json, hashlib, platform
import numpy as np
from common import *
from metrics import ndcg_at, recall_at, mrr_at

B = 10000
rng = np.random.default_rng(0)
res = {"generated": time.strftime("%Y-%m-%d %H:%M %Z"), "bootstrap_resamples": B, "datasets": {}}

def ci(x, idx):
    m = x[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]

def pct(v, p): return float(np.percentile(v, p)) if len(v) else None

for ds in ("scifact", "nfcorpus"):
    split = SPLITS[ds][0]
    qrels = load_qrels(ds, split); qids = sorted(qrels); n = len(qids)
    queries = load_queries(ds)
    idx = rng.integers(0, n, size=(B, n))
    files = sorted(glob.glob(os.path.join(OUT, "runs", f"{ds}_{split}_*.json")))
    per = {}
    for f in files:
        name = os.path.basename(f)[len(f"{ds}_{split}_"):-5]
        run = load(f)
        per[name] = {
            "ndcg10": np.array([ndcg_at(run.get(q, []), qrels[q], 10) for q in qids]),
            "recall10": np.array([recall_at(run.get(q, []), qrels[q], 10) for q in qids]),
            "recall100": np.array([recall_at(run.get(q, []), qrels[q], 100) for q in qids]),
            "mrr10": np.array([mrr_at(run.get(q, []), qrels[q], 10) for q in qids]),
        }
    d = {"split": split, "n_queries": n, "corpus_sha256": hashlib.sha256(open(os.path.join(DATA, ds, "corpus.jsonl"), "rb").read()).hexdigest(), "systems": {}, "paired": {}}
    for name, m in per.items():
        d["systems"][name] = {k: {"mean": float(v.mean()), "ci95": ci(v, idx)} for k, v in m.items()}
    def paired(a, b, metric="ndcg10"):
        if a not in per or b not in per: return None
        x = per[a][metric] - per[b][metric]
        mm = x[idx].mean(axis=1)
        return {"a": a, "b": b, "metric": metric, "mean_diff": float(x.mean()),
                "ci95": [float(np.percentile(mm, 2.5)), float(np.percentile(mm, 97.5))],
                "p_boot_two_sided": float(min(1.0, 2 * min((mm <= 0).mean(), (mm >= 0).mean()))),
                "wins": int((x > 1e-9).sum()), "losses": int((x < -1e-9).sum()), "ties": int((np.abs(x) <= 1e-9).sum())}
    C = "ms-marco-MiniLM-L-6-v2"
    comps = {
        "H1_rrf_vs_dense": ("rrf", "dense"),
        "H2_rrf_rerank100_vs_rrf": (f"rrf+{C}@100", "rrf"),
        "H3a_dense_rerank100_vs_dense": (f"dense+{C}@100", "dense"),
        "H3b_bm25_rerank100_vs_bm25": (f"bm25+{C}@100", "bm25"),
        "H4_rrf_rerank50_vs_rerank100": (f"rrf+{C}@50", f"rrf+{C}@100"),
        "S_wsum_vs_rrf": ("wsum", "rrf"),
        "S_rrf_vs_bm25": ("rrf", "bm25"),
        "S_dense_vs_bm25": ("dense", "bm25"),
        "S_rrf_rerank100_vs_dense": (f"rrf+{C}@100", "dense"),
        "S_rrf_rerank50_vs_rrf": (f"rrf+{C}@50", "rrf"),
        "S_rrf_rerank100_vs_dense_rerank100": (f"rrf+{C}@100", f"dense+{C}@100"),
        "X_bge_reranker_base50_vs_minilm50": ("rrf+bge-reranker-base@50", f"rrf+{C}@50"),
        "X_bge_reranker_base50_vs_rrf": ("rrf+bge-reranker-base@50", "rrf"),
    }
    for k, (a, b) in comps.items():
        for metric in ("ndcg10", "recall10", "mrr10"):
            p = paired(a, b, metric)
            if p: d["paired"][f"{k}:{metric}"] = p
        if k.startswith("H1") or k.startswith("S_rrf_vs_bm25"):
            p = paired(a, b, "recall100")
            if p: d["paired"][f"{k}:recall100"] = p
    # buckets by which first stage was better
    bb, dd = per["bm25"]["ndcg10"], per["dense"]["ndcg10"]
    buckets = {"bm25_better": bb - dd > 1e-9, "dense_better": dd - bb > 1e-9, "tie": np.abs(bb - dd) <= 1e-9}
    d["buckets"] = {}
    for bn, mask in buckets.items():
        e = {"n": int(mask.sum())}
        for name in ("bm25", "dense", "rrf", "wsum", f"rrf+{C}@100"):
            if name in per: e[name] = float(per[name]["ndcg10"][mask].mean()) if mask.any() else None
        d["buckets"][bn] = e
    d["tie_bucket_both_zero"] = int(((bb == 0) & (dd == 0)).sum())
    # rerank gain by first-stage quality
    if f"rrf+{C}@100" in per:
        base = per["rrf"]["ndcg10"]; gain = per[f"rrf+{C}@100"]["ndcg10"] - base
        bins = [(-0.01, 0.0), (0.0, 0.5), (0.5, 0.999), (0.999, 1.01)]
        d["rerank_gain_by_rrf_ndcg"] = []
        for lo, hi in bins:
            m = (base > lo) & (base <= hi)
            d["rerank_gain_by_rrf_ndcg"].append({"rrf_ndcg_range": [lo, hi], "n": int(m.sum()),
                "mean_gain": float(gain[m].mean()) if m.any() else None,
                "wins": int((gain[m] > 1e-9).sum()), "losses": int((gain[m] < -1e-9).sum())})
        order = np.argsort(gain)
        d["rerank_worst5"] = [{"qid": qids[i], "query": queries[qids[i]], "rrf": float(base[i]), "reranked": float(base[i] + gain[i])} for i in order[:5]]
        d["rerank_best5"] = [{"qid": qids[i], "query": queries[qids[i]], "rrf": float(base[i]), "reranked": float(base[i] + gain[i])} for i in order[::-1][:5]]
        d["per_query_ndcg10_rrf_rerank100_minus_rrf"] = [float(x) for x in gain]
    hg = per["rrf"]["ndcg10"] - per["dense"]["ndcg10"]
    order = np.argsort(hg)
    d["hybrid_worst5"] = [{"qid": qids[i], "query": queries[qids[i]], "dense": float(dd[i]), "bm25": float(bb[i]), "rrf": float(dd[i] + hg[i])} for i in order[:5]]
    d["per_query_ndcg10_rrf_minus_dense"] = [float(x) for x in hg]
    d["per_query_ndcg10"] = {name: [float(x) for x in m["ndcg10"]] for name, m in per.items()}
    d["qids"] = qids
    # timing
    rt = load(os.path.join(OUT, f"retrieve_{ds}.json"))
    t = {"bm25_index_s": rt["bm25_index_s"], "dense_docs_per_s": rt["dense_docs_per_s"],
         **{k: rt[k] for k in ("dense_encode_mode", "dense_encode_s", "dense_encode_sample_docs", "dense_encode_sample_s", "dense_encode_s_extrapolated", "cache_check_min_cosine", "cache_check_mean_cosine") if k in rt},
         "n_docs": rt["n_docs"], "peak_rss_mb_retrieve": rt["peak_rss_mb"], "loadavg_end_retrieve": rt["loadavg_end"]}
    t["latency_ms"] = {k: {"p50": pct(v, 50), "p95": pct(v, 95), "mean": float(np.mean(v))} for k, v in rt["latency_ms"].items()}
    for f in glob.glob(os.path.join(OUT, f"rerank_{ds}_*.json")):
        rr = load(f); tag = rr["model"].split("/")[-1]
        if rr["fusion"]:
            d["fusion"] = rr["fusion"]; t["latency_ms"]["rrf_fusion_mean"] = rr["fusion"][f"rrf_ms_per_query_{split}"]
        for k, v in rr["latency_ms"].items():
            t["latency_ms"][f"{tag}:{k}"] = {"p50": pct(v, 50), "p95": pct(v, 95), "mean": float(np.mean(v))}
        t[f"peak_rss_mb_rerank_{tag}"] = rr["peak_rss_mb"]; t[f"loadavg_end_rerank_{tag}"] = rr["loadavg_end"]
        t[f"extra_pairs_scored_{tag}"] = rr["extra_pairs_scored"]
    # end-to-end per-query latency (sequential: bm25 then dense, + fusion, + rerank); arrays aligned on sorted qids
    bl, dl = np.array(rt["latency_ms"]["bm25_ms"]), np.array(rt["latency_ms"]["dense_ms"])
    fus = t["latency_ms"].get("rrf_fusion_mean", 0.0)
    pipe = {"bm25": bl, "dense": dl, "rrf": bl + dl + fus}
    for f in glob.glob(os.path.join(OUT, f"rerank_{ds}_*.json")):
        rr = load(f); tag = rr["model"].split("/")[-1]
        for k, v in rr["latency_ms"].items():
            depth = k.replace("rrf_top", "")
            pipe[f"rrf+{tag}@{depth}"] = bl + dl + fus + np.array(v)
    t["pipeline_latency_ms"] = {k: {"p50": pct(v, 50), "p95": pct(v, 95)} for k, v in pipe.items()}
    d["timing"] = t
    res["datasets"][ds] = d

res["env"] = {"python": platform.python_version(), "cpu_count": os.cpu_count(), "threads": THREADS}
try:
    import importlib.metadata as im
    res["env"]["packages"] = {p: im.version(p) for p in ("fastembed", "bm25s", "PyStemmer", "onnxruntime", "numpy")}
except Exception as e:
    res["env"]["packages_error"] = str(e)
extra = os.path.join(OUT, "wall_times.json")
if os.path.exists(extra): res["wall_times_s"] = load(extra)
dump(res, os.path.join(OUT, "results.json"))
for ds, d in res["datasets"].items():
    print(f"== {ds} (n={d['n_queries']})")
    for name, s in sorted(d["systems"].items(), key=lambda x: -x[1]["ndcg10"]["mean"]):
        print(f"  {name:38s} nDCG@10 {s['ndcg10']['mean']:.4f} [{s['ndcg10']['ci95'][0]:.4f},{s['ndcg10']['ci95'][1]:.4f}]  R@10 {s['recall10']['mean']:.3f}  R@100 {s['recall100']['mean']:.3f}  MRR@10 {s['mrr10']['mean']:.3f}")
    for k, p in d["paired"].items():
        if k.endswith(":ndcg10") or k.endswith("recall100"):
            print(f"  {k:48s} {p['mean_diff']:+.4f} [{p['ci95'][0]:+.4f},{p['ci95'][1]:+.4f}] W/L/T {p['wins']}/{p['losses']}/{p['ties']}")
    print("  latency", json.dumps(d["timing"]["latency_ms"]))
