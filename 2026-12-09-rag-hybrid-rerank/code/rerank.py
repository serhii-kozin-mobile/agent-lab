"""Fusion (RRF, weighted) + cross-encoder rerank. Timed passes on hybrid-RRF candidates at depth 50 and 100.
Writes results/runs/<ds>_<split>_<sys>.json, results/rerank_<ds>_<model>.json"""
import sys, time, os
import numpy as np
from common import *
from fastembed.rerank.cross_encoder import TextCrossEncoder

ds = sys.argv[1]
model = sys.argv[2] if len(sys.argv) > 2 else "Xenova/ms-marco-MiniLM-L-6-v2"
depths = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "50,100").split(",")]
bases = (sys.argv[4] if len(sys.argv) > 4 else "bm25,dense,rrf").split(",")
tag = model.split("/")[-1]
test_split, tune_split = SPLITS[ds]
ids, texts = load_corpus(ds)
doc = dict(zip(ids, texts))
queries = load_queries(ds)
R = lambda split, s: load(os.path.join(OUT, "runs", f"{ds}_{split}_{s}.json"))

def rrf(a, b, k=60, n=100):
    sc = {}
    for lst in (a, b):
        for r, (d, _) in enumerate(lst):
            sc[d] = sc.get(d, 0.0) + 1.0 / (k + r + 1)
    return [[d, s] for d, s in sorted(sc.items(), key=lambda x: -x[1])[:n]]

def mm(lst):
    if not lst: return {}
    s = np.array([x[1] for x in lst]); lo, hi = s.min(), s.max()
    return {d: (v - lo) / (hi - lo) if hi > lo else 1.0 for d, v in lst}

def wsum(a, b, alpha, n=100):  # alpha * dense + (1-alpha) * bm25
    na, nb = mm(a), mm(b)
    sc = {d: alpha * nb.get(d, 0.0) + (1 - alpha) * na.get(d, 0.0) for d in set(na) | set(nb)}
    return [[d, s] for d, s in sorted(sc.items(), key=lambda x: (-x[1], x[0]))[:n]]

fusion = {}
if tag == "ms-marco-MiniLM-L-6-v2":
    from metrics import ndcg_at
    for split in (test_split, tune_split):
        b, d = R(split, "bm25"), R(split, "dense")
        t = time.perf_counter()
        run = {q: rrf(b.get(q, []), d[q]) for q in d}
        fusion[f"rrf_ms_per_query_{split}"] = (time.perf_counter() - t) * 1000 / len(d)
        dump(run, os.path.join(OUT, "runs", f"{ds}_{split}_rrf.json"))
    # weighted: tune alpha on tune split, sweep also on test (reported as optimistic)
    sweep = {}
    for split in (tune_split, test_split):
        qrels = load_qrels(ds, split); b, d = R(split, "bm25"), R(split, "dense")
        sweep[split] = {}
        for a in [round(x * 0.1, 1) for x in range(11)]:
            run = {q: wsum(b.get(q, []), d[q], a) for q in d}
            sweep[split][str(a)] = float(np.mean([ndcg_at(run[q], qrels[q], 10) for q in qrels]))
    best = max(sweep[tune_split], key=lambda a: (sweep[tune_split][a], -abs(float(a) - 0.5)))
    fusion["alpha_sweep"] = sweep; fusion["alpha_tuned"] = float(best)
    for split in (test_split,):
        b, d = R(split, "bm25"), R(split, "dense")
        dump({q: wsum(b.get(q, []), d[q], float(best)) for q in d}, os.path.join(OUT, "runs", f"{ds}_{split}_wsum.json"))
    print(f"[{ds}] alpha tuned on {tune_split} = {best}; sweep {sweep}", flush=True)

ce = TextCrossEncoder(model, cache_dir=CE_CACHE, threads=THREADS)
qrels = load_qrels(ds, test_split)
qids = sorted(qrels)
info = {"dataset": ds, "model": model, "fusion": fusion, "latency_ms": {}, "loadavg_start": os.getloadavg()}

def score(q, cands, bs):
    return [float(x) for x in ce.rerank(q, [doc[c] for c in cands], batch_size=bs)]

# timed passes on hybrid-RRF candidates (one query at a time)
rrf_run = R(test_split, "rrf")
cache = {}
_ = score("warm up", [ids[0]] * 8, 8)
for depth in depths:
    lat = []
    for q in qids:
        cands = [d for d, _ in rrf_run[q][:depth]]
        t = time.perf_counter(); s = score(queries[q], cands, 32); lat.append((time.perf_counter() - t) * 1000)
        for c, v in zip(cands, s): cache.setdefault(q, {})[c] = v
    info["latency_ms"][f"rrf_top{depth}"] = lat
    print(f"[{ds}] {tag} top{depth}: p50 {np.median(lat):.0f} ms p95 {np.percentile(lat,95):.0f} ms", flush=True)

# score remaining candidates of other bases (untimed, cached pointwise scores)
extra = 0
for base in bases:
    run = R(test_split, base)
    for q in qids:
        need = [d for d, _ in run.get(q, [])[:max(depths)] if d not in cache.get(q, {})]
        if need:
            for c, v in zip(need, score(queries[q], need, 32)): cache.setdefault(q, {})[c] = v
            extra += len(need)
info["extra_pairs_scored"] = extra
dump(cache, os.path.join(OUT, "ce_scores", f"{ds}_{tag}.json"))
for base in bases:
    run = R(test_split, base)
    for depth in depths:
        out = {}
        for q in qids:
            cands = [d for d, _ in run.get(q, [])[:depth]]
            rer = sorted(cands, key=lambda c: -cache[q][c])
            out[q] = [[c, cache[q][c]] for c in rer] + [x for x in run.get(q, [])[depth:]]
        dump(out, os.path.join(OUT, "runs", f"{ds}_{test_split}_{base}+{tag}@{depth}.json"))
info["peak_rss_mb"] = peak_rss_mb()
info["loadavg_end"] = os.getloadavg()
dump(info, os.path.join(OUT, f"rerank_{ds}_{tag}.json"))
print(f"[{ds}] {tag} done, extra pairs {extra}, peak RSS {info['peak_rss_mb']:.0f} MB", flush=True)
