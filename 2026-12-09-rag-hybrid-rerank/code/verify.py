"""Cheap re-check of results.json (no model runs): independent metric recompute, bootstrap seed stability, latency-pass time budget."""
import json, os, math, csv, numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
D = os.path.join(R, "..", "data")
res = json.load(open(os.path.join(R, "results.json")))
out = []
def qrels(ds):
    q = {}
    for r in csv.DictReader(open(os.path.join(D, ds, "qrels", "test.tsv")), delimiter="\t"):
        q.setdefault(r["query-id"], {})[r["corpus-id"]] = int(r["score"])
    return {k: v for k, v in q.items() if any(x > 0 for x in v.values())}
def ndcg(run, rel):
    g = [rel.get(d, 0) for d, _ in run[:10]]
    dcg = sum(x / math.log2(i + 2) for i, x in enumerate(g))
    ide = sorted(rel.values(), reverse=True)[:10]
    return dcg / sum(x / math.log2(i + 2) for i, x in enumerate(ide))
maxdiff = 0
for ds in ("scifact", "nfcorpus"):
    Q = qrels(ds); qids = sorted(Q)
    assert len(qids) == res["datasets"][ds]["n_queries"], (ds, len(qids))
    per = {}
    for name, m in res["datasets"][ds]["systems"].items():
        run = json.load(open(os.path.join(R, "runs", f"{ds}_test_{name}.json")))
        v = np.array([ndcg(run.get(q, []), Q[q]) for q in qids]); per[name] = v
        maxdiff = max(maxdiff, abs(v.mean() - m["ndcg10"]["mean"]))
    out.append(f"{ds}: n={len(qids)}, systems={len(per)}, independent nDCG@10 recompute max |diff| so far = {maxdiff:.2e}")
    rng = np.random.default_rng(12345); idx = rng.integers(0, len(qids), size=(10000, len(qids)))
    for a, b in [("rrf", "dense"), ("rrf+ms-marco-MiniLM-L-6-v2@100", "rrf"), ("rrf+ms-marco-MiniLM-L-6-v2@50", "rrf+ms-marco-MiniLM-L-6-v2@100"), ("bm25+ms-marco-MiniLM-L-6-v2@100", "bm25")]:
        x = per[a] - per[b]; mm = x[idx].mean(1)
        out.append(f"  seed-12345 paired CI {a} - {b}: {x.mean():+.4f} [{np.percentile(mm,2.5):+.4f}, {np.percentile(mm,97.5):+.4f}]")
    h = per["rrf"]; out.append(f"  queries where hybrid RRF nDCG@10 == 1: {(h > 0.999).sum()} / {len(h)}")
    info = json.load(open(os.path.join(R, f"rerank_{ds}_ms-marco-MiniLM-L-6-v2.json")))
    lat = info["latency_ms"]; tot = sum(sum(v) for v in lat.values()) / 1000
    n50 = len(lat["rrf_top50"]); per_pair = np.median(lat["rrf_top100"]) / 100
    est_extra = info["extra_pairs_scored"] * per_pair / 1000
    wt = res["wall_times_s"][f"rerank_{ds}_minilm"]
    out.append(f"  timed rerank passes total {tot:.0f} s; extra pairs {info['extra_pairs_scored']} ~{est_extra:.0f} s at the p50 per-pair rate ({per_pair:.1f} ms); step wall time {wt} s; unexplained ~{wt-tot-est_extra:.0f} s")
    for k, v in lat.items():
        v = np.array(v); out.append(f"  {k}: n={len(v)} p50 {np.median(v):.0f} p95 {np.percentile(v,95):.0f} max {v.max():.0f} mean {v.mean():.0f} ms; share >2x p50: {(v > 2*np.median(v)).mean():.1%}")
    out.append(f"  loadavg start {info['loadavg_start']} end {info['loadavg_end']}")
assert maxdiff < 1e-9, maxdiff
out.append("OK: all nDCG@10 means match results.json")
open(os.path.join(R, "verify.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
