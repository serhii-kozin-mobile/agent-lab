"""First stage: BM25 (bm25s) and dense (bge-small-en-v1.5, fastembed ONNX). Writes results/runs/<ds>_<split>_<sys>.json"""
import sys, time, os
import numpy as np
from common import *
import bm25s, Stemmer
from fastembed import TextEmbedding

ds = sys.argv[1]
K = 100
test_split, tune_split = SPLITS[ds]
ids, texts = load_corpus(ds)
queries = load_queries(ds)
info = {"dataset": ds, "n_docs": len(ids)}
stemmer = Stemmer.Stemmer("english")

# ---- BM25
t0 = time.perf_counter()
ctok = bm25s.tokenize(texts, stopwords="en", stemmer=stemmer, show_progress=False)
bm = bm25s.BM25(k1=1.2, b=0.75, method="lucene")
bm.index(ctok, show_progress=False)
info["bm25_index_s"] = time.perf_counter() - t0
print(f"[{ds}] bm25 index {info['bm25_index_s']:.2f}s", flush=True)

def bm25_one(q):
    qt = bm25s.tokenize([q], stopwords="en", stemmer=stemmer, return_ids=False, show_progress=False)
    if not qt[0]:
        return []
    r, s = bm.retrieve(qt, k=K, show_progress=False, n_threads=1)
    return [[ids[i], float(x)] for i, x in zip(r[0], s[0]) if x > 0]

# ---- dense
emb = TextEmbedding("BAAI/bge-small-en-v1.5", cache_dir=EMB_CACHE, threads=THREADS)
npy = os.path.join(DATA, f"{ds}_bge_small.npy")
REUSE = os.environ.get("REUSE_EMB", "0") == "1" and os.path.exists(npy)
SAMPLE = int(os.environ.get("ENCODE_SAMPLE", "512"))
if REUSE:
    # Reuse the cached corpus embeddings (same model/build/code), but re-encode a fixed sample of docs
    # to (1) time the encoder on this box today and (2) check the cache matches a fresh encode.
    D = np.load(npy).astype(np.float32)
    assert D.shape[0] == len(ids), (D.shape, len(ids))
    t0 = time.perf_counter()
    S = np.vstack(list(emb.embed(texts[:SAMPLE], batch_size=32))).astype(np.float32)
    dt = time.perf_counter() - t0
    S /= np.linalg.norm(S, axis=1, keepdims=True)
    cos = (S * D[:SAMPLE]).sum(axis=1)
    info["dense_encode_mode"] = f"cached corpus embeddings reused; fresh encode of first {SAMPLE} docs timed"
    info["dense_encode_sample_docs"] = SAMPLE
    info["dense_encode_sample_s"] = dt
    info["dense_docs_per_s"] = SAMPLE / dt
    info["dense_encode_s_extrapolated"] = len(ids) / info["dense_docs_per_s"]
    info["cache_check_min_cosine"] = float(cos.min())
    info["cache_check_mean_cosine"] = float(cos.mean())
    print(f"[{ds}] dense cache reused; sample {SAMPLE} docs in {dt:.1f}s ({info['dense_docs_per_s']:.1f} docs/s); cache vs fresh cosine min {cos.min():.6f}", flush=True)
else:
    t0 = time.perf_counter()
    D = np.vstack(list(emb.embed(texts, batch_size=32))).astype(np.float32)
    info["dense_encode_mode"] = "full corpus encode"
    info["dense_encode_s"] = time.perf_counter() - t0
    info["dense_docs_per_s"] = len(ids) / info["dense_encode_s"]
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    np.save(npy, D)
    print(f"[{ds}] dense encode {info['dense_encode_s']:.1f}s ({info['dense_docs_per_s']:.1f} docs/s)", flush=True)

def dense_one(q):
    v = next(iter(emb.embed([BGE_INSTR + q], batch_size=1)))
    v = v / np.linalg.norm(v)
    s = D @ v
    top = np.argpartition(-s, K)[:K]
    top = top[np.argsort(-s[top])]
    return [[ids[i], float(s[i])] for i in top]

lat = {"bm25_ms": [], "dense_ms": []}
for split in (test_split, tune_split):
    qrels = load_qrels(ds, split)
    qids = sorted(qrels)
    runs = {"bm25": {}, "dense": {}}
    for qid in qids:
        t = time.perf_counter(); runs["bm25"][qid] = bm25_one(queries[qid]); tb = time.perf_counter() - t
        t = time.perf_counter(); runs["dense"][qid] = dense_one(queries[qid]); td = time.perf_counter() - t
        if split == test_split:
            lat["bm25_ms"].append(tb * 1000); lat["dense_ms"].append(td * 1000)
    for k, v in runs.items():
        dump(v, os.path.join(OUT, "runs", f"{ds}_{split}_{k}.json"))
    info[f"n_queries_{split}"] = len(qids)
    print(f"[{ds}] {split}: {len(qids)} queries done", flush=True)

info["latency_ms"] = lat
info["peak_rss_mb"] = peak_rss_mb()
info["loadavg_end"] = os.getloadavg()
dump(info, os.path.join(OUT, f"retrieve_{ds}.json"))
print(f"[{ds}] peak RSS {info['peak_rss_mb']:.0f} MB, load {info['loadavg_end']}", flush=True)
