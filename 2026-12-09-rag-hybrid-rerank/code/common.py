import json, os, csv, resource, time
os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "results")
THREADS = int(os.environ.get("THREADS", "3"))
EMB_CACHE = os.environ.get("EMB_CACHE", os.path.join(DATA, "models"))
CE_CACHE = os.environ.get("CE_CACHE", os.path.join(DATA, "models"))
BGE_INSTR = "Represent this sentence for searching relevant passages: "
SPLITS = {"scifact": ("test", "train"), "nfcorpus": ("test", "dev")}

def load_corpus(ds):
    ids, texts = [], []
    with open(os.path.join(DATA, ds, "corpus.jsonl")) as f:
        for line in f:
            d = json.loads(line)
            ids.append(d["_id"])
            texts.append((d.get("title") or "") + " " + (d.get("text") or ""))
    return ids, texts

def load_queries(ds):
    q = {}
    with open(os.path.join(DATA, ds, "queries.jsonl")) as f:
        for line in f:
            d = json.loads(line)
            q[d["_id"]] = d["text"]
    return q

def load_qrels(ds, split):
    qr = {}
    with open(os.path.join(DATA, ds, "qrels", split + ".tsv")) as f:
        r = csv.reader(f, delimiter="\t")
        next(r)
        for qid, did, s in r:
            qr.setdefault(qid, {})[did] = int(s)
    # keep queries with at least one positive
    return {q: d for q, d in qr.items() if any(v > 0 for v in d.values())}

def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

def dump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f)

def load(path):
    with open(path) as f:
        return json.load(f)
