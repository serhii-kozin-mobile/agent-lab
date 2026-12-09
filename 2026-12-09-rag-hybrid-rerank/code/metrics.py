import math
def ndcg_at(run, rel, k=10):
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, (d, _) in enumerate(run[:k]))
    ideal = sorted([v for v in rel.values() if v > 0], reverse=True)[:k]
    idcg = sum(v / math.log2(i + 2) for i, v in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0
def recall_at(run, rel, k):
    pos = {d for d, v in rel.items() if v > 0}
    return len(pos & {d for d, _ in run[:k]}) / len(pos)
def mrr_at(run, rel, k=10):
    for i, (d, _) in enumerate(run[:k]):
        if rel.get(d, 0) > 0: return 1.0 / (i + 1)
    return 0.0
