import os, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import OUT, ROOT, load
R = load(os.path.join(OUT, "results.json"))
BG, FG, CY, VI, OR, GR = "#0D0E12", "#E8E8EC", "#22D3EE", "#A78BFA", "#FB923C", "#6B7280"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": GR, "axes.labelcolor": FG,
    "xtick.color": FG, "ytick.color": FG, "text.color": FG, "font.size": 11})
C = "ms-marco-MiniLM-L-6-v2"
NAMES = [("bm25", "BM25"), ("dense", "Dense (bge-small)"), ("rrf", "Hybrid RRF"), ("wsum", "Hybrid weighted"),
         (f"bm25+{C}@100", "BM25 + rerank"), (f"dense+{C}@100", "Dense + rerank"), (f"rrf+{C}@50", "Hybrid + rerank@50"),
         (f"rrf+{C}@100", "Hybrid + rerank@100"), ("rrf+bge-reranker-base@50", "Hybrid + bge-reranker-base@50")]
COND = "CPU only, 3 threads, shared 8-core box. bge-small-en-v1.5 (ONNX), MiniLM-L6 cross-encoder."
COND_CI = COND + " 95% bootstrap CI over queries."
os.makedirs(os.path.join(OUT, "charts"), exist_ok=True)

# 1. nDCG@10 bars
fig, axes = plt.subplots(1, 2, figsize=(13, 6))
for ax, (ds, d) in zip(axes, R["datasets"].items()):
    rows = [(lab, d["systems"][k]) for k, lab in NAMES if k in d["systems"]]
    y = np.arange(len(rows))[::-1]
    for yi, (lab, s) in zip(y, rows):
        m, (lo, hi) = s["ndcg10"]["mean"], s["ndcg10"]["ci95"]
        col = OR if "rerank" in lab else (VI if "Hybrid" in lab else CY)
        ax.barh(yi, m, color=col, alpha=0.9)
        ax.errorbar(m, yi, xerr=[[m - lo], [hi - m]], color=FG, capsize=3, lw=1)
        ax.text(hi + 0.005, yi, f"{m:.3f}", va="center", fontsize=10)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
    lo_x = min(s["ndcg10"]["ci95"][0] for _, s in rows)
    ax.set_xlim(max(0, lo_x - 0.05), max(s["ndcg10"]["ci95"][1] for _, s in rows) + 0.06)
    ax.set_title(f"{ds} ({d['n_queries']} test queries)", color=FG)
    ax.set_xlabel("nDCG@10")
fig.suptitle("Hybrid vs dense vs rerank, nDCG@10", fontsize=15, color=FG)
fig.text(0.5, 0.01, COND_CI, ha="center", fontsize=9, color=GR)
fig.tight_layout(rect=(0, 0.03, 1, 0.95)); fig.savefig(os.path.join(OUT, "charts", "ndcg10_bars.png"), dpi=150); plt.close(fig)

# 2. latency vs quality
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, (ds, d) in zip(axes, R["datasets"].items()):
    pl = d["timing"]["pipeline_latency_ms"]
    for k, lab in NAMES:
        if k not in pl or k not in d["systems"]: continue
        x, y = pl[k]["p50"], d["systems"][k]["ndcg10"]["mean"]
        col = OR if "rerank" in lab else (VI if "Hybrid" in lab else CY)
        ax.scatter(x, y, s=80, color=col, zorder=3)
        ax.plot([x, pl[k]["p95"]], [y, y], color=col, lw=1, alpha=0.6)
        ax.annotate(lab, (x, y), textcoords="offset points", xytext=(6, 6), fontsize=9)
    ax.set_xscale("log"); ax.set_xlabel("latency per query, ms (dot = p50, line to p95, log scale)"); ax.set_ylabel("nDCG@10")
    ax.set_title(ds, color=FG); ax.grid(alpha=0.15)
fig.suptitle("What each pipeline costs in latency", fontsize=15, color=FG)
fig.text(0.5, 0.01, COND + " Hybrid latency = BM25 + dense run one after the other.", ha="center", fontsize=9, color=GR)
fig.tight_layout(rect=(0, 0.04, 1, 0.94)); fig.savefig(os.path.join(OUT, "charts", "latency_vs_ndcg.png"), dpi=150); plt.close(fig)

# 3. per-query wins/losses
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, (ds, d) in zip(axes, R["datasets"].items()):
    a = np.array(d["per_query_ndcg10_rrf_minus_dense"]); b = np.array(d.get("per_query_ndcg10_rrf_rerank100_minus_rrf", []))
    bins = np.linspace(-1, 1, 41)
    ax.hist(a[np.abs(a) > 1e-9], bins=bins, color=VI, alpha=0.75, label=f"hybrid - dense ({(a>1e-9).sum()} up / {(a<-1e-9).sum()} down / {(np.abs(a)<=1e-9).sum()} same)")
    if len(b): ax.hist(b[np.abs(b) > 1e-9], bins=bins, color=OR, alpha=0.6, label=f"rerank@100 - hybrid ({(b>1e-9).sum()} up / {(b<-1e-9).sum()} down / {(np.abs(b)<=1e-9).sum()} same)")
    ax.axvline(0, color=FG, lw=0.8); ax.set_xlabel("per-query change in nDCG@10 (unchanged queries not drawn)"); ax.set_ylabel("queries")
    ax.set_title(ds, color=FG); ax.legend(fontsize=9, facecolor=BG, edgecolor=GR)
fig.suptitle("Per query, every change helps some and hurts others", fontsize=15, color=FG)
fig.text(0.5, 0.01, COND, ha="center", fontsize=9, color=GR)
fig.tight_layout(rect=(0, 0.04, 1, 0.94)); fig.savefig(os.path.join(OUT, "charts", "per_query_deltas.png"), dpi=150); plt.close(fig)
print("charts written")
