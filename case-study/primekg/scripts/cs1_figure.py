"""fig_mrr_by_degree.png: c2 MRR (full filtered) by train degree of the answer node, PubMedBERT models.
Bucket '≤2' of the plan is split into 0 (= answer unseen) and 1–2 because 4,038 of its 4,634 queries have degree 0."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/anhlq/Documents/2026-ltt/case-study/primekg/scripts")
import cs1_common as C
from fuselinker_plus import evaluate as fev

kg = C.get_kg()
z = np.load(f"{C.RANKS}/_queries.npz")
Q, tidx = z["Q"], z["tidx"]
c2 = fev.slice_masks(kg.test_data, kg.seen)["c2_one_seen"][tidx]
deg = kg.train_degree[Q[:, 2]]
B = {"0\n(đáp án unseen)": deg == 0, "1–2": (deg >= 1) & (deg <= 2), "3–10": (deg >= 3) & (deg <= 10), ">10": deg > 10}
M = [("flpp_pubmedbert", "FL++", "#257de0"), ("b0_pubmedbert", "FuseLinker gốc (B0)", "#f47230"),
     ("klar_pubmedbert", "KLaR", "#00b894"), ("klarnn_pubmedbert", "KLaR + NN-text", "#f2a600"),
     ("text_pubmedbert", "Chỉ text", "#ee7fac"), ("pop", "Popularity", "#008a17")]
rows = []
for key, lab, _ in M:
    r = np.load(f"{C.RANKS}/{key}.npz")["full"]
    for b, m in B.items():
        mm = c2 & m
        rows.append({"model": lab, "bucket": b.replace("\n", " "), "n_queries": int(mm.sum()), "MRR": C.mrr(r[mm])})
df = pd.DataFrame(rows)
df.to_csv(f"{C.OUT}/fig_mrr_by_degree.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 4.6), dpi=160)
nb, nm = len(B), len(M)
width = 0.13
x = np.arange(nb)
for i, (key, lab, col) in enumerate(M):
    vals = df[df.model == lab].MRR.values
    ax.bar(x + (i - (nm - 1) / 2) * (width + 0.012), vals, width, color=col, label=lab, edgecolor="white", linewidth=1)
ns = df[df.model == "FL++"].n_queries.values
ax.set_xticks(x, [f"{b}\nn={n:,}" for b, n in zip(B, ns)], fontsize=9, color="#333333")
ax.set_ylabel("MRR (full filtered, c2)", color="#333333")
ax.set_xlabel("Bậc train của node đáp án", color="#333333")
ax.set_title("PrimeKG cold-start (c2): MRR theo bậc của đáp án — PubMedBERT", loc="left", fontsize=11, color="#191919")
ax.spines[["top", "right"]].set_visible(False)
ax.spines[["left", "bottom"]].set_color("#bbbbbb")
ax.tick_params(colors="#666666")
ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.8)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper left")
ax.set_ylim(0, max(0.35, df.MRR.max() * 1.15))
fig.tight_layout()
fig.savefig(f"{C.OUT}/fig_mrr_by_degree.png")
print(df.pivot(index="model", columns="bucket", values="MRR").round(3))
