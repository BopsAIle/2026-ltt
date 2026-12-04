"""Follow-ups to k1 (reads k1 outputs + FL++ embeddings):
 a) pairwise: does FL++ score (d, good) above (d, bad)?  by split (train = model was fit to (d, bad))
 b) detection on test+valid restricted to triples the ID-adjacency rule does NOT flag (errors 'without ID artefact')
 c) paired bootstrap CIs: FL++ vs best baseline for detection AUROC and repair global MRR
 d) synthetic 'realistic' corruptions of CLEAN test DTG triples: replace gene by (i) random gene, (ii) a gene of the
    same NCBI gene family, (iii) a gene with numerically adjacent ID; AUROC clean vs corrupted for FL++/PPR/Pop
usage: FuseLinker2026/.venv/bin/python k2_kegg_followups.py
"""
import json, os, sys
from collections import defaultdict
import numpy as np, pandas as pd, torch, scipy.sparse as sp
from scipy.stats import rankdata

ROOT = "/home/anhlq/Documents/2026-ltt"; OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT); os.environ.setdefault("DGLBACKEND", "pytorch")
from fuselinker_plus import data as fdata


def auroc(y, s):
    y = np.asarray(y).astype(bool); r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


kg = fdata.load_kg("kegg50k"); E2I = kg.kg.entity2index; I2E = [str(kg.kg.index2entity[i]) for i in range(kg.num_nodes)]; N = kg.num_nodes
R = {kg.kg.index2relation[i][1]: i for i in range(kg.num_rels)}["DRUG_TARGET_GENE"]
EMB = [torch.load(f"{ROOT}/case-study/kegg50k/emb/kegg50k__flpp_s{s}_emb.pt", map_location="cpu") for s in (42, 43, 44)]


def fl(h, t):   # ensemble-mean DistMult score of (h, DTG, t), arrays
    return np.mean([((e["emb"][h] * e["w"][R]) * e["emb"][t]).sum(1).numpy() for e in EMB], 0)


lines = []
trunc = json.load(open(f"{ROOT}/case-study/kegg50k/data/truncated_edges.json"))["DRUG_TARGET_GENE"]
rows = [(E2I[d], E2I[b], E2I[g], s) for d, b, g, s in trunc if g in E2I]
d_, b_, g_ = (np.array([r[i] for r in rows]) for i in range(3)); sp_ = np.array([r[3] for r in rows])
win = fl(d_, g_) > fl(d_, b_)
lines.append("# a) FL++ ensemble prefers true gene over truncated gene: s(d,good) > s(d,bad)")
for s in ("train", "valid", "test"):
    lines.append(f"{s}: {win[sp_ == s].mean():.3f} (n={(sp_ == s).sum()})")

k1 = np.load(f"{OUT}/k1_detection_scores.npz"); spl, y = k1["split"], k1["y"]
ev = spl != "train"; adj = k1["rule_prefix_adjacent"] > 0
lines.append("\n# b) test+valid detection on triples NOT flagged by the ID-adjacency rule")
m = ev & ~adj
lines.append(f"n={m.sum()} corrupt={y[m].sum()}")
for k in ("flpp_ens__score", "flpp_ens__rank", "pop__score", "ppr__score", "nncopy__score", "textcos__score", "rule_gene_no_nonDTG_edge", "rule_prefix_exists"):
    lines.append(f"{k:26s} AUROC {auroc(y[m], k1[k][m]):.3f}")

rng = np.random.default_rng(0)
lines.append("\n# c) bootstrap (2000x, resample triples) test+valid detection AUROC differences")
yy = y[ev]
for base in ("nncopy__score", "pop__score", "ppr__score", "rule_gene_no_nonDTG_edge"):
    a1, a2 = k1["flpp_ens__score"][ev], k1[base][ev]; ds = []
    for _ in range(2000):
        i = rng.integers(0, len(yy), len(yy))
        if 0 < yy[i].mean() < 1: ds.append(auroc(yy[i], a1[i]) - auroc(yy[i], a2[i]))
    lines.append(f"FL++ens score - {base}: {np.mean(ds):+.3f}  95% CI [{np.percentile(ds, 2.5):+.3f}, {np.percentile(ds, 97.5):+.3f}]")
rep = pd.read_csv(f"{OUT}/k1_repair_rows.tsv", sep="\t")
lines.append("\n# c2) repair global MRR, FL++ (3-seed mean RR) - PPR, bootstrap over corrupt triples")
for nm, sel in (("test+valid", rep.split != "train"), ("all", rep.split == rep.split)):
    sub = rep[sel]; f = np.mean([1 / sub[f"flpp_s{s}_rank_global"] for s in (42, 43, 44)], 0); p = 1 / sub["ppr_rank_global"].values
    ds = [np.mean((f - p)[i]) for i in (rng.integers(0, len(f), len(f)) for _ in range(2000))]
    lines.append(f"{nm}: FL++ {f.mean():.3f} PPR {p.mean():.3f} diff {np.mean(ds):+.3f} CI [{np.percentile(ds, 2.5):+.3f}, {np.percentile(ds, 97.5):+.3f}]  FL++ better on {(f > p).mean():.2f}, worse {(f < p).mean():.2f}")
    fl1 = np.mean([1 / sub[f"flpp_s{s}_rank_local"] for s in (42, 43, 44)], 0); pl = 1 / sub["ppr_rank_local"].values; fa = 1 / sub["family_rank_local"].values
    lines.append(f"   local MRR FL++ {fl1.mean():.3f} PPR {pl.mean():.3f} family {fa.mean():.3f}")

# d) synthetic corruptions of clean test DTG triples
names = json.load(open(f"{kg.data_dir}/fp_names_rich.json"))


def fam(x):
    p = names.get(x, {}).get("profile", ""); return p.split("Gene family:")[1].split(".")[0].strip() if "Gene family:" in p else None


genes = [i for i, x in enumerate(I2E) if x.startswith("HSA:")]
byfam = defaultdict(list)
for gi in genes:
    f = fam(I2E[gi])
    if f: byfam[f].append(gi)
num = {int(I2E[gi][4:]): gi for gi in genes}
known = defaultdict(set)
for h, r, t in kg.total_data.tolist():
    if r == R: known[h].add(t)
tr = kg.train_data
cnt = np.bincount(tr[tr[:, 1] == R, 2], minlength=N).astype(float)
A = sp.coo_matrix((np.ones(len(tr)), (tr[:, 0], tr[:, 2])), shape=(N, N)).tocsr(); A = ((A + A.T) > 0).astype(np.float32).tocoo()
dA = np.asarray(A.sum(1)).ravel(); rr = np.r_[A.row, np.arange(N)]; cc = np.r_[A.col, np.arange(N)]; dinv = (dA + 1.0) ** -0.5
OP = torch.sparse_coo_tensor(torch.as_tensor(np.stack([rr, cc])), torch.as_tensor(dinv[rr] * dinv[cc], dtype=torch.float32), (N, N)).coalesce()


def ppr(h, t):
    out = np.zeros(len(h)); u = np.unique(h); p = {x: i for i, x in enumerate(u)}
    x = torch.zeros(N, len(u)); x[torch.as_tensor(u), torch.arange(len(u))] = 1; z = x.clone()
    for _ in range(10): z = 0.85 * torch.sparse.mm(OP, z) + 0.15 * x
    return z[torch.as_tensor(t), torch.as_tensor([p[a] for a in h])].numpy()


te = kg.test_data; clean = [(h, t) for h, r, t in te.tolist() if r == R and (h, t) not in {(a, b) for a, b, c, s in rows}]
lines.append(f"\n# d) synthetic corruption of {len(clean)} clean test DTG triples (one corruption each; AUROC corrupted-vs-clean, suspicion = -score)")
for kind in ("random", "same_family", "adjacent_id"):
    ch, ct, cb = [], [], []
    for h, t in clean:
        if kind == "random": pool = genes
        elif kind == "same_family": pool = byfam.get(fam(I2E[t]), [])
        else:
            n0 = int(I2E[t][4:]); pool = [num[n0 + k] for k in range(-5, 6) if k and (n0 + k) in num]
        pool = [g for g in pool if g not in known[h] and g != t]
        if not pool: continue
        ch.append(h); ct.append(t); cb.append(pool[rng.integers(len(pool))])
    ch, ct, cb = map(np.array, (ch, ct, cb))
    H = np.r_[ch, ch]; T = np.r_[ct, cb]; lab = np.r_[np.zeros(len(ch)), np.ones(len(ch))]
    res = {"FL++": fl(H, T), "PPR": ppr(H, T), "Pop": cnt[T]}
    lines.append(f"{kind:12s} n={len(ch)}  " + "  ".join(f"{k} {auroc(lab, -v):.3f}" for k, v in res.items()))
open(f"{OUT}/k2_results.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
