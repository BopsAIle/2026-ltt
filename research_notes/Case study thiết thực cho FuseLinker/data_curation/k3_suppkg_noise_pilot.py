"""Pilot: do FL++ plausibility scores separate weakly-supported / suspicious SuppKG v1 test edges?

No gold labels exist for SuppKG edges. Weak labels from fp_provenance.tsv (one row per SemRep mention):
  L_single : triple supported by exactly one sentence (SemRep precision ~0.67-0.72 per extraction)
  L_lowconf: max BERT-filter confidence < 0.7 (all edges are >= 0.5)
  L_org    : TREATS / PREVENTS edge whose object is an organism (Mammal, ...) -> 'X TREATS mice' pattern
Plausibility = mean over head/tail queries of -log(filtered rank) from case-study/suppkg/out/ranks_*.npz
(FL++ 3 seeds, KLaR 3 seeds, Pop). Extra non-learned baselines: degree product, PPR(h,t), name-text cosine.
Also writes a sample (FL++-flagged vs random single-mention directed edges) with sentences for manual review.
usage: FuseLinker2026/.venv/bin/python k3_suppkg_noise_pilot.py
"""
import json, os, pickle
from collections import defaultdict
import numpy as np, pandas as pd, scipy.sparse as sp, torch
from scipy.stats import rankdata

ROOT = "/home/anhlq/Documents/2026-ltt"; DD = f"{ROOT}/FuseLinker2026/fuselinker/suppkg_v1"; RK = f"{ROOT}/case-study/suppkg/out"
OUT = os.path.dirname(os.path.abspath(__file__))
torch.set_num_threads(8)


def auroc(y, s):
    y = np.asarray(y).astype(bool); r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def ap(y, s):
    o = np.argsort(-np.asarray(s), kind="stable"); yy = np.asarray(y)[o].astype(float)
    return (np.cumsum(yy) / np.arange(1, len(yy) + 1) * yy).sum() / yy.sum()


e2i = dict(pickle.load(open(f"{DD}/entity2index.pkl", "rb")))
r2i = {k[1] if isinstance(k, tuple) else k: v for k, v in pickle.load(open(f"{DD}/relation2index.pkl", "rb")).items()}
i2e = {v: k for k, v in e2i.items()}; i2r = {v: k for k, v in r2i.items()}; N = len(e2i)
names = json.load(open(f"{DD}/fp_names_rich.json"))


def load(s):
    return np.array([[e2i[h], r2i[r], e2i[t]] for h, r, t in (l.rstrip("\n").split("\t") for l in open(f"{DD}/{s}.tsv") if l.strip())])


tr, te = load("train"), load("test")
E = len(te)
R = {}
for f in sorted(os.listdir(RK)):
    if f.startswith("ranks_") and f.endswith(".npz"):
        d = np.load(f"{RK}/{f}"); assert (d["triples"] == te).all(), f
        R[f[6:-4]] = d["ranks"]
print("rank files", list(R))

# provenance -> per-triple support
prov = pd.read_csv(f"{DD}/fp_provenance.tsv", sep="\t", usecols=["head", "relation", "tail", "split", "pmid", "conf", "sentence"])
prov = prov[prov.split == "test"]
g = prov.groupby(["head", "relation", "tail"])
sup = pd.DataFrame({"n_ment": g.size(), "n_pmid": g.pmid.nunique(), "maxconf": g.conf.max(), "sent": g.sentence.first(), "pmid": g.pmid.first()}).reset_index()
key = {(h, r, t): i for i, (h, r, t) in enumerate(zip(sup["head"], sup["relation"], sup["tail"]))}
idx = np.array([key.get((i2e[h], i2r[r], i2e[t]), -1) for h, r, t in te.tolist()])
print("test triples with provenance:", (idx >= 0).mean())
S = sup.iloc[np.maximum(idx, 0)].reset_index(drop=True)
deg = np.bincount(np.r_[tr[:, 0], tr[:, 2]], minlength=N)
ttype = np.array([names.get(i2e[t], {}).get("type", "") for t in te[:, 2]])
ORG = ("Mammal", "Animal", "Vertebrate", "Bird", "Fish", "Reptile", "Amphibian", "Bacterium", "Fungus", "Virus", "Eukaryote", "Archaeon", "Organism", "Plant")
rel = np.array([i2r[r] for r in te[:, 1]])
labels = {
    "L_single": (S.n_ment.values == 1),
    "L_single_pmid": (S.n_pmid.values == 1),
    "L_lowconf<0.7": (S.maxconf.values < 0.7),
    "L_org(TREATS/PREVENTS->organism)": np.isin(rel, ["TREATS", "PREVENTS"]) & np.array([any(o in x for o in ORG) for x in ttype]),
}

# plausibility (higher = more plausible); suspicion = -plausibility
plaus = {}
for fam in ("flplus", "klar"):
    ks = [k for k in R if k.startswith(fam)]
    plaus[fam] = np.mean([-(np.log(R[k][:E]) + np.log(R[k][E:])) / 2 for k in ks], 0)
    for k in ks: plaus[k] = -(np.log(R[k][:E]) + np.log(R[k][E:])) / 2
plaus["pop"] = -(np.log(R["pop"][:E]) + np.log(R["pop"][E:])) / 2
plaus["degprod"] = np.log1p(deg[te[:, 0]]) + np.log1p(deg[te[:, 2]])
plaus["mindeg"] = np.log1p(np.minimum(deg[te[:, 0]], deg[te[:, 2]]))
NM = np.load(f"{DD}/fp_name_rich_pubmedbert_768.npy").astype(np.float32); NM /= np.maximum(np.linalg.norm(NM, axis=1, keepdims=True), 1e-9)
plaus["textcos"] = (NM[te[:, 0]] * NM[te[:, 2]]).sum(1)
# PPR(h -> t) with FL++'s APPNP operator on the undirected train graph
A = sp.coo_matrix((np.ones(len(tr)), (tr[:, 0], tr[:, 2])), shape=(N, N)).tocsr(); A = ((A + A.T) > 0).astype(np.float32).tocoo()
dA = np.asarray(A.sum(1)).ravel(); rows = np.r_[A.row, np.arange(N)]; cols = np.r_[A.col, np.arange(N)]; dinv = (dA + 1.0) ** -0.5
OP = torch.sparse_coo_tensor(torch.as_tensor(np.stack([rows, cols])), torch.as_tensor(dinv[rows] * dinv[cols], dtype=torch.float32), (N, N)).coalesce()
heads = np.unique(te[:, 0]); hp = {h: i for i, h in enumerate(heads)}; ppr = np.zeros(E)
for s0 in range(0, len(heads), 512):
    hb = heads[s0:s0 + 512]; x = torch.zeros(N, len(hb)); x[torch.as_tensor(hb), torch.arange(len(hb))] = 1; z = x.clone()
    for _ in range(10): z = 0.85 * torch.sparse.mm(OP, z) + 0.15 * x
    sel = np.where((te[:, 0] >= 0) & np.isin(te[:, 0], hb))[0]
    ppr[sel] = z[te[sel, 2], [hp[h] - s0 for h in te[sel, 0]]].numpy()
plaus["ppr"] = np.log(ppr + 1e-12)

seen = (deg[te[:, 0]] > 0) & (deg[te[:, 2]] > 0)
subsets = {"all test": np.ones(E, bool), "seen nodes": seen, "seen & directed": seen & ~np.isin(rel, ["COEXISTS_WITH", "INTERACTS_WITH"])}
lines = [f"SuppKG v1 test: {E} triples; label prevalence: " + ", ".join(f"{k}={v.mean():.3f}" for k, v in labels.items())]
for ln, y in labels.items():
    for sn, m in subsets.items():
        if ln.startswith("L_org") and sn != "seen nodes": continue
        yy = y[m]
        lines.append(f"\n## {ln} | {sn}: n={m.sum()} pos={yy.sum()} ({yy.mean():.3f})")
        lines.append(f"{'scorer':10s} AUROC   AP     P@100")
        for k in ["flplus", "klar", "pop", "degprod", "mindeg", "ppr", "textcos", "flplus_seed42", "flplus_seed43", "flplus_seed44"]:
            s = -plaus[k][m]; o = np.argsort(-s, kind="stable")
            lines.append(f"{k:14s} {auroc(yy, s):.3f}  {ap(yy, s):.3f}  {yy[o[:100]].mean():.2f}")
# partial: does FL++ add anything beyond degree? AUROC within degree-product deciles (single-mention label)
lines.append("\n## L_single, seen&directed, AUROC within deciles of degprod (controls for node popularity)")
m = subsets["seen & directed"]; dq = pd.qcut(plaus["degprod"][m], 10, labels=False, duplicates="drop")
for k in ("flplus", "klar", "pop", "ppr", "textcos"):
    a = [auroc(labels["L_single"][m][dq == q], -plaus[k][m][dq == q]) for q in np.unique(dq) if 0 < labels["L_single"][m][dq == q].mean() < 1]
    lines.append(f"{k:10s} mean within-decile AUROC {np.mean(a):.3f}  (deciles {len(a)})")
open(f"{OUT}/k3_results.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

# review sample: single-mention, seen, directed, not organism-pattern
pool = np.where(m & labels["L_single"] & ~labels["L_org(TREATS/PREVENTS->organism)"])[0]
o = pool[np.argsort(plaus["flplus"][pool])]
rng = np.random.default_rng(0); rnd = rng.choice(pool, 30, replace=False)


def row(i, grp):
    h, r, t = te[i]
    return {"group": grp, "head": names.get(i2e[h], {}).get("name", i2e[h]), "rel": i2r[r], "tail": names.get(i2e[t], {}).get("name", i2e[t]),
            "flpp_meanrank": float(np.exp(-plaus["flplus"][i])), "pop_meanrank": float(np.exp(-plaus["pop"][i])), "maxconf": S.maxconf[i], "pmid": S.pmid[i], "sentence": S.sent[i]}


pd.DataFrame([row(i, "flpp_flag_top30") for i in o[:30]] + [row(i, "random30") for i in rnd] + [row(i, "flpp_most_plausible30") for i in o[-30:]]).to_csv(
    f"{OUT}/k3_review_sample.tsv", sep="\t", index=False)
np.savez(f"{OUT}/k3_scores.npz", test=te, **{k: v for k, v in plaus.items()}, **{k.split("(")[0]: v for k, v in labels.items()})
