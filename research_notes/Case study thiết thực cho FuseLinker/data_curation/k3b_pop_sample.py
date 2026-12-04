"""Companion to k3: Pop-flagged top-30 from the same review pool (single-mention, seen, directed, not organism)."""
import json, os, pickle, numpy as np, pandas as pd
OUT = os.path.dirname(os.path.abspath(__file__)); DD = "/home/anhlq/Documents/2026-ltt/FuseLinker2026/fuselinker/suppkg_v1"
z = np.load(f"{OUT}/k3_scores.npz"); te = z["test"]
e2i = dict(pickle.load(open(f"{DD}/entity2index.pkl", "rb"))); i2e = {v: k for k, v in e2i.items()}
r2i = {k[1] if isinstance(k, tuple) else k: v for k, v in pickle.load(open(f"{DD}/relation2index.pkl", "rb")).items()}; i2r = {v: k for k, v in r2i.items()}
names = json.load(open(f"{DD}/fp_names_rich.json"))
tr = np.array([[e2i[h], r2i[r], e2i[t]] for h, r, t in (l.rstrip("\n").split("\t") for l in open(f"{DD}/train.tsv") if l.strip())])
deg = np.bincount(np.r_[tr[:, 0], tr[:, 2]], minlength=len(e2i))
rel = np.array([i2r[r] for r in te[:, 1]])
m = (deg[te[:, 0]] > 0) & (deg[te[:, 2]] > 0) & ~np.isin(rel, ["COEXISTS_WITH", "INTERACTS_WITH"])
pool = np.where(m & z["L_single"] & ~z["L_org"])[0]
fl_top = set(pool[np.argsort(z["flplus"][pool])][:30].tolist())
o = [i for i in pool[np.argsort(z["pop"][pool], kind="stable")] if i not in fl_top][:30]
prov = pd.read_csv(f"{DD}/fp_provenance.tsv", sep="\t"); prov = prov[prov.split == "test"].drop_duplicates(["head", "relation", "tail"]).set_index(["head", "relation", "tail"])
rows = []
for i in o:
    h, r, t = te[i]; s = prov.loc[(i2e[h], i2r[r], i2e[t])]
    rows.append({"group": "pop_flag_top30_notin_flpp", "head": names.get(i2e[h], {}).get("name", i2e[h]), "rel": i2r[r], "tail": names.get(i2e[t], {}).get("name", i2e[t]),
                 "flpp_meanrank": float(np.exp(-z["flplus"][i])), "pop_meanrank": float(np.exp(-z["pop"][i])), "sentence": s.sentence})
pd.DataFrame(rows).to_csv(f"{OUT}/k3b_pop_review_sample.tsv", sep="\t", index=False)
print("overlap of FL++ top-30 and Pop top-30:", len(fl_top & set(pool[np.argsort(z['pop'][pool], kind='stable')][:30].tolist())))
for j, r in enumerate(rows): print(j, r["head"][:35], r["rel"], r["tail"][:35], "| fl=%.0f pop=%.0f |" % (r["flpp_meanrank"], r["pop_meanrank"]), r["sentence"][:230])
