"""Are held-out errors whose wrong gene ALSO carries truncation errors in train (systematic) harder for FL++?"""
import json, os, pickle, numpy as np
from collections import Counter
from scipy.stats import rankdata
OUT = os.path.dirname(os.path.abspath(__file__)); ROOT = "/home/anhlq/Documents/2026-ltt"
e2i = dict(pickle.load(open(f"{ROOT}/FuseLinker2026/fuselinker/kegg50k/entity2index.pkl", "rb")))
z = np.load(f"{OUT}/k1_detection_scores.npz"); dtg, spl, y = z["dtg"], z["split"], z["y"]
trunc = json.load(open(f"{ROOT}/case-study/kegg50k/data/truncated_edges.json"))["DRUG_TARGET_GENE"]
ntr = Counter(e2i[b] for d, b, g, s in trunc if s == "train")
def auroc(yy, s):
    r = rankdata(s); n1 = yy.sum(); n0 = len(yy) - n1; return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
ev = spl != "train"; sysm = np.array([ntr[g] > 0 for g in dtg[:, 1]])
print("held-out corrupt:", y[ev].sum(), " of which wrong gene also has train truncation edges:", (y[ev] & sysm[ev]).sum())
print("median #train truncation edges on that gene:", np.median([ntr[g] for g in dtg[ev & (y == 1), 1]]))
for nm, m in (("systematic (gene has train errors)", ev & ((y == 0) | sysm)), ("isolated (gene has none)", ev & ((y == 0) | ~sysm))):
    print(nm, "n_corrupt", y[m].sum(), " ".join(f"{k}={auroc(y[m], z[k][m]):.3f}" for k in ("flpp_ens__score", "flpp_ens__rank", "pop__score", "ppr__score", "nncopy__score", "rule_gene_no_nonDTG_edge")))
