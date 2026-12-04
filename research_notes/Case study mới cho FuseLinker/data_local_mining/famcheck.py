"""Does the drug already have a TRAIN target from the same gene family as the held-out target? (family-level transfer)"""
import sys, os, re, json, numpy as np
sys.path.insert(0, "/home/anhlq/Documents/2026-ltt"); os.environ.setdefault("DGLBACKEND", "pytorch")
from fuselinker_plus import data as fdata
for ds, rn in [("kegg50k", "DRUG_TARGET_GENE"), ("hetionet_aligned", "CbG")]:
    kg = fdata.load_kg(ds); N = kg.num_nodes; te = np.asarray(kg.test_data); tr = np.asarray(kg.train_data); E = len(te)
    rel = [kg.kg.index2relation[i][1] for i in range(kg.num_rels)]; r = rel.index(rn)
    ENT = [str(kg.kg.index2entity[i]) for i in range(N)]; NJ = json.load(open(f"{kg.data_dir}/fp_names_rich.json"))
    def fam(i):
        p = NJ.get(ENT[i], {}).get("profile") or ""
        m = re.search(r"Gene family: ([^.]*)\.", p); s = set(x.strip() for x in m.group(1).split(";")) if m else set()
        sym = (NJ.get(ENT[i], {}).get("name") or "").split(" (")[0]
        stem = re.match(r"[A-Z]+", sym); s2 = {stem.group(0)} if stem and len(stem.group(0)) >= 3 else set()
        return s, s2
    tgt = {}
    for h, rr, t in tr.tolist():
        if rr == r: tgt.setdefault(h, []).append(t)
    d = np.load(f"perquery_{ds}.npz"); clean = ~d["lexleak"] & ~d["pairleak"] & ~d["alias"]
    m = np.where((d["qrel"] == r) & (d["side"] == 1) & clean)[0]
    famf = np.zeros(len(m), bool); stemf = np.zeros(len(m), bool)
    for j, k in enumerate(m):
        q, a = int(d["qnode"][k]), int(d["anode"][k]); fa, sa = fam(a)
        for t in tgt.get(q, []):
            ft, st = fam(t)
            if fa & ft: famf[j] = True
            if sa & st: stemf[j] = True
    sib = famf | stemf
    f = (1 / d["rk_flpp"][:, m]).mean(0); kl = (1 / d["rk_klar"][:, m]).mean(0); nn = 1 / d["rk_nncopy"][0, m]; pc = 1 / d["rk_pc"][0, m]; po = 1 / d["rk_pop"][0, m]
    for lab, s in [("sibling-family target in train", sib), ("NO sibling-family target", ~sib)]:
        print(f"{ds} {rn} tail? CLEAN | {lab}: n={s.sum()} ({s.mean():.2f}) FL++ {f[s].mean():.3f} KLaR {kl[s].mean():.3f} nncopy {nn[s].mean():.3f} PC {pc[s].mean():.3f} Pop {po[s].mean():.3f}  W/L FL vs best-base {(f[s] > np.maximum.reduce([kl[s], nn[s], pc[s], po[s]])).sum()}/{(f[s] < np.maximum.reduce([kl[s], nn[s], pc[s], po[s]])).sum()}")
    rng = np.random.default_rng(0); s = ~sib; dd = f[s] - np.maximum.reduce([kl[s].mean() * 0 + kl[s], nn[s], pc[s], po[s]])
    dd2 = f[s] - kl[s]; idx = rng.integers(0, s.sum(), (1000, s.sum()))
    print("   no-sibling: FL++ - KLaR mean %.3f CI [%.3f, %.3f]" % (dd2.mean(), *np.percentile(dd2[idx].mean(1), [2.5, 97.5])))
