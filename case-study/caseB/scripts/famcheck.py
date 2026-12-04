"""Does the drug already have a TRAIN target from the same gene family as the held-out target? (family-level transfer)"""
import sys, os, re, json, numpy as np
sys.path.insert(0, "/home/anhlq/Documents/2026-ltt"); os.environ.setdefault("DGLBACKEND", "pytorch")
from fuselinker_plus import data as fdata
for ds, rn in [x for x in [("kegg50k", "DRUG_TARGET_GENE"), ("hetionet_aligned", "CbG")] if len(sys.argv) < 2 or x[0] in sys.argv[1:]]:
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
    d = np.load(f"/home/anhlq/Documents/2026-ltt/case-study/caseB/out/perquery_{ds}.npz"); clean = ~d["lexleak"] & ~d["pairleak"] & ~d["alias"]
    m = np.where((d["qrel"] == r) & (d["side"] == 1) & clean)[0]
    famf = np.zeros(len(m), bool); stemf = np.zeros(len(m), bool)
    for j, k in enumerate(m):
        q, a = int(d["qnode"][k]), int(d["anode"][k]); fa, sa = fam(a)
        for t in tgt.get(q, []):
            ft, st = fam(t)
            if fa & ft: famf[j] = True
            if sa & st: stemf[j] = True
    sib = famf | stemf
    f = (1 / d["rk_flpp"][:, m]).mean(0); fs = (1 / d["rk_flppslot"][:, m]).mean(0); kl = (1 / d["rk_klar"][:, m]).mean(0)
    B = {k: 1 / d[f"rk_{k}"][0, m] for k in ("nncopy", "pc", "pop", "ppr", "pprrw")}
    rng = np.random.default_rng(0)
    for lab, s in [("ALL clean", np.ones(len(m), bool)), ("sibling-family target in train", sib), ("NO sibling-family target", ~sib)]:
        bb = {**{k: v[s] for k, v in B.items()}, "klar": kl[s]}
        best = max(bb, key=lambda k: bb[k].mean()); dd = fs[s] - bb[best]
        idx = rng.integers(0, s.sum(), (2000, s.sum())); lo, hi = np.percentile(dd[idx].mean(1), [2.5, 97.5])
        dp = fs[s] - bb["ppr"]; lo2, hi2 = np.percentile(dp[idx].mean(1), [2.5, 97.5])
        print(f"{ds} {rn} tail? CLEAN | {lab}: n={s.sum()} ({s.mean():.2f}) FL++ {f[s].mean():.3f} FL++slot {fs[s].mean():.3f} KLaR {kl[s].mean():.3f} "
              + " ".join(f"{k} {v.mean():.3f}" for k, v in bb.items() if k != "klar")
              + f" | best={best}: FL++slot-best {dd.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] W/L {(dd > 0).sum()}/{(dd < 0).sum()} | FL++slot-PPR {dp.mean():+.3f} [{lo2:+.3f}, {hi2:+.3f}]")
