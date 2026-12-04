"""Per-slice FL++ vs best non-learned baseline for kegg50k / hetionet_aligned / suppkg_v1 (output of slice_scorer.py)
+ leak flags / degrees from research_notes/Case study mới cho FuseLinker/data_local_mining/perquery_<ds>.npz.
usage: slice_analyze.py DATASET  -> slices_<ds>_niche.csv + printed table"""
import sys, os, json, numpy as np, pandas as pd
from niche_stats import compare, fmt
OUT = os.path.dirname(os.path.abspath(__file__)); ds = sys.argv[1]
MIN_N = int(os.environ.get("MIN_N", "50"))
S = np.load(f"{OUT}/scores_{ds}.npz"); P = np.load(f"/home/anhlq/Documents/2026-ltt/research_notes/Case study mới cho FuseLinker/data_local_mining/perquery_{ds}.npz")
Q = S["Q"]; qidx = S["qidx"]; RN = list(S["rel_names"]); types = S["types"]; seen = S["seen"]
assert (P["qnode"][qidx] == Q[:, 0]).all() and (P["anode"][qidx] == Q[:, 2]).all(), "order mismatch"
clean = ~(P["lexleak"] | P["pairleak"] | P["alias"])[qidx]
adeg, qdeg, path2 = P["adeg"][qidx], P["qdeg"][qidx], P["path2"][qidx]
klar = 1 / (1 / P["rk_klar"][:, qidx]).mean(0)
pc, aa = P["rk_pc"][0][qidx], P["rk_aa"][0][qidx]
seeds = sorted({k.split("__")[0] for k in S.files if k.startswith("flpp_s")})
names = json.load(open(f"/home/anhlq/Documents/2026-ltt/FuseLinker2026/fuselinker/{ds}/fp_names_rich.json"))
import pickle
i2e = pickle.load(open(f"/home/anhlq/Documents/2026-ltt/FuseLinker2026/fuselinker/{ds}/index2entity.pkl", "rb"))
plen = np.array([len(names.get(str(i2e[u]), {"profile": ""})["profile"]) for u in Q[:, 0]])
rel = np.array([RN[r] for r in Q[:, 1]]); side = Q[:, 3]
qt = np.array([types[u] for u in Q[:, 0]]); at = np.array([types[a] for a in Q[:, 2]])
slices = {"ALL": np.ones(len(Q), bool), "CLEAN": clean, "CLEAN & no 2-hop path": clean & ~path2,
          "answer deg<=2": adeg <= 2, "answer deg 3-10": (adeg > 2) & (adeg <= 10), "answer deg>10": adeg > 10,
          "query deg<=2": qdeg <= 2, "query deg 3-10": (qdeg > 2) & (qdeg <= 10), "query deg>10": qdeg > 10}
if (~seen[Q[:, 0]]).any():
    slices["c2: query UNSEEN, answer seen"] = ~seen[Q[:, 0]] & seen[Q[:, 2]]
    slices["c2: query seen, answer UNSEEN"] = seen[Q[:, 0]] & ~seen[Q[:, 2]]
t1, t2 = np.percentile(plen, [33, 67])
slices["query profile short (<=p33 chars)"] = plen <= t1; slices["query profile long (>p67)"] = plen > t2
for r in RN:
    for sd in (0, 1):
        m = (rel == r) & (side == sd)
        if m.sum() == 0: continue
        lab = f"{r} {'?<-' if sd == 0 else '->?'} : {qt[m][0]} query -> {at[m][0]} answer"
        slices[lab] = m; slices[lab + " | CLEAN"] = m & clean
        if (~seen[Q[:, 0]] & m).sum() >= 20: slices[lab + " | query UNSEEN"] = m & ~seen[Q[:, 0]] & seen[Q[:, 2]]
rows = []
for proto in ("tc", "sl", "u"):
    base = {k: S[f"{k}__{proto}"] for k in ("pop", "nncopy", "ppr", "pprrw", "ens", "ens3")}
    if proto == "u": base["klar"] = klar
    if proto == "sl": base["pc"], base["aa"] = pc, aa
    fl = np.stack([S[f"{s}__{proto}"] for s in seeds])
    print(f"\n===== {ds} protocol {proto}  (FL++ = mean RR of {len(seeds)} seeds; best = best baseline in slice by MRR)")
    for nm, m in slices.items():
        r = compare(m, fl, base, Q[:, 0], MIN_N)
        if r is None: continue
        rows.append(dict(dataset=ds, protocol=proto, slice=nm, **r))
        if proto != "u" or not nm.endswith("CLEAN"): print(fmt(nm, r))
pd.DataFrame(rows).to_csv(f"{OUT}/slices_{ds}_niche.csv", index=False)
