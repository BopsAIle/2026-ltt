"""Kegg50k: CLEAN & no-2-hop-path queries per relation/direction, tc protocol + H@k."""
import numpy as np
from niche_stats import compare, compare_metric, fmt
S = np.load("scores_kegg50k.npz"); P = np.load("/home/anhlq/Documents/2026-ltt/research_notes/Case study mới cho FuseLinker/data_local_mining/perquery_kegg50k.npz")
Q = S["Q"]; RN = list(S["rel_names"]); clean = ~(P["lexleak"] | P["pairleak"] | P["alias"]); p2 = P["path2"]
fl = np.stack([S[f"flpp_s{s}__tc"] for s in (42, 43, 44)])
base = {k: S[f"{k}__tc"] for k in ("pop", "nncopy", "ppr", "pprrw", "ens", "ens3")}
m0 = clean & ~p2
for met in ("h10", "h50"):
    r = compare_metric(m0, fl, base, Q[:, 0], met); print(f"ALL clean no-2hop {met}: FL {r['FL']:.3f} best {r['best']} {r['BEST']:.3f} d {r['delta']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}]")
for ri, r in enumerate(RN):
    for sd in (0, 1):
        m = m0 & (Q[:, 1] == ri) & (Q[:, 3] == sd)
        x = compare(m, fl, base, Q[:, 0], 30)
        if x: print(fmt(f"{r} {'head?' if sd == 0 else 'tail?'} clean&no2hop", x))
