"""PrimeKG c2 answer-seen: leak subsets, H@10/H@50 paired comparisons, stripped-baseline numbers."""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, "/home/anhlq/Documents/2026-ltt/case-study/primekg/scripts")
import cs1_common as C
from niche_stats import compare, compare_metric, fmt
OUT = os.path.dirname(os.path.abspath(__file__))
kg = C.get_kg(); q = np.load(f"{C.RANKS}/_queries.npz"); Q, tidx = q["Q"], q["tidx"]
sel = np.load(f"{OUT}/pk_c2_sel_idx.npy"); Qs = Q[sel]; ts = tidx[sel]
fl = np.load(f"{C.RANKS}/flpp_pubmedbert.npz")["tc"][sel]
pop = np.load(f"{C.RANKS}/pop.npz")["tc"][sel]; text = np.load(f"{C.RANKS}/text_pubmedbert.npz")["tc"][sel]
klarnn = np.load(f"{C.RANKS}/klarnn_pubmedbert.npz")["tc"][sel]
b = np.load(f"{OUT}/pk_c2_baselines_orig.npz"); b2 = np.load(f"{OUT}/pk_c2_baselines_S2.npz")
f2 = np.load(f"{OUT}/pk_c2_flpp_S2.npz")["tc"]
base = {"pop": pop, "text": text, "klarnn": klarnn, **{k: b[k + "_tc"] for k in ("nncopy1", "nncopy10", "nncopy30", "nncopyC10", "nnppr10", "nnappnp10", "ens")}}
lf = pd.read_csv(f"{C.OUT}/leak_flags.csv").set_index(["tidx", "side"])
key = list(zip(ts.tolist(), Qs[:, 3].tolist()))
ans_in = np.array([bool(lf.loc[k, "ans_in_query_profile"]) for k in key])
rel = np.array([kg.rel_names[r] for r in Qs[:, 1]]); qt = np.array([kg.types[u] for u in Qs[:, 0]])
names = json.load(open(f"{kg.data_dir}/fp_names_rich.json"))
rich = np.array([any(f in ("indication", "mechanism", "description") for f in names[kg.ent[u]]["fields"]) for u in Qs[:, 0]])
G = Qs[:, 0]; ALL = np.ones(len(Qs), bool); dp = (rel == "drug_protein") & (qt == "Drug")
print("FL++ vs Pop only (the case-study-1 claim):")
for nm, m in (("ALL", ALL), ("answer named in query profile", ans_in), ("answer NOT in profile", ~ans_in)):
    print(fmt(nm + " vs pop", compare(m, fl[None], {"pop": pop}, G, 10)))
    print(fmt(nm + " vs best", compare(m, fl[None], base, G, 10)))
print("\nH@k paired (FL++ vs best baseline chosen by that metric):")
for nm, m in [("ALL", ALL), ("drug_protein new Drug", dp)] + [(r_, rel == r_) for r_ in ("anatomy_anatomy", "molfunc_molfunc", "bioprocess_bioprocess", "phenotype_phenotype", "disease_disease", "cellcomp_cellcomp", "anatomy_protein_present")]:
    for met in ("h10", "h50", "h100"):
        r = compare_metric(m, fl[None], base, G, met, 30)
        print(f"  {nm:25s} {met:4s} n={r['n']} FL {r['FL']:.3f} best {r['best']} {r['BEST']:.3f} d {r['delta']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}]")
print("\nStripped (S2: name only for unseen drugs) for BOTH FL++ and text baselines, drug_protein rich-profile subset (n=%d):" % (dp & rich).sum())
for k in ("nncopy10", "nncopyC10", "nnppr10"):
    print(f"  {k}: orig {C.mrr(b[k + '_tc'][dp & rich]):.3f}  S2 {C.mrr(b2[k + '_tc'][dp & rich]):.3f}")
print(f"  FL++: orig {C.mrr(fl[dp & rich]):.3f}  S2 {C.mrr(f2[dp & rich]):.3f}")
