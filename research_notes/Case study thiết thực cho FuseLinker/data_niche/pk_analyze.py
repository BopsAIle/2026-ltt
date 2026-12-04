"""PrimeKG c2 answer-seen (new node = query): FL++ vs strongest baselines, per slice; + stripped-profile runs."""
import sys, json, os, numpy as np, pandas as pd, torch
sys.path.insert(0, "/home/anhlq/Documents/2026-ltt/case-study/primekg/scripts")
import cs1_common as C
from niche_stats import compare, fmt
OUT = os.path.dirname(os.path.abspath(__file__))
kg = C.get_kg()
q = np.load(f"{C.RANKS}/_queries.npz"); Q, tidx = q["Q"], q["tidx"]
sel = np.load(f"{OUT}/pk_c2_sel_idx.npy"); Qs = Q[sel]; ts = tidx[sel]
R = {}
for m in ("flpp_pubmedbert", "klarnn_pubmedbert", "klar_pubmedbert", "text_pubmedbert", "pop"):
    d = np.load(f"{C.RANKS}/{m}.npz"); R[m.replace("_pubmedbert", "") + "_full"] = d["full"][sel]; R[m.replace("_pubmedbert", "") + "_tc"] = d["tc"][sel]
b = np.load(f"{OUT}/pk_c2_baselines_orig.npz")
for k in b.files:
    if k != "sel": R[k] = b[k]
extra = {}
for tag in ("S1", "S2"):
    p = f"{OUT}/pk_c2_flpp_{tag}.npz"
    if os.path.exists(p):
        d = np.load(p); extra[tag] = d
lf = pd.read_csv(f"{C.OUT}/leak_flags.csv").set_index(["tidx", "side"])
key = list(zip(ts.tolist(), Qs[:, 3].tolist()))
ans_in = np.array([bool(lf.loc[k, "ans_in_query_profile"]) if k in lf.index else False for k in key])
overlap = np.array([bool(lf.loc[k, "name_word_overlap"]) if k in lf.index else False for k in key])
names = json.load(open(f"{kg.data_dir}/fp_names_rich.json"))
fields = [names[kg.ent[u]]["fields"] for u in Qs[:, 0]]
rich = np.array([any(f in ("indication", "mechanism", "description") for f in fl) for fl in fields])
qtype = np.array([kg.types[u] for u in Qs[:, 0]]); rel = np.array([kg.rel_names[r] for r in Qs[:, 1]])
groups = Qs[:, 0]
print("n", len(Qs), "ans_in_profile", ans_in.sum(), "name overlap", overlap.sum(), "rich drug profile", rich.sum())
BASE = ["pop", "text", "klarnn", "klar", "nncopy1", "nncopy10", "nncopy30", "nncopyC10", "nnppr10", "nnappnp10", "ens"]
slices = {"ALL c2 answer-seen": np.ones(len(Qs), bool), "clean (no word overlap, ans not in profile)": ~ans_in & ~overlap}
for (r_, t_), c in pd.Series(list(zip(rel, qtype))).value_counts().items():
    if c >= 30: slices[f"{r_} | new {t_}"] = (rel == r_) & (qtype == t_)
dp = (rel == "drug_protein") & (qtype == "Drug")
slices["drug_protein | new Drug | profile has desc/indic/mech"] = dp & rich
slices["drug_protein | new Drug | name(+category) only"] = dp & ~rich
slices["drug_protein | new Drug | clean"] = dp & ~ans_in & ~overlap
onto = np.isin(rel, list(C.ONTOLOGY_RELS))
slices["ontology relations"] = onto; slices["non-ontology relations"] = ~onto
rows = []
for proto in ("full", "tc"):
    print(f"\n===== protocol {proto} (FL++ seed 42 only)")
    base = {k: R[f"{k}_{proto}"] for k in BASE}
    for nm, msk in slices.items():
        r = compare(msk, R[f"flpp_{proto}"][None], base, groups, min_n=20)
        if r: print(fmt(nm, r)); rows.append(dict(protocol=proto, slice=nm, **r))
    for tag, d in extra.items():
        print(f"-- FL++ with drug profiles stripped ({tag})")
        for nm in ("ALL c2 answer-seen", "drug_protein | new Drug", "drug_protein | new Drug | profile has desc/indic/mech", "drug_protein | new Drug | name(+category) only"):
            msk = slices[nm]
            r = compare(msk, d[proto][None], base, groups, min_n=20)
            if r: print(fmt(f"[{tag}] " + nm, r)); rows.append(dict(protocol=proto, slice=f"[{tag}] {nm}", **r))
            r = compare(msk, d[proto][None], {"flpp_orig": R[f"flpp_{proto}"]}, groups, min_n=20)
            if r: print(fmt(f"[{tag} vs FL++ orig] " + nm, r))
pd.DataFrame(rows).to_csv(f"{OUT}/pk_c2_slices.csv", index=False)
# first-hit: per (q, r, side) group the best filtered rank among its test answers = #candidates checked to first hit
g = pd.DataFrame({"q": Qs[:, 0], "r": Qs[:, 1], "s": Qs[:, 3], "fl": R["flpp_tc"], "nn": R["nncopy10_tc"], "ppr": R["nnppr10_tc"], "rel": rel})
fh = g.groupby(["q", "r", "s"]).agg(fl=("fl", "min"), nn=("nn", "min"), ppr=("ppr", "min"), rel=("rel", "first"))
print("\nfirst-hit (tc) groups", len(fh)); print(fh.groupby("rel")[["fl", "nn", "ppr"]].median().join(fh.groupby("rel").size().rename("n")).sort_values("n", ascending=False).head(10))
