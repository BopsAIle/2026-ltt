"""Step 3: tables T1-T5 (+ CSV) and the per-degree data for the figure.

Reads ranks/*.npz written by cs1_rank_all.py; T3/T4/T5 rescore with cached embeddings.
Writes out/T*.csv and out/case_study_1_primekg.xlsx (T6 appended later by cs1_evidence.py).
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/home/anhlq/Documents/2026-ltt/case-study/primekg/scripts")
import cs1_common as C
from fuselinker_plus import evaluate as fev

kg = C.get_kg()
te = kg.test_data
qz = np.load(f"{C.RANKS}/_queries.npz")
tidx, side, Q = qz["tidx"], qz["side"], qz["Q"]
sl = fev.slice_masks(te, kg.seen)
is_c2 = sl["c2_one_seen"][tidx]
is_c3 = sl["c3_both_unseen"][tidx]
in_sub = np.isin(tidx, kg.test_sub_idx)
ans = Q[:, 2]
ans_seen = kg.seen[ans]
fam = np.array([C.rel_family(kg.rel_names[r]) for r in Q[:, 1]])
ans_deg = kg.train_degree[ans]

MODELS = (
    [f"flpp_{e}" for e in C.ENCODERS] + ["b0_pubmedbert"] + [f"klar_{e}" for e in C.ENCODERS]
    + [f"klarnn_{e}" for e in C.ENCODERS] + [f"text_{e}" for e in C.ENCODERS] + ["pop"]
)
LABEL = {"flpp": "FL++", "b0": "FuseLinker gốc (B0)", "klar": "KLaR", "klarnn": "KLaR + NN-text",
         "text": "Chỉ text (cosine tên)", "pop": "Popularity (r, chiều)"}
R = {}
for mname in MODELS:
    p = f"{C.RANKS}/{mname}.npz"
    if os.path.exists(p):
        z = np.load(p)
        assert np.array_equal(z["tidx"], tidx) and np.array_equal(z["side"], side)
        R[mname] = {"full": z["full"], "tc": z["tc"]}
MODELS = [mm for mm in MODELS if mm in R]


def split_name(mname):
    base, _, enc = mname.partition("_")
    return LABEL[base], (enc or "—")


# lexical / answer-in-text flags (query node = Q[:,0])
import json, re
_prof = json.load(open(f"{kg.data_dir}/fp_names_rich.json"))
prof = [_prof[e]["profile"].lower() for e in kg.ent]
lname = [n.lower() for n in kg.names]
_STOP = {"of", "the", "and", "with", "due", "type", "disease", "disorder", "syndrome", "process", "activity",
         "regulation", "positive", "negative", "cell", "abnormal", "abnormality"}
def _tok(s):
    return {w for w in re.findall(r"[a-z0-9]+", s) if len(w) >= 4 and w not in _STOP}
ntok = [_tok(n) for n in lname]
ans_in_prof = np.array([len(lname[a]) >= 4 and lname[a] in prof[q] for q, a in zip(Q[:, 0], Q[:, 2])])
ptok = {}
def _ptok(q):
    if q not in ptok:
        ptok[q] = set(re.findall(r"[a-z0-9]+", prof[q]))
    return ptok[q]
ans_tok_in_prof = np.array([bool(ntok[a]) and ntok[a] <= _ptok(q) for q, a in zip(Q[:, 0], Q[:, 2])]) | ans_in_prof
name_overlap = np.array([bool(ntok[q] & ntok[a]) for q, a in zip(Q[:, 0], Q[:, 2])])
pd.DataFrame({"tidx": tidx, "side": side, "ans_in_query_profile": ans_in_prof, "ans_tokens_in_query_profile": ans_tok_in_prof, "name_word_overlap": name_overlap}).to_csv(
    f"{C.OUT}/leak_flags.csv", index=False)

SUBSETS = {
    "c2 (4,038 triple)": is_c2,
    "c2 | đáp án seen": is_c2 & ans_seen,
    "c2 | đáp án unseen": is_c2 & ~ans_seen,
    "c2 | ontology": is_c2 & (fam == "ontology"),
    "c2 | sinh–dược": is_c2 & (fam == "bio-drug"),
    "c2 | còn lại": is_c2 & (fam == "other"),
    "c2 | sinh–dược | đáp án seen": is_c2 & (fam == "bio-drug") & ans_seen,
    "c2 | sinh–dược | đáp án unseen": is_c2 & (fam == "bio-drug") & ~ans_seen,
    "c3 (39)": is_c3,
    "c2 trong subset 50k (485)": is_c2 & in_sub,
    "c4 subset 50k": in_sub,
    "c2 | đáp án seen | tên đáp án nằm trong hồ sơ query": is_c2 & ans_seen & ans_in_prof,
    "c2 | đáp án seen | KHÔNG nằm trong hồ sơ": is_c2 & ans_seen & ~ans_in_prof,
    "c2 | đáp án seen | mọi từ của tên đáp án có trong hồ sơ query": is_c2 & ans_seen & ans_tok_in_prof,
    "c2 | đáp án seen | tên chung ≥1 từ": is_c2 & ans_seen & name_overlap,
    "c2 | đáp án seen | tên KHÔNG chung từ": is_c2 & ans_seen & ~name_overlap,
    "c2 | đáp án seen | sạch (không chung từ, không trong hồ sơ)": is_c2 & ans_seen & ~name_overlap & ~ans_tok_in_prof,
}
DEG_BUCKETS = {"≤2": ans_deg <= 2, "3–10": (ans_deg >= 3) & (ans_deg <= 10), ">10": ans_deg > 10}

# ------------------------------------------------------------------ T1
rows = []
for mname in MODELS:
    lab, enc = split_name(mname)
    for proto in ("full", "tc"):
        r = R[mname][proto]
        for sname, msk in SUBSETS.items():
            rows.append({"model": lab, "encoder": enc, "protocol": "full filtered" if proto == "full" else "type-constrained",
                         "subset": sname, "n_queries": int(msk.sum()), "MRR": C.mrr(r[msk]),
                         "H@1": C.hits(r[msk], 1), "H@10": C.hits(r[msk], 10), "MR": float(np.mean(r[msk]))})
        for b, bm in DEG_BUCKETS.items():
            msk = is_c2 & bm
            rows.append({"model": lab, "encoder": enc, "protocol": "full filtered" if proto == "full" else "type-constrained",
                         "subset": f"c2 | bậc đáp án {b}", "n_queries": int(msk.sum()), "MRR": C.mrr(r[msk]),
                         "H@1": C.hits(r[msk], 1), "H@10": C.hits(r[msk], 10), "MR": float(np.mean(r[msk]))})
T1_long = pd.DataFrame(rows)
T1_long.to_csv(f"{C.OUT}/T1_long.csv", index=False)
T1 = {}
for proto in ("full filtered", "type-constrained"):
    d = T1_long[T1_long.protocol == proto]
    T1[proto] = d.pivot_table(index=["model", "encoder"], columns="subset", values="MRR", sort=False)[
        [c for c in list(SUBSETS) + [f"c2 | bậc đáp án {b}" for b in DEG_BUCKETS]]
    ].reset_index()
    T1[proto].to_csv(f"{C.OUT}/T1_mrr_{'full' if proto.startswith('full') else 'tc'}.csv", index=False)

# per-relation c2 table (FL++ pubmedbert vs others), full protocol
rel_rows = []
for r_id in np.unique(Q[is_c2, 1]):
    for dirn, dm in (("đáp án seen", ans_seen), ("đáp án unseen", ~ans_seen)):
        msk = is_c2 & (Q[:, 1] == r_id) & dm
        if msk.sum() == 0:
            continue
        row = {"relation": kg.rel_names[r_id], "family": C.rel_family(kg.rel_names[r_id]), "direction": dirn,
               "n_queries": int(msk.sum())}
        for mname in ("flpp_pubmedbert", "b0_pubmedbert", "klar_pubmedbert", "klarnn_pubmedbert", "text_pubmedbert", "pop"):
            if mname in R:
                row[f"{mname} full"] = C.mrr(R[mname]["full"][msk])
                row[f"{mname} tc"] = C.mrr(R[mname]["tc"][msk])
        rel_rows.append(row)
T1_rel = pd.DataFrame(rel_rows).sort_values(["direction", "n_queries"], ascending=[True, False])
T1_rel.to_csv(f"{C.OUT}/T1_by_relation.csv", index=False)

# ------------------------------------------------------------------ paired bootstrap
rng = np.random.default_rng(0)
boot_rows = []
pairs = []
for e in C.ENCODERS:
    for other in (f"klar_{e}", f"klarnn_{e}", f"text_{e}", "pop") + (("b0_pubmedbert",) if e == "pubmedbert" else ()):
        pairs.append((f"flpp_{e}", other))
for a, b in pairs:
    if a not in R or b not in R:
        continue
    for proto in ("full", "tc"):
        for sname in ("c2 (4,038 triple)", "c2 | đáp án seen", "c2 | đáp án unseen", "c2 | ontology",
                      "c2 | sinh–dược", "c2 | còn lại", "c2 | sinh–dược | đáp án seen",
                      "c2 | đáp án seen | sạch (không chung từ, không trong hồ sơ)"):
            msk = SUBSETS[sname]
            ra, rb = 1.0 / R[a][proto][msk], 1.0 / R[b][proto][msk]
            d = ra - rb
            n = len(d)
            bs = np.array([d[rng.integers(0, n, n)].mean() for _ in range(1000)])
            boot_rows.append({"A": a, "B": b, "protocol": proto, "subset": sname, "n": n, "MRR_A": ra.mean(),
                              "MRR_B": rb.mean(), "diff": d.mean(), "CI95_lo": np.percentile(bs, 2.5),
                              "CI95_hi": np.percentile(bs, 97.5), "A_better": int((d > 0).sum()),
                              "B_better": int((d < 0).sum()), "tie": int((d == 0).sum())})
T1_boot = pd.DataFrame(boot_rows)
T1_boot.to_csv(f"{C.OUT}/T1_bootstrap.csv", index=False)

# ------------------------------------------------------------------ T2: 12 drug-disease triples
DD_RELS = {"indication", "contraindication", "off-label use"}
dd_t = [i for i in np.where(sl["c2_one_seen"])[0] if kg.rel_names[te[i, 1]] in DD_RELS]
t2 = []
for i in dd_t:
    h, r, t = te[i]
    unseen_end = h if not kg.seen[h] else t
    seen_end = t if unseen_end == h else h
    for sd in (0, 1):
        qi = np.where((tidx == i) & (side == sd))[0][0]
        a = Q[qi, 2]
        row = {"test_row": int(i), "drug": kg.names[h], "relation": kg.rel_names[r], "disease": kg.names[t],
               "unseen node": kg.names[unseen_end], "deg(seen node)": int(kg.train_degree[seen_end]),
               "query": "node mới → đáp án seen" if kg.seen[a] else "node seen → đáp án mới",
               "hỏi": f"({kg.names[h]}, {kg.rel_names[r]}, ?)" if sd == 1 else f"(?, {kg.rel_names[r]}, {kg.names[t]})"}
        for mname in ("flpp_pubmedbert", "b0_pubmedbert", "klar_pubmedbert", "klarnn_pubmedbert", "text_pubmedbert", "pop"):
            if mname in R:
                row[f"{mname} full"] = R[mname]["full"][qi]
                row[f"{mname} tc"] = R[mname]["tc"][qi]
        t2.append(row)
T2 = pd.DataFrame(t2).sort_values(["query", "drug"])
T2.to_csv(f"{C.OUT}/T2_drug_disease.csv", index=False)

# ------------------------------------------------------------------ scorers for T3/T4/T5
DEV = C.DEV


def flpp_fn(enc="pubmedbert"):
    c = torch.load(f"{C.CACHE}/flpp_{enc}.pt")
    return C.distmult_score_fn(c["emb"].to(DEV), c["w"].to(DEV))


def b0_fn():
    p = f"{C.CACHE}/b0_pubmedbert.pt"
    if not os.path.exists(p):
        return None
    c = torch.load(p)
    return C.distmult_score_fn(c["emb"].to(DEV), c["w"].to(DEV))


name_unit = C.load_name_rich("pubmedbert")
klar = C.KLaR("pubmedbert")
klar_fn = klar.score_fn()
pop_fn = C.pop_score_fn()
SC = {"FL++": flpp_fn(), "KLaR": klar_fn, "Popularity": pop_fn}
b0 = b0_fn()
if b0 is not None:
    SC["FuseLinker gốc (B0)"] = b0
masks = C.allowed_type_masks()

split_sets = {}
for nm_, arr in (("train", kg.train_data), ("valid", kg.valid_data), ("test", kg.test_data)):
    split_sets[nm_] = set(map(tuple, arr.tolist()))


def flag(h, r, t):
    for nm_ in ("test", "valid", "train"):
        if (h, r, t) in split_sets[nm_]:
            return "held-out test" if nm_ == "test" else nm_
    return "MỚI"


@torch.no_grad()
def topk_tail(fn, h, r, k=10):
    s = fn(torch.tensor([h], device=DEV), torch.tensor([r], device=DEV), 1)[0].double()
    s = s.masked_fill(~masks[(r, 1)], float("-inf"))
    s[h] = float("-inf")
    return torch.topk(s, k).indices.cpu().numpy(), s


DRUGS = {"Sebelipase alfa": "indication", "Racecadotril": "indication", "Clobutinol": "contraindication"}
drug_id = {n: kg.names.index(n) for n in DRUGS}
t3 = []
for dname, rname in DRUGS.items():
    h = drug_id[dname]
    r = kg.rel_names.index(rname)
    variants = [(lab, fn) for lab, fn in SC.items()]
    variants.insert(2, ("KLaR + NN-text", None))
    for lab, fn in variants:
        if lab == "KLaR + NN-text":   # query node substituted, candidates keep trained z (answers are seen)
            klar.apply_nn_text(name_unit)
            z_nn = klar.z_all.clone()
            klar.reset()
            fn = klar.score_fn_query_side(z_nn)
        top, s = topk_tail(fn, h, r)
        for rank, c in enumerate(top, 1):
            t3.append({"drug": dname, "relation": rname, "model": lab, "rank": rank, "candidate": kg.names[c],
                       "type": kg.types[c], "train_deg(candidate)": int(kg.train_degree[c]), "flag": flag(h, r, int(c)),
                       "score": float(s[c])})
T3 = pd.DataFrame(t3)
T3.to_csv(f"{C.OUT}/T3_top10.csv", index=False)

# ------------------------------------------------------------------ T4: Jaccard@10 FL++ vs popularity (filtered top-10)
c2_q = np.where(is_c2)[0]


def filtered_top10(fn, qidx):
    sub = Q[qidx]
    _, _, tops = C.rank_queries(fn, sub, batch=512, want_topk=10, topk_queries=range(len(sub)))
    return {int(qidx[j]): tops[j] for j in range(len(sub))}


tf = filtered_top10(SC["FL++"], c2_q)
tp = filtered_top10(SC["Popularity"], c2_q)
tt = filtered_top10(C.text_score_fn(name_unit), c2_q)


def jac(a, b):
    a, b = set(a.tolist()), set(b.tolist())
    return len(a & b) / len(a | b)


j_rows = []
for q in c2_q:
    j_rows.append({"q": q, "seen_ans": bool(ans_seen[q]), "family": fam[q],
                   "J_full(FL++,Pop)": jac(tf[q][0], tp[q][0]), "J_tc(FL++,Pop)": jac(tf[q][1], tp[q][1]),
                   "J_tc(FL++,Text)": jac(tf[q][1], tt[q][1])})
J = pd.DataFrame(j_rows)
T4_summary = J.groupby(["seen_ans", "family"])[["J_full(FL++,Pop)", "J_tc(FL++,Pop)", "J_tc(FL++,Text)"]].mean().reset_index()
T4_summary.loc[len(T4_summary)] = ["all", "all", *J[["J_full(FL++,Pop)", "J_tc(FL++,Pop)", "J_tc(FL++,Text)"]].mean().tolist()]
dd_q = [int(np.where((tidx == i) & (side == sd))[0][0]) for i in dd_t for sd in (0, 1)]
T4_dd = J[J.q.isin(dd_q)].copy()
T4_dd["triple"] = [f"{kg.names[te[tidx[q],0]]} | {kg.rel_names[te[tidx[q],1]]} | {kg.names[te[tidx[q],2]]}" for q in T4_dd.q]
T4_dd["hỏi"] = ["tail" if side[q] == 1 else "head" for q in T4_dd.q]
T4_summary.to_csv(f"{C.OUT}/T4_jaccard_summary.csv", index=False)
T4_dd.to_csv(f"{C.OUT}/T4_jaccard_12.csv", index=False)

# ------------------------------------------------------------------ T5: 5 nearest seen nodes in name space
nn5 = {}
seen_t = torch.as_tensor(kg.seen, device=DEV)
tid_t = torch.as_tensor(kg.type_id, device=DEV)
t5 = []
for dname, rname in DRUGS.items():
    u = drug_id[dname]
    r = kg.rel_names.index(rname)
    sim = name_unit[u] @ name_unit.T
    sim = sim.masked_fill(~(seen_t & (tid_t == tid_t[u])), float("-inf"))
    top = torch.topk(sim, 5).indices.cpu().numpy()
    for k_, s_ in enumerate(top, 1):
        tails = kg.known[0].get((int(s_), r), [])
        tails = [x for x in tails if (int(s_), r, x) in split_sets["train"]]
        t5.append({"drug": dname, "nn_rank": k_, "neighbour": kg.names[s_], "cos": float(sim[s_]),
                   "train_deg": int(kg.train_degree[s_]), f"train {rname} (≤6)": "; ".join(kg.names[x] for x in tails[:6]),
                   "n_" + rname: len(tails)})
T5 = pd.DataFrame(t5)
T5.to_csv(f"{C.OUT}/T5_name_neighbours.csv", index=False)

# ------------------------------------------------------------------ Excel is built by build_xlsx.py (needs openpyxl)
print("written", C.OUT)
