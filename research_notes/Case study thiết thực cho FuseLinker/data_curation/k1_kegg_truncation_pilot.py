"""Pilot: can FL++ act as a curation assistant on Kegg50k DRUG_TARGET_GENE (DTG)?

Ground truth: case-study/kegg50k/data/truncated_edges.json  (drug, bad_gene, good_gene, split):
1,398 DTG triples whose gene ID lost its last digit (HSA:1133 -> HSA:113).

Part 1 DETECTION : score every DTG triple; do corrupt triples get lower plausibility than clean ones?
   main eval = test (+valid) DTG triples (never trained on); train = in-sample (model was fit to them).
Part 2 REPAIR    : given a flagged corrupt triple (d, bad), rank the true gene `good`
   (a) among the ID completions bad+digit that exist in Kegg50k (what a curator would check),
   (b) among all genes (filtered).
Scorers: FL++ (3 seeds, precomputed G_train embeddings, DistMult), Pop, PPR (FL++'s APPNP operator),
text cosine (PubMedBERT name profiles), nncopy (copy DTG edges of 10 name-nearest drugs),
gene-has-no-non-DTG-edge rule, ID-prefix rules.
Read-only on the project; writes only into this directory.
usage: FuseLinker2026/.venv/bin/python k1_kegg_truncation_pilot.py
"""
import json, os, sys
from collections import defaultdict
import numpy as np, torch, scipy.sparse as sp
from scipy.stats import rankdata


def roc_auc_score(y, s):   # Mann-Whitney with average ties
    y = np.asarray(y); r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def average_precision_score(y, s):   # ties: stable order
    y = np.asarray(y); o = np.argsort(-np.asarray(s), kind="stable"); yy = y[o]
    prec = np.cumsum(yy) / np.arange(1, len(yy) + 1); return (prec * yy).sum() / yy.sum()

ROOT = "/home/anhlq/Documents/2026-ltt"
OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.environ.setdefault("DGLBACKEND", "pytorch")
from fuselinker_plus import data as fdata

torch.set_num_threads(8)
kg = fdata.load_kg("kegg50k")
E2I = kg.kg.entity2index
I2E = [str(kg.kg.index2entity[i]) for i in range(kg.num_nodes)]
N = kg.num_nodes
RN = {kg.kg.index2relation[i][1]: i for i in range(kg.num_rels)}
R = RN["DRUG_TARGET_GENE"]
GENE = np.array([x.startswith("HSA:") for x in I2E])
gene_ids = {x for x in I2E if x.startswith("HSA:")}

tr, va, te = kg.train_data, kg.valid_data, kg.test_data
split = {}
for nm, arr in (("train", tr), ("valid", va), ("test", te)):
    for h, r, t in arr.tolist():
        if r == R: split[(h, t)] = nm
dtg = np.array(list(split.keys())); spl = np.array([split[tuple(x)] for x in dtg.tolist()])
trunc = json.load(open(f"{ROOT}/case-study/kegg50k/data/truncated_edges.json"))["DRUG_TARGET_GENE"]
bad = {(E2I[d], E2I[b]): (g, s) for d, b, g, s in trunc}
y = np.array([(h, t) in bad for h, t in dtg.tolist()]).astype(int)
print("DTG triples", len(dtg), "corrupt", y.sum(), {s: (int((spl == s).sum()), int(y[spl == s].sum())) for s in ("train", "valid", "test")})

known_t = defaultdict(set)
for h, r, t in kg.total_data.tolist():
    if r == R: known_t[h].add(t)

# ------------------------------------------------------------------ scorers: s(d, g) for many (d, g)
EMB = [torch.load(f"{ROOT}/case-study/kegg50k/emb/kegg50k__flpp_s{sd}_emb.pt", map_location="cpu") for sd in (42, 43, 44)]


def flpp_scores(d_idx, seed):   # [B, N] DistMult scores for tails of (d, DTG, ?)
    e, w = EMB[seed]["emb"], EMB[seed]["w"]
    with torch.no_grad():
        return ((e[torch.as_tensor(d_idx)] * w[R]) @ e.t()).double().numpy()


cnt_tail = np.bincount(tr[tr[:, 1] == R, 2], minlength=N).astype(float)   # gene popularity in DTG (train)
A = sp.coo_matrix((np.ones(len(tr)), (tr[:, 0], tr[:, 2])), shape=(N, N)).tocsr(); A = ((A + A.T) > 0).astype(np.float32).tocsr()
dA = np.asarray(A.sum(1)).ravel()
Ac = A.tocoo(); rows = np.r_[Ac.row, np.arange(N)]; cols = np.r_[Ac.col, np.arange(N)]
dinv = (dA + 1.0) ** -0.5
OP = torch.sparse_coo_tensor(torch.as_tensor(np.stack([rows, cols])), torch.as_tensor(dinv[rows] * dinv[cols], dtype=torch.float32), (N, N)).coalesce()


def ppr_scores(d_idx):
    x = torch.zeros(N, len(d_idx)); x[torch.as_tensor(d_idx), torch.arange(len(d_idx))] = 1.0
    z = x.clone()
    for _ in range(10): z = 0.85 * torch.sparse.mm(OP, z) + 0.15 * x
    return z.t().double().numpy()


NM = np.load(f"{kg.data_dir}/fp_name_rich_pubmedbert_768.npy").astype(np.float32)
NM /= np.maximum(np.linalg.norm(NM, axis=1, keepdims=True), 1e-9)
TRT = sp.csr_matrix((np.ones((tr[:, 1] == R).sum(), np.float32), (tr[tr[:, 1] == R, 0], tr[tr[:, 1] == R, 2])), shape=(N, N))
DRUG = np.array([x[0] == "D" for x in I2E])


def nncopy_scores(d_idx):
    S = NM[d_idx] @ NM.T; S[:, ~DRUG] = -np.inf; S[np.arange(len(d_idx)), d_idx] = -np.inf
    idx = np.argpartition(-S, 10, axis=1)[:, :10]; sims = np.maximum(np.take_along_axis(S, idx, 1), 0)
    W = sp.csr_matrix((sims.ravel(), (np.repeat(np.arange(len(d_idx)), 10), idx.ravel())), shape=(len(d_idx), N))
    return (W @ TRT).toarray().astype(np.float64)


def textcos_scores(d_idx):
    return (NM[d_idx] @ NM.T).astype(np.float64)


# non-DTG train degree of the gene (spurious-node signal)
nondtg = np.bincount(np.r_[tr[tr[:, 1] != R, 0], tr[tr[:, 1] != R, 2]], minlength=N)

SCORERS = {"flpp_s42": lambda d: flpp_scores(d, 0), "flpp_s43": lambda d: flpp_scores(d, 1), "flpp_s44": lambda d: flpp_scores(d, 2),
           "pop": lambda d: np.tile(cnt_tail, (len(d), 1)), "ppr": ppr_scores, "textcos": textcos_scores, "nncopy": nncopy_scores}

drugs = np.unique(dtg[:, 0]); dpos = {d: i for i, d in enumerate(drugs)}
gene_idx = np.where(GENE)[0]
score = {k: np.zeros(len(dtg)) for k in SCORERS}       # raw s(d,g)
rank = {k: np.zeros(len(dtg)) for k in SCORERS}        # filtered rank of g among all genes for (d, DTG, ?)
for s0 in range(0, len(drugs), 400):
    db = drugs[s0:s0 + 400]
    rowsel = [i for i in range(len(dtg)) if s0 <= dpos[dtg[i, 0]] < s0 + 400]
    for k, fn in SCORERS.items():
        S = fn(db)
        for i in rowsel:
            d, g = dtg[i]; row = S[dpos[d] - s0]; sg = row[g]
            score[k][i] = sg
            cand = row[gene_idx].copy()
            # filter other known targets of d
            kn = [t for t in known_t[d] if t != g]
            mask = np.ones(N, bool); mask[kn] = False; cand = row[gene_idx][mask[gene_idx]]
            rank[k][i] = 1 + (cand > sg).sum() + 0.5 * ((cand == sg).sum() - 1)
for k in SCORERS:   # PPR: for train triples the edge itself is in the graph -> in-sample, noted in report
    pass

# rule-based scores (higher = more suspicious)
ids = [I2E[g] for g in dtg[:, 1]]
rule_prefix = np.array([any((x + str(k)) in gene_ids for k in range(10)) for x in ids]).astype(float)


def idnum(x): return int(x.split(":")[1])


def prefix_adjacent(i):   # completion g+digit within +-5 of another target ID of the same drug (KEGG bracket pattern)
    d, g = dtg[i]; x = I2E[g]
    others = [idnum(I2E[t]) for t in known_t[d] if t != g]
    for k in range(10):
        c = x + str(k)
        if c in gene_ids and any(abs(idnum(c) - o) <= 5 for o in others): return 1.0
    return 0.0


rule_adj = np.array([prefix_adjacent(i) for i in range(len(dtg))])
rule_nondtg0 = (nondtg[dtg[:, 1]] == 0).astype(float)

# suspicion = -plausibility; ensembles over seeds
susp = {}
for k in SCORERS:
    susp[f"{k}|score"] = -score[k]; susp[f"{k}|rank"] = np.log(rank[k])
for v in ("score", "rank"):
    z = [(susp[f"flpp_s{s}|{v}"] - susp[f"flpp_s{s}|{v}"].mean()) / susp[f"flpp_s{s}|{v}"].std() for s in (42, 43, 44)]
    susp[f"flpp_ens|{v}"] = np.mean(z, 0)
susp["rule:prefix_exists"] = rule_prefix
susp["rule:prefix_adjacent"] = rule_adj
susp["rule:gene_no_nonDTG_edge"] = rule_nondtg0
susp["rule:no_nonDTG + flpp_rank"] = rule_nondtg0 * 100 + susp["flpp_ens|rank"]


def pak(s, yy, k):
    o = np.argsort(-s, kind="stable"); return yy[o[:k]].mean()


res = {}
lines = ["# Part 1 detection (suspicion score: higher = flagged first)\n"]
for nm, sel in (("test", spl == "test"), ("valid", spl == "valid"), ("test+valid", spl != "train"), ("train(in-sample)", spl == "train")):
    yy = y[sel]; lines.append(f"\n## {nm}: n={sel.sum()} corrupt={yy.sum()} base rate={yy.mean():.3f}\n")
    lines.append(f"{'scorer':34s} AUROC  AUPRC  P@20  P@50  P@{yy.sum()}")
    for k, s in susp.items():
        ss = s[sel]
        r = (roc_auc_score(yy, ss), average_precision_score(yy, ss), pak(ss, yy, 20), pak(ss, yy, 50), pak(ss, yy, int(yy.sum())))
        res[(nm, k)] = r
        lines.append(f"{k:34s} {r[0]:.3f}  {r[1]:.3f}  {r[2]:.2f}  {r[3]:.2f}  {r[4]:.2f}")

# rule precision across ALL DTG triples (the curator's view)
lines.append("\n## ID-rule precision over all 12,004 DTG triples")
for k in ("rule:prefix_exists", "rule:prefix_adjacent", "rule:gene_no_nonDTG_edge"):
    f = susp[k] > 0
    lines.append(f"{k}: flags {f.sum()}, precision {y[f].mean():.3f}, recall {y[f].sum() / y.sum():.3f}")

# ------------------------------------------------------------------ Part 2 repair
lines.append("\n# Part 2 repair: rank the true gene for flagged corrupt triples\n")
rep = []
for d, b, g, s in trunc:
    if g not in E2I: rep.append((d, b, g, s, None)); continue
    rep.append((d, b, g, s, E2I[g]))
n_in = sum(r[4] is not None for r in rep)
lines.append(f"corrupt triples {len(rep)}; true gene is a Kegg50k node: {n_in}")
already = sum(1 for d, b, g, s, gi in rep if gi is not None and gi in known_t[E2I[d]])
lines.append(f"(d, true gene) already an edge in Kegg50k: {already}  (excluded below: nothing to repair)")
rep = [r for r in rep if r[4] is not None and r[4] not in known_t[E2I[r[0]]]]
rd = np.array(sorted({E2I[r[0]] for r in rep})); rdp = {d: i for i, d in enumerate(rd)}
Sall = {k: np.concatenate([fn(rd[i:i + 400]) for i in range(0, len(rd), 400)]) for k, fn in SCORERS.items()}


def fam(g):
    p = kg_names.get(I2E[g], {}).get("profile", "")
    return p.split("Gene family:")[1].split(".")[0].strip() if "Gene family:" in p else None


kg_names = json.load(open(f"{kg.data_dir}/fp_names_rich.json"))
out_rows = []
for d, b, g, s, gi in rep:
    di = E2I[d]; cands = [E2I[b + str(k)] for k in range(10) if (b + str(k)) in E2I]
    others = [t for t in known_t[di] if t != E2I[b]]
    row = {"drug": d, "bad": b, "good": g, "split": s, "n_cand": len(cands)}
    for k in list(SCORERS) + ["idadj", "family"]:
        if k == "idadj":
            sc = {c: -min([abs(idnum(I2E[c]) - idnum(I2E[o])) for o in others] or [1e9]) for c in cands}
        elif k == "family":
            of = {fam(o) for o in others} - {None}
            sc = {c: float(fam(c) in of) for c in cands}
        else:
            sc = {c: Sall[k][rdp[di], c] for c in cands}
        sg = sc[gi]; v = np.array(list(sc.values()))
        row[f"{k}_rank_local"] = 1 + (v > sg).sum() + 0.5 * ((v == sg).sum() - 1)
        if k in SCORERS:   # global rank among all genes, filtering d's other known targets
            rowv = Sall[k][rdp[di]]; m = GENE.copy(); m[list(known_t[di])] = False; m[gi] = True
            cv = rowv[m]; row[f"{k}_rank_global"] = 1 + (cv > rowv[gi]).sum() + 0.5 * ((cv == rowv[gi]).sum() - 1)
    out_rows.append(row)
import pandas as pd
df = pd.DataFrame(out_rows); df.to_csv(f"{OUT}/k1_repair_rows.tsv", sep="\t", index=False)
lines.append(f"repairable corrupt triples: {len(df)}; mean #ID-completion candidates {df.n_cand.mean():.2f} (random top-1 = {np.mean(1 / df.n_cand):.3f})")
for nm, sel in (("test+valid", df.split != "train"), ("train", df.split == "train"), ("all", df.split == df.split)):
    sub = df[sel]; lines.append(f"\n## repair {nm}: n={len(sub)}")
    lines.append(f"{'scorer':10s} local_top1 local_MRR | global_MRR global_H@10 global_median")
    for k in list(SCORERS) + ["idadj", "family"]:
        lr = sub[f"{k}_rank_local"]
        g_ = f"{k}_rank_global"
        gl = f"{(1 / sub[g_]).mean():.3f}  {(sub[g_] <= 10).mean():.3f}  {sub[g_].median():.0f}" if g_ in sub else "-"
        lines.append(f"{k:10s} {(lr == 1).mean():.3f}  {(1 / lr).mean():.3f} | {gl}")

# examples: lowest-plausibility CLEAN test triples under FL++ (what else would a curator see?)
lines.append("\n# Top-25 flagged TEST DTG triples by flpp_ens|rank (C = known truncation)")
sel = np.where(spl == "test")[0]; o = sel[np.argsort(-susp["flpp_ens|rank"][sel])][:25]
for i in o:
    d, g = dtg[i]
    lines.append(f"{'C' if y[i] else '.'} {I2E[d]} {kg_names[I2E[d]]['name'][:40]:40s} -> {I2E[g]} {kg_names[I2E[g]]['name'][:45]:45s} "
                 f"rank42={rank['flpp_s42'][i]:.0f} nonDTGdeg={nondtg[g]}")
np.savez(f"{OUT}/k1_detection_scores.npz", dtg=dtg, split=spl, y=y, **{k.replace('|', '__').replace(':', '_').replace(' ', ''): v for k, v in susp.items()})
open(f"{OUT}/k1_results.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
