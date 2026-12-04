"""S3: inject the new diseases into the trained FL++ PrimeKG model (pubmedbert, seed 42) and score every PrimeKG gene.

Variants:  A = isolated node (deg 0 -> gamma_eff 0, struct_emb 0: name-text only)
           B = node + disease_phenotype_positive edges to existing PrimeKG phenotype nodes (graph-text from S2)
Text:      T1 = name (+definition), T2 = T1 + HPO symptom names.
New rows are min-max normalised with the ORIGINAL table's global min/max, so old rows are bit-identical.

Checks:  A  -> emb[:N] must equal the cs1 cached embeddings; c4/c2 MRR on the 50k test subset must equal step0.
         B  -> report c4/c2 drift; one-at-a-time vs all-at-once on 30 DEV diseases.
Out: ranks/flpp_<V><T>.npz (scores [Q, G] float32, rank [Q]), out/s3_check.md
Usage: python s3_flpp.py [--solo N]"""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
sys.path.insert(0, "/home/anhlq/Documents/2026-ltt/case-study/primekg/scripts")
from common5 import *
import cs1_common as C1
from argparse import Namespace
from fuselinker_plus import data as fdata
from fuselinker_plus import model as fmodel
from fuselinker_plus import train as ftrain

DEV = C1.DEV
kg = C1.get_kg()
N = kg.num_nodes
e2i = {e: i for i, e in enumerate(kg.ent)}
Q = load_queries()
M = len(Q)
genes = np.array([i for i, t in enumerate(kg.types) if t == "Gene"])
REL = kg.rel_names.index("disease_protein")
R_DP = kg.rel_names.index("disease_phenotype_positive")
new_edges_all = [(N + qi, R_DP, e2i[p]) for qi, r in enumerate(Q) for p in r["hpo_pk"].split("|") if p]

run_dir = C1.FLPP_RUN.format(enc="pubmedbert")
ckpt = torch.load(f"{run_dir}/best.pt", map_location="cpu", weights_only=False)
args = Namespace(**ckpt["args"])
gt_raw, _ = fdata.load_graphtext_embedding(kg.data_dir, N, "pubmedbert", "full", None, "rich")
nm_raw, _ = fdata.load_name_embedding(kg.data_dir, N, "pubmedbert", None, "rich")
mm = {"gt": (float(gt_raw.min()), float(gt_raw.max())), "nm": (float(nm_raw.min()), float(nm_raw.max()))}
NEW = {"T1": np.load(f"{EMB}/new_name_T1.npy"), "T2": np.load(f"{EMB}/new_name_T2.npy"),
       "gA": np.load(f"{EMB}/new_graphtext_A.npy"), "gB": np.load(f"{EMB}/new_graphtext_B.npy")}


def base_model():
    m = ftrain.build_model(args, kg, gt_raw, nm_raw)
    m.remove_auxiliary_heads()
    missing, unexpected = m.load_state_dict(ckpt["state_dict"], strict=False)
    assert not missing and not unexpected
    return m.to(DEV).eval()


MODEL = base_model()
W = MODEL.relation_weights.detach()
OLD = {k: getattr(MODEL, k).weight.data.clone() for k in ("name_table", "graphtext_table", "struct_emb")}
OLD_BUF = {k: getattr(MODEL, k).clone() for k in ("has_deg", "deg_conf")}


def nrm(x, key):
    lo, hi = mm[key]
    return torch.as_tensor((x - lo) / (hi - lo + 1e-12), dtype=torch.float32, device=DEV)


@torch.no_grad()
def embed(qidx, text, variant, edges):
    """Embeddings for N + len(qidx) nodes. qidx: query rows to inject (new node j <-> N + j)."""
    m = MODEL
    k = len(qidx)
    m.name_table.weight.data = torch.cat([OLD["name_table"], nrm(NEW[text][qidx], "nm")])
    gtn = NEW["gB" if variant == "B" else "gA"][qidx]
    m.graphtext_table.weight.data = torch.cat([OLD["graphtext_table"], nrm(gtn, "gt")])
    m.struct_emb.weight.data = torch.cat([OLD["struct_emb"], torch.zeros(k, OLD["struct_emb"].shape[1], device=DEV)])
    has = torch.full((k, 1), 1.0 if variant == "B" else 0.0, device=DEV)
    m.has_deg = torch.cat([OLD_BUF["has_deg"], has])
    m.deg_conf = torch.cat([OLD_BUF["deg_conf"], has])
    m.num_nodes = N + k
    td = kg.train_data if not edges else np.concatenate([kg.train_data, np.asarray(edges, np.int64)])
    cg = fmodel.CompactRelationGraph(N + k, kg.num_rels, td, DEV, rel_balance_alpha=float(args.rel_balance_alpha))
    ppr = fdata.PPRAdjacency(N + k, td, DEV).adjacency()
    h, enc = m.forward_eval(None, None, None, ppr, compact_graph=cg)
    del cg, ppr
    torch.cuda.empty_cache()
    return h.detach()


@torch.no_grad()
def score_new(h, qidx):
    hq = h[N + torch.as_tensor(np.arange(len(qidx)), device=DEV)]
    G = torch.as_tensor(genes, device=DEV)
    return ((hq * W[REL]) @ h[G].T).float().cpu().numpy()


def ranks_of(S, qidx):
    """filtered rank of each answer among all genes (other answers of the same query removed)."""
    gpos = {g: j for j, g in enumerate(genes)}
    out = []
    for row, qi in zip(S, qidx):
        A = [gpos[e2i[a]] for a in Q[qi]["ans"]]
        for a in A:
            s = row[a]
            oth = np.zeros(len(row), bool)
            oth[[b for b in A if b != a]] = True
            g = ((row > s) & ~oth).sum()
            e = ((row == s) & ~oth).sum() - 1
            out.append((qi, Q[qi]["ans"][A.index(a)], 1 + g + 0.5 * e))
    return out


def c4c2(h):
    sub = kg.test_data[kg.test_sub_idx]
    from fuselinker_plus import evaluate as fev
    masks = fev.slice_masks(sub, kg.seen)
    full, _ = C1.rank_queries(C1.distmult_score_fn(h[:N], W), C1.make_queries(sub))
    return {s: C1.mrr(full[np.concatenate([masks[s], masks[s]])]) for s in ("c4_overall", "c2_one_seen")}


L = ["# S3 check — FL++ injection", ""]
step0 = {"c4_overall": 0.19583259987905433, "c2_one_seen": 0.14073420426030195}
solo = int(sys.argv[sys.argv.index("--solo") + 1]) if "--solo" in sys.argv else 30
allq = np.arange(M)
cached = torch.load(f"{C1.CACHE}/flpp_pubmedbert.pt")["emb"].to(DEV)
for variant in ("A", "B"):
    for text in ("T1", "T2"):
        t0 = time.time()
        edges = new_edges_all if variant == "B" else []
        h = embed(allq, text, variant, edges)
        S = score_new(h, allq)
        rk = ranks_of(S, allq)
        tag = f"{variant}{text}"
        np.savez_compressed(f"{RANKS}/flpp_{tag}.npz", scores=S.astype(np.float32), genes=genes,
                            q=np.array([r[0] for r in rk]), ans=np.array([e2i[r[1]] for r in rk]), rank=np.array([r[2] for r in rk]))
        dev = [r[2] for r in rk if Q[r[0]]["split"] == "dev"]
        L.append(f"- {tag}: DEV MRR {np.mean(1 / np.array(dev)):.4f}  H@100 {np.mean(np.array(dev) <= 100):.3f}  (n={len(dev)}, {time.time() - t0:.0f}s)")
        if text == "T1":
            d = float((h[:N] - cached).abs().max())
            L.append(f"  - max |emb[:N] - cs1 cached emb| = {d:.2e}")
            c = c4c2(h)
            L.append(f"  - c4/c2 MRR on 50k test subset: {c['c4_overall']:.6f} / {c['c2_one_seen']:.6f}  (step0 {step0['c4_overall']:.6f} / {step0['c2_one_seen']:.6f})")
        print("\n".join(L[-3:]), flush=True)
        del h
        torch.cuda.empty_cache()

# one-at-a-time vs all-at-once (variant B) on the first `solo` DEV diseases
devq = [i for i, r in enumerate(Q) if r["split"] == "dev"][:solo]
for text in ("T1", "T2"):
    allr = np.load(f"{RANKS}/flpp_B{text}.npz")
    ar = dict(zip(allr["q"], allr["rank"]))
    diffs = []
    for qi in devq:
        e = [(N, R_DP, e2i[p]) for p in Q[qi]["hpo_pk"].split("|") if p]
        h = embed(np.array([qi]), text, "B", e)
        r = ranks_of(score_new(h, np.array([qi])), np.array([qi]))[0][2]
        diffs.append((ar[qi], r))
        del h
    a = np.array(diffs)
    L.append(f"- B{text} solo vs all-at-once on {len(devq)} DEV diseases: MRR all {np.mean(1 / a[:, 0]):.4f} vs solo {np.mean(1 / a[:, 1]):.4f}; "
             f"median |log2 rank ratio| {np.median(np.abs(np.log2(a[:, 0] / a[:, 1]))):.3f}; Spearman-free max abs rank diff {np.abs(a[:, 0] - a[:, 1]).max():.0f}")
    print(L[-1], flush=True)
open(f"{OUT}/s3_check.md", "w").write("\n".join(L) + "\n")
