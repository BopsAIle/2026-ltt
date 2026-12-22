"""Case study A: score KEGG edges added after the Kegg50k snapshot with FL++ / KLaR / Pop / CN.

usage (from /home/anhlq/Documents/2026-ltt, DGL env):
  FuseLinker2026/.venv/bin/python case-study/kegg50k/scripts/score_new_edges.py --set ded_clean
  ... --set dg_dated --models flpp,klar,pop,cn --typed 1 --limit 20   (limit = smoke test)

Sets (case-study/kegg50k/data):
  ded_strict  DRUG_EFFICACY_DISEASE strict_post2020 (1,644)      new_edge_sets.json
  ded_clean   DRUG_EFFICACY_DISEASE clean subset (1,103)         ded_strict_clean.json
  dg_strict   DISEASE_GENE strict_post2020 (1,016)               new_edge_sets.json
  dg_dated    DISEASE_GENE with first-citation year (546)        dg_strict_dated.json (year>=2019 flag kept)
  dtg_strict  DRUG_TARGET_GENE strict_post2020 (75)
  kegg_test   the normal Kegg50k test set (sanity check vs ranks_test/*.npz; use --typed 0)
  ng_strict   NETWORK_GENE strict_post2020 (55)

Models: flpp, klar (3 seeds each), pop, cn (2-hop count, half ties = A1 version), and the A3 non-learned
baselines pc, aa, nncopy (same as scripts/mine.py, Pop tie-break), ppr (FL++'s own APPNP operator seeded at
the query: sym-norm A+I, alpha 0.15, K 10), pprrw (random-walk PPR, alpha 0.15, K 20).
Check: --set kegg_test --typed 2 --models pc,aa,nncopy reproduces ranks_test/kegg50k__struct_*.npz.

Ranking = same as fuselinker_plus/evaluate.full_ranks: 1-indexed, half ties, filtered.
Filter = every Kegg50k triple (train/valid/test) + EVERY edge KEGG knows today for that relation
(all categories in new_edge_sets.json, incl. truncation_fix), except the answer itself.
--typed 1 additionally restricts candidates to the answer's node type (by KEGG ID prefix).
--typed 2 restricts candidates to nodes filling slot (r, side) in train, + the answer (mine.py protocol).
Output: case-study/kegg50k/out/<set>__typed<0|1>.npz  (+ printed table, bootstrap CI by query entity).
"""
import argparse, json, os, sys, time
from collections import defaultdict
import numpy as np, torch

ROOT = "/home/anhlq/Documents/2026-ltt"
CS = f"{ROOT}/case-study/kegg50k"
sys.path.insert(0, ROOT)
os.environ.setdefault("DGLBACKEND", "pytorch")
from fuselinker_plus import data as fdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import variant as V   # env CS_VARIANT=orig|all|cur selects graph, models and output dir

ap = argparse.ArgumentParser()
ap.add_argument("--set", required=True)
ap.add_argument("--models", default="flpp,klar,pop,cn")
ap.add_argument("--seeds", default="42,43,44")
ap.add_argument("--typed", type=int, default=0)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--merge", type=int, default=0, help="1: keep models already stored in the output npz")
a = ap.parse_args()
DEV = torch.device("cuda" if torch.cuda.is_available() and os.environ.get("CPU") != "1" else "cpu")
SEEDS = [int(s) for s in a.seeds.split(",")]

# ---------------------------------------------------------------- graph + edge set
kg = fdata.load_kg(V.KG)
E2I = kg.kg.entity2index
I2E = [str(kg.kg.index2entity[i]) for i in range(kg.num_nodes)]
RNAME = {kg.kg.index2relation[i][1]: i for i in range(kg.num_rels)}
N = kg.num_nodes


def typ(n):
    if n.startswith("HSA:"): return "gene"
    if n.startswith("hsa"): return "path"
    return {"D": "drug", "H": "dis", "N": "net"}.get(n[0], "?")


TYPE = np.array([typ(x) for x in I2E])
NES = json.load(open(f"{CS}/data/new_edge_sets.json"))
SETS = {
    "ded_strict": ("DRUG_EFFICACY_DISEASE", lambda: NES["DRUG_EFFICACY_DISEASE"]["strict_post2020"]),
    "ded_clean": ("DRUG_EFFICACY_DISEASE", lambda: json.load(open(f"{CS}/data/ded_strict_clean.json"))),
    "dg_strict": ("DISEASE_GENE", lambda: NES["DISEASE_GENE"]["strict_post2020"]),
    "dg_dated": ("DISEASE_GENE", lambda: json.load(open(f"{CS}/data/dg_strict_dated.json"))),
    "dtg_strict": ("DRUG_TARGET_GENE", lambda: NES["DRUG_TARGET_GENE"]["strict_post2020"]),
    "ng_strict": ("NETWORK_GENE", lambda: NES["NETWORK_GENE"]["strict_post2020"]),
}
if a.set in ("kegg_test", "kegg_valid"):   # kegg_test = sanity check vs ranks_test/; kegg_valid = case study #7
    rel_name, r_id = None, None
    trip = np.asarray(kg.test_data if a.set == "kegg_test" else kg.valid_data, dtype=np.int64); year = -np.ones(len(trip), int)
else:
    rel_name, loader = SETS[a.set]
    r_id = RNAME[rel_name]
    raw = loader()
    year = np.array([x[2] if len(x) > 2 else -1 for x in raw])
    keep = [i for i, x in enumerate(raw) if x[0] in E2I and x[1] in E2I]
    print(f"{a.set}: {len(raw)} edges, {len(raw) - len(keep)} dropped (node not in Kegg50k)")
    trip = np.array([[E2I[raw[i][0]], r_id, E2I[raw[i][1]]] for i in keep], dtype=np.int64)
    year = year[keep]
if a.limit: trip, year = trip[: a.limit], year[: a.limit]
E = len(trip)

# filter index: Kegg50k total + all edges KEGG knows today for this relation
known_t, known_h = defaultdict(set), defaultdict(set)
for h, r, t in np.asarray(kg.total_data).tolist():
    known_t[(h, r)].add(t); known_h[(r, t)].add(h)
for cat, lst in (NES[rel_name].items() if rel_name else []):
    for x in lst:
        hs, ts = x[0], x[1]
        if hs in E2I and ts in E2I:
            known_t[(E2I[hs], r_id)].add(E2I[ts]); known_h[(r_id, E2I[ts])].add(E2I[hs])

tr = np.asarray(kg.train_data)


# slot fill counts in train: cnt[side, r, node] (side 0 = head slot). Used by Pop, by the Pop
# tie-break of the structural baselines, and by --typed 2 (candidates = slot fillers + answer).
cnt = np.zeros((2, kg.num_rels, N)); np.add.at(cnt[0], (tr[:, 1], tr[:, 0]), 1); np.add.at(cnt[1], (tr[:, 1], tr[:, 2]), 1)
CNT = torch.as_tensor(cnt, device=DEV)


def ranks_from_scores(score_fn, tiebreak=False):
    """score_fn(side, idx_tensor) -> [B, N] scores; side 0 = predict head, 1 = predict tail.
    tiebreak=True: lexicographic ranking (score, then relation popularity of the slot), as in mine.py.
    --typed 0: all N nodes; 1: nodes of the answer's type; 2: nodes filling slot (r, side) in train + answer."""
    out = np.empty(2 * E)
    for side in (0, 1):
        for s in range(0, E, 256):
            b = trip[s:s + 256]
            bt = torch.as_tensor(b, device=DEV)
            sc = score_fn(side, bt).double().clone()
            ar = torch.arange(len(b), device=DEV)
            ans = b[:, 0] if side == 0 else b[:, 2]
            at = torch.as_tensor(ans, device=DEV)
            tgt = sc[ar, at].clone()
            for i, (h, r, t) in enumerate(b.tolist()):
                kn = known_h[(r, t)] if side == 0 else known_t[(h, r)]
                kn = [k for k in kn if k != ans[i]]
                if kn: sc[i, kn] = float("-inf")
                if a.typed == 1:
                    sc[i, torch.as_tensor(TYPE != TYPE[ans[i]], device=DEV)] = float("-inf")
            if a.typed == 2:
                sc[CNT[side][bt[:, 1]] <= 0] = float("-inf")
            sc[ar, at] = tgt
            if tiebreak:
                pb = CNT[side][bt[:, 1]]; pt = pb[ar, at]
                same = sc == tgt[:, None]
                gt = (sc > tgt[:, None]).sum(1) + (same & (pb > pt[:, None])).sum(1)
                eq = (same & (pb == pt[:, None])).sum(1) - 1
            else:
                gt = (sc > tgt[:, None]).sum(1); eq = (sc == tgt[:, None]).sum(1) - 1
            out[side * E + s: side * E + s + len(b)] = (1 + gt + 0.5 * eq).cpu().numpy()
    return out


RES = {}
models = a.models.split(",")
t0 = time.time()
if "flpp" in models and V.VARIANT == "v2":   # FL++ v2: full model score (decoder + Stage-3 structural blend)
    from flv2 import V2Scorer
    for sd in SEEDS:
        m2 = V2Scorer(sd, kg, DEV)
        RES[f"flpp_s{sd}"] = ranks_from_scores(lambda side, b, m2=m2: m2.score(side, b))
        del m2; torch.cuda.empty_cache()
elif "flpp" in models:
    for sd in SEEDS:
        d = torch.load(f"{V.EMB}/kegg50k__flpp_s{sd}_emb.pt", map_location=DEV)
        emb, w = d["emb"].to(DEV), d["w"].to(DEV)

        def fn(side, b, emb=emb, w=w):
            q = emb[b[:, 2]] * w[b[:, 1]] if side == 0 else emb[b[:, 0]] * w[b[:, 1]]
            return q @ emb.t()
        RES[f"flpp_s{sd}"] = ranks_from_scores(fn)
if "lite" in models:   # PrismLink-Lite: prismlink_lite/runs/<kg>/pubmedbert_s{sd}_cs/best.pt
    from types import SimpleNamespace
    sys.path.insert(0, f"{ROOT}/case-study/lite_cs/scripts")
    import common as _CL
    _kv = SimpleNamespace(data_dir=kg.data_dir, N=N, R=kg.num_rels, train=tr, deg=np.asarray(kg.train_degree))
    for sd in SEEDS:
        _ck = os.environ.get("LITE_CKPT", f"{ROOT}/prismlink_lite/runs/{kg.name}/pubmedbert_s{{sd}}_cs/best.pt").format(sd=sd)
        _m, _, _ = _CL.load_lite(_kv, _ck)
        _ctx = _m.prepare()

        def fn(side, b, _m=_m, _ctx=_ctx):
            with torch.no_grad():
                q = b[:, 2] if side == 0 else b[:, 0]
                qr = b[:, 1] + _m.R if side == 0 else b[:, 1]
                return _m.score_all(q, qr, _ctx)
        RES[f"lite_s{sd}"] = ranks_from_scores(fn)
        del _m, _ctx; torch.cuda.empty_cache()
if "klar" in models:
    sys.path.insert(0, f"{ROOT}/klar")
    from klar.model.klar_net import KLaRLightningModule
    pro = V.KLAR_PRO
    tp, ap_ = torch.load(f"{pro}/train_triples.pt"), torch.load(f"{pro}/all_true_triples.pt")
    temb = torch.load(f"{pro}/text_emb_pubmedbert.pt")
    nrel = sum(1 for l in open(f"{pro}/relation2id.txt") if l.strip())
    ents = [l.split("\t")[0].strip() for l in open(f"{pro}/entity2id.txt") if l.strip()]
    assert len(ents) == N
    for sd in SEEDS:
        mm = KLaRLightningModule(num_entities=N, num_relations=nrel, text_embeddings=temb,
                                 train_triples=tp, all_true_triples=ap_).to(DEV)
        st = torch.load(V.KLAR_CKPT.format(sd=sd), map_location=DEV)
        for k in ("edge_src", "edge_dst", "edge_rel", "segment_ids"):   # old checkpoints: keep fresh buffers
            if k in st and hasattr(mm, k): st[k] = getattr(mm, k)
        mm.load_state_dict(st); mm.eval()
        z = torch.load(f"{V.EMB}/kegg50k__klar_s{sd}_z.pt", map_location=DEV)["z"]

        def fn(side, b, mm=mm, z=z):
            with torch.no_grad():
                if side == 1: return mm.decoder.score_all_tails(z, b[:, 0], b[:, 1])
                return mm.decoder.score_all_heads(z, b[:, 1], b[:, 2])
        RES[f"klar_s{sd}"] = ranks_from_scores(fn)
if "pop" in models:
    RES["pop"] = ranks_from_scores(lambda side, b: CNT[side][b[:, 1]])
# ---- structural / non-learned baselines (A3). All relation-agnostic on the undirected binary train graph,
# except nncopy. pc/aa/nncopy follow scripts/mine.py (Pop tie-break); cn = pc WITHOUT tie-break (A1 version).
import scipy.sparse as sp
A = sp.coo_matrix((np.ones(len(tr)), (tr[:, 0], tr[:, 2])), shape=(N, N)).tocsr(); A = ((A + A.T) > 0).astype(np.float32).tocsr()
dA = np.asarray(A.sum(1)).ravel()


def qnodes(side, b):
    return (b[:, 2] if side == 0 else b[:, 0]).cpu().numpy()


def two_hop(M):
    def fn(side, b):
        q = qnodes(side, b)
        S = (M[q] @ A).toarray().astype(np.float64); S[np.arange(len(q)), q] = 0.0
        return torch.as_tensor(S, device=DEV)
    return fn


if "cn" in models:
    RES["cn"] = ranks_from_scores(two_hop(A))
if "pc" in models:
    RES["pc"] = ranks_from_scores(two_hop(A), tiebreak=True)
if "aa" in models:
    AW = (A @ sp.diags(np.where(dA > 1, 1.0 / np.log(np.maximum(dA, 2)), 0.0).astype(np.float32))).tocsr()
    RES["aa"] = ranks_from_scores(two_hop(AW), tiebreak=True)
if "nncopy" in models:   # copy the r-edges of the 10 name-nearest nodes (PubMedBERT fp_name_rich), weighted by cosine
    NM = np.load(f"{kg.data_dir}/fp_name_rich_pubmedbert_768.npy").astype(np.float32); assert NM.shape[0] == N
    NM /= np.maximum(np.linalg.norm(NM, axis=1, keepdims=True), 1e-9)
    TR_T = [sp.csr_matrix((np.ones((tr[:, 1] == r).sum(), np.float32), (tr[tr[:, 1] == r, 0], tr[tr[:, 1] == r, 2])), shape=(N, N)) for r in range(kg.num_rels)]
    TR_H = [m.T.tocsr() for m in TR_T]
    KNN = 10

    def fn(side, b):
        q = qnodes(side, b); rb = b[:, 1].cpu().numpy()
        S = NM[q] @ NM.T; S[np.arange(len(q)), q] = -np.inf
        idx = np.argpartition(-S, KNN, axis=1)[:, :KNN]; sims = np.take_along_axis(S, idx, 1)
        out = np.zeros((len(q), N))
        for r in np.unique(rb):
            m = np.where(rb == r)[0]
            W = sp.csr_matrix((np.maximum(sims[m], 0).ravel(), (np.repeat(np.arange(len(m)), KNN), idx[m].ravel())), shape=(len(m), N))
            out[m] = (W @ (TR_H[r] if side == 0 else TR_T[r])).toarray()
        return torch.as_tensor(out, device=DEV)
    RES["nncopy"] = ranks_from_scores(fn, tiebreak=True)
if "ppr" in models or "pprrw" in models:
    # ppr  : the exact propagation operator FL++ uses (APPNP on Â = D^-1/2 (A+I) D^-1/2, alpha 0.15, K 10), seeded at q
    # pprrw: classic random-walk PPR, p <- alpha e_q + (1-alpha) P^T p with P = D^-1 A, alpha 0.15, K 20
    Ac = A.tocoo()

    def make_ppr(kind):
        if kind == "ppr":
            rows = np.r_[Ac.row, np.arange(N)]; cols = np.r_[Ac.col, np.arange(N)]
            dinv = (dA + 1.0) ** -0.5; vals, K = dinv[rows] * dinv[cols], 10
        else:   # column j = neighbours of j / deg(j)  ->  Op @ p spreads each node's mass evenly to its neighbours
            rows, cols = Ac.row, Ac.col; vals, K = 1.0 / np.maximum(dA[cols], 1), 20
        Op = torch.sparse_coo_tensor(torch.as_tensor(np.stack([rows, cols]), dtype=torch.long),
                                     torch.as_tensor(vals, dtype=torch.float32), (N, N)).coalesce().to(DEV)

        def fn(side, b):
            q = torch.as_tensor(qnodes(side, b), device=DEV)
            x = torch.zeros(N, len(q), device=DEV); x[q, torch.arange(len(q), device=DEV)] = 1.0
            z = x.clone()
            for _ in range(K): z = (1 - 0.15) * torch.sparse.mm(Op, z) + 0.15 * x
            S = z.t().double(); S[torch.arange(len(q), device=DEV), q] = 0.0
            return S
        return fn
    for k in ("ppr", "pprrw"):
        if k in models: RES[k] = ranks_from_scores(make_ppr(k), tiebreak=True)
print(f"scored in {time.time() - t0:.0f}s on {DEV}")

# ---------------------------------------------------------------- summary + bootstrap by query entity
os.makedirs(V.OUT_A3, exist_ok=True)
_f = f"{V.OUT_A3}/{a.set}__typed{a.typed}.npz"
if a.merge and os.path.exists(_f):
    _o = np.load(_f); assert (_o["triples"] == trip).all()
    RES = {**{k: _o[k] for k in _o.files if k not in ("triples", "year")}, **RES}
np.savez(f"{V.OUT_A3}/{a.set}__typed{a.typed}.npz", triples=trip, year=year, **RES)


def rr(k):  # mean reciprocal rank over seeds -> [2E]
    ks = [x for x in RES if x == k or x.startswith(k + "_s")]
    return np.mean([1 / RES[x] for x in ks], 0)


fam = sorted({k.split("_s")[0] for k in RES})
rng = np.random.default_rng(0)
for side, lab in ((1, "predict TAIL"), (0, "predict HEAD")):
    sl = slice(side * E, (side + 1) * E)
    qn = trip[:, 0] if side == 1 else trip[:, 2]
    groups = defaultdict(list)
    for i, q in enumerate(qn): groups[q].append(i)
    G = list(groups.values())
    print(f"\n== {a.set} {lab}  n_edges={E} n_query_entities={len(G)} typed={a.typed}")
    for k in fam:
        x = rr(k)[sl]; print(f"  {k:5s} MRR {x.mean():.4f}  H@10 {np.mean(1 / x <= 10):.3f}")
    if "flpp" in fam:
        f = rr("flpp")[sl]
        for k in fam:
            if k == "flpp": continue
            dlt = f - rr(k)[sl]; bs = []
            for _ in range(a.boot):
                idx = np.concatenate([G[j] for j in rng.integers(0, len(G), len(G))]); bs.append(dlt[idx].mean())
            lo, hi = np.percentile(bs, [2.5, 97.5])
            print(f"  FL++ - {k:5s} = {dlt.mean():+.4f}  CI95 [{lo:+.4f}, {hi:+.4f}]  W/L {(dlt > 0).sum()}/{(dlt < 0).sum()}")
