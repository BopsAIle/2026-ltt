"""Step 5: the KLaR baseline (3 seeds) on the same two keys, using the identical metric code.

The suppkg checkpoints needed a graph-buffer fix (case-study/suppkg/scripts/adapters.py); the same guard is
applied here and reported, so a silent index mismatch cannot pass.

usage: s5_klar.py REL [LIMIT_GENES]  -> out/scored_klar_<REL>.npz
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, "/home/anhlq/Documents/2026-ltt/case-study/hetionet_cs4/scripts")
from cs4_common import OUT_DIR, ROOT, SEEDS, get_kg
from metrics import gene_metrics
from scipy.stats import rankdata

REL = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 0
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(int(os.environ.get("NT", "8")))
LOG = open(f"{OUT_DIR}/s5_klar_{REL}.log", "w")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


kg = get_kg()
r = kg.rid(REL)
comp = kg.compound_idx()
NC = len(comp)
cpos = {int(c): j for j, c in enumerate(comp)}
keys = np.load(f"{OUT_DIR}/keys.npz")
posA, posB = defaultdict(list), defaultdict(list)
for g, c in zip(keys[f"{REL}_A_g"].tolist(), keys[f"{REL}_A_c"].tolist()):
    posA[g].append(cpos[c])
for g, c in zip(keys[f"{REL}_B_g"].tolist(), keys[f"{REL}_B_c"].tolist()):
    posB[g].append(cpos[c])
eval_genes = np.array(sorted(set(posA) | set(posB)), np.int64)
if LIMIT:
    eval_genes = eval_genes[:LIMIT]
known = defaultdict(set)
for h, rr, t in kg.total[kg.total[:, 1] == r].tolist():
    known[t].add(cpos[h])
cdeg = np.zeros(kg.N)
np.add.at(cdeg, kg.train[kg.train[:, 1] == r, 0], 1)
dec = np.minimum((rankdata(cdeg[comp], "average") / (NC + 1) * 10).astype(int), 9)
say(f"{REL}: {len(eval_genes)} eval genes, device {DEV}")

base = f"{ROOT}/klar"
sys.path.insert(0, base)
from klar.model.klar_net import KLaRLightningModule

pro = f"{base}/data/hetionet_aligned/pro_data"
train_pt = torch.load(f"{pro}/train_triples.pt")
test_pt = torch.load(f"{pro}/test_triples.pt")
all_true = torch.load(f"{pro}/all_true_triples.pt")
n_ent = sum(1 for l in open(f"{pro}/entity2id.txt") if l.strip())
n_rel = sum(1 for l in open(f"{pro}/relation2id.txt") if l.strip())
text_emb = torch.load(f"{pro}/text_emb_pubmedbert.pt")
assert n_ent == kg.N, f"entity count {n_ent} != {kg.N}"
assert np.array_equal(test_pt.numpy(), kg.test), "KLaR test triples are in a different order"
say(f"KLaR data: {n_ent} entities, {n_rel} relations; test triples identical to FL++ index space")

MODELS = [f"klar_s{s}" for s in SEEDS]
res = {k: {m: [] for m in MODELS} for k in ("A", "B")}
gid = {k: {m: [] for m in MODELS} for k in ("A", "B")}
top = {k: {m: [] for m in MODELS} for k in ("A", "B")}
mpair = {k: {m: [] for m in MODELS} for k in ("A", "B")}

for seed in SEEDS:
    model = KLaRLightningModule(num_entities=n_ent, num_relations=n_rel, text_embeddings=text_emb,
                                train_triples=train_pt, all_true_triples=all_true).to(DEV)
    sd = torch.load(f"{base}/output/hetionet_aligned/KLaR_pubmedbert_E64_K4_seed{seed}/best_model.pt",
                    map_location=DEV)
    bufs = ("edge_src", "edge_dst", "edge_rel", "segment_ids")
    need_fix = not torch.equal(sd["edge_rel"].cpu(), model.edge_rel.cpu())
    assert sd["edge_src"].numel() == model.edge_src.numel()
    assert torch.equal(torch.sort(sd["edge_rel"].cpu())[0], torch.sort(model.edge_rel.cpu())[0])
    if need_fix:
        for k in bufs:
            sd[k] = getattr(model, k)
    model.load_state_dict(sd)
    model.eval()
    say(f"seed {seed}: loaded (graph-buffer fix {'applied' if need_fix else 'not needed'})")
    with torch.no_grad():
        z_all, _, _ = model.compute_entity_representations()
    rng = np.random.default_rng(12345)
    m = f"klar_s{seed}"
    with torch.no_grad():
        for s0 in range(0, len(eval_genes), 128):
            gb = eval_genes[s0:s0 + 128]
            t_ids = torch.as_tensor(gb, device=DEV)
            r_ids = torch.full((len(gb),), r, device=DEV, dtype=torch.long)
            S = model.decoder.score_all_heads(z_all, r_ids, t_ids).double().cpu().numpy()[:, comp]
            for bi, g in enumerate(gb.tolist()):
                bmask = np.ones(NC, bool)
                for x in known.get(g, ()):
                    bmask[x] = False
                for key, pmap in (("A", posA), ("B", posB)):
                    if g not in pmap:
                        continue
                    p = np.array(sorted(set(pmap[g])))
                    cand = bmask.copy()
                    if key == "A":
                        cand[p] = True
                    mt, tp, mp = gene_metrics(S[bi], cand, p, dec, rng)
                    if mt is None:
                        continue
                    res[key][m].append(mt); gid[key][m].append(g)
                    top[key][m].append(np.pad(tp, (0, 100 - len(tp)), constant_values=-1))
                    mpair[key][m].append(mp)
            if (s0 // 128) % 20 == 0:
                say(f"  seed {seed}: {s0 + len(gb)}/{len(eval_genes)}")
    del model, z_all

out = {}
fields = ["npos", "ncand", "mrr_pairs", "n_pairs", "mrr_gene", "mrr_pairs_strict",
          "mrr_gene_strict", "first_hit", "p10", "p20", "p100",
          "r100", "hits10_pairs", "hits100_pairs", "ap"]
for key in ("A", "B"):
    for m in MODELS:
        if not res[key][m]:
            continue
        out[f"{key}__{m}__gene"] = np.array(gid[key][m], np.int64)
        for f in fields:
            out[f"{key}__{m}__{f}"] = np.array([x[f] for x in res[key][m]], np.float64)
        out[f"{key}__{m}__top100"] = np.stack(top[key][m]).astype(np.int16)
        out[f"{key}__{m}__mpair"] = np.array(mpair[key][m], np.int64)
out["models"] = np.array(MODELS)
np.savez(f"{OUT_DIR}/scored_klar_{REL}.npz", **out)
say(f"wrote {OUT_DIR}/scored_klar_{REL}.npz")
LOG.close()
