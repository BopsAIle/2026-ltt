"""Step 3: fit the Rephetio-style logistic regression on VALID edges (features = DWPC on the train graph).

Positives = valid CdG/CuG edges (gene -> compound). Negatives = 10 random compounds per positive that the
gene has no train/valid/test edge of that relation to. Features = log1p(DWPC) for every metapath +
log1p(compound relation-degree) + log1p(gene relation-degree) + log1p(gene total train degree).
Fit with torch (no sklearn in this env), L2 1e-3, LBFGS. Weights -> out/lr_<rel>.npz
"""
from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, "/home/anhlq/Documents/2026-ltt/case-study/hetionet_cs4/scripts")
from cs4_common import OUT_DIR, RELS, get_kg
from dwpc import DWPC, metapaths

LOG = open(f"{OUT_DIR}/s3_lr.txt", "w")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")


kg = get_kg()
comp = kg.compound_idx()
cpos = {int(c): j for j, c in enumerate(comp)}
say("building DWPC operators (train graph only)")
D = DWPC(kg)
rng = np.random.default_rng(0)

for rel in RELS:
    r = kg.rid(rel)
    MP = metapaths(rel)
    mp_names = list(MP)
    known = defaultdict(set)
    for h, rr, t in kg.total[kg.total[:, 1] == r].tolist():
        known[t].add(h)
    cdeg = np.zeros(kg.N)
    np.add.at(cdeg, kg.train[kg.train[:, 1] == r, 0], 1)
    gdeg = np.zeros(kg.N)
    np.add.at(gdeg, kg.train[kg.train[:, 1] == r, 2], 1)

    va = kg.valid[kg.valid[:, 1] == r]
    pos_g, pos_c = va[:, 2].astype(int), va[:, 0].astype(int)
    NEG = 10
    rows_g, rows_c, y = [], [], []
    for g, c in zip(pos_g.tolist(), pos_c.tolist()):
        rows_g.append(g); rows_c.append(c); y.append(1.0)
        kn = known.get(g, set())
        picks = 0
        while picks < NEG:
            cand = int(comp[rng.integers(0, len(comp))])
            if cand in kn:
                continue
            rows_g.append(g); rows_c.append(cand); y.append(0.0); picks += 1
    rows_g = np.array(rows_g); rows_c = np.array(rows_c); y = np.array(y, np.float32)
    say(f"\n{rel}: valid positives {len(pos_g)}, training rows {len(y)}")

    # features, in batches over unique genes
    F = np.zeros((len(y), len(mp_names) + 3), np.float32)
    ug = np.unique(rows_g)
    pos_in_rows = defaultdict(list)
    for i, g in enumerate(rows_g.tolist()):
        pos_in_rows[g].append(i)
    for s in range(0, len(ug), 512):
        gb = ug[s:s + 512]
        mats = {k: D.paths(gb, MP[k], comp) for k in mp_names}
        for bi, g in enumerate(gb.tolist()):
            idx = pos_in_rows[g]
            cj = np.array([cpos[int(rows_c[i])] for i in idx])
            for mi, k in enumerate(mp_names):
                F[idx, mi] = mats[k][bi, cj]
    F = np.log1p(F)
    F[:, len(mp_names)] = np.log1p(cdeg[rows_c])
    F[:, len(mp_names) + 1] = np.log1p(gdeg[rows_g])
    F[:, len(mp_names) + 2] = np.log1p(kg.train_degree[rows_g])
    mu, sd = F.mean(0), F.std(0) + 1e-6
    Fz = (F - mu) / sd

    X = torch.as_tensor(Fz); Y = torch.as_tensor(y)
    w = torch.zeros(X.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=300, history_size=20)
    pw = torch.as_tensor((y == 0).sum() / max((y == 1).sum(), 1), dtype=torch.float32)

    def closure():
        opt.zero_grad()
        z = X @ w + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, Y, pos_weight=pw) + 1e-3 * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        z = (X @ w + b).numpy()
    order = np.argsort(-z)
    auroc = (np.searchsorted(np.sort(z[y == 0]), z[y == 1], "left").mean()) / max((y == 0).sum(), 1)
    say(f"  in-sample AUROC {auroc:.3f}")
    wv = w.detach().numpy()
    for k, v in sorted(zip(mp_names + ["log_cdeg", "log_gdeg", "log_gtotdeg"], wv), key=lambda x: -abs(x[1]))[:8]:
        say(f"    {k:18s} {v:+.3f}")
    np.savez(f"{OUT_DIR}/lr_{rel}.npz", w=wv, b=b.detach().numpy(), mu=mu, sd=sd,
             mp_names=np.array(mp_names))
say("\ndone")
LOG.close()
