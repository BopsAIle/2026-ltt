"""KLaR on kegg50k_all (train = Kegg50k train+valid+test) with a FIXED number of epochs per seed.

The original KLaR runs (klar/scripts/run_kegg50k.sh: max_epochs 30, patience 6, cosine T_max 30) select the
checkpoint by valid MRR. With valid inside the training graph that is impossible, so each seed is trained for
exactly the epoch count its original run selected (recovered by re-running the original script, see
runs_all/klar/best_epochs.json). Same model, optimiser, scheduler and loop as klar/train_klar.py.

usage (from /home/anhlq/Documents/2026-ltt/klar, DGL env):
  PYTHONPATH=. python ../case-study/kegg50k/scripts/train_klar_fixed.py
"""
import json, os, random, sys
import numpy as np, torch
from torch.utils.data import DataLoader

sys.path.insert(0, "/home/anhlq/Documents/2026-ltt/klar")
from klar.model.klar_net import KLaRLightningModule

CS = "/home/anhlq/Documents/2026-ltt/case-study/kegg50k"
PRO = f"{CS}/klar_all/pro_data"
OUT = f"{CS}/runs_all/klar"
EPOCHS = json.load(open(f"{OUT}/best_epochs.json"))      # {"42": n, ...}
MAX_EPOCHS = 30                                            # cosine T_max of the original runs


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


torch.set_float32_matmul_precision("high")
dev = "cuda"
train_pt = torch.load(f"{PRO}/train_triples.pt"); all_true = torch.load(f"{PRO}/all_true_triples.pt")
text_emb = torch.load(f"{PRO}/text_emb_pubmedbert.pt")
n_ent = sum(1 for l in open(f"{PRO}/entity2id.txt") if l.strip())
n_rel = sum(1 for l in open(f"{PRO}/relation2id.txt") if l.strip())
print(f"|V|={n_ent} |R|={n_rel} train={len(train_pt)}", flush=True)
loader = DataLoader(train_pt, batch_size=1024, shuffle=True, pin_memory=True)
for seed, n_ep in sorted(EPOCHS.items()):
    seed, n_ep = int(seed), int(n_ep)
    seed_everything(seed)
    m = KLaRLightningModule(num_entities=n_ent, num_relations=n_rel, text_embeddings=text_emb, train_triples=train_pt,
                            all_true_triples=all_true, d_s=256, d=256, num_rgnn_layers=2, num_experts=64, top_k=4,
                            num_negatives=128, margin=1.0, temperature=0.07, lambda_align=0.1, lambda_moe=0.01,
                            lr=2e-3, weight_decay=1e-4, dropout=0.1).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS, eta_min=1e-5)
    for ep in range(1, n_ep + 1):
        m.train(); L = []
        for b in loader:
            b = b.to(dev); opt.zero_grad(); loss = m.training_step(b, 0); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), max_norm=1.0); opt.step(); L.append(loss.item())
        sch.step()
        print(f"seed {seed} epoch {ep:02d}/{n_ep} loss {np.mean(L):.4f}", flush=True)
    d = f"{OUT}/KLaR_pubmedbert_E64_K4_seed{seed}"; os.makedirs(d, exist_ok=True)
    torch.save(m.state_dict(), f"{d}/best_model.pt")
print("done", flush=True)
