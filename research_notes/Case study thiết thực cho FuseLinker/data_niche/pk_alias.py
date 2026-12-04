"""Does nncopy win on PrimeKG c2 because the new node has a same-name twin among seen nodes?"""
import sys, os, re, numpy as np
sys.path.insert(0, "/home/anhlq/Documents/2026-ltt/case-study/primekg/scripts")
import cs1_common as C
from niche_stats import compare, fmt
OUT = os.path.dirname(os.path.abspath(__file__))
kg = C.get_kg(); q = np.load(f"{C.RANKS}/_queries.npz"); Q = q["Q"]
sel = np.load(f"{OUT}/pk_c2_sel_idx.npy"); Qs = Q[sel]
NM = np.load(f"{kg.data_dir}/fp_name_rich_pubmedbert_768.npy").astype(np.float32); NM /= np.linalg.norm(NM, axis=1, keepdims=True)
norm = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
seen = kg.seen; tid = kg.type_id
nn1, same, cos1 = [], [], []
for u in Qs[:, 0]:
    c = np.where(seen & (tid == tid[u]))[0]; s = NM[c] @ NM[u]; j = c[np.argmax(s)]
    nn1.append(j); cos1.append(s.max()); same.append(norm(kg.names[j]) == norm(kg.names[u]))
same = np.array(same); nn1 = np.array(nn1)
# does the 1-NN already carry the exact (r, answer) edge in train?
trs = set(map(tuple, kg.train_data.tolist()))
carry = np.array([((n, r, a) in trs) if s == 1 else ((a, r, n) in trs) for n, (u, r, a, s) in zip(nn1, Qs)])
print("same-name 1-NN", same.mean(), "1-NN carries the answer edge", carry.mean())
for i in np.where(same)[0][:5]: print("  ", kg.names[Qs[i, 0]], "|", kg.names[nn1[i]], kg.rel_names[Qs[i, 1]])
for i in np.where(carry & ~same)[0][:8]: print("  carry:", kg.names[Qs[i, 0]], "| NN:", kg.names[nn1[i]], "| ans:", kg.names[Qs[i, 2]], kg.rel_names[Qs[i, 1]])
fl = np.load(f"{C.RANKS}/flpp_pubmedbert.npz")["tc"][sel]; b = np.load(f"{OUT}/pk_c2_baselines_orig.npz")
base = {k: b[k + "_tc"] for k in ("nncopy10", "nncopyC10", "nnppr10", "ens")}
for nm, m in (("1-NN carries answer edge", carry), ("1-NN does NOT carry answer edge", ~carry),
              ("no carry & drug_protein", ~carry & (Qs[:, 1] == kg.rel_names.index("drug_protein")))):
    print(fmt(nm, compare(m, fl[None], base, Qs[:, 0], 10)))
np.save(f"{OUT}/pk_c2_nn1_carry.npy", carry)
