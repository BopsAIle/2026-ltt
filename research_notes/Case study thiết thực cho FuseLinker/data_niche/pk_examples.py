"""Examples: PrimeKG new drug -> protein target (c2 answer-seen), FL++ vs nncopy10; nearest seen drugs."""
import sys, os, numpy as np
sys.path.insert(0, "/home/anhlq/Documents/2026-ltt/case-study/primekg/scripts")
import cs1_common as C
OUT = os.path.dirname(os.path.abspath(__file__))
kg = C.get_kg(); Q = np.load(f"{C.RANKS}/_queries.npz")["Q"]; sel = np.load(f"{OUT}/pk_c2_sel_idx.npy"); Qs = Q[sel]
fl = np.load(f"{C.RANKS}/flpp_pubmedbert.npz")["tc"][sel]; nn = np.load(f"{OUT}/pk_c2_baselines_orig.npz")["nncopy10_tc"]
carry = np.load(f"{OUT}/pk_c2_nn1_carry.npy")
NM = np.load(f"{kg.data_dir}/fp_name_rich_pubmedbert_768.npy").astype(np.float32); NM /= np.linalg.norm(NM, axis=1, keepdims=True)
dp = np.where(Qs[:, 1] == kg.rel_names.index("drug_protein"))[0]
drugs = np.where(kg.seen & (kg.type_id == kg.type_id[Qs[dp[0], 0]]))[0]
def nns(u, k=3):
    s = NM[drugs] @ NM[u]; o = np.argsort(-s)[:k]; return "; ".join(f"{kg.names[drugs[j]]}({s[j]:.3f})" for j in o)
print("drug_protein new-drug queries", len(dp), "unique drugs", len(set(Qs[dp, 0])), "1-NN carries answer", carry[dp].mean())
print("\n-- nncopy wins most (FL rank / nncopy rank)")
for i in dp[np.argsort(np.log(nn[dp]) - np.log(fl[dp]))][:8]:
    print(f"  {kg.names[Qs[i,0]]} -> {kg.names[Qs[i,2]]}: FL {fl[i]:.0f} nncopy {nn[i]:.0f} | NN: {nns(Qs[i,0])}")
print("\n-- FL++ wins most")
for i in dp[np.argsort(np.log(fl[dp]) - np.log(nn[dp]))][:8]:
    print(f"  {kg.names[Qs[i,0]]} -> {kg.names[Qs[i,2]]}: FL {fl[i]:.0f} nncopy {nn[i]:.0f} | NN: {nns(Qs[i,0])}")
