"""PrimeKG: lexical-leak flags + typed 2-hop path-count (PC) baseline for selected relations on the c4 50k subset."""
import sys, re, json, numpy as np, scipy.sparse as sp
sys.path.insert(0, "/home/anhlq/Documents/2026-ltt/case-study/primekg/scripts")
import cs1_common as C
kg = C.get_kg(); te = kg.test_data; tr = np.asarray(kg.train_data); N = kg.num_nodes
R = C.RANKS; q = np.load(f"{R}/_queries.npz"); tidx, side = q["tidx"], q["side"]
sub = np.isin(tidx, kg.test_sub_idx)
fl = np.load(f"{R}/flpp_pubmedbert.npz")["full"]; po = np.load(f"{R}/pop.npz")["full"]; kl = np.load(f"{R}/klar_pubmedbert.npz")["full"]
names = json.load(open(f"{kg.data_dir}/fp_names_rich.json"))
prof = lambda i: ((names[kg.ent[i]].get("profile") or "") + " " + kg.names[i]).lower()
def core(i):
    c = kg.names[i].split(" (")[0].strip().lower(); return c if len(c) >= 3 else ""
def lex(c, t): return bool(c) and re.search(r"(?<![a-z0-9])" + re.escape(c) + r"(?![a-z0-9])", t) is not None
und = np.r_[tr[:, [0, 2]], tr[:, [2, 0]]]
A = sp.csr_matrix((np.ones(len(und), np.float32), (und[:, 0], und[:, 1])), shape=(N, N)); A.data[:] = 1
cnt = np.zeros((2, kg.num_rels, N)); np.add.at(cnt[0], (tr[:, 1], tr[:, 0]), 1); np.add.at(cnt[1], (tr[:, 1], tr[:, 2]), 1)
tails, heads = kg.known
want = sys.argv[1:]
for w in want:
    rn, sd = w.split("|"); r = kg.rel_names.index(rn); sd = 0 if sd == "head?" else 1
    rows = np.where(sub & (te[tidx, 1] == r) & (side == sd))[0]
    lx = np.zeros(len(rows), bool); pc = np.zeros(len(rows))
    for j0 in range(0, len(rows), 256):
        b = rows[j0:j0 + 256]; T = te[tidx[b]]
        qn = T[:, 2] if sd == 0 else T[:, 0]; an = T[:, 0] if sd == 0 else T[:, 2]
        M2 = (A[qn] @ A).toarray().astype(np.float64); M2[np.arange(len(b)), qn] = 0
        pop = cnt[sd][r][None, :].repeat(len(b), 0)
        s = M2 * 1e6 + pop; cand = pop > 0; cand[np.arange(len(b)), an] = True
        tg = s[np.arange(len(b)), an].copy(); s[~cand] = -np.inf
        for i, (h, rr, t) in enumerate(T.tolist()):
            kn = heads.get((rr, t), ()) if sd == 0 else tails.get((h, rr), ())
            kn = [k for k in kn if k != an[i]]
            if kn: s[i, kn] = -np.inf
            lx[j0 + i] = lex(core(an[i]), prof(qn[i])) or lex(core(qn[i]), prof(an[i]))
        pc[j0:j0 + len(b)] = 1 + (s > tg[:, None]).sum(1) + 0.5 * ((s == tg[:, None]).sum(1) - 1)
    f, p, k = 1 / fl[rows], 1 / po[rows], 1 / kl[rows]; c = 1 / pc
    cl = ~lx
    print(f"{w}: n={len(rows)} lexleak={lx.mean():.3f} | ALL FL++ {f.mean():.3f} KLaR {k.mean():.3f} Pop {p.mean():.3f} PC {c.mean():.3f}"
          f" | LEX-CLEAN n={cl.sum()} FL++ {f[cl].mean():.3f} Pop {p[cl].mean():.3f} PC {c[cl].mean():.3f} W/L vs PC {(f[cl]>c[cl]).sum()}/{(f[cl]<c[cl]).sum()}", flush=True)
    # examples: lex-clean, FL++ <=10, pop & PC & KLaR > 50
    ex = rows[cl & (fl[rows] <= 5) & (po[rows] > 50) & (pc > 50) & (kl[rows] > 50)][:6]
    for e in ex:
        h, rr, t = te[tidx[e]]; qn, an = (t, h) if sd == 0 else (h, t)
        print(f"   - {kg.names[qn]} -> {kg.names[an]} | FL++ {fl[e]:.0f} KLaR {kl[e]:.0f} Pop {po[e]:.0f} PC {pc[list(rows).index(e)]:.0f}")
