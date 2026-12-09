"""Case study #7 evaluation exactly as in PREREG.md (P1 on Kegg50k valid, P2 on KEGG-2026 ded_clean + dg_clean)."""
import json, re, sys, os
import numpy as np, scipy.sparse as sp
ROOT = "/home/anhlq/Documents/2026-ltt"; sys.path.insert(0, ROOT); os.environ.setdefault("DGLBACKEND", "pytorch")
from fuselinker_plus import data as fdata
_V2 = os.environ.get("CS_VARIANT") == "v2"   # 2026-12-09: FL++ v2 + latest KLaR (same edges, same protocol)
KO = f"{ROOT}/case-study/kegg50k/out" + ("_v2" if _V2 else ""); A4 = f"{ROOT}/case-study/kegg50k/out" + ("_v2_A4" if _V2 else "_A4")
SYN = f"{ROOT}/case-study/kegg50k/out_A4/synleak_flags.npz"   # subset definition fixed by the orig run
kg = fdata.load_kg("kegg50k"); N = kg.num_nodes; tr = np.asarray(kg.train_data)
A = sp.coo_matrix((np.ones(len(tr)), (tr[:, 0], tr[:, 2])), shape=(N, N)).tocsr(); A = ((A + A.T) > 0).astype(np.float32).tocsr()
A2 = (A @ A).tocsr()
def path_le2(q, a):
    return np.array([(A[x, y] > 0) or (A2[x, y] > 0) for x, y in zip(q, a)])
ENT = [str(kg.kg.index2entity[i]) for i in range(N)]
NJ = json.load(open(f"{kg.data_dir}/fp_names_rich.json"))
def core(i):
    c = (NJ.get(ENT[i], {}).get("name", "") or "").split(" (")[0].strip().lower(); return c if len(c) >= 3 else ""
def prof(i):
    d = NJ.get(ENT[i], {}); return ((d.get("profile") or "") + " " + (d.get("name") or "")).lower()
def lex(c, t): return bool(c) and re.search(r"(?<![a-z0-9])" + re.escape(c) + r"(?![a-z0-9])", t) is not None
BASES = ["pop", "pc", "aa", "nncopy", "ppr", "pprrw", "klar"]
SEEDS = (42, 43, 44)
rng = np.random.default_rng(0)

def load(set_):
    d = np.load(f"{KO}/{set_}__typed2.npz"); t = d["triples"]; E = len(t)
    q = np.r_[t[:, 2], t[:, 0]]; a = np.r_[t[:, 0], t[:, 2]]; side = np.r_[np.zeros(E, int), np.ones(E, int)]
    rr = {k: np.mean([1 / d[f"{k}_s{s}"] for s in SEEDS], 0) if f"{k}_s42" in d.files else 1 / d[k] for k in ["flpp"] + BASES}
    seeds = np.stack([1 / d[f"flpp_s{s}"] for s in SEEDS])
    return dict(q=q, a=a, side=side, rr=rr, seeds=seeds, rel=np.r_[t[:, 1], t[:, 1]], t=t)

def boot(d, grp, n=2000):
    ug, inv = np.unique(grp, return_inverse=True); G = [np.where(inv == g)[0] for g in range(len(ug))]
    s = [d[np.concatenate([G[j] for j in rng.integers(0, len(G), len(G))])].mean() for _ in range(n)]
    return np.percentile(s, [2.5, 97.5])

def report(name, D, mask, extra=None):
    rr = {k: v[mask] for k, v in D["rr"].items()}
    if extra: rr.update({k: v[mask] for k, v in extra.items()})
    grp = D["side"][mask] * 10**7 + D["q"][mask]
    bases = [k for k in rr if k != "flpp"]; best = max(bases, key=lambda k: rr[k].mean())
    d = rr["flpp"] - rr[best]; lo, hi = boot(d, grp)
    ws = (D["seeds"][:, mask].mean(1) - rr[best].mean()).min()
    ok = d.mean() > 0 and lo > 0 and ws > 0
    print(f"\n### {name}  n={mask.sum()}  query entities={len(np.unique(grp))}")
    print("  " + "  ".join(f"{k} {v.mean():.3f}" for k, v in sorted(rr.items(), key=lambda x: -x[1].mean())))
    print(f"  FL++ - best({best}) = {d.mean():+.4f}  CI95 [{lo:+.4f}, {hi:+.4f}]  worst-seed margin {ws:+.4f}  W/L {(d>0).sum()}/{(d<0).sum()}  => {'PASS' if ok else 'FAIL'}")
    return ok

# ---------------- P1: Kegg50k valid
V = load("kegg_valid")
V["p2"] = path_le2(V["q"], V["a"])
V["lex"] = np.array([lex(core(a), prof(q)) or lex(core(q), prof(a)) for q, a in zip(V["q"], V["a"])])
print("V: frac path<=2 %.3f, lex %.3f" % (V["p2"].mean(), V["lex"].mean()))
P1 = report("P1  V no-path & lex-clean (PRIMARY)", V, ~V["p2"] & ~V["lex"])
report("V  with-path (control, descriptive)", V, V["p2"])
report("V  all", V, np.ones(len(V["q"]), bool))
for s_ in (0, 1): report(f"V no-path clean side{s_} (descr)", V, ~V["p2"] & ~V["lex"] & (V["side"] == s_))

# ---------------- P2: KEGG-2026 new edges
syn = np.load(SYN)["dg_strict"]
parts = []
for set_, drop in (("ded_clean", None), ("dg_strict", syn)):
    D = load(set_); E = len(D["t"])
    keep = np.ones(2 * E, bool) if drop is None else np.r_[~drop, ~drop]
    D["p2"] = path_le2(D["q"], D["a"])
    # best DWPC (A4, typed=1 protocol) vs FL++ in the same file
    dw = {}
    for s_ in (0, 1):
        f = np.load(f"{A4}/{set_}__side{s_}.npz"); assert (f["triples"] == D["t"]).all()
        for k in f.files:
            if k.startswith("dwpc_") or k.startswith("flpp_s"): dw.setdefault(k, [None, None])[s_] = 1 / f[k]
    dw = {k: np.r_[v[0], v[1]] for k, v in dw.items()}
    D["dw"] = dw; D["keep"] = keep; D["set"] = set_; parts.append(D)
    for s_ in (0, 1):
        m = keep & ~D["p2"] & (D["side"] == s_); report(f"N {set_} no-path side{s_} (descr)", D, m)
# pooled
cat = lambda k: np.concatenate([P[k] for P in parts])
Pd = dict(q=np.concatenate([P["q"] + 10**6 * i for i, P in enumerate(parts)]), side=cat("side"),
          rr={k: np.concatenate([P["rr"][k] for P in parts]) for k in parts[0]["rr"]},
          seeds=np.concatenate([P["seeds"] for P in parts], 1))
keep = cat("keep"); p2 = cat("p2")
print("\nN pooled: n kept %d, frac path<=2 among kept %.3f" % (keep.sum(), p2[keep].mean()))
P2 = report("P2  N pooled no-path (PRIMARY, slot protocol)", Pd, keep & ~p2)
report("N pooled with-path (control)", Pd, keep & p2)
# DWPC check (typed=1 file): FL++ typed1 vs best DWPC on the same slice
for P in parts:
    m = P["keep"] & ~P["p2"]
    fl = np.mean([P["dw"][f"flpp_s{s}"] for s in SEEDS], 0)[m]
    bd = max((k for k in P["dw"] if k.startswith("dwpc")), key=lambda k: P["dw"][k][m].mean())
    print(f"  DWPC check {P['set']} no-path: FL++(typed1) {fl.mean():.3f} vs best {bd} {P['dw'][bd][m].mean():.3f}")
print("\nRESULT: P1", "PASS" if P1 else "FAIL", "| P2", "PASS" if P2 else "FAIL", "| case study", "PASS" if P1 and P2 else "FAIL")
