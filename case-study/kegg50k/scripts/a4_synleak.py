"""Flag post-2020 DISEASE_GENE edges whose answer gene carries a disease-series code of the query disease in its
2026 NCBI synonyms (e.g. CD151 'EBS7' = epidermolysis bullosa simplex 7; FTH1 'NBIA9'). Such synonyms are usually
assigned AFTER the gene-disease link is published -> temporal text leak.
Code families of disease H = acronyms of H's name / synonyms / subtypes / broader name (initials, stop words dropped)
  + letter prefixes of code-like synonyms (^[A-Z]{2,7}\\d+[A-Z]?$) shared by >= 2 TRAIN genes of H.
Edge flagged if a synonym token of the gene = <family><digits>[letter].   Also re-scores A4 on the unflagged subset.
usage: FuseLinker2026/.venv/bin/python case-study/kegg50k/scripts/a4_synleak.py"""
import json, re, pickle
from collections import defaultdict, Counter
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import variant as V   # env CS_VARIANT=orig|all|cur
D = "/home/anhlq/Documents/2026-ltt/FuseLinker2026/fuselinker/kegg50k"; CS = "/home/anhlq/Documents/2026-ltt/case-study/kegg50k"
P = json.load(open(f"{D}/fp_names_rich.json")); i2e = pickle.load(open(f"{D}/index2entity.pkl", "rb"))
STOP = {"with", "of", "and", "the", "type", "to", "in", "due", "or", "a", "an", "associated", "disease", "syndrome"}
CODE = re.compile(r"^([A-Z]{2,7})(\d+[A-Z]?)$")
def field(prof, key):
    m = re.search(rf"{key}: (.*?)(?:\. [A-Z][a-zA-Z ]+:|\.$)", prof)
    return [x.strip() for x in m.group(1).split(";" if ";" in m.group(1) else ",")] if m else []
def acr(name, keep_stop=False):
    w = [x for x in re.split(r"[\s,\-/()]+", name) if x]
    out = set()
    for ks in (False, True):
        ww = [x for x in w if ks or x.lower() not in STOP]
        if len(ww) >= 2: out.add("".join(x[0] for x in ww).upper())
    return out
def gsyn(g): return [s.strip() for s in field(P.get(g, {}).get("profile", ""), "Synonyms")]
tr = [l.split("\t") for l in open(f"{D}/train.txt").read().split("\n") if l]
tr = [(h, r, t) for h, r, t in tr] if len(tr[0]) == 3 else None
dgtrain = defaultdict(set)
for h, r, t in tr:
    if r == "DISEASE_GENE": dgtrain[h].add(t)
ALLPFX = defaultdict(set)   # prefix -> genes (any) whose synonyms carry <prefix><digits>
for k, v in P.items():
    if k.startswith("HSA:"):
        for x in field(v.get("profile", ""), "Synonyms"):
            m = CODE.match(x.strip())
            if m: ALLPFX[m.group(1)].add(k)
def families(H):
    p = P.get(H, {}); prof = p.get("profile", "")
    names = [p.get("name", "")] + field(prof, "Synonyms") + field(prof, "Subtypes") + field(prof, "Broader disease")
    fam = set().union(*[acr(n) for n in names if n])
    c = Counter(CODE.match(s).group(1) for g in dgtrain[H] for s in set(gsyn(g)) if CODE.match(s))
    # train-derived prefix only if specific to H: >= 2 train genes of H AND >= 30% of all genes carrying it are H genes
    fam |= {k for k, v in c.items() if v >= 2 and v / max(len(ALLPFX[k]), 1) >= 0.3}
    return {f for f in fam if len(f) >= 2}
def flag(H, g):
    fam = families(H)
    hits = [s for s in gsyn(g) if CODE.match(s) and CODE.match(s).group(1) in fam]
    sym = P.get(g, {}).get("name", "").split(" ")[0]
    if len(sym) >= 3 and re.search(rf"\b{re.escape(sym)}\b", P.get(H, {}).get("profile", "")): hits.append("sym-in-disease:" + sym)
    return hits
res = {}
FLAGS = {}
for sname in ("dg_strict", "dg_dated>=2019"):
    for side in (1, 0):
        d = np.load(f"{V.OUT_A4}/{sname}__side{side}.npz"); t = d["triples"]
        if V.VARIANT == "orig":
            fl = np.array([bool(flag(str(i2e[h]), str(i2e[g]))) for h, _, g in t])
        else:   # same edges, same order -> reuse the orig flags (subset definition must not change with the model)
            o = np.load(f"{CS}/out_A4/{sname}__side{side}.npz")["triples"]; assert (o == t).all()
            fl = np.load(f"{CS}/out_A4/synleak_flags.npz")[sname.replace(">=", "_ge")]
        FLAGS[sname] = fl
        if side == 1:
            ex = [(str(i2e[h]), P[str(i2e[h])]["name"][:40], str(i2e[g]), flag(str(i2e[h]), str(i2e[g]))) for (h, _, g), f in zip(t, fl) if f]
            import random; random.seed(1); ex = random.sample(ex, 15)
            print(f"\n{sname}: {fl.sum()}/{len(fl)} edges flagged ({fl.mean()*100:.1f}%)"); [print("   ", *e) for e in ex]
        def rr(k):
            ks = [x for x in d.files if x == k or (x.startswith(k + "_s") and x[len(k)+2:].isdigit())]
            return np.mean([1 / d[x] for x in ks], 0)
        q = t[:, 0] if side == 1 else t[:, 2]
        for lab, m in (("flagged", fl), ("UNflagged", ~fl)):
            if m.sum() == 0: continue
            g = defaultdict(list)
            for i in np.where(m)[0]: g[int(q[i])].append(i)
            G = [np.array(v) for v in g.values()]; rng = np.random.default_rng(0)
            def ci(x):
                idx = rng.integers(0, len(G), (5000, len(G))); s = np.array([x[v].sum() for v in G]); n = np.array([len(v) for v in G])
                return np.percentile(s[idx].sum(1) / n[idx].sum(1), [2.5, 97.5])
            M = {k: rr(k) for k in ("flpp", "klar", "pprrw", "ppr", "nncopy", "pop", "S1", "SK", "S2")}
            best = max(("klar", "pprrw", "ppr", "nncopy", "pop"), key=lambda k: M[k][m].mean())
            out = f"  side{side} {lab:9s} n={m.sum():4d} " + " ".join(f"{k} {M[k][m].mean():.4f}" for k in ("flpp", "S1", "S2")) + f" best-other {best} {M[best][m].mean():.4f}"
            for a, b in (("S2", "S1"), ("S2", "flpp"), ("flpp", best), ("S2", best)):
                x = (M[a] - M[b]); lo, hi = ci(x); out += f" | {a}-{b} {x[m].mean():+.4f}[{lo:+.4f},{hi:+.4f}]"
            print(out)

if V.VARIANT == "orig": np.savez(f"{CS}/out_A4/synleak_flags.npz", **{k.replace(">=", "_ge"): v for k, v in FLAGS.items()})
