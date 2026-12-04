"""Bước 1 (SuppKG): gắn nhãn rò rỉ cho valid/test và tính baseline không học theo từng nhãn.

Nhãn (xét theo thứ tự, chỉ so với train): reverse, same_pair, alias, unseen, clean.
Baseline dùng xếp hạng filtered trên toàn bộ node, cả chiều thay đầu lẫn thay đuôi.

Chạy:
  python -I step1_tags_baselines.py <thư mục suppkg> <thư mục ra>
Ra: <thư mục ra>/{valid,test}_tags.tsv và bảng baseline in ra màn hình.
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

D, OUT = sys.argv[1], Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
rd = lambda f: pd.read_csv(f"{D}/{f}.tsv", sep="\t", header=None, names=["h", "r", "t"], dtype=str)
tr, va, te = rd("train"), rd("valid"), rd("test")
al = pd.concat([tr, va, te], ignore_index=True)
cui = lambda x: x.rsplit("_", 1)[0]
st = lambda x: x.rsplit("_", 1)[-1]
SYM = {"COEXISTS_WITH", "INTERACTS_WITH"}

# ---------------- gắn nhãn ----------------
trT = set(map(tuple, tr[["h", "r", "t"]].values))
trPair = defaultdict(set)
trCuiR, trCuiPair = set(), set()
for h, r, t in trT:
    trPair[frozenset((h, t))].add(r)
    ch, ct = cui(h), cui(t)
    trCuiR.add((ch, r, ct)); trCuiR.add((ct, r, ch))
    trCuiPair.add(frozenset((ch, ct)))
deg = Counter(tr.h) + Counter(tr.t)


def tag(h, r, t):
    if (t, r, h) in trT:
        return "reverse"
    if trPair.get(frozenset((h, t)), set()) - {r}:
        return "same_pair"
    if (cui(h), r, cui(t)) in trCuiR or frozenset((cui(h), cui(t))) in trCuiPair:
        return "alias"
    if h not in deg or t not in deg:
        return "unseen"
    return "clean"


for name, df in (("valid", va), ("test", te)):
    df["tag"] = [tag(*x) for x in df[["h", "r", "t"]].itertuples(index=False)]
    df["direction"] = np.where(df.r.isin(SYM), "symmetric", "directed")
    df.to_csv(OUT / f"{name}_tags.tsv", sep="\t", index=False)
    print(f"== Nhãn trên {name} ({len(df)} cạnh)")
    tab = df.groupby(["tag", "direction"]).size().unstack(fill_value=0)
    tab["total"] = tab.sum(1)
    tab["%"] = (tab.total / len(df) * 100).round(1)
    print(tab.loc[["reverse", "same_pair", "alias", "unseen", "clean"]].to_string(), "\n")

print("== clean có hướng trên test, theo quan hệ")
cd = te[(te.tag == "clean") & (te.direction == "directed")]
print(cd.r.value_counts().to_string(), "\n")

# ---------------- baseline, xếp hạng full filtered ----------------
ents = sorted(set(al.h) | set(al.t)); eid = {e: i for i, e in enumerate(ents)}
N = len(ents)
etype = np.array([st(e) for e in ents])
dvec = np.array([deg.get(e, 0) for e in ents], float)
relt, relh = defaultdict(Counter), defaultdict(Counter)       # phổ biến theo quan hệ
typt, typh = defaultdict(Counter), defaultdict(Counter)       # loại node theo quan hệ
for h, r, t in trT:
    relt[r][eid[t]] += 1; relh[r][eid[h]] += 1
    typt[r][st(t)] += 1; typh[r][st(h)] += 1
known_t, known_h = defaultdict(set), defaultdict(set)
for h, r, t in al[["h", "r", "t"]].itertuples(index=False):
    known_t[(h, r)].add(eid[t]); known_h[(r, t)].add(eid[h])
rev_t, rev_h = defaultdict(list), defaultdict(list)
for h, r, t in trT:
    rev_t[(r, t)].append(eid[h])   # câu (t, r, ?) được chép đáp án h
    rev_h[(h, r)].append(eid[t])   # câu (?, r, h) được chép đáp án t


def type_vec(cnt):
    tot = sum(cnt.values())
    return np.array([cnt.get(x, 0) / tot for x in etype])


tv_t = {r: type_vec(c) for r, c in typt.items()}
tv_h = {r: type_vec(c) for r, c in typh.items()}
noise = np.random.default_rng(0).random(N) * 1e-9


def rank(score, ans, filt):
    better = score > score[ans]
    better[list(filt - {ans})] = False
    return 1 + int(better.sum())


rows = []
for h, r, t, tg, dr in te[["h", "r", "t", "tag", "direction"]].itertuples(index=False):
    for side in ("tail", "head"):
        if side == "tail":
            ans, filt, pop, tv, rc = eid[t], known_t[(h, r)], relt[r], tv_t[r], rev_t.get((r, h), [])
        else:
            ans, filt, pop, tv, rc = eid[h], known_h[(r, t)], relh[r], tv_h[r], rev_h.get((t, r), [])
        rp = np.zeros(N)
        rp[np.fromiter(pop.keys(), int)] = np.fromiter(pop.values(), float)
        s_deg = dvec + noise
        s_type = tv + 1e-6 * dvec / (dvec.max() + 1) + noise          # đúng loại, hoà thì theo bậc
        s_rel = rp + tv * 1e-3 + noise                                  # phổ biến theo quan hệ, hoà thì theo loại
        s_rev = s_rel.copy()
        if rc:
            s_rev[rc] += 1e9
        rows.append((tg, dr, r, rank(s_deg, ans, filt), rank(s_type, ans, filt),
                     rank(s_rel, ans, filt), rank(s_rev, ans, filt)))
R = pd.DataFrame(rows, columns=["tag", "direction", "r", "degree", "type", "relpop", "rev_relpop"])
B = ["degree", "type", "relpop", "rev_relpop"]
R.to_csv(OUT / "test_baseline_ranks.tsv", sep="\t", index=False)


def summ(df):
    out = {}
    for b in B:
        rk = df[b].to_numpy()
        out[b] = f"{np.mean(1 / rk):.3f} / {np.mean(rk <= 10):.3f}"
    return pd.Series(out)


print("== Baseline (MRR / H@10), xếp hạng full filtered, test")
groups = [("toàn bộ", R)] + [(g, R[R.tag == g]) for g in ["reverse", "same_pair", "alias", "unseen"]] + \
         [("clean hai chiều", R[(R.tag == "clean") & (R.direction == "symmetric")]),
          ("clean có hướng", R[(R.tag == "clean") & (R.direction == "directed")])]
print(pd.DataFrame({g: summ(df) for g, df in groups}).T.to_string(), "\n")

print("== Baseline tốt nhất trên clean có hướng, theo quan hệ: MRR micro vs macro")
c = R[(R.tag == "clean") & (R.direction == "directed")]
per = c.groupby("r")[B].agg(lambda x: np.mean(1 / x))
per["n_queries"] = c.groupby("r").size()
print(per.round(3).sort_values("n_queries", ascending=False).to_string())
small = {"COMPLICATES", "MANIFESTATION_OF"}
for b in B:
    print(f"  {b:10s} micro {np.mean(1 / c[b]):.3f}  macro(13) {per[b].mean():.3f}  "
          f"macro(11, bỏ 2 quan hệ hiếm) {per.loc[~per.index.isin(small), b].mean():.3f}")
