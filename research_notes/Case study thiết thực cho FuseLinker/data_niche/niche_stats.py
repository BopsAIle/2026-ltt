"""Shared statistics: per-slice comparison of FL++ (mean RR over seeds) vs the best baseline in that slice."""
import numpy as np
from collections import defaultdict

RNG = np.random.default_rng(0)


def boot_ci(delta, groups, B=2000):
    g = defaultdict(list)
    for i, x in enumerate(groups): g[x].append(i)
    G = [np.array(v) for v in g.values()]
    if len(G) < 2: return (np.nan, np.nan)
    sums = np.array([delta[v].sum() for v in G]); cnts = np.array([len(v) for v in G])
    bs = []
    for _ in range(B):
        k = RNG.integers(0, len(G), len(G)); bs.append(sums[k].sum() / cnts[k].sum())
    return tuple(np.percentile(bs, [2.5, 97.5]))


def compare(mask, fl_ranks, base_ranks, groups, min_n=30):
    """fl_ranks: [S, Q] ranks per seed; base_ranks: {name: [Q]}. Returns dict or None."""
    n = int(mask.sum())
    if n < min_n: return None
    flr = 1 / fl_ranks[:, mask]; fl = flr.mean(0)
    bm = {k: (1 / v[mask]).mean() for k, v in base_ranks.items()}
    best = max(bm, key=bm.get); b = 1 / base_ranks[best][mask]
    d = fl - b; lo, hi = boot_ci(d, np.asarray(groups)[mask])
    flrank = np.median(fl_ranks[:, mask], 0)   # per-query median rank over seeds
    return dict(n=n, n_q=len(set(np.asarray(groups)[mask])), FL=fl.mean(), FL_seed_min=flr.mean(1).min(),
                best=best, BEST=bm[best], delta=d.mean(), lo=lo, hi=hi,
                worst_seed_delta=(flr.mean(1) - b.mean()).min(), W=int((fl > b).sum()), L=int((fl < b).sum()),
                FL_H10=np.mean(flrank <= 10), B_H10=np.mean(base_ranks[best][mask] <= 10),
                FL_H50=np.mean(flrank <= 50), B_H50=np.mean(base_ranks[best][mask] <= 50),
                FL_med=np.median(flrank), B_med=np.median(base_ranks[best][mask]),
                **{f"m_{k}": v for k, v in bm.items()})


def fmt(name, r):
    if r is None: return None
    sig = "WIN" if r["lo"] > 0 else ("LOSS" if r["hi"] < 0 else "n.s.")
    return (f"{name:55s} n={r['n']:6d} FL {r['FL']:.3f} (min seed {r['FL_seed_min']:.3f}) | best {r['best']:10s} {r['BEST']:.3f} | "
            f"d {r['delta']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] {sig} worst {r['worst_seed_delta']:+.3f} W/L {r['W']}/{r['L']} | "
            f"H10 {r['FL_H10']:.2f}/{r['B_H10']:.2f} H50 {r['FL_H50']:.2f}/{r['B_H50']:.2f} med {r['FL_med']:.0f}/{r['B_med']:.0f}")


METRICS = {"mrr": lambda r: 1.0 / r, "h10": lambda r: (r <= 10).astype(float), "h50": lambda r: (r <= 50).astype(float),
           "h100": lambda r: (r <= 100).astype(float)}


def compare_metric(mask, fl_ranks, base_ranks, groups, metric="h50", min_n=30):
    """Same as compare() but for any metric; FL++ = mean over seeds of the per-query metric; best baseline chosen by this metric."""
    n = int(mask.sum())
    if n < min_n: return None
    f = METRICS[metric]
    fl = f(fl_ranks[:, mask]).mean(0)
    bm = {k: f(v[mask]).mean() for k, v in base_ranks.items()}
    best = max(bm, key=bm.get); b = f(base_ranks[best][mask]); d = fl - b
    lo, hi = boot_ci(d, np.asarray(groups)[mask])
    return dict(n=n, metric=metric, FL=fl.mean(), best=best, BEST=bm[best], delta=d.mean(), lo=lo, hi=hi,
                worst_seed_delta=(f(fl_ranks[:, mask]).mean(1) - b.mean()).min())
