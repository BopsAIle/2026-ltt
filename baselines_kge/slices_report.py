"""Per-slice report (c1..c4, c2 split by direction) for E1 models + FL++/KLaR/Pop references."""
import glob, json, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, '.')
from fuselinker_plus.data import load_kg

def sel_runs(data, budget_prefix):
    rs = [json.loads(l) for f in glob.glob('baselines_kge/out/results*.jsonl') for l in open(f)]
    rs = [r for r in rs if r['data'] == data and r['tag'] != 'smoke' and r['tag'].startswith(budget_prefix)
          and (budget_prefix or not r['tag'].startswith('_b1200'))]
    by = defaultdict(list)
    for r in rs: by[r['model']].append(r)
    out = {}
    for m, L in by.items():
        g = [r for r in L if r['seed'] == 42]
        if not g: continue
        s = max(g, key=lambda r: r['best_valid_mrr'])
        seeds = [s] + [r for r in L if r['seed'] in (43, 44) and r['tag'] == s['tag']]
        out[m] = (s['tag'], [r['seed'] for r in seeds])
    return out

def cats(kg, T):
    seen = kg.train_degree > 0
    h, t = T[:, 0], T[:, 2]
    # query order: side0 = predict head (query node t), side1 = predict tail (query node h)
    qn = np.concatenate([t, h]); an = np.concatenate([h, t])
    c = np.empty(len(qn), dtype=object)
    c[seen[qn] & seen[an]] = 'c1'
    c[~seen[qn] & seen[an]] = 'c2q'   # query node new
    c[seen[qn] & ~seen[an]] = 'c2a'   # answer node new
    c[~seen[qn] & ~seen[an]] = 'c3'
    return c

def row(rr, c):
    o = {}
    for k, m in [('c1', c == 'c1'), ('c2', (c == 'c2q') | (c == 'c2a')), ('c2q', c == 'c2q'), ('c2a', c == 'c2a'), ('c3', c == 'c3'), ('c4', np.ones(len(c), bool))]:
        o[k] = (float(rr[m].mean()) if m.any() else None, int(m.sum()))
    return o

def report(data, budget_prefix='', ref=None, test_subset=0):
    kg = load_kg(data); T = kg.test_data
    if test_subset: T = T[np.random.RandomState(42).choice(len(T), test_subset, replace=False)]
    c = cats(kg, T)
    rows = {}
    for m, (tag, seeds) in sel_runs(data, budget_prefix).items():
        rr = np.mean([1 / np.load(f'baselines_kge/out/ranks/{data}__{m}__s{s}{tag}.npz')['ranks'] for s in seeds], 0)
        assert len(rr) == len(c), (data, m, len(rr), len(c))
        rows[f'{m} ({len(seeds)})'] = row(rr, c)
    for name, rr in (ref or {}).items(): rows[name] = row(rr, c)
    n = row(np.ones(len(c)), c)
    print(f"\n=== {data} {budget_prefix} ===   n truy vấn: " + ", ".join(f"{k}={v[1]}" for k, v in n.items()))
    print(f"{'mô hình':22s} {'c1':>7s} {'c2':>7s} {'c2:q mới':>9s} {'c2:đáp án mới':>14s} {'c3':>7s} {'c4':>7s}")
    f = lambda x: '   -   ' if x[0] is None else f'{x[0]:7.3f}'
    for name, o in sorted(rows.items(), key=lambda kv: -kv[1]['c4'][0]):
        print(f"{name:22s} {f(o['c1'])} {f(o['c2'])} {f(o['c2q']):>9s} {f(o['c2a']):>14s} {f(o['c3'])} {f(o['c4'])}")

def mean_inv(paths, test=None, key='ranks'):
    zs = [np.load(p) for p in paths]
    if test is not None:
        for z in zs:
            tk = 'triples' if 'triples' in z.files else 'test'
            assert np.array_equal(z[tk], test), 'triple order mismatch'
    return np.mean([1 / z[key] for z in zs], 0)

if __name__ == '__main__':
    which = sys.argv[1].split(',') if len(sys.argv) > 1 else ['kegg50k', 'primekg', 'suppkg_v1', 'hetionet_aligned']
    if 'kegg50k' in which:
        cb = 'case-study/caseB/ranks/kegg50k__'
        report('kegg50k', ref={'FuseLinker++ (3)': mean_inv([f'{cb}flpp_s{s}.npz' for s in (42, 43, 44)]),
                               'KLaR (3)': mean_inv([f'{cb}klar_s{s}.npz' for s in (42, 43, 44)]),
                               'Pop': mean_inv([f'{cb}pop.npz'])})
    if 'suppkg_v1' in which:
        T = load_kg('suppkg_v1').test_data; o = 'case-study/suppkg/out/ranks_'
        report('suppkg_v1', ref={'FuseLinker++ (3)': mean_inv([f'{o}flplus_seed{s}.npz' for s in (42, 43, 44)], T),
                                 'KLaR (3)': mean_inv([f'{o}klar_seed{s}.npz' for s in (42, 43, 44)], T),
                                 'Pop': mean_inv([f'{o}pop.npz'], T)})
    if 'hetionet_aligned' in which:
        T = load_kg('hetionet_aligned').test_data; cb = 'case-study/caseB/ranks/hetionet_aligned__'
        report('hetionet_aligned', ref={'FuseLinker++ (3)': mean_inv([f'{cb}flpp_s{s}.npz' for s in (42, 43, 44)], T),
                                        'KLaR (3)': mean_inv([f'{cb}klar_s{s}.npz' for s in (42, 43, 44)], T),
                                        'Pop': mean_inv([f'{cb}pop.npz'], T)})
    if 'primekg' in which:
        kg = load_kg('primekg'); sub = np.random.RandomState(42).choice(len(kg.test_data), 50000, replace=False)
        pos = {int(t): i for i, t in enumerate(sub)}; E = len(sub)
        def align(path, key):
            z = np.load(path); out = np.full(2 * E, np.nan)
            for t, s, r in zip(z['tidx'], z['side'], z[key]):
                if int(t) in pos: out[int(s) * E + pos[int(t)]] = r
            assert not np.isnan(out).any(); return 1 / out
        popk = [k for k in np.load('case-study/primekg/ranks/pop.npz').files if k not in ('tidx', 'side')][0]
        ref = {'FuseLinker++ (1)': align('case-study/primekg/ranks/flpp_pubmedbert.npz', 'full'),
               'KLaR (1)': align('case-study/primekg/ranks/klar_pubmedbert.npz', 'full'),
               'Pop': align('case-study/primekg/ranks/pop.npz', popk)}
        report('primekg', '_b1200', ref=ref, test_subset=50000)
        report('primekg', '', ref=ref, test_subset=50000)
