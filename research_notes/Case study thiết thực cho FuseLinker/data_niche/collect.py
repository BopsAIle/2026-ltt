"""Collect robust FL++ wins: tc protocol, CI>0, worst seed >0; show the same slice under sl and u."""
import pandas as pd, glob, os
OUT = os.path.dirname(os.path.abspath(__file__))
rows = []
for f in sorted(glob.glob(f"{OUT}/slices_*_niche.csv")):
    d = pd.read_csv(f)
    p = d.pivot_table(index=["dataset", "slice"], columns="protocol", values=["delta", "lo", "hi", "best", "FL", "BEST", "n", "worst_seed_delta", "FL_H10", "B_H10", "FL_H50", "B_H50", "FL_med", "B_med"], aggfunc="first")
    for (ds, sl), r in p.iterrows():
        tc_win = r[("lo", "tc")] > 0 and r[("worst_seed_delta", "tc")] > 0
        tc_loss = r[("hi", "tc")] < 0
        rows.append(dict(dataset=ds, slice=sl, n=int(r[("n", "tc")]), verdict_tc="WIN" if tc_win else ("LOSS" if tc_loss else "n.s."),
                         FL_tc=r[("FL", "tc")], best_tc=r[("best", "tc")], BEST_tc=r[("BEST", "tc")],
                         d_tc=f"{r[('delta','tc')]:+.3f} [{r[('lo','tc')]:+.3f},{r[('hi','tc')]:+.3f}]",
                         worst_tc=r[("worst_seed_delta", "tc")],
                         d_sl=f"{r[('delta','sl')]:+.3f} [{r[('lo','sl')]:+.3f},{r[('hi','sl')]:+.3f}] vs {r[('best','sl')]}",
                         d_u=f"{r[('delta','u')]:+.3f} [{r[('lo','u')]:+.3f},{r[('hi','u')]:+.3f}] vs {r[('best','u')]}",
                         H10=f"{r[('FL_H10','tc')]:.2f}/{r[('B_H10','tc')]:.2f}", H50=f"{r[('FL_H50','tc')]:.2f}/{r[('B_H50','tc')]:.2f}",
                         med=f"{r[('FL_med','tc')]:.0f}/{r[('B_med','tc')]:.0f}"))
D = pd.DataFrame(rows); D.to_csv(f"{OUT}/niche_summary_all.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70); pd.set_option("display.max_rows", 500)
for v in ("WIN", "LOSS"):
    print(f"\n######## tc {v}")
    print(D[D.verdict_tc == v].sort_values(["dataset", "n"], ascending=[True, False]).to_string(index=False))
