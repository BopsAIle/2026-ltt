"""D5 — error analysis: where PrismLink-Lite fails, and whether the failures are systematic.

Uses the cached slot-constrained test ranks (confirm.py) plus entity names. Reports
  * the distribution of ranks (how bad are the bad cases),
  * the worst cases with the best rival's rank beside them, so "hard for everyone" is
    separated from "hard for Lite only",
  * whether failures concentrate on cold / rare / hub entities,
  * the cases where the best rival wins by the largest margin.

usage: deep_errors.py REL [REL ...]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

SEEDS = (42, 43, 44)
kv = C.KGView("kegg50k")
NAMES = json.load(open(f"{kv.data_dir}/fp_names_rich.json"))
I2E = [str(kv.kg.kg.index2entity[i]) for i in range(kv.N)]


def nm(i, w=42):
    e = I2E[i]
    return f"{NAMES.get(e, {}).get('name', e)[:w]} [{e}]"


for rname in sys.argv[1:]:
    tri = kv.subset("test", [rname])
    E = len(tri)
    key = f"kegg50k__test__{rname}"
    lite = np.mean([np.load(f"{C.RANKS}/{key}__lite_s{s}.npz")["ranks"] for s in SEEDS], 0)
    base = {b: np.load(f"{C.RANKS}/{key}__{b}.npz")["ranks"] for b in C.BASELINES}

    print("\n" + "#" * 100)
    print(f"# {rname}  — error analysis ({E} test edges, slot-constrained protocol)")
    print("#" * 100)
    for side, lab, qcol, acol in ((1, "head -> tail", 0, 2), (0, "tail -> head", 2, 0)):
        sl = slice(side * E, (side + 1) * E)
        L = lite[sl]
        bb = max(C.BASELINES, key=lambda b: (1 / base[b][sl]).mean())
        B = base[bb][sl]
        q, a = tri[:, qcol], tri[:, acol]

        print(f"\n== {lab}   (best rival = {bb})")
        buckets = [(1, 1), (2, 3), (4, 10), (11, 50), (51, 200), (201, 10 ** 9)]
        print("   phân bố hạng:   " + "  ".join(
            f"{lo}-{'∞' if hi > 10**8 else hi}: {np.mean((L >= lo) & (L <= hi)) * 100:.1f}%"
            for lo, hi in buckets))
        print("   cùng chỉ số cho đối thủ: " + "  ".join(
            f"{lo}-{'∞' if hi > 10**8 else hi}: {np.mean((B >= lo) & (B <= hi)) * 100:.1f}%"
            for lo, hi in buckets))

        bad = L > 50
        print(f"\n   {int(bad.sum())}/{E} truy vấn Lite xếp hạng > 50 ({bad.mean()*100:.1f}%). "
              f"Trong số đó, đối thủ mạnh nhất cũng > 50 ở {int((bad & (B > 50)).sum())} ca "
              f"({(B[bad] > 50).mean()*100:.0f}%) → phần lớn là ca khó với mọi phương pháp.")
        if bad.sum():
            print(f"   bậc của thực thể truy vấn trong các ca hỏng: "
                  f"trung vị {np.median(kv.deg[q[bad]]):.0f} (toàn bộ: {np.median(kv.deg[q]):.0f}); "
                  f"bậc đáp án: trung vị {np.median(kv.deg[a[bad]]):.0f} "
                  f"(toàn bộ: {np.median(kv.deg[a]):.0f})")

        print("\n   ca Lite hỏng nặng nhất mà đối thủ làm được:")
        gap = (1 / B) - (1 / L)
        idx = np.argsort(-gap)[:6]
        for i in idx:
            if gap[i] <= 0:
                break
            print(f"     {nm(q[i])} -> {nm(a[i])}")
            print(f"        Lite {L[i]:.0f} | {bb} {B[i]:.0f} | bậc truy vấn {kv.deg[q[i]]}, "
                  f"bậc đáp án {kv.deg[a[i]]}")
