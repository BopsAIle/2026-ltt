"""Summarize PrismLink-Lite runs into a Table-1-style markdown file (mean ± sample std over seeds)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent / "results"
DATASETS = ["kegg50k", "hetionet_aligned", "suppkg_v1", "primekg"]
ENCODERS = ["pubmedbert", "bert", "flant5"]
# _liteE_b1200 = PrimeKG PubMedBERT seed-42 run made with the identical final config before run_lite.sh existed
TAGS = {"_lite", "_lite_b1200", "_liteE_b1200"}
COLS = [("c4_overall", "MRR"), ("c4_overall", "H@1"), ("c4_overall", "H@3"), ("c4_overall", "H@10"),
        ("c4_overall", "MR"), ("c1_train_seen", "MRR"), ("c2_one_seen", "MRR"), ("c3_both_unseen", "MRR")]


def load(ds: str) -> dict:
    runs = {}
    p = RES / f"results_{ds}.jsonl"
    if not p.exists():
        return runs
    for line in p.read_text().splitlines():
        r = json.loads(line)
        if r.get("tag") not in TAGS:
            continue
        sl = {t["slice"]: t for t in r["test"]}
        runs[(r["encoder"], r["seed"])] = sl  # later rows overwrite earlier duplicates
    return runs


def fmt(vals: list[float], key: str) -> str:
    v = [x for x in vals if x is not None and not math.isnan(x)]
    if not v:
        return "–"
    nd = 0 if key == "MR" else 4
    m = float(np.mean(v))
    if len(v) > 1 and key == "MRR":
        return f"{m:.{nd}f} ± {float(np.std(v, ddof=1)):.{nd}f}"
    return f"{m:.{nd}f}"


def main():
    lines = ["| Bộ dữ liệu | Bộ mã hóa | #seed | MRR c4 | H@1 | H@3 | H@10 | MR | c1 | c2 | c3 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for ds in DATASETS:
        runs = load(ds)
        for enc in ENCODERS:
            sel = [v for (e, _s), v in sorted(runs.items()) if e == enc]
            if not sel:
                continue
            cells = []
            for i, (sl, key) in enumerate(COLS):
                vals = [r.get(sl, {}).get(key) for r in sel]
                cells.append(fmt(vals, key) if i < 5 else fmt(vals, "x"))
            lines.append(f"| {ds} | {enc} | {len(sel)} | " + " | ".join(cells) + " |")
    out = RES / "summary_lite.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
