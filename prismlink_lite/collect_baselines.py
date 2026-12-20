"""Build the single number source the PrismLink-Lite paper is written from.

Every row is recomputed from a result file on disk, so no figure in the paper is transcribed
from prose:
  * 10 tuned KGE/GNN  <- baselines_kge/out/results_*.jsonl  (config picked on seed-42 valid MRR,
                         then averaged over the seeds that share it -- identical rule to
                         baselines_kge/summarize_e1.py)
  * FuseLinker-MoE    <- fuselinker_moe/results/results_*.jsonl   (tags _v4, _v4_b1200)
  * PrismLink         <- fuselinker_v2/results/results_*.jsonl    (best published tag per dataset)
  * PrismLink-Lite    <- prismlink_lite/results/results_*.jsonl   (tag _lite / _lite_b1200)
  * Pop, KLaR, FuseLinker++ v1: the only transcribed rows. Source is
    fuselinker_v2/TONG_HOP_FL_V2.md section 3; marked `transcribed: true` in the JSON.

Writes results/baselines_reference.{json,md}.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "prismlink_lite" / "results"

DATASETS = ("kegg50k", "hetionet_aligned", "suppkg_v1", "primekg")
DS_LABEL = {"kegg50k": "KEGG50k", "hetionet_aligned": "Hetionet", "suppkg_v1": "SuppKG", "primekg": "PrimeKG"}
ENCODERS = ("pubmedbert", "bert", "flant5")

# Rows that exist only as published figures. Values are (c4 MRR, c2 MRR | None).
TRANSCRIBED = {
    "kegg50k": {"Pop": (0.0710, None), "KLaR": (0.3187, None), "FuseLinker++ v1": (0.4910, None)},
    "hetionet_aligned": {"Pop": (0.0370, 0.0770), "KLaR": (0.0490, 0.0409), "FuseLinker++ v1": (0.0560, 0.0950)},
    "suppkg_v1": {"Pop": (0.0610, 0.0460), "KLaR": (0.0502, 0.0243), "FuseLinker++ v1": (0.0630, 0.0620)},
    "primekg": {"Pop": (0.2120, 0.0360), "KLaR": (0.1273, 0.0105), "FuseLinker++ v1": (0.1960, 0.1410)},
}
TRANSCRIBED_SOURCE = "fuselinker_v2/TONG_HOP_FL_V2.md, muc 3"

# Which tag carries each model's headline run, per dataset.
# PrismLink-Lite's PrimeKG PubMedBERT headline run is tagged _liteE_b1200 (the E config); bert and
# flant5 are plain _lite_b1200, so PrimeKG needs a per-encoder tag map.
OURS = {
    "PrismLink-Lite": (
        ROOT / "prismlink_lite" / "results",
        {"primekg": {"pubmedbert": "_liteE_b1200", "bert": "_lite_b1200", "flant5": "_lite_b1200"}, "*": "_lite"},
    ),
    "FuseLinker-MoE": (ROOT / "fuselinker_moe" / "results", {"primekg": "_v4_b1200", "*": "_v4"}),
}

# PrismLink's PUBLISHED headline configuration per dataset (fuselinker_v2/TONG_HOP_FL_V2.md).
# Do NOT auto-pick the best tag: the result file also holds diagnostic tags such as _chk_no_1b,
# which scores 0.6173 on KEGG50k and is not the configuration PrismLink reports.
PRISMLINK_TAGS = {
    "kegg50k": "_v2_best",
    "hetionet_aligned": "_v2_rotres",
    "suppkg_v1": "_v2_rotres",
    "primekg": "_b1200_v2",
}
# PrismLink's own Stage-1B ablation, kept as a reference row: it already reaches most of what
# PrismLink-Lite reaches, which the paper states rather than hides.
PRISMLINK_NO1B_TAG = "_abl_no_1b"


def _slices(rec: dict) -> dict:
    return {s["slice"]: s for s in rec.get("test") or []}


def _metrics(rec: dict) -> dict | None:
    sl = _slices(rec)
    c4 = sl.get("c4_overall")
    if not c4:
        return None
    def _f(d, k):
        v = (d or {}).get(k)
        return None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)
    return {
        "MRR": c4["MRR"], "H@1": c4["H@1"], "H@3": c4.get("H@3"), "H@10": c4["H@10"], "MR": c4["MR"],
        "c1": _f(sl.get("c1_train_seen"), "MRR"), "c2": _f(sl.get("c2_one_seen"), "MRR"),
        "c3": _f(sl.get("c3_both_unseen"), "MRR"),
        "c2q": _f((rec.get("directional_c2") or {}).get("c2_query_unseen"), "MRR"),
        "c2a": _f((rec.get("directional_c2") or {}).get("c2_answer_unseen"), "MRR"),
    }


def _agg(rows: list[dict]) -> dict:
    out = {"n_seeds": len(rows)}
    for k in ("MRR", "H@1", "H@3", "H@10", "MR", "c1", "c2", "c3", "c2q", "c2a"):
        vals = [r[k] for r in rows if r.get(k) is not None]
        if vals:
            out[k] = float(np.mean(vals))
    mrrs = [r["MRR"] for r in rows]
    out["MRR_std"] = float(np.std(mrrs, ddof=1)) if len(mrrs) > 1 else 0.0
    return out


def collect_ours() -> dict:
    res: dict[str, dict] = defaultdict(dict)
    for model, (rdir, tagmap) in OURS.items():
        for ds in DATASETS:
            f = rdir / f"results_{ds}.jsonl"
            if not f.exists():
                continue
            spec = tagmap.get(ds, tagmap["*"])
            by_enc = defaultdict(list)
            for line in f.open():
                rec = json.loads(line)
                enc = rec.get("encoder")
                want = spec.get(enc) if isinstance(spec, dict) else spec
                if want is None or rec.get("tag") != want:
                    continue
                m = _metrics(rec)
                if m:
                    by_enc[enc].append(m)
            for enc, rows in by_enc.items():
                res[ds].setdefault(model, {})[enc] = _agg(rows)
    return res


def collect_prismlink() -> dict:
    """PrismLink at its published configuration per dataset, plus its own no-Stage-1B ablation."""
    res = {}
    for ds in DATASETS:
        f = ROOT / "fuselinker_v2" / "results" / f"results_{ds}.jsonl"
        if not f.exists():
            continue
        by_tag = defaultdict(lambda: defaultdict(list))
        for line in f.open():
            rec = json.loads(line)
            m = _metrics(rec)
            if m:
                by_tag[rec.get("tag") or ""][rec["encoder"]].append(m)
        tag = PRISMLINK_TAGS[ds]
        if tag not in by_tag:
            continue
        entry = {"tag": tag, "per_encoder": {e: _agg(rows) for e, rows in by_tag[tag].items()}}
        if PRISMLINK_NO1B_TAG in by_tag and "pubmedbert" in by_tag[PRISMLINK_NO1B_TAG]:
            entry["no_1b"] = _agg(by_tag[PRISMLINK_NO1B_TAG]["pubmedbert"])
        res[ds] = entry
    return res


def collect_kge() -> dict:
    """Tuned KGE/GNN rows, selected exactly as baselines_kge/summarize_e1.py does."""
    runs = [
        json.loads(l)
        for f in sorted((ROOT / "baselines_kge" / "out").glob("results*.jsonl"))
        for l in f.read_text().splitlines()
        if l.strip()
    ]
    runs = [r for r in runs if r.get("tag") != "smoke"]
    by = defaultdict(list)
    for r in runs:
        ds = r["data"]
        if ds == "primekg" and not r["tag"].startswith("_b1200"):
            continue  # keep Budget A only, to match Lite's 1,200-step PrimeKG runs
        by[(ds, r["model"])].append(r)

    res: dict[str, dict] = defaultdict(dict)
    for (ds, model), rs in by.items():
        grid42 = [r for r in rs if r["seed"] == 42]
        if not grid42:
            continue
        sel = max(grid42, key=lambda r: r["best_valid_mrr"])
        seeds = [sel] + [r for r in rs if r["seed"] in (43, 44) and r["tag"] == sel["tag"]]
        mets = [m for m in (_metrics(r) for r in seeds) if m]
        if not mets:
            continue
        row = _agg(mets)
        row["config"] = sel["tag"].lstrip("_")
        row["train_time_s"] = float(np.mean([r["train_time_s"] for r in seeds]))
        res[ds][model] = row
    return {ds: dict(sorted(v.items(), key=lambda kv: -kv[1]["MRR"])) for ds, v in res.items()}


def _vi(x, nd=4):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"{x:.{nd}f}".replace(".", ",")


def render(rep: dict) -> str:
    L = ["# Số liệu đối chứng cho paper PrismLink-Lite", "",
         "Sinh tự động bởi `prismlink_lite/collect_baselines.py`. Mọi hàng đều tính lại từ tệp "
         "kết quả, trừ ba hàng Pop / KLaR / FuseLinker++ v1 được chép lại từ "
         f"`{TRANSCRIBED_SOURCE}` (đánh dấu `transcribed` trong bản JSON).", ""]

    L += ["## Bảng chính — MRR c4 theo bộ mã hóa", "",
          "| Mô hình | Bộ mã hóa | " + " | ".join(DS_LABEL[d] for d in DATASETS) + " |",
          "|---|---|" + "---:|" * len(DATASETS)]
    for model in ("PrismLink-Lite", "FuseLinker-MoE"):
        for enc in ENCODERS:
            cells = []
            for ds in DATASETS:
                a = ((rep["ours"].get(ds) or {}).get(model) or {}).get(enc)
                cells.append(f"{_vi(a['MRR'])} (n={a['n_seeds']})" if a else "–")
            L.append(f"| {model} | {enc} | " + " | ".join(cells) + " |")
    for enc in ENCODERS:
        cells = []
        for ds in DATASETS:
            a = ((rep["prismlink"].get(ds) or {}).get("per_encoder") or {}).get(enc)
            cells.append(f"{_vi(a['MRR'])} (n={a['n_seeds']})" if a else "–")
        L.append(f"| PrismLink | {enc} | " + " | ".join(cells) + " |")
    L.append("")

    for ds in DATASETS:
        L += [f"## {DS_LABEL[ds]} — bảng xếp hạng đầy đủ (PubMedBERT)", "",
              "| Mô hình | cấu hình | #seed | MRR c4 | H@1 | H@10 | MR | c2 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
        rows = []
        for model in ("PrismLink-Lite", "FuseLinker-MoE"):
            a = ((rep["ours"].get(ds) or {}).get(model) or {}).get("pubmedbert")
            if a:
                rows.append((a["MRR"], model, "–", a))
        p = rep["prismlink"].get(ds)
        if p and "pubmedbert" in p["per_encoder"]:
            a = p["per_encoder"]["pubmedbert"]
            rows.append((a["MRR"], "PrismLink", p["tag"].lstrip("_"), a))
        if p and p.get("no_1b"):
            rows.append((p["no_1b"]["MRR"], "PrismLink − Stage-1B", PRISMLINK_NO1B_TAG.lstrip("_"), p["no_1b"]))
        for model, a in (rep["kge"].get(ds) or {}).items():
            rows.append((a["MRR"], model, a.get("config", "–"), a))
        for model, (mrr, c2) in TRANSCRIBED[ds].items():
            rows.append((mrr, model, "(chép lại)", {"n_seeds": "–", "MRR": mrr, "c2": c2}))
        for _, model, cfg, a in sorted(rows, key=lambda r: -r[0]):
            L.append(
                f"| {model} | `{cfg}` | {a['n_seeds']} | {_vi(a['MRR'])} | {_vi(a.get('H@1'))} | "
                f"{_vi(a.get('H@10'))} | " + (f"{a['MR']:.1f}" if a.get("MR") else "–") + f" | {_vi(a.get('c2'))} |"
            )
        L.append("")

    L += ["## Lát khởi đầu lạnh của ba mô hình (PubMedBERT)", "",
          "| Bộ dữ liệu | Mô hình | c1 | c2 | c2:q mới | c2:đáp án mới | c3 |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for ds in DATASETS:
        for model in ("PrismLink-Lite", "FuseLinker-MoE"):
            a = ((rep["ours"].get(ds) or {}).get(model) or {}).get("pubmedbert")
            if a:
                L.append(f"| {DS_LABEL[ds]} | {model} | {_vi(a.get('c1'))} | {_vi(a.get('c2'))} | "
                         f"{_vi(a.get('c2q'))} | {_vi(a.get('c2a'))} | {_vi(a.get('c3'))} |")
        p = rep["prismlink"].get(ds)
        if p and "pubmedbert" in p["per_encoder"]:
            a = p["per_encoder"]["pubmedbert"]
            L.append(f"| {DS_LABEL[ds]} | PrismLink | {_vi(a.get('c1'))} | {_vi(a.get('c2'))} | "
                     f"{_vi(a.get('c2q'))} | {_vi(a.get('c2a'))} | {_vi(a.get('c3'))} |")
    L.append("")
    return "\n".join(L) + "\n"


def main():
    rep = {
        "ours": collect_ours(),
        "prismlink": collect_prismlink(),
        "kge": collect_kge(),
        "transcribed": {"source": TRANSCRIBED_SOURCE, "rows": TRANSCRIBED},
    }
    (RESULTS / "baselines_reference.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    md = render(rep)
    (RESULTS / "baselines_reference.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
