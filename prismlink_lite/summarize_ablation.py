"""Summarise PrismLink-Lite's full-test component ablation.

Reads the per-run records `prismlink_lite/train.py` appends to
`prismlink_lite/results/results_<dataset>.jsonl`, keeps the `_abl_*` tags, and writes
`ablation_lite.json` + `ablation_lite.md`.

Delta convention: a variant's delta is computed against the FULL configuration at the SAME
seed, then averaged. Reporting the mean of per-seed deltas (rather than the difference of
means) is what keeps the sign trustworthy when only three seeds are available.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"

# tag -> (display name, short description); order controls the table order.
VARIANTS = [
    ("nopair", "bỏ toàn bộ 5 kênh cấu trúc", "--use_struct_pairwise 0"),
    ("norotate", "bỏ nhánh RotatE", "--use_rotate 0"),
    ("noeid", "bỏ embedding định danh E_id", "--use_e_id 0"),
    ("nocal", "bỏ hiệu chỉnh OOF cho kênh", "--pair_calib 0"),
    ("nognn", "bỏ R-GCN (L=0)", "--rgcn_layers 0"),
    ("nooof", "bỏ bảng OOF góc nhìn B", "--use_oof_stage1 0"),
    ("no1a", "bỏ Stage-1A InfoNCE", "--stage1a_steps 0"),
    ("nocold", "bỏ mất mát khởi đầu lạnh", "--lambda_cold_q/a 0"),
    ("notext", "bỏ 2 kênh sao chép văn bản", "--channels 2,5,8"),
    ("noptype", "bỏ cổng P_type", "--use_ptype 0"),
    ("fixblend", "trộn cố định 1,0 (không chọn trên valid)", "--fixed_blend 1.0"),
]

CHANNEL_VARIANTS = [
    ("ch_no2", "bỏ kênh ppr_sym_ge2"),
    ("ch_no5", "bỏ kênh aa_2hop"),
    ("ch_no8", "bỏ kênh rel_3hop_collab"),
    ("ch_no9", "bỏ kênh sim_q"),
    ("ch_no10", "bỏ kênh sim_a"),
]

FULL_TAGS = ("_lite", "_cs")  # identical configurations; _cs additionally saved a checkpoint


def _slice_metrics(rec: dict, slice_name: str) -> dict | None:
    for s in rec.get("test") or []:
        if s.get("slice") == slice_name:
            return s
    return None


def collect(dataset: str, encoder: str = "pubmedbert") -> dict:
    """{variant_tag: {seed: {mrr, h1, h3, h10, mr, c2}}} for one dataset."""
    path = RESULTS / f"results_{dataset}.jsonl"
    out: dict[str, dict[int, dict]] = {}
    if not path.exists():
        return out
    for line in path.open():
        rec = json.loads(line)
        if rec.get("encoder") != encoder:
            continue
        tag = rec.get("tag") or ""
        if tag in FULL_TAGS:
            key = "full"
        elif tag.startswith("_abl_"):
            key = tag[len("_abl_") :]
        else:
            continue
        c4 = _slice_metrics(rec, "c4_overall")
        if c4 is None:
            continue
        c2 = _slice_metrics(rec, "c2_one_seen")
        row = {
            "mrr": c4["MRR"],
            "h1": c4["H@1"],
            "h3": c4.get("H@3"),
            "h10": c4["H@10"],
            "mr": c4["MR"],
            "c2": (c2 or {}).get("MRR"),
        }
        # _lite and _cs are the same config; keep whichever we see first for a given seed.
        out.setdefault(key, {}).setdefault(int(rec["seed"]), row)
    return out


def summarise(data: dict) -> dict:
    """Add per-variant aggregates and paired deltas against `full`."""
    full = data.get("full", {})
    res = {}
    for key, per_seed in data.items():
        seeds = sorted(per_seed)
        mrrs = np.array([per_seed[s]["mrr"] for s in seeds], dtype=float)
        paired = [s for s in seeds if s in full]
        deltas = np.array([per_seed[s]["mrr"] - full[s]["mrr"] for s in paired], dtype=float)
        res[key] = {
            "seeds": seeds,
            "n_seeds": len(seeds),
            "mrr_mean": float(mrrs.mean()),
            "mrr_std": float(mrrs.std(ddof=1)) if len(mrrs) > 1 else None,
            "mrr_s42": per_seed.get(42, {}).get("mrr"),
            "h1_mean": float(np.mean([per_seed[s]["h1"] for s in seeds])),
            "h10_mean": float(np.mean([per_seed[s]["h10"] for s in seeds])),
            "mr_mean": float(np.mean([per_seed[s]["mr"] for s in seeds])),
            "c2_mean": (
                float(np.mean([per_seed[s]["c2"] for s in seeds]))
                if all(per_seed[s]["c2"] is not None for s in seeds)
                else None
            ),
            "delta_mean": float(deltas.mean()) if len(deltas) else None,
            "delta_s42": (per_seed[42]["mrr"] - full[42]["mrr"]) if (42 in per_seed and 42 in full) else None,
            "delta_min": float(deltas.min()) if len(deltas) else None,
            "delta_max": float(deltas.max()) if len(deltas) else None,
            "paired_seeds": paired,
        }
    return res


def _vi(x, nd=4):
    # KEGG50k has no cold-start slice at all, so its c2 MRR comes back as NaN, not as a number.
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"{x:.{nd}f}".replace(".", ",")


def _signed(x, nd=4):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    s = f"{abs(x):.{nd}f}".replace(".", ",")
    return ("+" if x >= 0 else "−") + s


def render_md(summaries: dict) -> str:
    lines = ["# Ablation theo thành phần — PrismLink-Lite (PubMedBERT)", ""]
    lines.append(
        "Δ là trung bình của hiệu **theo từng hạt giống** so với cấu hình đầy đủ cùng hạt giống. "
        "Dấu âm = bỏ thành phần đó làm mô hình **kém đi** (tức thành phần có ích)."
    )
    lines.append("")
    for ds, label in (("kegg50k", "KEGG50k"), ("hetionet_aligned", "Hetionet")):
        s = summaries.get(ds) or {}
        if not s:
            continue
        full = s.get("full")
        lines.append(f"## {label}")
        lines.append("")
        if full:
            lines.append(
                f"Cấu hình đầy đủ: MRR {_vi(full['mrr_mean'])}"
                + (f" ± {_vi(full['mrr_std'])}" if full["mrr_std"] else "")
                + f" ({full['n_seeds']} hạt giống)"
            )
            lines.append("")
        lines.append("| Biến thể | Cờ | #seed | MRR c4 | Δ trung bình | Δ (s42) | H@1 | H@10 | MR | c2 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for tag, name, flag in VARIANTS:
            r = s.get(tag)
            if not r:
                continue
            lines.append(
                f"| {name} | `{flag}` | {r['n_seeds']} | {_vi(r['mrr_mean'])} | "
                f"{_signed(r['delta_mean'])} | {_signed(r['delta_s42'])} | "
                f"{_vi(r['h1_mean'])} | {_vi(r['h10_mean'])} | {r['mr_mean']:.0f} | {_vi(r['c2_mean'])} |"
            )
        lines.append("")
        chan = [(t, n) for t, n in CHANNEL_VARIANTS if t in s]
        if chan:
            lines.append(f"### {label} — bỏ từng kênh một (phụ lục)")
            lines.append("")
            lines.append("| Kênh bị bỏ | #seed | MRR c4 | Δ (s42) |")
            lines.append("|---|---:|---:|---:|")
            for tag, name in chan:
                r = s[tag]
                lines.append(f"| {name} | {r['n_seeds']} | {_vi(r['mrr_mean'])} | {_signed(r['delta_s42'])} |")
            lines.append("")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="pubmedbert")
    ap.add_argument("--datasets", default="kegg50k,hetionet_aligned")
    args = ap.parse_args()

    summaries = {}
    for ds in args.datasets.split(","):
        summaries[ds] = summarise(collect(ds, args.encoder))

    (RESULTS / "ablation_lite.json").write_text(json.dumps(summaries, indent=2, ensure_ascii=False))
    md = render_md(summaries)
    (RESULTS / "ablation_lite.md").write_text(md)
    print(md)
    for ds, s in summaries.items():
        have = [t for t, _, _ in VARIANTS if t in s]
        missing = [t for t, _, _ in VARIANTS if t not in s]
        print(f"[{ds}] variants present={len(have)} missing={missing}")


if __name__ == "__main__":
    main()
