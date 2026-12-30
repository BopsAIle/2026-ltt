"""PrismLink-Lite analyses C2-C7 for the paper (no retraining).

C2 per-relation stratification | C3 structural channel weights | C4 blend (beta) sweep on
valid AND test | C5 trainable-parameter count and runtime | C6 cold-start slices c2q/c2a/c3 |
C7 answer-degree strata.

C3/C5 read checkpoints on CPU; C4 needs the GPU; C2 reuses the per-query arrays written by
eval_auc_aurc.py; C6/C7 are parsed out of the benchmark logs -- nothing is re-run.

Usage:
  PYTHONPATH=. FuseLinker2026/.venv/bin/python prismlink_lite/analyze.py [--skip-sweep]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "prismlink_lite" / "results"
RUNS_DIR = ROOT / "prismlink_lite" / "runs"
LOGS = ROOT / "prismlink_lite" / "out" / "logs"

DATASETS = ("kegg50k", "hetionet_aligned", "suppkg_v1", "primekg")
DS_LABEL = {"kegg50k": "KEGG50k", "hetionet_aligned": "Hetionet", "suppkg_v1": "SuppKG", "primekg": "PrimeKG"}
# Lite keeps channels 2, 5, 8, 9, 10 of the engine's 11.
CHANNEL_NAMES = {
    0: "p_sym_2", 1: "p_sym_3", 2: "ppr_sym_ge2", 3: "p_rw_2", 4: "ppr_rw_ge2", 5: "aa_2hop",
    6: "any_to_qr_2hop", 7: "qr_to_any_2hop", 8: "rel_3hop_collab", 9: "sim_q", 10: "sim_a",
}
BLEND_GRID = (0.20, 0.40, 0.65, 0.90, 1.25, 1.65, 2.15, 2.75)


def _ckpt(ds: str, seed: int = 42, encoder: str = "pubmedbert") -> Path:
    for tag in ("_cs", "_a100_2l_ep4_full", "_a100_full", ""):
        p = RUNS_DIR / ds / f"{encoder}_s{seed}{tag}" / "best.pt"
        if p.exists():
            return p
    return RUNS_DIR / ds / f"{encoder}_s{seed}_cs" / "best.pt"


_TRAINABLE_NAME_CACHE: dict[tuple, frozenset] = {}


def trainable_param_names(ckpt_args: dict) -> frozenset:
    """Names of the parameters that actually receive gradients, for this flag combination.

    A checkpoint's `state_dict` also holds buffers and the two FROZEN text tables
    (`freeze_llm=1`), so summing it overstates model size by ~2*N*768. Parameter NAMES do not
    depend on the graph size, so we read them off a 50-node stand-in built with the same flags.
    """
    key = tuple(sorted((k, ckpt_args.get(k)) for k in (
        "dim", "inter_dim", "rgcn_layers", "num_bases", "input_norm", "freeze_llm",
        "use_struct_pairwise", "use_e_id", "use_rotate", "use_cplx_id", "use_appnp",
        "use_knn_hom", "use_slot", "simple_proj", "channels",
    )))
    if key in _TRAINABLE_NAME_CACHE:
        return _TRAINABLE_NAME_CACHE[key]

    from prismlink_lite.model import CompactRelationGraphV2, FuseLinkerV2
    from prismlink_lite.structural import StructuralPairwiseEngine

    n, r = 50, 3
    tr = np.array([[i % n, i % r, (i * 7 + 3) % n] for i in range(60)], dtype=np.int64)
    emb = np.random.RandomState(0).randn(n, 768).astype(np.float32)
    dev = torch.device("cpu")
    cg = CompactRelationGraphV2(n, r, tr, device=dev, rel_balance_alpha=0.5)
    se = StructuralPairwiseEngine(n, r, tr, emb, device=dev, knn_k=3)
    a = ckpt_args
    m = FuseLinkerV2(
        num_nodes=n, num_rels=r, graphtext_embeddings=emb, name_embeddings=emb,
        train_degree=np.bincount(tr[:, 0], minlength=n).astype(np.int64),
        compact_graph=cg, struct_engine=se, dim=a["dim"], inter_dim=a["inter_dim"],
        rgcn_layers=a["rgcn_layers"], num_bases=a["num_bases"], dropout=a["dropout"],
        ppr_alpha=a["ppr_alpha"], ppr_k=a["ppr_k"], input_norm=a["input_norm"],
        freeze_llm=bool(a["freeze_llm"]), use_struct_pairwise=bool(a["use_struct_pairwise"]),
        use_e_id=bool(a["use_e_id"]), use_rotate=bool(a["use_rotate"]),
        use_cplx_id=bool(a["use_cplx_id"]), use_appnp=bool(a.get("use_appnp", 1)),
        use_knn_hom=bool(a.get("use_knn_hom", 1)), use_slot=bool(a.get("use_slot", 1)),
        simple_proj=bool(a.get("simple_proj", 0)),
        channels=[int(x) for x in a["channels"].split(",")] if a.get("channels") else None,
    )
    m.set_id_unlocked(True)  # Stage 2 unlocks E_id; that is the deployed configuration
    names = frozenset(k for k, p in m.named_parameters() if p.requires_grad)
    _TRAINABLE_NAME_CACHE[key] = names
    return names


# --------------------------------------------------------------------- C3 + C5 (CPU)
def channel_weights_and_params(ds: str) -> dict | None:
    p = _ckpt(ds)
    if not p.exists():
        return None
    c = torch.load(p, map_location="cpu", weights_only=False)
    raw = c["state_dict"]["pairwise_scorer.raw_weights"]          # [2R, 11]
    scale = c["state_dict"]["pairwise_scorer.log_scale"]          # [2R, 11]
    w = torch.nn.functional.softplus(raw).mean(dim=0).numpy()     # mean over relation slots
    active = [int(x) for x in c["args"]["channels"].split(",")] if c["args"].get("channels") else list(range(11))
    total = sum(int(v.numel()) for v in c["state_dict"].values())
    tnames = trainable_param_names(c["args"])
    trainable = sum(int(v.numel()) for k, v in c["state_dict"].items() if k in tnames)
    channel_params = sum(
        int(c["state_dict"][k].numel()) for k in ("pairwise_scorer.raw_weights", "pairwise_scorer.log_scale")
    )
    return {
        "trainable_params": trainable,
        "channel_params": channel_params,
        "active_channels": active,
        "weights": {CHANNEL_NAMES[i]: float(w[i]) for i in active},
        "weights_normalised": {
            CHANNEL_NAMES[i]: float(w[i] / max(sum(w[j] for j in active), 1e-9)) for i in active
        },
        "log_scale_mean": {CHANNEL_NAMES[i]: float(scale.mean(dim=0)[i]) for i in active},
        "state_dict_params": total,
        "blend": float(c["summary"]["pairwise_blend"]),
        "train_time_s": c["summary"].get("train_time_s"),
        "total_time_s": c["summary"].get("total_time_s"),
        "steps": c["summary"].get("steps"),
    }


# --------------------------------------------------------------------- C6 + C7 (log parsing)
_RE_C4 = re.compile(r"c4_overall\s*:\s*MRR=([\d.]+)\s*\|\s*H@1=([\d.]+)\s*\|\s*H@3=([\d.]+)\s*\|\s*H@10=([\d.]+)\s*\|\s*MR=([\d.]+)")
_RE_DEG = re.compile(r"degree MRR\s*:\s*deg<=2=([\d.]+)\s*\|\s*deg3\.\.10=([\d.]+)\s*\|\s*deg>10=([\d.]+)")
_RE_COLD = re.compile(
    r"c1_train_seen\s*:\s*MRR=([\d.]+)\s*\|\s*c2_one_seen:\s*MRR=([\d.]+)\s*"
    r"\(c2:q_new=([\d.]+),\s*c2:ans_new=([\d.]+)\)\s*\|\s*c3_both_unseen:\s*MRR=([\d.]+)"
)


def parse_benchmark_logs() -> dict:
    out: dict[str, dict] = {}
    for ds in DATASETS:
        rows = []
        for f in sorted(LOGS.glob(f"{ds}_pubmedbert_s4*_lite*.log")):
            txt = f.read_text(errors="ignore")
            m4, md, mc = _RE_C4.search(txt), _RE_DEG.search(txt), _RE_COLD.search(txt)
            if not m4:
                continue
            row = {"log": f.name, "c4_mrr": float(m4.group(1)), "h1": float(m4.group(2)),
                   "h3": float(m4.group(3)), "h10": float(m4.group(4)), "mr": float(m4.group(5))}
            if md:
                row |= {"deg_le2": float(md.group(1)), "deg_3_10": float(md.group(2)), "deg_gt10": float(md.group(3))}
            if mc:
                row |= {"c1": float(mc.group(1)), "c2": float(mc.group(2)),
                        "c2q": float(mc.group(3)), "c2a": float(mc.group(4)), "c3": float(mc.group(5))}
            rows.append(row)
        if not rows:
            continue
        agg = {"n_logs": len(rows), "logs": [r["log"] for r in rows]}
        for k in ("c4_mrr", "h1", "h3", "h10", "mr", "deg_le2", "deg_3_10", "deg_gt10", "c1", "c2", "c2q", "c2a", "c3"):
            vals = [r[k] for r in rows if k in r]
            if vals:
                agg[k] = float(np.mean(vals))
        out[ds] = agg
    return out


# --------------------------------------------------------------------- C2 (per relation)
def per_relation(ds: str, per_query: dict) -> dict | None:
    from fuselinker_plus import data as fdata
    from prismlink_lite.evaluate import FilterIndex

    kg = fdata.load_kg(ds)
    R = kg.num_rels
    names = [kg.kg.index2relation[i][1] for i in range(R)]
    rel = np.asarray(per_query["rel"], dtype=np.int64)
    ranks = np.asarray(per_query["ranks_lite"], dtype=np.float64)
    fidx = FilterIndex(np.asarray(kg.test_data, dtype=np.int64), kg.total_data)
    n_cand = (kg.num_nodes - np.diff(fidx.offs)).astype(np.float64)
    if len(rel) != len(ranks) or len(ranks) != len(n_cand):
        return None
    rows = {}
    for r in range(R):
        # q_r is r for tail queries and r + R for head queries; fold both into the base relation.
        m = (rel == r) | (rel == r + R)
        if not m.any():
            continue
        rr, nc = ranks[m], n_cand[m]
        rows[names[r]] = {
            "n_queries": int(m.sum()),
            "share": float(m.mean()),
            "MRR": float((1.0 / rr).mean()),
            "H@10": float((rr <= 10).mean()),
            "AUC_rank": float((1.0 - (rr - 1.0) / np.maximum(nc - 1.0, 1.0)).mean()),
        }
    return dict(sorted(rows.items(), key=lambda kv: -kv[1]["n_queries"]))


# --------------------------------------------------------------------- C4 (beta sweep)
@torch.no_grad()
def blend_sweep(ds: str, device, batch_size: int = 256) -> dict | None:
    from prismlink_lite.eval_auc_aurc import load_lite_checkpoint
    from prismlink_lite.evaluate import FilterIndex

    p = _ckpt(ds)
    if not p.exists():
        return None
    model, kg, chosen = load_lite_checkpoint(p, device)
    R = kg.num_rels
    model.set_pairwise_active(False)
    out = {"chosen_blend": chosen, "grid": list(BLEND_GRID)}

    for split in ("valid", "test"):
        tri = np.asarray(kg.valid_data if split == "valid" else kg.test_data, dtype=np.int64)
        fidx = FilterIndex(tri, kg.total_data)
        E = len(tri)
        tt = torch.as_tensor(tri, dtype=torch.long, device=device)
        inv = np.zeros(len(BLEND_GRID), dtype=np.float64)
        ctx = model.prepare(drop_edge=0.0)
        for side in (0, 1):
            for s in range(0, E, batch_size):
                b = tt[s : s + batch_size]
                q_e, q_r, ans = (b[:, 2], b[:, 1] + R, b[:, 0]) if side == 0 else (b[:, 0], b[:, 1], b[:, 2])
                q0 = side * E + s
                base = model.score_all(q_e, q_r, ctx).float()
                pair = model.pairwise_scorer(model.struct_engine, q_e, q_r).float()
                rows_f, cols_f = fidx.rows_cols(q0, q0 + len(b))
                rf = rows_f.to(device) if len(rows_f) else None
                cf = cols_f.to(device) if len(rows_f) else None
                for bi, bl in enumerate(BLEND_GRID):
                    sc = base + bl * pair
                    tgt = sc.gather(1, ans.view(-1, 1)).clone()
                    if rf is not None:
                        sc[rf, cf] = float("-inf")
                    gt = (sc > tgt).sum(1).double()
                    eq = (sc == tgt).sum(1).double() - 1.0
                    inv[bi] += float((1.0 / (1.0 + gt + 0.5 * eq)).sum().item())
        out[split] = [float(x / (2.0 * E)) for x in inv]
        out[f"{split}_argmax"] = float(BLEND_GRID[int(np.argmax(inv))])
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# --------------------------------------------------------------------- report
def _vi(x, nd=4):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"{x:.{nd}f}".replace(".", ",")


def render(rep: dict) -> str:
    L = ["# Phân tích PrismLink-Lite (C2–C7)", ""]

    L += ["## C3 — Trọng số 5 kênh cấu trúc (trung bình theo quan hệ, đã chuẩn hóa tổng = 1)", ""]
    L += ["| Bộ dữ liệu | " + " | ".join(CHANNEL_NAMES[i] for i in (2, 5, 8, 9, 10)) + " | blend β |",
          "|---|" + "---:|" * 6]
    for ds in DATASETS:
        cw = (rep.get("channels") or {}).get(ds)
        if not cw:
            continue
        L.append(
            f"| {DS_LABEL[ds]} | "
            + " | ".join(_vi(cw["weights_normalised"].get(CHANNEL_NAMES[i]), 3) for i in (2, 5, 8, 9, 10))
            + f" | {_vi(cw['blend'], 2)} |"
        )
    L.append("")

    L += ["## C5 — Quy mô tham số và thời gian", "",
          "| Bộ dữ liệu | Tham số khả huấn (triệu) | trong đó: kênh cấu trúc | Bước | Huấn luyện (s) | Tổng (s) |",
          "|---|---:|---:|---:|---:|---:|"]
    for ds in DATASETS:
        cw = (rep.get("channels") or {}).get(ds)
        if not cw:
            continue
        L.append(
            f"| {DS_LABEL[ds]} | {_vi(cw['trainable_params'] / 1e6, 2)} | {cw['channel_params']} | {cw['steps']} | "
            f"{_vi(cw['train_time_s'], 1)} | {_vi(cw['total_time_s'], 1)} |"
        )
    L.append("")

    L += ["## C6/C7 — Lát khởi đầu lạnh và phân tầng theo bậc (PubMedBERT, trung bình các hạt giống)", "",
          "| Bộ dữ liệu | #log | c4 | c1 | c2 | c2:q mới | c2:đáp án mới | c3 | deg≤2 | deg 3–10 | deg>10 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for ds in DATASETS:
        b = (rep.get("benchmark") or {}).get(ds)
        if not b:
            continue
        L.append(
            f"| {DS_LABEL[ds]} | {b['n_logs']} | {_vi(b.get('c4_mrr'))} | {_vi(b.get('c1'))} | {_vi(b.get('c2'))} | "
            f"{_vi(b.get('c2q'))} | {_vi(b.get('c2a'))} | {_vi(b.get('c3'))} | "
            f"{_vi(b.get('deg_le2'))} | {_vi(b.get('deg_3_10'))} | {_vi(b.get('deg_gt10'))} |"
        )
    L.append("")

    for ds in DATASETS:
        sw = (rep.get("blend_sweep") or {}).get(ds)
        if not sw:
            continue
        L += [f"## C4 — Quét β trên {DS_LABEL[ds]} (valid chọn β, test để kiểm chứng)", "",
              "| β | " + " | ".join(f"{b:.2f}" for b in sw["grid"]) + " |",
              "|---|" + "---:|" * len(sw["grid"]),
              "| MRR valid | " + " | ".join(_vi(x) for x in sw["valid"]) + " |",
              "| MRR test | " + " | ".join(_vi(x) for x in sw["test"]) + " |", "",
              f"β chọn trên valid = {_vi(sw['valid_argmax'], 2)}; β tối ưu trên test = "
              f"{_vi(sw['test_argmax'], 2)}; β mà run đã dùng = {_vi(sw['chosen_blend'], 2)}.", ""]

    for ds in DATASETS:
        pr = (rep.get("per_relation") or {}).get(ds)
        if not pr:
            continue
        L += [f"## C2 — Phân tầng theo quan hệ trên {DS_LABEL[ds]}", "",
              "| Quan hệ | #truy vấn | tỉ lệ | MRR | H@10 | AUC_rank |", "|---|---:|---:|---:|---:|---:|"]
        for name, r in pr.items():
            L.append(
                f"| `{name}` | {r['n_queries']} | {_vi(r['share'], 3)} | {_vi(r['MRR'])} | "
                f"{_vi(r['H@10'])} | {_vi(r['AUC_rank'], 5)} |"
            )
        L.append("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-sweep", action="store_true", help="skip the GPU beta sweep (C4)")
    ap.add_argument("--sweep-datasets", default="kegg50k,hetionet_aligned")
    args = ap.parse_args()

    rep: dict = {"channels": {}, "benchmark": parse_benchmark_logs(), "per_relation": {}, "blend_sweep": {}}
    for ds in DATASETS:
        cw = channel_weights_and_params(ds)
        if cw:
            rep["channels"][ds] = cw

    auc_path = RESULTS / "auc_aurc_lite.json"
    if auc_path.exists():
        auc = json.loads(auc_path.read_text())
        for ds, r in auc.items():
            if "per_query" in r:
                pr = per_relation(ds, r["per_query"])
                if pr:
                    rep["per_relation"][ds] = pr

    if not args.skip_sweep:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for ds in args.sweep_datasets.split(","):
            sw = blend_sweep(ds, device)
            if sw:
                rep["blend_sweep"][ds] = sw
                print(f"[C4] {ds}: valid argmax={sw['valid_argmax']} test argmax={sw['test_argmax']}", flush=True)

    (RESULTS / "analysis_lite.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    md = render(rep)
    (RESULTS / "analysis_lite.md").write_text(md)
    print(md[:4000])
    print(f"\n[sections] channels={len(rep['channels'])} benchmark={len(rep['benchmark'])} "
          f"per_relation={len(rep['per_relation'])} blend_sweep={len(rep['blend_sweep'])}")


if __name__ == "__main__":
    main()
