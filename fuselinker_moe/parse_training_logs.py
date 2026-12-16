"""Parse training logs from fuselinker_moe/out/logs to extract convergence curves & Path-4Ch weights."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "fuselinker_moe" / "out" / "logs_v4"
OUT_JSON = ROOT / "fuselinker_moe" / "results" / "training_curves.json"

RE_EP = re.compile(
    r"\[Neural MoE ep\s+(\d+)\s*\|\s*step\s+(\d+)\]\s*loss=([0-9.]+)\s*\|\s*valid=([0-9.]+)\s*\|\s*pi=\(([0-9.]+),([0-9.]+)\)"
)
RE_PATH = re.compile(
    r"\[Step 2a Path-OOF\].*?weights=\(aa2:([0-9.]+),\s*ppr:([0-9.]+),\s*collab:([0-9.]+),\s*txthom:([0-9.]+)\)"
)
RE_BLEND = re.compile(r"\[Step 2b MoE Blend\]\s*blend=([0-9.]+)\s*->\s*valid MRR=([0-9.]+)")


def parse_log(path: Path) -> dict:
    txt = path.read_text(errors="replace")
    epochs = []
    for m in RE_EP.finditer(txt):
        epochs.append({
            "ep": int(m.group(1)),
            "step": int(m.group(2)),
            "loss": float(m.group(3)),
            "valid_mrr": float(m.group(4)),
            "pi_ind": float(m.group(5)),
            "pi_rot": float(m.group(6)),
        })
    mp = RE_PATH.search(txt)
    path_w = (
        {"aa2": float(mp.group(1)), "ppr": float(mp.group(2)), "collab": float(mp.group(3)), "txthom": float(mp.group(4))}
        if mp
        else None
    )
    mb = RE_BLEND.search(txt)
    blend = {"blend": float(mb.group(1)), "valid_mrr_after_blend": float(mb.group(2))} if mb else None
    return {"log": path.name, "epochs": epochs, "path_weights": path_w, "blend": blend}


def main():
    parsed = {}
    for p in sorted(LOG_DIR.glob("*.log")):
        parsed[p.stem] = parse_log(p)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(parsed, indent=2, ensure_ascii=False))
    print(f"Parsed {len(parsed)} logs -> {OUT_JSON}")
    for k in [
        "cs_kegg50k_s42", "kegg50k_pubmedbert_s43_v2",
        "kegg50k_pubmedbert_s42_abl_no_rotate", "kegg50k_pubmedbert_s42_abl_no_gnn",
        "kegg50k_pubmedbert_s42_abl_no_oof", "kegg50k_pubmedbert_s42_abl_fixed_router",
        "cs_hetionet_s42", "hetionet_pubmedbert_s43_v2",
        "hetionet_pubmedbert_s42_abl_no_rotate", "hetionet_pubmedbert_s42_abl_fixed_router",
        "suppkg_pubmedbert_s43_v2", "suppkg_pubmedbert_s44_v2",
        "primekg_bert_s42_b1200_lr3e3", "primekg_flant5_s42_b1200_lr3e3",
    ]:
        if k in parsed:
            d = parsed[k]
            print(f"  {k:40s} | eps={len(d['epochs']):2d} | path={d['path_weights']} | blend={d['blend']}")


if __name__ == "__main__":
    main()
