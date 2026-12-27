"""Aggregate all KLaR-protocol (N_cand=100) baseline & proposed model results into Markdown + LaTeX."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "baselines_llm" / "results"
OUT_MD = ROOT / "baselines_llm" / "RESULTS_SUMMARY.md"
OUT_TEX = ROOT / "baselines_llm" / "table_llm_baselines.tex"

DATASETS = [
    ("kegg50k", "KEGG50k"),
    ("hetionet_aligned", "Hetionet"),
    ("suppkg_v1", "SuppKG"),
    ("primekg", "PrimeKG"),
]


def load_json(name: str) -> dict:
    p = RES_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def fmt(val, dec: int = 4) -> str:
    if val is None:
        return "—"
    return f"{float(val):.{dec}f}"


def main():
    biowv = load_json("results_biowordvec.json")
    llama2 = load_json("results_llama2_pw.json")
    deepseek = load_json("results_deepseek_pw.json")
    qwen3_pw = load_json("results_qwen3_pw.json")
    qwen3_mc = load_json("results_qwen3.json")
    flmoe = load_json("results_flmoe.json")
    lite = load_json("results_lite.json")

    rows = [
        ("BioWordVec (cos h,t)", biowv.get("cos_ht", {})),
        ("BioWordVec (cos h+r,t)", biowv.get("cos_hrt", {})),
        ("LLaMA2-7B (Yes/No logit)", llama2),
        ("DeepSeek-7B (Yes/No logit)", deepseek),
        ("Qwen3-8B (100-choice MC)", qwen3_mc),
        ("Qwen3-8B (Yes/No logit)", qwen3_pw),
        ("FuseLinker-MoE (PubMedBERT, s42)", flmoe),
        ("PrismLink-Lite (PubMedBERT, s42)", lite),
    ]

    # Build Markdown report
    lines = [
        "# Kết quả đối chuẩn 4 Baseline Text-only / LLM (Giao thức KLaR, $N_{\\text{cand}}=100$)",
        "",
        "## 1. Thiết lập thực nghiệm thống nhất",
        "- **Tập dữ liệu & kích thước kiểm thử:** `KEGG50k` (full 3.000 test triples), `Hetionet` (3.000 mẫu cố định, seed 42), `SuppKG` (3.000 mẫu cố định, seed 42), `PrimeKG` (3.000 mẫu cố định từ tập 50.000 test, seed 42).",
        "- **Giao thức ứng viên chung:** Mỗi truy vấn $(h, r, ?)$ gồm đúng **$N_{\\text{cand}}=100$ ứng viên** (1 đáp án đúng + 99 mẫu âm lọc loại bỏ mọi bộ ba đúng trong `train ∪ valid ∪ test`), xáo trộn ngẫu nhiên cùng 1 tệp `.npz` cho **tất cả** mô hình.",
        "- **Chế độ LLM:** Zero-shot tuyệt đối, không fine-tuning, không ví dụ in-context, tắt Chain-of-Thought (tắt `<think>` ở Qwen3-8B). Xếp hạng bằng hiệu log-xác suất không thiên lệch vị trí $\\log P(\\text{\"Yes\"}\\mid h,r,t_k) - \\log P(\\text{\"No\"}\\mid h,r,t_k)$ (hệ số tương quan vị trí–hạng $|r| \\le 0.03$).",
        "- **Phát hiện phương pháp luận (100-choice vs. Per-candidate Yes/No):** Khi nhồi cả 100 ứng viên vào 1 prompt trắc nghiệm dài ~2.000 token, `LLaMA2-7B` bị thiên lệch vị trí cực mạnh ($r=+0.750$) và sụp xuống mức ngẫu nhiên (`MRR=0.0478` trên KEGG50k), còn `Qwen3-8B` cũng chịu thiên lệch $r=+0.454$ (`MRR=0.3648` so với `0.53+` khi khử thiên lệch vị trí). Vì vậy bảng chính báo cáo chế độ Yes/No không thiên lệch vị trí (kèm dòng tham chiếu 100-choice MC cho Qwen3-8B).",
        "",
        "## 2. Bảng tổng hợp MRR / Hits@1 / Hits@3 / Hits@10 trên cả 4 KG ($N_{\\text{cand}}=100$)",
        "",
        "| Mô hình | KEGG50k MRR | H@1 | H@3 | H@10 | Hetionet MRR | H@1 | H@3 | H@10 | SuppKG MRR | H@1 | H@3 | H@10 | PrimeKG MRR | H@1 | H@3 | H@10 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for label, data in rows:
        cells = [f"**{label}**" if label.startswith(("FuseLinker", "PrismLink")) else label]
        for ds_key, _ in DATASETS:
            d = data.get(ds_key, {})
            cells.extend([fmt(d.get("MRR")), fmt(d.get("Hits@1")), fmt(d.get("Hits@3")), fmt(d.get("Hits@10"))])
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "## 3. Hạng trung bình (MR) và hệ số tương quan vị trí (`pos_rank_corr`)",
        "",
        "| Mô hình | KEGG50k MR | Hetionet MR | SuppKG MR | PrimeKG MR | Max $|r_{\\text{pos}}|$ |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for label, data in rows:
        mrs = [fmt(data.get(ds_key, {}).get("MR"), 2) for ds_key, _ in DATASETS]
        corrs = [abs(float(data[ds_key]["pos_rank_corr"])) for ds_key, _ in DATASETS if ds_key in data and "pos_rank_corr" in data[ds_key]]
        max_c = f"{max(corrs):.4f}" if corrs else "—"
        lines.append(f"| {label} | {' | '.join(mrs)} | {max_c} |")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Build publication-ready LaTeX table (main rows: BioWordVec best, LLaMA2-7B, DeepSeek-7B, Qwen3-8B, FL-MoE, PrismLink-Lite)
    tex_rows = [
        ("BioWordVec (PubMed+MIMIC-III)", biowv.get("cos_ht", {})),
        ("LLaMA2-7B (zero-shot, no-CoT)", llama2),
        ("DeepSeek-7B (zero-shot, no-CoT)", deepseek),
        ("Qwen3-8B (zero-shot, no-CoT)", qwen3_pw),
        ("\\midrule\nFuseLinker-MoE (PubMedBERT)", flmoe),
        ("PrismLink-Lite (PubMedBERT)", lite),
    ]
    tex = [
        "\\begin{table*}[tb]",
        "\\centering\\scriptsize",
        "\\caption{Đối chiếu các baseline text-only / LLM (giao thức giới hạn ứng viên $N_{\\text{cand}}=100$ theo KLaR, 3\\,000 truy vấn/bộ) với các mô hình đề xuất trên cùng tập ứng viên chung.}",
        "\\label{tab:llm_baselines}",
        "\\setlength{\\tabcolsep}{2.2pt}",
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lcccccccccccccccc@{}}",
        "\\toprule",
        "& \\multicolumn{4}{c}{KEGG50k} & \\multicolumn{4}{c}{Hetionet} & \\multicolumn{4}{c}{SuppKG} & \\multicolumn{4}{c}{PrimeKG} \\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-13}\\cmidrule(lr){14-17}",
        "Mô hình & MRR & H@1 & H@3 & H@10 & MRR & H@1 & H@3 & H@10 & MRR & H@1 & H@3 & H@10 & MRR & H@1 & H@3 & H@10 \\\\",
        "\\midrule",
    ]
    for label, data in tex_rows:
        prefix = ""
        if label.startswith("\\midrule\n"):
            prefix = "\\midrule\n"
            label = label.split("\n", 1)[1]
        vals = []
        for ds_key, _ in DATASETS:
            d = data.get(ds_key, {})
            for k in ("MRR", "Hits@1", "Hits@3", "Hits@10"):
                vals.append(fmt(d.get(k)))
        tex.append(f"{prefix}{label} & " + " & ".join(vals) + " \\\\")
    tex.extend([
        "\\bottomrule",
        "\\end{tabular*}",
        "\\end{table*}",
    ])
    OUT_TEX.write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_MD} and {OUT_TEX}")


if __name__ == "__main__":
    main()
