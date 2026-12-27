"""Aggregate ALL Table-1, Table-2, and KLaR LLM baselines under the exact shared N_cand=100 protocol."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "baselines_llm" / "results"
OUT_MD = ROOT / "baselines_llm" / "RESULTS_SUMMARY_ALL.md"
OUT_TEX = ROOT / "baselines_llm" / "table_all_ncand100.tex"

DATASETS = [
    ("kegg50k", "KEGG50k"),
    ("hetionet_aligned", "Hetionet"),
    ("suppkg_v1", "SuppKG"),
    ("primekg", "PrimeKG"),
]

KGE_ORDER = [
    "RGCN", "ComplEx", "DistMult", "Analogy", "TransE",
    "RotatE", "RESCAL", "ConvE", "TransR", "ProjE",
]


def load_json(name: str) -> dict:
    p = RES_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def fmt(val, dec: int = 4) -> str:
    if val is None:
        return "—"
    return f"{float(val):.{dec}f}"


def kge_by_model(kge_raw: dict, mname: str) -> dict:
    return {ds: kge_raw[ds][mname] for ds, _ in DATASETS if ds in kge_raw and mname in kge_raw[ds]}


def pop_by_mode(pop_raw: dict, mode: str) -> dict:
    return {ds: pop_raw[ds][mode] for ds, _ in DATASETS if ds in pop_raw and mode in pop_raw[ds]}


def main():
    pop_raw = load_json("results_pop.json")
    biowv = load_json("results_biowordvec.json")
    llama2 = load_json("results_llama2_pw.json")
    deepseek = load_json("results_deepseek_pw.json")
    qwen3_pw = load_json("results_qwen3_pw.json")
    kge_raw = load_json("results_kge_ncand100.json")
    fl_orig = load_json("results_fl_orig.json")
    klar = load_json("results_klar.json")
    flmoe = load_json("results_flmoe.json")
    lite = load_json("results_lite.json")

    groups = [
        ("Nhóm 1: Không học & Text-only / LLM (KLaR protocol — Biến thể 2: Per-candidate Yes/No Logit)", [
            ("Pop (bậc toàn cục, Bảng 1)", pop_by_mode(pop_raw, "global")),
            ("BioWordVec (cos h,t)", biowv.get("cos_ht", {})),
            ("BioWordVec (cos h+r,t)", biowv.get("cos_hrt", {})),
            ("LLaMA2-7B (Yes/No logit)", llama2),
            ("DeepSeek-7B (Yes/No logit)", deepseek),
            ("Qwen3-8B (Yes/No logit)", qwen3_pw),
        ]),
        ("Nhóm 2: 10 mô hình KGE/GNN truyền thống (Bảng 2 của main_elsevier.pdf)", [
            (m, kge_by_model(kge_raw, m)) for m in KGE_ORDER
        ]),
        ("Nhóm 3: KG–LM Hybrid truyền thống & hiện đại (Bảng 1, PubMedBERT, s42)", [
            ("FuseLinker (gốc, PubMedBERT)", fl_orig),
            ("KLaR (PubMedBERT)", klar),
        ]),
        ("Nhóm 4: Mô hình đề xuất (PubMedBERT, s42)", [
            ("FuseLinker-MoE (PubMedBERT)", flmoe),
            ("PrismLink-Lite (PubMedBERT)", lite),
        ]),
    ]

    # Collect all rows to bold best per column
    all_rows = [(lbl, d) for _, lst in groups for lbl, d in lst]
    best_per_col: dict[tuple[str, str], float] = {}
    for ds_key, _ in DATASETS:
        for metric in ("MRR", "Hits@1", "Hits@3", "Hits@10"):
            vals = [float(d[ds_key][metric]) for _, d in all_rows if ds_key in d and metric in d[ds_key]]
            if vals:
                best_per_col[(ds_key, metric)] = max(vals)

    lines = [
        "# Bảng tổng hợp toàn diện trên giao thức 100 ứng viên (1 dương + 99 âm lọc)",
        "",
        "## Thiết lập thống nhất",
        "- **Cùng 1 tập ứng viên chung cho mọi mô hình:** `baselines_llm/candidates/{dataset}_ncand100_n3000.npz` — 3.000 truy vấn đuôi $(h, r, ?)$/bộ (`KEGG50k` full 3.000; `Hetionet`, `SuppKG`, `PrimeKG` lấy mẫu cố định seed 42; mỗi truy vấn gồm 1 đáp án thật + 99 mẫu âm lọc loại bỏ mọi bộ ba trong `train ∪ valid ∪ test`, xáo trộn ngẫu nhiên).",
        "- **LLM baselines (Biến thể 2 — Per-candidate Yes/No Logit):** zero-shot tuyệt đối, tắt CoT (`enable_thinking=False` cho Qwen3-8B), điểm ứng viên $s(h,r,t_k) = \\log P(\\text{\"Yes\"}\\mid h,r,t_k) - \\log P(\\text{\"No\"}\\mid h,r,t_k)$, triệt tiêu hoàn toàn thiên lệch vị trí ($\\max |r_{\\text{pos}}| \\le 0.027$).",
        "- **10 KGE/GNN (Bảng 2):** Dùng đúng siêu tham số tối ưu của Bảng 2 trong `main_elsevier.pdf` (`PrimeKG` ở ngân sách 1.200 bước khớp Bảng 2).",
        "- **FuseLinker gốc, KLaR, FuseLinker-MoE, PrismLink-Lite:** Nạp trực tiếp từ checkpoint PubMedBERT (`seed=42`, chỉ huấn luyện trên tập `train` không rò rỉ).",
        "",
        "## Bảng kết quả đầy đủ (MRR, Hits@1, Hits@3, Hits@10)",
        "",
        "| Mô hình | KEGG50k MRR | H@1 | H@3 | H@10 | Hetionet MRR | H@1 | H@3 | H@10 | SuppKG MRR | H@1 | H@3 | H@10 | PrimeKG MRR | H@1 | H@3 | H@10 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for gtitle, glst in groups:
        lines.append(f"| **{gtitle}** | | | | | | | | | | | | | | | | |")
        for lbl, data in glst:
            cells = [f"**{lbl}**" if lbl.startswith(("FuseLinker-MoE", "PrismLink-Lite")) else lbl]
            for ds_key, _ in DATASETS:
                d = data.get(ds_key, {})
                for metric in ("MRR", "Hits@1", "Hits@3", "Hits@10"):
                    v = d.get(metric)
                    s = fmt(v)
                    if v is not None and abs(float(v) - best_per_col.get((ds_key, metric), -1.0)) < 1e-6:
                        s = f"**{s}**"
                    cells.append(s)
            lines.append("| " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "## Hạng trung bình (MR — càng nhỏ càng tốt, thang 1..100)",
        "",
        "| Mô hình | KEGG50k MR | Hetionet MR | SuppKG MR | PrimeKG MR |",
        "|---|---:|---:|---:|---:|",
    ])
    for lbl, data in all_rows:
        mrs = [fmt(data.get(ds_key, {}).get("MR"), 2) for ds_key, _ in DATASETS]
        lines.append(f"| {lbl} | {' | '.join(mrs)} |")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Also build publication-ready LaTeX table (Elsevier style)
    tex_groups = [
        ("Không học \\& Text-only / LLM ($N_{\\mathrm{cand}}=100$)", [
            ("Pop (không học)", pop_by_mode(pop_raw, "global")),
            ("BioWordVec ($\\cos(h,t)$)", biowv.get("cos_ht", {})),
            ("LLaMA2-7B (Yes/No logit)", llama2),
            ("DeepSeek-7B (Yes/No logit)", deepseek),
            ("Qwen3-8B (Yes/No logit)", qwen3_pw),
        ]),
        ("10 mô hình KGE / GNN truyền thống (Bảng~2)", [
            (m, kge_by_model(kge_raw, m)) for m in KGE_ORDER
        ]),
        ("KG--LM Hybrid \\& Mô hình đề xuất (PubMedBERT, s42)", [
            ("FuseLinker (gốc)", fl_orig),
            ("KLaR", klar),
            ("\\textbf{FuseLinker-MoE}", flmoe),
            ("\\textbf{PrismLink-Lite}", lite),
        ]),
    ]
    tex = [
        "\\begin{table*}[tb]",
        "\\centering\\scriptsize",
        "\\caption{Đối chiếu toàn diện trên giao thức giới hạn ứng viên $N_{\\mathrm{cand}}=100$ (1 đáp án thật + 99 mẫu âm lọc, 3\\,000 truy vấn/bộ) giữa các baseline text-only/LLM (Biến thể~2: Yes/No logit không thiên lệch vị trí), 10 mô hình KGE/GNN, KG--LM hybrid và mô hình đề xuất.}",
        "\\label{tab:all_ncand100}",
        "\\setlength{\\tabcolsep}{1.8pt}",
        "\\renewcommand{\\arraystretch}{1.04}",
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lcccccccccccccccc@{}}",
        "\\toprule",
        "& \\multicolumn{4}{c}{KEGG50k} & \\multicolumn{4}{c}{Hetionet} & \\multicolumn{4}{c}{SuppKG} & \\multicolumn{4}{c}{PrimeKG} \\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-13}\\cmidrule(lr){14-17}",
        "Mô hình & MRR & H@1 & H@3 & H@10 & MRR & H@1 & H@3 & H@10 & MRR & H@1 & H@3 & H@10 & MRR & H@1 & H@3 & H@10 \\\\",
    ]
    for gtitle, glst in tex_groups:
        tex.append("\\midrule")
        tex.append(f"\\multicolumn{{17}}{{l}}{{\\textit{{{gtitle}}}}} \\\\")
        for lbl, data in glst:
            vals = []
            for ds_key, _ in DATASETS:
                d = data.get(ds_key, {})
                for metric in ("MRR", "Hits@1", "Hits@3", "Hits@10"):
                    v = d.get(metric)
                    s = fmt(v) if v is not None else "--"
                    if v is not None and abs(float(v) - best_per_col.get((ds_key, metric), -1.0)) < 1e-6:
                        s = f"\\textbf{{{s}}}"
                    vals.append(s)
            tex.append(f"{lbl} & " + " & ".join(vals) + " \\\\")
    tex.extend([
        "\\bottomrule",
        "\\end{tabular*}",
        "\\end{table*}",
    ])
    OUT_TEX.write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_MD} and {OUT_TEX}")


if __name__ == "__main__":
    main()
