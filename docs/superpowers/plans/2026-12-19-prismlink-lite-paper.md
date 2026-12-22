# PrismLink-Lite: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Chạy bộ thí nghiệm theo khuôn paper FuseLinker-MoE cho PrismLink-Lite, lưu kết quả tái lập được, rồi dựng `paper/prismlink_lite_vi/` và viết paper.

**Architecture:** Mở rộng hạ tầng sẵn có thay vì viết mới. `prismlink_lite/train.py` nhận thêm 2 cờ tắt tính năng (`--use_ptype`, `--fixed_blend`); một script bash chạy 27 run ablation; hai script Python nạp checkpoint `_cs` qua `case-study/lite_cs/scripts/common.py:load_lite` để tính AUC/AURC và các phân tích còn lại. Paper là LaTeX tiếng Việt 2 cột, sao khuôn preamble từ `paper/fuselinker_moe_vi/main.tex`.

**Tech Stack:** Python 3 + PyTorch (`FuseLinker2026/.venv`), numpy, scikit-learn (ROC/PR), bash, XeLaTeX (`xelatex` + TeX Gyre Termes).

**Spec:** [docs/superpowers/specs/2026-12-19-prismlink-lite-paper-design.md](../specs/2026-12-19-prismlink-lite-paper-design.md)

## Global Constraints

- Python: `/home/anhlq/Documents/2026-ltt/FuseLinker2026/.venv/bin/python`, `PYTHONPATH=/home/anhlq/Documents/2026-ltt`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- Cờ Lite cố định mọi run: `--stage1b_epochs 0 --lambda_align 0 --use_appnp 0 --use_knn_hom 0 --use_slot 0 --simple_proj 1 --channels 2,5,8,9,10`.
- Mọi thay đổi code chỉ được **tắt tính năng**; mặc định phải giữ nguyên hành vi hiện tại. Lưu bản gốc `.bak_abl` trước khi sửa.
- Ablation: PubMedBERT, hạt giống 42, chỉ KEGG50k + Hetionet. Δ so với cấu hình đầy đủ **cùng hạt giống 42**, không so với trung bình 3 hạt.
- Mốc tái lập bắt buộc: KEGG50k PubMedBERT s42 Lite mặc định → `c4` MRR = **0,6169**; Hetionet s42 → **0,1254**.
- 1 GPU 24 GB dùng chung: chạy tuần tự, giữ `--vram_frac` mặc định; Het dùng `--cold_batch_cap 64`, SuppKG `--cold_batch_cap 32 --eval_batch_size 128`.
- Paper tiếng Việt, dấu phẩy thập phân (`0,6169`), `xelatex`.
- Paper phải nêu rõ 4 điểm yếu: SuppKG `c2` 0,0450 < Pop 0,0461; PrimeKG 0,3443 < PrismLink 0,3529; CS#10 trượt tiêu chí C2 tiền đăng ký; thua `nncopy` trên mọi quan hệ PrimeKG đã thử.

## Review Focus

Năm cấu hình dễ gãy mà spec ngụ ý nhưng không task nào kiểm riêng — mỗi dòng đã được gắn một bước kiểm vào task sở hữu code:

1. `--rgcn_layers 0` → `nn.ModuleList` rỗng; vòng lặp `for layer in self.rgcn_layers` bỏ qua, nhưng `neural_backbone_parameters()` có thể trả danh sách rỗng ⇒ `AdamW([])` ném lỗi. (Task 2, Bước 2)
2. `--use_e_id 0` → `E_id.requires_grad_(False)`; optimizer thưa có thể rỗng ⇒ lỗi tương tự. (Task 2, Bước 2)
3. `--stage1a_steps 0` → `run_stage1a` lấy `np.mean(losses[-30:])` trên danh sách rỗng ⇒ `nan` và cảnh báo. (Task 2, Bước 2)
4. `--use_struct_pairwise 0` → `s3_steps = 0`, quét blend bị bỏ, `pairwise_scorer` không bao giờ bật; đường ghi file hạng vẫn phải chạy. (Task 2, Bước 2)
5. `--channels 2,5,8` → `active_channels` là tập con; `NeuralMetapathScorer.channel_weights()` phải trả đúng 3 trọng số, không lệch chỉ số. (Task 2, Bước 2)

---

### Task 1: Hai cờ ablation mới, không xê dịch kết quả cũ

**Files:**
- Modify: `prismlink_lite/structural.py` (sao lưu `structural.py.bak_abl`)
- Modify: `prismlink_lite/train.py` (sao lưu `train.py.bak_abl`)

**Interfaces:**
- Consumes: `StructuralPairwiseEngine.__init__(num_nodes, num_rels, train_data, name_embeddings, device, knn_k, knn_temp, ppr_alpha, ppr_k_sym, ppr_k_rw)` — hiện có 2 nơi gọi: `prismlink_lite/train.py:398` và `case-study/lite_cs/scripts/common.py:134`.
- Produces:
  - `StructuralPairwiseEngine.__init__(..., use_ptype: bool = True)` — mặc định `True` nên `common.py` chạy nguyên không cần sửa.
  - `args.use_ptype: int = 1`, `args.fixed_blend: float = 0.0` trên parser của `train.py`.

- [ ] **Bước 1: Sao lưu bản gốc**

```bash
cd /home/anhlq/Documents/2026-ltt/prismlink_lite
cp structural.py structural.py.bak_abl && cp train.py train.py.bak_abl
```

- [ ] **Bước 2: Thêm `use_ptype` vào `StructuralPairwiseEngine`**

Thêm tham số từ khóa `use_ptype: bool = True`, lưu `self.use_ptype`. Tại khối cổng kiểu thực thể (`structural.py:378–392`), khi `self.use_ptype` là `False` thì bỏ qua toàn bộ phép nhân `p_type_T` — 7 kênh `p_sym_2`, `p_sym_3`, `ppr_sym`, `p_rw_2`, `ppr_rw`, `aa_2hop`, `qr_to_any` giữ nguyên giá trị chưa gated. Không được tính `cnt_loo`/`homolog_slot_prob` trong nhánh này (tốn VRAM vô ích).

- [ ] **Bước 3: Thêm `--use_ptype` và `--fixed_blend` vào parser `train.py`**

```python
p.add_argument("--use_ptype", type=int, default=1)
p.add_argument("--fixed_blend", type=float, default=0.0, help="force this pairwise blend instead of selecting on valid")
```

Truyền `use_ptype=bool(args.use_ptype)` vào lời gọi `StructuralPairwiseEngine(...)` ở `train.py:398`.

- [ ] **Bước 4: Cho `--fixed_blend` ép hệ số trộn**

Tại khối Stage 3 (`train.py:671–718`): khi `args.fixed_blend > 0`, đặt `blends = (float(args.fixed_blend),)` và **ép nhận** kết quả — bỏ điều kiện `if mrrs_b[best_bi] > best["mrr"]`, luôn đi nhánh bật pairwise. Mặc định `0.0` giữ nguyên lưới 8 giá trị và điều kiện cũ.

- [ ] **Bước 5: Chạy lại cấu hình mặc định, đối chiếu mốc tái lập**

```bash
cd /home/anhlq/Documents/2026-ltt && PYTHONPATH=. FuseLinker2026/.venv/bin/python -m prismlink_lite.train \
  --data kegg50k --encoder pubmedbert --seed 42 \
  --stage1b_epochs 0 --lambda_align 0 --use_appnp 0 --use_knn_hom 0 --use_slot 0 \
  --simple_proj 1 --channels 2,5,8,9,10 --save_ranks 0 --tag _drift 2>&1 | tail -5
```

Kỳ vọng: `c4_overall : MRR=0.6169` (sai lệch cho phép ≤ 0,0002 do bất định GPU). Nếu lệch hơn, khôi phục `.bak_abl` và sửa lại trước khi đi tiếp.

- [ ] **Bước 6: Commit**

```bash
git add -- prismlink_lite/structural.py prismlink_lite/train.py
git commit -m "prismlink_lite: add --use_ptype and --fixed_blend ablation switches" -- prismlink_lite/structural.py prismlink_lite/train.py
```

---

### Task 2: Chạy khối A — ablation trên toàn bộ test

**Files:**
- Create: `prismlink_lite/run_ablation.sh`
- Create: `prismlink_lite/summarize_ablation.py`
- Output: `prismlink_lite/results/ablation_lite.json`, `prismlink_lite/results/ablation_lite.md`

**Interfaces:**
- Consumes: cờ của Task 1; `prismlink_lite/results/results_<ds>.jsonl` (mỗi run `train.py` ghi thêm 1 dòng JSON vào đây, khóa `tag` phân biệt run).
- Produces: `ablation_lite.json` dạng `{"<ds>": {"<variant>": {"mrr","h1","h3","h10","mr","c2","delta"}}}`, trong đó `delta = mrr(variant) − mrr(full_s42)`.

- [ ] **Bước 1: Viết `run_ablation.sh`**

Theo khuôn `run_lite.sh`: biến `LITE` giống hệt, hàm `run_one` với marker `.done`, log vào `prismlink_lite/out/logs/`. 11 biến thể × {kegg50k, hetionet_aligned} + 5 biến thể bỏ-một-kênh chỉ trên kegg50k. Tag đặt `_abl_<tên>`.

| Tên biến thể | Cờ ghi đè |
|---|---|
| `nopair` | `--use_struct_pairwise 0` |
| `nocal` | `--stage3_steps 0` |
| `norotate` | `--use_rotate 0` |
| `nognn` | `--rgcn_layers 0` |
| `nooof` | `--use_oof_stage1 0` |
| `noeid` | `--use_e_id 0` |
| `no1a` | `--stage1a_steps 0` |
| `nocold` | `--lambda_cold_q 0 --lambda_cold_a 0` |
| `notext` | `--channels 2,5,8` |
| `fixblend` | `--fixed_blend 1.0` |
| `noptype` | `--use_ptype 0` |
| `ch_no2` … `ch_no10` | `--channels` bỏ lần lượt 2/5/8/9/10 (chỉ kegg50k) |

Thêm biến thể `full` (không cờ ghi đè, tag `_abl_full`) để có mốc `full_s42` đo cùng điều kiện.

- [ ] **Bước 2: Kiểm nhanh 5 cấu hình dễ gãy trước khi chạy cả loạt**

Chạy từng cấu hình dưới đây trên KEGG50k với `--stage2_epochs 2 --stage3_steps 30` cho nhanh; chỉ cần **chạy hết không ném lỗi** và in ra dòng `[TEST FULL]`:

```bash
for v in "--rgcn_layers 0" "--use_e_id 0" "--stage1a_steps 0" "--use_struct_pairwise 0" "--channels 2,5,8"; do
  echo "### $v"
  PYTHONPATH=. FuseLinker2026/.venv/bin/python -m prismlink_lite.train --data kegg50k \
    --encoder pubmedbert --seed 42 --stage2_epochs 2 --stage3_steps 30 --save_ranks 0 \
    --stage1b_epochs 0 --lambda_align 0 --use_appnp 0 --use_knn_hom 0 --use_slot 0 \
    --simple_proj 1 --channels 2,5,8,9,10 --tag _smoke $v 2>&1 | tail -3
done
```

Kỳ vọng: cả 5 in `[TEST FULL]`. Cấu hình nào ném lỗi thì sửa `train.py` (ví dụ bỏ qua `AdamW` khi danh sách tham số rỗng; `run_stage1a` trả sớm khi `steps == 0`) rồi chạy lại **Task 1 Bước 5** để chắc mốc 0,6169 còn nguyên.

- [ ] **Bước 3: Chạy cả khối A**

```bash
cd /home/anhlq/Documents/2026-ltt && bash prismlink_lite/run_ablation.sh 2>&1 | tee prismlink_lite/out/logs/ablation_driver.log
```

Kỳ vọng: 28 dòng `[DONE]` (27 biến thể + `full`), 0 dòng `[FAIL]`.

- [ ] **Bước 4: Viết `summarize_ablation.py` và sinh bảng**

Đọc `results_kegg50k.jsonl` + `results_hetionet_aligned.jsonl`, lọc `tag` bắt đầu `_abl_`, ghi `ablation_lite.json` và `ablation_lite.md` (bảng Markdown: biến thể | MRR | Δ | H@1 | H@10 | c2). Sắp giảm dần theo |Δ| của KEGG.

```bash
PYTHONPATH=. FuseLinker2026/.venv/bin/python prismlink_lite/summarize_ablation.py
```

Kỳ vọng: in bảng có đủ 12 hàng cho mỗi bộ dữ liệu, hàng `full` có Δ = 0,0000.

- [ ] **Bước 5: Commit**

```bash
git add -- prismlink_lite/run_ablation.sh prismlink_lite/summarize_ablation.py prismlink_lite/results/ablation_lite.json prismlink_lite/results/ablation_lite.md
git commit -m "prismlink_lite: full-test ablation suite and results" -- prismlink_lite/run_ablation.sh prismlink_lite/summarize_ablation.py prismlink_lite/results/ablation_lite.json prismlink_lite/results/ablation_lite.md
```

---

### Task 3: Bù checkpoint SuppKG

**Files:**
- Output: `prismlink_lite/runs/suppkg_v1/pubmedbert_s{42,43,44}_cs/best.pt`, `prismlink_lite/out/ranks/suppkg_v1__FuseLinkerV2_pubmedbert__s{42,43,44}_cs.npz`

**Interfaces:**
- Produces: checkpoint tag `_cs` cho SuppKG, để Task 4 nạp bằng `load_lite`. Đặt tên trùng quy ước của KEGG/Het đã có.

- [ ] **Bước 1: Chạy 3 hạt giống**

```bash
cd /home/anhlq/Documents/2026-ltt
for s in 42 43 44; do
  PYTHONPATH=. FuseLinker2026/.venv/bin/python -m prismlink_lite.train --data suppkg_v1 \
    --encoder pubmedbert --seed $s --cold_batch_cap 32 --eval_batch_size 128 \
    --stage1b_epochs 0 --lambda_align 0 --use_appnp 0 --use_knn_hom 0 --use_slot 0 \
    --simple_proj 1 --channels 2,5,8,9,10 --save_ranks 1 --save_checkpoint 1 --tag _cs \
    > prismlink_lite/out/logs/suppkg_v1_pubmedbert_s${s}_cs.log 2>&1
done
```

- [ ] **Bước 2: Đối chiếu với benchmark đã công bố**

```bash
grep -h "c4_overall" prismlink_lite/out/logs/suppkg_v1_pubmedbert_s4{2,3,4}_cs.log
ls prismlink_lite/runs/suppkg_v1/pubmedbert_s4*_cs/best.pt
```

Kỳ vọng: MRR trung bình 3 hạt ≈ 0,1099 (±0,002 so với `summary_lite.md`); 3 tệp `best.pt` tồn tại.

---

### Task 4: AUC / ROC / PR / AURC

**Files:**
- Create: `prismlink_lite/eval_auc_aurc.py`
- Output: `prismlink_lite/results/auc_aurc_lite.json`

**Interfaces:**
- Consumes: `case-study/lite_cs/scripts/common.py` → `KGView(ds)`, `load_lite(kv, ckpt_path)`, `make_lite(model)`; `fuselinker_moe/eval_auc_aurc.py` → `compute_aurc_metrics(conf, ranks)` (tái dùng nguyên, đừng viết lại); `baselines_kge/out/ranks/*.npz` cho `AUC_rank` của baseline.
- Produces: `auc_aurc_lite.json` dạng `{"<ds>": {"<model>": {"auc_rank","roc_prob","pr_1to1","pr_1to100","aurc10_msp","e_aurc10","aurc_mrr","aurc10_margin"}}}`, khóa `<model>` ∈ {`lite`, `decoder_only`, `struct_only`, tên 3 KGE đứng đầu}.

- [ ] **Bước 1: Viết script với 3 biến thể tách hậu nghiệm**

Hàm `branch_scores(model, ctx, q_e, q_r, mode)` với `mode ∈ {"full","decoder","struct"}`:
`"decoder"` = `model.score_all(...)` (blend 0), `"struct"` = `model.pairwise_scorer(...)` đứng một mình, `"full"` = `score_all + blend * pairwise`. Dùng **cùng một checkpoint**, không huấn luyện lại.

`AUC_rank` tính từ hạng: `mean((num_candidates − rank) / (num_candidates − 1))`. Độ tin cậy: MSP = softmax lớn nhất, margin = hiệu hai điểm cao nhất. `PR_1:100` lấy 1 dương : 100 âm ngẫu nhiên, seed cố định 42.

- [ ] **Bước 2: Chạy trên 3 bộ dữ liệu × 3 hạt giống**

```bash
cd /home/anhlq/Documents/2026-ltt && PYTHONPATH=. FuseLinker2026/.venv/bin/python prismlink_lite/eval_auc_aurc.py \
  --datasets kegg50k,hetionet_aligned,suppkg_v1 --seeds 42,43,44 --out prismlink_lite/results/auc_aurc_lite.json
```

- [ ] **Bước 3: Kiểm chứng tính nhất quán**

Kỳ vọng: `AUC_rank` của `lite` trên KEGG > 0,99 và cao hơn cả 3 KGE; `lite` ≥ cả `decoder_only` lẫn `struct_only` ở `AUC_rank` trên cả 3 bộ (nếu không, nêu thẳng trong paper thay vì giấu).

- [ ] **Bước 4: Commit**

```bash
git add -- prismlink_lite/eval_auc_aurc.py prismlink_lite/results/auc_aurc_lite.json
git commit -m "prismlink_lite: AUC/PR/AURC selective-prediction evaluation" -- prismlink_lite/eval_auc_aurc.py prismlink_lite/results/auc_aurc_lite.json
```

---

### Task 5: Phân tích C2–C7

**Files:**
- Create: `prismlink_lite/analyze.py`
- Output: `prismlink_lite/results/analysis_lite.md`, `prismlink_lite/results/analysis_lite.json`

**Interfaces:**
- Consumes: `load_lite`; `NeuralMetapathScorer.channel_weights()` (trả vector theo `active_channels`, 5 phần tử ở cấu hình triển khai); file hạng `prismlink_lite/out/ranks/*_cs.npz`; log benchmark trong `prismlink_lite/out/logs/*_lite.log`.
- Produces: `analysis_lite.json` với khóa `per_relation`, `channel_weights`, `blend_sweep`, `param_count`, `cold_slices`, `degree_strata`.

- [ ] **Bước 1: C3 — trọng số 5 kênh mỗi bộ dữ liệu**

Nạp checkpoint `_cs`, đọc `channel_weights()`, chuẩn hóa về tổng 1, gắn nhãn `ppr_sym_ge2 / aa_2hop / rel_3hop_collab / sim_q / sim_a`.

- [ ] **Bước 2: C4 — quét β trên valid và test**

Với lưới `(0.20, 0.40, 0.65, 0.90, 1.25, 1.65, 2.15, 2.75)`, tính MRR trên **cả valid và test** từ checkpoint. Mục đích: cho thấy cực đại hai đường trùng nhau ⇒ không quá khớp valid.

- [ ] **Bước 3: C2 — phân tầng theo quan hệ**

Từ file hạng + cột quan hệ của test: MRR và `AUC_rank` mỗi quan hệ, kèm số truy vấn và tỉ lệ. Hetionet 13 quan hệ, KEGG50k 10.

- [ ] **Bước 4: C5 — đếm tham số và thời gian**

`sum(p.numel() for p in model.parameters() if p.requires_grad)` cho Lite ở cả 4 bộ dữ liệu; thời gian lấy từ dòng `time=` trong log. Đối chiếu con số đã công bố của FL-MoE (9,32–34,05 triệu).

- [ ] **Bước 5: C6/C7 — trích từ log sẵn có**

Phân tích `c1/c2/c3`, `c2:q_new`, `c2:ans_new` và `degree MRR` từ `prismlink_lite/out/logs/*_lite.log` bằng regex; không chạy lại gì.

- [ ] **Bước 6: Chạy và kiểm**

```bash
cd /home/anhlq/Documents/2026-ltt && PYTHONPATH=. FuseLinker2026/.venv/bin/python prismlink_lite/analyze.py
```

Kỳ vọng: `analysis_lite.md` có đủ 6 mục; `cold_slices` cho KEGG hiển thị `–` (KEGG không có lát lạnh), Het `c2q=0,2020 / c2a=0,0009` khớp log.

- [ ] **Bước 7: Commit**

```bash
git add -- prismlink_lite/analyze.py prismlink_lite/results/analysis_lite.md prismlink_lite/results/analysis_lite.json
git commit -m "prismlink_lite: channel-weight, per-relation, blend-sweep and parameter analyses" -- prismlink_lite/analyze.py prismlink_lite/results/analysis_lite.md prismlink_lite/results/analysis_lite.json
```

---

### Task 6: Khung paper dựng được PDF

**Files:**
- Create: `paper/prismlink_lite_vi/main.tex`, `paper/prismlink_lite_vi/sections/0{1..7}_*.tex`, `.gitignore`

**Interfaces:**
- Consumes: preamble của `paper/fuselinker_moe_vi/main.tex` (fontspec, geometry, booktabs, tcolorbox `keybox`/`notebox`, pgfplots, màu `accent`/`flpp`/`klar`/`pop`/`ppr`/`okgreen`, `\renewcommand{\figurename}{Hình}`).
- Produces: khung biên dịch được, các mục còn rỗng có `\TODO`.

- [ ] **Bước 1: Sao khuôn preamble**

Chép preamble, đổi `\newcommand{\FLmoe}` → `\newcommand{\PLlite}{PrismLink-Lite}`, đổi tiêu đề chạy ở `\fancyhead[L]`, đổi `\hypersetup{pdftitle=...}`.

- [ ] **Bước 2: Tạo 7 tệp mục rỗng và `\input` từ `main.tex`**

- [ ] **Bước 3: Dựng thử**

```bash
cd /home/anhlq/Documents/2026-ltt/paper/prismlink_lite_vi && xelatex -interaction=nonstopmode main.tex >/dev/null 2>&1; echo "exit=$?"; ls -la main.pdf
```

Kỳ vọng: `main.pdf` tồn tại.

- [ ] **Bước 4: Commit**

---

### Task 7: Viết nội dung paper

**Files:**
- Modify: mọi tệp trong `paper/prismlink_lite_vi/sections/`
- Create: `paper/prismlink_lite_vi/sections/fig_*.tex`

**Interfaces:**
- Consumes: `prismlink_lite/results/{summary_lite.md,ablation_lite.md,auc_aurc_lite.json,analysis_lite.md}`; `fuselinker_v2/TONG_HOP_FL_V2.md` (số PrismLink + 10 KGE/GNN + KLaR + Pop); `paper/fuselinker_moe_vi/main.tex` (số FL-MoE); `case-study/lite_cs/{KET_QUA.md,BAO_CAO_SAU.md}` (CS#9/#10).

- [ ] **Bước 1: Mục 3 — phương pháp + bảng "đã cắt gì khỏi PrismLink"**

7 mô-đun đã bỏ (Stage-1B, `L_align`, APPNP, kNN-homolog, slot head, projector đầy đủ, 6/11 kênh), mỗi dòng kèm Δ MRR lấy từ `ablation_lite.md` nếu có.

- [ ] **Bước 2: Mục 4 — bảng chính + lát lạnh + ablation + AUC/AURC**

8 bảng/hình theo mục 9 của spec. Mọi con số lấy từ tệp kết quả, không gõ tay từ trí nhớ.

- [ ] **Bước 3: Mục 4b — case study #9 và #10**

Nêu rõ CS#10 trượt tiêu chí C2 tiền đăng ký (n=74, hạng 2/10 sau `nncopy`).

- [ ] **Bước 4: Mục 1, 2, 5, 7 — mở đầu, liên quan, bàn luận, phụ lục**

Mục 5 phải chứa đủ 4 điểm yếu ở Global Constraints. Phụ lục chứa bảng bỏ-một-kênh.

- [ ] **Bước 5: Tóm tắt toàn trang (Mục tiêu / Phương pháp / Kết quả / Kết luận)**

Viết sau cùng, khi mọi số đã chốt.

- [ ] **Bước 6: Dựng và soát số**

```bash
cd /home/anhlq/Documents/2026-ltt/paper/prismlink_lite_vi && xelatex -interaction=nonstopmode main.tex >/dev/null && xelatex -interaction=nonstopmode main.tex >/dev/null; echo "exit=$?"
grep -c "TODO" sections/*.tex
```

Kỳ vọng: dựng xong, `0` chỗ `TODO`. Rà từng số trong bảng chính đối chiếu tệp nguồn.

- [ ] **Bước 7: Commit**
