# Kế hoạch Chạy Bù & Chuẩn hóa Thí nghiệm trên Server A100

Tài liệu này liệt kê toàn bộ các thí nghiệm cần chạy bổ sung trên GPU A100 (40GB / 80GB) nhằm khắc phục các điểm **chưa công bằng / chưa đồng nhất** do giới hạn phần cứng (1 GPU RTX 4090 24GB dùng chung) trước đây.

> **Lưu ý chung khi chạy trên A100:**
> - Với `fuselinker_v2` và `prismlink_lite`, **luôn truyền `--vram_frac 0`** (mặc định code đang khóa `0.45` cho GPU dùng chung).
> - Đặt biến môi trường trước khi chạy:
>   ```bash
>   export PYTHONPATH="/path/to/2026-ltt"
>   export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
>   ```
> - Nếu chạy song song nhiều tiến trình trên 1 máy nhiều GPU, dùng `CUDA_VISIBLE_DEVICES=<id>`.

---

## 0. Chuẩn bị môi trường & dữ liệu trên A100

1. **Clone repo & cài môi trường Python:**
   ```bash
   git clone <GITHUB_REPO_URL> 2026-ltt
   cd 2026-ltt
   python3 -m venv .venv && source .venv/bin/activate
   # Cài PyTorch phù hợp CUDA của A100 + requirements
   ```
2. **Tải dữ liệu & embeddings từ Google Drive** (theo hướng dẫn trong `CLAUDE.md`, folder ID `1d0OS95uGplf34aMMl4jqAek37Ps0swJs`):
   ```bash
   ID=1d0OS95uGplf34aMMl4jqAek37Ps0swJs
   rclone copy gdrive:FuseLinker2026/fuselinker FuseLinker2026/fuselinker --drive-root-folder-id $ID -P
   # Nếu chạy lại KLaR:
   rclone copy gdrive:klar/data klar/data --drive-root-folder-id $ID -P
   ```

---

## Tổng quan các điểm bất công bằng cần khắc phục

| Hạng mục | Thực trạng hiện tại (RTX 4090) | Mục tiêu chuẩn hóa (A100) |
|---|---|---|
| **Kiến trúc PrimeKG** | `rgcn_layers=1`, `dim=256`, `num_bases=16`, `gnn_refresh=64–128` | Nâng lên `rgcn_layers=2`, `dim=384` (khớp Hetionet/SuppKG), `num_bases=24` |
| **Cờ kiến trúc theo dataset** | `use_cplx_id=1` (KEGG/PrimeKG) vs `0` (Hetionet/SuppKG) | Kiểm chứng cố định 1 kiến trúc xuyên suốt cả 4 KG |
| **Ngân sách PrimeKG** | Cắt ngắn `1.200` bước (KLaR chỉ `600` bước); Budget B (`4 epochs`) thiếu FL-MoE, Lite, RGCN, TransR | Chạy đủ **4 epochs** (hội tụ) cho mọi mô hình + khớp ngân sách cho KLaR |
| **Tập con đánh giá** | PrimeKG chỉ chấm `test_subset=50.000` (12,3% test); 3 bộ lớn chỉ chấm `valid_subset=5.000`; PrimeKG tắt `eval_slot` | Chấm **toàn bộ tập test (`--test_subset 0`)** và **toàn bộ valid (`--valid_subset 0`)** |
| **Số hạt giống (Seeds)** | PrimeKG hầu hết chỉ có **1 seed (`42`)**; Ablation FL-MoE & Lite (Hetionet) chỉ **1 seed** | Chạy đủ **3 seeds (`42, 43, 44`)** cho mọi cấu hình chính và ablation |
| **Baseline KGE/GNN** | ConvE bị ép `dim=200`; RGCN (Het/SuppKG) ép `dim=200, batch=8192`; PrimeKG ép `dim=200`; KEGG chỉ thử tới `dim=400` (vs `512`) | Mở rộng `dim` công bằng + chạy bù RGCN/TransR Budget B trên PrimeKG |
| **Phạm vi Ablation & AUC/AURC** | Ablation bỏ qua SuppKG & PrimeKG; AUC/AURC bỏ qua PrimeKG | Chạy đủ trên **cả 4 KG** với 3 seeds |

---

## P0. Chuẩn hóa thí nghiệm chính trên PrimeKG (Ưu tiên cao nhất)

Mục tiêu:
- Nâng kiến trúc PrimeKG lên **`rgcn_layers=2`, `dim=384`, `num_bases=24`** (không cắt còn 1 lớp như trước).
- Huấn luyện **đủ 4 epochs** (`--max_steps 0`, không cắt ở 1.200 bước).
- Đánh giá trên **toàn bộ tập test** (`--test_subset 0`, 405.018 cạnh) và **toàn bộ tập valid** (`--valid_subset 0`), bật `--eval_slot 1`.
- Chạy đủ **3 seeds (`42, 43, 44`) × 3 encoders (`pubmedbert, bert, flant5`)** và lưu checkpoint để phục vụ chấm AUC/AURC ở P3.

### P0.1. PrismLink (`fuselinker_v2`) trên PrimeKG — Full 4 epochs, 2-layer R-GCN, 3 seeds × 3 encoders
```bash
for enc in pubmedbert bert flant5; do
  for s in 42 43 44; do
    python -m fuselinker_v2.train \
      --data primekg --encoder "${enc}" --seed "${s}" \
      --rgcn_layers 2 --dim 384 --inter_dim 512 --num_bases 24 \
      --stage2_epochs 4 --max_steps 0 \
      --gnn_refresh_1b 16 --gnn_refresh_2 64 \
      --batch_size 2048 --chunk_size 512 --eval_batch_size 256 \
      --valid_subset 0 --test_subset 0 --eval_slot 1 \
      --vram_frac 0 --save_checkpoint 1 --save_ranks 1 \
      --tag _a100_2l_ep4_full
  done
done
```

### P0.2. FuseLinker-MoE (`fuselinker_moe`) trên PrimeKG — Full 4 epochs, 2-layer R-GCN, 3 seeds × 3 encoders
```bash
for enc in pubmedbert bert flant5; do
  for s in 42 43 44; do
    python -m fuselinker_moe.train \
      --data primekg --encoder "${enc}" --seed "${s}" \
      --rgcn_layers 2 --dim 384 --num_bases 24 \
      --epochs 4 --max_steps 0 \
      --gnn_refresh 32 --batch_size 2048 --chunk_size 256 --eval_batch_size 256 \
      --path_steps 140 --path_batch_size 128 \
      --valid_subset 0 --test_subset 0 \
      --vram_frac 0 \
      --save_ckpt "fuselinker_moe/out/ckpts/primekg_${enc}_s${s}_a100_2l_ep4.pt" \
      --tag _a100_2l_ep4_full
  done
done
```

### P0.3. PrismLink-Lite (`prismlink_lite`) trên PrimeKG — Full 4 epochs, 2-layer R-GCN, 3 seeds × 3 encoders
```bash
LITE="--stage1b_epochs 0 --lambda_align 0 --use_appnp 0 --use_knn_hom 0 --use_slot 0 --simple_proj 1 --channels 2,5,8,9,10"

for enc in pubmedbert bert flant5; do
  for s in 42 43 44; do
    python -m prismlink_lite.train ${LITE} \
      --data primekg --encoder "${enc}" --seed "${s}" \
      --rgcn_layers 2 --dim 384 --inter_dim 512 --num_bases 24 \
      --stage2_epochs 4 --max_steps 0 \
      --gnn_refresh_2 64 --batch_size 2048 --chunk_size 512 --eval_batch_size 256 \
      --lr_sparse 3e-3 --cold_batch_cap 128 \
      --valid_subset 0 --test_subset 0 --eval_slot 1 \
      --vram_frac 0 --save_checkpoint 1 --save_ranks 1 \
      --tag _a100_2l_ep4_full
  done
done
```

### P0.4. Chạy bù KLaR & FuseLinker (gốc) trên PrimeKG
- **KLaR** (`klar/scripts/run_primekg.py`): chạy khớp ngân sách với các mô hình trên (**1.200 bước** và **4 epochs**), đủ **3 seeds × 3 encoders**, chấm trên cùng tập test toàn bộ (`test_subset=0`).
- **FuseLinker (gốc)** (`FuseLinker2026/`): chạy bổ sung trên **PrimeKG** (3 seeds × 3 encoders) vì hiện tại bảng chính hoàn toàn chưa có số liệu FuseLinker gốc trên PrimeKG.

---

## P1. Chuẩn hóa 10 Baseline KGE/GNN (`baselines_kge`)

### P1.1. Chạy bù RGCN và TransR trên PrimeKG — Budget B (4 epochs, 3 seeds)
Trước đây 2 mô hình này bị bỏ qua trong `baselines_kge/run_grid.py` vì quá chậm trên RTX 4090. Chạy bổ sung với `dim=384` (khớp với P0) và `test_subset=0`:
```bash
for model in RGCN TransR; do
  for s in 42 43 44; do
    python -m baselines_kge.run_kge \
      --data primekg --model "${model}" --dim 384 --lr 3e-3 --reg 0.0 \
      --seed "${s}" --max_epochs 4 --eval_every 1 --patience 2 \
      --batch 2048 --valid_subset 0 --test_subset 0 \
      --save_ranks --tag _a100_d384_ep4_full
  done
done
```

### P1.2. Chạy lại 8 KGE còn lại trên PrimeKG — `dim=384`, 4 epochs, Full test (`test_subset=0`)
Trước đây toàn bộ 10 KGE trên PrimeKG bị khóa `dim=200` và `test_subset=50000`. Chạy lại ở `dim=384` để ngang dung lượng biểu diễn với P0:
```bash
for model in DistMult ComplEx Analogy TransE RotatE ProjE ConvE RESCAL; do
  for s in 42 43 44; do
    python -m baselines_kge.run_kge \
      --data primekg --model "${model}" --dim 384 --lr 3e-3 --reg 0.0 \
      --seed "${s}" --max_epochs 4 --eval_every 1 --patience 2 \
      --batch 2048 --valid_subset 0 --test_subset 0 \
      --save_ranks --tag _a100_d384_ep4_full
  done
done
```
*(Ghi chú: với `DistMult`, `ComplEx`, `Analogy`, `RESCAL`, có thể dò thêm `--reg 1e-2` và `--lr 1e-3` trên seed 42 rồi chạy seed 43, 44 theo cấu hình valid tốt nhất.)*

### P1.3. Gỡ giới hạn `dim` và `batch` bất công bằng trên KEGG50k, Hetionet, SuppKG
- **RGCN trên Hetionet & SuppKG:** trước đây bị ép `dim=200` và `batch=8192`. Chạy lại với `dim=400`, `batch=2048`, `valid_subset=0`:
  ```bash
  for ds in hetionet_aligned suppkg_v1; do
    for lr in 1e-3 3e-3; do
      python -m baselines_kge.run_kge \
        --data "${ds}" --model RGCN --dim 400 --lr "${lr}" --reg 0.0 \
        --seed 42 --batch 2048 --valid_subset 0 --save_ranks --tag _a100_d400_b2048
    done
    # Chọn lr tốt nhất trên valid rồi chạy thêm seed 43, 44
  done
  ```
- **ConvE trên KEGG50k, Hetionet, SuppKG:** trước đây luôn bị khóa `dim=200`. Chạy bổ sung `dim=400` (3 seeds).
- **Top KGE/GNN trên KEGG50k (`RGCN`, `ComplEx`, `DistMult`, `Analogy`, `RotatE`):** trước đây chỉ dò tối đa `dim=400`, thấp hơn `dim=512` của PrismLink/MoE/Lite. Chạy bổ sung `dim=512` (3 seeds):
  ```bash
  for model in RGCN ComplEx DistMult Analogy RotatE; do
    for s in 42 43 44; do
      python -m baselines_kge.run_kge \
        --data kegg50k --model "${model}" --dim 512 --lr 3e-3 --reg 1e-2 \
        --seed "${s}" --valid_subset 0 --save_ranks --tag _a100_d512
    done
  done
  ```

---

## P2. Thí nghiệm Kiến trúc Thống nhất Xuyên suốt 4 Bộ dữ liệu (Uniform Architecture Control)

Để trả lời triệt để phản biện *"kiến trúc đang tinh chỉnh cờ riêng cho từng bộ dữ liệu"* (như `use_cplx_id` bật trên KEGG/PrimeKG nhưng tắt trên Hetionet/SuppKG, `dim` đổi 512/384/256, `valid_subset` cắt 5.000):

Chạy **1 cấu hình duy nhất** (`rgcn_layers=2`, `dim=384`, `num_bases=24`, `valid_subset=0`, `test_subset=0`, cố định `use_cplx_id=1` và/hoặc `use_cplx_id=0`) trên **cả 4 KG × 3 seeds (`PubMedBERT`)**:

### P2.1. PrismLink-Lite — Cấu hình đồng nhất trên 4 KG
```bash
LITE="--stage1b_epochs 0 --lambda_align 0 --use_appnp 0 --use_knn_hom 0 --use_slot 0 --simple_proj 1 --channels 2,5,8,9,10"

for ds in kegg50k hetionet_aligned suppkg_v1 primekg; do
  for cplx_id in 0 1; do
    for s in 42 43 44; do
      python -m prismlink_lite.train ${LITE} \
        --data "${ds}" --encoder pubmedbert --seed "${s}" \
        --rgcn_layers 2 --dim 384 --inter_dim 512 --num_bases 24 \
        --use_cplx_id "${cplx_id}" \
        --valid_subset 0 --test_subset 0 --eval_slot 1 \
        --vram_frac 0 --save_checkpoint 0 --save_ranks 1 \
        --tag "_a100_uniform_cid${cplx_id}"
    done
  done
done
```

### P2.2. FuseLinker-MoE — Cấu hình đồng nhất trên 4 KG (`dim=384, rgcn_layers=2, num_bases=24`)
```bash
for ds in kegg50k hetionet_aligned suppkg_v1 primekg; do
  for s in 42 43 44; do
    python -m fuselinker_moe.train \
      --data "${ds}" --encoder pubmedbert --seed "${s}" \
      --rgcn_layers 2 --dim 384 --num_bases 24 \
      --valid_subset 0 --test_subset 0 --vram_frac 0 \
      --tag _a100_uniform
  done
done
```

---

## P3. Chạy đủ độ phủ Ablation, AUC/AURC và Case Studies

### P3.1. Ablation đủ 3 seeds & đủ 4 KG cho PrismLink-Lite
Hiện tại `prismlink_lite/run_ablation.sh` chỉ có KEGG50k (3 seeds), Hetionet (1 seed `42`), **thiếu hoàn toàn SuppKG và PrimeKG**, và leave-one-channel-out chỉ có KEGG50k seed 42.

```bash
LITE="--stage1b_epochs 0 --lambda_align 0 --use_appnp 0 --use_knn_hom 0 --use_slot 0 --simple_proj 1 --channels 2,5,8,9,10 --save_ranks 0 --save_checkpoint 0 --vram_frac 0"

declare -A ABL=(
  [nocal]="--pair_calib 0"
  [nognn]="--rgcn_layers 0"
  [nooof]="--use_oof_stage1 0"
  [nocold]="--lambda_cold_q 0 --lambda_cold_a 0"
  [notext]="--channels 2,5,8"
  [fixblend]="--fixed_blend 1.0"
  [noptype]="--use_ptype 0"
  [no1a]="--stage1a_steps 0"
  [nopair]="--use_struct_pairwise 0"
  [norotate]="--use_rotate 0"
  [noeid]="--use_e_id 0"
)

# 1) Bổ sung seed 43, 44 cho Hetionet
for v in "${!ABL[@]}"; do
  for s in 43 44; do
    python -m prismlink_lite.train ${LITE} --data hetionet_aligned --encoder pubmedbert --seed "${s}" ${ABL[$v]} --tag "_abl_${v}"
  done
done

# 2) Chạy mới toàn bộ ablation trên SuppKG (3 seeds) và PrimeKG (3 seeds, 2-layer R-GCN)
for v in "${!ABL[@]}"; do
  for s in 42 43 44; do
    python -m prismlink_lite.train ${LITE} --data suppkg_v1 --encoder pubmedbert --seed "${s}" ${ABL[$v]} --tag "_abl_${v}"
    python -m prismlink_lite.train ${LITE} --data primekg --encoder pubmedbert --seed "${s}" \
      --rgcn_layers 2 --dim 384 --num_bases 24 --stage2_epochs 4 --max_steps 0 \
      --valid_subset 0 --test_subset 0 ${ABL[$v]} --tag "_a100_abl_${v}"
  done
done

# 3) Leave-one-channel-out đủ 3 seeds trên cả 4 KG
declare -A CH=(
  [ch_no2]="--channels 5,8,9,10"
  [ch_no5]="--channels 2,8,9,10"
  [ch_no8]="--channels 2,5,9,10"
  [ch_no9]="--channels 2,5,8,10"
  [ch_no10]="--channels 2,5,8,9"
)
for ds in kegg50k hetionet_aligned suppkg_v1 primekg; do
  for v in "${!CH[@]}"; do
    for s in 42 43 44; do
      python -m prismlink_lite.train ${LITE} --data "${ds}" --encoder pubmedbert --seed "${s}" ${CH[$v]} --tag "_a100_abl_${v}"
    done
  done
done
```

### P3.2. Ablation đủ 3 seeds & đủ 4 KG cho FuseLinker-MoE
Hiện tại `fuselinker_moe/run_experiments.sh` chỉ chạy ablation ở **1 seed (`42`)** trên KEGG50k & Hetionet, **thiếu SuppKG và PrimeKG**.

```bash
declare -A MOE_ABL=(
  [no_path]="--use_path_expert 0"
  [no_path_cal]="--path_steps 0"
  [no_rotate]="--use_rotate_expert 0"
  [no_ind]="--use_ind_expert 0"
  [fixed_router]="--fixed_router 1"
  [no_oof]="--use_oof 0"
  [no_cold]="--lambda_cold 0.0"
  [no_gnn]="--rgcn_layers 0"
  [no_ptype]="--use_ptype 0"
  [no_hom_imp]="--homolog_impute 0"
)

# 1) Bổ sung seed 43, 44 cho KEGG50k & Hetionet
for ds in kegg50k hetionet_aligned; do
  for v in "${!MOE_ABL[@]}"; do
    for s in 43 44; do
      python -m fuselinker_moe.train --data "${ds}" --encoder pubmedbert --seed "${s}" ${MOE_ABL[$v]} --tag "_v4_abl_${v}"
    done
  done
done

# 2) Chạy mới trên SuppKG (3 seeds) & PrimeKG (3 seeds, 2-layer R-GCN)
for v in "${!MOE_ABL[@]}"; do
  for s in 42 43 44; do
    python -m fuselinker_moe.train --data suppkg_v1 --encoder pubmedbert --seed "${s}" ${MOE_ABL[$v]} --tag "_v4_abl_${v}"
    python -m fuselinker_moe.train --data primekg --encoder pubmedbert --seed "${s}" \
      --rgcn_layers 2 --dim 384 --num_bases 24 --epochs 4 --max_steps 0 \
      --valid_subset 0 --test_subset 0 ${MOE_ABL[$v]} --tag "_a100_abl_${v}"
  done
done
```

### P3.3. Đánh giá AUC / PR-AUC / AURC trên PrimeKG
Hiện tại cả `fuselinker_moe/eval_auc_aurc.py` lẫn `prismlink_lite/eval_auc_aurc.py` mới chỉ chấm 3 bộ nhỏ (`kegg50k`, `hetionet_aligned`, `suppkg_v1`). Sau khi có checkpoint từ P0.2 và P0.3:

```bash
# PrismLink-Lite AUC/AURC (bổ sung primekg, 3 seeds)
python -m prismlink_lite.eval_auc_aurc \
  --datasets primekg --seeds 42,43,44 --encoder pubmedbert \
  --batch_size 256 --out prismlink_lite/results/auc_aurc_primekg.json

# FuseLinker-MoE AUC/AURC (bổ sung primekg, 3 seeds)
python -m fuselinker_moe.eval_auc_aurc \
  --ckpts \
    fuselinker_moe/out/ckpts/primekg_pubmedbert_s42_a100_2l_ep4.pt \
    fuselinker_moe/out/ckpts/primekg_pubmedbert_s43_a100_2l_ep4.pt \
    fuselinker_moe/out/ckpts/primekg_pubmedbert_s44_a100_2l_ep4.pt \
  --batch_size 256 --out fuselinker_moe/results/auc_aurc_primekg.json
```

### P3.4. Mở rộng Case Studies (đa bộ mã hóa & cập nhật mô hình mới)
- Chạy bổ sung `BERT Base` và `Flan-T5 Base` cho các case study hiện chỉ mới chạy trên `PubMedBERT` (`case-study/kegg50k/`, `case-study/lite_cs/`, `fuselinker_moe/case_studies/`).
- Chạy lại các case study cũ (Hetionet post-2018, PrimeKG disease–gene) trên `PrismLink`, `FL-MoE`, `PrismLink-Lite` thay vì giữ kết quả từ phiên bản tiền nhiệm trước `PrismLink`.

---

## Checklist theo dõi tiến độ trên A100

- [ ] **P0.1** PrismLink trên PrimeKG (`rgcn_layers=2, dim=384`, 4 epochs, full test, 3 seeds × 3 encoders)
- [ ] **P0.2** FL-MoE trên PrimeKG (`rgcn_layers=2, dim=384`, 4 epochs, full test, 3 seeds × 3 encoders)
- [ ] **P0.3** PrismLink-Lite trên PrimeKG (`rgcn_layers=2, dim=384`, 4 epochs, full test, 3 seeds × 3 encoders)
- [ ] **P0.4** KLaR (1.200 bước & 4 epochs) + FuseLinker gốc trên PrimeKG (3 seeds × 3 encoders)
- [ ] **P1.1** Baseline RGCN & TransR trên PrimeKG Budget B (4 epochs, `dim=384`, full test, 3 seeds)
- [ ] **P1.2** 8 baseline KGE còn lại trên PrimeKG (`dim=384`, 4 epochs, full test, 3 seeds)
- [ ] **P1.3** Gỡ giới hạn `dim`/`batch` cho RGCN (Het/SuppKG), ConvE (`dim=400`), và top KGE trên KEGG50k (`dim=512`)
- [ ] **P2.1 & P2.2** Thí nghiệm kiến trúc đồng nhất (`rgcn_layers=2, dim=384`, cố định `use_cplx_id`, `valid_subset=0`) trên cả 4 KG
- [ ] **P3.1** Ablation PrismLink-Lite đủ 3 seeds trên Hetionet, SuppKG, PrimeKG + Leave-one-channel-out 4 KG
- [ ] **P3.2** Ablation FL-MoE đủ 3 seeds trên KEGG50k, Hetionet, SuppKG, PrimeKG
- [ ] **P3.3** Đánh giá AUC / PR-AUC / AURC trên PrimeKG (3 seeds) cho FL-MoE & PrismLink-Lite
- [ ] **P3.4** Mở rộng Case Studies sang `BERT` & `Flan-T5` và chạy lại các case study cũ
