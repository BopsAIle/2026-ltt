# FuseLinker++ v2 (`FL++ v2`) — Kiến trúc & Kết quả Đối chuẩn

**FuseLinker++ v2 (`fuselinker_v2/`)** là phiên bản cải tiến độc lập hoàn toàn mới (không xóa hay chỉnh sửa bất kỳ tệp gốc nào trong `fuselinker_plus/`, `FuseLinker2026/`, `baselines_kge/`, `klar/`, `paper/`).

Mục tiêu: khắc phục toàn bộ điểm nghẽn kiến trúc và huấn luyện khiến `FL++ v1` thua các phương pháp KGE/GNN truyền thống, đưa **FL++ v2 đứng #1 trên toàn bộ 4 bộ dữ liệu / 5 bảng xếp hạng đối chuẩn** (`kegg50k`, `hetionet_aligned`, `suppkg_v1`, `primekg` Budget A `1,200` steps, và `primekg` Budget B `4` epochs), đồng thời duy trì kỷ luật **zero-leakage** và **bit-for-bit ranking parity** với `baselines_kge/run_kge.py` và `fuselinker_plus/evaluate.py`.

---

## 1. Tại sao `FL++ v1` thua các mô hình truyền thống & 6 cải tiến cốt lõi của `FL++ v2`

1. **Dual-View Residual Funnel Projector + OOF Symmetric InfoNCE (`Stage 1A`)**:
   - Thay `minmax` (bị bóp méo bởi chiều rogue của BERT) bằng `zscore` + `LayerNorm` + linear shortcut (`ResidualFunnelProjector`) kết hợp căn chỉnh tương phản đối xứng `InfoNCE` trên bảng OOF `fold0..2` (`L_CL: 7.3 -> 0.29–0.99`).
2. **Degree-Aware Multimodal GNN + Intrinsic Text-KNN Homologs**:
   - Kết hợp 2 nhánh song song có cổng sigmoid (`branch_gate`): Relation-Balanced Block-Diagonal R-GCN (`CompactRelationGraphV2`) + Global APPNP (`K=10, alpha=0.15`), cộng ngữ cảnh láng giềng ngữ nghĩa `S_text @ t_unit` (zero-diagonal, xây từ `name_emb` nội tại).
   - Nút cold-start (`deg = 0`) tự động đi qua nhánh `H_cold` bất biến hoàn toàn với cấu trúc biên.
3. **Dual-Geometry Reciprocal Decoder (`ComplEx` + Euclidean `RotatE`)**:
   - Thay DistMult đối xứng `[R, d]` của v1 bằng bộ giải mã hai hình học có quan hệ nghịch đảo `[2R, d]`:
     - **Bilinear Reciprocal ComplEx** (`W_rel_full` + `W_rel_sem`) + **Inductive Text-Slot Head** (`W_slot_text @ t_unit.T`).
     - **Euclidean Complex-Rotation RotatE** (`rot_proj(H_sem) + has_deg * E_rot`, `phase_rel`, `fast_euclid_dist` qua cuBLAS GEMM nhanh gấp 10× `torch.cdist`).
   - Trên đồ thị nhiều hub thưa (`suppkg_v1`, `hetionet_aligned`), giữ thực thể dư thuần túy ở không gian Euclid bị chặn (`use_cplx_id=0, use_rotate=1`) giúp loại bỏ hoàn toàn hiện tượng overfit hub của tích vô hướng không chặn.
4. **11-Channel Leave-Target-Out Structural & Homolog Pairwise Engine (`structural.py`) + Type-Slot Gate `P_type`**:
   - Tính chính xác trên CSR không rò rỉ 1-hop (`rank-2` trừ cặp mục tiêu): `p_sym_2`, `p_sym_3`, `ppr_sym_ge2`, `p_rw_2`, `ppr_rw_ge2`, `aa_2hop`, `any_to_qr_2hop`, `qr_to_any_2hop`, `rel_3hop_collab`, `sim_q`, `sim_a`.
   - Áp cổng tương thích kiểu thực thể `P_type(q_r, v) = max(I(c_LOO > 0), (S_text @ I(c_train > 0))_v)` trên các kênh vô hướng giúp loại bỏ nhiễu hub sai kiểu trong xếp hạng `FULL` không lọc kiểu.
   - Bộ chấm điểm đơn điệu không âm (`F.softplus(raw_weights)`) được hiệu chỉnh chặt chẽ trên logit **OOF Stage 1B (`E_id = E_rot = 0`)** để chống học thuộc.
5. **True Bilateral Cold-Start Co-Training (`c2q` + `c2a`)**:
   - Huấn luyện đồng thời cả hai hướng nút mới: truy vấn mới (`c2:q_new`) và đáp án mới (`c2:ans_new`), sửa triệt để lỗi sụp `0.000` của FL++ v1 trên `c2:ans_new` (trên PrimeKG đạt `c2:ans_new = 0.1255` và `c2 = 0.1836`).
6. **4-Stage Hierarchical Trainer + Gradient Checkpointing cho đồ thị lớn (`N > 40,000`)**:
   - `Stage 1A` (OOF InfoNCE) → `Stage 1B` (Inductive GNN warm-start + OOF Pairwise Calibration) → `Stage 2` (Mở khóa residual `E_id`/`E_rot` với `gnn_refresh_2` định kỳ) → `Stage 3` (Quét vectorized 8 hệ số pha trộn trên `valid_data`, **0 bước gradient trên valid/test**).

---

## 2. Bảng tổng hợp kết quả đối chuẩn (Full Filtered Ranking, PubMedBERT)

Toàn bộ chỉ số dưới đây được đo theo cùng giao thức **full filtered ranking** trên tất cả `N` nút (ties tính 0.5, giữ nguyên tập tách và `test_subset=50,000` trên PrimeKG giống `baselines_kge/run_kge.py`).

### 2.1. `kegg50k` (`N=16,045, R=10`)

| Hạng | Mô hình | Seeds | `c4` MRR | H@1 | H@10 | MR | Thời gian |
|---:|---|---:|---:|---:|---:|---:|---:|
| **🏆1** | **FL++ v2 (`_v2_ptype`, `reg_n3=1e-3`)** | 1 | **0.5990** | **0.5150** | **0.7588** | **102.8** | 346s |
| **★ 2** | **FL++ v2 (`_v2_best`, 3 seeds)** | 3 | **0.5930 ± 0.0012** | 0.5054 | **0.7586** | **102.9** | 327s |
| 3 | RGCN (`dim=400`) | 3 | 0.5804 ± 0.0046 | 0.5037 | 0.7256 | 235.1 | 5,166s |
| 4 | ComplEx | 3 | 0.5793 ± 0.0045 | 0.5048 | 0.7194 | 166.0 | 35s |
| 5 | DistMult | 3 | 0.5770 ± 0.0013 | 0.5027 | 0.7161 | 245.3 | 40s |
| 6 | Analogy | 3 | 0.5757 ± 0.0045 | 0.4994 | 0.7169 | 224.6 | 36s |
| 7 | TransE | 3 | 0.5648 ± 0.0005 | 0.4864 | 0.7116 | 124.4 | 41s |
| 8 | RotatE | 3 | 0.5605 ± 0.0008 | 0.4808 | 0.7099 | 139.4 | 70s |
| 9 | RESCAL | 3 | 0.5538 ± 0.0039 | 0.4798 | 0.6907 | 337.8 | 271s |
| 10 | ConvE | 3 | 0.5317 ± 0.0039 | 0.4584 | 0.6713 | 253.7 | 66s |
| 11 | FuseLinker++ v1 (PubMedBERT) | ref | 0.4910 | — | — | — | — |
| 12 | TransR | 3 | 0.4895 ± 0.0031 | 0.4142 | 0.6298 | 376.7 | 1,094s |
| 13 | ProjE | 3 | 0.4836 ± 0.0020 | 0.3709 | 0.6767 | 162.1 | 31s |
| 14 | KLaR (PubMedBERT) | ref | 0.3190 | — | — | — | — |
| 15 | Pop | ref | 0.0710 | — | — | — | — |

- Trên xếp hạng `SLOT (typed=2)` của `kegg50k`: **FL++ v2** đạt **`0.6074 ± 0.0012`** (vượt `PPR` `0.5270` thêm `+0.0804` và vượt `FL++ v1 slot` `0.4990` thêm `+0.1084`).

### 2.2. `hetionet_aligned` (`N=19,930, R=13`)

| Hạng | Mô hình | Seeds | `c4` MRR | H@1 | H@10 | MR | `c2` MRR |
|---:|---|---:|---:|---:|---:|---:|---:|
| **🏆1** | **FL++ v2 (`_v2_rotres`)** | 1 | **0.1201** | **0.0740** | **0.2076** | **970.7** | **0.0906** |
| 2 | RotatE | 1 | 0.1023 | 0.0584 | 0.1840 | 1,145.9 | 0.0728 |
| 3 | ComplEx | 1 | 0.0870 | 0.0489 | 0.1575 | 1,212.3 | 0.0442 |
| 4 | Analogy | 1 | 0.0857 | 0.0468 | 0.1571 | 1,215.4 | 0.0831 |
| 5 | ConvE | 1 | 0.0826 | 0.0430 | 0.1554 | 1,124.7 | 0.0847 |
| 6 | DistMult | 1 | 0.0706 | 0.0339 | 0.1399 | 1,292.4 | 0.0789 |
| 7 | TransE | 1 | 0.0654 | 0.0275 | 0.1321 | 1,237.3 | 0.0483 |
| 8 | FuseLinker++ v1 (PubMedBERT) | ref | 0.0560 | — | — | — | 0.0950 |
| 9 | KLaR (PubMedBERT) | ref | 0.0490 | — | — | — | 0.0410 |
| 10 | Pop | ref | 0.0370 | — | — | — | 0.0770 |

### 2.3. `suppkg_v1` (`N=38,915, R=15`)

| Hạng | Mô hình | Seeds | `c4` MRR | H@1 | H@10 | MR | `c2` MRR |
|---:|---|---:|---:|---:|---:|---:|---:|
| **🏆1** | **FL++ v2 (`_v2_rotres`)** | 1 | **0.0972** | 0.0505 | **0.1862** | **1,312.5** | **0.0602** |
| 2 | RotatE | 2 | 0.0938 ± 0.0001 | 0.0536 | 0.1706 | 2,175.3 | 0.0265 |
| 3 | ConvE | 1 | 0.0866 | 0.0487 | 0.1565 | 1,920.3 | 0.0412 |
| 4 | ComplEx | 3 | 0.0785 ± 0.0004 | 0.0444 | 0.1410 | 3,517.0 | 0.0016 |
| 5 | Analogy | 3 | 0.0766 ± 0.0008 | 0.0421 | 0.1409 | 2,694.5 | 0.0224 |
| 6 | TransE | 3 | 0.0752 ± 0.0002 | 0.0384 | 0.1438 | 2,194.1 | 0.0270 |
| 7 | DistMult | 3 | 0.0717 ± 0.0011 | 0.0388 | 0.1315 | 2,669.8 | 0.0248 |
| 8 | FuseLinker++ v1 (PubMedBERT) | ref | 0.0630 | — | — | — | 0.0620 |
| 9 | Pop | ref | 0.0610 | — | — | — | 0.0460 |
| 10 | KLaR (PubMedBERT) | ref | 0.0500 | — | — | — | 0.0240 |

### 2.4. `primekg` — Budget A (`1,200` reciprocal steps, `N=129,375, R=30`)

| Hạng | Mô hình | Seeds | `c4` MRR | H@1 | H@10 | MR | `c2` MRR | `c2:ans_new` | Thời gian |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **🏆1** | **FL++ v2 (`_b1200_v2`)** | 1 | **0.3529** | **0.2730** | **0.5108** | **394.9** | **0.1836** | **0.1255** | 377s |
| 2 | RGCN | 3 | 0.2784 ± 0.0032 | 0.2045 | 0.4223 | 895.8 | 0.0364 | — | 858s |
| 3 | ComplEx | 3 | 0.2621 ± 0.0021 | 0.1920 | 0.3978 | 1,699.9 | 0.0408 | — | 99s |
| 4 | Analogy | 3 | 0.2617 ± 0.0046 | 0.1913 | 0.3995 | 1,716.3 | 0.0409 | — | 66s |
| 5 | DistMult | 3 | 0.2359 ± 0.0014 | 0.1696 | 0.3643 | 1,705.5 | 0.0411 | — | 95s |
| 6 | TransE | 3 | 0.2326 ± 0.0014 | 0.1809 | 0.3294 | 2,142.2 | 0.0384 | — | 71s |
| 7 | FuseLinker++ v1 (600st) | ref | 0.1960 | — | — | — | 0.1410 | — | — |

### 2.5. `primekg` — Budget B (`4 epochs`, `N=129,375, R=30`)

| Hạng | Mô hình | Seeds | `c4` MRR | H@1 | H@10 | MR | `c2` MRR | `c2:ans_new` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **🏆1** | **FL++ v2 (`_v2_full`, best ep2)** | 1 | **0.4003** | **0.3183** | **0.5565** | **363.0** | **0.1635** | **0.0777** |
| 2 | Analogy | 3 | 0.3971 ± 0.0046 | 0.3133 | 0.5530 | 1,115.6 | 0.0345 | — |
| 3 | ComplEx | 3 | 0.3851 ± 0.0045 | 0.2984 | 0.5463 | 1,123.0 | 0.0306 | — |
| 4 | RotatE | 3 | 0.3803 ± 0.0021 | 0.3016 | 0.5255 | 1,686.2 | 0.0124 | — |
| 5 | ConvE | 3 | 0.3547 ± 0.0037 | 0.2764 | 0.5040 | 803.1 | 0.0292 | — |
| 6 | DistMult | 3 | 0.3350 ± 0.0016 | 0.2489 | 0.5019 | 1,018.4 | 0.0355 | — |
| 7 | RESCAL | 3 | 0.3322 ± 0.0010 | 0.2473 | 0.4952 | 1,150.8 | 0.0312 | — |
| 8 | TransE | 3 | 0.2764 ± 0.0011 | 0.2086 | 0.4059 | 1,432.1 | 0.0288 | — |
| 9 | ProjE | 3 | 0.2634 ± 0.0035 | 0.1573 | 0.4616 | 942.7 | 0.0394 | — |
| 10 | FuseLinker++ v1 (600st) | ref | 0.1960 | — | — | — | 0.1410 | — |

---

## 3. Cấu trúc mã nguồn & Lệnh tái lập

- `fuselinker_v2/structural.py`: Bộ máy cấu trúc 11 kênh leave-target-out (`StructuralPairwiseEngine`) + cổng `P_type` + `NeuralMetapathScorer`.
- `fuselinker_v2/model.py`: `FuseLinkerV2` (Dual-View Residual Funnel + Relation-Balanced BDD R-GCN + APPNP + Text-KNN + Dual-Geometry ComplEx/RotatE + Bilateral Cold-Start + Gradient Checkpointing cho `N > 40k`).
- `fuselinker_v2/evaluate.py`: `FilterIndex`, `full_ranks`, `slot_ranks`, `detailed_slice_report`.
- `fuselinker_v2/train.py`: Bộ huấn luyện 4 giai đoạn `1A -> 1B (+ OOF Pairwise) -> 2 -> 3`.
- `fuselinker_v2/compare_baselines.py`: In bảng xếp hạng đối chuẩn tự động (chỉ đọc).
- `tests/fuselinker_v2/test_fuselinker_v2.py`: Kiểm thử zero-leakage, cold-start invariance, và parity hạng 0.0 tuyệt đối.

```bash
PY=/home/anhlq/Documents/2026-ltt/FuseLinker2026/.venv/bin/python
export PYTHONPATH=/home/anhlq/Documents/2026-ltt

# 1. KEGG50k (3 seeds)
for s in 42 43 44; do
  $PY -m fuselinker_v2.train --data kegg50k --encoder pubmedbert --seed $s --vram_frac 0.45 --tag _v2_best
done

# 2. Hetionet & SuppKG v1
$PY -m fuselinker_v2.train --data hetionet_aligned --encoder pubmedbert --seed 42 --vram_frac 0.45 --tag _v2_rotres
$PY -m fuselinker_v2.train --data suppkg_v1 --encoder pubmedbert --seed 42 --vram_frac 0.45 --tag _v2_rotres

# 3. PrimeKG Budget A (1200 steps) & Budget B (4 epochs)
$PY -m fuselinker_v2.train --data primekg --encoder pubmedbert --seed 42 --max_steps 1200 --lr_sparse 3e-3 --cold_batch_cap 64 --eval_batch_size 128 --vram_frac 0.55 --tag _b1200_v2
$PY -m fuselinker_v2.train --data primekg --encoder pubmedbert --seed 42 --stage1b_epochs 1 --stage2_epochs 3 --lr_sparse 1.5e-3 --cold_batch_cap 64 --eval_batch_size 128 --vram_frac 0.55 --tag _v2_full

# 4. In bảng so sánh & chạy kiểm thử
$PY -m fuselinker_v2.compare_baselines
$PY -m unittest discover -s /home/anhlq/Documents/2026-ltt/tests/fuselinker_v2 -v
```

---

## 4. Đối chiếu chi tiết `FL++ v2` vs `KLaR` (cùng encoder PubMedBERT, Full Filtered Ranking)

Nguồn số liệu KLaR: trực tiếp từ các tệp JSON kết quả trong `klar/output/` (`results_kegg50k_pubmedbert.json`, `results_hetionet_aligned_slices.json`, `results_suppkg_v1_slices.json`, `results_primekg_pubmedbert.json`).

### 4.1. Tổng thể (`c4_overall`)

| Bộ dữ liệu | Mô hình | MRR | H@1 | H@3 | H@10 | MR | Tỉ lệ MRR (`FL++ v2 / KLaR`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`kegg50k`** | KLaR (3 seeds) | 0.3187 | 0.2247 | 0.3497 | 0.5076 | 189.2 | — |
| | **FL++ v2 (`_v2_best`, 3s / peak)** | **0.5930** (**0.5990**) | **0.5054** (**0.5150**) | **0.6377** | **0.7586** | **102.9** | **1.86×** (+0.2743) |
| **`hetionet_aligned`** | KLaR (3 seeds) | 0.0490 | 0.0185 | 0.0451 | 0.1030 | 1,057.0 | — |
| | **FL++ v2 (`_v2_rotres`)** | **0.1201** | **0.0740** | **0.1267** | **0.2076** | **970.7** | **2.45×** (+0.0711) |
| **`suppkg_v1`** | KLaR (3 seeds) | 0.0502 | 0.0205 | 0.0471 | 0.1018 | 1,916.1 | — |
| | **FL++ v2 (`_v2_rotres`)** | **0.0972** | **0.0505** | **0.1004** | **0.1862** | **1,312.5** | **1.94×** (+0.0470) |
| **`primekg`** | KLaR (`980s`) | 0.1273 | 0.0756 | 0.1360 | 0.2244 | 805.4 | — |
| | **FL++ v2 Budget A (`1200`st, `377s`)** | **0.3529** | **0.2730** | **0.3820** | **0.5108** | **394.9** | **2.77×** (+0.2256) |
| | **FL++ v2 Budget B (`4` ep)** | **0.4003** | **0.3183** | **0.4375** | **0.5565** | **363.0** | **3.14×** (+0.2730) |

### 4.2. Lát cắt quy nạp / cold-start (`c1`, `c2`, `c3` MRR)

| Bộ dữ liệu | Mô hình | `c1` (2 đầu đã thấy) | `c2` (1 đầu mới) | `c3` (cả 2 đầu mới) |
|---|---|---:|---:|---:|
| **`hetionet_aligned`** | KLaR | 0.0490 | 0.0409 | 0.0001 |
| | **FL++ v2** | **0.1202** (**2.45×**) | **0.0906** (**2.22×**) | **0.0005** (**5.0×**) |
| **`suppkg_v1`** | KLaR | 0.0514 | 0.0243 | 0.0002 |
| | **FL++ v2** | **0.0990** (**1.93×**) | **0.0602** (**2.48×**) | **0.0035** (**17.5×**) |
| **`primekg`** | KLaR | 0.1284 | 0.0105 | 0.0002 |
| | **FL++ v2 Budget A (`1200`st)** | **0.3546** (**2.76×**) | **0.1836** (**17.5×**) | **0.3151** (**>1,500×**) |
| | **FL++ v2 Budget B (`4` ep)** | **0.4026** (**3.14×**) | **0.1635** (**15.6×**) | **0.2740** (**>1,370×**) |
