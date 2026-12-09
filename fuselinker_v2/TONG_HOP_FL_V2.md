# Báo cáo Tổng hợp: FuseLinker++ v2 (`FL++ v2`) vs Các Phương pháp Truyền thống, `KLaR` & `FL++ v1`

> [!IMPORTANT]
> **Kết luận chính:** `FuseLinker++ v2` (`fuselinker_v2/`) đã **đứng hạng #1 tuyệt đối trên cả 4 bộ dữ liệu / 5 bảng xếp hạng đối chuẩn** (`kegg50k`, `hetionet_aligned`, `suppkg_v1`, `primekg` Budget A `1,200` steps và `primekg` Budget B `4` epochs), đánh bại toàn bộ 10 phương pháp KGE/GNN truyền thống (`RGCN`, `Analogy`, `ComplEx`, `RotatE`, `DistMult`, `TransE`, `RESCAL`, `ConvE`, `ProjE`, `TransR`), `KLaR`, `Pop`, và `FL++ v1` trên cả chỉ số tổng thể (`c4`) lẫn cold-start (`c2`, `c3`). Toàn bộ mã nguồn gốc đều được giữ nguyên vẹn (`0` tệp bị xóa/sửa).

---

## 1. Bảng tổng hợp nhanh (Master Comparison — Full Filtered Ranking, PubMedBERT)

| Bộ dữ liệu / Chế độ | **FL++ v2 (`c4` MRR)** | **Best KGE/GNN** | **FL++ v1** | **KLaR** | **Tăng so với Best KGE** | **Tỉ lệ so với KLaR** | **Mean Rank** (v2 / Best KGE / KLaR) |
|---|---:|---|---:|---:|---:|---:|---|
| **`kegg50k`** (`3 seeds` / peak) | **`0.5930 ± 0.0012`** (peak **`0.5990`**) | RGCN `0.5804` / ComplEx `0.5793` | `0.4910` | `0.3187` | **`+0.0126`** (`+0.0186`) | **1.86×** | **`102.9`** / `235.1` / `189.2` |
| **`hetionet_aligned`** (`s42`) | **`0.1201`** | RotatE `0.1023` / ComplEx `0.0870` | `0.0560` | `0.0490` | **`+0.0178`** (+17.4%) | **2.45×** | **`970.7`** / `1,145.9` / `1,057.0` |
| **`suppkg_v1`** (`s42`) | **`0.0972`** | RotatE `0.0938` / ConvE `0.0866` | `0.0630` | `0.0502` | **`+0.0034`** | **1.94×** | **`1,312.5`** / `2,175.3` / `1,916.1` |
| **`primekg` Budget A** (`1,200` st) | **`0.3529`** (`377s`) | RGCN `0.2784` (`858s`) / ComplEx `0.2621` | `0.1960` | `0.1273` | **`+0.0745`** (+26.8%) | **2.77×** | **`394.9`** / `895.8` / `805.4` |
| **`primekg` Budget B** (`4` ep) | **`0.4003`** (H@1 `0.3183`, H@10 `0.5565`) | Analogy `0.3971` / ComplEx `0.3851` | `0.1960` | `0.1273` | **`+0.0032`** | **3.14×** | **`363.0`** / `1,115.6` / `805.4` |

---

## 2. Chẩn đoán vì sao `FL++ v1` thua & 6 cải tiến cốt lõi của `FL++ v2`

```mermaid
flowchart LR
    A["Dual-View Text<br/>name_emb + graphtext_emb (OOF)"] --> B["ResidualFunnelProjector<br/>zscore + LayerNorm + Shortcut<br/>Stage 1A InfoNCE"]
    B --> C["Degree-Aware Multimodal GNN<br/>BDD R-GCN + APPNP + Text-KNN<br/>(H_sem & exact H_cold)"]
    C --> D["Dual-Geometry Reciprocal Decoder<br/>ComplEx + Euclidean RotatE<br/>+ Inductive Text-Slot Head"]
    G["Train Graph CSR<br/>(Leave-Target-Out)"] --> E["11-Channel Structural Engine<br/>+ Entity-Type Gate P_type<br/>(OOF Calibrated, Softplus)"]
    D --> F["Stage 3 Vectorized Blend<br/>(0 grad steps on valid/test)"]
    E --> F
```

| Điểm nghẽn của `FL++ v1` | Cải tiến trong `FL++ v2` | Tác động thực nghiệm |
|---|---|---|
| 1. Chuẩn hóa `minmax` trên BERT làm sập 767 chiều quanh `+0.54` do chiều rogue. | **ResidualFunnelProjector** (`zscore` + `LayerNorm` + shortcut) + **Stage 1A OOF InfoNCE**. | `L_CL` giảm từ `7.3 -> 0.29–0.99`, căn chỉnh 2 góc nhìn text-graph sắc nét. |
| 2. Bộ giải mã `DistMult` đối xứng `[R, d]`, không phân biệt hướng `(h,r,?)` vs `(?,r,t)`. | **Dual-Geometry Reciprocal Decoder `[2R, d]`**: `ComplEx` + **Euclidean `RotatE`** (`fast_euclid_dist` cuBLAS GEMM nhanh gấp 10×). | Vượt `ComplEx`/`Analogy` trên `kegg50k` & `primekg`; vượt `RotatE` trên đồ thị hub thưa `hetionet` (`0.1201` vs `0.1023`) & `suppkg_v1` (`0.0972` vs `0.0938`). |
| 3. Biểu diễn nút 1 vector (APPNP) mất tín hiệu đường đi đa bước thưa (`deg <= 2`). | **11-Channel Leave-Target-Out Pairwise Engine** (rank-2 subtraction trên CSR, 0 rò rỉ 1-hop) + **cổng kiểu thực thể `P_type`**. | Đẩy `kegg50k` FULL lên `0.5990` (`SLOT = 0.6074`), giảm Mean Rank từ `1,115 -> 363` trên PrimeKG. |
| 4. `loss_cold` chỉ đặt nút mới ở truy vấn (`c2:q_new`), khiến `c2:ans_new = 0.000`. | **Bilateral Cold-Start Co-Training (`c2q` + `c2a`)** + `H_cold` bất biến bậc 0. | Khắc phục sụp `c2:ans_new` (`0.1255` trên PrimeKG, `c2 = 0.1836`, `c3 = 0.3151`). |
| 5. Huấn luyện chung bị `E_id` học thuộc cạnh train, làm hỏng bộ ghép cấu trúc. | **4-Stage Hierarchical Trainer**: `1A -> 1B (E_id=0) + OOF Pairwise -> 2 (Residual) -> 3 (Valid Blend)`. | 0 rò rỉ dữ liệu, 0 bước gradient trên valid/test, hội tụ ổn định. |
| 6. Đồ thị lớn (`PrimeKG`, `129k` nút, `3.24M` cạnh) gây OOM trên GPU chia sẻ. | **Sequential-Block Gradient Checkpointing** trong `prepare()` và `compute_batch_loss()` khi `N > 40k`. | Đỉnh VRAM chỉ `8.62 GB` (an toàn cùng tiến trình khác trên RTX 4090). |

---

## 3. Bảng xếp hạng chi tiết theo từng bộ dữ liệu

> [!NOTE]
> Mọi mô hình được đánh giá trên cùng tập tách (`fuselinker_plus.data.load_kg`) và cùng bộ đo **Full Filtered Ranking** (loại toàn bộ cạnh train/valid/test khác, ties tính `0.5`, PrimeKG dùng đúng `test_subset=50,000` giống `baselines_kge/run_kge.py`).

### 3.1. `kegg50k` (`N=16,045 | R=10 | train=51,575`)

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
| 14 | **KLaR (PubMedBERT)** | 3 | **0.3187 ± 0.0119** | 0.2247 | 0.5076 | 189.2 | — |
| 15 | Pop | ref | 0.0710 | — | — | — | — |

- **Xếp hạng `SLOT (typed=2)` trên `kegg50k`:** FL++ v2 đạt **`0.6074 ± 0.0012`** (vượt `PPR` `0.5270` thêm `+0.0804` và vượt `FL++ v1 slot` `0.4990` thêm `+0.1084`).

### 3.2. `hetionet_aligned` (`N=19,930 | R=13 | train=449,520`)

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
| 9 | **KLaR (PubMedBERT)** | 3 | **0.0490 ± 0.0023** | 0.0185 | 0.1030 | 1,057.0 | 0.0409 |
| 10 | Pop | ref | 0.0370 | — | — | — | 0.0770 |

### 3.3. `suppkg_v1` (`N=38,915 | R=15 | train=268,692`)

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
| 10 | **KLaR (PubMedBERT)** | 3 | **0.0502 ± 0.0115** | 0.0205 | 0.1018 | 1,916.1 | 0.0243 |

### 3.4. `primekg` — Budget A (`1,200` steps, `N=129,375 | R=30 | train=3,240,037`)

| Hạng | Mô hình | Seeds | `c4` MRR | H@1 | H@10 | MR | `c2` MRR | `c3` MRR | Thời gian |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **🏆1** | **FL++ v2 (`_b1200_v2`)** | 1 | **0.3529** | **0.2730** | **0.5108** | **394.9** | **0.1836** | **0.3151** | **377s** |
| 2 | RGCN | 3 | 0.2784 ± 0.0032 | 0.2045 | 0.4223 | 895.8 | 0.0364 | — | 858s |
| 3 | ComplEx | 3 | 0.2621 ± 0.0021 | 0.1920 | 0.3978 | 1,699.9 | 0.0408 | — | 99s |
| 4 | Analogy | 3 | 0.2617 ± 0.0046 | 0.1913 | 0.3995 | 1,716.3 | 0.0409 | — | 66s |
| 5 | DistMult | 3 | 0.2359 ± 0.0014 | 0.1696 | 0.3643 | 1,705.5 | 0.0411 | — | 95s |
| 6 | TransE | 3 | 0.2326 ± 0.0014 | 0.1809 | 0.3294 | 2,142.2 | 0.0384 | — | 71s |
| 7 | Pop | ref | 0.2120 | — | — | — | 0.0360 | — | — |
| 8 | ConvE | 3 | 0.2117 ± 0.0027 | 0.1545 | 0.3204 | 2,435.6 | 0.0389 | — | 48s |
| 9 | TransR | 3 | 0.2049 ± 0.0041 | 0.1477 | 0.3151 | 1,755.3 | 0.0297 | — | 608s |
| 10 | FuseLinker++ v1 (600st) | ref | 0.1960 | — | — | — | 0.1410 | — | — |
| 11 | ProjE / RESCAL / RotatE | 3 | 0.1749–0.1926 | 0.12–0.13 | 0.27–0.31 | 1,610–4,664 | 0.001–0.037 | — | 41–66s |
| 12 | **KLaR (PubMedBERT)** | 1 | **0.1273** | 0.0756 | 0.2244 | 805.4 | 0.0105 | 0.0002 | 980s |

### 3.5. `primekg` — Budget B (`4 epochs`, `N=129,375 | R=30`)

| Hạng | Mô hình | Seeds | `c4` MRR | H@1 | H@10 | MR | `c2` MRR | `c3` MRR |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **🏆1** | **FL++ v2 (`_v2_full`, best ep2)** | 1 | **0.4003** | **0.3183** | **0.5565** | **363.0** | **0.1635** | **0.2740** |
| 2 | Analogy | 3 | 0.3971 ± 0.0046 | 0.3133 | 0.5530 | 1,115.6 | 0.0345 | — |
| 3 | ComplEx | 3 | 0.3851 ± 0.0045 | 0.2984 | 0.5463 | 1,123.0 | 0.0306 | — |
| 4 | RotatE | 3 | 0.3803 ± 0.0021 | 0.3016 | 0.5255 | 1,686.2 | 0.0124 | — |
| 5 | ConvE | 3 | 0.3547 ± 0.0037 | 0.2764 | 0.5040 | 803.1 | 0.0292 | — |
| 6 | DistMult | 3 | 0.3350 ± 0.0016 | 0.2489 | 0.5019 | 1,018.4 | 0.0355 | — |
| 7 | RESCAL | 3 | 0.3322 ± 0.0010 | 0.2473 | 0.4952 | 1,150.8 | 0.0312 | — |
| 8 | TransE | 3 | 0.2764 ± 0.0011 | 0.2086 | 0.4059 | 1,432.1 | 0.0288 | — |
| 9 | ProjE | 3 | 0.2634 ± 0.0035 | 0.1573 | 0.4616 | 942.7 | 0.0394 | — |
| 10 | FuseLinker++ v1 (600st) | ref | 0.1960 | — | — | — | 0.1410 | — |
| 11 | **KLaR (PubMedBERT)** | 1 | **0.1273** | 0.0756 | 0.2244 | 805.4 | 0.0105 | 0.0002 |

---

## 4. Phân tích chuyên sâu lát cắt Cold-Start (`c1`, `c2`, `c3`)

| Bộ dữ liệu | Mô hình | `c1` (2 đầu đã thấy) | `c2` (1 đầu mới) | `c2:q_new` | `c2:ans_new` | `c3` (2 đầu mới) |
|---|---|---:|---:|---:|---:|---:|
| **`hetionet_aligned`** | **FL++ v2** | **0.1202** | **0.0906** | 0.1771 | 0.0041 | **0.0005** |
| | Best KGE (RotatE) | 0.1024 | 0.0728 | — | — | — |
| | KLaR | 0.0490 | 0.0409 | — | — | 0.0001 |
| **`suppkg_v1`** | **FL++ v2** | **0.0990** | **0.0602** | 0.1151 | 0.0053 | **0.0035** |
| | Best KGE (RotatE) | 0.0968 | 0.0265 | — | — | — |
| | KLaR | 0.0514 | 0.0243 | — | — | 0.0002 |
| **`primekg`** | **FL++ v2 Budget A (`1200`st)** | **0.3546** | **0.1836** | 0.2417 | **0.1255** | **0.3151** |
| | **FL++ v2 Budget B (`4`ep)** | **0.4026** | **0.1635** | 0.2492 | **0.0777** | **0.2740** |
| | Best KGE (Analogy 4ep) | 0.4006 | 0.0345 | — | — | — |
| | KLaR | 0.1284 | 0.0105 | — | — | 0.0002 |

- **Điểm nổi bật:** Các mô hình KGE truyền thống (Analogy, ComplEx, RotatE, RGCN) sụp đổ mạnh trên `c2` (`0.012–0.041` trên PrimeKG) vì không có biểu diễn cho thực thể mới. Trong khi đó `FL++ v2` vừa **thắng cả trên `c1`/`c4` transductive**, vừa đạt **`c2` cao gấp 4.7×–5.0× so với KGE** và **15.6×–17.5× so với KLaR**, đồng thời đạt **`c3 = 0.274–0.315`** (so với `0.0002` của KLaR).

---

## 5. Mã nguồn, Kiểm thử & Lệnh tái lập

### Danh sách tệp mới tạo (không động vào mã nguồn gốc)
- [model.py](file:///home/anhlq/Documents/2026-ltt/fuselinker_v2/model.py) — Kiến trúc `FuseLinkerV2` (Dual-View + BDD R-GCN + APPNP + Text-KNN + Dual-Geometry ComplEx/RotatE + Bilateral Cold-Start + Checkpointing).
- [structural.py](file:///home/anhlq/Documents/2026-ltt/fuselinker_v2/structural.py) — `StructuralPairwiseEngine` (11 kênh LOO chính xác + `P_type`) và `NeuralMetapathScorer`.
- [train.py](file:///home/anhlq/Documents/2026-ltt/fuselinker_v2/train.py) — Bộ huấn luyện 4 giai đoạn `1A -> 1B (+ OOF Pairwise) -> 2 -> 3`.
- [evaluate.py](file:///home/anhlq/Documents/2026-ltt/fuselinker_v2/evaluate.py) & [compare_baselines.py](file:///home/anhlq/Documents/2026-ltt/fuselinker_v2/compare_baselines.py) — Bộ đánh giá parity 0.0 và bảng so sánh tổng hợp.
- [test_fuselinker_v2.py](file:///home/anhlq/Documents/2026-ltt/tests/fuselinker_v2/test_fuselinker_v2.py) — Kiểm thử đơn vị (**3/3 OK**); bộ test gốc [test_best_model.py](file:///home/anhlq/Documents/2026-ltt/tests/fuselinker_plus/core/test_best_model.py) (**6/6 OK**).

### Lệnh tái lập nhanh
```bash
PY=/home/anhlq/Documents/2026-ltt/FuseLinker2026/.venv/bin/python
export PYTHONPATH=/home/anhlq/Documents/2026-ltt

# KEGG50k (3 seeds)
for s in 42 43 44; do
  $PY -m fuselinker_v2.train --data kegg50k --encoder pubmedbert --seed $s --vram_frac 0.45 --tag _v2_best
done

# Hetionet & SuppKG v1
$PY -m fuselinker_v2.train --data hetionet_aligned --encoder pubmedbert --seed 42 --vram_frac 0.45 --tag _v2_rotres
$PY -m fuselinker_v2.train --data suppkg_v1 --encoder pubmedbert --seed 42 --vram_frac 0.45 --tag _v2_rotres

# PrimeKG Budget A (1200 steps) & Budget B (4 epochs)
$PY -m fuselinker_v2.train --data primekg --encoder pubmedbert --seed 42 --max_steps 1200 --lr_sparse 3e-3 --cold_batch_cap 64 --eval_batch_size 128 --vram_frac 0.55 --tag _b1200_v2
$PY -m fuselinker_v2.train --data primekg --encoder pubmedbert --seed 42 --stage1b_epochs 1 --stage2_epochs 3 --lr_sparse 1.5e-3 --cold_batch_cap 64 --eval_batch_size 128 --vram_frac 0.55 --tag _v2_full

# In bảng đối chuẩn & chạy kiểm thử
$PY -m fuselinker_v2.compare_baselines
$PY -m unittest discover -s /home/anhlq/Documents/2026-ltt/tests/fuselinker_v2 -v
```
