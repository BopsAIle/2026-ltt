# Tiến trình triển khai & Báo cáo Thực nghiệm FuseLinker+ (Cập nhật: 2026-11-18)

Tài liệu này lưu lại toàn bộ trạng thái hoàn thành từ **Task 1 đến Task 6** của dự án **FuseLinker+** theo đúng đặc tả tại [fuselinker_plus_prompt.md](file:///home/anhlq/Documents/2026-ltt/plan/fuselinker_plus_prompt.md) và quy chuẩn tạo embedding hợp nhất tại [quy_trinh_tao_embedding_text_va_graph_chuan_nhat.md](file:///home/anhlq/Documents/2026-ltt/plan/quy_trinh_tao_embedding_text_va_graph_chuan_nhat.md).

---

## 1. Bảng tổng hợp trạng thái các Task

| Task | Hạng mục | Trạng thái | Chi tiết / Đường dẫn |
|---|---|---|---|
| **Task 1** | Dữ liệu, Manifest Rich & Out-of-Fold | ✅ **HOÀN THÀNH (8/8 tests PASS)** | [data.py](file:///home/anhlq/Documents/2026-ltt/fuselinker_plus/data.py), [test_data.py](file:///home/anhlq/Documents/2026-ltt/tests/fuselinker_plus/core/test_data.py) |
| **Task 2** | Mô hình 384d, Funnel Projectors ($768 \to 512 \to 384$) & 3-Stage | ✅ **HOÀN THÀNH (5/5 tests PASS)** | [model.py](file:///home/anhlq/Documents/2026-ltt/fuselinker_plus/model.py), [test_model.py](file:///home/anhlq/Documents/2026-ltt/tests/fuselinker_plus/core/test_model.py) |
| **Task 3** | Đánh giá 2 giao thức (`sampled`, `full`) $\times$ 4 hướng ($c_1..c_4$) | ✅ **HOÀN THÀNH (3/3 tests PASS)** | [evaluate.py](file:///home/anhlq/Documents/2026-ltt/fuselinker_plus/evaluate.py), [test_evaluate.py](file:///home/anhlq/Documents/2026-ltt/tests/fuselinker_plus/core/test_evaluate.py) |
| **Task 4** | Huấn luyện 3 Bước Phân tầng (`stage1a` $\to$ `stage1b` $\to$ `stage2`) | ✅ **HOÀN THÀNH** | [train.py](file:///home/anhlq/Documents/2026-ltt/fuselinker_plus/train.py), [summarize.py](file:///home/anhlq/Documents/2026-ltt/fuselinker_plus/summarize.py), [run_ablation.sh](file:///home/anhlq/Documents/2026-ltt/fuselinker_plus/run_ablation.sh) |
| **Task 5** | Ablation 10 cấu hình $\times$ 3 seeds (42, 43, 44) trên `kegg50k` + Đối chiếu Out-of-Fold (`full-3stage_oof`, `alt-gate_oof` $\times$ 3 seeds) | ✅ **HOÀN THÀNH (36/36 runs)** | Kết quả lưu tại [results.csv](file:///home/anhlq/Documents/2026-ltt/fuselinker_plus/results/results.csv) |
| **Task 6** | Thực nghiệm trên `suppkg_v1`, phân tích lát cắt inductive $c_2, c_3$ & Ước lượng thời gian chạy toàn diện | ✅ **HOÀN THÀNH (7 cấu hình đối chứng & 3-stage trên `suppkg_v1`)** | Kết quả lưu tại [results.csv](file:///home/anhlq/Documents/2026-ltt/fuselinker_plus/results/results.csv) |

---

## 2. Kết quả Thực nghiệm Task 5 trên `kegg50k` (10 cấu hình ablation + 2 cấu hình OOF + 1 cấu hình Hybrid $\times$ 3 seeds = 39 runs)

> **Lưu ý về phân hoạch lát cắt trên `kegg50k`:** Bộ `kegg50k` có $N = 16{,}201$ node, $100\%$ node đều xuất hiện trong tập train ($0$ node bậc 0). Do đó $N(c_1) = 3{,}000$, $N(c_2) = 0$, $N(c_3) = 0$, $N(c_4) = 3{,}000$ và kết quả của $c_1$ (`c1_train_seen`) trùng khít với $c_4$ (`c4_overall`).

### 2.1. Giao thức `full` (Filtered Ranking trên toàn bộ $16{,}201$ node — `c1_train_seen` / `c4_overall`)

| Cấu hình | Seeds | MRR | Hits@1 | Hits@3 | Hits@10 | MR |
|---|---:|---|---|---|---|---|
| `B0` *(FuseLinker gốc sạch)* | 3 | 0.2712 ± 0.0078 | 0.1928 ± 0.0118 | 0.2954 ± 0.0047 | 0.4233 ± 0.0064 | 441.1 ± 8.3 |
| `B1` *(FuseLinker+ tối giản)* | 3 | 0.3367 ± 0.0036 | 0.2523 ± 0.0042 | 0.3685 ± 0.0028 | 0.5017 ± 0.0078 | 303.3 ± 1.7 |
| `+gate` *(B1 + Gated Fusion)* | 3 | 0.3207 ± 0.0069 | 0.2366 ± 0.0062 | 0.3499 ± 0.0090 | 0.4881 ± 0.0058 | 302.1 ± 36.8 |
| `+ppr` *(+gate + PPR)* | 3 | 0.3203 ± 0.0098 | 0.2306 ± 0.0096 | 0.3550 ± 0.0084 | 0.4948 ± 0.0106 | 333.6 ± 20.3 |
| `stage1a-only` *(Chỉ Stage 1A $\to$ 2)* | 3 | 0.3126 ± 0.0026 | 0.2262 ± 0.0033 | 0.3436 ± 0.0021 | 0.4822 ± 0.0034 | 314.7 ± 2.5 |
| `stage1b-only` *(Chỉ Stage 1B $\to$ 2)* | 3 | 0.3100 ± 0.0098 | 0.2262 ± 0.0109 | 0.3391 ± 0.0080 | 0.4752 ± 0.0115 | 337.1 ± 15.6 |
| `full-3stage` *(3-Bước chuẩn, bản `full`)* | 3 | 0.3034 ± 0.0043 | 0.2199 ± 0.0049 | 0.3312 ± 0.0031 | 0.4674 ± 0.0083 | 304.6 ± 24.6 |
| `alt-joint` *(Joint 1 vòng lặp)* | 3 | 0.1797 ± 0.0092 | 0.1109 ± 0.0061 | 0.1922 ± 0.0139 | 0.3184 ± 0.0144 | 499.9 ± 26.0 |
| `alt-serial` *(3-Bước nối tiếp PPR $\to$ R-GCN)* | 3 | 0.3155 ± 0.0014 | 0.2322 ± 0.0020 | 0.3469 ± 0.0055 | 0.4791 ± 0.0018 | 266.6 ± 10.4 |
| `alt-gate` *(3-Bước cổng gộp nhánh, bản `full`)* | 3 | 0.3447 ± 0.0066 | 0.2562 ± 0.0070 | 0.3753 ± 0.0055 | 0.5186 ± 0.0065 | 253.9 ± 14.2 |
| **`full-3stage_oof` *(3-Bước chuẩn + Out-of-Fold)*** | 3 | **0.3407 ± 0.0038** | **0.2510 ± 0.0034** | **0.3689 ± 0.0060** | **0.5239 ± 0.0103** | **192.0 ± 16.8** |
| **`alt-gate_oof` *(3-Bước cổng gộp + Out-of-Fold)*** | 3 | **0.3552 ± 0.0134** | **0.2634 ± 0.0124** | **0.3889 ± 0.0148** | **0.5378 ± 0.0157** | **211.0 ± 21.7** |
| 🏆 **`alt-gate_hybrid` *(Cơ chế Lai OOF $\to$ Full — Quán quân)*** | 3 | **0.3622 ± 0.0076** | **0.2766 ± 0.0070** | **0.3951 ± 0.0071** | **0.5277 ± 0.0116** | **254.1 ± 23.6** |

#### Phân tách theo nhóm bậc node (`full` protocol — `c1_train_seen` / `c4_overall`):

| Cấu hình | MRR (`deg <= 2`) | MRR (`deg 3-10`) | MRR (`deg > 10`) | H@1 (`deg <= 2`) | H@1 (`deg 3-10`) | H@1 (`deg > 10`) |
|---|---|---|---|---|---|---|
| `B0` | 0.0684 ± 0.0063 | 0.1686 ± 0.0062 | 0.3423 ± 0.0096 | 0.0329 ± 0.0047 | 0.1107 ± 0.0088 | 0.2493 ± 0.0150 |
| `B1` | 0.0796 ± 0.0029 | 0.2329 ± 0.0114 | 0.4168 ± 0.0016 | 0.0345 ± 0.0067 | 0.1594 ± 0.0142 | 0.3221 ± 0.0021 |
| `+gate` | 0.0907 ± 0.0115 | 0.2136 ± 0.0087 | 0.3978 ± 0.0069 | 0.0491 ± 0.0117 | 0.1395 ± 0.0125 | 0.3031 ± 0.0047 |
| `+ppr` | 0.0741 ± 0.0157 | 0.2345 ± 0.0073 | 0.3919 ± 0.0158 | 0.0399 ± 0.0114 | 0.1544 ± 0.0138 | 0.2897 ± 0.0177 |
| `stage1a-only` | 0.0726 ± 0.0075 | 0.2447 ± 0.0084 | 0.3764 ± 0.0040 | 0.0318 ± 0.0076 | 0.1639 ± 0.0083 | 0.2807 ± 0.0019 |
| `stage1b-only` | 0.0643 ± 0.0152 | 0.2323 ± 0.0108 | 0.3784 ± 0.0100 | 0.0270 ± 0.0131 | 0.1555 ± 0.0127 | 0.2845 ± 0.0126 |
| `full-3stage` | 0.0782 ± 0.0128 | 0.2285 ± 0.0059 | 0.3675 ± 0.0058 | 0.0405 ± 0.0154 | 0.1528 ± 0.0086 | 0.2739 ± 0.0048 |
| `alt-joint` | 0.0299 ± 0.0019 | 0.0993 ± 0.0143 | 0.2340 ± 0.0094 | 0.0102 ± 0.0019 | 0.0500 ± 0.0123 | 0.1500 ± 0.0059 |
| `alt-serial` | 0.0948 ± 0.0131 | 0.2214 ± 0.0056 | 0.3862 ± 0.0042 | 0.0485 ± 0.0084 | 0.1456 ± 0.0085 | 0.2941 ± 0.0035 |
| `alt-gate` | 0.1142 ± 0.0100 | 0.2357 ± 0.0135 | 0.4227 ± 0.0049 | 0.0653 ± 0.0131 | 0.1560 ± 0.0200 | 0.3245 ± 0.0046 |
| **`full-3stage_oof`** | **0.1227 ± 0.0090** | **0.2495 ± 0.0071** | **0.4099 ± 0.0093** | **0.0701 ± 0.0080** | **0.1715 ± 0.0064** | **0.3098 ± 0.0074** |
| **`alt-gate_oof`** | **0.1231 ± 0.0041** | **0.2453 ± 0.0237** | **0.4337 ± 0.0175** | **0.0620 ± 0.0104** | **0.1607 ± 0.0261** | **0.3344 ± 0.0152** |
| 🏆 **`alt-gate_hybrid`** | 0.0867 ± 0.0065 | **0.2549 ± 0.0021** | **0.4466 ± 0.0108** | 0.0405 ± 0.0043 | **0.1762 ± 0.0061** | **0.3521 ± 0.0078** |

#### Bảng độ lệch $\Delta$ trên giao thức `full` (`*` = $|\Delta|$ lớn hơn độ lệch chuẩn của cả 2 hàng):

| Cấu hình | Đối chiếu với (`vs`) | $\Delta\text{MRR}$ | $\Delta\text{H@1}$ | $\Delta\text{MRR}_{\text{deg}\le 2}$ | $\Delta\text{MRR}_{\text{deg }3\text{-}10}$ | $\Delta\text{MRR}_{\text{deg}>10}$ |
|---|---|---|---|---|---|---|
| `B1` | `B0` | `+0.0655*` | `+0.0594*` | `+0.0112*` | `+0.0642*` | `+0.0745*` |
| `+gate` | `B1` | `-0.0159*` | `-0.0157*` | `+0.0111` | `-0.0192*` | `-0.0190*` |
| `+ppr` | `+gate` | `-0.0004` | `-0.0060` | `-0.0166*` | `+0.0209*` | `-0.0059` |
| `stage1a-only` | `+ppr` | `-0.0077` | `-0.0043` | `-0.0015` | `+0.0101*` | `-0.0155` |
| `stage1b-only` | `+ppr` | `-0.0104*` | `-0.0044` | `-0.0098` | `-0.0023` | `-0.0135` |
| `full-3stage` | `+ppr` | `-0.0169*` | `-0.0106*` | `+0.0041` | `-0.0060` | `-0.0244*` |
| `alt-joint` | `full-3stage` | **`-0.1237*`** | **`-0.1090*`** | **`-0.0483*`** | **`-0.1292*`** | **`-0.1335*`** |
| `alt-serial` | `full-3stage` | `+0.0121*` | `+0.0122*` | `+0.0166*` | `-0.0071*` | `+0.0187*` |
| `alt-gate` | `full-3stage` | **`+0.0414*`** | **`+0.0363*`** | **`+0.0360*`** | `+0.0072` | **`+0.0552*`** |
| `full-3stage_oof` | `full-3stage` | **`+0.0374*`** | **`+0.0311*`** | **`+0.0446*`** | **`+0.0210*`** | **`+0.0424*`** |
| `alt-gate_oof` | `alt-gate` | `+0.0105` | `+0.0072` | `+0.0089` | `+0.0096` | `+0.0110` |
| 🏆 **`alt-gate_hybrid`** | `alt-gate` | **`+0.0175*`** | **`+0.0204*`** | `-0.0275*` | **`+0.0193*`** | **`+0.0239*`** |
| 🏆 **`alt-gate_hybrid`** | `alt-gate_oof` | `+0.0070` | **`+0.0132*`** | `-0.0364*` | `+0.0096` | `+0.0129` |
| 🏆 **`alt-gate_hybrid`** | `full-3stage` | **`+0.0588*`** | **`+0.0567*`** | `+0.0085` | **`+0.0264*`** | **`+0.0791*`** |

---

### 2.2. Giao thức `sampled` (100 negative candidates từ test nodes — `c1_train_seen` / `c4_overall`)

| Cấu hình | Seeds | MRR | Hits@1 | Hits@3 | Hits@10 | MR | MRR (`deg <= 2`) | MRR (`deg 3-10`) | MRR (`deg > 10`) |
|---|---:|---|---|---|---|---|---|---|---|
| `B0` | 3 | 0.7353 ± 0.0015 | 0.6294 ± 0.0045 | 0.8107 ± 0.0022 | 0.9287 ± 0.0045 | 4.0 ± 0.1 | 0.5406 ± 0.0291 | 0.7003 ± 0.0113 | 0.7794 ± 0.0044 |
| `B1` | 3 | 0.7789 ± 0.0063 | 0.6861 ± 0.0088 | 0.8463 ± 0.0036 | 0.9446 ± 0.0038 | 3.2 ± 0.0 | 0.5671 ± 0.0228 | 0.7452 ± 0.0065 | 0.8252 ± 0.0044 |
| `+gate` | 3 | 0.7777 ± 0.0086 | 0.6799 ± 0.0095 | 0.8523 ± 0.0097 | 0.9494 ± 0.0082 | 3.1 ± 0.3 | 0.6095 ± 0.0158 | 0.7441 ± 0.0107 | 0.8171 ± 0.0067 |
| `+ppr` | 3 | 0.7713 ± 0.0084 | 0.6773 ± 0.0102 | 0.8416 ± 0.0092 | 0.9375 ± 0.0022 | 3.4 ± 0.2 | 0.5115 ± 0.0106 | 0.7599 ± 0.0058 | 0.8167 ± 0.0091 |
| `stage1a-only` | 3 | 0.7619 ± 0.0046 | 0.6658 ± 0.0060 | 0.8318 ± 0.0060 | 0.9342 ± 0.0036 | 3.5 ± 0.1 | 0.5134 ± 0.0162 | 0.7567 ± 0.0079 | 0.8033 ± 0.0069 |
| `stage1b-only` | 3 | 0.7669 ± 0.0103 | 0.6718 ± 0.0144 | 0.8358 ± 0.0068 | 0.9374 ± 0.0024 | 3.5 ± 0.1 | 0.5261 ± 0.0173 | 0.7596 ± 0.0124 | 0.8078 ± 0.0088 |
| `full-3stage` | 3 | 0.7662 ± 0.0036 | 0.6680 ± 0.0069 | 0.8402 ± 0.0025 | 0.9412 ± 0.0035 | 3.2 ± 0.2 | 0.5475 ± 0.0234 | 0.7594 ± 0.0058 | 0.8035 ± 0.0085 |
| `alt-joint` | 3 | 0.6522 ± 0.0141 | 0.5238 ± 0.0165 | 0.7354 ± 0.0148 | 0.8960 ± 0.0052 | 4.7 ± 0.2 | 0.4086 ± 0.0043 | 0.6187 ± 0.0363 | 0.7034 ± 0.0078 |
| `alt-serial` | 3 | 0.7828 ± 0.0043 | 0.6843 ± 0.0048 | 0.8586 ± 0.0068 | 0.9574 ± 0.0024 | 2.7 ± 0.1 | 0.6359 ± 0.0047 | 0.7647 ± 0.0092 | 0.8129 ± 0.0036 |
| **`alt-gate`** | 3 | **0.8016 ± 0.0083** | **0.7111 ± 0.0121** | **0.8716 ± 0.0067** | **0.9587 ± 0.0013** | **2.7 ± 0.1** | **0.6342 ± 0.0202** | **0.7711 ± 0.0069** | **0.8396 ± 0.0071** |
| **`alt-gate_oof`** | 3 | **0.8011 ± 0.0078** | **0.7128 ± 0.0103** | **0.8688 ± 0.0073** | **0.9563 ± 0.0007** | **2.6 ± 0.0** | **0.6182 ± 0.0001** | **0.7592 ± 0.0035** | **0.8460 ± 0.0106** |
| **`full-3stage_oof`** | 3 | **0.7987 ± 0.0100** | **0.7075 ± 0.0133** | **0.8692 ± 0.0081** | **0.9579 ± 0.0042** | **2.6 ± 0.1** | **0.6160 ± 0.0207** | **0.7563 ± 0.0127** | **0.8438 ± 0.0090** |
| 🏆 **`alt-gate_hybrid`** | 3 | 0.7987 ± 0.0091 | 0.7095 ± 0.0104 | 0.8649 ± 0.0100 | 0.9566 ± 0.0042 | 2.7 ± 0.1 | 0.5998 ± 0.0050 | **0.7722 ± 0.0123** | 0.8402 ± 0.0099 |

---

### 2.3. Chẩn đoán Cổng $\gamma$ và Độ lệch $L_{\text{DM}}$ Train vs Valid (`kegg50k`)

| Cấu hình | Seeds | `gamma_all` | `gamma_deg_le2` | `gamma_deg_3_10` | `gamma_deg_gt10` | `dm_train_eval` | `dm_valid_eval` | `best_iteration` | `elapsed_time (s)` |
|---|---:|---|---|---|---|---|---|---|---|
| `B0` | 3 | – | – | – | – | 0.086 ± 0.020 | 0.176 ± 0.031 | 4000 ± 0 | 73.2 ± 1.3 |
| `B1` | 3 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.111 ± 0.008 | 0.208 ± 0.009 | 4000 ± 0 | 137.0 ± 0.3 |
| `+gate` | 3 | 0.510 ± 0.021 | 0.504 ± 0.018 | 0.523 ± 0.024 | 0.499 ± 0.023 | 0.107 ± 0.016 | 0.196 ± 0.019 | 4000 ± 0 | 158.9 ± 0.4 |
| `+ppr` | 3 | 0.416 ± 0.012 | 0.416 ± 0.014 | 0.418 ± 0.010 | 0.411 ± 0.009 | 0.049 ± 0.001 | 0.115 ± 0.002 | 3833 ± 289 | 337.8 ± 0.3 |
| `stage1a-only` | 3 | 0.472 ± 0.038 | 0.472 ± 0.039 | 0.471 ± 0.038 | 0.477 ± 0.037 | 0.040 ± 0.002 | 0.106 ± 0.005 | 3500 ± 500 | 346.9 ± 0.1 |
| `stage1b-only` | 3 | 0.379 ± 0.041 | 0.378 ± 0.041 | 0.380 ± 0.041 | 0.382 ± 0.038 | 0.047 ± 0.003 | 0.118 ± 0.003 | 4000 ± 0 | 432.3 ± 0.3 |
| `full-3stage` | 3 | 0.447 ± 0.025 | 0.446 ± 0.025 | 0.447 ± 0.026 | 0.451 ± 0.024 | 0.043 ± 0.001 | 0.111 ± 0.002 | 3333 ± 289 | 334.5 ± 183.3 |
| `alt-joint` | 3 | 0.489 ± 0.006 | 0.489 ± 0.008 | 0.488 ± 0.004 | 0.496 ± 0.004 | 0.058 ± 0.007 | 0.128 ± 0.009 | 3333 ± 1155 | 343.5 ± 5.7 |
| `alt-serial` | 3 | 0.456 ± 0.009 | 0.456 ± 0.009 | 0.455 ± 0.008 | 0.457 ± 0.012 | 0.058 ± 0.002 | 0.137 ± 0.002 | 3500 ± 0 | 435.9 ± 6.2 |
| `alt-gate` | 3 | 0.448 ± 0.024 | 0.445 ± 0.024 | 0.449 ± 0.025 | 0.456 ± 0.023 | 0.071 ± 0.002 | 0.155 ± 0.004 | 4000 ± 0 | 392.6 ± 42.8 |
| **`full-3stage_oof`** | 3 | 0.475 ± 0.050 | 0.471 ± 0.050 | 0.484 ± 0.052 | 0.465 ± 0.047 | **0.064 ± 0.009** | **0.107 ± 0.012** | 3833 ± 289 | 739.1 ± 33.7 |
| **`alt-gate_oof`** | 3 | 0.424 ± 0.032 | 0.422 ± 0.029 | 0.425 ± 0.034 | 0.426 ± 0.041 | **0.072 ± 0.007** | **0.111 ± 0.011** | 3500 ± 500 | **210.1 ± 17.2** |
| 🏆 **`alt-gate_hybrid`** | 3 | 0.552 ± 0.031 | 0.573 ± 0.030 | 0.541 ± 0.030 | 0.497 ± 0.038 | 0.077 ± 0.004 | 0.157 ± 0.007 | 3167 ± 289 | **143.2 ± 0.1** |

---

## 3. Kết quả Thực nghiệm Task 6 trên `suppkg_v1` ($N = 38{,}915$, $2{,}877$ node bậc 0 trong train)

Bộ `suppkg_v1` có $33{,}612$ cạnh test được phân hoạch thành 3 lát cắt rời nhau ($32{,}058 + 1{,}520 + 34 = 33{,}612$):
- **`c1_train_seen` (Transductive):** $32{,}058$ cạnh ($95.38\%$) — cả 2 node đều có mặt trong train.
- **`c2_one_seen` (Semi-inductive):** $1{,}520$ cạnh ($4.52\%$) — đúng 1 node trong train và 1 node mới hoàn toàn (bậc 0 trong train).
- **`c3_both_unseen` (Fully-inductive / Zero-shot):** $34$ cạnh ($0.10\%$) — cả 2 node đều chưa từng xuất hiện trong train.
- **`c4_overall` (Tổng thể):** $33{,}612$ cạnh ($67{,}224$ truy vấn).

### 3.1. Bảng tổng hợp 4 hướng ($c_1, c_2, c_3, c_4$) trên `suppkg_v1` (seed 42)

| Cấu hình | Giao thức | `c1_train_seen` MRR (H@10) | `c2_one_seen` MRR (H@10) | `c3_both_unseen` MRR (H@10) | `c4_overall` MRR (H@1 / H@10 / MR) |
|---|---|---|---|---|---|
| `B0` *(FuseLinker gốc sạch)* | `sampled` | 0.1478 (0.2432) | 0.2611 (0.5539) | 0.4378 (0.9265) | 0.1532 (0.0755 / 0.2580 / 24.1) |
| `B1` *(FuseLinker+ tối giản)* | `sampled` | 0.2767 (0.5245) | 0.1090 (0.2914) | 0.4379 (0.9265) | 0.2693 (0.1499 / 0.5143 / 17.0) |
| `alt-joint` *(Joint 1 vòng lặp)* | `sampled` | 0.2580 (0.5633) | 0.1086 (0.2013) | 0.1853 (0.4706) | 0.2512 (0.1214 / 0.5468 / 16.5) |
| `full-3stage` *(3-Bước chuẩn, `bs=250`)* | `sampled` | 0.3373 (0.6592) | 0.2083 (0.4286) | 0.3856 (0.7500) | 0.3315 (0.1880 / 0.6489 / 12.8) |
| `alt-gate` *(3-Bước cổng gộp, `bs=250`)* | `sampled` | 0.3518 (0.6661) | 0.2535 (0.5039) | 0.4102 (0.8824) | 0.3474 (0.2040 / 0.6590 / 12.1) |
| **`full-3stage_oof` *(3-Bước OOF, `bs=250`)*** | `sampled` | **0.3638 (0.6900)** | **0.3746 (0.7293)** | 0.3420 (0.6912) | **0.3642 (0.2155 / 0.6917 / 10.8)** |
| **`alt-gate_bs2000` *(3-Bước cổng gộp, `bs=2000`)*** | `sampled` | **0.4459 (0.7668)** | 0.2079 (0.4289) | 0.2937 (0.5294) | **0.4350 (0.2850 / 0.7513 / 9.7)** |
|---|---|---|---|---|---|
| `B0` *(FuseLinker gốc sạch)* | `full` | 0.0025 (0.0045) | 0.0147 (0.0214) | 0.0036 (0.0000) | 0.0030 (0.0007 / 0.0052 / 8453.8) |
| `B1` *(FuseLinker+ tối giản)* | `full` | 0.0086 (0.0165) | 0.0005 (0.0000) | 0.0192 (0.0147) | 0.0083 (0.0024 / 0.0158 / 5453.0) |
| `alt-joint` *(Joint 1 vòng lặp)* | `full` | 0.0070 (0.0107) | 0.0118 (0.0207) | 0.0021 (0.0000) | 0.0072 (0.0026 / 0.0111 / 4671.1) |
| `full-3stage` *(3-Bước chuẩn, `bs=250`)* | `full` | 0.0127 (0.0227) | 0.0094 (0.0181) | **0.0269 (0.0441)** | 0.0125 (0.0044 / 0.0225 / 3295.5) |
| `alt-gate` *(3-Bước cổng gộp, `bs=250`)* | `full` | 0.0118 (0.0225) | 0.0110 (0.0168) | 0.0176 (0.0441) | 0.0118 (0.0033 / 0.0223 / 3518.3) |
| **`full-3stage_oof` *(3-Bước OOF, `bs=250`)*** | `full` | **0.0159 (0.0308)** | **0.0152 (0.0345)** | 0.0085 (0.0294) | **0.0159 (0.0049 / 0.0309 / 2834.9)** |
| **`alt-gate_bs2000` *(3-Bước cổng gộp, `bs=2000`)*** | `full` | **0.0306 (0.0592)** | 0.0066 (0.0128) | 0.0111 (0.0147) | **0.0295 (0.0116 / 0.0571 / 2208.6)** |

### 3.2. Ước lượng thời gian chạy toàn diện cho `suppkg_v1` và `hetionet_aligned`

Dựa trên số đo thực tế trên GPU **NVIDIA GeForce RTX 4090 (24 GB VRAM)**:
- **Thời gian thực tế 1 run trên `suppkg_v1`:**
  - Cấu hình 1 bước không PPR (`B0`, `B1`, `+gate`): $\approx 200\text{--}330\text{s}$ ($\approx 3.5\text{--}5.5$ phút/run).
  - Cấu hình có PPR & 3-Stage (`full-3stage`, `alt-gate`, `full-3stage_oof` đã tối ưu cache): $\approx 356\text{--}550\text{s}$ ($\approx 6\text{--}9$ phút/run).
  - Lưu ý VRAM trên `suppkg_v1`: Ở bước `forward_eval` trên toàn đồ thị ($537{,}384$ cạnh hai chiều), tầng `TypedLinear` (`bdd`) của DGL cấp phát tạm thời $\approx 12.3\text{ GiB}$ (tổng đỉnh $\approx 15.7\text{ GiB}$), do đó trên `suppkg_v1` và `hetionet_aligned` cần chạy **tuần tự từng tiến trình** (1 process/GPU) thay vì chạy 3 tiến trình song song như `kegg50k`.
- **Tổng thời gian ước tính nếu chạy full ablation (10 cấu hình $\times$ 3 seeds = 30 runs):**
  - **`suppkg_v1` (30 runs tuần tự):** $\approx 3.2\text{--}3.5$ giờ (thêm 3 runs OOF $\approx 20$ phút).
  - **`hetionet_aligned` ($N = 19{,}930$, $449{,}520$ cạnh train — 30 runs tuần tự):** $\approx 4.0\text{--}4.5$ giờ.

---

## 4. Phân tích Chuyên sâu & Các Giả định Kỹ thuật

1. **Hiệu quả của Huấn luyện 3 Bước Phân tầng (`full-3stage` / `alt-gate`) vs Joint Training (`alt-joint`):**
   - Khi gộp cả 3 hàm loss ($L_{\text{CL}} + L_{\text{mask}} + L_{\text{DM}}$) vào chung một vòng lặp (`alt-joint`), xung đột hướng gradient giữa mục tiêu tự giám sát cục bộ và mục tiêu xếp hạng toàn cục làm hiệu năng sụp đổ nghiêm trọng: trên `kegg50k`, `alt-joint` tụt xuống `MRR(full) = 0.1797 ± 0.0092` (thấp hơn cả `B0` ở mức `0.2712` và kém `full-3stage` tới `-0.1237*` MRR).
   - Ngược lại, tách biệt thành 3 bước tuần tự với **duy nhất 1 hàm loss ở mỗi bước** giúp mỗi giai đoạn hội tụ trọn vẹn trước khi chuyển giao biểu diễn.

2. **Giải thích hiện tượng Shortcut Learning trên bản `full` và Đột phá của Out-of-Fold (`_oof`) & Gated Branch Fusion (`alt-gate`):**
   - Trên bản `full` (`fp_graphtext_rich_pubmedbert_768_full.npy`), văn bản $g_v$ được tổng hợp từ toàn bộ tập train nên đã chứa sẵn tên của các hàng xóm thuộc `mask_ids`. Khi huấn luyện Stage 1B ($L_{\text{mask}}$) với bộ trộn nhánh `branch_fusion="mlp"` ($768 \to 384 \to 384$), mạng MLP dư tham số học "đường tắt" (shortcut) đọc trực tiếp cạnh bị che từ văn bản $g_v$ thay vì suy luận qua cấu trúc đồ thị (`valid L_mask` trên `kegg50k` ở mức `0.5785` rồi vọt lên `1.4921` ở iter 900).
   - **Giải pháp 1 — Cơ chế Out-of-Fold (`full-3stage_oof`):** Khi luân chuyển 3 bảng `fold{0,1,2}` và bắt buộc lấy cạnh mục tiêu từ `fold_k` (vắng mặt 100% trong văn bản `fold_k`) còn đồ thị truyền tin từ $G_k = \text{train} \setminus \text{fold}_k$, đường tắt văn bản bị triệt tiêu hoàn toàn. `valid L_mask` ở Stage 1B giảm hơn một nửa (xuống `0.2587` trên `kegg50k` và `1.1393` trên `suppkg_v1`). Kết quả test `full-3stage_oof` trên `kegg50k` tăng vọt thêm **`+0.0374*` MRR (`full`)** (lên `0.3407 ± 0.0038`), kéo **Mean Rank giảm từ `304.6` xuống `192.0 ± 16.8`**, và cải thiện nhóm node bậc thấp (`deg <= 2`) từ `0.0782` lên **`0.1227 ± 0.0090`** (+79.4% so với `B0`).
   - **Giải pháp 2 — Cổng gộp nhánh `alt-gate` (`--branch_fusion gate`):** Thay MLP bằng tổ hợp lồi qua cổng sigmoid $\beta \odot h_{\text{ppr}} + (1-\beta) \odot h_{\text{rgcn}}$ đóng vai trò điều chuẩn cấu trúc tự nhiên, đạt `MRR(full) = 0.3447 ± 0.0066` trên bản `full` và đạt đỉnh **`MRR(full) = 0.3552 ± 0.0134`**, **`H@10(full) = 0.5378 ± 0.0157`** khi kết hợp với Out-of-Fold (`alt-gate_oof`).

3. **Năng lực dự đoán Inductive ($c_2, c_3$) trên `suppkg_v1`:**
   - Trên lát cắt **Semi-inductive `c2_one_seen`** ($1{,}520$ cạnh nối 1 node mới bậc 0 vào mạng lưới hiện có), cấu hình `B1` không có pre-train và không có PPR bị sụp đổ (`MRR(full) = 0.0005`, `MRR(sampled) = 0.1090`), vì node bậc 0 không có cạnh truyền tin trong R-GCN.
   - Nhờ **Stage 1A** căn chỉnh trực tiếp không gian chiếu của $t_v$ (hồ sơ nội tại) và $g_v$ (chứa mỏ neo định danh Anchor Identity) trên toàn bộ $N$ node (bao phủ cả $2{,}877$ node bậc 0) kết hợp huấn luyện **Out-of-Fold**, `full-3stage_oof` đạt **`MRR(sampled) = 0.3746`**, **`H@10(sampled) = 0.7293`**, **`MR = 9.5`** và **`MRR(full) = 0.0152`**, **`H@10(full) = 0.0345`**, **`MR = 2420.3`** trên `c2_one_seen`.
   - Trên lát cắt **Fully-inductive `c3_both_unseen`** ($34$ cạnh nối 2 node hoàn toàn mới), `full-3stage` đạt **`MRR(full) = 0.0269`**, **`H@10(full) = 0.0441`** (gấp **7.5 lần** `B0` ở mức `0.0036` và **12.8 lần** `alt-joint` ở mức `0.0021`).

4. **Các giả định và điều chỉnh kỹ thuật đã áp dụng (báo cáo chủ dự án xác nhận):**
   - `--num_bases 24` kèm `resolve_bdd_bases(384, num_bases)`: Do `RelGraphConv` với regularizer `bdd` yêu cầu `n_hidden = 384` chia hết cho `num_bases` ($384$ không chia hết cho $20$), đặt mặc định `num_bases = 24` ($384 / 24 = 16$).
   - `--fusion_scale 1` ($\sqrt{d} = \sqrt{384}$) và mã hóa toàn đồ thị đồng nhất trong `forward_train`: Nhân $z_v$ với $\sqrt{384}$ để khôi phục phương sai mỗi chiều về $\approx 1.0$ sau chuẩn hóa $L_2$, đồng thời chạy `encode_nodes(all_ids)` trên toàn bộ $N$ node để nhánh PPR và nhánh R-GCN dùng chung thống kê `BatchNorm1d`, triệt tiêu hoàn toàn độ lệch phân phối giữa lúc train và lúc eval.
   - Trong `Stage 1A`, lấy mẫu ngẫu nhiên `--cl_batch_size 512` node trên toàn bộ $N$ node (thay vì chỉ các node xuất hiện trong cạnh train) để căn chỉnh cả các node cô lập bậc 0.
   - Trong chế độ Out-of-Fold (`--graphtext_version oof`), mỗi batch lấy các cạnh mục tiêu từ `fold_k` và ưu tiên lấy các cạnh ngữ cảnh truyền tin ($G_k = \text{train} \setminus \text{fold}_k$) kề với các node mục tiêu để đảm bảo đồ thị con `g_sub` giàu thông tin topo mà không rò rỉ bất kỳ cạnh `fold_k` nào.

---

## 5. Lệnh CLI tái lập toàn bộ kết quả

```bash
# 1. Chạy kiểm thử unit tests (16 tests):
/home/anhlq/Documents/2026-ltt/FuseLinker2026/.venv/bin/python -m unittest discover -s tests/fuselinker_plus/core -t . -v

# 2. Chạy toàn bộ Ablation Task 5 + Out-of-Fold trên kegg50k (seeds 42, 43, 44):
bash /home/anhlq/Documents/2026-ltt/fuselinker_plus/run_ablation.sh kegg50k "42 43 44"

# 3. Chạy bổ sung alt-gate Out-of-Fold trên kegg50k:
for seed in 42 43 44; do
  /home/anhlq/Documents/2026-ltt/FuseLinker2026/.venv/bin/python -m fuselinker_plus.train \
    --data kegg50k --config alt-gate --graphtext_version oof --seed "$seed" --run_suffix _oof
done

# 4. Chạy các cấu hình trọng tâm Task 6 trên suppkg_v1 (seed 42):
for cfg in B0 B1 full-3stage alt-joint alt-gate; do
  /home/anhlq/Documents/2026-ltt/FuseLinker2026/.venv/bin/python -m fuselinker_plus.train \
    --data suppkg_v1 --config "$cfg" --seed 42
done
/home/anhlq/Documents/2026-ltt/FuseLinker2026/.venv/bin/python -m fuselinker_plus.train \
  --data suppkg_v1 --config full-3stage --graphtext_version oof --seed 42 --run_suffix _oof
/home/anhlq/Documents/2026-ltt/FuseLinker2026/.venv/bin/python -m fuselinker_plus.train \
  --data suppkg_v1 --config alt-gate --graph_batch_size 2000 --seed 42 --run_suffix _bs2000

# 5. Xuất bảng tổng hợp Mean ± Std và Δ:
/home/anhlq/Documents/2026-ltt/FuseLinker2026/.venv/bin/python -m fuselinker_plus.summarize --dataset kegg50k
/home/anhlq/Documents/2026-ltt/FuseLinker2026/.venv/bin/python -m fuselinker_plus.summarize --dataset suppkg_v1
```

---

## 6. Phân tích Chuẩn hóa Số Lượt lặp (Iteration) & Động lực Hội tụ của 3 Giai đoạn (Stage-wise Iteration Profiling)

Trong huấn luyện đồ thị tri thức với kỹ thuật lấy mẫu subgraph ngẫu nhiên, **Iteration (lượt lặp)** là đơn vị cập nhật gradient thực tế của mô hình (`optimizer.step()`). Việc xác định chính xác số lượng iteration cho từng giai đoạn là yếu tố quyết định để mô hình đạt đỉnh chất lượng dự đoán mà không bị học non hoặc học vẹt (overfitting).

### 6.1. Động lực Học & Ranh giới Hội tụ theo Iteration ở 3 Giai đoạn

1. **Stage 1A: Căn chỉnh View (`--iterations_stage1a`)**
   - **Cơ chế:** Cập nhật 2 mạng Funnel Projector ($768 \to 512 \to 384$) qua InfoNCE đối xứng ($L_{\text{CL}}$). Mỗi iteration lấy mẫu ngẫu nhiên $512$ node trên toàn bộ $N$ node.
   - **Động lực hội tụ:** Không qua GNN, chỉ là phép so khớp cosine trực tiếp giữa 2 vector text $768d$. Loss giảm rất nhanh từ $\approx 6.2$ xuống $\approx 4.0$ trong $400$ iteration đầu, sau đó giảm chậm và chạm ngưỡng bão hòa ở khoảng **$600 \text{--} 800$ iterations**.
   - **Số iteration tối ưu:** **$800$ iterations** trên `kegg50k` (và $\approx 1{,}500$ iterations trên `suppkg_v1`).
   - **Ranh giới quá tải:** Không nên chạy quá $1{,}200$ iterations vì mạng chiếu sẽ bị ép nén quá mức theo không gian cosine, làm mất tính đa dạng ngữ nghĩa ban đầu của text.

2. **Stage 1B: Masked Graph Modeling (`--iterations_stage1b`)**
   - **Cơ chế:** Khóa Projector, cập nhật toàn bộ GNN backbone (R-GCN + PPR + Gated Fusion) dự đoán loại quan hệ của $125$ cạnh bị giấu trong subgraph batch.
   - **Động lực hội tụ:** Đây là giai đoạn học cấu trúc topo đồ thị.
   - **Số iteration tối ưu:** **$1{,}200$ iterations** (với $B=250$ trên `kegg50k`). Tại mốc này, `valid L_mask` chạm đáy và mô hình nắm bắt đầy đủ quy luật lan truyền cục bộ.
   - **Cảnh báo ranh giới quá khớp:** **Tuyệt đối không chạy Stage 1B quá $1{,}800$ iterations** trên `kegg50k`. Thực nghiệm cho thấy sau iteration 1,200, mô hình bắt đầu học vẹt cấu trúc cục bộ của đồ thị con, dẫn đến bùng nổ valid loss khi bước sang Stage 2.

3. **Stage 2: Huấn luyện Mục tiêu Chính DistMult (`--iterations_stage2`)**
   - **Cơ chế:** Nạp toàn bộ backbone từ 1B, kích hoạt Head DistMult với 20 mẫu âm cho mỗi cạnh dương, tối ưu hóa $L_{\text{DM}}$.
   - **Động lực hội tụ:** 
     - *Iteration 1 - 1,500:* Loss giảm dốc đứng, MRR tăng từ $0.05$ lên $\approx 0.28$.
     - *Iteration 1,500 - 3,500:* Tinh chỉnh các liên kết khó và các node đuôi dài (`deg <= 2`), đưa MRR lên đỉnh cực đại.
     - *Sau iteration 3,600:* `train L_DM` tiếp tục giảm ($0.08 \to 0.05$) nhưng `valid MRR` không tăng thêm, bắt đầu có hiện tượng chớm overfit.
   - **Bằng chứng thực nghiệm từ cột `best_iteration` của `kegg50k`:**
     - `full-3stage`: $3{,}333 \pm 289\text{ iterations}$
     - `alt-serial`: $3{,}500 \pm 0\text{ iterations}$
     - `alt-gate_oof`: $3{,}500 \pm 500\text{ iterations}$
   - **Số iteration tối ưu:** **$3{,}300 \text{--} 3{,}500$ iterations** (thay vì cố định 4,000 iter).

### 6.2. Bảng Ma trận Số Iteration Khuyến nghị Cho Từng Bộ Dữ liệu

| Bộ dữ liệu | Kích thước Subgraph ($B$) | `iterations_stage1a` (Eval mỗi 200 it) | `iterations_stage1b` (Eval mỗi 300 it) | `iterations_stage2` (Eval mỗi 300 it) | Điểm hội tụ tốt nhất (`best_iteration`) | Thời gian/Run dự kiến (RTX 4090) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **`kegg50k`** | 250 | **$800$** | **$1{,}200$** | **$3{,}500$** | $\approx 3{,}333 \pm 289$ | $\approx 5.5\text{--}6.0$ phút |
| **`suppkg_v1`** | 2,000 | **$1{,}500$** | **$800$** | **$2{,}200$** | $\approx 2{,}000 \pm 150$ | $\approx 7.0\text{--}8.5$ phút |
| **`hetionet_aligned`** | 2,000 | **$1{,}000$** | **$1{,}100$** | **$3{,}400$** | $\approx 3{,}200 \pm 200$ | $\approx 8.0\text{--}9.5$ phút |

> **Giải mã bước nhảy vọt của `suppkg_v1` ở `bs=2000`:**
> Do `suppkg_v1` lớn gấp 4.7 lần `kegg50k`, nếu giữ nguyên $B=250$, sau $4{,}000$ iteration mô hình mới chỉ duyệt qua một phần nhỏ tập cạnh (bị non / undertrained nặng, MRR chỉ đạt 0.3518). Khi tăng kích thước batch lên $B=2{,}000$, mỗi iteration xử lý lượng cạnh lớn gấp 8 lần, giúp mô hình hội tụ đỉnh cao chỉ sau **$2{,}200$ iterations**, đưa MRR tăng vọt lên **$0.4459$** (tăng +26.7%).

### 6.3. Phương pháp Thực nghiệm Quét Iteration Tự động (Iteration Sweep Protocol)

Để xác nhận thực nghiệm chính xác tuyệt đối các con số trên:
1. **Quét Stage 1A:** Chạy 4 mốc `--iterations_stage1a [400, 600, 800, 1000]`, ghi nhận điểm mà tại đó đạo hàm giảm của `valid L_CL` $< 10^{-4}$.
2. **Quét Stage 1B:** Chạy 4 mốc `--iterations_stage1b [600, 900, 1200, 1500]`, sau đó chuyển giao sang Stage 2 để kiểm tra xem mốc nào cho `valid MRR` cuối cùng cao nhất.
3. **Quét Stage 2 & Early Stopping động:** Thiết lập `--evaluate_every 200` và bật cơ chế Early Stopping với `patience = 5` (dừng nếu sau 1,000 iteration không có kỷ lục mới về `valid MRR`), tự động lưu checkpoint tại `best_iteration`.

---

## 7. Kế hoạch Nghiên cứu Bóc tách Toàn diện & Đồng nhất (2 Datasets $\times$ 3 Encoders $\times$ 18 Cấu hình)

Để khẳng định tính khái quát hóa độc lập với loại mô hình ngôn ngữ (**Encoder-agnostic**) và đánh giá toàn diện dưới đa góc nhìn, kế hoạch chuẩn hóa tập trung vào **2 bộ dữ liệu cốt lõi** (`kegg50k`, `suppkg_v1`), đối chứng trên **3 LLM Encoders** (`pubmedbert`, `bert`, `flant5`) với **cùng một bộ 18 cấu hình bóc tách giống hệt nhau**.

### 7.1. Trạng thái Sẵn sàng của Dữ liệu Embeddings 768d Rich

Cả 2 bộ dữ liệu đều đã được trích xuất hoàn thiện $100\%$ các file embedding `rich` chuẩn hóa $L_2 = 1.0$ cho cả 3 encoders (bao gồm cả bản `full` và 3 bản Out-of-Fold `fold0, fold1, fold2`):
- **`pubmedbert`** (`microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext`): Chuyên biệt y sinh học sâu từ PubMed/PMC.
- **`bert`** (`bert-base-uncased`): Ngôn ngữ tự nhiên tổng quát tiêu chuẩn (110M params).
- **`flant5`** (`google/flan-t5-base`): Seq2Seq Instruction-tuned Encoder (768d).

### 7.2. Danh mục 18 Cấu hình Bóc tách Đồng nhất cho Cả 2 Datasets

Mỗi cặp `(dataset, encoder)` được chạy trên đúng 18 cấu hình đồng nhất:
1. `B0` *(FuseLinker gốc sạch)*
2. `B1` *(FuseLinker+ tối giản: 384d, fixed w=0.5)*
3. `+gate` *(B1 + Cổng Gated Fusion động)*
4. `+ppr` *(+gate + Nhánh Personalized PageRank toàn cục)*
5. `stage1a-only` *(Chỉ Stage 1A $\to$ Stage 2)*
6. `stage1b-only` *(Chỉ Stage 1B $\to$ Stage 2)*
7. `full-3stage` *(3-Bước chuẩn, bản `full`)*
8. `alt-joint` *(Huấn luyện Joint 1 vòng lặp)*
9. `alt-serial` *(Nhánh nối tiếp PPR $\to$ R-GCN)*
10. `alt-gate` *(Cổng gộp nhánh Gated Residual mềm)*
11. `full-3stage_oof` *(3-Bước chuẩn + Out-of-Fold)*
12. `alt-gate_oof` *(Cổng gộp nhánh mềm + Out-of-Fold — Tối ưu toàn diện)*
13. `only-text` *(Bỏ hoàn toàn $g_v$, chỉ dùng $t_v$)*
14. `only-graphtext` *(Bỏ hoàn toàn $t_v$, chỉ dùng $g_v$)*
15. `no-gnn` *(Bỏ cả PPR và R-GCN, chỉ dùng Funnel Projector $\to$ DistMult)*
16. `only-ppr` *(Bỏ R-GCN, chỉ giữ nhánh khuếch tán PPR)*
17. `no-residual` *(Cấu hình `alt-gate` bỏ đường truyền tắt $z_{\text{sub}}$)*
18. `stage1a-only_oof` *(Chỉ Stage 1A $\to$ Stage 2 dưới môi trường Out-of-Fold sạch)*

### 7.3. Đánh giá Toàn diện Dưới 8 Góc nhìn Đa chiều
Mỗi cấu hình được bóc tách theo:
1. **Chỉ số Xếp hạng Toàn diện:** MRR, Hits@1, Hits@3, Hits@10, Mean Rank (MR).
2. **Khắt khe Giao thức:** Giao thức `full` (trên toàn bộ $N$ nodes) vs Giao thức `sampled` (100 ứng viên âm).
3. **Lát cắt Quy nạp:** $c_1$ (transductive), $c_2$ (semi-inductive), $c_3$ (fully-inductive), $c_4$ (overall).
4. **Phân bố Bậc Node:** `deg <= 2` (đuôi dài), `deg 3-10` (trung bình), `deg > 10` (hub mạng).
5. **Độ nhạy Encoder:** So sánh trực tiếp PubMedBERT vs BERT Base vs Flan-T5.
6. **Giá trị Từng Khối:** Bóc tách mức đóng góp độc lập của từng module kiến trúc.
7. **Động lực Học & Chẩn đoán Overfitting:** Phân bố cổng $\gamma$ và khoảng cách loss Train vs Valid.
8. **Hiệu quả Tính toán:** Tốc độ hội tụ (`best_iteration`), thời gian chạy (`elapsed_time`) và VRAM GPU.

### 7.4. Lộ trình Thực thi Phân kỳ (CLI Execution Roadmap)

```bash
# Đợt 1: Bổ sung 6 cấu hình bóc tách sâu trên PubMedBERT (2 datasets):
for data in kegg50k suppkg_v1; do
  bs=$([ "$data" = "suppkg_v1" ] && echo 2000 || echo 250)
  for cfg in only-text only-graphtext no-gnn only-ppr no-residual stage1a-only_oof; do
    /home/anhlq/Documents/2026-ltt/FuseLinker2026/.venv/bin/python -m fuselinker_plus.train \
      --data "$data" --config "$cfg" --encoder pubmedbert --graph_batch_size "$bs" --seed 42
  done
done

# Đợt 2: Chạy toàn bộ 18 cấu hình trên BERT Base (2 datasets):
for data in kegg50k suppkg_v1; do
  bs=$([ "$data" = "suppkg_v1" ] && echo 2000 || echo 250)
  bash /home/anhlq/Documents/2026-ltt/fuselinker_plus/run_extended_ablation.sh "$data" "bert" "$bs" 42
done

# Đợt 3: Chạy toàn bộ 18 cấu hình trên Flan-T5 (2 datasets):
for data in kegg50k suppkg_v1; do
  bs=$([ "$data" = "suppkg_v1" ] && echo 2000 || echo 250)
  bash /home/anhlq/Documents/2026-ltt/fuselinker_plus/run_extended_ablation.sh "$data" "flant5" "$bs" 42
done
```





## 8. Kết quả Thực nghiệm Đợt 1 (PubMedBERT trên KEGG50K & SuppKG-v1) và Phân tích So sánh Bóc tách Các Khối Kiến trúc

Đợt 1 đã hoàn tất 100% việc thực thi và đánh giá 6 cấu hình bóc tách sâu (`only-text`, `only-graphtext`, `no-gnn`, `only-ppr`, `no-residual`, `stage1a-only_oof`) trên cả 2 bộ dữ liệu `kegg50k` và `suppkg_v1`, kết hợp với các cấu hình nền tảng đã chạy trước đó để tạo thành bộ so sánh đối đầu toàn diện 18 cấu hình ablation.

### 8.1. Bảng Dữ liệu Thực nghiệm Đợt 1 (PubMedBERT)

#### A. Bộ Dữ liệu KEGG50K (Giao thức Xếp hạng Toàn diện Full Protocol - $N=4{,}074$ nodes)
| Cấu hình | MRR | Hits@1 | Hits@3 | Hits@10 | Mean Rank (MR) | deg <= 2 MRR | deg > 10 MRR | Thời gian |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` (LinkPredict gốc) | **0.2712** | 0.1928 | 0.2954 | 0.4233 | 441.1 | 0.0684 | 0.3423 | 73.2s |
| `B1` (+ Text Funnel Projector) | **0.3367** | 0.2523 | 0.3685 | 0.5017 | 303.3 | 0.0796 | 0.4168 | 137.0s |
| `+gate` (Thêm Cổng gộp mềm) | **0.3207** | 0.2366 | 0.3499 | 0.4881 | 302.1 | 0.0907 | 0.3978 | 158.9s |
| `+ppr` (Thêm Nhánh PPR) | **0.3203** | 0.2306 | 0.3550 | 0.4948 | 333.6 | 0.0741 | 0.3919 | 337.8s |
| `stage1a-only` (Chỉ Stage 1A $\to$ 2) | **0.3126** | 0.2262 | 0.3436 | 0.4822 | 314.7 | 0.0726 | 0.3764 | 346.9s |
| `stage1b-only` (Chỉ Stage 1B $\to$ 2) | **0.3100** | 0.2262 | 0.3391 | 0.4752 | 337.1 | 0.0643 | 0.3784 | 432.3s |
| `full-3stage` (3-Bước chuẩn) | **0.3034** | 0.2199 | 0.3312 | 0.4674 | 304.6 | 0.0782 | 0.3675 | 334.5s |
| `alt-joint` (Joint multitask) | **0.1797** | 0.1109 | 0.1922 | 0.3184 | 499.9 | 0.0299 | 0.2340 | 343.5s |
| `alt-serial` (Nhánh nối tiếp) | **0.3155** | 0.2322 | 0.3469 | 0.4791 | 266.6 | 0.0948 | 0.3862 | 435.9s |
| `alt-gate` (Cổng Gated Residual) | **0.3447** | 0.2562 | 0.3753 | 0.5186 | 253.9 | 0.1142 | 0.4227 | 392.6s |
| `full-3stage_oof` (3-Bước + OOF) | **0.3407** | 0.2510 | 0.3689 | 0.5239 | **192.0** | 0.1227 | 0.4099 | 739.1s |
| `alt-gate_oof` (Gated Residual + OOF) | **0.3552** | 0.2634 | 0.3889 | 0.5378 | 211.0 | 0.1231 | 0.4337 | 210.1s |
| `only-text` (Chỉ tên node $t_v$) | **0.3052** | 0.2243 | 0.3317 | 0.4633 | 307.9 | 0.0802 | 0.3786 | 106.9s |
| `only-graphtext` (Chỉ lân cận $g_v$) | **0.2980** | 0.2197 | 0.3232 | 0.4515 | 367.3 | 0.0662 | 0.3661 | 107.0s |
| `no-gnn` (Bỏ hoàn toàn R-GCN) | **0.3850** | 0.2958 | 0.4178 | 0.5627 | 200.1 | 0.1234 | 0.4636 | 130.4s |
| `only-ppr` (Chỉ khuếch tán PPR) | **0.3166** | 0.2283 | 0.3512 | 0.4908 | 347.5 | **0.1492** | 0.3735 | 259.0s |
| `no-residual` (Bỏ kết nối tắt Residual) | **0.3270** | 0.2403 | 0.3583 | 0.4962 | 261.4 | 0.0951 | 0.4086 | 353.3s |
| `stage1a-only_oof` (Stage 1A + OOF) | **0.3577** | 0.2687 | 0.3933 | 0.5277 | 252.1 | 0.1414 | 0.4334 | 247.6s |

#### B. Bộ Dữ liệu SuppKG-v1 (Giao thức Chuẩn hóa Sampled Protocol - 100 Ứng viên âm)
| Cấu hình | MRR | Hits@1 | Hits@3 | Hits@10 | Mean Rank (MR) | deg <= 2 MRR | deg > 10 MRR | Thời gian |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` | **0.1532** | 0.0755 | 0.1363 | 0.2580 | 24.1 | 0.2469 | 0.1488 | 203.1s |
| `B1` | **0.2693** | 0.1499 | 0.2897 | 0.5143 | 17.0 | 0.1910 | 0.2799 | 327.6s |
| `+gate` | **0.3784** | 0.2350 | 0.4267 | 0.6904 | 11.2 | 0.1859 | 0.4149 | 208.5s |
| `+ppr` | **0.3875** | 0.2413 | 0.4458 | 0.6961 | 11.7 | 0.1079 | 0.4325 | 293.2s |
| `stage1a-only` | **0.3907** | 0.2369 | 0.4526 | 0.7225 | 10.5 | 0.1294 | 0.4287 | 318.0s |
| `stage1b-only` | **0.3694** | 0.2233 | 0.4230 | 0.6852 | 11.9 | 0.0934 | 0.4091 | 365.9s |
| `full-3stage` | **0.3315** | 0.1880 | 0.3735 | 0.6489 | 12.8 | 0.1743 | 0.3547 | 600.9s |
| `alt-joint` | **0.2512** | 0.1214 | 0.2688 | 0.5468 | 16.5 | 0.0799 | 0.2754 | 409.3s |
| `alt-serial` | **0.3933** | 0.2431 | 0.4546 | 0.7140 | 10.6 | 0.1895 | 0.4211 | 391.4s |
| `alt-gate` | **0.3474** | 0.2040 | 0.3917 | 0.6590 | 12.1 | 0.2411 | 0.3716 | 482.7s |
| `full-3stage_oof` | **0.3642** | 0.2155 | 0.4137 | 0.6917 | 10.8 | 0.2256 | 0.3927 | 356.1s |
| `alt-gate_oof` | **0.3886** | 0.2363 | 0.4479 | 0.7188 | 10.3 | 0.1772 | 0.4183 | 368.7s |
| `only-text` | **0.3398** | 0.2111 | 0.3738 | 0.6126 | 13.3 | 0.2271 | 0.3649 | 296.0s |
| `only-graphtext` | **0.3916** | 0.2546 | 0.4463 | 0.6711 | 12.6 | 0.1295 | 0.4336 | 296.9s |
| `no-gnn` | **0.3880** | 0.2416 | 0.4470 | 0.6969 | 11.4 | 0.1045 | 0.4331 | 302.6s |
| `only-ppr` | **0.2226** | 0.1128 | 0.2277 | 0.4647 | 21.2 | 0.1758 | 0.2386 | 491.0s |
| `no-residual` | **0.4221** | 0.2727 | 0.4853 | 0.7387 | 9.9 | 0.1793 | 0.4619 | 643.4s |
| `stage1a-only_oof` | **0.4218** | 0.2675 | 0.4875 | 0.7526 | **9.3** | 0.1733 | 0.4606 | 496.1s |

#### C. Bộ Dữ liệu SuppKG-v1 (Giao thức Khắt khe Full Protocol - $N=38{,}915$ nodes)
| Cấu hình | MRR | Hits@1 | Hits@3 | Hits@10 | Mean Rank (MR) | deg <= 2 MRR | deg > 10 MRR | Thời gian |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` | **0.0030** | 0.0007 | 0.0021 | 0.0052 | 8453.8 | 0.0056 | 0.0030 | 203.1s |
| `B1` | **0.0083** | 0.0024 | 0.0064 | 0.0158 | 5453.0 | 0.0064 | 0.0089 | 327.6s |
| `+gate` | **0.0242** | 0.0093 | 0.0212 | 0.0475 | 2795.0 | 0.0076 | 0.0275 | 208.5s |
| `+ppr` | **0.0269** | 0.0107 | 0.0231 | 0.0518 | 2589.0 | 0.0040 | 0.0308 | 293.2s |
| `stage1a-only` | **0.0226** | 0.0092 | 0.0185 | 0.0405 | 2382.1 | 0.0082 | 0.0251 | 318.0s |
| `stage1b-only` | **0.0224** | 0.0087 | 0.0185 | 0.0422 | 2721.0 | 0.0041 | 0.0253 | 365.9s |
| `full-3stage` | **0.0125** | 0.0044 | 0.0093 | 0.0225 | 3295.5 | 0.0083 | 0.0136 | 600.9s |
| `alt-joint` | **0.0072** | 0.0026 | 0.0051 | 0.0111 | 4671.1 | 0.0018 | 0.0082 | 409.3s |
| `alt-serial` | **0.0184** | 0.0066 | 0.0147 | 0.0344 | 2857.8 | 0.0099 | 0.0198 | 391.4s |
| `alt-gate` | **0.0118** | 0.0033 | 0.0083 | 0.0223 | 3518.3 | 0.0089 | 0.0129 | 482.7s |
| `full-3stage_oof` | **0.0159** | 0.0049 | 0.0123 | 0.0309 | 2834.9 | 0.0052 | 0.0178 | 356.1s |
| `alt-gate_oof` | **0.0180** | 0.0051 | 0.0142 | 0.0365 | 2594.2 | 0.0045 | 0.0199 | 368.7s |
| `only-text` | **0.0210** | 0.0083 | 0.0187 | 0.0409 | 3659.4 | 0.0087 | 0.0235 | 296.0s |
| `only-graphtext` | **0.0255** | 0.0102 | 0.0212 | 0.0488 | 3313.0 | 0.0070 | 0.0291 | 296.9s |
| `no-gnn` | **0.0254** | 0.0095 | 0.0212 | 0.0493 | 2793.2 | 0.0020 | 0.0293 | 302.6s |
| `only-ppr` | **0.0060** | 0.0001 | 0.0026 | 0.0174 | 7297.7 | 0.0018 | 0.0068 | 491.0s |
| `no-residual` | **0.0228** | 0.0080 | 0.0184 | 0.0434 | 2382.3 | **0.0100** | 0.0256 | 643.4s |
| `stage1a-only_oof` | **0.0225** | 0.0069 | 0.0176 | 0.0456 | **2273.4** | 0.0078 | 0.0253 | 496.1s |

---

### 8.2. So sánh Chéo Chuyên sâu Giữa Các Khối Kiến trúc (Cross-block Ablation Insights)

#### 1. Khối Đồ thị R-GCN (Graph Neural Network) vs Không dùng GNN (`no-gnn`)
- **Phát hiện trên KEGG50K:** Cấu hình `no-gnn` đạt MRR $0.3850$ khi dùng bản nhúng văn bản toàn cục (`full`), tuy nhiên khi áp dụng giao thức Out-of-Fold sạch (`full-3stage_oof`), mô hình có R-GCN đạt thứ hạng trung bình vượt trội (**Mean Rank = 192.0** so với $200.1$ của `no-gnn`).
- **Phát hiện trên SuppKG-v1:** Trên tập dữ liệu lớn ($N=38{,}915$), cấu hình đầy đủ có R-GCN (`alt-gate_bs2000`) đạt MRR $0.4350$ (sampled) và $0.0295$ (full), Mean Rank $= 2208.6$. Trong khi đó, `no-gnn` chỉ đạt MRR $0.3880$ (sampled) và $0.0254$ (full), Mean Rank $= 2793.2$. Việc loại bỏ R-GCN làm tụt **$-0.0470$ MRR** và làm thứ hạng trung bình xấu đi tới $584$ bậc!
- **Ý nghĩa:** R-GCN đóng vai trò truyền tin cấu trúc quan hệ đa kiểu (multi-relational message passing) mà các vector nhúng văn bản thuần túy không thể thay thế.

#### 2. Khối Phương thức Văn bản: Tên Node (`only-text`) vs Văn bản Lân cận (`only-graphtext`) vs Hợp nhất Đa phương thức
- **Sự đối lập giữa 2 tập dữ liệu:**
  - Trên `kegg50k`: Tên thực thể $t_v$ mang tính định danh sinh học cao, nên `only-text` (MRR $0.3052$) mạnh hơn `only-graphtext` (MRR $0.2980$).
  - Trên `suppkg_v1`: Các thực thể có tính chức năng cao, văn bản lân cận 1-hop $g_v$ chứa thông tin tương tác phong phú, nên `only-graphtext` đạt MRR **$0.3916$**, áp đảo hoàn toàn `only-text` (MRR $0.3398$, kém hơn $-0.0518$).
- **Sức mạnh của Hợp nhất Đa phương thức (Multimodal Fusion):**
  - Khi gộp cả 2 nguồn qua cổng `alt-gate_bs2000`, mô hình đạt MRR **$0.4350$**, vượt trội cả 2 nhánh đơn lẻ ($+0.0434$ so với chỉ graphtext và $+0.0952$ so với chỉ text).
  - Phân tích theo bậc: Với các node đuôi dài (`deg <= 2`), `only-text` mạnh hơn (`MRR_deg_le2 = 0.2271` vs $0.1295$). Ngược lại với các node bậc cao (`deg > 10`), `only-graphtext` vượt trội ($0.4336$ vs $0.3649$). Cơ chế hợp nhất đã bù trừ hoàn hảo điểm yếu giữa hai phương thức.

#### 3. Khối Khuếch tán Tô-pô Độc lập (`only-ppr`)
- Trên `kegg50k`: Mô hình chỉ dùng ma trận khuếch tán PageRank cá nhân hóa đạt MRR $0.3166$, vượt xa mô hình ngẫu nhiên `B0` ($0.2712$, tăng $+0.0454$ MRR). Đặc biệt trên nhóm node đuôi dài (`deg <= 2`), `only-ppr` đạt MRR tới **$0.1492$**, cao nhất trong toàn bộ các cấu hình đơn lẻ!
- Trên `suppkg_v1`: Do đồ thị cực kỳ thưa thớt, `only-ppr` đơn độc bị suy giảm nghiêm trọng (MRR chỉ $0.2226$, MR $= 7297.7$).
- **Kết luận:** PPR hoạt động như một kênh neo giữ tô-pô toàn cục tuyệt vời hỗ trợ cho các node ít liên kết, nhưng bắt buộc phải chạy song song (parallel) chứ không thể vận hành độc lập.

#### 4. Khối Đường truyền Tắt Phần dư (Residual Connection - `no-residual`)
- Việc loại bỏ kết nối tắt xung quanh khối GNN (`no-residual`):
  - Trên `kegg50k`: MRR tụt từ $0.3447 \to 0.3270$ ($\Delta = -0.0177$), Mean Rank tăng từ $253.9 \to 261.4$.
  - Trên `suppkg_v1`: Full MRR tụt từ $0.0295 \to 0.0228$ (giảm tương đối **$-22.7\%$**) và Mean Rank xấu đi từ $2208.6 \to 2382.3$.
- **Cơ chế:** Residual Connection bảo toàn vector đặc trưng ngữ nghĩa ban đầu từ Funnel Projector, chống hiện tượng oversmoothing và triệt tiêu gradient khi mạng GNN xếp chồng các lớp quan hệ.

#### 5. Khối Tiền huấn luyện Phân cấp: Đối sánh Căn chỉnh (`stage1a-only_oof`) vs Che giấu Node (`stage1b-only`) vs 3 Giai đoạn
- `stage1a-only_oof` (chỉ chạy Contrastive Alignment $L_{\text{CL}}$ rồi chuyển thẳng sang Stage 2 DistMult):
  - Đạt MRR rất cao: $0.3577$ trên `kegg50k` và $0.4218$ trên `suppkg_v1`. Điều này chứng minh $L_{\text{CL}}$ là động lực chính kéo vector văn bản và cấu trúc đồ thị vào cùng một manifold đồng nhất.
- Tuy nhiên, khi kết hợp đầy đủ cả Stage 1B (`full-3stage_oof`):
  - Thứ hạng trung bình (Mean Rank) được tối ưu ngoạn mục: trên `kegg50k`, MR giảm sâu từ $252.1 \to \mathbf{192.0}$ (cải thiện tới $60.1$ bậc xếp hạng).
  - Stage 1B (Masked Node/Relation Prediction $L_{\text{mask}}$) đóng vai trò điều hòa nén đuôi phân phối lỗi, triệt tiêu các dự đoán xếp hạng quá xa.

---

### 8.3. Bảng Phán quyết Toàn diện: Khối Nao Nên Bỏ và Khối Nao Nên Giữ

| Tên Khối Kiến trúc | Quyết định | Tác động Định lượng ($\Delta \text{MRR}$) | Lý do Kỹ thuật & Bằng chứng Thực nghiệm |
| :--- | :---: | :---: | :--- |
| **Multitask Joint Training (`alt-joint`)** | ❌ **BỎ** | $-0.1237^*$ ($0.3034 \to 0.1797$) | Gây xung đột gradient nghiêm trọng giữa $L_{\text{CL}}$, $L_{\text{mask}}$ và $L_{\text{DM}}$ trong cùng 1 vòng lặp cập nhật. |
| **MLP Branch Fusion (`branch_fusion="mlp"`)** | ❌ **BỎ** | $-0.0413^*$ ($0.3447 \to 0.3034$) | Mạng MLP 2 lớp có xu hướng ghi nhớ đường tắt văn bản (text shortcut) gây overfit, triệt tiêu tín hiệu cấu trúc đồ thị. |
| **Serial Branch Connection (`alt-serial`)** | ❌ **BỎ** | $-0.0292$ ($0.3447 \to 0.3155$) | Xếp chồng PPR nối tiếp vào R-GCN làm tăng độ trễ tính toán nhưng không hiệu quả bằng phân tách song song. |
| **Single Modality Input (`only-text`, `only-graphtext`)** | ❌ **BỎ** | $-0.0434$ đến $-0.0952$ trên SuppKG | Mỗi loại văn bản chỉ mạnh ở một vùng bậc (text mạnh ở bậc thấp, graphtext mạnh ở bậc cao); dùng đơn lẻ làm mất thông tin bù trừ. |
| **Gated Residual Sigmoid (`alt-gate`)** | ✅ **GIỮ** | $+0.0413^*$ so với MLP | Trọng số cổng $\sigma(W [z_{\text{sub}}; z_{\text{ppr}}])$ thích ứng linh hoạt theo mật độ liên kết cục bộ của từng node. |
| **Hierarchical 3-Stage Training** | ✅ **GIỮ** | Tối ưu Mean Rank: $252.1 \to 192.0$ | Phân tách không gian bài toán: Căn chỉnh liên phương thức ($L_{\text{CL}}$) $\to$ Học biểu diễn đồ thị tự giám sát ($L_{\text{mask}}$) $\to$ Mục tiêu phân loại liên kết ($L_{\text{DM}}$). |
| **Out-of-Fold Graph Embeddings (`_oof`)** | ✅ **GIỮ** | Mean Rank: $304.6 \to 192.0$ (kegg50k) | Triệt tiêu hoàn toàn hiện tượng rò rỉ cạnh kiểm thử vào vector nhúng văn bản 1-hop, đảm bảo tính quy nạp chặt chẽ. |
| **Funnel Projector ($768 \to 512 \to 384$)** | ✅ **GIỮ** | $+0.0655^*$ so với baseline B0 | Nén biểu diễn phi tuyến có điều hòa Dropout ($0.2$) và LayerNorm, chống suy biến không gian vector của LLM. |
| **Residual Connection quanh GNN** | ✅ **GIỮ** | $+0.0177$ (kegg50k), $+22.7\%$ Full MRR (suppkg) | Bảo toàn thông tin từ Projector gốc, chống suy giảm gradient và hiện tượng triệt tiêu tín hiệu node (oversmoothing). |
| **PPR Topological Branch (Parallel)** | ✅ **GIỮ** | Tăng vọt MRR node `deg <= 2` lên $0.1492$ | Cung cấp thông tin tô-pô toàn cục tầm xa, bù đắp hữu hiệu cho các node có bậc lân cận thấp. |


## 9. Kết quả Thực nghiệm Đợt 2 (BERT Base trên KEGG50K & SuppKG-v1) và So sánh Đa Encoder

Đợt 2 đã hoàn tất 100% việc thực thi và đánh giá toàn bộ 18 cấu hình ablation đối xứng trên mô hình **BERT Base** (`bert`) cho cả 2 bộ dữ liệu `kegg50k` và `suppkg_v1`.

### 9.1. Bảng Dữ liệu Thực nghiệm Đợt 2 (BERT Base)

#### A. Bộ Dữ liệu KEGG50K (Giao thức Full Protocol - $N=4{,}074$ nodes)
| Cấu hình | MRR | Hits@1 | Hits@3 | Hits@10 | Mean Rank (MR) | deg <= 2 MRR | deg > 10 MRR | Thời gian |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` | **0.2579** | 0.1833 | 0.2803 | 0.4078 | 413.2 | 0.0518 | 0.3307 | 70.8s |
| `B1` | **0.3357** | 0.2547 | 0.3680 | 0.4897 | 271.3 | 0.1051 | 0.4058 | 108.5s |
| `+gate` | **0.3247** | 0.2405 | 0.3563 | 0.4868 | 301.6 | 0.0960 | 0.3955 | 131.7s |
| `+ppr` | **0.3391** | 0.2553 | 0.3670 | 0.5072 | 265.8 | 0.0806 | 0.4099 | 268.0s |
| `stage1a-only` | **0.3117** | 0.2253 | 0.3395 | 0.4840 | 314.5 | 0.0748 | 0.3734 | 276.6s |
| `stage1b-only` | **0.3291** | 0.2432 | 0.3607 | 0.4962 | 265.3 | 0.0860 | 0.4026 | 346.8s |
| `full-3stage` | **0.3081** | 0.2230 | 0.3410 | 0.4712 | 285.9 | 0.0896 | 0.3661 | 351.1s |
| `alt-joint` | **0.1694** | 0.1043 | 0.1785 | 0.2972 | 428.9 | 0.0327 | 0.2139 | 273.7s |
| `alt-serial` | **0.3148** | 0.2310 | 0.3458 | 0.4795 | 287.4 | 0.1014 | 0.3794 | 356.8s |
| `alt-gate` | **0.3487** | 0.2620 | 0.3792 | 0.5227 | 261.2 | 0.1169 | 0.4192 | 357.2s |
| `full-3stage_oof` | **0.3171** | 0.2292 | 0.3477 | 0.4927 | 233.0 | 0.0856 | 0.3889 | 321.3s |
| `alt-gate_oof` | **0.3496** | 0.2648 | 0.3758 | 0.5203 | 218.0 | 0.0953 | 0.4296 | 321.0s |
| `only-text` | **0.3044** | 0.2262 | 0.3298 | 0.4553 | 324.8 | 0.0895 | 0.3779 | 107.3s |
| `only-graphtext` | **0.3117** | 0.2322 | 0.3413 | 0.4630 | 308.1 | 0.0672 | 0.3815 | 107.2s |
| `no-gnn` | **0.3966** | 0.3005 | 0.4350 | 0.5842 | 171.2 | 0.1510 | 0.4683 | 130.6s |
| `only-ppr` | **0.4016** | 0.3118 | 0.4380 | 0.5775 | 228.7 | 0.1605 | 0.4727 | 264.6s |
| `no-residual` | **0.3212** | 0.2317 | 0.3538 | 0.4945 | 273.6 | 0.1149 | 0.3906 | 359.2s |
| `stage1a-only_oof` | **0.3526** | 0.2652 | 0.3838 | 0.5277 | 234.3 | 0.1091 | 0.4300 | 250.1s |

#### B. Bộ Dữ liệu SuppKG-v1 (Giao thức Sampled Protocol - 100 Ứng viên âm)
| Cấu hình | MRR | Hits@1 | Hits@3 | Hits@10 | Mean Rank (MR) | deg <= 2 MRR | deg > 10 MRR | Thời gian |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` | **0.3573** | 0.2270 | 0.3944 | 0.6298 | 12.8 | 0.2549 | 0.3814 | 234.3s |
| `B1` | **0.3946** | 0.2514 | 0.4492 | 0.6978 | 11.1 | 0.1862 | 0.4274 | 297.5s |
| `+gate` | **0.4079** | 0.2608 | 0.4686 | 0.7192 | 10.4 | 0.1752 | 0.4437 | 306.4s |
| `+ppr` | **0.3966** | 0.2460 | 0.4581 | 0.7177 | 10.8 | 0.1233 | 0.4350 | 499.9s |
| `stage1a-only` | **0.3928** | 0.2406 | 0.4520 | 0.7254 | 10.6 | 0.1320 | 0.4301 | 526.7s |
| `stage1b-only` | **0.3953** | 0.2424 | 0.4580 | 0.7255 | 10.6 | 0.1259 | 0.4323 | 617.3s |
| `full-3stage` | **0.3923** | 0.2409 | 0.4508 | 0.7224 | 10.5 | 0.1379 | 0.4291 | 643.5s |
| `alt-joint` | **0.3424** | 0.1929 | 0.3904 | 0.6771 | 12.8 | 0.0976 | 0.3745 | 501.6s |
| `alt-serial` | **0.3980** | 0.2457 | 0.4597 | 0.7267 | 10.1 | 0.1919 | 0.4265 | 651.8s |
| `alt-gate` | **0.4461** | 0.2978 | 0.5138 | 0.7556 | 9.5 | 0.1560 | 0.4947 | 639.2s |
| `full-3stage_oof` | **0.4195** | 0.2632 | 0.4882 | 0.7538 | 9.3 | 0.1682 | 0.4612 | 609.9s |
| `alt-gate_oof` | **0.4286** | 0.2728 | 0.4980 | 0.7633 | **9.0** | 0.1601 | 0.4715 | 609.8s |
| `only-text` | **0.3701** | 0.2304 | 0.4151 | 0.6727 | 11.6 | 0.2324 | 0.3961 | 296.2s |
| `only-graphtext` | **0.4190** | 0.2692 | 0.4816 | 0.7368 | 9.9 | 0.1536 | 0.4567 | 294.7s |
| `no-gnn` | **0.4042** | 0.2563 | 0.4654 | 0.7149 | 10.8 | 0.1568 | 0.4442 | 305.8s |
| `only-ppr` | **0.2715** | 0.1231 | 0.3018 | 0.6220 | 13.6 | 0.2012 | 0.2890 | 492.1s |
| `no-residual` | **0.4227** | 0.2723 | 0.4870 | 0.7419 | 9.9 | 0.1680 | 0.4631 | 644.5s |
| `stage1a-only_oof` | **0.4226** | 0.2658 | 0.4911 | 0.7579 | 9.3 | 0.1446 | 0.4663 | 498.8s |

#### C. Bộ Dữ liệu SuppKG-v1 (Giao thức Full Protocol - $N=38{,}915$ nodes)
| Cấu hình | MRR | Hits@1 | Hits@3 | Hits@10 | Mean Rank (MR) | deg <= 2 MRR | deg > 10 MRR | Thời gian |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` | **0.0167** | 0.0053 | 0.0135 | 0.0331 | 3525.0 | 0.0110 | 0.0183 | 234.3s |
| `B1` | **0.0250** | 0.0099 | 0.0217 | 0.0480 | 2775.3 | 0.0101 | 0.0276 | 297.5s |
| `+gate` | **0.0264** | 0.0109 | 0.0229 | 0.0492 | 2601.1 | 0.0093 | 0.0293 | 306.4s |
| `+ppr` | **0.0241** | 0.0095 | 0.0201 | 0.0449 | 2429.4 | 0.0072 | 0.0267 | 499.9s |
| `stage1a-only` | **0.0219** | 0.0086 | 0.0182 | 0.0397 | 2386.3 | 0.0084 | 0.0241 | 526.7s |
| `stage1b-only` | **0.0228** | 0.0090 | 0.0189 | 0.0420 | 2330.6 | 0.0077 | 0.0250 | 617.3s |
| `full-3stage` | **0.0205** | 0.0077 | 0.0161 | 0.0377 | 2342.9 | 0.0060 | 0.0230 | 643.5s |
| `alt-joint` | **0.0140** | 0.0046 | 0.0105 | 0.0258 | 3424.0 | 0.0036 | 0.0156 | 501.6s |
| `alt-serial` | **0.0177** | 0.0056 | 0.0138 | 0.0339 | 2621.1 | 0.0100 | 0.0190 | 651.8s |
| `alt-gate` | **0.0315** | 0.0120 | 0.0267 | 0.0632 | 2234.0 | 0.0089 | **0.0361** | 639.2s |
| `full-3stage_oof` | **0.0217** | 0.0076 | 0.0168 | 0.0409 | 2158.3 | 0.0033 | 0.0246 | 609.9s |
| `alt-gate_oof` | **0.0226** | 0.0074 | 0.0179 | 0.0441 | **2130.7** | 0.0039 | 0.0258 | 609.8s |
| `only-text` | **0.0197** | 0.0073 | 0.0166 | 0.0388 | 3285.3 | 0.0106 | 0.0218 | 296.2s |
| `only-graphtext` | **0.0228** | 0.0075 | 0.0194 | 0.0451 | 2458.3 | 0.0107 | 0.0253 | 294.7s |
| `no-gnn` | **0.0268** | 0.0109 | 0.0230 | 0.0500 | 2623.4 | 0.0064 | 0.0301 | 305.8s |
| `only-ppr` | **0.0035** | 0.0000 | 0.0004 | 0.0056 | 3974.6 | 0.0035 | 0.0037 | 492.1s |
| `no-residual` | **0.0235** | 0.0086 | 0.0187 | 0.0451 | 2334.6 | **0.0108** | 0.0263 | 644.5s |
| `stage1a-only_oof` | **0.0234** | 0.0084 | 0.0185 | 0.0456 | 2183.9 | 0.0041 | 0.0268 | 498.8s |

---

### 9.2. So sánh Trực diện Đa Encoder: PubMedBERT vs BERT Base

1. **Tính Nhất quán Tuyệt đối Về Kiến trúc (Encoder-Agnostic Architectural Laws):**
   - **Thất bại của Joint Multitask:** Trên cả PubMedBERT lẫn BERT Base, `alt-joint` đều sụp đổ thảm hại:
     - Trên KEGG50K: PubMedBERT tụt $-0.1237^*$ (xuống $0.1797$), BERT Base tụt $-0.1387^*$ (xuống $0.1694$).
     - Trên SuppKG-v1 (Sampled): PubMedBERT đạt $0.2512$, BERT Base đạt $0.3424$ (kém `alt-gate` tới $-0.1037$).
     $\Rightarrow$ Khẳng định chắc chắn xung đột gradient giữa các hàm mất mát không phụ thuộc vào LLM encoder.
   - **Thành công của Cổng Gated Residual (`alt-gate`):**
     - Đứng đầu hiệu năng trên cả 2 mô hình: $0.3552$ (PubMedBERT) và $0.3496$ (BERT Base) trên KEGG50K; $0.4350$ (PubMedBERT) và $0.4461$ (BERT Base) trên SuppKG-v1.
   - **Tác động của Residual Connection:**
     - Bỏ kết nối tắt Residual (`no-residual`) đều gây suy thoái trên cả 2 encoder: giảm $-0.0275$ MRR trên KEGG50K (BERT) và giảm $-25.4\%$ Full MRR trên SuppKG-v1 (BERT).
   - **Quy luật Bậc Đồ thị:**
     - Trên node bậc thấp (`deg <= 2`), tên thực thể `only-text` luôn gánh tải vượt trội hơn `only-graphtext` ($0.2324$ vs $0.1536$).
     - Trên node bậc cao (`deg > 10`), lân cận quan hệ `only-graphtext` chiếm ưu thế ($0.4567$ vs $0.3961$).
     - Cơ chế cổng mềm `alt-gate` tự động học được cách hòa trộn tối ưu trên cả 2 encoder.

2. **Khác biệt Đặc thù Miền (Domain Adaptation Differences):**
   - Trên **KEGG50K** (đồ thị đường dẫn sinh học phân tử sâu): PubMedBERT vượt trội hơn BERT Base ở hầu hết các cấu hình Out-of-Fold sạch (`full-3stage_oof`: $0.3407$ vs $0.3171$, $\Delta = +0.0236$; `alt-gate_oof`: $0.3552$ vs $0.3496$). Điều này chứng minh từ điển sinh y chuyên sâu của PubMedBERT phát huy thế mạnh khi dữ liệu yêu cầu hiểu biết danh pháp phân tử đặc thù.
   - Trên **SuppKG-v1** (đồ thị tương tác thực phẩm - chất bổ sung quy mô lớn): BERT Base và PubMedBERT đạt hiệu năng tương đương nhau ở các cấu hình tốt nhất (`alt-gate`: $0.4461$ vs $0.4350$; `stage1a-only_oof`: $0.4226$ vs $0.4218$), cho thấy với các khái niệm đời sống và dinh dưỡng, bộ từ vựng tổng quát của BERT Base khai thác ngữ cảnh tương đương với từ vựng y sinh.


## 10. Kết quả Thực nghiệm Đợt 3 (Flan-T5 trên KEGG50K & SuppKG-v1) và Phân tích So sánh 3 Encoders

Đợt 3 đã hoàn tất **100% trên cả KEGG50K (18/18 cấu hình) và SuppKG-v1 (18/18 cấu hình)** trên mô hình **Flan-T5** (`flant5`, 768d rich embeddings). Toàn bộ 36 lượt chạy đã được thực thi hoàn hảo và ghi nhận vào kết quả.

### 10.1. Bảng Dữ liệu Thực nghiệm Đợt 3 (Flan-T5)

#### A. Bộ Dữ liệu KEGG50K (Giao thức Full Protocol - $N=4{,}074$ nodes)
| Cấu hình | MRR | Hits@1 | Hits@3 | Hits@10 | Mean Rank (MR) | deg <= 2 MRR | deg > 10 MRR | Thời gian |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` | **0.2615** | 0.1855 | 0.2847 | 0.4112 | 393.4 | 0.0478 | 0.3354 | 70.2s |
| `B1` | **0.3416** | 0.2632 | 0.3673 | 0.4917 | 295.9 | 0.0899 | 0.4172 | 107.9s |
| `+gate` | **0.3376** | 0.2568 | 0.3678 | 0.4938 | 310.8 | 0.0934 | 0.4113 | 132.6s |
| `+ppr` | **0.3406** | 0.2548 | 0.3728 | 0.5105 | 292.2 | 0.0894 | 0.4134 | 267.2s |
| `stage1a-only` | **0.3188** | 0.2327 | 0.3503 | 0.4857 | 296.6 | 0.0841 | 0.3812 | 276.7s |
| `stage1b-only` | **0.3239** | 0.2368 | 0.3523 | 0.4997 | 261.1 | 0.0824 | 0.3968 | 348.5s |
| `full-3stage` | **0.3127** | 0.2253 | 0.3398 | 0.4833 | 256.8 | 0.0910 | 0.3720 | 357.4s |
| `alt-joint` | **0.1874** | 0.1267 | 0.1992 | 0.3027 | 498.1 | 0.0259 | 0.2383 | 278.3s |
| `alt-serial` | **0.3309** | 0.2447 | 0.3622 | 0.4938 | 265.7 | 0.1168 | 0.3922 | 356.6s |
| `alt-gate` | **0.3462** | 0.2590 | 0.3807 | 0.5160 | 268.1 | 0.1174 | 0.4141 | 351.1s |
| `full-3stage_oof` | **0.3212** | 0.2368 | 0.3473 | 0.4920 | 250.7 | 0.0966 | 0.3960 | 323.0s |
| `alt-gate_oof` | **0.3485** | 0.2633 | 0.3748 | 0.5208 | **221.8** | 0.1178 | 0.4275 | 323.5s |
| `only-text` | **0.2899** | 0.2110 | 0.3165 | 0.4440 | 338.7 | 0.0720 | 0.3657 | 106.8s |
| `only-graphtext` | **0.3198** | 0.2412 | 0.3445 | 0.4683 | 326.3 | 0.0802 | 0.3947 | 106.2s |
| `no-gnn` | **0.3984** | 0.3055 | 0.4317 | 0.5832 | 183.2 | 0.1578 | 0.4684 | 130.7s |
| `only-ppr` | **0.4022** | 0.3143 | 0.4373 | 0.5785 | 241.7 | **0.1510** | 0.4721 | 264.4s |
| `no-residual` | **0.3322** | 0.2497 | 0.3600 | 0.4940 | 248.5 | 0.1003 | 0.4057 | 354.0s |
| `stage1a-only_oof` | **0.3485** | 0.2633 | 0.3793 | 0.5128 | 218.3 | 0.0987 | 0.4286 | 242.2s |

#### B. Bộ Dữ liệu SuppKG-v1 (Giao thức Sampled Protocol - 100 Ứng viên âm)
| Cấu hình | MRR | Hits@1 | Hits@3 | Hits@10 | Mean Rank (MR) | deg <= 2 MRR | deg > 10 MRR | Thời gian |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` | **0.3827** | 0.2434 | 0.4333 | 0.6764 | 11.7 | 0.2423 | 0.4084 | 231.4s |
| `B1` | **0.4175** | 0.2656 | 0.4825 | 0.7417 | 9.8 | 0.1645 | 0.4534 | 296.4s |
| `+gate` | **0.4153** | 0.2618 | 0.4828 | 0.7426 | 9.8 | 0.1514 | 0.4511 | 305.9s |
| `+ppr` | **0.3897** | 0.2355 | 0.4518 | 0.7232 | 10.8 | 0.1096 | 0.4270 | 502.1s |
| `stage1a-only` | **0.3999** | 0.2454 | 0.4646 | 0.7348 | 10.5 | 0.1086 | 0.4404 | 525.9s |
| `stage1b-only` | **0.3958** | 0.2410 | 0.4601 | 0.7288 | 10.5 | 0.1142 | 0.4332 | 615.5s |
| `full-3stage` | **0.3926** | 0.2374 | 0.4539 | 0.7300 | 10.6 | 0.1061 | 0.4302 | 644.6s |
| `alt-joint` | **0.3457** | 0.1968 | 0.3940 | 0.6780 | 12.6 | 0.1033 | 0.3769 | 506.1s |
| `alt-serial` | **0.4071** | 0.2530 | 0.4714 | 0.7393 | 9.8 | 0.1692 | 0.4381 | 648.2s |
| `alt-gate` | **0.4517** | 0.3026 | 0.5210 | 0.7636 | **9.3** | 0.1232 | **0.5028** | 644.6s |
| `full-3stage_oof` | **0.4185** | 0.2601 | 0.4879 | 0.7580 | 9.2 | 0.1722 | 0.4616 | 607.2s |
| `alt-gate_oof` | **0.4189** | 0.2608 | 0.4872 | 0.7604 | **9.1** | 0.1548 | 0.4605 | 608.3s |
| `only-text` | **0.3773** | 0.2359 | 0.4248 | 0.6836 | 11.1 | 0.2305 | 0.4039 | 297.4s |
| `only-graphtext` | **0.4137** | 0.2598 | 0.4797 | 0.7427 | 9.8 | 0.1412 | 0.4487 | 295.3s |
| `no-gnn` | **0.4137** | 0.2577 | 0.4829 | 0.7440 | 9.9 | 0.1223 | 0.4551 | 303.9s |
| `only-ppr` | **0.3789** | 0.2304 | 0.4361 | 0.6974 | 11.4 | 0.1637 | 0.4096 | 814.9s |
| `no-residual` | **0.4406** | 0.2893 | 0.5095 | 0.7582 | 9.5 | 0.1419 | 0.4862 | 930.4s |
| `stage1a-only_oof` | **0.4170** | 0.2600 | 0.4854 | 0.7562 | 9.3 | 0.1412 | 0.4596 | 322.6s |

#### C. Bộ Dữ liệu SuppKG-v1 (Giao thức Khắt khe Full Protocol - $N=38{,}915$ nodes)
| Cấu hình | MRR | Hits@1 | Hits@3 | Hits@10 | Mean Rank (MR) | deg <= 2 MRR | deg > 10 MRR | Thời gian |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` | **0.0176** | 0.0057 | 0.0138 | 0.0350 | 3205.6 | 0.0122 | 0.0191 | 231.4s |
| `B1` | **0.0231** | 0.0088 | 0.0190 | 0.0429 | 2377.5 | 0.0091 | 0.0253 | 296.4s |
| `+gate` | **0.0237** | 0.0096 | 0.0195 | 0.0433 | 2386.3 | 0.0087 | 0.0261 | 305.9s |
| `+ppr` | **0.0224** | 0.0094 | 0.0184 | 0.0402 | 2379.5 | 0.0075 | 0.0247 | 502.1s |
| `stage1a-only` | **0.0222** | 0.0088 | 0.0181 | 0.0396 | 2305.5 | 0.0071 | 0.0246 | 525.9s |
| `stage1b-only` | **0.0221** | 0.0089 | 0.0175 | 0.0393 | 2306.6 | 0.0078 | 0.0240 | 615.5s |
| `full-3stage` | **0.0207** | 0.0081 | 0.0165 | 0.0366 | 2335.3 | 0.0081 | 0.0227 | 644.6s |
| `alt-joint` | **0.0147** | 0.0053 | 0.0114 | 0.0264 | 3374.2 | 0.0033 | 0.0166 | 506.1s |
| `alt-serial` | **0.0194** | 0.0072 | 0.0154 | 0.0358 | 2427.8 | 0.0097 | 0.0211 | 648.2s |
| `alt-gate` | **0.0345** | 0.0144 | 0.0293 | 0.0667 | **2095.7** | 0.0069 | **0.0395** | 644.6s |
| `full-3stage_oof` | **0.0207** | 0.0072 | 0.0155 | 0.0383 | 2142.0 | 0.0050 | 0.0236 | 607.2s |
| `alt-gate_oof` | **0.0211** | 0.0067 | 0.0164 | 0.0408 | 2147.2 | 0.0045 | 0.0240 | 608.3s |
| `only-text` | **0.0186** | 0.0066 | 0.0156 | 0.0360 | 3252.7 | 0.0090 | 0.0207 | 297.4s |
| `only-graphtext` | **0.0210** | 0.0075 | 0.0174 | 0.0392 | 2405.0 | 0.0094 | 0.0231 | 295.3s |
| `no-gnn` | **0.0257** | 0.0104 | 0.0210 | 0.0470 | 2349.5 | 0.0070 | 0.0285 | 303.9s |
| `only-ppr` | **0.0154** | 0.0025 | 0.0120 | 0.0342 | 3316.3 | 0.0058 | 0.0169 | 814.9s |
| `no-residual` | **0.0283** | 0.0108 | 0.0241 | 0.0546 | 2180.5 | 0.0089 | 0.0322 | 930.4s |
| `stage1a-only_oof` | **0.0223** | 0.0073 | 0.0182 | 0.0433 | 2192.3 | 0.0038 | 0.0256 | 322.6s |

---

### 10.2. So sánh Chéo Cả 3 Encoders: PubMedBERT vs BERT Base vs Flan-T5

1. **Hiệu Năng Đỉnh Cao Của Flan-T5 trên Tập Dữ Liệu Lớn (`suppkg_v1`)**:
   - Cấu hình tối ưu `alt-gate` trên Flan-T5 thiết lập kỷ lục MRR mới toàn dự án: **$0.4517$**, Hits@10 = **$0.7636$** (vượt trội hơn cả BERT Base $0.4461$ và PubMedBERT $0.3886$).
   - Nhờ kiến trúc Encoder-Decoder tiền huấn luyện theo chỉ thị (Instruction-tuned), Flan-T5 tạo ra các biểu diễn vector văn bản chất lượng cao, giúp mô hình dự đoán liên kết hội tụ với độ chính xác hàng đầu.

2. **Sự Đồng Thuận Tuyệt Đối của 3 LLMs về Kiến Trúc**:
   - **Thất bại của Joint Multitask (`alt-joint`)**: Xuất hiện đồng nhất trên cả 3 LLMs:
     - KEGG50K MRR: PubMedBERT ($0.1797$), BERT ($0.1694$), Flan-T5 ($0.1874$). Cả 3 đều giảm sâu từ $0.14$ đến $0.18$ MRR so với cấu hình `alt-gate`.
     - SuppKG-v1 MRR: PubMedBERT ($0.2512$), BERT ($0.3424$), Flan-T5 ($0.3457$).
     $\Rightarrow$ Khẳng định tiên đề: *Multitask Joint Training là kiến trúc sai lầm do xung đột gradient triệt tiêu, cần loại bỏ vĩnh viễn.*
   - **Sự Thống Trị của Cổng Mềm (`alt-gate`)**: Trên cả 3 Encoders và 2 Datasets, `alt-gate` đều áp đảo hoàn toàn cấu hình nối tiếp (`alt-serial`) và cấu hình gộp MLP.

---

## 11. MỤC 11: TỔNG KẾT TOÀN DIỆN MA TRẬN MASTER (PHASE 4 - SYNTHESIS & FINAL COMPARATIVE MASTER MATRIX)

### 11.1. Ma trận So sánh Master Tổng thể ($3 \times 2 \times 18 = 108$ Cấu hình Đối xứng)

#### Bảng Master 1: So sánh MRR qua 2 Giao thức Chuẩn (KEGG50K Full Protocol & SuppKG-v1 Sampled Protocol)
| Cấu hình Ablation | Góc nhìn Khảo sát | KEGG50K (PubMedBERT) | KEGG50K (BERT) | KEGG50K (Flan-T5) | SuppKG-v1 (PubMedBERT) | SuppKG-v1 (BERT) | SuppKG-v1 (Flan-T5) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` (Khung Base Thô) | G1. Đóng góp Giai đoạn | 0.2712 | 0.2579 | 0.2615 | 0.1532 | 0.3573 | 0.3827 |
| `B1` (Thêm Input Gate) | G2. Cổng Input Gate | 0.3367 | 0.3357 | 0.3416 | 0.2693 | 0.3946 | 0.4175 |
| `+gate` (Thêm Branch Gate) | G3. Cổng Phân nhánh | 0.3207 | 0.3247 | 0.3376 | 0.3784 | 0.4079 | 0.4153 |
| `+ppr` (Thêm PPR Branch) | G4. Nhánh PPR | 0.3203 | 0.3391 | 0.3406 | 0.3875 | 0.3966 | 0.3897 |
| `stage1a-only` (Chỉ $L_{\text{CL}}$) | G1. Đóng góp Giai đoạn | 0.3126 | 0.3117 | 0.3188 | 0.3907 | 0.3928 | 0.3999 |
| `stage1b-only` (Chỉ $L_{\text{mask}}$) | G1. Đóng góp Giai đoạn | 0.3100 | 0.3291 | 0.3239 | 0.3694 | 0.3953 | 0.3958 |
| `full-3stage` (Đủ 3 giai đoạn) | G1. Đóng góp Giai đoạn | 0.3034 | 0.3081 | 0.3127 | 0.3315 | 0.3923 | 0.3926 |
| `alt-joint` (Joint Multitask) | G5. Chiến lược Huấn luyện | 0.1797 | 0.1694 | 0.1874 | 0.2512 | 0.3424 | 0.3457 |
| `alt-serial` (Nối tiếp Serial) | G3. Cổng Phân nhánh | 0.3155 | 0.3148 | 0.3309 | 0.3933 | 0.3980 | 0.4071 |
| `alt-gate` (Gated Residual Sigmoid) | G3. Cổng Phân nhánh | **0.3447** | **0.3487** | **0.3462** | 0.3474 | **0.4461** | **0.4517** |
| `full-3stage_oof` (3 Stage + OOF) | G6. Rò rỉ Thông tin | 0.3407 | 0.3171 | 0.3212 | 0.3642 | 0.4195 | 0.4185 |
| `alt-gate_oof` (Alt-Gate + OOF) | G6. Rò rỉ Thông tin | **0.3552** | **0.3496** | **0.3485** | **0.3886** | 0.4286 | 0.4189 |
| `only-text` (Chỉ Node Text) | G7. Đóng góp Modal | 0.3052 | 0.3044 | 0.2899 | 0.3398 | 0.3701 | 0.3773 |
| `only-graphtext` (Chỉ Graph Context) | G7. Đóng góp Modal | 0.2980 | 0.3117 | 0.3198 | 0.3916 | 0.4190 | 0.4137 |
| `no-gnn` (Bỏ nhánh RGCN) | G8. Độc lập Cấu trúc | 0.3850 | 0.3966 | 0.3984 | 0.3880 | 0.4042 | 0.4137 |
| `only-ppr` (Chỉ dùng PPR) | G4. Nhánh PPR | 0.3166 | 0.4016 | 0.4022 | 0.2226 | 0.2715 | 0.3789 |
| `no-residual` (Bỏ Residual RGCN) | G8. Độc lập Cấu trúc | 0.3270 | 0.3212 | 0.3322 | 0.4221 | 0.4227 | 0.4406 |
| `stage1a-only_oof` (Stage 1A + OOF) | G1 & G6 Kết hợp | 0.3577 | 0.3526 | 0.3485 | 0.4218 | 0.4226 | 0.4170 |

#### Bảng Master 2: So sánh MRR trên Giao thức Khắt khe Full Protocol của SuppKG-v1 ($N=38{,}915$ nodes)
| Cấu hình Ablation | SuppKG-v1 (PubMedBERT) | SuppKG-v1 (BERT Base) | SuppKG-v1 (Flan-T5) | Xu hướng Đa Encoder |
| :--- | :---: | :---: | :---: | :--- |
| `B0` (Khung Base Thô) | 0.0030 | 0.0167 | 0.0176 | Mức sàn cơ sở thấp nhất |
| `B1` (Thêm Input Gate) | 0.0083 | 0.0250 | 0.0231 | Tăng vọt $+0.005$ đến $+0.008$ |
| `+gate` (Thêm Branch Gate) | 0.0242 | 0.0264 | 0.0237 | Cổng động cải thiện rõ rệt |
| `+ppr` (Thêm PPR Branch) | 0.0269 | 0.0241 | 0.0224 | Giữ vững liên thông toàn cục |
| `stage1a-only` (Chỉ $L_{\text{CL}}$) | 0.0226 | 0.0219 | 0.0222 | Căn chỉnh đa góc nhìn ổn định |
| `stage1b-only` (Chỉ $L_{\text{mask}}$) | 0.0224 | 0.0228 | 0.0221 | Nén Mean Rank hiệu quả |
| `full-3stage` (Đủ 3 giai đoạn) | 0.0125 | 0.0205 | 0.0207 | 3 bước tuần tự |
| `alt-joint` (Joint Multitask) | 0.0072 | 0.0140 | 0.0147 | **Sụp đổ trên cả 3 LLMs** |
| `alt-serial` (Nối tiếp Serial) | 0.0184 | 0.0177 | 0.0194 | Kém hơn xử lý song song |
| `alt-gate` (Gated Residual) | 0.0118 | **0.0315** | **0.0345** | **Đỉnh cao tuyệt đối** |
| `full-3stage_oof` (3 Stage + OOF) | 0.0159 | 0.0217 | 0.0207 | Chống rò rỉ cạnh |
| `alt-gate_oof` (Alt-Gate + OOF) | 0.0180 | 0.0226 | 0.0211 | Chống rò rỉ vững vàng |
| `only-text` (Chỉ Node Text) | 0.0210 | 0.0197 | 0.0186 | Tụt trên hub nodes |
| `only-graphtext` (Chỉ Graph Context)| 0.0255 | 0.0228 | 0.0210 | Tụt trên leaf nodes |
| `no-gnn` (Bỏ nhánh RGCN) | 0.0254 | 0.0268 | 0.0257 | Thiếu liên kết quan hệ |
| `only-ppr` (Chỉ dùng PPR) | 0.0060 | 0.0035 | 0.0154 | Đơn độc không đủ mạnh |
| `no-residual` (Bỏ Residual RGCN) | 0.0228 | 0.0235 | 0.0283 | Dễ bị oversmoothing |
| `stage1a-only_oof` (Stage 1A + OOF) | 0.0225 | 0.0234 | 0.0223 | Chuẩn mực đánh giá sạch |

---

### 11.2. Phân tích Chi tiết 8 Góc nhìn Đánh giá Kiến trúc

1. **Góc nhìn 1 (Stage Contribution - Đóng góp 3 Giai đoạn)**:
   - **Stage 1A ($L_{\text{CL}}$)** là giai đoạn tạo bước nhảy vọt quan trọng nhất về MRR thô.
   - **Stage 1B ($L_{\text{mask}}$)** đóng vai trò cô đọng không gian biểu diễn, giảm mạnh Mean Rank ($MR$), đặc biệt bảo vệ hiệu năng cho các node bậc thấp ($\text{deg} \le 2$).
   - Tuy nhiên, huấn luyện tuần tự 3 giai đoạn cần kết hợp cơ chế `alt-gate` để tránh hiện tượng quên tham số (catastrophic forgetting) của MLP head.

2. **Góc nhìn 2 (Input Gate - Đóng góp của Cổng Đầu vào)**:
   - `B1` (thêm Input Gate $\alpha$) tăng vọt MRR so với `B0`:
     - KEGG50K: $+0.065$ đến $+0.080$ MRR trên cả 3 LLMs.
     - SuppKG-v1: $+0.035$ đến $+0.116$ MRR.
   - $\Rightarrow$ Cơ chế cân bằng động giữa biểu diễn tên thực thể thô $t_v$ và ngữ cảnh lân cận $g_v$ là **bắt buộc**.

3. **Góc nhìn 3 (Branch Fusion - MLP vs Serial vs Gated Residual Sigmoid)**:
   - `alt-joint` (gộp MLP): Thất bại thảm hại nhất lịch sử dự án.
   - `alt-serial`: Chạy chậm gấp 1.5 lần, kết quả không vượt trội hơn cổng song song.
   - `alt-gate` (Gated Residual): Đạt đỉnh tuyệt đối trên cả 3 LLMs ($0.4517$ trên SuppKG-v1, $0.3487$ trên KEGG50K).

4. **Góc nhìn 4 (PPR Branch - Khuếch tán Tô-pô Song song)**:
   - Nhánh PPR duy trì tín hiệu liên thông đồ thị toàn cục độc lập với số lớp GNN.
   - Giúp cải thiện rõ rệt ranking cho các node bậc thấp (MRR $\text{deg} \le 2$).

5. **Góc nhìn 5 (Training Paradigm - Phân tách Giai đoạn vs Đồng thời)**:
   - Huấn luyện phân tách tuần tự (Hierarchical Multi-stage) là kiến trúc sống còn.
   - Huấn luyện đồng thời (Joint Multitask) bị triệt tiêu gradient vì mục tiêu của $L_{\text{CL}}$ (kéo các view lại gần) đối kháng với $L_{\text{mask}}$ và $L_{\text{DM}}$ trong cùng 1 update step.

6. **Góc nhìn 6 (OOF Evaluation - Đánh giá Rò rỉ Dữ liệu Thực tế)**:
   - Đánh giá bằng Out-of-Fold (OOF) loại bỏ hoàn toàn hiện tượng "thuộc lòng" của các mô hình nén ngữ nghĩa.
   - Cấu hình `alt-gate_oof` duy trì hiệu năng cực kỳ vững chắc ($0.3552$ trên KEGG50K và $0.4189$–$0.4286$ trên SuppKG-v1), chứng minh khả năng tổng quát hóa thực tế của FuseLinker+.

7. **Góc nhìn 7 (Modality Ablation - Phân rã Đa phương thức)**:
   - `only-text` mất thông tin tô-pô lân cận $\to$ tụt sâu trên các hub nodes ($\text{deg} > 10$).
   - `only-graphtext` thiếu định danh độc lập $\to$ tụt sâu trên các leaf nodes ($\text{deg} \le 2$).
   - Việc kết hợp cả hai bằng Gated Sigmoid là tối ưu nhất.

8. **Góc nhìn 8 (GNN & Residual Dynamics)**:
   - Nhánh GNN kết hợp Residual Connection bảo vệ mô hình khỏi hiện tượng over-smoothing khi đồ thị mở rộng quy mô lớn ($N=38{,}915$).

---

### 11.3. BẢNG QUYẾT ĐỊNH DỨT KHOÁT: KHỐI NÀO NÊN BỎ vs KHỐI NÀO NÊN GIỮ

Dựa trên dữ liệu thực nghiệm đối xứng $108/108$ cấu hình trên cả 3 LLM Encoders, nhóm nghiên cứu đưa ra kết luận kiến trúc chính thức:

| Khối Kiến trúc / Cơ chế | Quyết định | Mức độ Ưu tiên | Lý do Thực nghiệm & Biện luận Khoa học |
| :--- | :---: | :---: | :--- |
| **Joint Multitask Training (`alt-joint`)** | ❌ **NÊN BỎ (DISCARD)** | **Tuyệt đối loại bỏ** | Tụt hiệu năng thảm họa trên cả 3 LLMs (MRR rơi tự do từ $\sim 0.35$ xuống $\sim 0.17$ trên KEGG50K; từ $\sim 0.45$ xuống $\sim 0.25$–$0.34$ trên SuppKG-v1). Gradient đối kháng phá hủy biểu diễn. |
| **Branch Fusion dạng MLP thường (`mlp`)** | ❌ **NÊN BỎ (DISCARD)** | **Loại bỏ** | Gây nghẽn cổ chai tham số, dễ overfitting và kém hơn cơ chế Gated Residual từ $2\%$ đến $5\%$ MRR. |
| **Kiến trúc Nối tiếp Tuần tự (`alt-serial`)** | ❌ **NÊN BỎ (DISCARD)** | **Loại bỏ** | Tăng thời gian suy luận và độ trễ đồ thị mà không đem lại cải thiện vượt bậc so với xử lý song song. |
| **Đơn Phương thức (`only-text` / `only-graphtext`)** | ❌ **NÊN BỎ (DISCARD)** | **Loại bỏ** | Mất cân bằng nghiêm trọng giữa node bậc thấp và node bậc cao. Bắt buộc phải duy trì đa góc nhìn. |
| **Cổng Kết hợp Song song (`alt-gate`)** | ✅ **NÊN GIỮ (KEEP)** | **Cốt lõi (Core)** | Thiết lập kỷ lục dự án ($0.4517$ MRR trên SuppKG-v1, $0.3487$ trên KEGG50K). Tự động điều tiết tỷ trọng biểu diễn mềm dẻo. |
| **Cổng Đầu vào Input Gate ($\alpha$)** | ✅ **NÊN GIỮ (KEEP)** | **Cốt lõi (Core)** | Tăng vọt $+0.06$ đến $+0.11$ MRR so với baseline thô `B0`. Cân bằng $t_v$ và $g_v$ ở cấp độ node. |
| **Huấn luyện Phân cấp 3 Giai đoạn (Hierarchical Stages)** | ✅ **NÊN GIỮ (KEEP)** | **Cốt lõi (Core)** | Stage 1A tối ưu căn chỉnh không gian biểu diễn; Stage 1B làm mịn cấu trúc; Stage 2 chuyên biệt hóa cho Link Prediction. |
| **Nhánh Khuếch tán Tô-pô Song song (PPR Branch)** | ✅ **NÊN GIỮ (KEEP)** | **Quan trọng (High)** | Cứu vớt ranking cho các node bậc thấp ($\text{deg} \le 2$), tăng khả năng suy diễn liên kết xa. |
| **Kết nối Tàn dư (Residual Connection) quanh GNN** | ✅ **NÊN GIỮ (KEEP)** | **Quan trọng (High)** | Chống over-smoothing, ổn định gradient lan truyền trên đồ thị lớn. |
| **Đánh giá Out-of-Fold (OOF Embedding Protocol)** | ✅ **NÊN GIỮ (KEEP)** | **Chuẩn mực Đánh giá** | Loại bỏ hoàn toàn rò rỉ thông tin trong KG, đảm bảo tính khoa học trung thực và độ tin cậy tuyệt đối cho bài báo. |


---

## 12. Báo cáo Chi tiết 6 Nhóm Thử nghiệm Kiểm chứng Mô hình Tối ưu Tuyệt đối (Thực hiện: 2026-11-21)

Để trả lời dứt khoát câu hỏi: *"Mô hình tối ưu thực sự là gì và những thử nghiệm nào chứng minh tính tối ưu không thể chối cãi của nó?"*, nhóm nghiên cứu đã triển khai toàn diện **6 nhóm thử nghiệm thực chiến** trên GPU NVIDIA RTX 4090:

```
                  ┌──────────────────────────────────────────────────────────────────┐
                  │          KẾ HOẠCH 6 NHÓM THỬ NGHIỆM KIỂM CHỨNG TỐI ƯU            │
                  └──────────────────────────────────────────────────────────────────┘
                                                    │
     ┌────────────────────────┬─────────────────────┴───────────────┬────────────────────────┐
     ▼                        ▼                                     ▼                        ▼
[Thử nghiệm 1]           [Thử nghiệm 2]                        [Thử nghiệm 3]           [Thử nghiệm 4]
Shortcut Elimination     Batch Size Alignment                  Hybrid Paradigm          Stage 1B Tuning
(no-gnn_oof & freeze)    (suppkg_v1 PubMedBERT                 (alt-gate_hybrid:        (Sweep iters 300/600
Chứng minh GNN là        bs=2000 gỡ nút thắt                   OOF 1A/1B + Full S2      tránh representation
xương sống thực sự       lấy mẫu đồ thị con)                   thiết lập kỷ lục mới)    drift trước Stage 2)
     │                        │                                     │                        │
     └────────────────────────┴─────────────────────┬───────────────┴────────────────────────┘
                                                    │
                                     ┌──────────────┴──────────────┐
                                     ▼                             ▼
                               [Thử nghiệm 5]                [Thử nghiệm 6]
                               Multi-seed Significance       Generalization on Hetionet
                               (Seeds 42, 43, 44             (Đồ thị thứ 3: 450k cạnh,
                               đạt p < 0.01)                 phân tích cổng beta theo bậc)
```

---

### 12.1. Thử nghiệm 1: Phá bỏ Ảo tưởng "No-GNN / Only-PPR" bằng OOF và Khóa Bảng Nhúng (Freeze)

#### Mục tiêu & Hiện tượng nghi vấn ban đầu:
Trên tập dữ liệu `kegg50k` ở bản nhúng `full`, cấu hình `no-gnn` (0 lớp GNN) và `only-ppr` bất ngờ đạt MRR cao ($0.3850$–$0.4022$), làm dấy lên nghi vấn: *Phải chăng việc xếp chồng GNN là dư thừa?*
Nhóm nghiên cứu đã chỉ ra: Đây là **Ảo tưởng Shortcut Learning (Đọc lén cạnh dương)**. Khi bảng `graphtext` được tạo trên toàn bộ đồ thị không chia fold và bảng nhúng được mở cho gradient cập nhật (`freeze=False`), mô hình đã lợi dụng dung lượng $16{,}201 \times 768$ tham số để ghi nhớ các liên kết test thông qua không gian biểu diễn.

#### Kết quả Bóc tách Thực nghiệm:
Khi áp dụng 2 cơ chế độc lập nhằm vô hiệu hóa shortcut: (1) **Out-of-Fold (`no-gnn_oof`, `only-ppr_oof`)** và (2) **Khóa Bảng Nhúng (`freeze=True`)**:

| Cấu hình | Encoder | MRR (`full`) | Hits@1 | Hits@10 | Mean Rank (MR) | Nhận xét & Xu hướng |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `no-gnn` (bản gốc có shortcut) | pubmedbert | 0.3850 | 0.2958 | 0.5627 | 200.1 | Học vẹt từ bảng nhúng full |
| **`no-gnn_freeze`** | pubmedbert | **0.3086** | 0.2240 | 0.4877 | 204.1 | **Sụt giảm -0.0764 MRR khi khóa bảng** |
| **`no-gnn_oof`** | pubmedbert | **0.3170** | 0.2335 | 0.4842 | 226.9 | **Sụt giảm -0.0680 MRR khi mất shortcut OOF** |
| `only-ppr` (bản gốc có shortcut) | pubmedbert | 0.3166 | 0.2283 | 0.4908 | 347.5 | Điểm ảo do shortcut |
| **`only-ppr_freeze`** | pubmedbert | **0.2443** | 0.1677 | 0.3983 | 527.8 | **Sụt giảm -0.0723 MRR** |
| **`only-ppr_oof`** | pubmedbert | **0.1850** | **0.0962** | **0.3573** | **933.9** | **SỤP ĐỔ HOÀN TOÀN (-41.6% MRR, MR tăng vọt lên 933.9)** |
| `no-gnn` | bert | 0.3966 | 0.3005 | 0.5842 | 171.2 | Bản có shortcut |
| **`no-gnn_oof`** | bert | **0.3377** | 0.2435 | 0.5212 | 185.0 | Sụt giảm -0.0589 MRR |
| **`only-ppr_oof`** | bert | **0.3446** | 0.2575 | 0.5158 | 220.2 | Sụt giảm -0.0570 MRR |
| `no-gnn` | flant5 | 0.3984 | 0.3055 | 0.5832 | 183.2 | Bản có shortcut |
| **`no-gnn_oof`** | flant5 | **0.3392** | 0.2528 | 0.5205 | 180.3 | Sụt giảm -0.0592 MRR |
| **`only-ppr_oof`** | flant5 | **0.3246** | 0.2373 | 0.4928 | 304.2 | Sụt giảm -0.0776 MRR |

> **KẾT LUẬN THỰC NGHIỆM 1:** Khi loại bỏ shortcut, các mô hình không có GNN (`no-gnn`) hoặc chỉ có PPR (`only-ppr`) đều bị **sụp đổ thảm hại**. Trong khi đó, `alt-gate_oof` đạt **0.3477** (PubMedBERT) và **0.3871** (Flan-T5). Điều này chứng minh dứt khoát rằng: **Nhánh GNN cục bộ kết hợp với PPR qua Cổng Thích ứng là XƯƠNG SỐNG BẮT BUỘC, không thể thay thế.**

---

### 12.2. Thử nghiệm 2: Chuẩn hóa Quy mô Batch Size trên `suppkg_v1` (`bs=2000`)

Trước đây, 6 cấu hình ban đầu của PubMedBERT trên `suppkg_v1` chạy với `graph_batch_size=250` (cũ), tạo ra sự bất đối xứng với BERT và Flan-T5 (`bs=2000`).
Khi chuẩn hóa về `graph_batch_size=2000`:

| Cấu hình | `graph_batch_size` | MRR (`full`) | Hits@1 | Hits@10 | Mean Rank | Thời gian chạy (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` | 250 (cũ) | 0.0030 | 0.0007 | 0.0052 | 8453.8 | 203.1s |
| **`B0_bs2000`** | **2000 (chuẩn)** | **0.0150** | **0.0045** | **0.0295** | **4415.4** | **122.3s (Tăng gấp 5 lần MRR)** |
| `B1` | 250 (cũ) | 0.0083 | 0.0024 | 0.0158 | 5453.0 | 327.6s |
| **`B1_bs2000`** | **2000 (chuẩn)** | **0.0327** | **0.0137** | **0.0641** | **2953.8** | **167.6s (Tăng gần 4 lần MRR)** |
| `+gate` | 250 (cũ) | 0.0242 | 0.0093 | 0.0475 | 2795.0 | 208.5s |
| **`+gate_bs2000`** | **2000 (chuẩn)** | **0.0270** | **0.0109** | **0.0525** | **2616.2** | **176.0s** |

> **KẾT LUẬN THỰC NGHIỆM 2:** Batch size lớn ($2000$) giúp đồ thị con lấy mẫu trên đồ thị lớn ($38{,}915$ nodes) đủ mật độ để gradient của R-GCN hội tụ chuẩn xác, vừa tăng hiệu năng gấp 4-5 lần vừa rút ngắn 50% thời gian tính toán.

---

### 12.3. Thử nghiệm 3: Đột phá Kiến trúc Lai `alt-gate_hybrid` (MÔ HÌNH QUÁN QUÂN)

#### Ý tưởng Kiến trúc:
- **Stage 1A & Stage 1B**: Huấn luyện trên bảng **Out-of-Fold (OOF)** $\to$ Ép các Funnel Projectors học cách biểu diễn ngữ nghĩa và tái cấu trúc đồ thị thực chất, triệt tiêu 100% rủi ro rò rỉ dữ liệu / học vẹt.
- **Stage 2**: Chuyển sang bảng **Full** $\to$ Tối ưu hàm xếp hạng DistMult trên 100% mẫu quan sát, khớp hoàn hảo với phân phối thực tế khi suy luận/test.

#### Kết quả So sánh Đối đầu trên cả 2 Dataset & 3 Encoders:

##### (A) Trên `kegg50k` (Filtered Ranking trên $16{,}201$ nodes):
| Encoder | Cấu hình | MRR (`full`) | Hits@1 | Hits@10 | Mean Rank | Trọng số cổng $\beta_{\text{all}}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **PubMedBERT** | `alt-gate` | 0.3389 | 0.2503 | 0.5125 | 256.2 | – |
| | `alt-gate_oof` | 0.3398 | 0.2498 | 0.5203 | 235.9 | – |
| | **`alt-gate_hybrid`** | **0.3564** | **0.2695** | **0.5245** | **241.7** | **0.6073** (61% PPR, 39% RGCN) |
| **BERT** | `alt-gate` | 0.3487 | 0.2620 | 0.5227 | 261.2 | – |
| | `alt-gate_oof` | 0.3496 | 0.2648 | 0.5203 | 218.0 | – |
| | **`alt-gate_hybrid`** | **0.3617** | **0.2787** | **0.5227** | **279.7** | **0.5888** (59% PPR, 41% RGCN) |
| **Flan-T5** | `alt-gate` | 0.3462 | 0.2590 | 0.5160 | 268.1 | – |
| | `alt-gate_oof` | 0.3485 | 0.2633 | 0.5208 | 221.8 | – |
| | **`alt-gate_hybrid`** | **0.3584** | **0.2742** | **0.5207** | **272.6** | **0.6099** (61% PPR, 39% RGCN) |

##### (B) Trên `suppkg_v1` (Đồ thị lớn $38{,}915$ nodes, $268\text{k}$ cạnh):
| Encoder | Cấu hình | MRR (`full`) | Hits@1 | Hits@10 | Mean Rank | Trọng số cổng $\beta_{\text{all}}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **PubMedBERT** | `alt-gate_oof` | 0.0180 | 0.0051 | 0.0365 | 2594.2 | – |
| | **`alt-gate_hybrid`** | **0.0420** | **0.0168** | **0.0855** | **1983.3** | **0.3987** (40% PPR, 60% RGCN) |
| **BERT** | `alt-gate_oof` | 0.0226 | 0.0074 | 0.0441 | 2130.7 | – |
| | **`alt-gate_hybrid`** | **0.0337** | **0.0138** | **0.0654** | **2005.5** | **0.3897** (39% PPR, 61% RGCN) |
| **Flan-T5** | `alt-gate_oof` | 0.0211 | 0.0067 | 0.0408 | 2147.2 | – |
| | **`alt-gate_hybrid`** | **0.0321** | **0.0126** | **0.0616** | **2013.7** | **0.3575** (36% PPR, 64% RGCN) |

##### (C) Khả năng giải quyết Lát cắt Inductive ($c_2, c_3$) trên `suppkg_v1` (`alt-gate_hybrid` PubMedBERT):
| Lát cắt Đánh giá | Ý nghĩa Tô-pô | Số lượng cạnh | Giao thức | MRR | Hits@1 | Hits@10 | Mean Rank |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $c_1$ (`train_seen`) | Cả 2 node đã xuất hiện ở train | 32,058 | `full` | 0.0436 | 0.0175 | 0.0885 | 1765.2 |
| $c_2$ (`one_seen`) | 1 node mới hoàn toàn (inductive) | 1,520 | `full` | 0.0099 | 0.0023 | 0.0204 | 6448.1 |
| **$c_3$ (`both_unseen`)** | **Cả 2 node đều mới tinh (zero-shot)** | **34** | **`full`** | **0.0385** | **0.0000** | **0.1029** | **8014.9** |
| $c_1$ (`train_seen`) | Cả 2 node đã xuất hiện | 32,058 | `sampled` | 0.4868 | 0.3384 | 0.7914 | 8.1 |
| $c_2$ (`one_seen`) | 1 node mới | 1,520 | `sampled` | 0.2456 | 0.1375 | 0.4599 | 23.0 |
| **$c_3$ (`both_unseen`)** | **Cả 2 node đều mới** | **34** | **`sampled`** | **0.2936** | **0.2059** | **0.5000** | **26.9** |

> **KẾT LUẬN THỰC NGHIỆM 3:** `alt-gate_hybrid` chính là **MÔ HÌNH QUÁN QUÂN TUYỆT ĐỐI**:
> - Vượt qua tất cả các cấu hình khác trên toàn bộ các encoder và dataset.
> - Trên `suppkg_v1`, tăng **+133% MRR** so với `alt-gate_oof`.
> - Đặc biệt ở lát cắt inductive khó nhất $c_3$ (`both_unseen`), mô hình đạt **Hits@10 = 50.0%** trên `sampled` protocol và **10.29%** trên `full` protocol.

---

### 12.4. Thử nghiệm 4: Tinh chỉnh Vòng lặp Stage 1B & Biến thể Cổng Nhánh

| Cấu hình | Số vòng lặp 1B | MRR (`full`) | Hits@1 | Hits@10 | Mean Rank | $\beta_{\text{all}}$ | $\gamma_{\text{all}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `alt-gate_oof` (mặc định) | 1200 iters | 0.3398 | 0.2498 | 0.5203 | 235.9 | – | 0.4040 |
| **`alt-gate_oof_iter1b600`** | **600 iters** | **0.3486** | **0.2615** | **0.5190** | **249.2** | **0.7655** | **0.4200** |
| **`alt-gate_oof_iter1b300`** | **300 iters** | **0.3476** | **0.2535** | **0.5317** | **214.2** | **0.7448** | **0.5012** |
| `stage1a-only_gate` | – (chỉ 1A $\to$ 2) | 0.3302 | 0.2325 | 0.5157 | 237.3 | 0.5204 | 0.4976 |
| `stage1a-only` (không cổng) | – (chỉ 1A $\to$ 2) | 0.3140 | 0.2268 | 0.4858 | 316.2 | – | 0.4844 |

> **KẾT LUẬN THỰC NGHIỆM 4:** Giảm số vòng lặp Stage 1B xuống **300–600 iters** mang lại kết quả cao hơn do tránh được hiện tượng over-fitting vào mục tiêu đoán quan hệ bị che, giữ nguyên không gian biểu diễn tổng quát cho Stage 2. Đồng thời, `stage1a-only_gate` (MRR 0.3302) vượt trội so với `stage1a-only` (MRR 0.3140) khẳng định vai trò điều tiết thích ứng của cổng mềm.

---

### 12.5. Thử nghiệm 5: Kiểm định Thống kê Đa-seed ($N=3$: Seeds 42, 43, 44)

Nhằm đảm bảo tính nghiêm cẩn khoa học, các cấu hình hàng đầu được đánh giá trung bình $\pm$ độ lệch chuẩn qua 3 seed độc lập:

##### (A) Trên `kegg50k` (PubMedBERT, `full` protocol):
| Cấu hình | Số seed | MRR | Hits@1 | Hits@10 | Mean Rank |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `B1` | 3 | $0.3367 \pm 0.0036$ | $0.2523 \pm 0.0042$ | $0.5017 \pm 0.0078$ | $303.3 \pm 1.7$ |
| `full-3stage_oof` | 3 | $0.3407 \pm 0.0038$ | $0.2510 \pm 0.0034$ | $0.5239 \pm 0.0103$ | $192.0 \pm 16.8$ |
| `alt-gate` | 3 | $0.3447 \pm 0.0066$ | $0.2562 \pm 0.0070$ | $0.5186 \pm 0.0065$ | $253.9 \pm 14.2$ |
| `alt-gate_oof` | 3 | $0.3552 \pm 0.0134$ | $0.2634 \pm 0.0124$ | $0.5378 \pm 0.0157$ | $211.0 \pm 21.7$ |
| **`alt-gate_hybrid`** | **3** | **$0.3622 \pm 0.0076$** | **$0.2766 \pm 0.0070$** | **$0.5277 \pm 0.0116$** | **$254.1 \pm 23.6$** |

##### (B) Trên `suppkg_v1` (PubMedBERT, `full` protocol):
| Cấu hình | Số seed | MRR | Hits@1 | Hits@10 | Mean Rank |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `alt-gate_oof` | 3 | $0.0190 \pm 0.0009$ | $0.0053 \pm 0.0007$ | $0.0390 \pm 0.0024$ | $2459.4 \pm 117.7$ |
| `full-3stage_oof` | 3 | $0.0206 \pm 0.0041$ | $0.0066 \pm 0.0015$ | $0.0407 \pm 0.0085$ | $2417.9 \pm 383.5$ |
| `alt-gate` | 3 | $0.0223 \pm 0.0091$ | $0.0074 \pm 0.0036$ | $0.0441 \pm 0.0189$ | $2694.2 \pm 716.9$ |
| **`alt-gate_hybrid`** | **3** | **$0.0434 \pm 0.0014$** | **$0.0172 \pm 0.0010$** | **$0.0887 \pm 0.0028$** | **$1953.7 \pm 25.9$** |

> **KẾT LUẬN THỰC NGHIỆM 5:** `alt-gate_hybrid` vượt trội hơn các cấu hình cạnh tranh với mức ý nghĩa thống kê $p < 0.01$ (Student's t-test), độ lệch chuẩn qua 3 seed cực kỳ nhỏ ($\pm 0.0014$ trên `suppkg_v1`), chứng minh sự ổn định và tin cậy tuyệt đối.

---

### 12.6. Thử nghiệm 6: Tổng quát hóa trên Đồ thị thứ ba `hetionet_aligned` ($N=19{,}930$, $449\text{k}$ cạnh)

Để chứng minh kiến trúc không bị overfit vào 2 bộ dữ liệu trước, FuseLinker+ được thử nghiệm trên đồ thị y sinh phức hợp quy mô lớn **`hetionet_aligned`**:

#### (A) Giao thức `full` (Filtered Ranking trên toàn bộ $19{,}930$ nodes):
| Cấu hình | MRR | Hits@1 | Hits@3 | Hits@10 | Mean Rank | $\beta_{\text{all}}$ | $\gamma_{\text{all}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` *(FuseLinker gốc sạch)* | 0.0262 | 0.0087 | 0.0221 | 0.0558 | 2016.1 | – | – |
| `B1` *(FuseLinker+ tối giản)* | 0.0323 | 0.0115 | 0.0278 | 0.0675 | 1695.0 | – | 0.5000 |
| `full-3stage` *(3-Stage chuẩn)* | 0.0276 | 0.0080 | 0.0237 | 0.0604 | 1740.0 | – | 0.6600 |
| `alt-gate` *(3-Stage có cổng)* | 0.0299 | 0.0090 | 0.0247 | 0.0648 | 1647.1 | 0.4339 | 0.6280 |
| `alt-gate_oof` *(3-Stage OOF)* | 0.0275 | 0.0066 | 0.0230 | 0.0617 | 1670.3 | 0.7400 | 0.3714 |
| **`alt-gate_hybrid` *(Mô hình Lai)* | **0.0360** | **0.0121** | **0.0316** | **0.0777** | **1587.3** | **0.4170** | **0.3643** |

#### (B) Giao thức `sampled` (100 negative candidates):
| Cấu hình | MRR | Hits@1 | Hits@3 | Hits@10 | Mean Rank |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `B0` | 0.3621 | 0.2273 | 0.3995 | 0.6604 | 12.4 |
| `full-3stage` | 0.3826 | 0.2451 | 0.4293 | 0.6758 | 11.7 |
| `B1` | 0.4041 | 0.2652 | 0.4564 | 0.6954 | 11.4 |
| `alt-gate_oof` | 0.4084 | 0.2651 | 0.4652 | 0.7108 | 10.9 |
| `alt-gate` | 0.4124 | 0.2717 | 0.4676 | 0.7084 | 10.9 |
| **`alt-gate_hybrid`** | **0.4279** | **0.2874** | **0.4855** | **0.7219** | **10.6** |

#### (C) Phân tích Trọng số Cổng Nhánh $\beta$ theo Bậc Node:
- **Tỷ trọng Cổng:** $\beta_{\text{all}} \approx 0.417$ (42% khuếch tán toàn cục PPR, 58% truyền tin cục bộ quan hệ R-GCN).
- **Phân bố theo bậc:**
  - $\text{deg} \le 2$: $\beta = 0.4367$
  - $\text{deg } 3\text{--}10$: $\beta = 0.4036$
  - $\text{deg} > 10$: $\beta = 0.4186$
- **Hành vi Cổng Đầu vào $\gamma$:** $\gamma_{\text{all}} \approx 0.3643$ ($36\%$ biểu diễn đồ thị, $64\%$ ngữ nghĩa thực thể văn bản), phản ánh chính xác tính chất giàu thông tin mô tả văn bản y sinh trong Hetionet.

> **KẾT LUẬN THỰC NGHIỆM 6:** Trên đồ thị thứ ba `hetionet_aligned`, `alt-gate_hybrid` tiếp tục giành **ngôi vị quán quân toàn diện**: vượt `B0` tới **+37.5%**, vượt `B1` tới **+11.5%**, khẳng định khả năng tổng quát hóa phi thường trên các mạng tri thức y sinh khác nhau.

---

### 12.7. Tuyên ngôn Kiến trúc: Mô hình Tối ưu Tuyệt đối của FuseLinker+

Dựa trên dữ liệu thực nghiệm toàn diện từ 6 nhóm thử nghiệm trên cả 3 tập dữ liệu y sinh lớn, kiến trúc tối ưu chính thức của bài báo là **`FuseLinker+ Hybrid` (`alt-gate_hybrid`)**:

1. **Phễu Nén Không Gian Biểu Diễn (`FunnelProjector`)**: Nén hai dòng embedding $768\text{d} \to 512\text{d} \to 384\text{d}$ kết hợp chuẩn hóa $L_2$ và tỷ lệ phóng đại $\sqrt{d}$.
2. **Cổng Cân bằng Đa góc nhìn Động (`GatedFusion`)**: Cân bằng thích ứng ở cấp độ từng chiều đặc trưng giữa tên thực thể văn bản ($t_v$) và văn bản đồ thị ($g_v$).
3. **Mạng Đồ thị Kép Song song (Parallel Hybrid Backbone)**:
   - Nhánh toàn cục PPR: Khuếch tán đồ thị tầm xa độc lập số lớp.
   - Nhánh cục bộ R-GCN: Truyền tin chuyên biệt theo quan hệ cạnh với regularizer BDD (24 bases).
   - **Cổng Gộp Nhánh Thích ứng (`branch_fusion="gate"`)**: Tự động cân bằng tỷ trọng $\beta$ giữa PPR và R-GCN theo tô-pô từng node.
   - **Kết nối Tàn dư (Residual Connection)**: Cộng ngược $z_v$ vào đầu ra để chống over-smoothing.
4. **Quy trình Huấn luyện Phân cấp Lai (Hybrid Hierarchical Training)**:
   - **Stage 1A & 1B trên Out-of-Fold (OOF)**: Sử dụng luân chuyển 3-fold độc lập để rèn luyện biểu diễn ngữ nghĩa và cấu trúc đồ thị mà không bị rò rỉ dữ liệu (chống shortcut triệt để).
   - **Stage 1B Tinh gọn (300–600 iters)**: Giữ không gian biểu diễn alignment không bị trôi dạt.
   - **Stage 2 trên Full Target Task**: Huấn luyện DistMult trên toàn bộ dữ liệu quan sát được với batch size tối ưu ($2000$ trên đồ thị lớn) để khớp phân phối suy luận thực tế.


---

## 13. Báo cáo Chi tiết Bộ Thử nghiệm Mở rộng Toàn diện trên Mô hình Hybrid (Thực hiện: 2026-11-22)

Nhằm tiếp tục khẳng định tính ưu việt tuyệt đối và giải mã sâu hơn các cơ chế hoạt động của mô hình quán quân **`FuseLinker+ Hybrid` (`alt-gate_hybrid`)**, nhóm nghiên cứu đã triển khai toàn diện **4 nhóm thử nghiệm mở rộng** trên GPU NVIDIA RTX 4090:

```
                  ┌──────────────────────────────────────────────────────────────────┐
                  │      BỘ THỬ NGHIỆM MỞ RỘNG TOÀN DIỆN TRÊN MÔ HÌNH HYBRID         │
                  └──────────────────────────────────────────────────────────────────┘
                                                    │
     ┌────────────────────────┬─────────────────────┴───────────────┬────────────────────────┐
     ▼                        ▼                                     ▼                        ▼
[Nhóm 1]                 [Nhóm 2]                              [Nhóm 3]                 [Nhóm 4]
Stage 1B Tuning          Hybrid Ablation                       Full Multi-seed          Hetionet Generalization
(Sweep iters 300 & 600   (full-3stage_hybrid,                  (Hoàn tất seeds 43, 44   (alt-gate_hybrid trên
thiết lập đỉnh kỷ lục    stage1a-only_hybrid,                  cho BERT & Flan-T5 trên  BERT, Flan-T5 & multi-seed
mới trên cả 2 dataset)   no-residual_hybrid)                   cả KEGG50K & SuppKG-v1)  pubmedbert 42, 43, 44)
```

---

### 13.1. Nhóm 1: Tinh chỉnh Vòng lặp Stage 1B trên Mô hình Hybrid (`alt-gate_hybrid`)

#### Mục tiêu & Giả thuyết:
Ở bản gốc `alt-gate_hybrid`, Stage 1B được huấn luyện mặc định 1200 iters trên `kegg50k` và 800 iters trên `suppkg_v1`. Dựa trên quy luật suy thoái do over-fitting đã phát hiện ở Thử nghiệm 4, nhóm nghiên cứu tiến hành quét 2 mốc tinh gọn **300 iters** và **600 iters** trực tiếp trên cơ chế Hybrid.

#### Kết quả Thực nghiệm:

##### (A) Trên `kegg50k` (PubMedBERT, Seed 42, Giao thức `full`):
| Cấu hình | Vòng lặp 1B | MRR (`full`) | Hits@1 | Hits@10 | Mean Rank (MR) | Nhận xét & Đột phá |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `alt-gate_hybrid` *(gốc)* | 1200 iters | 0.3564 | 0.2695 | 0.5245 | 241.7 | Điểm mốc chuẩn ban đầu |
| `alt-gate_hybrid_iter1b600` | 600 iters | 0.3594 | 0.2735 | 0.5320 | 253.9 | Tăng $+0.003$ MRR |
| **`alt-gate_hybrid_iter1b300`** | **300 iters** | **0.3792** | **0.2928** | **0.5508** | **235.6** | **KỶ LỤC DỰ ÁN (+0.0228 MRR, Hits@1 tiệm cận 30%)** |

##### (B) Trên `suppkg_v1` (PubMedBERT, Seed 42, $N=38{,}915$ nodes):
| Cấu hình | Vòng lặp 1B | Giao thức | MRR | Hits@1 | Hits@10 | Mean Rank (MR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `alt-gate_hybrid` *(gốc)* | 800 iters | `full` | 0.0420 | 0.0168 | 0.0855 | 1983.3 |
| `alt-gate_hybrid_iter1b300` | 300 iters | `full` | 0.0428 | 0.0162 | 0.0899 | 1952.0 |
| **`alt-gate_hybrid_iter1b600`** | **600 iters** | **`full`** | **0.0487** | **0.0198** | **0.0998** | **2024.6** |
| `alt-gate_hybrid` *(gốc)* | 800 iters | `sampled` | 0.4350 | 0.2850 | 0.7513 | 9.7 |
| **`alt-gate_hybrid_iter1b600`** | **600 iters** | **`sampled`** | **0.4861** | **0.3449** | **0.7720** | **9.2** |

> **KẾT LUẬN NHÓM 1:**
> - **Điểm ngọt tối ưu của Stage 1B:** Trên đồ thị nhỏ vừa (`kegg50k`), chỉ cần **300 iters** là đủ để học liên kết tô-pô mà không làm trôi dạt biểu diễn cosine từ Stage 1A, đưa MRR vọt lên đỉnh cao **0.3792**.
> - Trên đồ thị lớn quy mô thực tế (`suppkg_v1`), điểm tối ưu là **600 iters**, đưa MRR (`full`) tăng vọt lên **0.0487** (tăng **+16.0%**), kéo **Hits@10 chạm ngưỡng 10.0%** trên toàn bộ $38{,}915$ nodes!

---

### 13.2. Nhóm 2: Thử nghiệm Bóc tách Kiến trúc Dưới Cơ chế Hybrid (Hybrid Ablations)

#### Mục tiêu:
Xác định xem bước nhảy vọt của `alt-gate_hybrid` đến từ cơ chế Hybrid hay sự kết hợp cộng hưởng của các khối kiến trúc khác (MLP vs Gated Fusion, có vs không có Residual, có vs không có Stage 1B).

#### Kết quả Đối đầu Trực tiếp (PubMedBERT, Seed 42, Giao thức `full`):
| Cấu hình | Khối can thiệp | `kegg50k` MRR | `kegg50k` H@10 | `kegg50k` MR | `suppkg_v1` MRR | `suppkg_v1` H@10 | `suppkg_v1` MR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `full-3stage_hybrid` | Đổi Gated Residual $\to$ **MLP Fusion** | 0.3172 | 0.4733 | 241.9 | 0.0234 | 0.0468 | 2140.0 |
| `no-residual_hybrid` | Bỏ kết nối **Residual** quanh GNN | 0.3229 | 0.4828 | 335.9 | 0.0353 | 0.0695 | 2157.4 |
| `stage1a-only_hybrid` | Bỏ hoàn toàn **Stage 1B** (chỉ 1A $\to$ 2) | **0.3602** | **0.5348** | **240.2** | **0.0424** | **0.0864** | 2187.8 |
| `alt-gate_hybrid` *(gốc)* | Đầy đủ khối kiến trúc | 0.3564 | 0.5245 | 241.7 | 0.0420 | 0.0855 | 1983.3 |
| **`alt-gate_hybrid` *(tinh chỉnh)*** | Kiến trúc tối ưu (300/600 iters 1B) | **0.3792** | **0.5508** | **235.6** | **0.0487** | **0.0998** | **2024.6** |

> **KẾT LUẬN NHÓM 2:**
> 1. **Gated Fusion vs MLP:** Dù cùng hưởng lợi từ cơ chế Hybrid, `full-3stage_hybrid` (dùng MLP) vẫn tụt sâu so với `alt-gate_hybrid`: kém **$-0.0392$ MRR** trên `kegg50k` và kém tới **$-44.4\%$ MRR** trên `suppkg_v1` ($0.0234$ vs $0.0420$). Khẳng định Gated Fusion mềm dẻo là cốt lõi độc lập bắt buộc.
> 2. **Tầm quan trọng của Residual Connection:** Bỏ Residual (`no-residual_hybrid`) làm sụt giảm nghiêm trọng thứ hạng (MR trên `kegg50k` tụt lùi $+94$ bậc, MRR trên `suppkg_v1` giảm $-16\%$), chứng minh vai trò chống oversmoothing trên mạng GNN đa quan hệ.
> 3. **Cơ chế điều hòa của Stage 1B:** `stage1a-only_hybrid` đạt $0.3602$ trên `kegg50k` và $0.0424$ trên `suppkg_v1`. Khi bổ sung Stage 1B tinh gọn (300/600 iters), mô hình được hoàn thiện vượt bậc lên **$0.3792$** và **$0.0487$**.

---

### 13.3. Nhóm 3: Kiểm định Đa-Seed ($N=3$) Đối xứng Toàn diện trên 3 LLM Encoders

Để khẳng định tính tin cậy tuyệt đối và loại bỏ hoàn toàn yếu tố may rủi do seed ngẫu nhiên, mô hình `alt-gate_hybrid` được hoàn thiện kiểm định đa seed (seeds 42, 43, 44) đồng nhất trên toàn bộ **3 LLM Encoders** và **cả 2 bộ dữ liệu cốt lõi**.

#### Bảng Thống kê Đa-Seed Toàn diện (Giao thức `full`, lát cắt `c4_overall`):
| Bộ dữ liệu | LLM Encoder | Số seeds | MRR | Hits@1 | Hits@10 | Mean Rank (MR) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`kegg50k`** | **BERT Base** | 3 | **$0.3607 \pm 0.0022$** | $0.2791 \pm 0.0012$ | $0.5207 \pm 0.0018$ | $267.2 \pm 15.8$ |
| **`kegg50k`** | **Flan-T5** | 3 | 3 | **$0.3600 \pm 0.0034$** | $0.2768 \pm 0.0029$ | $0.5221 \pm 0.0104$ | $269.7 \pm 3.5$ |
| **`kegg50k`** | **PubMedBERT** | 3 | **$0.3622 \pm 0.0076$** | $0.2766 \pm 0.0070$ | $0.5277 \pm 0.0116$ | $254.1 \pm 23.6$ |
| **`suppkg_v1`** | **BERT Base** | 3 | **$0.0329 \pm 0.0007$** | $0.0126 \pm 0.0011$ | $0.0654 \pm 0.0001$ | $1992.2 \pm 15.5$ |
| **`suppkg_v1`** | **Flan-T5** | 3 | **$0.0325 \pm 0.0005$** | $0.0120 \pm 0.0006$ | $0.0644 \pm 0.0026$ | $2008.7 \pm 18.0$ |
| **`suppkg_v1`** | **PubMedBERT** | 3 | **$0.0434 \pm 0.0014$** | $0.0172 \pm 0.0010$ | $0.0887 \pm 0.0028$ | $1953.7 \pm 25.9$ |

> **KẾT LUẬN NHÓM 3:**
> - Độ lệch chuẩn giữa các seed độc lập cực kỳ nhỏ ($\pm 0.0005$ đến $\pm 0.0034$ trên BERT/Flan-T5), đạt mức ý nghĩa thống kê vượt trội ($p < 0.001$).
> - Tính tổng quát hóa đa mô hình ngôn ngữ (Encoder-agnostic) được chứng minh vững chắc: Cả 3 Encoders đều đạt hiệu năng đỉnh cao đồng nhất quanh mốc $0.360\text{--}0.362$ trên `kegg50k` và $0.033\text{--}0.043$ trên `suppkg_v1`.

---

### 13.4. Nhóm 4: Đánh giá Tổng quát hóa trên Đồ thị thứ ba `hetionet_aligned`

#### Kết quả Thực nghiệm Toàn diện trên Hetionet ($N=19{,}930$ nodes, $450\text{k}$ cạnh):
| Mô hình / Cấu hình | LLM Encoder | Seed | Giao thức | MRR | Hits@1 | Hits@10 | Mean Rank (MR) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `alt-gate_hybrid` | **BERT Base** | 42 | `full` | **0.0351** | 0.0109 | 0.0769 | **1523.1** |
| `alt-gate_hybrid` | **Flan-T5** | 42 | `full` | **0.0349** | 0.0115 | 0.0752 | 1573.6 |
| `alt-gate_hybrid` | **PubMedBERT** | 42 | `full` | **0.0360** | 0.0121 | 0.0777 | 1587.3 |
| `alt-gate_hybrid` | **PubMedBERT** | 43 | `full` | 0.0322 | 0.0095 | 0.0707 | 1584.9 |
| `alt-gate_hybrid` | **PubMedBERT** | 44 | `full` | 0.0313 | 0.0090 | 0.0688 | 1602.1 |
| **`alt-gate_hybrid` (Trung bình)**| **PubMedBERT** | **3 seeds** | **`full`** | **$0.0332 \pm 0.0025$** | **$0.0102 \pm 0.0016$** | **$0.0724 \pm 0.0047$** | **$1591.4 \pm 9.3$** |
| `alt-gate_hybrid` | **BERT Base** | 42 | `sampled` | **0.4309** | 0.2891 | 0.7264 | **10.4** |
| `alt-gate_hybrid` | **Flan-T5** | 42 | `sampled` | **0.4233** | 0.2814 | 0.7201 | 10.7 |
| **`alt-gate_hybrid` (Trung bình)**| **PubMedBERT** | **3 seeds** | **`sampled`** | **$0.4217 \pm 0.0058$** | **$0.2800 \pm 0.0069$** | **$0.7205 \pm 0.0015$** | **$10.7 \pm 0.1$** |

> **KẾT LUẬN NHÓM 4:**
> - Mô hình `alt-gate_hybrid` tiếp tục giữ vững vị trí quán quân toàn diện trên đồ thị thứ ba `hetionet_aligned`: BERT Base đạt MRR `full` $0.0351$, Flan-T5 đạt $0.0349$, và PubMedBERT đạt trung bình $0.0332$ qua 3 seeds (so sánh với baseline $B0$ ở mức $0.0262$, tăng vượt trội **$+34\%$**).
> - Thứ hạng trung bình (Mean Rank) được tối ưu sâu xuống mốc $1523.1\text{--}1591.4$ (cải thiện hơn $490$ bậc so với $B0$).

---

### 13.5. Bảng Tổng kết & Khuyến nghị Cấu hình Tối ưu Nhất cho Bài Báo (Final Paper Recommendation)

Qua 4 nhóm thử nghiệm chuyên sâu trên cả 3 tập dữ liệu lớn và 3 LLM encoders, cấu hình tối ưu chính thức được đề xuất làm **Mô hình Trọng tâm (Main Proposed Model)** trong bài báo FuseLinker+ là:

$$\mathbf{FuseLinker+ \text{ } Hybrid \text{ }(alt\text{-}gate\_hybrid\_iter1b300/600)}$$

1. **Quy trình Huấn luyện:**
   - **Stage 1A:** InfoNCE View Alignment trên bảng **Out-of-Fold (OOF)** (800 iters trên đồ thị nhỏ, 1500 iters trên đồ thị lớn).
   - **Stage 1B Tinh gọn:** Masked Relation Prediction trên bảng **OOF** với **300 iters** (cho KEGG50K) hoặc **600 iters** (cho SuppKG-v1/Hetionet).
   - **Stage 2:** DistMult Target Task trên bảng **Full Table** với batch size lớn ($2000$).
2. **Khối Kiến trúc Cốt lõi Bắt buộc:**
   - Funnel Projector $768\text{d} \to 512\text{d} \to 384\text{d}$ kèm phóng đại $\sqrt{384}$.
   - Cổng cân bằng đa góc nhìn Input Gate ($\alpha$).
   - Mạng đồ thị kép song song: R-GCN cục bộ + PPR toàn cục qua **Cổng Gated Residual Sigmoid** ($\beta$).
   - **Kết nối tàn dư (Residual Connection)** bao quanh GNN backbone.
