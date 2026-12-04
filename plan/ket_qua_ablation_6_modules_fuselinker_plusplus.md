# Kết Quả Ablation 6 Module Của Mô Hình FuseLinker++ (Full 1-vs-All & Bilateral Cold-Start)

> 📅 **Ngày hoàn tất:** 2026-11-28 · **GPU:** NVIDIA GeForce RTX 4090  
> 📊 **Quy mô thực nghiệm:** **252 lượt chạy** = 2 bộ dữ liệu (`kegg50k`, `hetionet_aligned`) $\times$ 3 Encoders (`PubMedBERT`, `BERT Base`, `Flan-T5`) $\times$ 3 Seeds (`42, 43, 44`) $\times$ 14 cấu hình (1 tham chiếu `best` + 13 biến thể ablation thuộc 6 Module).  
> 📌 **Mã nguồn & Dữ liệu gốc:** [`fuselinker_plus/model.py`](../fuselinker_plus/model.py) · [`fuselinker_plus/train.py`](../fuselinker_plus/train.py) · [`fuselinker_plus/run_ablation_plusplus.py`](../fuselinker_plus/run_ablation_plusplus.py) · [`fuselinker_plus/results/results.csv`](../fuselinker_plus/results/results.csv)

---

## 1. Phân Chia 6 Module & 14 Cấu Hình Thực Nghiệm

| Module | Tên cấu hình (`--config`) | Các giai đoạn chạy (`stages`) | Nội dung kiểm chứng |
|---|---|---|---|
| **M0 (Tham chiếu)** | `best` | `Stage 1A` $\to$ `Preserved 1B` $\to$ `Stage 2` | Mô hình **FuseLinker++** đầy đủ ($\mathcal{L}_{\text{CL}}$ ở 1A + bảo toàn căn chỉnh ở 1B + $\mathcal{L}_{\text{main}} + 0.35\mathcal{L}_{\text{cold}} + 0.5\mathcal{L}_{\text{align}}$ ở Stage 2) |
| **M1: Đầu vào & Cổng Nhận biết Bậc** | `ablation_no_deg_gate` | `Stage 1A` $\to$ `1B` $\to$ `Stage 2` | Bỏ cổng động $\gamma_v$ & mặt nạ bậc $\mathbb{I}(\deg > 0)$ (`input_fusion=fixed, w=0.5, use_deg_gate=0`) |
| | `ablation_no_freeze` | `Stage 1A` $\to$ `1B` $\to$ `Stage 2` | Mở khóa hai bảng nhúng LLM (`freeze=False`) |
| **M2: Phần dư Cấu trúc** | `ablation_no_struct_emb` | `Stage 1A` $\to$ `1B` $\to$ `Stage 2` | Bỏ bảng nhúng phần dư cấu trúc có mặt nạ bậc `struct_emb` (`use_struct_emb=0`) |
| **M3: Nhánh Đồ thị Kép & Cân bằng Quan hệ** | `ablation_no_ppr` | `Stage 1A` $\to$ `1B` $\to$ `Stage 2` | Bỏ nhánh khuếch tán toàn cục APPNP/PPR, chỉ giữ R-GCN (`use_ppr=0`) |
| | `ablation_no_rgcn` | `Stage 1A` $\to$ `1B` $\to$ `Stage 2` | Bỏ nhánh đa quan hệ R-GCN, chỉ giữ PPR (`branch_mode=ppr_only`) |
| | `ablation_no_rel_balance` | `Stage 1A` $\to$ `1B` $\to$ `Stage 2` | Bỏ chuẩn hóa cân bằng quan hệ, dùng chuẩn hóa tổng bậc $1/d(v)$ (`rel_balance_alpha=0.0`) |
| **M4: Gộp Nhánh & Kết nối Tàn dư** | `ablation_no_branch_gate` | `Stage 1A` $\to$ `1B` $\to$ `Stage 2` | Thay cổng Sigmoid $\beta_v$ bằng MLP và bỏ kết nối tàn dư $+z_v$ (`branch_fusion=mlp, residual=0`) |
| **M5: Huấn luyện Quy nạp Hai chiều** | `ablation_no_cold_loss` | `Stage 1A` $\to$ `1B` $\to$ `Stage 2` | Giữ nguyên Stage 1A, tắt nhánh quy nạp hai chiều ở Stage 2 ($\lambda_{\text{cold}} = \lambda_{\text{align}} = 0$) |
| | `ablation_no_cold_start` | `Stage 2` | Tắt cả Stage 1A lẫn nhánh quy nạp hai chiều (chỉ tối ưu $\mathcal{L}_{\text{main}}$ 1-vs-All CE thuần túy) |
| **M6: Huấn luyện Phân tầng 3 Giai đoạn (`1A / 1B / 2 / Joint`)** | `ablation_stage2_only` | **Chỉ `Stage 2`** | **w/o Stage 1A & 1B:** Bỏ tiền huấn luyện 1A & 1B, huấn luyện thẳng Stage 2 từ đầu |
| | `ablation_stage1b_only` | **`Stage 1B` ($\mathcal{L}_{\text{mask}}$) $\to$ `Stage 2`** | **w/o Stage 1A:** Bỏ căn chỉnh $\mathcal{L}_{\text{CL}}$, chỉ chạy đồ thị che giấu $\mathcal{L}_{\text{mask}}$ ở Stage 1B rồi vào Stage 2 |
| | `ablation_stage1a_1b_mask` | **`Stage 1A` ($\mathcal{L}_{\text{CL}}$) $\to$ `Stage 1B` ($\mathcal{L}_{\text{mask}}$) $\to$ `Stage 2`** | Chạy tường minh cả $\mathcal{L}_{\text{CL}}$ (Stage 1A) lẫn $\mathcal{L}_{\text{mask}}$ toàn đồ thị (Stage 1B) rồi vào Stage 2 |
| | `ablation_joint` | **`Joint` (1 giai đoạn gộp)** | Gộp cả 3 hàm mục tiêu ($\mathcal{L}_{\text{Stage2}} + \mathcal{L}_{\text{CL}} + \mathcal{L}_{\text{mask}}$) tối ưu đồng thời trong 1 vòng lặp |

---

## 2. Kết Quả Trên Bộ Dữ Liệu `kegg50k` (Giao thức `Full Filtered`, 3 Seeds `42, 43, 44`)

### 2.1. `kegg50k` — `PubMedBERT`

| Module | Config | Mô tả | Seeds | `c4_overall` MRR | $\Delta\text{MRR}$ | `c4` H@1 | `c4` H@3 | `c4` H@10 | `c4` MR |
|---|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Ref** | `best` | Full FuseLinker++ (Stage 1A + Preserved 1B + Stage 2) | 3 | **0.4908 ± 0.0030** | — | 0.4009 ± 0.0038 | 0.5328 ± 0.0055 | 0.6647 ± 0.0017 | 126.8 ± 5.4 |
| **M1** | `ablation_no_deg_gate` | w/o Dynamic & Degree-Aware Gate (`fixed 0.5, deg_gate=0`) | 3 | 0.4918 ± 0.0028 | +0.0010 | 0.4009 ± 0.0019 | 0.5320 ± 0.0037 | 0.6700 ± 0.0065 | 112.6 ± 2.6 |
| **M1** | `ablation_no_freeze` | w/o LLM Table Freezing (`freeze=False`) | 3 | 0.5021 ± 0.0016 | +0.0112 | 0.4196 ± 0.0023 | 0.5399 ± 0.0028 | 0.6593 ± 0.0021 | 179.4 ± 7.3 |
| **M2** | `ablation_no_struct_emb` | w/o Degree-Masked Structural Residual (`struct_emb=0`) | 3 | 0.4830 ± 0.0034 | **-0.0079** | 0.3908 ± 0.0045 | 0.5235 ± 0.0034 | 0.6618 ± 0.0049 | 130.1 ± 6.8 |
| **M3** | `ablation_no_ppr` | w/o Global PPR Branch (Only R-GCN) | 3 | 0.4735 ± 0.0034 | **-0.0174** | 0.3854 ± 0.0048 | 0.5114 ± 0.0038 | 0.6457 ± 0.0031 | 140.2 ± 3.9 |
| **M3** | `ablation_no_rgcn` | w/o Multi-Relational R-GCN Branch (Only PPR) | 3 | 0.4755 ± 0.0025 | **-0.0153** | 0.3842 ± 0.0028 | 0.5156 ± 0.0022 | 0.6572 ± 0.0037 | 119.4 ± 3.0 |
| **M3** | `ablation_no_rel_balance` | w/o Relation-Balanced Norm ($\alpha_{\text{rel}}=0.0$) | 3 | 0.4909 ± 0.0037 | +0.0000 | 0.4008 ± 0.0054 | 0.5325 ± 0.0057 | 0.6671 ± 0.0013 | 126.4 ± 4.5 |
| **M4** | `ablation_no_branch_gate` | w/o Sigmoid Branch Gate $\beta$ & Residual (`MLP, res=0`) | 3 | 0.4427 ± 0.0072 | **-0.0482** | 0.3573 ± 0.0081 | 0.4756 ± 0.0059 | 0.6103 ± 0.0064 | 185.4 ± 5.5 |
| **M5** | `ablation_no_cold_loss` | w/o Bilateral Cold-Start Loss (Stage 1A kept, $\mathcal{L}_{\text{cold}}=\mathcal{L}_{\text{align}}=0$) | 3 | 0.4855 ± 0.0005 | **-0.0053** | 0.3955 ± 0.0013 | 0.5256 ± 0.0011 | 0.6607 ± 0.0015 | 144.7 ± 2.4 |
| **M5** | `ablation_no_cold_start` | w/o Stage 1A & Bilateral Cold-Start (Only 1-vs-All $\mathcal{L}_{\text{main}}$) | 3 | 0.4582 ± 0.0091 | **-0.0326** | 0.3710 ± 0.0095 | 0.4932 ± 0.0090 | 0.6303 ± 0.0092 | 164.3 ± 7.5 |
| **M6** | `ablation_stage2_only` | Train Stage 2 Only (w/o Stage 1A & Stage 1B) | 3 | 0.4625 ± 0.0043 | **-0.0284** | 0.3742 ± 0.0070 | 0.4990 ± 0.0025 | 0.6365 ± 0.0055 | 152.9 ± 7.9 |
| **M6** | `ablation_stage1b_only` | Train Stage 1B ($\mathcal{L}_{\text{mask}}$) + Stage 2 (w/o Stage 1A $\mathcal{L}_{\text{CL}}$) | 3 | 0.4645 ± 0.0026 | **-0.0263** | 0.3750 ± 0.0034 | 0.5023 ± 0.0020 | 0.6430 ± 0.0034 | 146.9 ± 6.9 |
| **M6** | `ablation_stage1a_1b_mask` | Train Stage 1A ($\mathcal{L}_{\text{CL}}$) + Stage 1B ($\mathcal{L}_{\text{mask}}$) + Stage 2 | 3 | 0.4885 ± 0.0073 | -0.0024 | 0.3992 ± 0.0089 | 0.5274 ± 0.0054 | 0.6638 ± 0.0017 | 129.4 ± 1.9 |
| **M6** | `ablation_joint` | Joint 1-Stage Training ($\mathcal{L}_{\text{CL}} + \mathcal{L}_{\text{mask}} + \mathcal{L}_{\text{Stage2}}$ simultaneously) | 3 | 0.4475 ± 0.0040 | **-0.0433** | 0.3601 ± 0.0057 | 0.4825 ± 0.0017 | 0.6228 ± 0.0003 | 141.2 ± 3.8 |

### 2.2. `kegg50k` — `BERT Base`

| Module | Config | Mô tả | Seeds | `c4_overall` MRR | $\Delta\text{MRR}$ | `c4` H@1 | `c4` H@3 | `c4` H@10 | `c4` MR |
|---|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Ref** | `best` | Full FuseLinker++ (Stage 1A + Preserved 1B + Stage 2) | 3 | **0.4711 ± 0.0029** | — | 0.3853 ± 0.0049 | 0.5074 ± 0.0009 | 0.6378 ± 0.0010 | 182.9 ± 9.4 |
| **M1** | `ablation_no_deg_gate` | w/o Dynamic & Degree-Aware Gate (`fixed 0.5, deg_gate=0`) | 3 | 0.4663 ± 0.0033 | **-0.0047** | 0.3793 ± 0.0014 | 0.5046 ± 0.0067 | 0.6339 ± 0.0030 | 168.4 ± 3.6 |
| **M1** | `ablation_no_freeze` | w/o LLM Table Freezing (`freeze=False`) | 3 | 0.4907 ± 0.0016 | +0.0196 | 0.4074 ± 0.0023 | 0.5260 ± 0.0015 | 0.6527 ± 0.0025 | 219.3 ± 18.8 |
| **M2** | `ablation_no_struct_emb` | w/o Degree-Masked Structural Residual (`struct_emb=0`) | 3 | 0.4643 ± 0.0013 | **-0.0068** | 0.3779 ± 0.0006 | 0.5015 ± 0.0041 | 0.6342 ± 0.0038 | 182.3 ± 10.3 |
| **M3** | `ablation_no_ppr` | w/o Global PPR Branch (Only R-GCN) | 3 | 0.4451 ± 0.0084 | **-0.0260** | 0.3610 ± 0.0106 | 0.4796 ± 0.0086 | 0.6079 ± 0.0034 | 190.7 ± 6.9 |
| **M3** | `ablation_no_rgcn` | w/o Multi-Relational R-GCN Branch (Only PPR) | 3 | 0.4545 ± 0.0036 | **-0.0166** | 0.3670 ± 0.0047 | 0.4924 ± 0.0023 | 0.6231 ± 0.0044 | 174.2 ± 5.6 |
| **M3** | `ablation_no_rel_balance` | w/o Relation-Balanced Norm ($\alpha_{\text{rel}}=0.0$) | 3 | 0.4711 ± 0.0034 | +0.0000 | 0.3854 ± 0.0053 | 0.5079 ± 0.0015 | 0.6389 ± 0.0029 | 181.4 ± 11.9 |
| **M4** | `ablation_no_branch_gate` | w/o Sigmoid Branch Gate $\beta$ & Residual (`MLP, res=0`) | 3 | 0.4102 ± 0.0015 | **-0.0609** | 0.3274 ± 0.0015 | 0.4408 ± 0.0049 | 0.5734 ± 0.0018 | 239.8 ± 0.1 |
| **M5** | `ablation_no_cold_loss` | w/o Bilateral Cold-Start Loss (Stage 1A kept, $\mathcal{L}_{\text{cold}}=\mathcal{L}_{\text{align}}=0$) | 3 | 0.4658 ± 0.0021 | **-0.0053** | 0.3813 ± 0.0021 | 0.5012 ± 0.0039 | 0.6329 ± 0.0022 | 208.3 ± 4.7 |
| **M5** | `ablation_no_cold_start` | w/o Stage 1A & Bilateral Cold-Start (Only 1-vs-All $\mathcal{L}_{\text{main}}$) | 3 | 0.4457 ± 0.0063 | **-0.0253** | 0.3602 ± 0.0062 | 0.4824 ± 0.0045 | 0.6119 ± 0.0067 | 211.7 ± 7.3 |
| **M6** | `ablation_stage2_only` | Train Stage 2 Only (w/o Stage 1A & Stage 1B) | 3 | 0.4413 ± 0.0055 | **-0.0298** | 0.3555 ± 0.0060 | 0.4767 ± 0.0075 | 0.6084 ± 0.0059 | 195.9 ± 5.0 |
| **M6** | `ablation_stage1b_only` | Train Stage 1B ($\mathcal{L}_{\text{mask}}$) + Stage 2 (w/o Stage 1A $\mathcal{L}_{\text{CL}}$) | 3 | 0.4471 ± 0.0036 | **-0.0240** | 0.3608 ± 0.0046 | 0.4831 ± 0.0035 | 0.6146 ± 0.0026 | 196.8 ± 3.2 |
| **M6** | `ablation_stage1a_1b_mask` | Train Stage 1A ($\mathcal{L}_{\text{CL}}$) + Stage 1B ($\mathcal{L}_{\text{mask}}$) + Stage 2 | 3 | **0.4715 ± 0.0019** | +0.0005 | 0.3852 ± 0.0026 | 0.5083 ± 0.0017 | 0.6417 ± 0.0023 | 183.3 ± 4.5 |
| **M6** | `ablation_joint` | Joint 1-Stage Training ($\mathcal{L}_{\text{CL}} + \mathcal{L}_{\text{mask}} + \mathcal{L}_{\text{Stage2}}$ simultaneously) | 3 | 0.4274 ± 0.0065 | **-0.0437** | 0.3428 ± 0.0086 | 0.4617 ± 0.0042 | 0.5931 ± 0.0040 | 194.5 ± 12.8 |

### 2.3. `kegg50k` — `Flan-T5`

| Module | Config | Mô tả | Seeds | `c4_overall` MRR | $\Delta\text{MRR}$ | `c4` H@1 | `c4` H@3 | `c4` H@10 | `c4` MR |
|---|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Ref** | `best` | Full FuseLinker++ (Stage 1A + Preserved 1B + Stage 2) | 3 | **0.4638 ± 0.0022** | — | 0.3762 ± 0.0017 | 0.5027 ± 0.0037 | 0.6303 ± 0.0028 | 196.1 ± 4.2 |
| **M1** | `ablation_no_deg_gate` | w/o Dynamic & Degree-Aware Gate (`fixed 0.5, deg_gate=0`) | 3 | 0.4617 ± 0.0012 | **-0.0021** | 0.3746 ± 0.0018 | 0.5002 ± 0.0003 | 0.6280 ± 0.0021 | 176.6 ± 6.1 |
| **M1** | `ablation_no_freeze` | w/o LLM Table Freezing (`freeze=False`) | 3 | 0.4925 ± 0.0021 | +0.0287 | 0.4089 ± 0.0033 | 0.5313 ± 0.0033 | 0.6497 ± 0.0044 | 212.7 ± 1.4 |
| **M2** | `ablation_no_struct_emb` | w/o Degree-Masked Structural Residual (`struct_emb=0`) | 3 | 0.4549 ± 0.0025 | **-0.0089** | 0.3655 ± 0.0025 | 0.4942 ± 0.0040 | 0.6260 ± 0.0037 | 197.6 ± 2.5 |
| **M3** | `ablation_no_ppr` | w/o Global PPR Branch (Only R-GCN) | 3 | 0.4356 ± 0.0030 | **-0.0282** | 0.3512 ± 0.0042 | 0.4699 ± 0.0013 | 0.6004 ± 0.0044 | 214.8 ± 5.0 |
| **M3** | `ablation_no_rgcn` | w/o Multi-Relational R-GCN Branch (Only PPR) | 3 | 0.4514 ± 0.0021 | **-0.0124** | 0.3633 ± 0.0033 | 0.4897 ± 0.0036 | 0.6208 ± 0.0050 | 185.3 ± 4.5 |
| **M3** | `ablation_no_rel_balance` | w/o Relation-Balanced Norm ($\alpha_{\text{rel}}=0.0$) | 3 | 0.4640 ± 0.0010 | +0.0002 | 0.3768 ± 0.0017 | 0.5040 ± 0.0029 | 0.6302 ± 0.0013 | 198.7 ± 3.4 |
| **M4** | `ablation_no_branch_gate` | w/o Sigmoid Branch Gate $\beta$ & Residual (`MLP, res=0`) | 3 | 0.4090 ± 0.0018 | **-0.0548** | 0.3269 ± 0.0011 | 0.4381 ± 0.0039 | 0.5701 ± 0.0048 | 252.3 ± 3.4 |
| **M5** | `ablation_no_cold_loss` | w/o Bilateral Cold-Start Loss (Stage 1A kept, $\mathcal{L}_{\text{cold}}=\mathcal{L}_{\text{align}}=0$) | 3 | 0.4595 ± 0.0032 | **-0.0043** | 0.3735 ± 0.0027 | 0.4946 ± 0.0054 | 0.6251 ± 0.0064 | 221.6 ± 6.2 |
| **M5** | `ablation_no_cold_start` | w/o Stage 1A & Bilateral Cold-Start (Only 1-vs-All $\mathcal{L}_{\text{main}}$) | 3 | 0.4433 ± 0.0055 | **-0.0205** | 0.3573 ± 0.0049 | 0.4775 ± 0.0063 | 0.6153 ± 0.0090 | 210.8 ± 4.7 |
| **M6** | `ablation_stage2_only` | Train Stage 2 Only (w/o Stage 1A & Stage 1B) | 3 | 0.4393 ± 0.0068 | **-0.0245** | 0.3547 ± 0.0074 | 0.4720 ± 0.0074 | 0.6073 ± 0.0066 | 200.1 ± 1.7 |
| **M6** | `ablation_stage1b_only` | Train Stage 1B ($\mathcal{L}_{\text{mask}}$) + Stage 2 (w/o Stage 1A $\mathcal{L}_{\text{CL}}$) | 3 | 0.4412 ± 0.0081 | **-0.0226** | 0.3555 ± 0.0088 | 0.4734 ± 0.0074 | 0.6113 ± 0.0068 | 197.7 ± 2.6 |
| **M6** | `ablation_stage1a_1b_mask` | Train Stage 1A ($\mathcal{L}_{\text{CL}}$) + Stage 1B ($\mathcal{L}_{\text{mask}}$) + Stage 2 | 3 | 0.4614 ± 0.0011 | -0.0024 | 0.3727 ± 0.0012 | 0.5018 ± 0.0031 | 0.6316 ± 0.0022 | 201.1 ± 7.5 |
| **M6** | `ablation_joint` | Joint 1-Stage Training ($\mathcal{L}_{\text{CL}} + \mathcal{L}_{\text{mask}} + \mathcal{L}_{\text{Stage2}}$ simultaneously) | 3 | 0.4220 ± 0.0041 | **-0.0418** | 0.3377 ± 0.0036 | 0.4534 ± 0.0044 | 0.5885 ± 0.0014 | 199.7 ± 7.2 |

---

## 3. Kết Quả Trên Bộ Dữ Liệu Đa Quan Hệ & Quy Nạp `hetionet_aligned` (Giao thức `Full Filtered`, 3 Seeds `42, 43, 44`)

### 3.1. `hetionet_aligned` — `PubMedBERT`

| Module | Config | Mô tả | Seeds | `c4_overall` MRR | $\Delta\text{MRR}$ (`c4`) | `c4` H@1 | `c4` H@10 | `c1_train_seen` MRR | `c2_one_seen` MRR (Quy nạp) |
|---|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Ref** | `best` | Full FuseLinker++ (Stage 1A + Preserved 1B + Stage 2) | 3 | **0.0555 ± 0.0015** | — | 0.0235 ± 0.0010 | 0.1150 ± 0.0033 | 0.0553 ± 0.0015 | **0.0952 ± 0.0028** |
| **M1** | `ablation_no_deg_gate` | w/o Dynamic & Degree-Aware Gate (`fixed 0.5, deg_gate=0`) | 3 | 0.0560 ± 0.0006 | +0.0005 | 0.0237 ± 0.0004 | 0.1159 ± 0.0016 | 0.0559 ± 0.0006 | **0.0911 ± 0.0046** |
| **M1** | `ablation_no_freeze` | w/o LLM Table Freezing (`freeze=False`) | 3 | 0.0616 ± 0.0001 | +0.0061 | 0.0263 ± 0.0002 | 0.1281 ± 0.0006 | 0.0615 ± 0.0001 | **0.0840 ± 0.0025** |
| **M2** | `ablation_no_struct_emb` | w/o Degree-Masked Structural Residual (`struct_emb=0`) | 3 | 0.0571 ± 0.0020 | +0.0016 | 0.0251 ± 0.0012 | 0.1169 ± 0.0039 | 0.0570 ± 0.0020 | **0.0889 ± 0.0039** |
| **M3** | `ablation_no_ppr` | w/o Global PPR Branch (Only R-GCN) | 3 | 0.0561 ± 0.0004 | +0.0006 | 0.0239 ± 0.0001 | 0.1156 ± 0.0011 | 0.0560 ± 0.0004 | **0.0919 ± 0.0022** |
| **M3** | `ablation_no_rgcn` | w/o Multi-Relational R-GCN Branch (Only PPR) | 3 | **0.0542 ± 0.0014** | **-0.0013** | 0.0228 ± 0.0009 | 0.1126 ± 0.0020 | 0.0540 ± 0.0014 | 0.0940 ± 0.0025 |
| **M3** | `ablation_no_rel_balance` | w/o Relation-Balanced Norm ($\alpha_{\text{rel}}=0.0$) | 3 | **0.0546 ± 0.0006** | **-0.0009** | 0.0232 ± 0.0003 | 0.1129 ± 0.0033 | 0.0545 ± 0.0006 | 0.0957 ± 0.0007 |
| **M4** | `ablation_no_branch_gate` | w/o Sigmoid Branch Gate $\beta$ & Residual (`MLP, res=0`) | 3 | 0.0618 ± 0.0006 | +0.0063 | 0.0272 ± 0.0005 | 0.1268 ± 0.0012 | 0.0617 ± 0.0006 | **0.0862 ± 0.0040** |
| **M5** | `ablation_no_cold_loss` | w/o Bilateral Cold-Start Loss (Stage 1A kept, $\mathcal{L}_{\text{cold}}=\mathcal{L}_{\text{align}}=0$) | 3 | **0.0515 ± 0.0002** | **-0.0039** | 0.0211 ± 0.0002 | 0.1071 ± 0.0003 | 0.0515 ± 0.0002 | **0.0663 ± 0.0061** |
| **M5** | `ablation_no_cold_start` | w/o Stage 1A & Bilateral Cold-Start (Only 1-vs-All $\mathcal{L}_{\text{main}}$) | 3 | **0.0522 ± 0.0004** | **-0.0033** | 0.0215 ± 0.0002 | 0.1086 ± 0.0012 | 0.0521 ± 0.0004 | **0.0748 ± 0.0068** |
| **M6** | `ablation_stage2_only` | Train Stage 2 Only (w/o Stage 1A & Stage 1B) | 3 | 0.0564 ± 0.0009 | +0.0009 | 0.0240 ± 0.0009 | 0.1173 ± 0.0010 | 0.0563 ± 0.0009 | 0.0912 ± 0.0051 |
| **M6** | `ablation_stage1b_only` | Train Stage 1B ($\mathcal{L}_{\text{mask}}$) + Stage 2 (w/o Stage 1A $\mathcal{L}_{\text{CL}}$) | 3 | 0.0578 ± 0.0017 | +0.0024 | 0.0248 ± 0.0015 | 0.1197 ± 0.0018 | 0.0577 ± 0.0017 | 0.0906 ± 0.0008 |
| **M6** | `ablation_stage1a_1b_mask` | Train Stage 1A ($\mathcal{L}_{\text{CL}}$) + Stage 1B ($\mathcal{L}_{\text{mask}}$) + Stage 2 | 3 | 0.0562 ± 0.0008 | +0.0007 | 0.0240 ± 0.0007 | 0.1162 ± 0.0014 | 0.0560 ± 0.0008 | 0.0927 ± 0.0012 |
| **M6** | `ablation_joint` | Joint 1-Stage Training ($\mathcal{L}_{\text{CL}} + \mathcal{L}_{\text{mask}} + \mathcal{L}_{\text{Stage2}}$ simultaneously) | 3 | **0.0551 ± 0.0011** | **-0.0004** | 0.0241 ± 0.0009 | 0.1126 ± 0.0018 | 0.0550 ± 0.0011 | **0.0868 ± 0.0144** |

### 3.2. `hetionet_aligned` — `BERT Base`

| Module | Config | Mô tả | Seeds | `c4_overall` MRR | $\Delta\text{MRR}$ (`c4`) | `c4` H@1 | `c4` H@10 | `c1_train_seen` MRR | `c2_one_seen` MRR (Quy nạp) |
|---|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Ref** | `best` | Full FuseLinker++ (Stage 1A + Preserved 1B + Stage 2) | 3 | **0.0578 ± 0.0006** | — | 0.0250 ± 0.0009 | 0.1191 ± 0.0003 | 0.0577 ± 0.0006 | **0.0915 ± 0.0042** |
| **M1** | `ablation_no_deg_gate` | w/o Dynamic & Degree-Aware Gate (`fixed 0.5, deg_gate=0`) | 3 | 0.0598 ± 0.0009 | +0.0020 | 0.0270 ± 0.0007 | 0.1207 ± 0.0030 | 0.0597 ± 0.0009 | 0.0914 ± 0.0044 |
| **M1** | `ablation_no_freeze` | w/o LLM Table Freezing (`freeze=False`) | 3 | 0.0611 ± 0.0009 | +0.0033 | 0.0260 ± 0.0011 | 0.1279 ± 0.0001 | 0.0610 ± 0.0009 | **0.0846 ± 0.0023** |
| **M2** | `ablation_no_struct_emb` | w/o Degree-Masked Structural Residual (`struct_emb=0`) | 3 | 0.0586 ± 0.0001 | +0.0008 | 0.0259 ± 0.0001 | 0.1201 ± 0.0006 | 0.0585 ± 0.0001 | 0.0910 ± 0.0083 |
| **M3** | `ablation_no_ppr` | w/o Global PPR Branch (Only R-GCN) | 3 | 0.0583 ± 0.0011 | +0.0005 | 0.0252 ± 0.0008 | 0.1199 ± 0.0024 | 0.0582 ± 0.0011 | **0.0877 ± 0.0017** |
| **M3** | `ablation_no_rgcn` | w/o Multi-Relational R-GCN Branch (Only PPR) | 3 | **0.0554 ± 0.0006** | **-0.0024** | 0.0236 ± 0.0007 | 0.1149 ± 0.0003 | 0.0553 ± 0.0007 | 0.0902 ± 0.0049 |
| **M3** | `ablation_no_rel_balance` | w/o Relation-Balanced Norm ($\alpha_{\text{rel}}=0.0$) | 3 | 0.0579 ± 0.0013 | +0.0001 | 0.0255 ± 0.0012 | 0.1181 ± 0.0026 | 0.0578 ± 0.0013 | 0.0924 ± 0.0027 |
| **M4** | `ablation_no_branch_gate` | w/o Sigmoid Branch Gate $\beta$ & Residual (`MLP, res=0`) | 3 | 0.0620 ± 0.0009 | +0.0042 | 0.0278 ± 0.0008 | 0.1261 ± 0.0014 | 0.0619 ± 0.0009 | **0.0884 ± 0.0023** |
| **M5** | `ablation_no_cold_loss` | w/o Bilateral Cold-Start Loss (Stage 1A kept, $\mathcal{L}_{\text{cold}}=\mathcal{L}_{\text{align}}=0$) | 3 | **0.0561 ± 0.0018** | **-0.0017** | 0.0239 ± 0.0015 | 0.1160 ± 0.0029 | 0.0560 ± 0.0018 | **0.0695 ± 0.0064** |
| **M5** | `ablation_no_cold_start` | w/o Stage 1A & Bilateral Cold-Start (Only 1-vs-All $\mathcal{L}_{\text{main}}$) | 3 | **0.0570 ± 0.0000** | **-0.0008** | 0.0245 ± 0.0001 | 0.1172 ± 0.0010 | 0.0570 ± 0.0000 | **0.0626 ± 0.0051** |
| **M6** | `ablation_stage2_only` | Train Stage 2 Only (w/o Stage 1A & Stage 1B) | 3 | 0.0591 ± 0.0011 | +0.0013 | 0.0265 ± 0.0010 | 0.1204 ± 0.0014 | 0.0590 ± 0.0011 | 0.0915 ± 0.0043 |
| **M6** | `ablation_stage1b_only` | Train Stage 1B ($\mathcal{L}_{\text{mask}}$) + Stage 2 (w/o Stage 1A $\mathcal{L}_{\text{CL}}$) | 3 | 0.0588 ± 0.0016 | +0.0010 | 0.0257 ± 0.0015 | 0.1206 ± 0.0023 | 0.0587 ± 0.0016 | **0.0867 ± 0.0031** |
| **M6** | `ablation_stage1a_1b_mask` | Train Stage 1A ($\mathcal{L}_{\text{CL}}$) + Stage 1B ($\mathcal{L}_{\text{mask}}$) + Stage 2 | 3 | **0.0599 ± 0.0016** | +0.0021 | 0.0267 ± 0.0016 | 0.1218 ± 0.0011 | 0.0598 ± 0.0016 | 0.0865 ± 0.0058 |
| **M6** | `ablation_joint` | Joint 1-Stage Training ($\mathcal{L}_{\text{CL}} + \mathcal{L}_{\text{mask}} + \mathcal{L}_{\text{Stage2}}$ simultaneously) | 3 | **0.0548 ± 0.0005** | **-0.0030** | 0.0237 ± 0.0002 | 0.1129 ± 0.0011 | 0.0547 ± 0.0005 | 0.0953 ± 0.0057 |

### 3.3. `hetionet_aligned` — `Flan-T5`

| Module | Config | Mô tả | Seeds | `c4_overall` MRR | $\Delta\text{MRR}$ (`c4`) | `c4` H@1 | `c4` H@10 | `c1_train_seen` MRR | `c2_one_seen` MRR (Quy nạp) |
|---|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Ref** | `best` | Full FuseLinker++ (Stage 1A + Preserved 1B + Stage 2) | 3 | **0.0563 ± 0.0012** | — | 0.0238 ± 0.0011 | 0.1168 ± 0.0017 | 0.0562 ± 0.0012 | **0.0896 ± 0.0063** |
| **M1** | `ablation_no_deg_gate` | w/o Dynamic & Degree-Aware Gate (`fixed 0.5, deg_gate=0`) | 3 | 0.0579 ± 0.0014 | +0.0016 | 0.0254 ± 0.0011 | 0.1184 ± 0.0022 | 0.0578 ± 0.0014 | 0.0888 ± 0.0059 |
| **M1** | `ablation_no_freeze` | w/o LLM Table Freezing (`freeze=False`) | 3 | 0.0596 ± 0.0009 | +0.0033 | 0.0249 ± 0.0007 | 0.1255 ± 0.0021 | 0.0595 ± 0.0010 | **0.0869 ± 0.0066** |
| **M2** | `ablation_no_struct_emb` | w/o Degree-Masked Structural Residual (`struct_emb=0`) | 3 | 0.0589 ± 0.0001 | +0.0027 | 0.0258 ± 0.0002 | 0.1210 ± 0.0004 | 0.0588 ± 0.0001 | 0.0908 ± 0.0020 |
| **M3** | `ablation_no_ppr` | w/o Global PPR Branch (Only R-GCN) | 3 | 0.0576 ± 0.0009 | +0.0013 | 0.0248 ± 0.0007 | 0.1191 ± 0.0018 | 0.0575 ± 0.0009 | 0.0904 ± 0.0059 |
| **M3** | `ablation_no_rgcn` | w/o Multi-Relational R-GCN Branch (Only PPR) | 3 | 0.0567 ± 0.0005 | +0.0004 | 0.0245 ± 0.0003 | 0.1169 ± 0.0013 | 0.0566 ± 0.0005 | 0.0910 ± 0.0012 |
| **M3** | `ablation_no_rel_balance` | w/o Relation-Balanced Norm ($\alpha_{\text{rel}}=0.0$) | 3 | 0.0570 ± 0.0007 | +0.0008 | 0.0250 ± 0.0004 | 0.1165 ± 0.0019 | 0.0569 ± 0.0007 | 0.0886 ± 0.0028 |
| **M4** | `ablation_no_branch_gate` | w/o Sigmoid Branch Gate $\beta$ & Residual (`MLP, res=0`) | 3 | 0.0615 ± 0.0005 | +0.0053 | 0.0275 ± 0.0002 | 0.1254 ± 0.0011 | 0.0614 ± 0.0005 | 0.0920 ± 0.0009 |
| **M5** | `ablation_no_cold_loss` | w/o Bilateral Cold-Start Loss (Stage 1A kept, $\mathcal{L}_{\text{cold}}=\mathcal{L}_{\text{align}}=0$) | 3 | 0.0562 ± 0.0017 | **-0.0001** | 0.0237 ± 0.0013 | 0.1171 ± 0.0020 | 0.0562 ± 0.0017 | **0.0678 ± 0.0046** |
| **M5** | `ablation_no_cold_start` | w/o Stage 1A & Bilateral Cold-Start (Only 1-vs-All $\mathcal{L}_{\text{main}}$) | 3 | **0.0558 ± 0.0003** | **-0.0005** | 0.0236 ± 0.0003 | 0.1158 ± 0.0010 | 0.0557 ± 0.0003 | **0.0770 ± 0.0067** |
| **M6** | `ablation_stage2_only` | Train Stage 2 Only (w/o Stage 1A & Stage 1B) | 3 | 0.0582 ± 0.0004 | +0.0019 | 0.0254 ± 0.0010 | 0.1192 ± 0.0012 | 0.0581 ± 0.0004 | 0.0926 ± 0.0032 |
| **M6** | `ablation_stage1b_only` | Train Stage 1B ($\mathcal{L}_{\text{mask}}$) + Stage 2 (w/o Stage 1A $\mathcal{L}_{\text{CL}}$) | 3 | 0.0585 ± 0.0012 | +0.0022 | 0.0255 ± 0.0008 | 0.1204 ± 0.0025 | 0.0583 ± 0.0012 | 0.0919 ± 0.0055 |
| **M6** | `ablation_stage1a_1b_mask` | Train Stage 1A ($\mathcal{L}_{\text{CL}}$) + Stage 1B ($\mathcal{L}_{\text{mask}}$) + Stage 2 | 3 | 0.0567 ± 0.0005 | +0.0004 | 0.0244 ± 0.0006 | 0.1169 ± 0.0011 | 0.0566 ± 0.0005 | 0.0916 ± 0.0061 |
| **M6** | `ablation_joint` | Joint 1-Stage Training ($\mathcal{L}_{\text{CL}} + \mathcal{L}_{\text{mask}} + \mathcal{L}_{\text{Stage2}}$ simultaneously) | 3 | **0.0548 ± 0.0007** | **-0.0015** | 0.0238 ± 0.0006 | 0.1122 ± 0.0011 | 0.0546 ± 0.0008 | 0.0910 ± 0.0021 |
