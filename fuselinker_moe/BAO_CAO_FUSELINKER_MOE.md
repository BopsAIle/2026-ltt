# Báo cáo Toàn diện: `FuseLinker-MoE` (`FL-MoE`) — Kiến trúc Mixture-of-Experts Tinh gọn cho Dự đoán Liên kết KG Y sinh

> [!IMPORTANT]
> **Tóm tắt điều hành:** **FuseLinker-MoE** ([fuselinker_moe/](file:///home/anhlq/Documents/2026-ltt/fuselinker_moe/)) được thiết kế nhằm loại bỏ sự phức tạp chồng chéo ("over-engineering") của `FL++ v2` ([fuselinker_v2/](file:///home/anhlq/Documents/2026-ltt/fuselinker_v2/)) mà vẫn giữ nguyên kỷ luật **zero-leakage** và **bit-for-bit ranking parity**. Mô hình rút gọn quy trình huấn luyện từ **4 giai đoạn (5 bước)** xuống **2 bước**, cắt giảm **48.7%–75.1% tổng số tham số khả huấn** theo cấu hình preset từng bộ dữ liệu (giảm **43.5%–78.3% tham số quy nạp** và **61.6%–63.0% tham số Path Expert**), thống nhất một kiến trúc duy nhất cho cả 4 bộ dữ liệu, đồng thời **vượt qua toàn bộ các mô hình đối chuẩn trong paper** (`Pop`, `FuseLinker (gốc)`, 10 mô hình KGE/GNN và `KLaR`) trên **12/12 cặp (bộ dữ liệu × bộ mã hóa)**. Đặc biệt, `FL-MoE` **vượt `FL++ v2`** trên `KEGG50k` (`0.6001 ± 0.0020` so với `0.5954 ± 0.0013`) và `SuppKG` (`0.1074 ± 0.0018` so với `0.0945 ± 0.0020`, vượt `RotatE` +14.4% với PubMedBERT và thắng `RotatE` trên cả BERT Base lẫn Flan-T5 Base).

---

## 1. Động lực Tinh gọn từ `FL++ v2` sang `FuseLinker-MoE`

Trong `FL++ v2`, để xử lý đồng thời hai thái cực đồ thị (đồ thị biên soạn thưa nhiều đường đi như `KEGG50k` và đồ thị nhiều hub thưa như `Hetionet`, `SuppKG`, `PrimeKG`), kiến trúc tích tụ nhiều thành phần nối tiếp và rẽ nhánh phức tạp (4 giai đoạn huấn luyện `1A -> 1B-a -> 1B-b -> 2 -> 3`, 2 nhánh GNN song song, 4 đầu giải mã, bộ máy cấu trúc 11 kênh, và cờ `use_cplx_id` rẽ nhánh theo từng bộ dữ liệu). Điều này dễ gây ấn tượng "over-engineering" khi phản biện.

**FuseLinker-MoE** giữ lại 3 trụ cột thực sự tạo nên hiệu năng vượt trội (kiểm chứng từ ablation), tổ chức chúng thành một **Mixture-of-Experts (MoE) 3 chuyên gia tường minh** và loại bỏ toàn bộ kỹ thuật phụ trợ không thiết yếu:

| Thành phần | `FL++ v2` | `FuseLinker-MoE` (`FL-MoE`) | Lý do tinh gọn |
|---|---|---|---|
| **Quy trình huấn luyện** | 4 giai đoạn / 5 bước (`1A InfoNCE OOF` → `1B-a` → `1B-b` → `2` → `3`) | **2 bước** (`Step 1`: Neural MoE End-to-End → `Step 2a`: Path 4Ch OOF Calibration + `Step 2b`: Valid Blend) | Ablation của `FL++ v2` cho thấy bỏ `1A` và `1B-a` không làm giảm điểm; hợp nhất thành 1 bước neural gọn sạch. |
| **Bộ chiếu văn bản đầu vào** | `ResidualFunnelProjector` (2 lớp + linear shortcut + `InfoNCE`) + `Text-KNN` láng giềng | **1 khối tuyến tính mỗi góc nhìn** (`Linear + LayerNorm + Dropout` cho `gt_proj` & `nm_proj` sau `zscore`) | Loại bỏ `InfoNCE`, `ResidualFunnel` và `Text-KNN` tại đầu vào nhưng vẫn giữ `OOF` 3-fold chống rò rỉ cho `graphtext`. |
| **Xương sống GNN** | 2 nhánh song song (`BDD R-GCN` + `APPNP K=10`) + `branch_gate` + `sem_scale` | **1 xương sống duy nhất: `ResidualRGCNLayer`** trên `RelationGraph` (`2` lớp trên KEGG/Hetionet/SuppKG; `1` lớp trên PrimeKG) | Giảm nửa bộ nhớ và số phép tính truyền thông điệp, dễ diễn giải. |
| **Đầu giải mã / Chuyên gia** | 4 đầu cộng trực tiếp (`ComplEx_full`, `ComplEx_sem`, `RotatE`, `W_slot_text`) + cờ `use_cplx_id` theo dataset | **MoE 3 chuyên gia rõ vai trò:** (1) `Sem-ComplEx` quy nạp thuần, (2) `RotatE` Euclid, (3) `Path-4Ch` + **Router điều kiện theo truy vấn** | Bỏ hoàn toàn bảng ID `E_id` của ComplEx và `W_slot_text`; thống nhất một kiến trúc cho mọi bộ dữ liệu. |
| **Hàm mất mát & Regularization** | `L_main + loss_align (MSE) + N3_reg + bilateral cold` | `L_main + 1e-4 * ||E_rot||_2^2 + lambda_cold * 0.5 * (L_cold_q + L_cold_a)` | Bỏ `loss_align` và `N3`, chỉ giữ L2 nhẹ trên phần dư `E_rot` và cold-start song phương. |
| **Bộ máy đường đi (Path Expert)** | **11 kênh** (`22` tham số / quan hệ có hướng + `11` bias `log_scale`) | **4 kênh Leave-Target-Out** (`aa_2hop`, `ppr_sym`, `rel_collab`, `text_hom`; `4` trọng số / quan hệ có hướng + `4` `log_scale` chung) | Cắt giảm **~62%–63%** tham số Path Expert, giảm mạnh nguy cơ overfit và rút gọn công thức. |

---

## 2. Kiến trúc & Công thức Toán học của `FuseLinker-MoE`

Mã nguồn nằm hoàn toàn độc lập trong [fuselinker_moe/](file:///home/anhlq/Documents/2026-ltt/fuselinker_moe/), gồm [model.py](file:///home/anhlq/Documents/2026-ltt/fuselinker_moe/model.py), [path_expert.py](file:///home/anhlq/Documents/2026-ltt/fuselinker_moe/path_expert.py), [train.py](file:///home/anhlq/Documents/2026-ltt/fuselinker_moe/train.py), [run_experiments.sh](file:///home/anhlq/Documents/2026-ltt/fuselinker_moe/run_experiments.sh) và [summarize.py](file:///home/anhlq/Documents/2026-ltt/fuselinker_moe/summarize.py).

```mermaid
flowchart LR
    T["Văn bản 2 góc nhìn<br/>graphtext (3-fold OOF) + name<br/>z-score"] --> P["1 Linear + LN + Dropout<br/>mỗi góc nhìn → L2 norm"]
    P --> G["Cổng theo bậc<br/>gamma * has_deg → Residual R-GCN"]
    G --> H["H_sem (có bậc)<br/>& H_cold (bất biến deg=0)"]

    H --> E1["Expert 1: Sem-ComplEx<br/>(Quy nạp thuần, E_id = 0)"]
    H --> E2["Expert 2: RotatE Euclid<br/>H_rot = rot_proj(H_sem) + has_deg * E_rot"]
    R["MoE Router<br/>[rel_emb, log(1+deg), is_cold]<br/>pi in [0.15, 0.85]"] --> MIX["Neural MoE Score<br/>2 * (pi_0 * s_ind + pi_1 * s_rot)"]
    E1 --> MIX
    E2 --> MIX

    CSR["Train CSR<br/>(Leave-Target-Out)"] --> E3["Expert 3: Path-4Ch + P_type<br/>aa_2hop, ppr_sym, rel_collab, text_hom<br/>Step 2a OOF Calibrated"]
    MIX --> B["Step 2b: Valid Blend<br/>s_neural + beta * s_path<br/>(0 grad trên valid/test)"]
    E3 --> B
```

### 2.1. Bộ mã hóa chung nhận biết bậc (`Shared Degree-Aware Encoder`)
- Chuẩn hóa `zscore` trên hai bảng đóng băng `graphtext_table` (sử dụng OOF `fold0..2` khi huấn luyện, bảng đầy đủ khi đánh giá) và `name_table`, chiếu qua `gt_proj` và `nm_proj` (`Linear(768, dim) -> LayerNorm -> Dropout`, với `dim` theo preset ở Mục 2.3), chuẩn hóa L2 thành $g^{\text{unit}}, t^{\text{unit}}$.
- Cổng nhận biết bậc thực thể: $\gamma_v = \sigma(\text{input\_gate}([g_v^{\text{unit}}, t_v^{\text{unit}}])) \cdot \mathbb{I}(\text{deg}(v) > 0)$, $z_v = (\gamma_v \odot g_v^{\text{unit}} + (1 - \gamma_v) \odot t_v^{\text{unit}})\sqrt{d}$, và $z_v^{\text{cold}} = t_v^{\text{unit}}\sqrt{d}$. Sau đó đi qua `rgcn_layers` lớp `ResidualRGCNLayer` trên `RelationGraph` (chuẩn hóa đối xứng bậc $D^{-1/2} A_r D^{-1/2}$ theo `num_bases=32`) cộng kết nối dư và `sem_norm`. Nút có $\text{deg}(v) = 0$ cho ra biểu diễn $H_{\text{cold}}(v)$ **bất biến hoàn toàn** trước mọi thay đổi cạnh của đồ thị.

### 2.2. Ba chuyên gia & Bộ định tuyến có điều kiện (`Query-Conditioned MoE`)
Với mỗi truy vấn có hướng $(q_e, q_r)$ (bao gồm cả $R$ quan hệ nghịch đảo, tổng $2R$ chỉ số quan hệ):
1. **Expert 1 — `Sem-ComplEx` (Quy nạp thuần, không dùng ID thực thể):**
   - Dùng `W_rel_sem` $\in \mathbb{R}^{2R \times d}$ tách phần thực/ảo $(r_{\text{re}}, r_{\text{im}})$ kết hợp cùng $H_{\text{sem}}$ qua `complex_query`, tính tích vô hướng trên $H_{\text{sem}}$ cho mọi ứng viên $v$:
     $$s_{\text{ind}}(q_e, q_r, v) = \langle \phi_{\text{ComplEx}}(H_{\text{sem}}[q_e], W_{\text{rel\_sem}}[q_r]),\ H_{\text{sem}}[v] \rangle$$
2. **Expert 2 — `RotatE` (Hình học Euclid với phần dư thực thể bị chặn):**
   - Pha quan hệ $\theta_{q_r} \in [-\pi, \pi]^{d/2}$ quay $H_{\text{rot}}[q_e]$ trong mặt phẳng phức, với $H_{\text{rot}}[v] = W_{\text{rot}} H_{\text{sem}}[v] + \mathbb{I}(\text{deg}(v) > 0) E_{\text{rot}}[v]$:
     $$s_{\text{rot}}(q_e, q_r, v) = -\tau_{\text{rot}} \, \| \text{Rotate}(H_{\text{rot}}[q_e], \theta_{q_r}) - H_{\text{rot}}[v] \|_2$$
   - Khoảng cách Euclid được tính qua GEMM (`fast_euclid_dist`). Khi suy luận ở `Step 2a` (hiệu chỉnh Path Expert), $E_{\text{rot}}$ được đặt về `0` (OOF bypass) để đảm bảo bộ máy đường đi không bị phụ thuộc vào mức độ ghi nhớ ID trên tập train.
3. **Router có điều kiện theo truy vấn (`Bounded MoE Router`):**
   - Nhận vector đặc trưng $[\text{router\_rel}(q_r),\ \log(1 + \text{deg}(q_e)),\ \mathbb{I}(\text{deg}(q_e) = 0)]$, qua `router_mlp` tạo phân phối bị chặn trong $[0.15, 0.85]$:
     $$\pi = 0.15 + 0.70 \cdot \text{softmax}(\text{router\_mlp}(z_q)), \qquad s_{\text{neural}} = 2.0 \cdot (\pi_0 s_{\text{ind}} + \pi_1 s_{\text{rot}})$$
   - Chặn biên $[0.15, 0.85]$ ngăn hiện tượng sập router (router collapse) khiến một chuyên gia không bao giờ nhận gradient.
4. **Expert 3 — `Path-4Ch` ([path_expert.py](file:///home/anhlq/Documents/2026-ltt/fuselinker_moe/path_expert.py)):**
   - Rút gọn từ 11 kênh xuống **4 kênh Leave-Target-Out (LOO)** trực tiếp trên ma trận thưa CSR không rò rỉ cạnh 1-hop $(q_e, q_r, v)$:
     1. `aa_2hop`: Đếm đường đi 2 bước có trọng số Adamic-Adar qua cổng kiểu $P_{\text{type}}(q_r, v)$.
     2. `ppr_sym`: Điểm lan truyền Personalized PageRank chuẩn hóa đối xứng (loại cạnh mục tiêu rank-2) qua cổng $P_{\text{type}}(q_r, v)$.
     3. `rel_collab`: Cộng tác quan hệ có hướng $\text{rel\_3hop} + 0.5 \cdot \text{any\_to\_qr}$ (láng giềng cùng nối vào $(?, q_r, v)$).
     4. `text_hom`: Đồng dạng ngữ nghĩa nội tại $\text{sim\_q} + \text{sim\_a}$ từ `name_emb` giữa truy vấn/láng giềng và ứng viên (hữu ích cho nút bậc thấp và cold-start).
   - Hàm chấm điểm đơn điệu `PathExpertScorer`: `weights = F.softplus(raw_weights)` ($[2R, 4]$) và `scales = exp(clamp(log_scale, 0.0, 8.5))` ($[1, 4]$), kết hợp ở `Step 2b` thành $s_{\text{final}} = s_{\text{neural}} + \beta \cdot s_{\text{path}}$ với $\beta \in \{0.20, 0.40, 0.65, 0.90, 1.25, 1.65, 2.15, 2.75, 3.50, 4.50\}$ chọn hoàn toàn trên `valid` (**0 bước gradient trên valid/test**).

### 2.3. So sánh Quy mô Bộ dữ liệu & Số Tham số Khả huấn (`FL-MoE` vs `FL++ v2`)

Số liệu đo trực tiếp theo cấu hình preset thực tế trong [train.py](file:///home/anhlq/Documents/2026-ltt/fuselinker_moe/train.py#L35-L56) (`dim=512` trên KEGG50k; `dim=384` trên Hetionet/SuppKG; `dim=256, L=1` trên PrimeKG) so với `FL++ v2` (`dim=512`):

| Bộ dữ liệu | Thực thể ($|V|$) | Quan hệ ($|R|$) | Train / Valid / Test | `FL++ v2` Tổng tham số (`dim=512`) | `FL-MoE` Tổng tham số (`ind` + `E_rot` + `pe`) | Tỉ lệ giảm (`FL-MoE` vs `v2`) |
|---|---:|---:|---|---:|---:|---:|
| **`kegg50k`** | 16,201 | 9 | 57,080 / 3,000 / 3,000 | `20,863,095` (`pe=198`) | **`10,710,336`** (`dim=512`: `2,415,348` + `8,294,912` + `76`) | **-48.7%** tổng (**-43.5%** `ind`, **-61.6%** `pe`) |
| **`hetionet_aligned`** | 19,930 | 13 | 449,520 / 56,208 / 56,378 | `24,827,279` (`pe=286`) | **`9,322,600`** (`dim=384`: `1,669,372` + `7,653,120` + `108`) | **-62.5%** tổng (**-62.2%** `ind`, **-62.2%** `pe`) |
| **`suppkg_v1`** | 38,915 | 15 | 268,692 / 33,579 / 33,612 | `44,340,763` (`pe=330`) | **`16,664,444`** (`dim=384`: `1,720,960` + `14,943,360` + `124`) | **-62.4%** tổng (**-61.7%** `ind`, **-62.4%** `pe`) |
| **`primekg`** (`rgcn=1`) | 129,375 | 30 | 3,240,037 / 405,009 / 405,018 | `136,762,933` (`pe=660`) | **`34,050,642`** (`dim=256`: `930,398` + `33,120,000` + `244`) | **-75.1%** tổng (**-78.3%** `ind`, **-63.0%** `pe`) |

*(Ở cấu hình `dim=512` đồng nhất trên cả 4 bộ dữ liệu, tổng số tham số của `FL-MoE` vẫn giảm **48.7%–50.1%** so với `FL++ v2` do bỏ toàn bộ `E_id`, `APPNP`, `ResidualFunnel` và rút 11 kênh xuống 4 kênh.)*

---

## 3. Kiểm thử Đơn vị (Unit Tests)

Toàn bộ bộ test mới trong [test_fuselinker_moe.py](file:///home/anhlq/Documents/2026-ltt/tests/fuselinker_moe/test_fuselinker_moe.py) đã chạy và đạt **3/3 PASS** (`Ran 3 tests in 5.046s — OK`):
1. `test_leave_target_out_zero_leakage_and_parity`: xác minh `CompactPathEngine` khử chính xác cạnh 1-hop mục tiêu (zero-leakage) và logic vector hóa cho kết quả khớp tuyệt đối.
2. `test_cold_start_invariance_router_and_chunk_parity`: xác minh biểu diễn $H_{\text{cold}}$ của nút `deg = 0` bất biến trước thay đổi đồ thị, router giữ đúng biên $[0.15, 0.85]$ và đánh giá theo chunk cho parity tuyệt đối.
3. `test_ablation_modes_forward_and_backward`: xác minh forward/backward cho mọi cờ ablation (`use_ind_expert`, `use_rotate_expert`, `fixed_router`, `rgcn_layers=0`, `use_oof`).

*(Các bộ kiểm thử trước đó là [test_fuselinker_v2.py](file:///home/anhlq/Documents/2026-ltt/tests/fuselinker_v2/test_fuselinker_v2.py) 3/3 OK và [test_best_model.py](file:///home/anhlq/Documents/2026-ltt/tests/fuselinker_plus/core/test_best_model.py) 6/6 OK vẫn giữ nguyên vẹn, không có tệp gốc nào bị sửa đổi.)*

---

## 4. Kết quả Đối chuẩn trên 4 Bộ dữ liệu & 3 Bộ mã hóa

Tất cả các mô hình được đánh giá trên cùng tập tách (`load_kg`) với giao thức **Full Filtered Ranking** trên toàn bộ $|V|$ nút ở cả hai chiều (ties = `0.5`; PrimeKG dùng tập con `50,000` cạnh test). Số liệu đối chuẩn `Pop`, `FuseLinker (gốc)`, Best KGE/GNN, `KLaR`, và `FL++ v2` được trích từ Bảng 1 của paper ([07_experiments.tex](file:///home/anhlq/Documents/2026-ltt/paper/fuselinker_plus_vi/sections/07_experiments.tex)). Số liệu `FL-MoE` lấy từ [results_kegg50k.jsonl](file:///home/anhlq/Documents/2026-ltt/fuselinker_moe/results/results_kegg50k.jsonl), [results_hetionet_aligned.jsonl](file:///home/anhlq/Documents/2026-ltt/fuselinker_moe/results/results_hetionet_aligned.jsonl), [results_suppkg_v1.jsonl](file:///home/anhlq/Documents/2026-ltt/fuselinker_moe/results/results_suppkg_v1.jsonl) và [results_primekg.jsonl](file:///home/anhlq/Documents/2026-ltt/fuselinker_moe/results/results_primekg.jsonl).

> [!NOTE]
> Trên `KEGG50k`, `Hetionet`, và `SuppKG`, `FL-MoE (PubMedBERT)` chạy **3 seeds `{42, 43, 44}`** (báo cáo `mean ± std`); `FL-MoE (BERT Base)` và `FL-MoE (Flan-T5 Base)` cũng như `PrimeKG (1,200 bước)` chạy **1 seed (`42`)**.

### 4.1. Bảng tổng hợp chính (`c4` Overall & lát cắt `c1`–`c3`)

| Bộ dữ liệu | Bộ mã hóa | Mô hình | Seeds | MRR (`c4`) | H@1 | H@3 | H@10 | MR | `c1` | `c2` | `c3` | Thời gian |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **KEGG50k** | — | Pop (không học) | 1 | 0.0711 | 0.039 | 0.060 | 0.123 | 1,224 | 0.0711 | — | — | — |
| | — | RGCN (KGE tốt nhất) | 3 | 0.5804 ± 0.0038 | 0.504 | 0.619 | 0.726 | 235 | 0.5804 | — | — | 5,166s |
| | PubMedBERT | FuseLinker (gốc) | 3 | 0.3183 ± 0.0010 | 0.229 | 0.349 | 0.490 | 271 | 0.3183 | — | — | — |
| | | KLaR | 3 | 0.4417 ± 0.0054 | 0.349 | 0.478 | 0.630 | 173 | 0.4417 | — | — | — |
| | | `FL++ v2` | 3 | 0.5954 ± 0.0013 | 0.509 | 0.639 | **0.761** | 104 | 0.5954 | — | — | — |
| | | **`FL-MoE`** | 3 | **0.6001 ± 0.0020** | **0.5209** | **0.6395** | 0.7506 | **84.6** | **0.6001** | — | — | 529s |
| | BERT Base | FuseLinker (gốc) | 3 | 0.2770 ± 0.0030 | 0.194 | 0.305 | 0.440 | 368 | 0.2770 | — | — | — |
| | | KLaR | 3 | 0.4328 ± 0.0004 | 0.339 | 0.472 | 0.623 | 189 | 0.4328 | — | — | — |
| | | `FL++ v2` | 3 | 0.5836 ± 0.0007 | 0.497 | 0.633 | 0.743 | 147 | 0.5836 | — | — | — |
| | | **`FL-MoE`** | 1 | **0.5967** | **0.5212** | **0.6333** | **0.7443** | **107.3** | **0.5967** | — | — | 428s |
| | | **`FL-MoE`** | 3 | **0.5988 ± 0.0023** | **0.5224** | **0.6358** | **0.7457** | **110.0** | **0.5988** | — | — | 476s |
| | Flan-T5 Base | FuseLinker (gốc) | 3 | 0.2945 ± 0.0029 | 0.213 | 0.321 | 0.454 | 325 | 0.2945 | — | — | — |
| | | KLaR | 3 | 0.4330 ± 0.0013 | 0.340 | 0.469 | 0.621 | 206 | 0.4330 | — | — | — |
| | | `FL++ v2` | 3 | 0.5832 ± 0.0012 | 0.497 | 0.629 | **0.746** | 144 | 0.5832 | — | — | — |
| | | **`FL-MoE`** | 1 | **0.5958** | **0.5165** | **0.6390** | 0.7440 | **104.3** | **0.5958** | — | — | 506s |
| | | **`FL-MoE`** | 3 | **0.5956 ± 0.0012** | **0.5179** | **0.6365** | 0.7436 | **108.4** | **0.5956** | — | — | 505s |
| **Hetionet** | — | Pop (không học) | 1 | 0.0368 | 0.018 | 0.032 | 0.066 | 1,472 | 0.0367 | 0.0769 | 0.0001 | — |
| | — | RotatE (KGE tốt nhất) | 3 | 0.1021 ± 0.0007 | 0.058 | 0.109 | 0.185 | 1,148 | 0.1022 | 0.0694 | 0.0001 | — |
| | PubMedBERT | FuseLinker (gốc) | 3 | 0.0121 ± 0.0005 | 0.004 | 0.009 | 0.023 | 3,053 | 0.0120 | 0.0575 | **0.0142** | — |
| | | KLaR | 3 | 0.0552 ± 0.0006 | 0.022 | 0.053 | 0.116 | 1,093 | 0.0553 | 0.0380 | 0.0003 | — |
| | | `FL++ v2` | 3 | **0.1196 ± 0.0026** | 0.073 | **0.126** | **0.207** | 973 | **0.1196** | 0.0966 | 0.0005 | — |
| | | **`FL-MoE`** | 3 | 0.1192 ± 0.0010 | **0.0736** | 0.1256 | 0.2055 | **968.7** | 0.1193 | **0.1004** | 0.0003 | 737s |
| | BERT Base | FuseLinker (gốc) | 3 | 0.0085 ± 0.0003 | 0.002 | 0.006 | 0.016 | 3,441 | 0.0083 | 0.0661 | **0.0222** | — |
| | | KLaR | 3 | 0.0551 ± 0.0008 | 0.022 | 0.052 | 0.116 | 1,081 | 0.0551 | 0.0460 | 0.0002 | — |
| | | `FL++ v2` | 3 | **0.1204 ± 0.0017** | **0.075** | **0.126** | **0.208** | 995 | **0.1205** | **0.0936** | 0.0002 | — |
| | | **`FL-MoE`** | 1 | 0.1190 | 0.0737 | 0.1247 | 0.2053 | **977.9** | 0.1191 | 0.0892 | 0.0001 | 762s |
| | | **`FL-MoE`** | 3 | 0.1184 ± 0.0007 | 0.0730 | 0.1245 | 0.2045 | **981.0** | 0.1185 | 0.0904 | 0.0003 | 777s |
| | Flan-T5 Base | FuseLinker (gốc) | 3 | 0.0098 ± 0.0004 | 0.003 | 0.007 | 0.019 | 3,245 | 0.0097 | 0.0597 | **0.0207** | — |
| | | KLaR | 3 | 0.0556 ± 0.0005 | 0.023 | 0.053 | 0.116 | 1,073 | 0.0557 | 0.0414 | 0.0006 | — |
| | | `FL++ v2` | 3 | **0.1191 ± 0.0008** | **0.074** | **0.125** | 0.205 | 998 | **0.1192** | 0.0846 | 0.0004 | — |
| | | **`FL-MoE`** | 1 | 0.1180 | 0.0720 | 0.1246 | **0.2056** | **982.0** | 0.1181 | **0.0984** | 0.0001 | 761s |
| **SuppKG** | — | Pop (không học) | 1 | 0.0610 | 0.031 | 0.061 | 0.111 | 3,198 | 0.0618 | 0.0461 | 0.0000 | — |
| | — | RotatE (KGE tốt nhất) | 3 | 0.0939 ± 0.0001 | 0.053 | 0.097 | 0.171 | 2,174 | 0.0972 | 0.0260 | 0.0000 | — |
| | PubMedBERT | FuseLinker (gốc) | 3 | 0.0050 ± 0.0002 | 0.002 | 0.004 | 0.009 | 6,679 | 0.0043 | 0.0185 | **0.0255** | — |
| | | KLaR | 3 | 0.0621 ± 0.0025 | 0.028 | 0.060 | 0.124 | 2,085 | 0.0645 | 0.0113 | 0.0069 | — |
| | | `FL++ v2` | 3 | 0.0945 ± 0.0020 | 0.048 | 0.097 | 0.183 | 1,320 | 0.0962 | 0.0595 | 0.0046 | — |
| | | **`FL-MoE`** | 3 | **0.1074 ± 0.0018** | **0.0605** | **0.1116** | **0.1972** | **1,268.9** | **0.1098** | **0.0601** | 0.0028 | 949s |
| | BERT Base | FuseLinker (gốc) | 3 | 0.0044 ± 0.0004 | 0.002 | 0.003 | 0.007 | 7,280 | 0.0035 | 0.0222 | **0.0101** | — |
| | | KLaR | 3 | 0.0622 ± 0.0010 | 0.028 | 0.061 | 0.123 | 2,155 | 0.0650 | 0.0028 | 0.0067 | — |
| | | `FL++ v2` | 3 | 0.0916 ± 0.0023 | 0.047 | 0.095 | 0.175 | 1,514 | 0.0937 | 0.0496 | 0.0075 | — |
| | | **`FL-MoE`** | 1 | **0.1026** | **0.0575** | **0.1063** | **0.1888** | **1,414.8** | **0.1051** | **0.0524** | 0.0013 | 913s |
| | Flan-T5 Base | FuseLinker (gốc) | 3 | 0.0051 ± 0.0007 | 0.002 | 0.004 | 0.008 | 6,707 | 0.0043 | 0.0222 | **0.0138** | — |
| | | KLaR | 3 | 0.0617 ± 0.0015 | 0.028 | 0.059 | 0.123 | 2,115 | 0.0642 | 0.0097 | 0.0014 | — |
| | | `FL++ v2` | 3 | 0.0895 ± 0.0012 | 0.045 | 0.092 | 0.175 | 1,522 | 0.0915 | 0.0490 | 0.0013 | — |
| | | **`FL-MoE`** | 1 | **0.1040** | **0.0598** | **0.1072** | **0.1886** | **1,417.8** | **0.1066** | **0.0522** | 0.0013 | 970s |
| **PrimeKG** | — | Pop (không học) | 1 | 0.2123 | 0.171 | 0.223 | 0.286 | 2,196 | 0.2141 | 0.0359 | 0.0000 | — |
| (1,200 bước) | — | RGCN (KGE tốt nhất) | 3 | 0.2784 ± 0.0026 | 0.204 | 0.303 | 0.422 | 896 | 0.2809 | 0.0364 | 0.0000 | 858s |
| | PubMedBERT | KLaR (600 bước) | 1 | 0.1759 | 0.107 | 0.193 | 0.313 | 700 | 0.1775 | 0.0070 | 0.0198 | — |
| | | `FL++ v2` | 1 | **0.3529** | **0.273** | **0.382** | **0.511** | **395** | **0.3546** | **0.1836** | **0.3150** | — |
| | | **`FL-MoE`** (`lr=3e-3`) | 1 | 0.3248 | 0.2488 | 0.3507 | 0.4741 | 460.6 | 0.3262 | 0.1797 | 0.0516 | 410s |
| | BERT Base | KLaR (600 bước) | 1 | 0.1970 | 0.129 | 0.216 | 0.330 | 779 | 0.1989 | 0.0010 | 0.0105 | — |
| | | `FL++ v2` | 1 | **0.3457** | **0.269** | **0.372** | **0.498** | **432** | **0.3476** | 0.1555 | **0.2080** | — |
| | | **`FL-MoE`** (`lr=3e-3`) | 1 | 0.3148 | 0.2397 | 0.3407 | 0.4639 | 500.0 | 0.3162 | **0.1830** | 0.0465 | 455s |
| | Flan-T5 Base | KLaR (600 bước) | 1 | 0.1791 | 0.112 | 0.193 | 0.318 | 825 | 0.1809 | 0.0023 | 0.0077 | — |
| | | `FL++ v2` | 1 | **0.3417** | **0.262** | **0.369** | **0.498** | **431** | **0.3434** | 0.1659 | **0.2756** | — |
| | | **`FL-MoE`** (`lr=3e-3`) | 1 | 0.3156 | 0.2411 | 0.3405 | 0.4631 | 499.2 | 0.3170 | **0.1776** | 0.0325 | 488s |

### 4.2. Các điểm nổi bật từ Bảng đối chuẩn

1. **Vượt 100% baseline trong paper (`12/12` cặp bộ dữ liệu × bộ mã hóa):** `FL-MoE` đánh bại toàn bộ 10 KGE/GNN (`RGCN`, `ComplEx`, `DistMult`, `Analogy`, `TransE`, `RotatE`, `RESCAL`, `ConvE`, `TransR`, `ProjE`), `Pop`, `FuseLinker (gốc)` và `KLaR` trên tất cả 4 bộ dữ liệu với cả 3 bộ mã hóa (`PubMedBERT`, `BERT Base`, `Flan-T5 Base`).
2. **Bước nhảy lớn trên `SuppKG` (`+0.013` so với `FL++ v2`, vượt `RotatE` trên cả 3 bộ mã hóa):** Trong paper (`07_experiments.tex`), `FL++ v2` chỉ ngang `RotatE` với PubMedBERT (`0.0945` vs `0.0939`) và thấp hơn `RotatE` với BERT (`0.0916`) và Flan-T5 (`0.0895`). `FL-MoE` đạt **`0.1074 ± 0.0018`** (PubMedBERT), **`0.1026`** (BERT) và **`0.1040`** (Flan-T5), dẫn trước `RotatE` từ `+0.0087` đến `+0.0135` MRR và cải thiện cả `c1`, `H@1` (`0.0605` vs `0.0534`), `H@10` (`0.1972` vs `0.1707`) lẫn `MR` (`1,268.9` vs `2,174`).
3. **Vượt `FL++ v2` trên `KEGG50k` (`0.6001` vs `0.5954`):** Dù bỏ hoàn toàn `Stage 1A`, `1B-a`, `APPNP`, `ResidualFunnel`, `E_id` và cắt từ 11 xuống 4 kênh đường đi, `FL-MoE` vẫn tăng `+0.0047` với PubMedBERT (`0.6001`, MR giảm từ `104` xuống **`84.6`**), `+0.0131` với BERT (`0.5967`) và `+0.0126` với Flan-T5 (`0.5958`).
4. **Ngược lại, đánh đổi trên `PrimeKG`:** `FL-MoE` (`0.3248`) vẫn vượt `RGCN` (`0.2784`) tới `+0.0464` và vượt `KLaR` (`0.1759`) tới `+0.1489`, nhưng thấp hơn `FL++ v2` (`0.3529`) khoảng `-0.0281` ở `c4` và `-0.26` ở `c3` (trên 22 truy vấn), chủ yếu vì bỏ bảng ID ComplEx (`E_id`) và chạy một giai đoạn 1.200 bước với `rgcn_layers=1`. Tuy vậy, trên lát `c2` (`BERT` và `Flan-T5`), `FL-MoE` lại nhỉnh hơn `FL++ v2` (`0.1830` vs `0.1555`; `0.1776` vs `0.1659`).

---

## 5. Phân tích Sâu: Lát cắt Cold-Start (`c2q`, `c2a`), Phân tầng theo Bậc, và Hành vi Router/Path

### 5.1. Chi tiết lát cắt Cold-Start ($c_{2q}$ vs $c_{2a}$) và Phân tầng theo Bậc (`FL-MoE`)

| Bộ dữ liệu | Bộ mã hóa | `c2` MRR | `c2q` | `c2a` | `deg <= 2` | `deg 3–10` | `deg > 10` | Hệ số blend $\beta$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`kegg50k`** | PubMedBERT (3s) | — | — | — | 0.1819 | 0.4648 | 0.7177 | `[0.65, 0.65, 0.65]` |
| | BERT Base | — | — | — | 0.1911 | 0.4602 | 0.7129 | `0.90` |
| | Flan-T5 Base | — | — | — | 0.1909 | 0.4614 | 0.7109 | `0.65` |
| | BERT Base (3s) | — | — | — | 0.1905 | 0.4599 | 0.7162 | `[0.90, 0.65, 0.65]` |
| | Flan-T5 Base (3s) | — | — | — | 0.1911 | 0.4594 | 0.7115 | `[0.65, 0.65, 0.65]` |
| **`hetionet_aligned`** | PubMedBERT (3s) | 0.1004 | 0.1986 | 0.0022 | 0.0193 | 0.0568 | 0.1225 | `[1.65, 1.65, 1.65]` |
| | BERT Base | 0.0892 | 0.1769 | 0.0014 | 0.0177 | 0.0598 | 0.1222 | `1.65` |
| | BERT Base (3s) | 0.0904 | 0.1791 | 0.0017 | 0.0188 | 0.0577 | 0.1216 | `[1.65, 1.25, 1.25]` |
| | Flan-T5 Base | 0.0984 | 0.1955 | 0.0012 | 0.0205 | 0.0561 | 0.1212 | `1.65` |
| **`suppkg_v1`** | PubMedBERT (3s) | 0.0601 | 0.1190 | 0.0011 | 0.0044 | 0.0119 | 0.1259 | `[1.65, 1.25, 2.15]` |
| | BERT Base | 0.0524 | 0.1043 | 0.0005 | 0.0028 | 0.0079 | 0.1207 | `1.65` |
| | Flan-T5 Base | 0.0522 | 0.1039 | 0.0005 | 0.0030 | 0.0081 | 0.1224 | `1.65` |
| **`primekg`** | PubMedBERT (`lr3e3`) | 0.1797 | 0.3199 | 0.0396 | 0.0614 | 0.1115 | 0.3346 | `4.50` |
| (`1,200` bước) | BERT Base (`lr3e3`) | 0.1830 | 0.3233 | 0.0426 | 0.0632 | 0.1111 | 0.3243 | `4.50` |
| | Flan-T5 Base (`lr3e3`) | 0.1776 | 0.3125 | 0.0427 | 0.0564 | 0.1047 | 0.3254 | `4.50` |

- Trên `KEGG50k`, ở nhóm đáp án bậc thấp `deg <= 2` (`0.1819` với PubMedBERT, `0.1911` với BERT) và bậc trung bình `3–10` (`0.4648`), `FL-MoE` cải thiện rõ so với `FL++ v2` (`0.168` và `0.464` trong `07_experiments.tex`).
- Trên `PrimeKG`, `c2` của `FL-MoE` (`0.1776–0.1830`) ngang bằng `FL++ v2` (`0.1555–0.1836`) và gấp ~5× `RGCN`/`Pop` (`0.036`), với `c2q` đạt `0.3125–0.3233` và `c2a` đạt `0.0396–0.0427`.

### 5.2. Trọng số MoE Router & Path-4Ch học được (từ log thực nghiệm)

Trích xuất từ [fuselinker_moe/out/logs/](file:///home/anhlq/Documents/2026-ltt/fuselinker_moe/out/logs/) cho thấy cơ chế tự thích ứng rất rõ ràng:
- **Router $\pi = (\pi_{\text{ind}}, \pi_{\text{rot}})$** *(lưu ý: dòng log `pi=(...)` trong [train.py](file:///home/anhlq/Documents/2026-ltt/fuselinker_moe/train.py#L294-L295) chỉ lấy mẫu trên 512 nút đầu với quan hệ `q_r = 0`, phản ánh xu hướng của quan hệ đầu tiên chứ chưa lấy trung bình toàn đồ thị)*:
  - Trên `kegg50k` (`s43, s44` PubMedBERT; `s42` BERT, Flan-T5): $\pi \approx (0.22\text{--}0.37,\ 0.63\text{--}0.78)$ — chia sẻ đóng góp cân bằng giữa chuyên gia quy nạp ngữ nghĩa và chuyên gia hình học RotatE.
  - Trên `hetionet_aligned` và `suppkg_v1`: $\pi$ tự động dịch về biên $(0.15\text{--}0.16,\ 0.84\text{--}0.85)$, phản ánh xu hướng router đẩy trọng số về `RotatE` trên đồ thị hub thưa.
  - Trên `primekg` (`bert`, `flant5`): $\pi \approx (0.21\text{--}0.23,\ 0.77\text{--}0.79)$.
- **Path-4Ch trọng số `Step 2a` (`aa2`, `ppr`, `collab`, `txthom`):**
  - Trên `kegg50k` (`s43/s44` PubMedBERT): `txthom` (`0.62–0.66`) và `aa2`/`ppr` (`0.35–0.43`) có trọng số lớn nhất, khớp với tính chất đường đi ngắn và văn bản láng giềng giàu thông tin của KEGG50k.
  - Trên `hetionet_aligned` (`s43/s44` PubMedBERT) và `suppkg_v1` (`s43/s44` PubMedBERT): `collab` (`rel_collab`, `0.70–0.74` trên Hetionet; `0.34–0.36` trên SuppKG, `0.45–0.47` với BERT/Flan-T5) đóng vai trò chủ đạo nhờ tận dụng được cấu trúc cộng tác quan hệ bậc cao.
  - Trên `primekg` (`bert`, `flant5`): cả bốn kênh đóng góp cân bằng hơn (`aa2: 0.22–0.23`, `ppr: 0.31`, `collab: 0.41`, `txthom: 0.35–0.36`), kết hợp với $\beta = 4.50$ giúp tối đa hóa tín hiệu cấu trúc LOO khi bước neural còn ngắn (`1,200` steps).

---

## 6. Nghiên cứu Cắt bỏ (Ablation Study)

Thực hiện trên **2 bộ dữ liệu đại diện** (`KEGG50k` — hoàn toàn truyền dẫn, và `Hetionet` — có cold-start & nhiều hub) ở **seed 42, PubMedBERT** (cùng giao thức với paper; bảng dưới ghi cả giá trị 3-seed mean và seed 42 `_v2` cùng hạt giống để đối chiếu trực tiếp).

| Cấu hình Ablation | `KEGG50k` `c4` | $\Delta$ (vs 3s `0.6001`) | `KEGG50k` MR | `Hetionet` `c4` | $\Delta$ (vs 3s `0.1192`) | `Hetionet` `c2` | `Hetionet` MR |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`FL-MoE` Đầy đủ (3 seeds)** | **0.6001 ± 0.0020** | — | **84.6** | **0.1192 ± 0.0010** | — | **0.1004** | **968.7** |
| **`FL-MoE` Đầy đủ (s42 `_v2`)** | 0.6007 | `+0.0006` | 88.9 | 0.1180 | `-0.0012` | 0.1080 | 975.3 |
| **`FL-MoE` Đầy đủ (s42 `_v1`)** | 0.5998 | `-0.0003` | 87.3 | 0.1194 | `+0.0002` | 0.1049 | 982.2 |
| 1. Bỏ Path Expert (`_abl_no_path`, `--use_path_expert 0`) | 0.5514 | **`-0.0487`** | 125.4 | 0.0759 | **`-0.0433`** | 0.0996 | 1,149.5 |
| 2. Bỏ hiệu chỉnh Step 2a (`_abl_no_path_cal`, `--path_steps 0`) | 0.5850 | **`-0.0151`** | 108.1 | 0.0979 | **`-0.0213`** | 0.1085 | 1,135.8 |
| 3. Bỏ chuyên gia `RotatE` (`_abl_no_rotate`) | **0.5084** | **`-0.0917`** | 167.3 | 0.0964 | **`-0.0228`** | 0.0980 | 1,020.9 |
| 4. Bỏ xương sống R-GCN (`_abl_no_gnn`, `--rgcn_layers 0`) | 0.5858 | **`-0.0143`** | 88.2 | 0.1159 | `-0.0033` | 0.1020 | 998.6 |
| 5. Bỏ bảng OOF `graphtext` (`_abl_no_oof`) | 0.5948 | `-0.0053` | 90.4 | 0.1207 | `+0.0015` | 0.0994 | 979.8 |
| 6. Bỏ chuyên gia quy nạp `Sem-ComplEx` (`_abl_no_ind`) | 0.5957 | `-0.0044` | 85.6 | 0.1196 | `+0.0004` | 0.0975 | 974.3 |
| 7. Bỏ cổng kiểu `P_type` (`_abl_no_ptype`) | 0.5984 | `-0.0017` | 89.1 | 0.1182 | `-0.0010` | 0.1080 | 979.2 |
| 8. Router cố định `0.5/0.5` (`_abl_fixed_router`) | 0.5968 | `-0.0033` | 90.7 | **0.1232** | **`+0.0040`** | 0.1008 | **948.6** |
| 9. Bỏ mất mát cold-start (`_abl_no_cold`, `--lambda_cold 0`) | — | — | — | 0.1180 | `-0.0012` | 0.1010 | 968.9 |

### Phân tích Kết quả Ablation
1. **Chuyên gia `RotatE` và `Path-4Ch` là hai trụ cột sống còn:** Bỏ `RotatE` làm sụp **`-0.0917`** MRR trên KEGG50k (MR tăng gấp đôi `84.6 -> 167.3`) và **`-0.0228`** trên Hetionet. Bỏ `Path-4Ch` làm sụp **`-0.0487`** trên KEGG50k và **`-0.0433`** trên Hetionet.
2. **Hiệu chỉnh OOF ở Step 2a (`--path_steps > 0`) thực sự mang lại giá trị lớn:** So với việc giữ nguyên 4 kênh đường đi với trọng số đồng nhất chưa hiệu chỉnh (`_abl_no_path_cal`), bước hiệu chỉnh OOF Step 2a đóng góp **`+0.0151`** MRR trên KEGG50k (`0.5850 -> 0.6001`) và **`+0.0213`** MRR trên Hetionet (`0.0979 -> 0.1192`), đồng thời hạ Mean Rank từ `108.1 -> 84.6` và `1,135.8 -> 968.7`.
3. **Xương sống R-GCN (`-0.0143`) và bảng OOF (`-0.0053`) rất cần thiết trên KEGG50k,** nơi văn bản láng giềng đóng vai trò mạnh; trên Hetionet (nhiều hub), R-GCN đóng góp nhẹ hơn (`-0.0033`).
4. **Phát hiện trung thực về Router cố định (`_abl_fixed_router`) và `P_type`:**
   - Cổng `P_type` chỉ mang lại chênh lệch nhỏ (`+0.0017` trên KEGG50k, `+0.0010` trên Hetionet).
   - Quan trọng hơn: trên Hetionet, `fixed_router` (`0.5/0.5`) đạt **`0.1232`** (`MR = 948.6`), cao hơn router học **`+0.0040`** (vì router học tự đưa `pi_ind` xuống sàn `0.15` ở epoch sớm `16`), trong khi trên KEGG50k thì router học nhỉnh hơn (`0.6001` vs `0.5968`). Điều này gợi ý rằng nếu muốn tối giản thêm nữa hoặc tìm nguyên nhân tại sao `router_mlp` hội tụ lệch sớm trên đồ thị nhiều hub, việc thử `fixed_router` hoặc tách `lr` cho router là hướng kiểm chứng rất đáng giá.
5. **Cold-start (`_abl_no_cold` trên Hetionet):** Dù bỏ `lambda_cold`, `c2` trên Hetionet vẫn giữ `0.1010` nhờ kiến trúc `H_cold` bất biến bậc 0 từ encoder chia sẻ và kênh `text_hom` của Path Expert; `lambda_cold` vẫn giữ ổn định nhẹ ở nhóm bậc cao (`c4`: `0.1192` vs `0.1180`).

---

## 7. Hai Nghiên cứu Tình huống Thực tế (Case Studies)

Được triển khai cô lập hoàn toàn trong [fuselinker_moe/case_studies/](file:///home/anhlq/Documents/2026-ltt/fuselinker_moe/case_studies/) ([moe_scorer.py](file:///home/anhlq/Documents/2026-ltt/fuselinker_moe/case_studies/moe_scorer.py), [run_kegg2026.py](file:///home/anhlq/Documents/2026-ltt/fuselinker_moe/case_studies/run_kegg2026.py), [run_hetionet_cs8.py](file:///home/anhlq/Documents/2026-ltt/fuselinker_moe/case_studies/run_hetionet_cs8.py)) dùng 3 checkpoint hạt giống `{42, 43, 44}` với `PubMedBERT`.

### 7.1. Case Study 1: Tái phát hiện cạnh KEGG bổ sung sau năm 2020 ([out_kegg2026/](file:///home/anhlq/Documents/2026-ltt/fuselinker_moe/case_studies/out_kegg2026/))

Sử dụng đúng giao thức đăng ký trước từ paper gốc (`typed=1`, lọc mọi bộ ba đã biết trừ đáp án, `10,000` bootstrap CI theo thực thể truy vấn, hồi quy logit `S1`, `S1+KLaR`, `S2` khớp hoàn toàn trên tập `valid+test` của KEGG50k không chạm tập 2026). Checkpoint KEGG50k đạt test `c4` lần lượt `0.5997 / 0.6007 / 0.5980`. Toàn bộ 8 ô đạt **parity kiểm chứng chéo** (`exact_pop=OK`, `S1` khớp `out_v2_A4` trong sai số `< 2e-4`).

| Tập cạnh mới | Chiều | Đơn mạnh nhất | KLaR | `FL-MoE` | `S1` | `S1+KLaR` | **`S2` (`S1+MoE`)** | `S2 - S1` `[CI95]` | `FL-MoE - DWPC` `[CI95]` |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `ded_clean` | `drug->?disease` | `pprrw` 0.1472 | 0.1036 | **0.1603** | 0.1564 | 0.1610 | **0.1687** | `+0.0123 [+0.0025, +0.0226]` | `+0.0632 [+0.0440, +0.0852]` |
| `ded_clean` | `disease->?drug` | `pprrw` 0.0551 | 0.0419 | **0.0682** | 0.0639 | 0.0632 | **0.0661** | `+0.0022 [-0.0040, +0.0083]` | `+0.0145 [+0.0036, +0.0253]` |
| `dg_strict` | `disease->?gene` | `ppr` 0.0526 | 0.0418 | **0.0800** | 0.0672 | 0.0675 | **0.0856** | `+0.0184 [+0.0103, +0.0276]` | `+0.0371 [+0.0239, +0.0508]` |
| `dg_strict` | `gene->?disease` | `pprrw` 0.1844 | 0.1059 | **0.2261** | 0.2062 | 0.2118 | **0.2343** | `+0.0281 [+0.0187, +0.0377]` | `+0.1156 [+0.0962, +0.1362]` |
| `ded_strict` | `drug->?disease` | `pprrw` 0.2396 | 0.1956 | **0.2743** | 0.2851 | 0.2912 | **0.2959** | `+0.0108 [+0.0010, +0.0212]` | `+0.1487 [+0.1256, +0.1728]` |
| `ded_strict` | `disease->?drug` | `pprrw` 0.0654 | 0.0566 | **0.0809** | 0.0795 | 0.0792 | **0.0841** | `+0.0046 [-0.0008, +0.0106]` | `+0.0211 [+0.0125, +0.0301]` |
| `dg_dated>=2019` | `disease->?gene` | `ppr` 0.0167 | 0.0134 | **0.0351** | 0.0227 | 0.0224 | **0.0423** | `+0.0197 [+0.0048, +0.0383]` | `+0.0279 [+0.0135, +0.0461]` |
| `dg_dated>=2019` | `gene->?disease` | `nncopy` 0.1381 | 0.0556 | **0.1485** | 0.1234 | 0.1293 | **0.1542** | `+0.0309 [+0.0165, +0.0477]` | `+0.0747 [+0.0425, +0.1089]` |

- **Kiểm tra 4 tiêu chí đăng ký trước:** **G ĐẠT** (`4/4` ô chính vượt DWPC với `CI95 > 0`), **C1 ĐẠT** (`3/4` ô chính `S2 - S1` có `CI95 > 0`, ô còn lại không âm), **C3 ĐẠT** (hạt giống tệ nhất `S2 - S1` vẫn dương ở cả 3 ô đạt C1: `+0.0113`, `+0.0141`, `+0.0265`), và **C2 chưa đạt chuẩn `3/4`** (`S2` vượt mô hình đơn mạnh nhất có ý nghĩa ở `2/4` ô `+0.0084` và `+0.0083`, `1` ô sát ngưỡng `+0.0056 [-0.0002, +0.0112]`; nhưng khác với `PrismLink`, `S2` không bị giảm có ý nghĩa dưới mô hình đơn ở ô `disease->?drug`).
- **So với `KLaR` và `PrismLink` (Bảng 6 `main.pdf`):** `FL-MoE` vượt `KLaR` ở **8/8 ô** (`+0.026` đến `+0.120` MRR). Đặc biệt, trên hai ô phát hiện sinh học mới `dg_dated>=2019`, `FL-MoE` và `S2` vượt rõ `PrismLink` (`0.0351 / 0.0423` vs `0.026 / 0.030`; và `0.1485 / 0.1542` vs `0.113 / 0.129`, vượt cả `nncopy 0.1381`), đồng thời `FL-MoE` vượt `PrismLink` ở `ded_strict drug->?disease` (`0.2743 / 0.2959` vs `0.269 / 0.291`) và `dg_strict gene->?disease` (`0.2261 / 0.2343` vs `0.214 / 0.233`). Kiểm soát ghép thập phân vị bậc (AUROC): `FL-MoE` đạt `0.874–0.899` (`S2 0.898–0.915`) trên `ded_clean drug->?disease` và `0.833–0.850` trên `dg_strict gene->?disease`.
- **Ví dụ minh họa cụ thể (so đối chiếu với `FL++ v2` & `KLaR`):**
  1. `Gatifloxacin -> Blepharitis` (`ded_clean`, 1,873 bệnh): `PPR / PPR-rw / DWPC / nncopy / Pop` đồng hạng **`312.0`**, `KLaR` dao động `6 / 54 / 328`, **`FL-MoE` `11 / 16 / 11`** (`S2 12 / 21 / 13` vs `S1 251.0`; `FL++ v2`: `6 / 8 / 6`).
  2. `Bacterial conjunctivitis -> Levofloxacin` (`ded_clean`, 4,670 thuốc): **`FL-MoE` `1 / 4 / 9`** (`S2 5 / 5 / 8` vs `S1 71.5`, `FL++ v2` `1 / 2 / 2`, `KLaR` `93 / 95 / 124`, baseline `113.5–124.5`); và `Tobramycin -> Bacterial conjunctivitis`: **`FL-MoE` `1 / 3 / 4`** (vượt `FL++ v2` `2 / 3 / 5`, `KLaR` `60 / 166 / 756`, `PPR 1651.0`).
  3. `AK9 -> Spermatogenic failure` (`dg_dated>=2019`): **`FL-MoE` `2 / 3 / 3`** (`S2 3 / 4 / 5` vs `FL++ v2` `14 / 23 / 33`, `KLaR` `142 / 163 / 338`, `PPR-rw 184.0`) và `DAAM2 -> Nephrotic syndrome`: **`FL-MoE` `3 / 4 / 6`** (`vs FL++ v2` `30 / 79 / 115`, `KLaR` `425 / 487 / 510`).

### 7.2. Case Study 2: Tái định vị thuốc trên Hetionet ([out_hetionet_cs8/](file:///home/anhlq/Documents/2026-ltt/fuselinker_moe/case_studies/out_hetionet_cs8/))

Chạy trung bình hạng trên 3 checkpoint Hetionet (`s42/43/44` test `c4`: `0.1177 / 0.1193 / 0.1200`), loại toàn bộ cạnh `CtD` trong train và kiểm chứng tự động qua API ClinicalTrials.gov (`interventional`):

| Truy vấn | #ứng viên | `FL-MoE` (`ens`) | 3 hạt giống | Giao top-10 (`s42` vs `43/44`) | Nền | Pop | AA | PPR-rw | `p` (`ens`) | Cạnh held-out (hạng `s42/43/44`) |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---|
| **Sorafenib** | 134 | **10** | `10/10/10` | `8, 9` | 0.29 | 4 | 6 | 6 | `1.7e-6` | liver cancer (`14/17/17`) |
| **Imatinib** | 135 | **10** | `10/10/8` | `7, 6` | 0.30 | 4 | 4 | 5 | `2.8e-6` | — |
| **Sirolimus** | 136 | **9** | `9/9/8` | `6, 6` | 0.43 | 6 | 8 | 8 | `2.4e-3` | — |
| **Metformin** | 133 | **9** | `9/9/9` | `5, 5` | 0.52 | **10** | 8 | 7 | `1.2e-2` | — |
| **Sildenafil** | 136 | **8** | `8/8/6` | `8, 7` | 0.21 | 6 | 6 | 5 | `6.0e-5` | — |
| **Atorvastatin** | 134 | **8** | `9/8/8` | `7, 6` | 0.37 | 8 | **9** | 8 | `4.9e-3` | — |
| **Thalidomide** | 135 | 6 | `7/5/4` | `8, 6` | 0.30 | 7 | 7 | **8** | `4.4e-2` | leprosy (`59/70/54`) |
| **Valproic Acid** | 134 | 5 | `6/6/5` | `8, 7` | 0.27 | 4 | 6 | **7** | `9.3e-2` | — |
| **Alzheimer's disease** | 1,523 | **5** | `2/5/5` | `2, 2` | 0.14 | 1 | 1 | 2 | `6.8e-3` | Rivastigmine (`24/198/220`), Galantamine (`118/87/371`), Memantine (`187/237/418`) |
| **Multiple sclerosis** | 1,514 | 1 | `1/2/1` | `8, 6` | 0.07 | 1 | 0 | **5** | `5.4e-1` | Fingolimod (`684/679/872`) |

- **Điểm nổi bật:** `FL-MoE` vượt cả 3 baseline không học ở **4/8 thuốc** (`Sorafenib 10/10`, `Imatinib 10/10`, `Sirolimus 9/10`, `Sildenafil 8/10`) và ở chiều `Alzheimer's disease -> ?Compound` (`5/10` so với `1–2/10` của baseline; top-10 gồm **Riluzole** Ph 2 `NCT01703117` hạng #2, **Bupropion** Ph 3 `NCT03226522` hạng #3, **Citalopram/Escitalopram** Ph 4 `NCT00260624` hạng #6, **Pravastatin** Ph 4 `NCT00303277` hạng #7, **Valproic Acid** Ph 4 `NCT00208819` hạng #9). So với `PrismLink`, `FL-MoE` tăng trên `Sirolimus` (`9` vs `8`), `Atorvastatin` (`8` vs `7`), giữ ngang `Sorafenib` (`10`), `Imatinib` (`10`), `Sildenafil` (`8`), `Alzheimer` (`5`), nhưng giảm nhẹ ở `Thalidomide` (`6` vs `8`), `Valproic Acid` (`5` vs `7`), `Metformin` (`9` vs `10`) và `Multiple sclerosis` (`1` vs `2`).

### 7.3. Kiểm chứng bổ sung từ `main.pdf`: Lọc đồng nghĩa (`a4_synleak`), `typed={0,1,2}`, Case Study 7 (`path > 2`) & `sampled-100` ([summary_extra.json](file:///home/anhlq/Documents/2026-ltt/fuselinker_moe/case_studies/out_kegg_extra/summary_extra.json))

1. **Rò rỉ đồng nghĩa gen (`a4_synleak`):** Tách `dg_strict` thành `453` cạnh bị gắn cờ và `563` cạnh sạch; trên **563 cạnh sạch**, `S2 - S1` vẫn dương có ý nghĩa (`+0.0094 [+0.0007, +0.0192]` ở `disease->?gene` và `+0.0222 [+0.0107, +0.0342]` ở `gene->?disease`), và `FL-MoE` (`0.0752`) vượt `PPR` (`0.0485`) tới `+0.0266 [+0.0114, +0.0429]`. Trên `74` cạnh sạch `dg_dated>=2019`, `FL-MoE` / `S2` vẫn cao hơn `FL++ v2` (`0.0388 / 0.0493` vs `0.0337 / 0.0372`; `0.1248 / 0.1330` vs `0.1012 / 0.1132`).
2. **Chế độ ràng buộc kiểu (`typed={0,1,2}`):** Trên `typed=0` (không lọc kiểu ứng viên), `FL-MoE` đạt `0.1596` (`ded_clean drug->?disease`) và `0.0798` (`dg_strict disease->?gene`), cao hơn rõ `FL++ v2` (`0.1479` và `0.0728`) và bỏ xa `PPR` (`0.0104` và `0.0139`); trên `typed=2`, `FL-MoE` đạt `0.1623` và `0.0924` (dẫn trước `PPR 0.0862` ở `dg_strict`).
3. **Case Study 7 — Cặp không có đường đi ngắn (`path > 2`, `nopath_cs7`):** Dù đã bỏ nhánh APPNP, `FL-MoE` **ĐẠT cả hai phép thử chính**:
   - **P1 (`kegg_valid` no-path & lex-clean, `n=3,076`):** `FL-MoE = 0.5001` (vs `KLaR 0.3706`, `PPR 0.3621`, `FL++ v2 0.5083`, `diff = +0.1295 [+0.1173, +0.1420]`, worst-seed `+0.1282` -> **PASS**). Trên lát đối chứng `path <= 2`, `FL-MoE` đạt `0.6909` (vượt `FL++ v2 0.6826`).
   - **P2 (`KEGG-2026` clean no-path, `n=2,954`):** `FL-MoE = 0.0947` (vs `PPR-rw 0.0853`, `KLaR 0.0606`, `FL++ v2 0.0981`, `diff = +0.0094 [+0.0028, +0.0160]`, worst-seed `+0.0065` -> **PASS**).
4. **Giao thức 100 mẫu âm (`sampled-100`, `PubMedBERT s42`):** `KEGG50k` đạt `c4 = 0.8915` (`H@10 = 0.9800`); `Hetionet` đạt `c4 = 0.5049` (`H@10 = 0.8020`, `c1 = 0.5054`, `c2 = 0.3646` [`c2q = 0.5933`, `c2a = 0.1360`], `c3 = 0.0163`).

---

## 8. Phân tích sâu vấn đề đánh giá `c1, c2, c3, c4`

1. **Tính nhất quán giao thức (`full` vs `sampled`):** Trong [fuselinker_plus/evaluate.py](file:///home/anhlq/Documents/2026-ltt/fuselinker_plus/evaluate.py#L29-L60), lát `c1_train_seen` ($h,t \in V_{\mathrm{tr}}$), `c2_one_seen` (đúng 1 đầu trong $V_{\mathrm{tr}}$, tách thành `c2q` và `c2a`), `c3_both_unseen` ($h,t \notin V_{\mathrm{tr}}$) và `c4_overall` hỗ trợ 2 giao thức (`sampled` 100 mẫu âm kiểu FuseLinker gốc và `full` trên toàn bộ $|V|$ đỉnh). Toàn bộ paper `main.pdf` và `FL-MoE` đều đánh giá theo **Full Filtered Ranking** (nghiêm ngặt hơn `sampled`). Lưu ý kích thước mẫu thực tế của `c2/c3` rất nhỏ trên vài bộ (`Hetionet`: `370` truy vấn `c2`, `2` truy vấn `c3`; `PrimeKG`: `970` truy vấn `c2`, `22` truy vấn `c3`; `KEGG50k`: `0` truy vấn `c2/c3`).
2. **Vì sao `c1` & `c2q` mạnh nhưng `c2a` & `c3` sụt giảm so với `PrismLink`?**
   - **Lệch kênh cấu trúc cho ứng viên `deg=0`:** Ở `Step 2b`, `Path-4Ch` cộng $\beta \cdot s_{\text{path}}$ vào mọi ứng viên; ứng viên bậc `0` (`c2a`, `c3`) nhận `0` trên cả 3 kênh đồ thị (`aa_2hop`, `ppr_sym`, `rel_collab`) trong khi các nút đã thấy nhận điểm dương lớn. Minh chứng trực tiếp từ bảng ablation trên `Hetionet`: khi tắt Path Expert (`_abl_no_path`), `c2a` tăng **8 lần** từ `0.0017–0.0022` lên **`0.0174`** (tương tự `c2q` giữ `0.1818`).
   - **Tần suất cập nhật $\mathcal{L}_{\mathrm{cold}}$ trên `PrimeKG`:** Trong [train.py](file:///home/anhlq/Documents/2026-ltt/fuselinker_moe/train.py#L257-L263), nhánh `loss_cold` chỉ chạy khi `update_gnn` bật (`gnn_refresh=64`). Ở ngân sách `1,200` bước trên `PrimeKG`, bộ mã hóa chỉ cập nhật cho các truy vấn/đáp án lạnh `18` lần (kết hợp $\beta = 4.50$ càng khuếch đại bất lợi cho `deg=0`), kéo `c2a` từ `0.126` (`PrismLink`) xuống `0.0396` và `c3` từ `0.3150` xuống `0.0516`.

---

## 9. Hạn chế Hiện tại & Lệnh Tái lập

### 9.1. Hạn chế cần lưu ý
- **Đánh đổi trên `PrimeKG`:** Do loại bỏ bảng dư `E_id` (ComplEx) và hợp nhất 1 giai đoạn ngắn 1.200 bước, `FL-MoE` đạt `0.3248` so với `0.3529` của `FL++ v2` (tuy vẫn vượt xa `RGCN` `0.2784` và `KLaR` `0.1759`).
- **Độ phủ hạt giống cho BERT / Flan-T5 & PrimeKG:** Hiện `PubMedBERT` trên KEGG50k, Hetionet và SuppKG đã chạy đủ **3 seeds `{42, 43, 44}`**; các cấu hình `BERT Base`, `Flan-T5 Base`, `PrimeKG`, và các lượt ablation đang ở **1 seed (`42`)**.

### 9.2. Lệnh Tái lập Nhanh
```bash
PY=/home/anhlq/Documents/2026-ltt/FuseLinker2026/.venv/bin/python
export PYTHONPATH=/home/anhlq/Documents/2026-ltt

# 1. Chạy unit tests
$PY -m unittest discover -s /home/anhlq/Documents/2026-ltt/tests/fuselinker_moe -v

# 2. Chạy toàn bộ benchmark (4 bộ dữ liệu x 3 encoders + multi-seed PubMedBERT)
bash /home/anhlq/Documents/2026-ltt/fuselinker_moe/run_experiments.sh bench

# 3. Chạy toàn bộ ablation trên KEGG50k & Hetionet
bash /home/anhlq/Documents/2026-ltt/fuselinker_moe/run_experiments.sh ablation

# 4. Tổng hợp bảng kết quả từ JSONL
$PY -m fuselinker_moe.summarize
```
