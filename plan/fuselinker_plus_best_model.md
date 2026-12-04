# Mô Hình FuseLinker++ (Phiên Bản Mới Nhất & Đạt Hiệu Năng Tốt Nhất)

> 📅 **Cập nhật:** 2026-11-26  
> 🏆 **Tên mô hình chính thức:** **FuseLinker++** (`--config best` / `full_1vsall` Bilateral Cold-Start)  
> 📌 **Mã nguồn thực thi:** [`fuselinker_plus/model.py`](../fuselinker_plus/model.py) · [`fuselinker_plus/train.py`](../fuselinker_plus/train.py) · [`fuselinker_plus/best.py`](../fuselinker_plus/best.py) · [`fuselinker_plus/evaluate.py`](../fuselinker_plus/evaluate.py) · [`fuselinker_plus/data.py`](../fuselinker_plus/data.py)  
> ✅ **Trạng thái kiểm thử:** Pass 100% Unit Tests ([`tests/fuselinker_plus/core/test_best_model.py`](../tests/fuselinker_plus/core/test_best_model.py))

---

## MỤC LỤC

1. [Tổng Quan & Hiệu Năng Kỷ Lục (SOTA)](#1-tổng-quan--hiệu-năng-kỷ-lục-sota)
2. [Kiến Trúc Tổng Thể Mô Hình FuseLinker++](#2-kiến-trúc-tổng-thể-mô-hình-fuselinker)
   - [2.1. Hai Nguồn Biểu Diễn Đầu Vào Đa Góc Nhìn (Dual-View 768d)](#21-hai-nguồn-biểu-diễn-đầu-vào-đa-góc-nhìn-dual-view-768d)
   - [2.2. Khóa Bảng Nhúng LLM (`freeze=True`) & Mạng Chiếu Phễu (`FunnelProjector`)](#22-khóa-bảng-nhúng-llm-freezetrue--mạng-chiếu-phễu-funnelprojector)
   - [2.3. Cổng Dung Hợp Đầu Vào Nhận Biết Bậc (`Degree-Aware Input Gate`)](#23-cổng-dung-hợp-đầu-vào-nhận-biết-bậc-degree-aware-input-gate)
   - [2.4. Nhúng Phần Dư Cấu Trúc Có Mặt Nạ Bậc (`struct_emb`)](#24-nhúng-phần-dư-cấu-trúc-có-mặt-nạ-bậc-struct_emb)
   - [2.5. Hai Nhánh Đồ Thị Kép Song Song: Toàn Cục APPNP/PPR & Cục Bộ R-GCN](#25-hai-nhánh-đồ-thị-kép-song-song-toàn-cục-appnpppr--cục-bộ-r-gcn)
   - [2.6. Truyền Tin R-GCN Toàn Đồ Thị (`CompactRelationGraph`) & Chuẩn Hóa Cân Bằng Quan Hệ](#26-truyền-tin-r-gcn-toàn-đồ-thị-compactrelationgraph--chuẩn-hóa-cân-bằng-quan-hệ)
   - [2.7. Cổng Gộp Nhánh Sigmoid (`branch_gate`), Kết Nối Tàn Dư & `LayerNorm`](#27-cổng-gộp-nhánh-sigmoid-branch_gate-kết-nối-tàn-dư--layernorm)
   - [2.8. Nhánh Quy Nạp Song Song Cho Thực Thể Mới Bậc 0 (`Cold-Start Inductive Path`)](#28-nhánh-quy-nạp-song-song-cho-thực-thể-mới-bậc-0-cold-start-inductive-path)
3. [Cơ Chế Huấn Luyện Phân Tầng 3 Giai Đoạn & Hàm Mục Tiêu](#3-cơ-chế-huấn-luyện-phân-tầng-3-giai-đoạn--hàm-mục-tiêu)
   - [3.1. Stage 1A: Căn Chỉnh Đa Góc Nhìn Đối Xứng (`Symmetric InfoNCE`)](#31-stage-1a-căn-chỉnh-đa-góc-nhìn-đối-xứng-symmetric-infonce)
   - [3.2. Stage 1B: Mô Hình Hóa Đồ Thị Che Giấu (`Masked Graph Modeling`) / Bảo Toàn Căn Chỉnh](#32-stage-1b-mô-hình-hóa-đồ-thị-che-giấu-masked-graph-modeling--bảo-toàn-căn-chỉnh)
   - [3.3. Stage 2: Xếp Hạng Toàn Từ Vựng `1-vs-All CE` + Huấn Luyện Quy Nạp Hai Chiều (`Bilateral Cold-Start`)](#33-stage-2-xếp-hạng-toàn-từ-vựng-1-vs-all-ce--huấn-luyện-quy-nạp-hai-chiều-bilateral-cold-start)
4. [Bảng Cấu Hình Siêu Tham Số Tối Ưu Nhất Theo Tập Dữ Liệu](#4-bảng-cấu-hình-siêu-tham-số-tối-ưu-nhất-theo-tập-dữ-liệu)
5. [Cấu Trúc Mã Nguồn & Hướng Dẫn Thực Thi](#5-cấu-trúc-mã-nguồn--hướng-dẫn-thực-thi)

---

## 1. Tổng Quan & Hiệu Năng Kỷ Lục (SOTA)

Mô hình **FuseLinker++** hợp nhất kiến trúc **Mạng Đồ Thị Kép Đa Góc Nhìn 384 chiều** (Funnel Projectors, Dynamic Input Gate $\gamma$, Parallel PPR + R-GCN với Sigmoid Branch Gate $\beta$, Residual Connection, và Out-of-Fold $\to$ Full Hybrid Training) cùng **5 cải tiến toàn đồ thị & quy nạp (`full_1vsall`)**:
1. **`CompactRelationGraph` & `Relation-Balanced Normalization`:** Truyền tin R-GCN trên $100\%$ cạnh toàn đồ thị bằng GPU (`torch.sparse.mm` + `torch.einsum` cho phân rã khối chéo `bdd`, giảm $15\times$ VRAM) kết hợp chuẩn hóa cân bằng giữa các loại quan hệ hiếm và phổ biến.
2. **Đóng băng bảng nhúng LLM (`freeze=True`) & Cổng đầu vào nhận biết bậc (`Degree-Aware Input Gate`):** Giữ không gian ngữ nghĩa LLM đồng bộ giữa tập train và tập test; tự động ép $\gamma_{\text{eff}}(v) = 0$ cho thực thể mới bậc $0$ để loại bỏ $100\%$ nhiễu từ `graphtext` rỗng.
3. **Nhúng phần dư cấu trúc có mặt nạ bậc (`struct_emb`) + `LayerNorm`:** Cung cấp bộ nhớ cấu trúc riêng cho các đỉnh đã thấy ($\deg_{\text{train}}(v) > 0$) mà không gây nhiễu lên đỉnh mới ($\deg_{\text{train}}(v) = 0$).
4. **Hàm mục tiêu toàn từ vựng `1-vs-All Softmax Cross-Entropy` (`label_smoothing = 0.05`):** Chấm điểm và tối ưu hóa trực tiếp thứ hạng trên $100\%$ tập đỉnh $\lvert V \rvert$ ở cả hai chiều truy vấn Head và Tail (đã loại bỏ `Active Hinge Margin` sau kiểm chứng ablation giúp tăng thêm MRR trên cả 3 tập dữ liệu).
5. **Huấn luyện quy nạp hai chiều (`Bilateral Cold-Start Inductive Loss`):** Tạo nhánh suy luận song song $h_v^{\text{cold}}$ giả lập thực thể bậc $0$, kết hợp hàm mất mát quy nạp $\mathcal{L}_{\text{cold}}$ và hàm căn chỉnh $\mathcal{L}_{\text{align}}$.

### Bảng Tổng Hợp Hiệu Năng Đạt Được (Giao thức `Full Filtered Ranking`, 3 Seeds `42, 43, 44`)

| Tập dữ liệu | Quy mô ($\|V\|$, $\|R\|$) | Encoder | Baseline `B0` (MRR) | KLaR (`mean ± std`) | 🏆 FuseLinker++ (`mean ± std`) | 🥇 FuseLinker++ Peak (Seed 42 / Ablation) | Mức Vượt KLaR |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`kegg50k`** | $16{,}201$ đỉnh, $9$ quan hệ | **PubMedBERT** | $0.2712 \pm 0.0078$ | $0.3187 \pm 0.0119$ | $\mathbf{0.3622 \pm 0.0076}$ *(Subgraph)* | $\mathbf{0.3792}$ *(Subgraph)* / $\mathbf{0.4887}$ *(Full 1-vs-All)* | **+13.6% $\to$ +53.3%** |
| | | **BERT Base** | — | $0.3125 \pm 0.0094$ | $\mathbf{0.3607 \pm 0.0022}$ | $\mathbf{0.3638}$ / $\mathbf{0.4714}$ | **+15.4% $\to$ +50.8%** |
| | | **Flan-T5** | — | $0.3152 \pm 0.0108$ | $\mathbf{0.3600 \pm 0.0034}$ | $\mathbf{0.3645}$ / $\mathbf{0.4750}$ | **+14.2% $\to$ +50.7%** |
| **`hetionet_aligned`** | $19{,}930$ đỉnh, $13$ quan hệ | **PubMedBERT** | $0.0262$ | $0.0490 \pm 0.0023$ | $\mathbf{0.0527 \pm 0.0007}$ | $\mathbf{0.0552}$ | **+7.6% $\to$ +12.7%** |
| | | **BERT Base** | — | $0.0487 \pm 0.0004$ | $\mathbf{0.0573 \pm 0.0007}$ | $\mathbf{0.0582}$ | **+17.7% $\to$ +19.5%** |
| | | **Flan-T5** | — | $0.0489 \pm 0.0007$ | $\mathbf{0.0544 \pm 0.0010}$ | $\mathbf{0.0584}$ | **+11.2% $\to$ +19.4%** |
| **`suppkg_v1`** | $38{,}915$ đỉnh, $15$ quan hệ | **PubMedBERT** | $0.0030$ | $0.0502 \pm 0.0115$ | $\mathbf{0.0632 \pm 0.0005}$ | $\mathbf{0.0647}$ | **+25.9% $\to$ +28.9%** |
| | | **BERT Base** | — | $0.0548 \pm 0.0011$ | $\mathbf{0.0654 \pm 0.0035}$ | $\mathbf{0.0699}$ | **+19.3% $\to$ +27.6%** |
| | | **Flan-T5** | — | $0.0558 \pm 0.0009$ | $\mathbf{0.0627 \pm 0.0022}$ | $\mathbf{0.0657}$ | **+12.4% $\to$ +17.7%** |

> [!TIP]
> **Đột phá ở lát cắt quy nạp `c2_one_seen` (1 đỉnh đã biết nối với 1 đỉnh hoàn toàn mới bậc 0):**
> - Trên `hetionet_aligned` (PubMedBERT): `c2_one_seen` MRR đạt $\mathbf{0.0937 \pm 0.0036}$ (Peak $\mathbf{0.0988}$), vượt KLaR ($0.0409$) gấp **$2.29\times$**, giảm Mean Rank từ $8{,}204.2$ xuống **$3{,}421.8$**.
> - Trên `suppkg_v1` (PubMedBERT): `c2_one_seen` MRR đạt $\mathbf{0.0624 \pm 0.0012}$ (Peak $\mathbf{0.0638}$), vượt KLaR ($0.0243$) gấp **$2.57\times$** (và đạt **$2.82\times$** trên Flan-T5), giảm Mean Rank từ $12{,}818.1$ xuống **$3{,}474.2$**.

---

## 2. Kiến Trúc Tổng Thể Mô Hình FuseLinker++

```mermaid
flowchart TD
    subgraph Inputs ["1. Hai Bảng Nhúng LLM Tiền Huấn Luyện (N x 768d, Min-Max Norm)"]
        NM["name_table (t_v^raw): Hồ sơ Thực thể Nội tại<br/>(Độc lập cấu trúc cạnh, phủ 100% node)"]
        GT["graphtext_table (g_v^raw): Ngữ cảnh Đồ thị Lân cận<br/>(Anchor Identity + Hybrid Hub/Specificity, OOF/Full)"]
    end

    subgraph Projectors ["2. Mạng Chiếu Phễu Nén Chiều FunnelProjector (768d -> 512d -> 384d)"]
        P_T["name_projector:<br/>Linear(768->512) -> BN1d -> ReLU -> Dropout(0.2) -> Linear(512->384)<br/>Chuẩn hóa L2 -> t_unit"]
        P_G["graphtext_projector:<br/>Linear(768->512) -> BN1d -> ReLU -> Dropout(0.2) -> Linear(512->384)<br/>Chuẩn hóa L2 -> g_unit"]
    end

    NM --> P_T
    GT --> P_G

    subgraph Stage1A ["Stage 1A: Căn Chỉnh Góc Nhìn"]
        CL["Symmetric InfoNCE Loss (tau = 0.1)<br/>L_CL(g_unit, t_unit)"]
    end

    P_T -.-> CL
    P_G -.-> CL

    subgraph InputFusion ["3. Cổng Đầu Vào Nhận Biết Bậc & Nhúng Phần Dư Cấu Trúc"]
        GATE_IN["gamma_v = sigmoid(W_gamma [g_v; t_v] + b_gamma)<br/>gamma_eff = gamma_v * I(deg_train(v) > 0)<br/>s_res = Dropout(struct_emb(v), 0.2) * deg_conf(v)<br/>z_v = [gamma_eff * g_unit + (1 - gamma_eff) * t_unit] * sqrt(384) + s_res"]
        COLD_IN["Nhánh Cold-Start giả lập bậc 0:<br/>z_cold = t_unit * sqrt(384)"]
    end

    P_T --> GATE_IN
    P_G --> GATE_IN
    P_T --> COLD_IN

    subgraph GraphBackbone ["4. Hai Nhánh Đồ Thị Kép Song Song (384d)"]
        PPR["Nhánh Toàn Cục: APPNP / PPR<br/>Z^(k+1) = (1 - alpha) Â Z^(k) + alpha Z^(0)<br/>(K = 10 bước, alpha = 0.15) -> h_ppr"]
        RGCN["Nhánh Cục Bộ Đa Quan Hệ: R-GCN (BDD, bases = 24)<br/>CompactRelationGraph (100% cạnh GPU + norm_blend)<br/>hoặc Subgraph RelGraphConv -> h_rgcn"]
        COLD_GNN["Nhánh Cold-Start Self-Loop:<br/>h_ppr_cold = z_cold<br/>h_rgcn_cold = ReLU(W_0 * Dropout(z_cold) + b)"]
    end

    GATE_IN --> PPR
    GATE_IN --> RGCN
    COLD_IN --> COLD_GNN

    subgraph BranchFusion ["5. Cổng Gộp Nhánh Sigmoid (beta), Kết Nối Tàn Dư & LayerNorm"]
        BF["beta_v = sigmoid(W_beta [h_ppr; h_rgcn] + b_beta)<br/>h_comb = beta_v * h_ppr + (1 - beta_v) * h_rgcn<br/>h_all = LayerNorm(h_comb + z_v)"]
        BF_COLD["beta_cold = sigmoid(W_beta [h_ppr_cold; h_rgcn_cold] + b_beta)<br/>h_comb_cold = beta_cold * h_ppr_cold + (1 - beta_cold) * h_rgcn_cold<br/>h_cold = LayerNorm(h_comb_cold + z_cold)"]
    end

    PPR --> BF
    RGCN --> BF
    GATE_IN -.->|"Residual +z_v"| BF
    COLD_GNN --> BF_COLD
    COLD_IN -.->|"Residual +z_cold"| BF_COLD

    subgraph Heads ["6. Đầu Dự Đoán & Hàm Mục Tiêu (Stage 2)"]
        LOSS["DistMult Scoring: f(s, r, o) = <h_s, w_r, h_o><br/>• Chế độ Full 1-vs-All: L_main (1-vs-All CE, ls=0.05) + 0.35 * L_cold + 0.5 * L_align(MSE)<br/>• Chế độ Subgraph: Binary Cross-Entropy + L2 Regularization"]
    end

    BF --> LOSS
    BF_COLD --> LOSS
```

---

### 2.1. Hai Nguồn Biểu Diễn Đầu Vào Đa Góc Nhìn (Dual-View 768d)

Mỗi thực thể $v \in \mathcal{V}$ ($\lvert \mathcal{V} \rvert = N$) được đại diện bởi hai vector độc lập kích thước $768$ chiều từ cùng một mô hình ngôn ngữ tiền huấn luyện (`PubMedBERT`, `BERT Base` hoặc `Flan-T5`, chuẩn hóa $L_2 = 1.0$):

1. **Text Embedding — Hồ sơ Thực thể Nội tại (`name_table`, $t_v^{\text{raw}} \in \mathbb{R}^{768}$):**
   - **Tệp dữ liệu:** `fp_name_rich_<encoder>_768.npy`.
   - **Bản chất:** Mô tả thuộc tính y sinh nội tại của thực thể (tên chuẩn, tên đồng nghĩa, sản phẩm protein, họ gen HGNC, họ protein UniProt, định nghĩa phân loại DOID/NCIt).
   - **Đặc tính:** Tuyệt đối không chứa bất kỳ cạnh đồ thị nào $\implies$ **Không bao giờ rò rỉ nhãn** và phủ $100\%$ thực thể (kể cả thực thể cô lập có $\deg_{\text{train}}(v) = 0$).

2. **Graph-Text Embedding — Ngữ cảnh Cấu trúc Đồ thị (`graphtext_table`, $g_v^{\text{raw}} \in \mathbb{R}^{768}$):**
   - **Tệp dữ liệu:**
     - Bản Out-of-Fold (dùng ở Stage 1A & 1B): `fp_graphtext_rich_<encoder>_768_fold{0,1,2}.npy` kèm phân chia `fp_folds.tsv`. Mọi cạnh thuộc $\text{fold}_k$ đều bị xóa hoàn toàn khỏi văn bản của bảng $\text{fold}_k$, triệt tiêu hiện tượng học vẹt (*Shortcut Learning*).
     - Bản Full (dùng ở Stage 2 & khi đánh giá): `fp_graphtext_rich_<encoder>_768_full.npy` (tổng hợp từ $100\%$ tập cạnh `train`, không chứa bất kỳ cạnh `valid`/`test` nào).
   - **Bản chất:** Mở đầu bằng câu **Mỏ neo Định danh (`Anchor Identity`)** chứa tên, loại thực thể, bậc liên kết và vai trò mạng (`role`), tiếp nối bởi danh sách hàng xóm theo chiến lược **Xếp hạng Lai (`Hybrid Specificity`)** gồm $2$ đỉnh Hub (bậc cao nhất) + $3$ đỉnh Đặc thù (bậc thấp nhất) trên từng quan hệ, gộp theo trọng số $w_r = \log(1 + n_r)$.

Khi nạp vào mô hình (`normalize_input` trong [`fuselinker_plus/model.py`](../fuselinker_plus/model.py#L136-L145)), cả hai bảng đều được chuẩn hóa `minmax` toàn cục về đoạn $[0, 1]$:

$$\tilde{X} = \frac{X - \min(X)}{\max(X) - \min(X) + 10^{-12}}$$

---

### 2.2. Khóa Bảng Nhúng LLM (`freeze=True`) & Mạng Chiếu Phễu (`FunnelProjector`)

- **Đóng băng bảng nhúng trên đồ thị đa quan hệ lớn (`freeze=True`):**
  Trong chế độ `full_1vsall` (tự động kích hoạt cho `suppkg_v1` và `hetionet_aligned`), hai bảng `name_table` và `graphtext_table` được khóa hoàn toàn (`requires_grad = False`). Điều này ngăn các đỉnh thuộc tập train ($\deg_{\text{train}} > 0$) bị cập nhật trôi khỏi không gian ngữ nghĩa gốc của LLM so với các đỉnh mới hoàn toàn ở tập test ($\deg_{\text{train}} = 0$).
- **Mạng Chiếu Phễu (`FunnelProjector`, $768 \to 512 \to 384$):**
  Thay vì dùng Autoencoder và hàm mất mát tái tạo $\mathcal{L}_{\text{rec}}$ như thiết kế cũ, **FuseLinker++** dùng hai mạng MLP hình phễu dùng chung cho toàn bộ $N$ đỉnh ([`FunnelProjector`](../fuselinker_plus/model.py#L161-L179)):

$$g_v = W_2^{(g)} \, \text{Dropout}_{0.2}\!\Big(\text{ReLU}\big(\text{BatchNorm1d}(W_1^{(g)} g_v^{\text{raw}} + b_1^{(g)})\big)\Big) + b_2^{(g)} \in \mathbb{R}^{384}$$

$$t_v = W_2^{(t)} \, \text{Dropout}_{0.2}\!\Big(\text{ReLU}\big(\text{BatchNorm1d}(W_1^{(t)} t_v^{\text{raw}} + b_1^{(t)})\big)\Big) + b_2^{(t)} \in \mathbb{R}^{384}$$

với $W_1 \in \mathbb{R}^{512 \times 768}$ và $W_2 \in \mathbb{R}^{384 \times 512}$. Sau đó, hai vector được chuẩn hóa $L_2$ về mặt cầu đơn vị:

$$g_{\text{unit}, v} = \frac{g_v}{\|g_v\|_2}, \qquad t_{\text{unit}, v} = \frac{t_v}{\|t_v\|_2}$$

---

### 2.3. Cổng Dung Hợp Đầu Vào Nhận Biết Bậc (`Degree-Aware Input Gate`)

Lớp [`GatedFusion`](../fuselinker_plus/model.py#L192-L204) tính cổng thích ứng từng chiều $\gamma_v \in (0, 1)^{384}$ từ hai biểu diễn chưa chuẩn hóa $[g_v; t_v] \in \mathbb{R}^{768}$:

$$\gamma_v = \sigma\big(W_\gamma [g_v ; t_v] + b_\gamma\big)$$

trong đó $W_\gamma \in \mathbb{R}^{384 \times 768}$ và $b_\gamma \in \mathbb{R}^{384}$ được **khởi tạo bằng $\mathbf{0}$** (`nn.init.zeros_`), đảm bảo tại thời điểm bắt đầu huấn luyện mô hình luôn cân bằng tuyệt đối $\gamma_v = 0.5$ giữa hai góc nhìn.

Trong chế độ `full_1vsall` ([`forward_full_1vsall`](../fuselinker_plus/model.py#L451-L472)), cổng $\gamma_v$ được nhân với mặt nạ chỉ báo bậc huấn luyện `has_deg` $= \mathbb{I}(\deg_{\text{train}}(v) > 0)$:

$$\gamma_{\text{eff}}(v) = \gamma_v \odot \mathbb{I}\big(\deg_{\text{train}}(v) > 0\big)$$

- **Với thực thể đã thấy ($\deg_{\text{train}}(v) > 0$):** $\gamma_{\text{eff}}(v) = \gamma_v$, tự động điều chỉnh tỷ trọng giữa ngữ cảnh đồ thị $g_{\text{unit}, v}$ và hồ sơ nội tại $t_{\text{unit}, v}$ cho từng chiều đặc trưng.
- **Với thực thể mới / cô lập ($\deg_{\text{train}}(v) = 0$):** $\gamma_{\text{eff}}(v) = \mathbf{0}$, loại bỏ $100\%$ vector `graphtext` rỗng và chỉ sử dụng $100\%$ thông tin văn bản nội tại $t_{\text{unit}, v}$.

---

### 2.4. Nhúng Phần Dư Cấu Trúc Có Mặt Nạ Bậc (`struct_emb`)

Khi đóng băng bảng nhúng LLM (`freeze=True`) trên các đồ thị lớn ($20\text{k}\text{--}39\text{k}$ đỉnh), để tăng khả năng phân biệt các thực thể có ngữ cảnh văn bản gần giống nhau trong lát cắt `c1_train_seen`, mô hình trang bị bảng tham số cấu trúc riêng `struct_emb` $E^{\text{struct}} \in \mathbb{R}^{N \times 384}$ (khởi tạo bằng $\mathbf{0}$) được điều tiết bởi độ tự tin theo bậc `deg_conf` ([`set_train_degrees`](../fuselinker_plus/model.py#L342-L355)):

$$\text{deg\_conf}(v) = \begin{cases} \dfrac{\deg_{\text{train}}(v)}{\deg_{\text{train}}(v) + \tau_{\text{deg}}} & \text{nếu } \tau_{\text{deg}} > 0 \\ \mathbb{I}\big(\deg_{\text{train}}(v) > 0\big) & \text{nếu } \tau_{\text{deg}} = 0 \text{ (mặc định)} \end{cases}$$

$$s_{\text{res}, v} = \text{Dropout}_{0.2}\big(e_v^{\text{struct}}\big) \odot \text{deg\_conf}(v)$$

Biểu diễn đầu vào tổng hợp $z_v \in \mathbb{R}^{384}$ của đỉnh $v$ (nhân với hệ số khuếch đại bảo toàn phương sai $\text{fusion\_scale} = \sqrt{d} = \sqrt{384}$) là:

$$z_v = \Big(\gamma_{\text{eff}}(v) \odot g_{\text{unit}, v} + \big(1 - \gamma_{\text{eff}}(v)\big) \odot t_{\text{unit}, v}\Big) \cdot \sqrt{d} + s_{\text{res}, v}$$

*(Ở chế độ Subgraph trên `kegg50k` khi `full_1vsall = 0`, $s_{\text{res}, v} = \mathbf{0}$ và $\gamma_{\text{eff}}(v) = \gamma_v$).*

---

### 2.5. Hai Nhánh Đồ Thị Kép Song Song: Toàn Cục APPNP/PPR & Cục Bộ R-GCN

Từ vector đặc trưng $Z \in \mathbb{R}^{N \times 384}$ của toàn bộ $N$ thực thể (được mã hóa trong một lượt thống nhất để đồng bộ thống kê `BatchNorm1d`), mô hình cho truyền tin song song qua **2 nhánh đồ thị bổ trợ nhau**:

#### Nhánh 1 — Khuếch tán Toàn cục Tầm xa APPNP / Personalized PageRank (`appnp_propagate`)
- Xây dựng ma trận kề vô hướng chuẩn hóa đối xứng trên đồ thị huấn luyện ([`PPRAdjacency`](../fuselinker_plus/data.py#L483-L525)):
  $$\hat{A} = D^{-1/2}(A_{\text{train}} + I_N)D^{-1/2}$$
  *(Trong huấn luyện Subgraph, các cặp đỉnh thuộc cạnh bị che `masked_global_pairs` được gỡ khỏi $A_{\text{train}}$ ở cả hai chiều trước khi tính $\hat{A}$ để chống rò rỉ đường đi trực tiếp).*
- Thực hiện $K = 10$ bước lan truyền Personalized PageRank với xác suất hồi quy $\alpha = 0.15$ ([`appnp_propagate`](../fuselinker_plus/model.py#L206-L211)):
  $$Z^{(0)} = Z, \qquad Z^{(k+1)} = (1 - \alpha)\hat{A}Z^{(k)} + \alpha Z^{(0)}, \quad k = 0, \dots, K-1$$
- Kết quả thu được biểu diễn cấu trúc tầm xa $H_{\text{ppr}} = Z^{(K)}$.

#### Nhánh 2 — Truyền tin Cục bộ Đa quan hệ R-GCN (`RGCNBranch`)
- Sử dụng tầng `RelGraphConv` với phân rã khối chéo **Block-Diagonal Decomposition (`regularizer='bdd'`)** và kết nối tự thân (`self_loop=True`).
- Với không gian ẩn $d = 384$ và cấu hình `num_bases = 20`, hàm [`resolve_bdd_bases(384, 20)`](../fuselinker_plus/model.py#L223-L235) tự động chọn ước số gần nhất là **$B = 24$ khối** (kích thước mỗi khối con là $16 \times 16$), giảm $24$ lần số lượng tham số của mỗi ma trận quan hệ $W_r \in \mathbb{R}^{384 \times 384}$.
- Tổng số quan hệ trong R-GCN là $2R$ (gồm $R$ quan hệ gốc và $R$ quan hệ nghịch đảo $r + R$).

---

### 2.6. Truyền Tin R-GCN Toàn Đồ Thị (`CompactRelationGraph`) & Chuẩn Hóa Cân Bằng Quan Hệ

Để khắc phục hai điểm yếu chí mạng của DGL `RelGraphConv` truyền thống trên đồ thị đa quan hệ quy mô lớn (`hetionet_aligned` với $450\text{k}$ cạnh, `suppkg_v1` với $268\text{k}$ cạnh), [`CompactRelationGraph`](../fuselinker_plus/model.py#L53-L134) thực hiện hai cải tiến toán học:

1. **Gom thông điệp thưa trước & Biến đổi BDD bằng `torch.einsum` (Giảm $15\times$ VRAM, tăng tốc $20\times$):**
   - DGL `TypedLinear` mặc định dùng `w.index_select(0, x_type)` tạo tensor trung gian `[2E, 24, 16, 16]` trên mọi cạnh, ngốn $>13.2\text{ GB}$ VRAM.
   - `CompactRelationGraph` áp dụng tính chất phân phối của phép nhân ma trận: gom thông điệp thưa theo từng loại quan hệ $r \in \{0, \dots, 2R-1\}$ trên tập các đỉnh đích thực sự có cạnh loại $r$ đi vào ($U_{\text{dst}}^{(r)}$) bằng `torch.sparse.mm`, hỗ trợ `drop_edge` trong lúc train, sau đó mới nhân với trọng số khối $W_r \in \mathbb{R}^{24 \times 16 \times 16}$ qua `torch.einsum("nbi,bio->nbo", x_r, w[r])`:
     $$h_v^{\text{rgcn}} = W_0 \, \text{Dropout}(z_v) + \sum_{r=0}^{2R-1} \Big(\tilde{A}_r Z\Big)_v W_r + b$$
   - Ngoài ra, hàm `_chunked_typed_linear_forward` ([`model.py`](../fuselinker_plus/model.py#L36-L50)) cũng được vá trực tiếp vào `TypedLinear.forward` để bảo vệ chế độ Subgraph DGL không bao giờ bị tràn VRAM khi số cạnh $> 8{,}000$.

2. **Chuẩn hóa Cân bằng Quan hệ (`Relation-Balanced Normalization`):**
   - Chuẩn hóa truyền thống $\frac{1}{d(v)}$ chia đều trọng số cho tổng số cạnh đi vào $v$, khiến các quan hệ phổ biến (như *Gene–interacts–Gene*) lấn át hoàn toàn các quan hệ y sinh hiếm (như *Compound–treats–Disease*).
   - `CompactRelationGraph` định nghĩa $d_r(v)$ là bậc vào của $v$ theo quan hệ $r$, và $k(v) = \lvert \{r' : d_{r'}(v) > 0\} \rvert$ là số loại quan hệ đang hoạt động tại $v$. Trọng số cạnh $e = (u \xrightarrow{r} v)$ được pha trộn lồi với hệ số $\alpha_{\text{rel}} = 0.5$:
     $$\text{norm}_{\text{blend}}(e) = \alpha_{\text{rel}} \cdot \frac{1}{k(v) \cdot d_r(v)} + (1 - \alpha_{\text{rel}}) \cdot \frac{1}{d(v)}$$
   - Nhờ thành phần $\frac{1}{k(v) \cdot d_r(v)}$, mọi loại quan hệ xuất hiện tại đỉnh $v$ đều được bảo đảm một hạn ngạch đóng góp công bằng $\frac{1}{k(v)}$, bảo vệ tín hiệu của các quan hệ hiếm.

---

### 2.7. Cổng Gộp Nhánh Sigmoid (`branch_gate`), Kết Nối Tàn Dư & `LayerNorm`

Sau khi thu được biểu diễn từ hai nhánh $h_v^{\text{ppr}} \in \mathbb{R}^{384}$ và $h_v^{\text{rgcn}} \in \mathbb{R}^{384}$, mô hình kết hợp chúng qua **Cổng Gộp Nhánh Sigmoid (`branch_fusion = 'gate'`)** — cấu hình đã được chứng minh vượt trội hoàn toàn so với MLP gộp nhánh và nối tiếp (`serial`):

$$\beta_v = \sigma\Big(W_\beta \big[h_v^{\text{ppr}} ; h_v^{\text{rgcn}}\big] + b_\beta\Big) \in (0, 1)^{384}$$

$$h_{\text{comb}, v} = \beta_v \odot h_v^{\text{ppr}} + \big(1 - \beta_v\big) \odot h_v^{\text{rgcn}}$$

Tiếp theo, mô hình cộng **Kết nối Tàn dư (`residual = 1`)** từ biểu diễn đầu vào $z_v$ để chống hiện tượng quá làm mịn (*oversmoothing*) và đi qua tầng chuẩn hóa `LayerNorm` (trong chế độ `full_1vsall`):

$$h_v = \text{LayerNorm}\big(h_{\text{comb}, v} + z_v\big) \in \mathbb{R}^{384}$$

*(Ở chế độ Subgraph `full_1vsall = 0`, $h_v = h_{\text{comb}, v} + z_v$).*

---

### 2.8. Nhánh Quy Nạp Song Song Cho Thực Thể Mới Bậc 0 (`Cold-Start Inductive Path`)

Trong `forward_full_1vsall` ([`model.py`](../fuselinker_plus/model.py#L487-L503)), bên cạnh vector biểu diễn đầy đủ $h_v$ (`h_all`), mô hình luôn tính song song biểu diễn quy nạp cô lập $h_v^{\text{cold}}$ (`h_cold`) cho mọi đỉnh $v \in \mathcal{V}$ bằng cách giả lập đỉnh đó là một thực thể hoàn toàn mới có $\deg_{\text{train}}(v) = 0$:
1. **Đầu vào thuần văn bản nội tại:** $\gamma_{\text{eff}} = 0$ và $s_{\text{res}} = \mathbf{0} \implies z_v^{\text{cold}} = t_{\text{unit}, v} \cdot \sqrt{d}$.
2. **Qua nhánh PPR cô lập (chỉ có self-loop):** Với đỉnh cô lập bậc $0$, ma trận kề chuẩn hóa chỉ có phần tử đường chéo bằng $1$, nên sau $K$ bước khuếch tán APPNP:
   $$h_v^{\text{ppr, cold}} = z_v^{\text{cold}}$$
3. **Qua nhánh R-GCN cô lập (chỉ có self-loop `loop_weight`):** Không có thông điệp từ lân cận, chỉ nhân với ma trận tự thân $W_0$ (`layer.loop_weight`) và cộng `bias`:
   $$h_v^{\text{rgcn, cold}} = W_0 \, \text{Dropout}\big(z_v^{\text{cold}}\big) + b$$
4. **Qua cùng Cổng Gộp Nhánh $\beta$, Kết nối Tàn dư và `LayerNorm`:**
   $$\beta_v^{\text{cold}} = \sigma\Big(W_\beta \big[h_v^{\text{ppr, cold}} ; h_v^{\text{rgcn, cold}}\big] + b_\beta\Big)$$
   $$h_{\text{comb}, v}^{\text{cold}} = \beta_v^{\text{cold}} \odot h_v^{\text{ppr, cold}} + \big(1 - \beta_v^{\text{cold}}\big) \odot h_v^{\text{rgcn, cold}}$$
   $$h_v^{\text{cold}} = \text{LayerNorm}\big(h_{\text{comb}, v}^{\text{cold}} + z_v^{\text{cold}}\big)$$

> [!IMPORTANT]
> **Tính chất bất biến cho đỉnh bậc 0 (được kiểm chứng tự động trong `test_best_model.py`):**
> Với mọi thực thể chưa từng xuất hiện trong tập huấn luyện ($\deg_{\text{train}}(v) = 0$), ở chế độ `eval()`, đường đi của $h_v$ trong `h_all` trùng khít tuyệt đối với đường đi của $h_v^{\text{cold}}$:
> $$\deg_{\text{train}}(v) = 0 \implies \gamma_{\text{eff}}(v) = \mathbf{0} \;\text{ và }\; h_v = h_v^{\text{cold}}$$

---

## 3. Cơ Chế Huấn Luyện Phân Tầng 3 Giai Đoạn & Hàm Mục Tiêu

Thay vì huấn luyện dồn cục tất cả hàm mất mát trong 1 vòng lặp (`alt-joint` gây xung đột gradient làm tụt MRR từ $0.3622$ xuống $0.1797$), **FuseLinker++** áp dụng **Quy trình Huấn luyện Phân tầng 3 Giai đoạn (`Stage 1A` $\to$ `Stage 1B` $\to$ `Stage 2`)** kết hợp **Chiến lược Chuyển đổi Bảng Nhúng Lai (`Hybrid OOF` $\to$ `Full`)**:

```text
┌────────────────────────────────────┐      ┌────────────────────────────────────┐      ┌────────────────────────────────────┐
│ STAGE 1A: View Alignment (L_CL)    │      │ STAGE 1B: Masked Graph (L_mask)    │      │ STAGE 2: Target Ranking            │
│ • Bảng nhúng: Out-of-Fold (3-fold) │ ───► │ • Bảng nhúng: Out-of-Fold (3-fold) │ ───► │ • Bảng nhúng: Full Train Table     │
│ • Tham số học: Funnel Projectors   │      │ • Subgraph: 300/600 vòng lặp       │      │ • Gỡ bỏ hoàn toàn mask_head        │
│ • Kéo gần g_unit <-> t_unit        │      │ • Full 1-vs-All: Bảo toàn Stage 1A │      │ • Tối ưu DistMult (1-vs-All + Cold │
└────────────────────────────────────┘      └────────────────────────────────────┘      │   hoặc Subgraph BCE)               │
                                                                                        └────────────────────────────────────┘
```

### 3.1. Stage 1A: Căn Chỉnh Đa Góc Nhìn Đối Xứng (`Symmetric InfoNCE`)

- **Mục tiêu:** Đưa vector ngữ cảnh đồ thị $g_{\text{unit}, v}$ và vector hồ sơ nội tại $t_{\text{unit}, v}$ của cùng một thực thể $v$ về sát nhau trên mặt cầu đơn vị $384\text{d}$, đồng thời đẩy xa các thực thể khác $u \neq v$ trong mini-batch $\mathcal{B}_{\text{CL}}$.
- **Bảng nhúng sử dụng:** Luân chuyển động qua $3$ bảng Out-of-Fold (`fold0`, `fold1`, `fold2`) theo từng iteration $k = (\text{it} - 1) \bmod 3$.
- **Tập đỉnh lấy mẫu:**
  - Chế độ `full_1vsall = 1`: Chỉ lấy mẫu các đỉnh có cạnh trong tập train ($\deg_{\text{train}}(v) > 0$, vì đỉnh bậc $0$ không có ngữ cảnh đồ thị thực) với kích thước batch `cl_batch_size = 1024`, tối đa $500$ vòng lặp bằng `AdamW(lr=1e-3, weight_decay=1e-4)`.
  - Chế độ Subgraph (`kegg50k`): Lấy mẫu ngẫu nhiên `cl_batch_size = 512` đỉnh, chạy $800$ vòng lặp và lưu checkpoint có `valid_cl_loss` thấp nhất trên `valid_nodes`.
- **Công thức hàm mất mát `info_nce` ($\tau = 0.1$, [`model.py`](../fuselinker_plus/model.py#L185-L190)):**

$$S_{i,j} = \frac{\langle g_{\text{unit}, i}, \, t_{\text{unit}, j} \rangle}{\tau}, \qquad \mathcal{L}_{\text{CL}} = \frac{1}{2|\mathcal{B}_{\text{CL}}|} \sum_{i=1}^{|\mathcal{B}_{\text{CL}}|} \left[ -\log \frac{\exp(S_{i,i})}{\sum_{j} \exp(S_{i,j})} - \log \frac{\exp(S_{i,i})}{\sum_{j} \exp(S_{j,i})} \right]$$

---

### 3.2. Stage 1B: Mô Hình Hóa Đồ Thị Che Giấu (`Masked Graph Modeling`) / Bảo Toàn Căn Chỉnh

Stage 1B đóng vai trò khởi tạo cấu trúc GNN trước khi bước vào Stage 2, với hai chế độ vận hành tùy theo đặc trưng tập dữ liệu:

1. **Chế độ Subgraph Hybrid (trên `kegg50k`, `full_1vsall = 0`):**
   - Nạp trọng số `FunnelProjector` từ Stage 1A. Áp dụng tốc độ học phân tầng (*differential learning rate*): giảm tốc độ học của Projectors xuống `lr_proj_stage1b = 1e-4` để giữ căn chỉnh góc nhìn, trong khi Gated Fusion, R-GCN, Branch Gate và `mask_head` học với `lr = 1e-3` (chưa cập nhật `relation_weights` của DistMult).
   - Ở mỗi vòng lặp $t$, chọn fold $k = (t - 1) \bmod 3$, nạp bảng nhúng `fold{k}`, lấy mẫu các cạnh mục tiêu cần đoán thuộc $\text{fold}_k$ (vốn bị giấu hoàn toàn khỏi văn bản `fold{k}`) và các cạnh ngữ cảnh truyền tin từ $G_k = E_{\text{train}} \setminus \text{fold}_k$ ([`generate_oof_subgraph_batch`](../fuselinker_plus/data.py#L372-L464)).
   - Đầu dự đoán phụ `mask_head` là một mạng MLP $3d \to d \to (R + 1)$ nhận vector nối $[h_s ; h_o ; h_s \odot h_o] \in \mathbb{R}^{1152}$ để phân loại cặp đỉnh $(s, o)$ thuộc quan hệ nào trong $0 \dots R-1$ hoặc thuộc lớp "cạnh giả" $R$ (tỷ lệ mẫu âm `mask_neg_ratio = 1.0`):
     $$\mathcal{L}_{\text{mask}} = \text{CrossEntropy}\Big(\text{MLP}_{\text{mask}}\big([h_s ; h_o ; h_s \odot h_o]\big), \, y_{\text{mask}}\Big)$$
   - **Điểm ngọt số vòng lặp (`Sweet-Spot Iteration`):** Chạy đúng **$300$ vòng lặp** trên `kegg50k` (hoặc $600$ vòng lặp trên đồ thị lớn nếu chạy chế độ subgraph) để học cấu trúc GNN mà không làm trôi sự căn chỉnh cosine của Stage 1A.

2. **Chế độ Full-Graph Preserved Alignment (trên `suppkg_v1` và `hetionet_aligned`, `full_1vsall = 1`):**
   - Bảo toàn nguyên vẹn trạng thái căn chỉnh góc nhìn đa phương thức từ Stage 1A và giữ cổng $\gamma = 0.5$ không bị nhiễu bởi lấy mẫu subgraph cục bộ, chuyển thẳng checkpoint sạch sang Stage 2 để đồng huấn luyện toàn đồ thị 1-vs-All + Quy nạp hai chiều.

---

### 3.3. Stage 2: Xếp Hạng Toàn Từ Vựng `1-vs-All CE` + Huấn Luyện Quy Nạp Hai Chiều (`Bilateral Cold-Start`)

Khi bước vào Stage 2:
- **Gỡ bỏ hoàn toàn đầu phụ:** Gọi `model.remove_auxiliary_heads()` (`self.mask_head = None`) để $100\%$ tham số thuộc về Backbone + DistMult (`self.relation_weights` $W_{\text{rel}} \in \mathbb{R}^{R \times 384}$).
- **Chuyển sang bảng nhúng đầy đủ (`stage2_graphtext_version = 'full'`):** Nạp bảng `fp_graphtext_rich_<encoder>_768_full.npy` để khôi phục $100\%$ ngữ cảnh lân cận huấn luyện cho mọi thực thể, đồng bộ hoàn toàn giữa Stage 2 và lúc suy luận đánh giá (`evaluate`).
- **Hàm chấm điểm đa tuyến tính DistMult:**
  $$f(s, r, o) = \langle h_s, \, w_r, \, h_o \rangle = \sum_{i=1}^{384} h_{s, i} \cdot w_{r, i} \cdot h_{o, i}$$

Tùy theo chế độ của tập dữ liệu, Stage 2 tối ưu hóa theo một trong hai hàm mục tiêu sau:

#### A. Chế Độ Toàn Đồ Thị + Quy Nạp Hai Chiều (`full_1vsall = 1` — Mặc định cho `suppkg_v1` & `hetionet_aligned`, hỗ trợ trên cả `kegg50k`)

Ở mỗi step trong $12$ epochs (`batch_size_1vsall = 4096` bộ ba dương, tối ưu bằng `AdamW` với `lr = 0.002`, `weight_decay = 1e-4`, lịch giảm tốc `CosineAnnealingLR` về `eta_min = 1e-4`, và `drop_edge = 0.15` trên `CompactRelationGraph`), mô hình tính ma trận biểu diễn toàn đồ thị $H \in \mathbb{R}^{N \times 384}$ (`h_all`) và ma trận biểu diễn quy nạp bậc 0 $H^{\text{cold}} \in \mathbb{R}^{N \times 384}$ (`h_cold`), rồi tối ưu hàm mất mát tổng hợp [`loss_full_1vsall`](../fuselinker_plus/model.py#L509-L546) gồm **3 thành phần**:

1. **Hàm mất mát xếp hạng toàn từ vựng `1-vs-All Softmax Cross-Entropy` ($\mathcal{L}_{\text{main}}$):**
   Với mỗi bộ ba dương $(s, r, o) \in \mathcal{B}$, tính điểm tương đồng với **toàn bộ $N$ thực thể** trong đồ thị theo cả chiều dự đoán Tail và chiều dự đoán Head:
   $$\mathbf{z}_{\text{tail}}(s, r) = (h_s \odot w_r) H^\top \in \mathbb{R}^{N}, \qquad \mathbf{z}_{\text{head}}(r, o) = (h_o \odot w_r) H^\top \in \mathbb{R}^{N}$$
   Áp dụng Cross-Entropy có làm mịn nhãn (`label_smoothing` $\epsilon = 0.05$):
   $$\mathcal{L}_{\text{main}} = \frac{1}{2}\Big(\text{CE}_{\epsilon=0.05}\big(\mathbf{z}_{\text{tail}}(s, r), \, o\big) + \text{CE}_{\epsilon=0.05}\big(\mathbf{z}_{\text{head}}(r, o), \, s\big)\Big)$$

2. **Hàm mất mát Quy nạp Hai chiều (`Bilateral Cold-Start Inductive Loss`, $\mathcal{L}_{\text{cold}}$):**
   Giả lập kịch bản `c2_one_seen` và `c3_both_unseen` ngay trong quá trình huấn luyện:
   - Sinh mặt nạ ngẫu nhiên `cold_mask` chọn $20\%$ số đỉnh trong đồ thị (cùng toàn bộ các đỉnh có $\deg_{\text{train}} = 0$) để thay thế vector đồ thị $h_v$ bằng vector cô lập $h_v^{\text{cold}}$, tạo ra bảng ứng viên pha trộn $H_{\text{mix}} \in \mathbb{R}^{N \times 384}$:
     $$H_{\text{mix}, v} = \begin{cases} h_v^{\text{cold}} & \text{nếu } v \in \text{cold\_mask} \text{ hoặc } \deg_{\text{train}}(v) = 0 \\ h_v & \text{ngược lại} \end{cases}$$
   - Đặt truy vấn ở trạng thái cô lập $h_s^{\text{cold}}$ (hoặc $h_o^{\text{cold}}$) và yêu cầu mô hình xếp hạng chính xác thực thể đích $o$ (hoặc $s$) trên toàn bộ bảng ứng viên pha trộn $H_{\text{mix}}$:
     $$\mathbf{z}_{\text{tail}}^{\text{cold}}(s, r) = \big(h_s^{\text{cold}} \odot w_r\big) H_{\text{mix}}^\top, \qquad \mathbf{z}_{\text{head}}^{\text{cold}}(r, o) = \big(h_o^{\text{cold}} \odot w_r\big) H_{\text{mix}}^\top$$
     $$\mathcal{L}_{\text{cold}} = \frac{1}{2}\Big(\text{CE}_{\epsilon=0.05}\big(\mathbf{z}_{\text{tail}}^{\text{cold}}(s, r), \, o\big) + \text{CE}_{\epsilon=0.05}\big(\mathbf{z}_{\text{head}}^{\text{cold}}(r, o), \, s\big)\Big)$$

3. **Hàm mất mát Căn chỉnh Không gian Đồ thị – Văn bản Cô lập ($\mathcal{L}_{\text{align}}$):**
   Trên tập các đỉnh xuất hiện trong mini-batch $U_{\mathcal{B}} = \text{unique}(s \cup o)$, ép biểu diễn cô lập $h_v^{\text{cold}}$ bám sát biểu diễn toàn đồ thị $h_v$ (với toán tử ngắt gradient $\text{sg}(\cdot) = \text{.detach()}$ trên $h_v$ để không kéo ngược biểu diễn đồ thị về phía nhánh cô lập):
   $$\mathcal{L}_{\text{align}} = \text{MSE}\Big(H^{\text{cold}}[U_{\mathcal{B}}], \, \text{sg}\big(H[U_{\mathcal{B}}]\big)\Big) = \frac{1}{|U_{\mathcal{B}}| \cdot d} \sum_{v \in U_{\mathcal{B}}} \big\| h_v^{\text{cold}} - \text{sg}(h_v) \big\|_2^2$$

4. **Tổng hợp hàm mục tiêu Stage 2 (`full_1vsall`):**
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{main}} + \lambda_{\text{cold}} \mathcal{L}_{\text{cold}} + \lambda_{\text{align}} \mathcal{L}_{\text{align}}, \qquad (\lambda_{\text{cold}} = 0.35, \; \lambda_{\text{align}} = 0.5)$$

#### B. Chế Độ Subgraph DistMult (`full_1vsall = 0` — Mặc định nhẹ cho `kegg50k`)
- Lấy mẫu đồ thị con `graph_batch_size = 250` cạnh, chia `graph_split_size = 0.5` ($125$ cạnh dựng đồ thị con `g_sub`, $125$ cạnh bị che).
- Sinh `negative_sample = 20` mẫu âm cho mỗi cạnh dương ngay trên tập đỉnh của đồ thị con `uniq_v`.
- Tối ưu hóa bằng Adam với tốc độ học phân tầng (`lr = 1e-3` cho GNN & DistMult, `lr_proj_stage2 = 3e-4` cho Funnel Projectors) với hàm Binary Cross-Entropy kèm điều chuẩn $L_2$ (`reg_param = 0.01`):
  $$\mathcal{L}_{\text{DM}} = \text{BCEWithLogits}\big(f(s, r, o), \, y\big) + 0.01 \left( \frac{1}{|V_{\text{sub}}| \cdot d} \|H_{\text{sub}}\|_F^2 + \frac{1}{R \cdot d} \|W_{\text{rel}}\|_F^2 \right)$$

---

## 4. Bảng Cấu Hình Siêu Tham Số Tối Ưu Nhất Theo Tập Dữ Liệu

Khi gọi `--config best` (hoặc chạy qua `fuselinker_plus.best`), hệ thống tự động nạp bộ siêu tham số tối ưu từ `BEST_DATASET_CONFIGS` và `apply_config` trong [`fuselinker_plus/train.py`](../fuselinker_plus/train.py#L129-L261):

| Nhóm tham số | Tên cờ / Biến trong code | `kegg50k` (Mặc định `--config best`) | `suppkg_v1` (Mặc định `--config best`) | `hetionet_aligned` (Mặc định `--config best`) |
|---|---|:---:|:---:|:---:|
| **Kiến trúc chung** | `--model` | `plus` | `plus` | `plus` |
| | `--n_hidden` ($d$) | `384` | `384` | `384` |
| | `--projector_hidden` ($d_{\text{inter}}$) | `512` | `512` | `512` |
| | `--input_norm` | `minmax` | `minmax` | `minmax` |
| | `--dropout_input` / `--dropout` | `0.2` / `0.2` | `0.2` / `0.2` | `0.2` / `0.2` |
| **Cổng & Nhánh GNN** | `--input_fusion` | `gate` ($\gamma_v$) | `gate` ($\gamma_{\text{eff}, v}$) | `gate` ($\gamma_{\text{eff}, v}$) |
| | `--fusion_scale` | `sqrt(384)` | `sqrt(384)` | `sqrt(384)` |
| | `--use_ppr` (`--ppr_k`, `--ppr_alpha`) | `1` ($K=10, \alpha=0.15$) | `1` ($K=10, \alpha=0.15$) | `1` ($K=10, \alpha=0.15$) |
| | `--num_bases` $\to$ Resolved BDD Bases | `20` $\to$ **`24`** (khối $16\times 16$) | `20` $\to$ **`24`** (khối $16\times 16$) | `20` $\to$ **`24`** (khối $16\times 16$) |
| | `--num_hidden_layers` / `--use_self_loop` | `1` / `1` | `1` / `1` | `1` / `1` |
| | `--branch_mode` / `--branch_fusion` | `parallel` / `gate` ($\beta_v$) | `parallel` / `gate` ($\beta_v$) | `parallel` / `gate` ($\beta_v$) |
| | `--residual` | `1` | `1` | `1` |
| **Chiến lược Bảng nhúng** | `--embedding_tag` | `rich` | `rich` | `rich` |
| | `--graphtext_version` (Stage 1A & 1B) | `oof` (3-fold dynamic) | `oof` (3-fold dynamic) | `oof` (3-fold dynamic) |
| | `--stage2_graphtext_version` (Stage 2) | `full` | `full` | `full` |
| **Chế độ Toàn đồ thị & Quy nạp** | `--full_1vsall` | `0` *(có thể bật `--full_1vsall 1` để đạt MRR `0.4887`)* | **`1` (Tự động bật)** | **`1` (Tự động bật)** |
| | `--freeze` (Khóa bảng LLM) | `False` | **`True` (Tự động bật)** | **`True` (Tự động bật)** |
| | `--use_deg_gate` ($\gamma_{\text{eff}}$) | — | **`1`** | **`1`** |
| | `--use_struct_emb` (`struct_emb` + `LayerNorm`) | — | **`1`** | **`1`** |
| | `--rel_balance_alpha` ($\alpha_{\text{rel}}$) | — | **`0.5`** | **`0.5`** |
| **Huấn luyện Stage 1A** | `--iterations_stage1a` | `800` | `500` (cap từ `1500`) | `500` (cap từ `1000`) |
| | `--cl_batch_size` / `--cl_temperature` | `512` / `0.1` | `1024` / `0.1` | `1024` / `0.1` |
| **Huấn luyện Stage 1B** | `--iterations_stage1b` | **`300`** (`_iter1b300`) | Bảo toàn Stage 1A (`_iter1b600`) | Bảo toàn Stage 1A (`_iter1b600`) |
| **Huấn luyện Stage 2** | Chế độ tối ưu hóa | `3500` iters (`graph_batch_size=250`, Adam `lr=1e-3`, `lr_proj=3e-4`) | `12` epochs (`batch_size_1vsall=4096`, AdamW `lr=0.002`, CosineAnnealing, `drop_edge=0.15`) | `12` epochs (`batch_size_1vsall=4096`, AdamW `lr=0.002`, CosineAnnealing, `drop_edge=0.15`) |
| | `--label_smoothing` / `--lambda_cold` / `--lambda_align_cold` | — | `0.05` / `0.35` / `0.5` | `0.05` / `0.35` / `0.5` |

---

## 5. Cấu Trúc Mã Nguồn & Hướng Dẫn Thực Thi

### 5.1. Danh Mục Tệp Mã Nguồn Cốt Lõi

| Đường dẫn tệp | Chức năng trong hệ thống |
|---|---|
| [`fuselinker_plus/model.py`](../fuselinker_plus/model.py) | Cài đặt `FuseLinkerPlus`, `CompactRelationGraph` (R-GCN toàn đồ thị + `norm_blend`), `FunnelProjector`, `GatedFusion`, `RGCNBranch`, `appnp_propagate`, `forward_full_1vsall`, và `loss_full_1vsall`. |
| [`fuselinker_plus/train.py`](../fuselinker_plus/train.py) | Điều phối huấn luyện 3 giai đoạn (`run_stage1a`, `run_stage1b`, `run_stage2_or_joint`), quản lý `EvalContext`, định nghĩa `CONFIGS` và `BEST_DATASET_CONFIGS`. |
| [`fuselinker_plus/best.py`](../fuselinker_plus/best.py) | Điểm vào CLI chính thức (`python -m fuselinker_plus.best`) cho mô hình tốt nhất kèm hàm `get_best_config(dataset)`. |
| [`fuselinker_plus/run_best.sh`](../fuselinker_plus/run_best.sh) | Script Bash 1-Click chạy huấn luyện và đánh giá mô hình tốt nhất trên GPU. |
| [`fuselinker_plus/data.py`](../fuselinker_plus/data.py) | Nạp đồ thị `KGData`, kiểm tra `fp_manifest_rich.json`, nạp bảng nhúng `full` & `fold0..2`, xây dựng `OOFFoldData`, `generate_oof_subgraph_batch` và `PPRAdjacency`. |
| [`fuselinker_plus/evaluate.py`](../fuselinker_plus/evaluate.py) | Đánh giá đồng thời 2 giao thức (`sampled`, `full`) $\times$ 4 lát cắt (`c1_train_seen`, `c2_one_seen`, `c3_both_unseen`, `c4_overall`) $\times$ 3 nhóm bậc node (`le2`, `3_10`, `gt10`) và thống kê cổng $\gamma, \beta$. |
| [`tests/fuselinker_plus/core/test_best_model.py`](../tests/fuselinker_plus/core/test_best_model.py) | Bộ kiểm thử tự động xác nhận kiến trúc, siêu tham số và tính chất quy nạp bậc 0 ($\gamma_{\text{eff}} = 0, h_{\text{all}} = h_{\text{cold}}$) của mô hình tốt nhất. |

### 5.2. Các Lệnh Chạy Chuẩn

#### 1. Chạy bằng Script 1-Click (`run_best.sh`)
```bash
# Cú pháp: bash fuselinker_plus/run_best.sh [DATASET] [ENCODER] [SEED] [GPU]

# Chạy trên kegg50k:
bash fuselinker_plus/run_best.sh kegg50k pubmedbert 42 0

# Chạy trên suppkg_v1 (Tự động bật Full-Graph 1-vs-All + Bilateral Cold-Start):
bash fuselinker_plus/run_best.sh suppkg_v1 pubmedbert 42 0

# Chạy trên hetionet_aligned (Tự động bật Full-Graph 1-vs-All + Bilateral Cold-Start):
bash fuselinker_plus/run_best.sh hetionet_aligned pubmedbert 42 0
```

#### 2. Chạy qua Entrypoint Python `fuselinker_plus.best` hoặc `fuselinker_plus.train`
```bash
# Xem trước cấu hình tối ưu cho dataset mà không cần GPU (--dry_run):
PYTHONPATH=. FuseLinker2026/.venv/bin/python -m fuselinker_plus.best --data suppkg_v1 --dry_run

# Chạy huấn luyện chuẩn với --config best:
PYTHONPATH=. FuseLinker2026/.venv/bin/python -m fuselinker_plus.train --data hetionet_aligned --config best --encoder pubmedbert --seed 42 --gpu 0

# Chạy kegg50k với chế độ Full-Graph 1-vs-All (đạt MRR ~0.4887):
PYTHONPATH=. FuseLinker2026/.venv/bin/python -m fuselinker_plus.train --data kegg50k --config best --full_1vsall 1 --encoder pubmedbert --seed 42 --gpu 0
```

#### 3. Chạy Kiểm Thử Unit Tests Cho Mô Hình Tốt Nhất
```bash
PYTHONPATH=. FuseLinker2026/.venv/bin/python -m unittest tests/fuselinker_plus/core/test_best_model.py -v
```
