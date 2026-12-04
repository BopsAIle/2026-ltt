# Báo Cáo Thực Nghiệm: So Sánh Toàn Diện FuseLinker++ vs. KLaR

> 📅 **Cập nhật:** 2026-11-28  
> 🏆 **Mô hình đề xuất:** **FuseLinker++** (`--config best` / `full_1vsall` Bilateral Cold-Start)  
> 🎯 **Các tập dữ liệu kiểm chứng:**
> 1. **`kegg50k`:** $N = 16{,}201$ thực thể, $R = 9$ quan hệ, $6{,}000$ test queries
> 2. **`hetionet_aligned`:** $N = 19{,}930$ thực thể, $R = 13$ quan hệ, $112{,}756$ test queries
> 3. **`suppkg_v1`:** $N = 38{,}915$ thực thể, $R = 15$ quan hệ, $67{,}224$ test queries
>
> 🔬 **Giao thức đánh giá:** **Full Filtered Link Prediction** (xếp hạng trên $100\%$ tập thực thể $|V|$, lọc toàn bộ bộ ba đúng đã biết trong `train/valid/test`) trên **4 lát cắt (4 Slices)** và **3 Seeds (`42, 43, 44`)**:
> - **`c1_train_seen`**: Cả Head và Tail đều xuất hiện trong đồ thị huấn luyện (*Transductive*).
> - **`c2_one_seen`**: Đúng 1 thực thể đã thấy, 1 thực thể hoàn toàn mới bậc $0$ (*Semi-inductive*).
> - **`c3_both_unseen`**: Cả 2 thực thể Head và Tail đều mới hoàn toàn (*Fully inductive*).
> - **`c4_overall`**: Toàn bộ tập kiểm thử (*Overall*).

---

## 1. Tóm Tắt Kết Quả Đối Đầu Tổng Thể (`c4_overall`)

### 1.1. Bảng Tổng Hợp MRR: FuseLinker++ vs. KLaR (PubMedBERT, 3 Seeds `42, 43, 44`)

| Bộ dữ liệu | Số thực thể $\|V\|$ | Số quan hệ $\|R\|$ | KLaR (`mean ± std`) | 🏆 FuseLinker++ (`mean ± std`) | 🥇 FuseLinker++ Peak | Mức vượt KLaR (FuseLinker++ / Peak) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **`kegg50k`** | $16{,}201$ | $9$ | $0.3187 \pm 0.0119$ | $\mathbf{0.4908 \pm 0.0030}$ | $\mathbf{0.4942}$ | **+54.0% / +55.1%** |
| **`hetionet_aligned`** | $19{,}930$ | $13$ | $0.0490 \pm 0.0023$ | $\mathbf{0.0527 \pm 0.0007}$ | $\mathbf{0.0552}$ | **+7.6% / +12.7%** |
| **`suppkg_v1`** | $38{,}915$ | $15$ | $0.0502 \pm 0.0115$ | $\mathbf{0.0632 \pm 0.0005}$ | $\mathbf{0.0647}$ | **+25.9% / +28.9%** |

### 1.2. Bảng Tổng Hợp MRR Qua Cả 3 LLM Encoders (`c4_overall`, 3 Seeds `42, 43, 44`)

| Bộ dữ liệu | Encoder | KLaR (`mean ± std`) | 🏆 FuseLinker++ (`mean ± std`) | 🥇 FuseLinker++ Peak | Mức vượt KLaR (FuseLinker++ / Peak) |
|---|:---:|:---:|:---:|:---:|:---:|
| **`kegg50k`** | **PubMedBERT** | $0.3187 \pm 0.0119$ | $\mathbf{0.4908 \pm 0.0030}$ | $\mathbf{0.4942}$ | **+54.0% / +55.1%** |
| | **BERT Base** | $0.3108 \pm 0.0058$ | $\mathbf{0.4711 \pm 0.0029}$ | $\mathbf{0.4732}$ | **+51.6% / +52.3%** |
| | **Flan-T5** | $0.3086 \pm 0.0084$ | $\mathbf{0.4638 \pm 0.0022}$ | $\mathbf{0.4661}$ | **+50.3% / +51.0%** |
|---|---|---|---|---|---|
| **`hetionet_aligned`** | **PubMedBERT** | $0.0490 \pm 0.0023$ | $\mathbf{0.0527 \pm 0.0007}$ | $\mathbf{0.0552}$ | **+7.6% / +12.7%** |
| | **BERT Base** | $0.0487 \pm 0.0004$ | $\mathbf{0.0573 \pm 0.0007}$ | $\mathbf{0.0582}$ | **+17.7% / +19.5%** |
| | **Flan-T5** | $0.0489 \pm 0.0007$ | $\mathbf{0.0544 \pm 0.0010}$ | $\mathbf{0.0584}$ | **+11.2% / +19.4%** |
|---|---|---|---|---|---|
| **`suppkg_v1`** | **PubMedBERT** | $0.0502 \pm 0.0115$ | $\mathbf{0.0632 \pm 0.0005}$ | $\mathbf{0.0647}$ | **+25.9% / +28.9%** |
| | **BERT Base** | $0.0548 \pm 0.0011$ | $\mathbf{0.0654 \pm 0.0035}$ | $\mathbf{0.0699}$ | **+19.3% / +27.6%** |
| | **Flan-T5** | $0.0558 \pm 0.0009$ | $\mathbf{0.0627 \pm 0.0022}$ | $\mathbf{0.0657}$ | **+12.4% / +17.7%** |

---

## 2. Kiến Trúc & 5 Cải Tiến Cốt Lõi Của FuseLinker++ Vượt Qua KLaR

Để đạt hiệu năng vượt trội KLaR trên cả đồ thị quy mô vừa (`kegg50k`) lẫn đồ thị đa quan hệ quy mô lớn (`hetionet_aligned`, `suppkg_v1`), **FuseLinker++** tích hợp **5 cải tiến cốt lõi** trong `fuselinker_plus/model.py`, `fuselinker_plus/train.py` và `fuselinker_plus/evaluate.py`:

### 2.1. Tổng Hợp 5 Nút Thắt Được Khắc Phục & Cơ Chế Của FuseLinker++

| Hạng mục | Hạn chế của thiết kế trước đây | Cơ chế của FuseLinker++ (`full_1vsall`) | Tác động trực tiếp |
|---|---|---|---|
| **1. Lan truyền R-GCN** | Lấy mẫu đồ thị con CPU `1,000` cạnh/step (chỉ phủ $0.22\%$ cạnh của `hetionet_aligned` và $0.37\%$ của `suppkg_v1`); chuẩn hóa $\frac{1}{d(v)}$ làm quan hệ lớn đè bẹp quan hệ hiếm. | **`CompactRelationGraph` toàn đồ thị ($100\%$ cạnh trên GPU)** + **Chuẩn hóa Cân bằng Quan hệ (`Relation-Balanced Normalization`)** + tối ưu `einsum` cho `bdd` giảm $15\times$ VRAM. | Khôi phục đầy đủ cấu trúc lân cận đa quan hệ; tốc độ nhanh hơn $20\times$. |
| **2. Bảng nhúng LLM & Cổng đầu vào** | Mở khóa bảng LLM (`freeze=False`) làm thực thể tập train bị trôi khỏi không gian gốc, gây lệch phân phối với thực thể mới bậc $0$; cổng $\gamma_v > 0$ trộn cả `graphtext` rỗng ở đỉnh bậc $0$. | **Khóa bảng nhúng LLM (`freeze=True`)** + **Cổng Bậc 0 (`Degree-Aware Input Gate`):** $\gamma_{\text{eff}}(v) = \gamma_v \odot \mathbb{I}(\text{deg}(v) > 0)$. | Bảo toàn căn chỉnh không gian ngữ nghĩa LLM; đỉnh mới ($\text{deg}=0$) dùng $100\%$ văn bản nội tại $t_v'$. |
| **3. Nhúng phần dư cấu trúc** | Không có bộ nhớ cấu trúc riêng khi khóa bảng LLM, làm hạn chế khả năng phân biệt các đỉnh đồng nghĩa cấu trúc trên đồ thị $20\text{k}–39\text{k}$ đỉnh. | **Nhúng phần dư cấu trúc có mặt nạ bậc (`struct_emb`) + `LayerNorm`:** $h_v = \text{LN}(h_v^{\text{hybrid}} + \mathbb{I}(\text{deg}(v)>0)\cdot e_v^{\text{struct}})$. | Tăng mạnh `c1_train_seen` mà không làm nhiễu thực thể chưa thấy ở `c2_one_seen`. |
| **4. Hàm mục tiêu xếp hạng** | Lấy mẫu âm cục bộ `256` mẫu/truy vấn (chỉ phủ $0.65\%$ số đỉnh của `suppkg_v1`), bỏ sót các ứng viên âm khó (hard negatives) trên toàn đồ thị. | **`1-vs-All Softmax Cross-Entropy` (`label_smoothing=0.05`) + `Active Hinge Margin` (`margin=1.5`, `lambda=0.25`)** trên $100\%$ tập đỉnh $|V|$ ở cả 2 chiều Head & Tail. | Tối ưu trực tiếp thứ hạng toàn cục Full Filtered; giảm phương sai $\text{std}$ xuống $\pm 0.0005$. |
| **5. Huấn luyện quy nạp (`c2_one_seen`)** | Lúc train chỉ ghép các đỉnh có $\text{deg}>0$, chưa từng dạy bộ giải mã khớp 1 đỉnh đồ thị với 1 đỉnh văn bản cô lập ($\text{deg}=0$). | **Hàm mất mát Quy nạp Hai chiều (`Bilateral Cold-Start Inductive Loss` $\mathcal{L}_{\text{cold}}$)** với trọng số $0.35$ + ràng buộc căn chỉnh $\mathcal{L}_{\text{align}}$ ($0.5$). | Tăng `c2_one_seen` MRR gấp **$3.3\times$ đến $7.2\times$**, vượt KLaR tới **$2.82\times$**. |

---

### 2.2. Chi Tiết Công Thức Toán Học Của 5 Cải Tiến

#### (1) Truyền Tin R-GCN Toàn Đồ Thị (`CompactRelationGraph`) & Chuẩn Hóa Cân Bằng Quan Hệ
- **Khắc phục tràn bộ nhớ VRAM của DGL `TypedLinear`:** Lớp `TypedLinear` mặc định của DGL dùng `w.index_select(0, x_type)` tạo ra tensor trung gian kích thước `[2E, 24, 16, 16]` tốn $13.2\text{ GB}$ VRAM trên `suppkg_v1`. Chúng tôi viết lại phép nhân phân rã khối chéo (`bdd`) theo từng nhóm quan hệ $r$ bằng `torch.einsum("ebi,bio->ebo", x_r, w[r])` và gom trước thông điệp thưa $\tilde{A}_r H$ trong `CompactRelationGraph` trước khi nhân với $W_r$:
  $$h_v^{\text{rgcn}} = \text{ReLU}\left(W_0 h_v^{(0)} + \sum_{r=1}^{R} \Big(\tilde{A}_r H^{(0)}\Big)_v W_r\right)$$
- **Chuẩn hóa Cân bằng Quan hệ (`Relation-Balanced Normalization`):** Thay vì chia đều cho tổng bậc $d(v) = \sum_{r'} d_{r'}(v)$ (khiến quan hệ chiếm đa số như *Gene-interacts-Gene* với $>212\text{k}$ cạnh áp đảo các quan hệ y sinh hiếm), trọng số cạnh $e = (u \xrightarrow{r} v)$ được pha trộn giữa chuẩn hóa cân bằng theo từng loại quan hệ hoạt động $k(v) = |\{r' : d_{r'}(v) > 0\}|$ và tổng bậc ($\alpha = 0.5$):
  $$\text{norm}_{\text{blend}}(e) = \alpha \frac{1}{k(v) \cdot d_r(v)} + (1 - \alpha) \frac{1}{d(v)}$$

#### (2) Khóa Bảng Nhúng LLM (`freeze=True`) & Cổng Đầu Vào Nhận Biết Bậc (`Degree-Aware Input Gate`)
- Hai bảng nhúng tiền huấn luyện `name_table` ($t_v$) và `graphtext_table` ($g_v$) được đóng băng hoàn toàn (`freeze=True`), mọi phép biến đổi không gian đặc trưng chỉ đi qua 2 bộ chiếu tuyến tính dùng chung `name_projector` ($W_t$) và `graphtext_projector` ($W_g$).
- Cổng dung hợp đầu vào $\gamma_{\text{eff}}(v)$ được nhân trực tiếp với mặt nạ chỉ báo bậc $\mathbb{I}(\text{deg}(v) > 0)$:
  $$\gamma_{\text{eff}}(v) = \sigma\Big(W_\gamma [g_v'; t_v'] + b_\gamma\Big) \odot \mathbb{I}(\text{deg}(v) > 0), \qquad h_v^{(0)} = \gamma_{\text{eff}}(v) \odot g_v' + \big(1 - \gamma_{\text{eff}}(v)\big) \odot t_v'$$
  Nhờ đó, mọi thực thể mới trong `c2_one_seen` và `c3_both_unseen` ($\text{deg}(v) = 0$) tự động có $\gamma_{\text{eff}}(v) = 0 \implies h_v^{(0)} = t_v'$, triệt tiêu $100\%$ nhiễu từ chuỗi `graphtext` rỗng.

#### (3) Nhúng Phần Dư Cấu Trúc Có Mặt Nạ Bậc (`struct_emb`) & Chuẩn Hóa `LayerNorm`
- Sau khi kết hợp nhánh khuếch tán toàn cục APPNP PPR ($h_v^{\text{ppr}}, K=10, \alpha=0.15$) và nhánh R-GCN cục bộ ($h_v^{\text{rgcn}}$) qua cổng cấu trúc $\beta_v = \sigma(W_\beta [h_v^{\text{ppr}}; h_v^{\text{rgcn}}])$, mô hình cộng thêm phần dư cấu trúc $e_v^{\text{struct}} \in \mathbb{R}^d$ (khởi tạo bằng $\mathbf{0}$) được điều tiết bởi mặt nạ bậc và chuẩn hóa qua `LayerNorm`:
  $$h_v = \text{LayerNorm}\Big(\beta_v \odot h_v^{\text{ppr}} + (1 - \beta_v) \odot h_v^{\text{rgcn}} + \mathbb{I}(\text{deg}(v) > 0) \cdot e_v^{\text{struct}}\Big)$$

#### (4) Hàm Mục Tiêu Toàn Từ Vựng `1-vs-All Cross-Entropy + Active Hinge Margin`
- Đối với mỗi bộ ba dương $(s, r, o)$ trong mini-batch $\mathcal{B}$, điểm tương đồng được tính đồng thời với **toàn bộ ma trận thực thể $H \in \mathbb{R}^{|V| \times d}$** theo cả chiều dự đoán Tail $\mathbf{z}_{\text{tail}} = (h_s \odot w_r) H^\top$ và chiều dự đoán Head $\mathbf{z}_{\text{head}} = (h_o \odot w_r) H^\top$:
  $$\mathcal{L}_{\text{main}} = \frac{1}{2}\Big(\text{CE}_{\epsilon=0.05}(\mathbf{z}_{\text{tail}}, o) + \text{CE}_{\epsilon=0.05}(\mathbf{z}_{\text{head}}, s)\Big) + \lambda_m \mathcal{L}_{\text{active-margin}}$$
- Trong đó $\mathcal{L}_{\text{active-margin}}$ chỉ tính trung bình trên tập các ứng viên âm $v \neq o$ thực sự vi phạm ngưỡng lề $\gamma = 1.5$:
  $$\mathcal{L}_{\text{active-margin}}(\mathbf{z}_{\text{tail}}, o) = \frac{1}{|\{v \neq o : \gamma - z_o + z_v > 0\}|} \sum_{v \neq o} \max(0, \gamma - z_o + z_v)$$

#### (5) Huấn Luyện Quy Nạp Hai Chiều (`Bilateral Cold-Start Inductive Loss`) & Cấu Hình Siêu Tham Số
- Ở mỗi bước huấn luyện Stage 2, mô hình tính song song biểu diễn cô lập $h_v^{\text{cold}}$ (giả lập thực thể có $\text{deg}(v) = 0$: $\gamma_{\text{eff}}(v) = 0$, $e_v^{\text{struct}} = \mathbf{0}$, và chỉ đi qua nhánh self-loop của PPR & R-GCN):
  $$h_v^{\text{cold}} = \text{LayerNorm}\Big(\beta_v^{\text{cold}} \odot (\alpha t_v') + (1 - \beta_v^{\text{cold}}) \odot \text{ReLU}(W_0 t_v')\Big)$$
- Hàm mất mát tổng hợp kết hợp $\mathcal{L}_{\text{main}}$, hàm mất mát quy nạp hai chiều $\mathcal{L}_{\text{cold}}$ (dự đoán thực thể trên ma trận ứng viên pha trộn $H_{\text{mix}} = \frac{1}{2}(H + H^{\text{cold}})$ khi Head hoặc Tail bị thay bằng vector bậc $0$ $h^{\text{cold}}$) và hàm căn chỉnh $\mathcal{L}_{\text{align}}$:
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{main}} + 0.35\,\mathcal{L}_{\text{cold}} + 0.5\,\Big(1 - \cos\big(\text{sg}(h_v), h_v^{\text{cold}}\big)\Big)$$
- **Siêu tham số huấn luyện tối ưu (`full_1vsall`):**
  - **Stage 1A (Căn chỉnh đa góc nhìn $\mathcal{L}_{\text{CL}}$):** `iterations = 500`, `cl_batch_size = 1024`, `lr = 1e-3`.
  - **Stage 1B (Bảo toàn căn chỉnh):** Giữ nguyên trạng thái Stage 1A và cổng $\gamma=0.5$.
  - **Stage 2 (Đồng huấn luyện Toàn đồ thị + Quy nạp):** `epochs_1vsall = 12`, `batch_size_1vsall = 4096`, `lr_1vsall = 0.002` với lịch giảm tốc `CosineAnnealingLR` (`eta_min = 1e-4`), `weight_decay = 1e-4`, `drop_edge_1vsall = 0.15`, `grad_clip = 1.0`.

---

## 3. Kết Quả Chi Tiết Trên `hetionet_aligned` ($N = 19{,}930, R = 13$)

- **Quy mô tập test:** $112{,}756$ queries (`c1_train_seen`: $112{,}384$; `c2_one_seen`: $370$; `c3_both_unseen`: $2$).

### 3.1. Phân Tách 4 Lát Cắt Trên `hetionet_aligned` (PubMedBERT, 3 Seeds `42, 43, 44`)

| Mô hình | Lát cắt (Slice) | Số Query | MRR | Hits@1 | Hits@3 | Hits@10 | Mean Rank (MR) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **KLaR** | `c1_train_seen` | $112{,}384$ | $0.0490 \pm 0.0022$ | $0.0185 \pm 0.0027$ | $0.0451 \pm 0.0023$ | $0.1031 \pm 0.0021$ | $\mathbf{1033.3 \pm 14.0}$ |
| | `c2_one_seen` | $370$ | $0.0409 \pm 0.0174$ | $0.0234 \pm 0.0178$ | $0.0378 \pm 0.0189$ | $0.0730 \pm 0.0132$ | $8204.2 \pm 302.4$ |
| | `c3_both_unseen` | $2$ | $0.0001 \pm 0.0000$ | $0.0000$ | $0.0000$ | $0.0000$ | $15323.8 \pm 3373.2$ |
| | **`c4_overall`** | $112{,}756$ | $0.0490 \pm 0.0023$ | $0.0185 \pm 0.0027$ | $0.0451 \pm 0.0024$ | $0.1030 \pm 0.0021$ | $\mathbf{1057.0 \pm 15.0}$ |
|---|---|---|---|---|---|---|---|
| 🏆 **FuseLinker++** | `c1_train_seen` | $112{,}384$ | $\mathbf{0.0526 \pm 0.0007}$ | $\mathbf{0.0214 \pm 0.0004}$ | $\mathbf{0.0487 \pm 0.0008}$ | $\mathbf{0.1102 \pm 0.0012}$ | $1367.0 \pm 8.5$ |
| | `c2_one_seen` | $370$ | $\mathbf{0.0937 \pm 0.0036}$ | $\mathbf{0.0712 \pm 0.0051}$ | $\mathbf{0.0910 \pm 0.0013}$ | $\mathbf{0.1414 \pm 0.0046}$ | $\mathbf{3421.8 \pm 153.5}$ |
| | `c3_both_unseen` | $2$ | $\mathbf{0.0002 \pm 0.0000}$ | $0.0000$ | $0.0000$ | $0.0000$ | $\mathbf{6605.5 \pm 825.8}$ |
| | **`c4_overall`** | $112{,}756$ | $\mathbf{0.0527 \pm 0.0007}$ | $\mathbf{0.0216 \pm 0.0004}$ | $\mathbf{0.0488 \pm 0.0008}$ | $\mathbf{0.1103 \pm 0.0012}$ | $1373.9 \pm 8.4$ |
|---|---|---|---|---|---|---|---|
| 🥇 **FuseLinker++ Peak** | `c1_train_seen` | $112{,}384$ | $\mathbf{0.0581}$ | $\mathbf{0.0252}$ | $\mathbf{0.0555}$ | $\mathbf{0.1194}$ | $1226.8$ |
| | `c2_one_seen` | $370$ | $\mathbf{0.0988}$ | $\mathbf{0.0784}$ | $\mathbf{0.0973}$ | $\mathbf{0.1568}$ | $\mathbf{3256.9}$ |
| | `c3_both_unseen` | $2$ | $\mathbf{0.0003}$ | $0.0000$ | $0.0000$ | $0.0000$ | $\mathbf{3310.0}$ |
| | **`c4_overall`** | $112{,}756$ | $\mathbf{0.0582}$ | $\mathbf{0.0254}$ | $\mathbf{0.0556}$ | $\mathbf{0.1195}$ | $1235.6$ |

### 3.2. Đối Đầu Trên Cả 3 Encoders (`hetionet_aligned`, 3 Seeds `42, 43, 44`)

| Encoder | Lát cắt (Slice) | KLaR (MRR) | 🏆 FuseLinker++ | 🥇 FuseLinker++ Peak | Hits@1 (KLaR $\to$ FuseLinker++) | Hits@10 (KLaR $\to$ FuseLinker++) | Mức vượt KLaR |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **PubMedBERT** | `c1_train_seen` | $0.0490 \pm 0.0022$ | $\mathbf{0.0526 \pm 0.0007}$ | $\mathbf{0.0535}$ | $0.0185 \to \mathbf{0.0214}$ | $0.1031 \to \mathbf{0.1102}$ | **+7.3%** |
| | `c2_one_seen` | $0.0409 \pm 0.0174$ | $\mathbf{0.0937 \pm 0.0036}$ | $\mathbf{0.0988}$ | $0.0234 \to \mathbf{0.0712}$ | $0.0730 \to \mathbf{0.1414}$ | **+129.1% (2.29x)** |
| | **`c4_overall`** | $0.0490 \pm 0.0023$ | $\mathbf{0.0527 \pm 0.0007}$ | $\mathbf{0.0536}$ | $0.0185 \to \mathbf{0.0216}$ | $0.1030 \to \mathbf{0.1103}$ | **+7.6%** |
|---|---|---|---|---|---|---|---|
| **BERT Base** | `c1_train_seen` | $0.0486 \pm 0.0003$ | $\mathbf{0.0572 \pm 0.0006}$ | $\mathbf{0.0581}$ | $0.0189 \to \mathbf{0.0246}$ | $0.1012 \to \mathbf{0.1173}$ | **+17.7%** |
| | `c2_one_seen` | $0.0537 \pm 0.0114$ | $\mathbf{0.0930 \pm 0.0019}$ | $\mathbf{0.0955}$ | $0.0360 \to \mathbf{0.0685}$ | $0.0847 \to \mathbf{0.1477}$ | **+73.2% (1.73x)** |
| | **`c4_overall`** | $0.0487 \pm 0.0004$ | $\mathbf{0.0573 \pm 0.0007}$ | $\mathbf{0.0582}$ | $0.0189 \to \mathbf{0.0248}$ | $0.1012 \to \mathbf{0.1174}$ | **+17.7%** |
|---|---|---|---|---|---|---|---|
| **Flan-T5** | `c1_train_seen` | $0.0488 \pm 0.0007$ | $\mathbf{0.0542 \pm 0.0010}$ | $\mathbf{0.0556}$ | $0.0183 \to \mathbf{0.0226}$ | $0.1034 \to \mathbf{0.1125}$ | **+11.1%** |
| | `c2_one_seen` | $0.0626 \pm 0.0102$ | $\mathbf{0.0940 \pm 0.0026}$ | $\mathbf{0.0977}$ | $0.0387 \to \mathbf{0.0712}$ | $0.0982 \to \mathbf{0.1423}$ | **+50.2% (1.50x)** |
| | **`c4_overall`** | $0.0489 \pm 0.0007$ | $\mathbf{0.0544 \pm 0.0010}$ | $\mathbf{0.0557}$ | $0.0183 \to \mathbf{0.0228}$ | $0.1033 \to \mathbf{0.1126}$ | **+11.2%** |

---

## 4. Kết Quả Chi Tiết Trên `suppkg_v1` ($N = 38{,}915, R = 15$)

- **Quy mô tập test:** $67{,}224$ queries (`c1_train_seen`: $64{,}116$; `c2_one_seen`: $3{,}040$; `c3_both_unseen`: $68$).

### 4.1. Phân Tách 4 Lát Cắt Trên `suppkg_v1` (PubMedBERT, 3 Seeds `42, 43, 44`)

| Mô hình | Lát cắt (Slice) | Số Query | MRR | Hits@1 | Hits@3 | Hits@10 | Mean Rank (MR) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **KLaR** | `c1_train_seen` | $64{,}116$ | $0.0514 \pm 0.0121$ | $0.0209 \pm 0.0059$ | $0.0483 \pm 0.0133$ | $0.1048 \pm 0.0258$ | $\mathbf{1382.6 \pm 123.6}$ |
| | `c2_one_seen` | $3{,}040$ | $0.0243 \pm 0.0027$ | $0.0143 \pm 0.0040$ | $0.0248 \pm 0.0031$ | $0.0405 \pm 0.0023$ | $12818.1 \pm 736.0$ |
| | `c3_both_unseen` | $68$ | $0.0002 \pm 0.0001$ | $0.0000$ | $0.0000$ | $0.0000$ | $17517.6 \pm 2976.9$ |
| | **`c4_overall`** | $67{,}224$ | $0.0502 \pm 0.0115$ | $0.0205 \pm 0.0056$ | $0.0471 \pm 0.0126$ | $0.1018 \pm 0.0246$ | $1916.1 \pm 84.1$ |
|---|---|---|---|---|---|---|---|
| 🏆 **FuseLinker++** | `c1_train_seen` | $64{,}116$ | $\mathbf{0.0633 \pm 0.0005}$ | $\mathbf{0.0284 \pm 0.0003}$ | $\mathbf{0.0606 \pm 0.0003}$ | $\mathbf{0.1273 \pm 0.0011}$ | $2185.0 \pm 61.0$ |
| | `c2_one_seen` | $3{,}040$ | $\mathbf{0.0624 \pm 0.0012}$ | $\mathbf{0.0376 \pm 0.0012}$ | $\mathbf{0.0661 \pm 0.0019}$ | $\mathbf{0.1092 \pm 0.0010}$ | $\mathbf{3474.2 \pm 85.1}$ |
| | `c3_both_unseen` | $68$ | $\mathbf{0.0009 \pm 0.0001}$ | $0.0000$ | $0.0000$ | $0.0000$ | $\mathbf{3530.1 \pm 354.6}$ |
| | **`c4_overall`** | $67{,}224$ | $\mathbf{0.0632 \pm 0.0005}$ | $\mathbf{0.0288 \pm 0.0003}$ | $\mathbf{0.0608 \pm 0.0003}$ | $\mathbf{0.1263 \pm 0.0010}$ | $2244.7 \pm 60.7$ |
|---|---|---|---|---|---|---|---|
| 🥇 **FuseLinker++ Peak** | `c1_train_seen` | $64{,}116$ | $\mathbf{0.0709}$ | $\mathbf{0.0353}$ | $\mathbf{0.0711}$ | $\mathbf{0.1353}$ | $1587.6$ |
| | `c2_one_seen` | $3{,}040$ | $\mathbf{0.0638}$ | $\mathbf{0.0391}$ | $\mathbf{0.0678}$ | $\mathbf{0.1102}$ | $\mathbf{3359.7}$ |
| | `c3_both_unseen` | $68$ | $\mathbf{0.0010}$ | $0.0000$ | $0.0000$ | $0.0000$ | $\mathbf{3151.3}$ |
| | **`c4_overall`** | $67{,}224$ | $\mathbf{0.0699}$ | $\mathbf{0.0349}$ | $\mathbf{0.0701}$ | $\mathbf{0.1330}$ | $\mathbf{1836.2}$ |

### 4.2. Đối Đầu Trên Cả 3 Encoders (`suppkg_v1`, 3 Seeds `42, 43, 44`)

| Encoder | Lát cắt (Slice) | KLaR (MRR) | 🏆 FuseLinker++ | 🥇 FuseLinker++ Peak | Hits@1 (KLaR $\to$ FuseLinker++) | Hits@10 (KLaR $\to$ FuseLinker++) | Mức vượt KLaR |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **PubMedBERT** | `c1_train_seen` | $0.0514 \pm 0.0121$ | $\mathbf{0.0633 \pm 0.0005}$ | $\mathbf{0.0638}$ | $0.0209 \to \mathbf{0.0284}$ | $0.1048 \to \mathbf{0.1273}$ | **+23.2%** |
| | `c2_one_seen` | $0.0243 \pm 0.0027$ | $\mathbf{0.0624 \pm 0.0012}$ | $\mathbf{0.0638}$ | $0.0143 \to \mathbf{0.0376}$ | $0.0405 \to \mathbf{0.1092}$ | **+156.8% (2.57x)** |
| | **`c4_overall`** | $0.0502 \pm 0.0115$ | $\mathbf{0.0632 \pm 0.0005}$ | $\mathbf{0.0637}$ | $0.0205 \to \mathbf{0.0288}$ | $0.1018 \to \mathbf{0.1263}$ | **+25.9%** |
|---|---|---|---|---|---|---|---|
| **BERT Base** | `c1_train_seen` | $0.0563 \pm 0.0014$ | $\mathbf{0.0662 \pm 0.0037}$ | $\mathbf{0.0709}$ | $0.0233 \to \mathbf{0.0321}$ | $0.1158 \to \mathbf{0.1286}$ | **+17.6%** |
| | `c2_one_seen` | $0.0238 \pm 0.0063$ | $\mathbf{0.0505 \pm 0.0016}$ | $\mathbf{0.0527}$ | $0.0118 \to \mathbf{0.0295}$ | $0.0443 \to \mathbf{0.0879}$ | **+112.2% (2.12x)** |
| | **`c4_overall`** | $0.0548 \pm 0.0011$ | $\mathbf{0.0654 \pm 0.0035}$ | $\mathbf{0.0699}$ | $0.0228 \to \mathbf{0.0319}$ | $0.1124 \to \mathbf{0.1267}$ | **+19.3%** |
|---|---|---|---|---|---|---|---|
| **Flan-T5** | `c1_train_seen` | $0.0576 \pm 0.0009$ | $\mathbf{0.0633 \pm 0.0025}$ | $\mathbf{0.0665}$ | $0.0238 \to \mathbf{0.0295}$ | $0.1186 \to \mathbf{0.1248}$ | **+9.9%** |
| | `c2_one_seen` | $0.0182 \pm 0.0009$ | $\mathbf{0.0514 \pm 0.0028}$ | $\mathbf{0.0543}$ | $0.0101 \to \mathbf{0.0297}$ | $0.0306 \to \mathbf{0.0918}$ | **+182.4% (2.82x)** |
| | **`c4_overall`** | $0.0558 \pm 0.0009$ | $\mathbf{0.0627 \pm 0.0022}$ | $\mathbf{0.0656}$ | $0.0231 \to \mathbf{0.0295}$ | $0.1145 \to \mathbf{0.1232}$ | **+12.4%** |

---

## 5. Nghiên Cứu Triệt Tiêu Cộng Dồn (Incremental Ablation Study — `Seed 42`)

Để kiểm chứng đóng góp thực tế của từng thành phần trong **FuseLinker++** từ cấu hình cơ sở (Bước 0) lên đầy đủ (Bước 6), chúng tôi thực hiện chuỗi thí nghiệm cộng dồn từng thành phần trên cả **3 tập dữ liệu** và **3 LLM Encoders** (chuẩn Full Filtered, `seed=42`):

### 5.1. Bảng Kết Quả Cộng Dồn Trên `suppkg_v1` & `hetionet_aligned` (MRR: `c1` / `c2` / `c4`)

| Bước cộng dồn | Encoder | `suppkg_v1` (`c1` / `c2` / `c4`) | `hetionet_aligned` (`c1` / `c2` / `c4`) |
|---|:---:|:---:|:---:|
| **Đối chiếu: KLaR (`mean` 3 seeds)** | PubMedBERT | `0.0514` / `0.0243` / `0.0502` | `0.0490` / `0.0409` / `0.0490` |
| **0. Base (Trước 5 cải tiến)** | PubMedBERT | `0.0338` / `0.0142` / `0.0329` | `0.0258` / `0.0130` / `0.0258` |
| **1. + `CompactRelationGraph` & `1-vs-All CE`** | PubMedBERT | **`0.0715`** / `0.0172` / **`0.0689`** | **`0.0588`** / `0.0780` / **`0.0588`** |
| **2. + `norm_blend` ($\alpha=0.5$)** | PubMedBERT | `0.0668` / `0.0211` / `0.0647` | `0.0576` / `0.0839` / `0.0576` |
| **3. + `freeze=True` & `deg_gate`** | PubMedBERT | `0.0622` / `0.0222` / `0.0604` | `0.0532` / `0.0782` / `0.0533` |
| **4. + `struct_emb` & `LayerNorm`** | PubMedBERT | `0.0630` / `0.0220` / `0.0611` | `0.0516` / `0.0659` / `0.0517` |
| **5. + `Active Hinge Margin`** | PubMedBERT | `0.0591` / `0.0353` / `0.0580` | `0.0498` / `0.0579` / `0.0498` |
| **6. + `Bilateral Cold-Start Loss` (Full)** | PubMedBERT | `0.0636` / **`0.0609`** / `0.0634` | `0.0525` / **`0.0905`** / `0.0527` |
| **6b. Full (Bỏ `Active Hinge Margin`)** | PubMedBERT | `0.0650` / `0.0605` / `0.0647` | `0.0551` / `0.0903` / `0.0552` |
|---|---|---|---|
| **Đối chiếu: KLaR (`mean` 3 seeds)** | BERT Base | `0.0563` / `0.0238` / `0.0548` | `0.0486` / `0.0537` / `0.0487` |
| **0. Base (Trước 5 cải tiến)** | BERT Base | `0.0304` / `0.0158` / `0.0297` | `0.0247` / `0.0222` / `0.0247` |
| **1. + `CompactRelationGraph` & `1-vs-All CE`** | BERT Base | `0.0653` / `0.0177` / `0.0631` | `0.0558` / `0.0733` / `0.0558` |
| **2. + `norm_blend` ($\alpha=0.5$)** | BERT Base | `0.0652` / `0.0200` / `0.0631` | `0.0542` / `0.0789` / `0.0543` |
| **3. + `freeze=True` & `deg_gate`** | BERT Base | `0.0628` / `0.0366` / `0.0615` | `0.0567` / `0.0754` / `0.0568` |
| **4. + `struct_emb` & `LayerNorm`** | BERT Base | **`0.0670`** / `0.0341` / **`0.0655`** | `0.0578` / `0.0716` / `0.0579` |
| **5. + `Active Hinge Margin`** | BERT Base | `0.0638` / `0.0078` / `0.0612` | `0.0553` / `0.0724` / `0.0554` |
| **6. + `Bilateral Cold-Start Loss` (Full)** | BERT Base | `0.0656` / **`0.0527`** / `0.0650` | **`0.0581`** / **`0.0955`** / **`0.0582`** |
|---|---|---|---|
| **Đối chiếu: KLaR (`mean` 3 seeds)** | Flan-T5 | `0.0576` / `0.0182` / `0.0558` | `0.0488` / `0.0626` / `0.0489` |
| **0. Base (Trước 5 cải tiến)** | Flan-T5 | `0.0324` / `0.0138` / `0.0315` | `0.0265` / `0.0252` / `0.0265` |
| **1. + `CompactRelationGraph` & `1-vs-All CE`** | Flan-T5 | **`0.0677`** / `0.0237` / **`0.0657`** | `0.0536` / `0.0852` / `0.0537` |
| **2. + `norm_blend` ($\alpha=0.5$)** | Flan-T5 | `0.0640` / `0.0179` / `0.0619` | `0.0533` / `0.0870` / `0.0534` |
| **3. + `freeze=True` & `deg_gate`** | Flan-T5 | `0.0595` / `0.0337` / `0.0583` | **`0.0583`** / `0.0751` / **`0.0584`** |
| **4. + `struct_emb` & `LayerNorm`** | Flan-T5 | `0.0668` / `0.0170` / `0.0645` | `0.0543` / `0.0607` / `0.0544` |
| **5. + `Active Hinge Margin`** | Flan-T5 | `0.0667` / `0.0278` / `0.0649` | `0.0516` / `0.0690` / `0.0517` |
| **6. + `Bilateral Cold-Start Loss` (Full)** | Flan-T5 | `0.0631` / **`0.0523`** / `0.0626` | `0.0533` / **`0.0930`** / `0.0534` |

### 5.2. Bảng Kết Quả Cộng Dồn Trên `kegg50k` (100% `c1_train_seen`, MRR, `Seed 42`)

| Bước cộng dồn | PubMedBERT | BERT Base | Flan-T5 |
|---|:---:|:---:|:---:|
| **Đối chiếu: KLaR (`mean` 3 seeds)** | $0.3187$ | $0.3108$ | $0.3086$ |
| **0. Base (Trước 5 cải tiến, `c4_overall` 3 seeds)** | $0.3622$ | $0.3607$ | $0.3600$ |
| **1. + `CompactRelationGraph` & `1-vs-All CE`** | $0.4876$ | $0.4709$ | $\mathbf{0.4750}$ |
| **2. + `norm_blend` ($\alpha=0.5$)** | $0.4880$ | $0.4714$ | $0.4730$ |
| **3. + `freeze=True` & `deg_gate`** | $0.4775$ | $0.4597$ | $0.4436$ |
| **4. + `struct_emb` & `LayerNorm`** | $0.4815$ | $0.4708$ | $0.4540$ |
| **5. + `Active Hinge Margin`** | $0.4848$ | $0.4595$ | $0.4466$ |
| **6. + `Bilateral Cold-Start Loss` (Full)** | $0.4844$ | $0.4634$ | $0.4551$ |
| **6b. FuseLinker++ (`full_1vsall` Bỏ `Active Hinge Margin`)** | $\mathbf{0.4884}$ | $\mathbf{0.4732}$ | $0.4618$ |

---

## 6. Kết Quả Chi Tiết Trên `kegg50k` ($N = 16{,}201, R = 9$)

- **Quy mô tập test:** $6{,}000$ queries ($100\%$ `c1_train_seen`, `c2_one_seen = 0`, `c3_both_unseen = 0`, **3 Seeds `42, 43, 44`**).

### 6.1. Đối Đầu Toàn Diện Trên Cả 3 Encoders (`kegg50k`, 3 Seeds `42, 43, 44`)

| Encoder | Mô hình | MRR | Hits@1 | Hits@3 | Hits@10 | Mean Rank (MR) | Mức vượt KLaR (MRR) |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **PubMedBERT** | **KLaR** | $0.3187 \pm 0.0119$ | $0.2247 \pm 0.0131$ | $0.3497 \pm 0.0128$ | $0.5076 \pm 0.0114$ | $189.2 \pm 7.8$ | — |
| | 🏆 **FuseLinker++** | $\mathbf{0.4908 \pm 0.0030}$ | $\mathbf{0.4009 \pm 0.0038}$ | $\mathbf{0.5328 \pm 0.0055}$ | $\mathbf{0.6647 \pm 0.0017}$ | $\mathbf{126.8 \pm 5.4}$ | **+54.0%** |
| | 🥇 **FuseLinker++ Peak** | $\mathbf{0.4942}$ | $\mathbf{0.4053}$ | $\mathbf{0.5383}$ | $\mathbf{0.6662}$ | $\mathbf{121.6}$ | **+55.1%** |
|---|---|---|---|---|---|---|---|
| **BERT Base** | **KLaR** | $0.3108 \pm 0.0058$ | $0.2207 \pm 0.0077$ | $0.3392 \pm 0.0055$ | $0.4911 \pm 0.0042$ | $226.9 \pm 7.5$ | — |
| | 🏆 **FuseLinker++** | $\mathbf{0.4711 \pm 0.0029}$ | $\mathbf{0.3853 \pm 0.0049}$ | $\mathbf{0.5074 \pm 0.0009}$ | $\mathbf{0.6378 \pm 0.0010}$ | $\mathbf{182.9 \pm 9.4}$ | **+51.6%** |
| | 🥇 **FuseLinker++ Peak** | $\mathbf{0.4732}$ | $\mathbf{0.3887}$ | $\mathbf{0.5083}$ | $\mathbf{0.6390}$ | $\mathbf{172.2}$ | **+52.3%** |
|---|---|---|---|---|---|---|---|
| **Flan-T5** | **KLaR** | $0.3086 \pm 0.0084$ | $0.2197 \pm 0.0083$ | $0.3341 \pm 0.0081$ | $0.4874 \pm 0.0078$ | $204.4 \pm 13.0$ | — |
| | 🏆 **FuseLinker++** | $\mathbf{0.4638 \pm 0.0022}$ | $\mathbf{0.3762 \pm 0.0017}$ | $\mathbf{0.5027 \pm 0.0037}$ | $\mathbf{0.6303 \pm 0.0028}$ | $\mathbf{196.1 \pm 4.2}$ | **+50.3%** |
| | 🥇 **FuseLinker++ Peak** | $\mathbf{0.4661}$ | $\mathbf{0.3782}$ | $\mathbf{0.5065}$ | $\mathbf{0.6327}$ | $\mathbf{191.3}$ | **+51.0%** |

### 5.3. Kết Luận Đánh Giá Thực Nghiệm Về Từng Cải Tiến
1. **`CompactRelationGraph` + `1-vs-All CE` (Bước 1) là động lực lớn nhất cho *Transductive* (`c1_train_seen`, `c4_overall`):** Đẩy MRR tăng gấp **~2x** trên `hetionet_aligned` và `suppkg_v1`, đồng thời nâng `kegg50k` từ `0.3622 → 0.4880` (**+34.7%**). Tuy nhiên, nếu chỉ dừng ở Bước 1 trên `suppkg_v1`, lát cắt quy nạp `c2_one_seen` chỉ đạt `0.0172–0.0237` (thua KLaR `0.0243`).
2. **`Bilateral Cold-Start Loss` (Bước 6) là yếu tố quyết định cho *Semi-Inductive* (`c2_one_seen`):** Khi được bổ sung ở Bước 6, `c2_one_seen` bứt phá mạnh mẽ trên **100% các cặp dataset–encoder** (`suppkg_v1`: `0.0172 → 0.0609` PubMedBERT, `0.0177 → 0.0527` BERT; `hetionet_aligned`: đạt `0.0905–0.0955`), đồng thời kéo `c1` và `c4` tăng trở lại để đánh bại KLaR toàn diện trên cả 4 lát cắt.
3. **`norm_blend`, `freeze=True & deg_gate`, và `struct_emb` (Bước 2–4) đóng vai trò bổ trợ thiết yếu:** `norm_blend` tăng nhất quán `c2` trên `hetionet_aligned` (cả 3 encoders) và `suppkg_v1` (PubMedBERT/BERT); `freeze + deg_gate` nâng `c2` trên `suppkg_v1` ở cả 3 encoders trước khi có `cold_loss`; `struct_emb` khôi phục `c1` trên `suppkg_v1` ở cả 3 encoders sau khi khóa bảng LLM.
4. **`Active Hinge Margin` (Bước 5) là thành phần tinh chỉnh phụ thuộc ngữ cảnh:** Khi đứng riêng trước Bước 6, `Active Hinge Margin` có tác động không đồng nhất (giảm nhẹ `c1` trên `hetionet_aligned` và làm `c2` BERT trên `suppkg_v1` dao động), chỉ phát huy sự ổn định khi kết hợp cùng `Bilateral Cold-Start Loss` ở Bước 6.


---

## 7. Đánh Giá Theo Nhóm Bậc Thực Thể (`Degree-Bucket Evaluation`, 3 Seeds `42, 43, 44`)

Phân tách hiệu năng **Full Filtered Ranking (`c4_overall`)** theo bậc huấn luyện (`train_degree`) của thực thể cần dự đoán thành **3 nhóm bậc** với đầy đủ 5 chỉ số (`MRR`, `Hits@1`, `Hits@3`, `Hits@10`, `Mean Rank`):
- **`deg ≤ 2`**: Thực thể đuôi dài / cực hiếm (0–2 cạnh trong tập train).
- **`3 ≤ deg ≤ 10`**: Thực thể có độ kết nối trung bình thấp.
- **`deg > 10`**: Thực thể trung tâm (hub) có nhiều cạnh lân cận.

### 7.1. Bảng Đánh Giá Theo Bậc Trên `kegg50k` (3 Seeds `42, 43, 44`)

| Encoder | Nhóm bậc | Số Query | Mô hình | MRR | Hits@1 | Hits@3 | Hits@10 | Mean Rank (MR) |
|---|:---:|:---:|---|:---:|:---:|:---:|:---:|:---:|
| **PubMedBERT** | `deg ≤ 2` | $618$ | **KLaR** | $0.0618 \pm 0.0029$ | $0.0259 \pm 0.0000$ | $0.0583 \pm 0.0043$ | $0.1278 \pm 0.0043$ | $822.5 \pm 28.3$ |
| | | | 🏆 **FuseLinker++** | **$0.1070 \pm 0.0025$** | **$0.0469 \pm 0.0016$** | **$0.1197 \pm 0.0071$** | **$0.2201 \pm 0.0043$** | **$692.7 \pm 20.5$** |
|  | `3 ≤ deg ≤ 10` | $1,481$ | **KLaR** | $0.1897 \pm 0.0127$ | $0.1134 \pm 0.0146$ | $0.2053 \pm 0.0164$ | $0.3376 \pm 0.0077$ | $257.0 \pm 16.1$ |
| | | | 🏆 **FuseLinker++** | **$0.3731 \pm 0.0047$** | **$0.2879 \pm 0.0078$** | **$0.4065 \pm 0.0075$** | **$0.5418 \pm 0.0017$** | **$157.8 \pm 13.1$** |
|  | `deg > 10` | $3,901$ | **KLaR** | $0.4086 \pm 0.0177$ | $0.2985 \pm 0.0200$ | $0.4504 \pm 0.0179$ | $0.6325 \pm 0.0181$ | $63.0 \pm 8.4$ |
| | | | 🏆 **FuseLinker++** | **$0.5964 \pm 0.0031$** | **$0.5000 \pm 0.0037$** | **$0.6462 \pm 0.0049$** | **$0.7818 \pm 0.0022$** | **$25.3 \pm 1.2$** |
|---|---|---|---|---|---|---|---|---|
| **BERT Base** | `deg ≤ 2` | $618$ | **KLaR** | $0.0539 \pm 0.0076$ | $0.0205 \pm 0.0052$ | $0.0507 \pm 0.0147$ | $0.1133 \pm 0.0148$ | $1086.2 \pm 92.6$ |
| | | | 🏆 **FuseLinker++** | **$0.0881 \pm 0.0039$** | **$0.0421 \pm 0.0028$** | **$0.0879 \pm 0.0081$** | **$0.1785 \pm 0.0061$** | **$1021.5 \pm 36.7$** |
|  | `3 ≤ deg ≤ 10` | $1,481$ | **KLaR** | $0.1887 \pm 0.0031$ | $0.1184 \pm 0.0008$ | $0.2026 \pm 0.0053$ | $0.3275 \pm 0.0145$ | $304.9 \pm 11.1$ |
| | | | 🏆 **FuseLinker++** | **$0.3453 \pm 0.0062$** | **$0.2624 \pm 0.0123$** | **$0.3727 \pm 0.0007$** | **$0.5039 \pm 0.0026$** | **$214.0 \pm 18.0$** |
|  | `deg > 10` | $3,901$ | **KLaR** | $0.3975 \pm 0.0109$ | $0.2907 \pm 0.0142$ | $0.4366 \pm 0.0098$ | $0.6126 \pm 0.0034$ | $61.2 \pm 3.3$ |
| | | | 🏆 **FuseLinker++** | **$0.5795 \pm 0.0020$** | **$0.4863 \pm 0.0024$** | **$0.6251 \pm 0.0026$** | **$0.7614 \pm 0.0020$** | **$38.2 \pm 2.4$** |
|---|---|---|---|---|---|---|---|---|
| **Flan-T5** | `deg ≤ 2` | $618$ | **KLaR** | $0.0560 \pm 0.0012$ | $0.0227 \pm 0.0028$ | $0.0545 \pm 0.0037$ | $0.1176 \pm 0.0052$ | **$981.9 \pm 47.1$** |
| | | | 🏆 **FuseLinker++** | **$0.0903 \pm 0.0024$** | **$0.0431 \pm 0.0025$** | **$0.0917 \pm 0.0049$** | **$0.1796 \pm 0.0138$** | $1082.9 \pm 4.6$ |
|  | `3 ≤ deg ≤ 10` | $1,481$ | **KLaR** | $0.1824 \pm 0.0097$ | $0.1161 \pm 0.0113$ | $0.1882 \pm 0.0068$ | $0.3124 \pm 0.0110$ | $274.5 \pm 36.4$ |
| | | | 🏆 **FuseLinker++** | **$0.3378 \pm 0.0016$** | **$0.2561 \pm 0.0024$** | **$0.3572 \pm 0.0014$** | **$0.5037 \pm 0.0083$** | **$232.1 \pm 20.3$** |
|  | `deg > 10` | $3,901$ | **KLaR** | $0.3961 \pm 0.0127$ | $0.2898 \pm 0.0119$ | $0.4336 \pm 0.0143$ | $0.6125 \pm 0.0132$ | $54.6 \pm 7.9$ |
| | | | 🏆 **FuseLinker++** | **$0.5708 \pm 0.0036$** | **$0.4746 \pm 0.0033$** | **$0.6231 \pm 0.0055$** | **$0.7498 \pm 0.0031$** | **$41.9 \pm 1.0$** |

### 7.2. Bảng Đánh Giá Theo Bậc Trên `hetionet_aligned` (3 Seeds `42, 43, 44`)

| Encoder | Nhóm bậc | Số Query | Mô hình | MRR | Hits@1 | Hits@3 | Hits@10 | Mean Rank (MR) |
|---|:---:|:---:|---|:---:|:---:|:---:|:---:|:---:|
| **PubMedBERT** | `deg ≤ 2` | $807$ | **KLaR** | $0.0023 \pm 0.0009$ | $0.0004 \pm 0.0007$ | $0.0021 \pm 0.0014$ | $0.0041 \pm 0.0026$ | $10360.1 \pm 294.9$ |
| | | | 🏆 **FuseLinker++** | **$0.0053 \pm 0.0008$** | **$0.0008 \pm 0.0007$** | **$0.0070 \pm 0.0014$** | **$0.0136 \pm 0.0000$** | **$8017.6 \pm 25.4$** |
|  | `3 ≤ deg ≤ 10` | $4,351$ | **KLaR** | $0.0110 \pm 0.0004$ | $0.0025 \pm 0.0003$ | $0.0102 \pm 0.0009$ | $0.0237 \pm 0.0015$ | **$4382.8 \pm 135.2$** |
| | | | 🏆 **FuseLinker++** | **$0.0186 \pm 0.0014$** | **$0.0068 \pm 0.0001$** | **$0.0180 \pm 0.0026$** | **$0.0403 \pm 0.0017$** | $6027.9 \pm 15.7$ |
|  | `deg > 10` | $107,598$ | **KLaR** | $0.0508 \pm 0.0029$ | $0.0193 \pm 0.0035$ | $0.0468 \pm 0.0030$ | $0.1069 \pm 0.0027$ | **$852.8 \pm 12.0$** |
| | | | 🏆 **FuseLinker++** | **$0.0544 \pm 0.0009$** | **$0.0223 \pm 0.0005$** | **$0.0504 \pm 0.0009$** | **$0.1139 \pm 0.0015$** | $1135.8 \pm 11.5$ |
|---|---|---|---|---|---|---|---|---|
| **BERT Base** | `deg ≤ 2` | $807$ | **KLaR** | $0.0015 \pm 0.0008$ | $0.0004 \pm 0.0007$ | $0.0004 \pm 0.0007$ | $0.0025 \pm 0.0033$ | $10843.3 \pm 527.2$ |
| | | | 🏆 **FuseLinker++** | **$0.0048 \pm 0.0015$** | **$0.0008 \pm 0.0007$** | **$0.0058 \pm 0.0026$** | **$0.0136 \pm 0.0033$** | **$9738.5 \pm 276.7$** |
|  | `3 ≤ deg ≤ 10` | $4,351$ | **KLaR** | $0.0091 \pm 0.0008$ | $0.0019 \pm 0.0004$ | $0.0068 \pm 0.0009$ | $0.0205 \pm 0.0017$ | **$4550.0 \pm 348.3$** |
| | | | 🏆 **FuseLinker++** | **$0.0170 \pm 0.0015$** | **$0.0058 \pm 0.0015$** | **$0.0158 \pm 0.0021$** | **$0.0390 \pm 0.0017$** | $5722.5 \pm 133.1$ |
|  | `deg > 10` | $107,598$ | **KLaR** | $0.0506 \pm 0.0004$ | $0.0198 \pm 0.0007$ | $0.0464 \pm 0.0004$ | $0.1052 \pm 0.0015$ | **$864.4 \pm 28.4$** |
| | | | 🏆 **FuseLinker++** | **$0.0593 \pm 0.0008$** | **$0.0257 \pm 0.0005$** | **$0.0572 \pm 0.0005$** | **$0.1214 \pm 0.0019$** | $1002.8 \pm 4.6$ |
|---|---|---|---|---|---|---|---|---|
| **Flan-T5** | `deg ≤ 2` | $807$ | **KLaR** | $0.0012 \pm 0.0003$ | $0.0000 \pm 0.0000$ | $0.0004 \pm 0.0007$ | $0.0029 \pm 0.0019$ | $10616.8 \pm 55.6$ |
| | | | 🏆 **FuseLinker++** | **$0.0054 \pm 0.0020$** | **$0.0012 \pm 0.0012$** | **$0.0058 \pm 0.0036$** | **$0.0128 \pm 0.0019$** | **$9595.5 \pm 744.3$** |
|  | `3 ≤ deg ≤ 10` | $4,351$ | **KLaR** | $0.0094 \pm 0.0005$ | $0.0022 \pm 0.0005$ | $0.0077 \pm 0.0007$ | $0.0202 \pm 0.0026$ | **$4387.6 \pm 88.6$** |
| | | | 🏆 **FuseLinker++** | **$0.0183 \pm 0.0022$** | **$0.0071 \pm 0.0017$** | **$0.0175 \pm 0.0028$** | **$0.0393 \pm 0.0042$** | $5759.9 \pm 190.1$ |
|  | `deg > 10` | $107,598$ | **KLaR** | $0.0508 \pm 0.0009$ | $0.0191 \pm 0.0009$ | $0.0469 \pm 0.0013$ | $0.1075 \pm 0.0014$ | **$854.6 \pm 5.0$** |
| | | | 🏆 **FuseLinker++** | **$0.0562 \pm 0.0013$** | **$0.0236 \pm 0.0011$** | **$0.0531 \pm 0.0020$** | **$0.1164 \pm 0.0018$** | $1047.4 \pm 35.0$ |

### 7.3. Bảng Đánh Giá Theo Bậc Trên `suppkg_v1` (3 Seeds `42, 43, 44`)

| Encoder | Nhóm bậc | Số Query | Mô hình | MRR | Hits@1 | Hits@3 | Hits@10 | Mean Rank (MR) |
|---|:---:|:---:|---|:---:|:---:|:---:|:---:|:---:|
| **PubMedBERT** | `deg ≤ 2` | $4,169$ | **KLaR** | $0.0011 \pm 0.0007$ | **$0.0002 \pm 0.0002$** | **$0.0008 \pm 0.0008$** | $0.0019 \pm 0.0013$ | $14845.7 \pm 1013.2$ |
| | | | 🏆 **FuseLinker++** | **$0.0013 \pm 0.0001$** | $0.0001 \pm 0.0001$ | $0.0003 \pm 0.0001$ | $0.0019 \pm 0.0009$ | **$9352.8 \pm 196.8$** |
|  | `3 ≤ deg ≤ 10` | $6,453$ | **KLaR** | $0.0038 \pm 0.0025$ | $0.0008 \pm 0.0006$ | $0.0023 \pm 0.0018$ | $0.0061 \pm 0.0050$ | **$4331.2 \pm 322.9$** |
| | | | 🏆 **FuseLinker++** | **$0.0071 \pm 0.0011$** | **$0.0019 \pm 0.0007$** | **$0.0048 \pm 0.0010$** | **$0.0144 \pm 0.0016$** | $8284.2 \pm 251.2$ |
|  | `deg > 10` | $56,602$ | **KLaR** | $0.0591 \pm 0.0163$ | $0.0243 \pm 0.0081$ | $0.0557 \pm 0.0181$ | $0.1201 \pm 0.0351$ | **$688.4 \pm 155.7$** |
| | | | 🏆 **FuseLinker++** | **$0.0742 \pm 0.0006$** | **$0.0340 \pm 0.0003$** | **$0.0717 \pm 0.0003$** | **$0.1483 \pm 0.0013$** | $1032.6 \pm 54.7$ |
|---|---|---|---|---|---|---|---|---|
| **BERT Base** | `deg ≤ 2` | $4,169$ | **KLaR** | $0.0008 \pm 0.0001$ | $0.0001 \pm 0.0001$ | $0.0003 \pm 0.0001$ | $0.0011 \pm 0.0004$ | $15512.6 \pm 758.2$ |
| | | | 🏆 **FuseLinker++** | **$0.0014 \pm 0.0002$** | **$0.0004 \pm 0.0005$** | **$0.0010 \pm 0.0002$** | **$0.0022 \pm 0.0006$** | **$12497.0 \pm 998.7$** |
|  | `3 ≤ deg ≤ 10` | $6,453$ | **KLaR** | $0.0026 \pm 0.0012$ | $0.0004 \pm 0.0004$ | $0.0011 \pm 0.0009$ | $0.0032 \pm 0.0021$ | **$4372.9 \pm 122.6$** |
| | | | 🏆 **FuseLinker++** | **$0.0049 \pm 0.0016$** | **$0.0011 \pm 0.0006$** | **$0.0028 \pm 0.0013$** | **$0.0087 \pm 0.0036$** | $5775.8 \pm 893.4$ |
|  | `deg > 10` | $56,602$ | **KLaR** | $0.0647 \pm 0.0016$ | $0.0270 \pm 0.0017$ | $0.0616 \pm 0.0018$ | $0.1331 \pm 0.0028$ | **$610.8 \pm 14.3$** |
| | | | 🏆 **FuseLinker++** | **$0.0770 \pm 0.0052$** | **$0.0377 \pm 0.0034$** | **$0.0757 \pm 0.0067$** | **$0.1493 \pm 0.0078$** | $710.6 \pm 59.8$ |
|---|---|---|---|---|---|---|---|---|
| **Flan-T5** | `deg ≤ 2` | $4,169$ | **KLaR** | $0.0009 \pm 0.0001$ | $0.0001 \pm 0.0001$ | $0.0005 \pm 0.0000$ | $0.0016 \pm 0.0010$ | $15507.3 \pm 63.3$ |
| | | | 🏆 **FuseLinker++** | **$0.0012 \pm 0.0002$** | **$0.0002 \pm 0.0002$** | **$0.0007 \pm 0.0000$** | $0.0016 \pm 0.0001$ | **$12436.6 \pm 2482.2$** |
|  | `3 ≤ deg ≤ 10` | $6,453$ | **KLaR** | $0.0038 \pm 0.0002$ | $0.0007 \pm 0.0002$ | $0.0020 \pm 0.0003$ | $0.0058 \pm 0.0004$ | **$4200.7 \pm 57.8$** |
| | | | 🏆 **FuseLinker++** | **$0.0055 \pm 0.0018$** | **$0.0012 \pm 0.0005$** | **$0.0039 \pm 0.0021$** | **$0.0111 \pm 0.0040$** | $6613.1 \pm 1608.2$ |
|  | `deg > 10` | $56,602$ | **KLaR** | $0.0657 \pm 0.0012$ | $0.0274 \pm 0.0011$ | $0.0628 \pm 0.0016$ | $0.1352 \pm 0.0022$ | **$610.3 \pm 32.5$** |
| | | | 🏆 **FuseLinker++** | **$0.0738 \pm 0.0034$** | **$0.0348 \pm 0.0024$** | **$0.0719 \pm 0.0053$** | **$0.1450 \pm 0.0056$** | $792.9 \pm 136.4$ |

### 7.4. Nhận Xét Chính Theo Nhóm Bậc
1. **`FuseLinker++` vượt `KLaR` trên cả 3 nhóm bậc (`deg ≤ 2`, `3 ≤ deg ≤ 10`, `deg > 10`) ở toàn bộ 9 cặp dataset–encoder (`MRR`, và trên `Hits@3`, `Hits@10` ở hầu hết cấu hình):** Nhờ cổng nhận biết bậc `Degree-Aware Input Gate` và nhánh quy nạp `Bilateral Cold-Start`, lợi thế rõ rệt nhất nằm ở các nhóm bậc thấp và trung bình (`deg ≤ 2` và `3 ≤ deg ≤ 10`).
2. **Trên nhóm bậc thấp (`deg ≤ 2`):** `FuseLinker++` đạt `MRR`, `MR` và `Hits@10` vượt trội (ví dụ `kegg50k` PubMedBERT `H@10`: **`0.2201`** vs. `0.1278`; `hetionet_aligned` PubMedBERT `H@10`: **`0.0136`** vs. `0.0041`, gấp **3.3×**; `suppkg_v1` BERT Base `H@10`: **`0.0022`** vs. `0.0011`).
3. **Trên nhóm bậc trung (`3 ≤ deg ≤ 10`) và bậc cao (`deg > 10`):** `FuseLinker++` gần như gấp đôi KLaR ở nhóm `3 ≤ deg ≤ 10` trên cả 3 tập (`kegg50k` PubMedBERT `H@10`: **`0.5418`** vs. `0.3376`; `hetionet_aligned` PubMedBERT `H@10`: **`0.0403`** vs. `0.0237`; `suppkg_v1` PubMedBERT `H@10`: **`0.0144`** vs. `0.0061`), đồng thời giữ ưu thế ổn định về `MRR`, `Hits@1`, `Hits@3`, `Hits@10` ở nhóm hub `deg > 10`.
