# Giải Thích 5 Cải Tiến Giúp FuseLinker+ Vượt Qua KLaR

> **Nguồn:** [`paper/FuseLinker/so_sanh_klar_vs_fuselinker_plus.md`](../paper/FuseLinker/so_sanh_klar_vs_fuselinker_plus.md) — Mục 2
> **Mã nguồn liên quan:** [`model.py`](../fuselinker_plus/model.py) · [`train.py`](../fuselinker_plus/train.py) · [`evaluate.py`](../fuselinker_plus/evaluate.py)

---

## Mục lục

- [Bối cảnh](#bối-cảnh)
- [Tổng quan 5 cải tiến](#tổng-quan-5-cải-tiến)
- [Cải tiến 1 — R-GCN toàn đồ thị & Chuẩn hóa cân bằng quan hệ](#cải-tiến-1--r-gcn-toàn-đồ-thị--chuẩn-hóa-cân-bằng-quan-hệ)
- [Cải tiến 2 — Khóa bảng nhúng LLM & Cổng đầu vào nhận biết bậc](#cải-tiến-2--khóa-bảng-nhúng-llm--cổng-đầu-vào-nhận-biết-bậc)
- [Cải tiến 3 — Nhúng phần dư cấu trúc có mặt nạ bậc](#cải-tiến-3--nhúng-phần-dư-cấu-trúc-có-mặt-nạ-bậc)
- [Cải tiến 4 — Hàm mục tiêu toàn từ vựng 1-vs-All Cross-Entropy](#cải-tiến-4--hàm-mục-tiêu-toàn-từ-vựng-1-vs-all-cross-entropy)
- [Cải tiến 5 — Huấn luyện quy nạp hai chiều (Cold-Start)](#cải-tiến-5--huấn-luyện-quy-nạp-hai-chiều-cold-start)
- [Cấu hình siêu tham số](#cấu-hình-siêu-tham-số)
- [Giải thích cải tiến 1](#giải-thích-cải-tiến-1--r-gcn-toàn-đồ-thị--chuẩn-hóa-cân-bằng-quan-hệ)
- [Giải thích cải tiến 2](#giải-thích-cải-tiến-2--khóa-bảng-nhúng-llm--cổng-đầu-vào-nhận-biết-bậc)

---

## Bối cảnh

Trước khi cải tiến, cấu hình **FuseLinker+ Hybrid** thắng áp đảo trên `kegg50k` nhưng **thua KLaR** trên hai đồ thị đa quan hệ quy mô lớn:

| Bộ dữ liệu | FuseLinker+ (cũ) | KLaR |
|---|:---:|:---:|
| `hetionet_aligned` | $0.0258$ | $0.0490$ |
| `suppkg_v1` | $0.0329$ | $0.0502$ |

Qua phân tích, chúng tôi xác định **5 nút thắt cổ chai** và thực hiện **5 cải tiến cốt lõi** tương ứng.

---

## Tổng quan 5 cải tiến

| # | Hạng mục | Cơ chế cũ (khiến mô hình thua KLaR) | Cơ chế mới (`full_1vsall` Hybrid) | Tác động |
|:---:|---|---|---|---|
| **1** | Lan truyền R-GCN | Lấy mẫu đồ thị con trên CPU `1,000` cạnh/step (chỉ phủ $0.22\%$ cạnh `hetionet_aligned`, $0.37\%$ cạnh `suppkg_v1`); chuẩn hóa $\frac{1}{d(v)}$ làm quan hệ lớn lấn át quan hệ hiếm | `CompactRelationGraph` toàn đồ thị ($100\%$ cạnh trên GPU) + Relation-Balanced Normalization + `einsum` cho `bdd` (giảm $15\times$ VRAM) | Khôi phục đầy đủ lân cận đa quan hệ; nhanh hơn $20\times$ |
| **2** | Bảng nhúng LLM & cổng đầu vào | `freeze=False` làm thực thể train trôi khỏi không gian gốc; cổng $\gamma_v > 0$ vẫn trộn `graphtext` rỗng ở đỉnh bậc $0$ | `freeze=True` + Degree-Aware Input Gate $\gamma_{\text{eff}}(v) = \gamma_v \odot \mathbb{I}(\deg(v) > 0)$ | Giữ căn chỉnh ngữ nghĩa LLM; đỉnh mới dùng $100\%$ văn bản nội tại $t_v'$ |
| **3** | Nhúng phần dư cấu trúc | Không có bộ nhớ cấu trúc riêng khi khóa LLM → khó phân biệt đỉnh trên đồ thị $20\text{k}$–$39\text{k}$ đỉnh | `struct_emb` có mặt nạ bậc + `LayerNorm` | Tăng mạnh `c1_train_seen`, không nhiễu `c2_one_seen` |
| **4** | Hàm mục tiêu xếp hạng | Lấy mẫu âm cục bộ `256` mẫu/truy vấn (chỉ $0.65\%$ số đỉnh `suppkg_v1`) → bỏ sót hard negatives | **1-vs-All Softmax CE** (`label_smoothing=0.05`) trên toàn bộ $\lvert V \rvert$, cả Head & Tail *(đã lược bỏ `Active Hinge Margin` sau kết quả ablation)* | Tối ưu trực tiếp thứ hạng Full Filtered; tăng MRR trên cả 3 tập dữ liệu |
| **5** | Huấn luyện quy nạp (`c2_one_seen`) | Chỉ ghép các đỉnh $\deg > 0$, chưa dạy decoder khớp đỉnh đồ thị với đỉnh văn bản cô lập ($\deg = 0$) | Bilateral Cold-Start Inductive Loss $\mathcal{L}_{\text{cold}}$ (trọng số $0.35$) + $\mathcal{L}_{\text{align}}$ ($0.5$) | MRR `c2_one_seen` tăng **$3.3\times$–$7.2\times$**, vượt KLaR tới **$2.82\times$** |

---

## Cải tiến 1 — R-GCN toàn đồ thị & Chuẩn hóa cân bằng quan hệ

**Thành phần:** `CompactRelationGraph`

### 1.1. Khắc phục tràn VRAM của DGL `TypedLinear`

- **Vấn đề:** `TypedLinear` mặc định dùng `w.index_select(0, x_type)`, sinh tensor trung gian kích thước `[2E, 24, 16, 16]`, tốn $13.2\ \text{GB}$ VRAM trên `suppkg_v1`.
- **Giải pháp:**
  - Viết lại phép nhân phân rã khối chéo (`bdd`) theo từng nhóm quan hệ $r$ bằng `torch.einsum("ebi,bio->ebo", x_r, w[r])`.
  - Gom trước thông điệp thưa $\tilde{A}_r H$ trong `CompactRelationGraph`, rồi mới nhân với $W_r$:

$$
h_v^{\text{rgcn}} = \text{ReLU}\left( W_0\, h_v^{(0)} + \sum_{r=1}^{R} \big( \tilde{A}_r H^{(0)} \big)_v W_r \right)
$$

### 1.2. Chuẩn hóa cân bằng quan hệ (Relation-Balanced Normalization)

- **Vấn đề:** chia đều cho tổng bậc $d(v) = \sum_{r'} d_{r'}(v)$ khiến quan hệ chiếm đa số (ví dụ *Gene–interacts–Gene* với $>212\text{k}$ cạnh) lấn át các quan hệ y sinh hiếm.
- **Giải pháp:** trọng số của cạnh $e = (u \xrightarrow{r} v)$ pha trộn giữa chuẩn hóa theo từng loại quan hệ và chuẩn hóa theo tổng bậc, với $\alpha = 0.5$:

$$
\text{norm}_{\text{blend}}(e) = \alpha \cdot \frac{1}{k(v)\, d_r(v)} + (1 - \alpha) \cdot \frac{1}{d(v)}
$$

trong đó:

| Ký hiệu | Ý nghĩa |
|---|---|
| $d_r(v)$ | Số cạnh loại $r$ đi vào $v$ |
| $d(v)$ | Tổng bậc của $v$ trên mọi quan hệ |
| $k(v) = \lvert \{ r' : d_{r'}(v) > 0 \} \rvert$ | Số loại quan hệ đang hoạt động tại $v$ |

---

## Cải tiến 2 — Khóa bảng nhúng LLM & Cổng đầu vào nhận biết bậc

**Thành phần:** `freeze=True` · Degree-Aware Input Gate

### 2.1. Khóa bảng nhúng LLM

- Hai bảng nhúng tiền huấn luyện `name_table` ($t_v$) và `graphtext_table` ($g_v$) được **đóng băng hoàn toàn**.
- Mọi biến đổi không gian đặc trưng chỉ đi qua hai bộ chiếu tuyến tính dùng chung:
  - `name_projector` $W_t$: $t_v' = W_t\, t_v$
  - `graphtext_projector` $W_g$: $g_v' = W_g\, g_v$

### 2.2. Cổng đầu vào nhận biết bậc

Cổng dung hợp được nhân trực tiếp với mặt nạ chỉ báo bậc $\mathbb{I}(\deg(v) > 0)$:

$$
\gamma_{\text{eff}}(v) = \sigma\big( W_\gamma [\, g_v' ;\, t_v' \,] + b_\gamma \big) \odot \mathbb{I}\big(\deg(v) > 0\big)
$$

$$
h_v^{(0)} = \gamma_{\text{eff}}(v) \odot g_v' + \big( 1 - \gamma_{\text{eff}}(v) \big) \odot t_v'
$$

> [!NOTE]
> Với mọi thực thể mới trong `c2_one_seen` và `c3_both_unseen` ($\deg(v) = 0$):
> $\gamma_{\text{eff}}(v) = 0 \;\Rightarrow\; h_v^{(0)} = t_v'$,
> triệt tiêu $100\%$ nhiễu từ chuỗi `graphtext` rỗng.

---

## Cải tiến 3 — Nhúng phần dư cấu trúc có mặt nạ bậc

**Thành phần:** `struct_emb` · `LayerNorm`

1. **Hai nhánh cấu trúc:**
   - Nhánh khuếch tán toàn cục APPNP/PPR: $h_v^{\text{ppr}}$ (với $K = 10$, $\alpha = 0.15$).
   - Nhánh R-GCN cục bộ: $h_v^{\text{rgcn}}$.
2. **Cổng cấu trúc** chọn tỷ lệ pha trộn:

$$
\beta_v = \sigma\big( W_\beta [\, h_v^{\text{ppr}} ;\, h_v^{\text{rgcn}} \,] \big)
$$

3. **Phần dư cấu trúc** $e_v^{\text{struct}} \in \mathbb{R}^d$ (khởi tạo bằng $\mathbf{0}$), chỉ bật với đỉnh có bậc dương, rồi chuẩn hóa bằng `LayerNorm`:

$$
h_v = \text{LayerNorm}\Big( \beta_v \odot h_v^{\text{ppr}} + (1 - \beta_v) \odot h_v^{\text{rgcn}} + \mathbb{I}\big(\deg(v) > 0\big) \cdot e_v^{\text{struct}} \Big)
$$

---

## Cải tiến 4 — Hàm mục tiêu toàn từ vựng 1-vs-All Cross-Entropy

**Thành phần:** `1-vs-All Softmax Cross-Entropy` (`label_smoothing=0.05`)

> [!NOTE]
> **Cập nhật sau kiểm chứng thực nghiệm (Ablation):** Khối `Active Hinge Margin` trước đây đã được **loại bỏ** khỏi `model.py` và `train.py` vì kết quả kiểm chứng cho thấy việc bỏ `Active Hinge Margin` giúp tăng `c4_overall` MRR trên cả 3 bộ dữ liệu (`kegg50k`: `0.4844 → 0.4887`, `hetionet_aligned`: `0.0527 → 0.0552`, `suppkg_v1`: `0.0634 → 0.0647` với `PubMedBERT`, `seed=42`).

### 4.1. Điểm số trên toàn bộ tập thực thể

Với mỗi bộ ba dương $(s, r, o)$ trong mini-batch $\mathcal{B}$, điểm được tính với **toàn bộ ma trận thực thể** $H \in \mathbb{R}^{\lvert V \rvert \times d}$ theo cả hai chiều:

$$
\mathbf{z}_{\text{tail}} = (h_s \odot w_r)\, H^\top, \qquad \mathbf{z}_{\text{head}} = (h_o \odot w_r)\, H^\top
$$

### 4.2. Hàm mất mát chính

$$
\mathcal{L}_{\text{main}} = \frac{1}{2} \Big( \text{CE}_{\epsilon = 0.05}(\mathbf{z}_{\text{tail}}, o) + \text{CE}_{\epsilon = 0.05}(\mathbf{z}_{\text{head}}, s) \Big)
$$

| Siêu tham số | Giá trị |
|---|:---:|
| Label smoothing $\epsilon$ | $0.05$ |

---

## Cải tiến 5 — Huấn luyện quy nạp hai chiều (Cold-Start)

**Thành phần:** `Bilateral Cold-Start Inductive Loss`

### 5.1. Biểu diễn cô lập (giả lập đỉnh bậc 0)

Ở mỗi bước của **Stage 2**, mô hình tính song song biểu diễn $h_v^{\text{cold}}$ giả lập thực thể có $\deg(v) = 0$:

- $\gamma_{\text{eff}}(v) = 0$
- $e_v^{\text{struct}} = \mathbf{0}$
- Chỉ đi qua nhánh self-loop của PPR và R-GCN

$$
h_v^{\text{cold}} = \text{LayerNorm}\Big( \beta_v^{\text{cold}} \odot (\alpha\, t_v') + (1 - \beta_v^{\text{cold}}) \odot \text{ReLU}(W_0\, t_v') \Big)
$$

### 5.2. Hàm mất mát tổng hợp

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{main}} + 0.35\, \mathcal{L}_{\text{cold}} + 0.5\, \underbrace{\Big( 1 - \cos\big( \text{sg}(h_v),\, h_v^{\text{cold}} \big) \Big)}_{\mathcal{L}_{\text{align}}}
$$

| Thành phần | Vai trò | Trọng số |
|---|---|:---:|
| $\mathcal{L}_{\text{main}}$ | Xếp hạng 1-vs-All trên đồ thị đầy đủ | $1.0$ |
| $\mathcal{L}_{\text{cold}}$ | Dự đoán khi Head **hoặc** Tail bị thay bằng $h^{\text{cold}}$, trên ma trận ứng viên pha trộn $H_{\text{mix}} = \tfrac{1}{2}(H + H^{\text{cold}})$ | $0.35$ |
| $\mathcal{L}_{\text{align}}$ | Kéo $h_v^{\text{cold}}$ về gần $h_v$ (stop-gradient $\text{sg}$ trên $h_v$) | $0.5$ |

---

## Cấu hình siêu tham số

| Giai đoạn | Tham số | Giá trị |
|---|---|---|
| **Stage 1A** — Căn chỉnh đa góc nhìn ($\mathcal{L}_{\text{CL}}$) | `iterations` | `500` |
| | `cl_batch_size` | `1024` |
| | `lr` | `1e-3` |
| **Stage 1B** — Bảo toàn căn chỉnh | — | Giữ nguyên trạng thái Stage 1A & $\gamma=0.5$ |
| **Stage 2** — Đồng huấn luyện Toàn đồ thị + Quy nạp | `epochs_1vsall` | `12` |
| | `batch_size_1vsall` | `4096` |
| | `lr_1vsall` | `0.002` + `CosineAnnealingLR` (`eta_min=1e-4`) |
| | `drop_edge_1vsall` | `0.15` |
| | `wd_1vsall` | `1e-4` |
| | `grad_clip` | `1.0` |

## Giải thích cải tiến 1 — R-GCN toàn đồ thị & Chuẩn hóa cân bằng quan hệ

> **"(1) Truyền Tin R-GCN Toàn Đồ Thị (`CompactRelationGraph`) & Chuẩn Hóa Cân Bằng Quan Hệ"**

<details open>
<summary><b>Mở / Đóng toàn bộ phần Giải thích cải tiến 1</b></summary>

<details>
<summary><b>Tổng quan vấn đề trong đồ thị tri thức đa quan hệ</b></summary>

### Tổng quan vấn đề trong đồ thị tri thức đa quan hệ

Đồ thị tri thức (Knowledge Graph - KG) bao gồm tập đỉnh $\mathcal{V}$ và tập cạnh có nhãn quan hệ $\mathcal{E} = \{(u, r, v)\}$, trong đó $u$ là đỉnh nguồn (Head), $r \in \{1, \dots, R\}$ là loại quan hệ, và $v$ là đỉnh đích (Tail).

Để mô hình hóa đồ thị đa quan hệ, **R-GCN** (*Relational Graph Convolutional Networks*, Schlichtkrull et al., 2018) mở rộng GCN chuẩn bằng cách gán cho mỗi loại quan hệ $r$ một ma trận biến đổi trọng số $W_r \in \mathbb{R}^{d \times d}$.

Tuy nhiên, khi kích thước đồ thị lớn ($N \approx 20\text{k} - 40\text{k}$ đỉnh, hàng trăm nghìn cạnh) với $R = 13 - 15$ quan hệ (tính cả cạnh ngược là $2R \approx 26 - 30$), R-GCN đối mặt với **2 rào cản chí mạng**:
1. **Nút thắt bộ nhớ VRAM:** Tràn bộ nhớ khi thực hiện biến đổi đặc trưng trên cạnh bằng thư viện chuẩn (DGL `TypedLinear`).
2. **Nút thắt mất cân bằng quan hệ:** Các quan hệ chiếm số lượng lớn (ví dụ: tương tác protein-protein) đè bẹp các quan hệ hiếm nhưng chứa thông tin quyết định (ví dụ: liên kết thuốc - điều trị bệnh).

</details>

<details>
<summary><b>1. Cơ Chế Toán Học Của CompactRelationGraph & Tối Ưu Hóa einsum</b></summary>

### 1. Cơ Chế Toán Học Của `CompactRelationGraph` & Tối Ưu Hóa `einsum`

#### 1.1. Phân rã khối chéo (Block Diagonal Decomposition - BDD)
Nếu mỗi quan hệ $r$ sở hữu một ma trận tham số đầy đủ $W_r \in \mathbb{R}^{d \times d}$ với $d = 384$:
* Số tham số cho 1 quan hệ: $384 \times 384 = 147{,}456$.
* Với $2R = 30$ quan hệ: $30 \times 147{,}456 \approx 4.42 \times 10^6$ tham số $\implies$ Rất dễ overfit.

Để giải quyết, R-GCN áp dụng **phân rã khối chéo (BDD)**: ma trận $W_r$ được cấu tạo từ $B$ khối ma trận con độc lập nằm trên đường chéo chính:
$$W_r = \operatorname{diag}\left(W_r^{(1)}, W_r^{(2)}, \dots, W_r^{(B)}\right) = \begin{pmatrix} W_r^{(1)} & 0 & \cdots & 0 \\ 0 & W_r^{(2)} & \cdots & 0 \\ \vdots & \vdots & \ddots & \vdots \\ 0 & 0 & \cdots & W_r^{(B)} \end{pmatrix}$$
Trong FuseLinker+:
* Số chiều ẩn $d = 384$.
* Số khối $B = 24$ (`num_bases`).
* Kích thước mỗi khối con: $d_{\text{sub}} \times d_{\text{sub}} = \frac{384}{24} \times \frac{384}{24} = 16 \times 16$.
* Số tham số của $W_r$ giảm xuống còn: $24 \times (16 \times 16) = 6{,}144$ (giảm $24$ lần).

#### 1.2. Tại sao thư viện DGL `TypedLinear` bị tràn bộ nhớ VRAM ($>13.2\text{ GB}$)?
Trong triển khai mặc định của DGL, khi truyền tin qua các cạnh:
1. DGL lấy danh sách kiểu quan hệ của mọi cạnh $e$: `x_type` có kích thước $2E$.
2. Sau đó gọi lệnh `w.index_select(0, x_type)`. Lệnh này **nhân bản ma trận trọng số cho từng cạnh một**, sinh ra tensor trọng số trung gian có kích thước khổng lồ:
   $$\text{Shape} = [2E, B, d_{\text{sub}}, d_{\text{sub}}] = [2E, 24, 16, 16]$$
3. Trên tập dữ liệu `suppkg_v1`, số cạnh $2E \approx 180{,}000$. Tensor này cùng các gradient backward và activation trung gian ngốn hơn **$13.2\text{ GB}$ VRAM**, dẫn tới lỗi **CUDA Out-of-Memory (OOM)**. 
4. Vì lý do đó, phiên bản cũ của mô hình phải dùng phương án tình thế: *lấy mẫu đồ thị con ngẫu nhiên 1,000 cạnh/step*, chỉ bao phủ được $< 0.5\%$ số cạnh, làm đứt gãy cấu trúc toàn cục của đồ thị.

#### 1.3. Giải pháp `CompactRelationGraph`: Đảo thứ tự tính toán & `einsum`
Do phép nhân ma trận có tính phân phối đối với phép cộng:
$$\sum_{u \in \mathcal{N}_v^r} \tilde{A}_{v, u}^r \left( h_u W_r \right) = \left( \sum_{u \in \mathcal{N}_v^r} \tilde{A}_{v, u}^r h_u \right) W_r = \Big(\tilde{A}_r H^{(0)}\Big)_v W_r$$

Thay vì nhân $W_r$ trên từng cạnh rồi mới gom:
1. **Gom thông điệp thưa trước trên GPU:**
   Với mỗi quan hệ $r$, ta trích xuất ma trận kề thưa $\tilde{A}_r \in \mathbb{R}^{M_r \times N}$ (chỉ chứa các đỉnh đích $M_r$ thực sự có cạnh loại $r$ đi vào).
   Thực hiện phép nhân ma trận thưa với ma trận đặc trưng toàn đồ thị:
   $$X_r = \text{torch.sparse.mm}(\tilde{A}_r, H^{(0)}) \in \mathbb{R}^{M_r \times 384}$$
   Phép toán này cực kỳ nhẹ và không tốn VRAM.

2. **Biến đổi BDD gọn gàng bằng `torch.einsum`:**
   Ta reshape $X_r$ thành dạng khối $[M_r, B, d_{\text{sub}}] = [M_r, 24, 16]$. 
   Trọng số của quan hệ $r$ là $W_r \in \mathbb{R}^{24 \times 16 \times 16}$.
   Phép nhân BDD được tính chuẩn xác mà không sinh bất kỳ tensor trung gian nào:
   ```python
   # n: đỉnh đích (M_r), b: khối (24), i: chiều vào (16), o: chiều ra (16)
   trans_r = torch.einsum("nbi,bio->nbo", x_r, w[r]).reshape(-1, 384)
   ```
3. **Tích lũy kết quả:** 
   Cộng dồn vector đầu ra `trans_r` vào đúng vị trí các đỉnh đích bằng `out.index_add_(0, u_dst, trans_r)`.
4. **Cộng self-loop & hàm kích hoạt:**
   $$h_v^{\text{rgcn}} = \operatorname{ReLU}\left( W_0 h_v^{(0)} + \sum_{r=1}^{2R} \Big(\tilde{A}_r H^{(0)}\Big)_v W_r \right)$$

> **Kết quả:** VRAM giảm từ $>13.2\text{ GB}$ xuống chỉ còn **$\approx 350\text{ MB}$**, cho phép nạp và truyền tin **$100\%$ cạnh toàn đồ thị cùng lúc trên GPU**, tăng tốc huấn luyện lên **$20\times$**.

</details>

<details>
<summary><b>2. Cơ Sở Toán Học Của Chuẩn Hóa Cân Bằng Quan Hệ (Relation-Balanced Normalization)</b></summary>

### 2. Cơ Sở Toán Học Của Chuẩn Hóa Cân Bằng Quan Hệ (`Relation-Balanced Normalization`)

#### 2.0. Đặt vấn đề

**1. Norm nằm ở đâu trong công thức?**

Một lớp R-GCN cập nhật đỉnh $v$ như sau:

$$h_v' = \operatorname{ReLU}\left(W_0 h_v + \sum_{r} \sum_{u \in \mathcal{N}_v^r} \underbrace{c_{u \to v}}_{\text{norm}} \cdot\, h_u W_r\right)$$

* $h_u$ là thông điệp từ đỉnh lân cận $u$.
* $c_{u \to v}$ là **norm**: nó quyết định thông điệp của $u$ được tính nặng bao nhiêu khi cộng vào $v$.

Trong code, đây chính là giá trị phần tử của ma trận thưa $\tilde{A}_r$ (`model.py`): `val = norm_blend[mask]`.

**2. Tại sao cần norm?**

Nếu không có norm ($c = 1$), phép gom chỉ là cộng thẳng. Như vậy độ lớn của $h_v'$ tỷ lệ với số lân cận:

| Đỉnh | Số lân cận | Tổng thông điệp (mỗi $h_u \approx 1$) |
|---|---|---|
| Gen hiếm | $2$ | $\approx 2$ |
| Gen hub (ví dụ TP53) | $1000$ | $\approx 1000$ |

Hậu quả:
* **Lệch thang đo:** đỉnh hub có vector lớn gấp hàng trăm lần đỉnh thường. Decoder (DistMult) chấm điểm bằng tích vô hướng, nên hub sẽ được điểm cao với mọi truy vấn.
* **Bùng nổ qua nhiều lớp:** mỗi lớp lại nhân thêm theo bậc, nên gradient mất ổn định.
* **Mất ý nghĩa ngữ nghĩa:** ta muốn biết các lân cận *trung bình* trông như thế nào, chứ không phải *có bao nhiêu* lân cận.

Norm biến phép cộng thành **phép trung bình có trọng số**: tổng các hệ số đi vào mỗi đỉnh bằng $1$, nên $h_v'$ luôn cùng thang đo, bất kể đỉnh có $2$ hay $1000$ lân cận.

**3. Norm trong bài toán bình thường: $\frac{1}{d(v)}$**

Đây là cách FuseLinker gốc dùng (`myutils.py`, `compute_degree_norm`): lấy nghịch đảo tổng bậc vào, rồi gán cho mọi cạnh đi vào $v$ (`node_norm_2_edge_norm`):

$$c_{u \to v} = \frac{1}{d(v)}, \qquad d(v) = \sum_{r} d_r(v)$$

Đây là trung bình cộng đều trên mọi cạnh, bất kể loại quan hệ.

**Điểm yếu:** mỗi cạnh có một phiếu ngang nhau, nên quan hệ nào nhiều cạnh thì quan hệ đó thắng. Trên đồ thị y sinh, *Gene–interacts–Gene* có hơn $212\text{k}$ cạnh, nên nó áp đảo các quan hệ ít cạnh nhưng quan trọng như thuốc–bệnh.

---

#### 2.1. Nghịch lý của chuẩn hóa bậc truyền thống
Trong GCN và R-GCN chuẩn, trọng số cạnh $e = (u \xrightarrow{r} v)$ được chuẩn hóa bằng nghịch đảo tổng bậc vào (in-degree) của đỉnh đích $v$:
$$\text{norm}_{\text{traditional}}(u \xrightarrow{r} v) = \frac{1}{d(v)}, \quad \text{với } d(v) = \sum_{r'=1}^{R} d_{r'}(v)$$

**Vấn đề:** Các đồ thị tri thức y sinh học (như Hetionet, SuppKG) có phân phối bậc cực kỳ lệch (*heavy-tailed*):
* Giả sử đỉnh $v$ là một Gen quan trọng. 
* Nó có $100$ cạnh quan hệ $r_{\text{phổ biến}}$ (*Gene-interacts-Gene* - tương tác phân tử thông thường).
* Nhưng nó chỉ có đúng $1$ cạnh quan hệ $r_{\text{hiếm}}$ (*Compound-treats-Disease* hoặc *Gene-causes-Disease* - liên kết dược lý trị bệnh).
* Tổng bậc $d(v) = 100 + 1 = 101$.

Theo cách tính cũ:
* Mỗi cạnh phổ biến nhận trọng số: $\frac{1}{101} \approx 0.0099$. Tổng thông tin quan hệ phổ biến gửi tới $v$ là $100 \times \frac{1}{101} \approx 99\%$.
* Cạnh hiếm nhận trọng số: $\frac{1}{101} \approx 0.0099 \implies$ **chỉ chiếm vỏn vẹn $1\%$**.

$\implies$ **Hậu quả:** Tín hiệu liên kết bệnh/thuốc cốt lõi bị "nhấn chìm" hoàn toàn bởi các tương tác nền chiếm số đông.

---

#### 2.2. Công thức Chuẩn Hóa Cân Bằng Quan Hệ Đề Xuất
Để loại bỏ sự áp đảo này, nhóm tác giả đưa ra 2 định nghĩa:
1. **$d_r(v)$**: Bậc riêng của đỉnh $v$ theo quan hệ $r$ (số cạnh loại $r$ đi vào $v$).
2. **$k(v)$**: Số lượng các loại quan hệ **thực sự hoạt động** tại đỉnh $v$:
   $$k(v) = \big| \{r' \in \mathcal{R} : d_{r'}(v) > 0\} \big|$$

##### Bước 1: Chuẩn hóa cân bằng thuần túy ($\text{norm}_{\text{rel}}$)
Mỗi loại quan hệ hoạt động tại đỉnh $v$ được cấp một "hạn ngạch ngân sách" thông điệp bằng nhau là $\frac{1}{k(v)}$. Trong nội bộ quan hệ $r$, hạn ngạch này được chia đều cho $d_r(v)$ cạnh:
$$\text{norm}_{\text{rel}}(u \xrightarrow{r} v) = \frac{1}{k(v) \cdot d_r(v)}$$

**Chứng minh tính bảo toàn tiếng nói của quan hệ:**
Tổng trọng số từ toàn bộ các đỉnh lân cận theo quan hệ $r$ gửi tới $v$ là:
$$\sum_{u \in \mathcal{N}_v^r} \text{norm}_{\text{rel}}(u \xrightarrow{r} v) = d_r(v) \times \frac{1}{k(v) \cdot d_r(v)} = \frac{1}{k(v)}$$
*Giá trị này hoàn toàn không phụ thuộc vào việc quan hệ $r$ có $1$ cạnh hay $10{,}000$ cạnh! Mọi loại quan hệ kết nối vào $v$ đều có quyền đóng góp ngang nhau là $\frac{1}{k(v)}$.*

##### Bước 2: Chuẩn hóa pha trộn cân bằng (`Blended Normalization`)
Tuy nhiên, nếu triệt tiêu hoàn toàn tổng bậc thì mô hình lại mất đi thông tin về mật độ liên kết tổng thể. Do đó, trọng số cuối cùng là tổ hợp lồi giữa chuẩn hóa cân bằng quan hệ và chuẩn hóa tổng bậc với hệ số $\alpha = 0.5$:
$$\text{norm}_{\text{blend}}(u \xrightarrow{r} v) = \alpha \frac{1}{k(v) \cdot d_r(v)} + (1 - \alpha) \frac{1}{d(v)}$$

</details>

<details>
<summary><b>3. Ví Dụ Bằng Số Cụ Thể (Numerical Example)</b></summary>

### 3. Ví Dụ Bằng Số Cụ Thể (Numerical Example)

Hãy xem xét một ví dụ minh họa bằng số để thấy rõ sự khác biệt giữa hai phương pháp.

#### 3.1. Thiết lập kịch bản
Giả sử ta xét nút đích $v$ đại diện cho gen **$TP53$**:
* **Quan hệ $r_1$ ("Tương tác Gen-Gen"):** Có $4$ gen lân cận $\{u_1, u_2, u_3, u_4\}$ tương tác với $v$.
  $$\implies d_{r_1}(v) = 4$$
* **Quan hệ $r_2$ ("Thuốc điều trị ung thư"):** Có duy nhất $1$ loại thuốc $u_5$ gắn kết với $v$.
  $$\implies d_{r_2}(v) = 1$$

Các thông số tổng hợp tại đỉnh $v$:
* Tổng bậc: $d(v) = d_{r_1}(v) + d_{r_2}(v) = 4 + 1 = 5$.
* Số loại quan hệ hoạt động: $k(v) = 2$ (gồm quan hệ $r_1$ và $r_2$).
* Tham số pha trộn: $\alpha = 0.5$.

---

#### 3.2. Tính toán theo Chuẩn Hóa Cũ (Truyền thống $\frac{1}{d(v)}$)

Trọng số gán cho mỗi cạnh đi vào $v$ là:
$$\text{norm}_{\text{old}}(e) = \frac{1}{d(v)} = \frac{1}{5} = 0.20$$

* **Đóng góp của quan hệ $r_1$ (Gen-Gen):**
  $$\text{Tổng trọng số}(r_1) = 4 \times 0.20 = 0.80 \quad \mathbf{(80\%) }$$
* **Đóng góp của quan hệ $r_2$ (Thuốc điều trị):**
  $$\text{Tổng trọng số}(r_2) = 1 \times 0.20 = 0.20 \quad \mathbf{(20\%) }$$

> **Nhận xét:** Thông tin dược lý từ thuốc $r_2$ bị lấn át gấp $4$ lần bởi tương tác gen $r_1$.

---

#### 3.3. Tính toán theo Chuẩn Hóa Mới (`Relation-Balanced Normalization`)

##### A. Với 4 cạnh thuộc quan hệ $r_1$ ($u_i \xrightarrow{r_1} v$, với $i \in \{1, 2, 3, 4\}$):
1. Thành phần cân bằng quan hệ:
   $$\text{norm}_{\text{rel}}(u_i \xrightarrow{r_1} v) = \frac{1}{k(v) \cdot d_{r_1}(v)} = \frac{1}{2 \times 4} = \frac{1}{8} = 0.125$$
2. Thành phần tổng bậc:
   $$\text{norm}_{\text{total}}(u_i \xrightarrow{r_1} v) = \frac{1}{d(v)} = \frac{1}{5} = 0.200$$
3. Trọng số pha trộn ($\alpha = 0.5$):
   $$\text{norm}_{\text{blend}}(u_i \xrightarrow{r_1} v) = 0.5 \times 0.125 + 0.5 \times 0.200 = 0.0625 + 0.1000 = \mathbf{0.1625}$$

$\implies$ **Tổng đóng góp của toàn bộ quan hệ $r_1$ vào đỉnh $v$:**
$$\sum_{i=1}^{4} \text{norm}_{\text{blend}}(u_i \xrightarrow{r_1} v) = 4 \times 0.1625 = \mathbf{0.65} \quad \mathbf{(65\%) }$$

---

##### B. Với 1 cạnh duy nhất thuộc quan hệ $r_2$ ($u_5 \xrightarrow{r_2} v$):
1. Thành phần cân bằng quan hệ:
   $$\text{norm}_{\text{rel}}(u_5 \xrightarrow{r_2} v) = \frac{1}{k(v) \cdot d_{r_2}(v)} = \frac{1}{2 \times 1} = \frac{1}{2} = 0.500$$
2. Thành phần tổng bậc:
   $$\text{norm}_{\text{total}}(u_5 \xrightarrow{r_2} v) = \frac{1}{d(v)} = \frac{1}{5} = 0.200$$
3. Trọng số pha trộn ($\alpha = 0.5$):
   $$\text{norm}_{\text{blend}}(u_5 \xrightarrow{r_2} v) = 0.5 \times 0.500 + 0.5 \times 0.200 = 0.2500 + 0.1000 = \mathbf{0.3500}$$

$\implies$ **Tổng đóng góp của quan hệ $r_2$ vào đỉnh $v$:**
$$1 \times 0.3500 = \mathbf{0.35} \quad \mathbf{(35\%) }$$

---

#### 3.4. So Sánh Trực Quan Giữa Hai Phương Pháp

| Chỉ số | Chuẩn hóa truyền thống | Chuẩn hóa cân bằng mới (`norm_blend`) | Thay đổi |
|---|:---:|:---:|:---:|
| **Trọng số mỗi cạnh $r_1$ (Gen)** | $0.2000$ | $0.1625$ | Giảm bớt áp đảo |
| **Trọng số cạnh hiếm $r_2$ (Thuốc)** | $0.2000$ | **$0.3500$** | **Tăng $+75\%$** |
| **Tổng tỷ trọng tín hiệu $r_1$** | $80.0\%$ | $65.0\%$ | Giảm nhiễu nền |
| **Tổng tỷ trọng tín hiệu $r_2$** | $20.0\%$ | **$35.0\%$** | **Tăng từ $20\% \to 35\%$** |

</details>

<details>
<summary><b>4. Tóm Tắt Ý Nghĩa Kỹ Thuật</b></summary>

### 4. Tóm Tắt Ý Nghĩa Kỹ Thuật

Sự kết hợp giữa hai giải pháp trong Mục (1):
1. **Toán học ma trận thưa gom trước (`Sparse Aggregation First`) + `einsum` cho BDD:**
   Triệt tiêu tensor trung gian $O(E \cdot B \cdot d_{\text{sub}}^2)$ gây tràn RAM của DGL, đưa việc huấn luyện R-GCN từ lấy mẫu $0.22\% - 0.37\%$ cạnh cục bộ lên **$100\%$ cạnh toàn đồ thị trực tiếp trên GPU**.
2. **Chuẩn hóa cân bằng (`Relation-Balanced Normalization`):**
   Định lượng lại dòng truyền tin, bảo vệ các quan hệ hiếm nhưng mang tính quyết định không bị nuốt chửng bởi các quan hệ chiếm đa số.

Đây chính là tiền đề cốt lõi giúp FuseLinker+ tăng vọt MRR trên các đồ thị đa quan hệ lớn (`+104.3%` trên `hetionet_aligned` và `+92.1%` trên `suppkg_v1`), chính thức vượt qua mô hình KLaR.

</details>

</details>

---

## Giải thích cải tiến 2 — Khóa bảng nhúng LLM & Cổng đầu vào nhận biết bậc

> **"(2) Khóa Bảng Nhúng LLM (`freeze=True`) & Cổng Đầu Vào Nhận Biết Bậc (`Degree-Aware Input Gate`)"**

<details open>
<summary><b>Mở / Đóng toàn bộ phần Giải thích cải tiến 2</b></summary>

<details>
<summary><b>Tổng quan 2 nút thắt ở biểu diễn đầu vào</b></summary>

### Tổng quan 2 nút thắt ở biểu diễn đầu vào

Trong FuseLinker+, mỗi thực thể $v \in \mathcal{V}$ có hai nguồn vector đầu vào $768$ chiều từ mô hình ngôn ngữ tiền huấn luyện (LLM):
* **`name_table` ($t_v \in \mathbb{R}^{768}$):** vector mô tả tên / hồ sơ nội tại của thực thể.
* **`graphtext_table` ($g_v \in \mathbb{R}^{768}$):** vector mô tả ngữ cảnh đồ thị (các cạnh lân cận trong tập train được văn bản hóa).

Khi mở rộng sang các bài toán quy nạp (*inductive link prediction*) gồm các thực thể mới hoàn toàn ở tập kiểm thử (`c2_one_seen`, `c3_both_unseen`, có $\deg_{\text{train}}(v) = 0$), cơ chế cũ gặp **2 rào cản nghiêm trọng**:

1. **Trôi không gian ngữ nghĩa khi `freeze=False`:**
   Các thực thể xuất hiện trong tập train ($\deg > 0$) nhận gradient và bị cập nhật trực tiếp theo `node_id` trong hai bảng nhúng $N \times 768$, trong khi các thực thể mới ($\deg = 0$) không bao giờ nhận gradient. Hệ quả là nhóm "đã thấy" bị kéo dịch chuyển khỏi không gian gốc của LLM, tạo độ lệch phân phối (*representation drift*) khi so khớp với nhóm "chưa thấy".
2. **Nhiễu từ chuỗi `graphtext` rỗng ở đỉnh bậc $0$:**
   Vì đỉnh mới không có cạnh nào trong tập train, `graphtext` của nó chỉ là chuỗi mẫu rỗng (*empty boilerplate*). Tuy nhiên, cổng dung hợp cũ `GatedFusion` (khởi tạo trọng số và bias bằng $0$ nên $\gamma_v \approx 0.5$) vẫn tính $\gamma_v > 0$, tức là vẫn trộn khoảng $50\%$ tín hiệu vô nghĩa từ `graphtext` rỗng vào biểu diễn của đỉnh mới.

</details>

<details>
<summary><b>1. Cơ Chế Khóa Bảng Nhúng LLM (freeze=True) & Funnel Projectors</b></summary>

### 1. Cơ Chế Khóa Bảng Nhúng LLM (`freeze=True`) & `FunnelProjector`

#### 1.1. Đóng băng hai bảng nhúng theo `node_id`
* Trong [`train.py`](../fuselinker_plus/train.py), khi chạy cấu hình `best` / `alt-gate_hybrid` trên các đồ thị lớn (`suppkg_v1`, `hetionet_aligned`), chế độ `full_1vsall = 1` tự động bật `args.freeze = True`.
* Trong [`model.py`](../fuselinker_plus/model.py), hai bảng nhúng đầu vào sau khi chuẩn hóa (`normalize_input`) được nạp ở chế độ đóng băng hoàn toàn (`requires_grad=False`):
  ```python
  self.graphtext_table = nn.Embedding.from_pretrained(gt, freeze=self.freeze_tables)
  self.name_table = nn.Embedding.from_pretrained(nm, freeze=self.freeze_tables)
  ```
* Đồng thời, `projector_modules()` và các hàm nạp checkpoint Stage 1A/1B loại bỏ hai bảng này khỏi danh sách tham số tối ưu hóa. Như vậy, từng hàng theo `node_id` trong hai bảng $N \times 768$ gốc của LLM được giữ bất biến.

#### 1.2. Biến đổi đồng nhất qua các bộ chiếu dùng chung
Thay vì sửa trực tiếp vector đầu vào theo từng ID, mọi phép ánh xạ không gian ($768 \to 512 \to 384$) đều đi qua hai mạng `FunnelProjector` dùng chung cho **toàn bộ $N$ đỉnh**:
$$g_v = \text{graphtext\_projector}(g_v^{\text{raw}}), \qquad t_v = \text{name\_projector}(t_v^{\text{raw}})$$
$$g_{\text{unit}, v} = \frac{g_v}{\|g_v\|_2}, \qquad t_{\text{unit}, v} = \frac{t_v}{\|t_v\|_2}$$

Vì `name_projector` và `graphtext_projector` được chia sẻ chung, mọi cập nhật trọng số học được từ các đỉnh train đều áp dụng **nhất quán** lên cả các đỉnh mới ($\deg = 0$), bảo toàn sự căn chỉnh ngữ nghĩa giữa tập train và tập test.

> **Liên kết với Cải tiến 3:** Việc khóa bảng nhúng giúp giữ không gian LLM nhưng làm giảm khả năng ghi nhớ đặc trưng cục bộ trên đồ thị lớn ($20\text{k}$–$39\text{k}$ đỉnh). Vì vậy, mô hình kết hợp thêm `struct_emb` có mặt nạ bậc ở Cải tiến 3 để chỉ cấp bộ nhớ cấu trúc riêng cho đỉnh có $\deg > 0$.

</details>

<details>
<summary><b>2. Cơ Chế Cổng Đầu Vào Nhận Biết Bậc (Degree-Aware Input Gate)</b></summary>

### 2. Cơ Chế Cổng Đầu Vào Nhận Biết Bậc (`Degree-Aware Input Gate`)

#### 2.1. Ghi nhận bậc huấn luyện (`has_deg`)
Khi khởi tạo mô hình trong `build_model()`, hàm `set_train_degrees(kg.train_degree)` lưu một buffer nhị phân `has_deg` $\in \{0, 1\}^{N \times 1}$ chỉ phụ thuộc vào đồ thị huấn luyện (tuyệt đối không dùng bậc valid/test):
$$\text{has\_deg}(v) = \mathbb{I}\big(\deg_{\text{train}}(v) > 0\big)$$

#### 2.2. Công thức cổng hiệu dụng $\gamma_{\text{eff}}(v)$
Trong `forward_full_1vsall()` ([`model.py`](../fuselinker_plus/model.py)):
1. `GatedFusion` tính vector cổng thô từ đầu ra chưa chuẩn hóa $(g_v, t_v)$:
   $$\gamma_v = \sigma\big(W_\gamma [\, g_v ;\, t_v \,] + b_\gamma\big) \in (0, 1)^{d}$$
2. Nhân trực tiếp với mặt nạ bậc `self.has_deg`:
   $$\gamma_{\text{eff}}(v) = \gamma_v \odot \text{has\_deg}(v) = \gamma_v \odot \mathbb{I}\big(\deg_{\text{train}}(v) > 0\big)$$
3. Tổng hợp vector đầu vào trước khi đưa vào nhánh đồ thị (kèm hệ số tỷ lệ `fusion_scale` $= \sqrt{d}$ và phần dư cấu trúc $s_{\text{res}, v}$ từ Cải tiến 3):
   $$z_v = \Big( \gamma_{\text{eff}}(v) \odot g_{\text{unit}, v} + \big(1 - \gamma_{\text{eff}}(v)\big) \odot t_{\text{unit}, v} \Big) \cdot \sqrt{d} + s_{\text{res}, v}$$

#### 2.3. Tác động lên từng nhóm đỉnh

| Nhóm thực thể | $\deg_{\text{train}}(v)$ | $\gamma_{\text{eff}}(v)$ | Biểu diễn đầu vào $z_v$ | Ý nghĩa |
|---|:---:|:---:|---|---|
| **Đỉnh đã thấy** (`c1_train_seen`) | $> 0$ | $\gamma_v$ | $(\gamma_v \odot g_{\text{unit}, v} + (1 - \gamma_v) \odot t_{\text{unit}, v})\sqrt{d} + s_{\text{res}, v}$ | Tự động cân bằng giữa ngữ cảnh đồ thị và mô tả nội tại |
| **Đỉnh mới / cô lập** (`c2_one_seen`, `c3_both_unseen`) | $= 0$ | $\mathbf{0}$ | $t_{\text{unit}, v} \cdot \sqrt{d}$ (do $s_{\text{res}, v} = \mathbf{0}$) | **Loại bỏ $100\%$ `graphtext` rỗng**, dùng **$100\%$ `text`** (`t_unit`) |

Ngoài ra, nhánh giả lập cold-start trong lúc train cũng tạo `z_cold = t_unit * self.fusion_scale` (tức $\gamma_{\text{eff}} = 0$, $s_{\text{res}} = \mathbf{0}$) cho các node đang có cạnh, giúp `name_projector` và các tầng GNN quen với việc suy luận hoàn toàn từ `text`.

</details>

<details>
<summary><b>3. Tóm Tắt Ý Nghĩa Kỹ Thuật</b></summary>

### 3. Tóm Tắt Ý Nghĩa Kỹ Thuật

1. **`freeze=True` + `FunnelProjector` dùng chung:** Ngăn hiện tượng trôi biểu diễn theo `node_id`, giữ không gian ngữ nghĩa LLM đồng bộ tuyệt đối giữa đỉnh trong tập train và đỉnh mới ở tập test.
2. **Degree-Aware Input Gate ($\gamma_{\text{eff}} = \gamma_v \odot \mathbb{I}(\deg > 0)$):** Dựa trên một quy tắc đơn giản nhưng quyết định — đỉnh bậc $0$ không có thông tin lân cận thực sự, nên triệt tiêu hoàn toàn `graphtext` rỗng và giao $100\%$ quyền biểu diễn cho thông tin văn bản nội tại (`t_unit`).

</details>

</details>

Các tác vụ nền đã hoàn tất xử lý. Phần giải thích chi tiết về mặt toán học và ví dụ số học cho **Mục (1), Phần 2.2** đã được trình bày đầy đủ ở trên.

Nếu bạn cần giải thích sâu thêm phần nào (ví dụ: cách triển khai code thực tế trong [model.py](file:///home/anhlq/Documents/2026-ltt/fuselinker_plus/model.py#L53-L134) hay các mục tiếp theo từ **(2) đến (5)** trong Phần 2.2), bạn cứ cho mình biết nhé!
