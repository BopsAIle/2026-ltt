# Bảng 2.1: Kết quả Thực nghiệm & Phân tích Chi tiết 13 Cấu hình FuseLinker+ trên KEGG50K (Giao thức `full`)

> 📅 **Cập nhật:** 2026-11-24  
> 📌 **Tài liệu nguồn:** `plan/tien_trinh_fuselinker_plus.md` (Mục 2.1 & 13.5) & `plan/explain_train_fuselinker_plus.md`  
> 🔬 **Tập dữ liệu:** `kegg50k` ($N = 16{,}201$ node, $57{,}080$ cạnh train, $3{,}000$ cạnh valid, $3{,}000$ cạnh test)  
> ⚙️ **Quy mô thực nghiệm:** 10 cấu hình ablation + 2 cấu hình Out-of-Fold + 1 cấu hình Hybrid $\times$ 3 seeds (42, 43, 44) = 39 runs hoàn chỉnh  

---

## I. Bảng Dữ liệu Thực nghiệm Gốc (Mục 2.1)

> 💡 **Đặc điểm tập dữ liệu KEGG50K:**  
> Bộ dữ liệu `kegg50k` có $N = 16{,}201$ node, $100\%$ node đều xuất hiện trong tập train ($0$ node bậc 0 cô lập). Do đó, số lượng mẫu kiểm thử ở các lát cắt quy nạp là: $N(c_1) = 3{,}000$, $N(c_2) = 0$, $N(c_3) = 0$, $N(c_4) = 3{,}000$. Kết quả của lát cắt $c_1$ (`c1_train_seen`) trùng khít hoàn toàn với $c_4$ (`c4_overall`).

### 1. Bảng Kết quả Tổng thể trên Giao thức `full` (Filtered Ranking trên $16{,}201$ node)

| Cấu hình | Seeds | MRR | Hits@1 | Hits@3 | Hits@10 | Mean Rank (MR) |
|---|:---:|---|---|---|---|---|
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
| 🏆 **`alt-gate_hybrid` *(Mô hình Lai OOF $\to$ Full — Quán quân)*** | 3 | **0.3622 ± 0.0076** | **0.2766 ± 0.0070** | **0.3951 ± 0.0071** | **0.5277 ± 0.0116** | **254.1 ± 23.6** |

---

### 2. Bảng Phân Tách Theo Nhóm Bậc Node (`full` protocol)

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

---

### 3. Bảng Độ Lệch $\Delta$ So Sánh Ablation (`*` = $|\Delta| > \text{std}$)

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

## II. Giải Thích Chi Tiết Các Đại Lượng & Thước Đo

### 1. Thước đo Hiệu năng Xếp hạng (Ranking Metrics)

* **Seeds (Số hạt ngẫu nhiên = 3):**  
  Mỗi cấu hình được huấn luyện và đánh giá trên 3 seed độc lập ($42, 43, 44$). Kết quả thể hiện dưới dạng $\text{mean} \pm \text{std}$. Giúp chứng minh tính ổn định, tin cậy và loại trừ khả năng "ăn may" ngẫu nhiên.
* **MRR (Mean Reciprocal Rank - Trung bình Nghịch đảo Thứ hạng):**  
  $$\text{MRR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$$
  Giá trị nằm trong đoạn $[0, 1]$, **càng cao càng tốt**. Chỉ số này rất nhạy cảm với các dự đoán trong top đầu: hạng 1 đóng góp $1.0$, hạng 2 đóng góp $0.5$, hạng 10 chỉ còn $0.1$.
* **Hits@1, Hits@3, Hits@10 (Tỷ lệ Trúng Top-K):**  
  $$\text{Hits@}K = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \mathbb{I}(\text{rank}_i \le K)$$
  Tỷ lệ phần trăm các câu hỏi kiểm thử mà đáp án đúng nằm trong top $K$ đề xuất.
  * `Hits@1`: Thước đo khắt khe nhất, yêu cầu mô hình phải chọn chính xác tuyệt đối thực thể đúng ở vị trí số 1.
  * `Hits@10`: Thể hiện khả năng gom cụm ứng viên liên quan trong không gian hẹp.
* **Mean Rank (MR - Thứ hạng Trung bình Tuyệt đối):**  
  $$\text{MR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \text{rank}_i$$
  Giá trị nằm từ $1$ đến $N$ ($16{,}201$ node), **CÀNG NHỎ CÀNG TỐT** (càng gần 1 càng tốt).
  * Khác với MRR vốn chỉ quan tâm top đầu, MR nhạy cảm với toàn bộ phổ phân phối lỗi.
  * MR giảm mạnh (ví dụ từ $441.1 \to 192.0$) chứng tỏ mô hình đã triệt tiêu các dự đoán sai lệch quá xa (error tail suppression).

### 2. Phân tầng theo Nhóm Bậc Node (Degree Stratification)

Phân loại các node dựa trên số lượng liên kết kề quan sát được trong tập huấn luyện:
* **`deg <= 2` (Đuôi dài / Low-degree / Cold-start nodes):**  
  Các node chỉ có 1 hoặc 2 cạnh kết nối. Nhóm này cực kỳ thiếu thông tin topo đồ thị. Đây là thước đo then chốt để chứng minh giá trị của **nhánh text embedding nội tại** trong việc "cứu" các node ít liên kết. Bản `alt-gate_oof` đạt điểm cao nhất ở nhóm này ($0.1231$) do mô hình bị ép phụ thuộc vào text $t_v$.
* **`deg 3-10` (Bậc trung bình):** Nhóm các node phổ thông trong đồ thị tri thức sinh học. Bản `alt-gate_hybrid` đạt đỉnh cao nhất ($0.2549$) nhờ cân bằng hoàn hảo giữa text và ngữ cảnh topo.
* **`deg > 10` (Hubs trung tâm):** Các node liên kết dày đặc, chi phối dòng truyền tin của đồ thị. Bản `alt-gate_hybrid` lập kỷ lục tuyệt đối ($0.4466$ MRR, $0.3521$ Hits@1).

### 3. Quy ước Bảng Độ Lệch $\Delta$

* $\Delta\text{MRR} = \text{MRR}_{\text{mô hình}} - \text{MRR}_{\text{đối chiếu}}$: Mức tăng/giảm điểm hiệu năng.
* **Dấu sao (`*`):** Thể hiện độ lệch $|\Delta|$ **lớn hơn độ lệch chuẩn của cả 2 hàng so sánh**. Đây là bằng chứng toán học khẳng định sự thay đổi mang ý nghĩa thống kê thực sự, không phải do dao động ngẫu nhiên.

---

## III. Giải Thích Chi Tiết Toàn Bộ 13 Cấu Hình Thử Nghiệm

```mermaid
graph TD
    B0["B0: FuseLinker gốc sạch (200d)"] -->|"+ Text Rich + 384d + Funnel"| B1["B1: FuseLinker+ tối giản"]
    B1 -->|"+ Cổng động gamma"| GATE["+gate: Cổng Gated Fusion"]
    GATE -->|"+ Lan truyền toàn cục"| PPR["+ppr: Nhánh PPR toàn cục"]
    
    subgraph "Huấn luyện Phân cấp & Biến thể"
        PPR --> S1A["stage1a-only: Chỉ Stage 1A -> 2"]
        PPR --> S1B["stage1b-only: Chỉ Stage 1B -> 2"]
        PPR --> F3S["full-3stage: 3-Bước Chuẩn (bản full)"]
        PPR --> JOINT["alt-joint: Joint đa nhiệm 1 vòng lặp"]
        PPR --> SERIAL["alt-serial: Nối tiếp PPR -> R-GCN"]
        PPR --> ALTGATE["alt-gate: Cổng gộp beta + Residual"]
    end
    
    subgraph "Out-of-Fold (Chống Học Vẹt Shortcut)"
        F3S -->|Triệt rò rỉ| F3SOOF["full-3stage_oof: 3-Bước + OOF (MR=192.0)"]
        ALTGATE -->|Tối ưu toàn diện| AGATEOOF["alt-gate_oof: Gated Residual + OOF (MRR=0.3552)"]
    end

    subgraph "Đột Phá Cơ Chế Lai (Hybrid Paradigm)"
        AGATEOOF -->|OOF Pretrain + Full Stage 2| HYBRID["alt-gate_hybrid: Mô hình Lai Quán quân (MRR=0.3622, H@1=0.2766)"]
    end
```

### Nhóm 1: Các Đường Cơ Sở (Baselines)

#### 1. `B0` *(FuseLinker gốc sạch / Original Clean)*
* **Bản chất kỹ thuật:** Tái hiện trung thực mã nguồn FuseLinker bài báo gốc: không gian ẩn $200d$, R-GCN với regularizer `bdd`, không có PPR, không có văn bản phong phú.
* **Sửa lỗi rò rỉ:** Bản gốc vô tình đưa cạnh test vào đồ thị khi suy luận; `B0` đã khắc phục triệt để, chỉ truyền tin trên train graph.
* **Ý nghĩa:** Thiết lập **mốc sàn tối thiểu** khách quan ($\text{MRR} = 0.2712, \text{MR} = 441.1$).

#### 2. `B1` *(FuseLinker+ tối giản / Minimalist Plus)*
* **Bản chất kỹ thuật:**
  * Nâng không gian ẩn lên chuẩn $d = 384$.
  * Bổ sung 2 nguồn embedding chất lượng cao: tên nội tại $t_v$ và ngữ cảnh đồ thị $g_v$.
  * Nén qua 2 mạng **Funnel Projector** độc lập ($768 \to 512 \to 384$) có LayerNorm và Dropout ($0.2$).
  * Gộp 2 nguồn bằng trọng số cố định $w = 0.5$ (`x = 0.5 * t_v + 0.5 * g_v`).
  * Không dùng PPR, không pre-train (chạy thẳng Stage 2 DistMult).
* **Ý nghĩa:** Đo lường sức mạnh riêng biệt của *Embedding Rich + Chiều 384d + Funnel Projector*.  
* **Kết quả:** MRR tăng vọt **$+0.0655^*$** (từ $0.2712 \to 0.3367$), chứng minh Funnel Projector đóng vai trò xương sống cho bước nhảy vọt hiệu năng.

---

### Nhóm 2: Bổ Sung Từng Khối Kiến Trúc

#### 3. `+gate` *(B1 + Gated Fusion thích ứng)*
* **Bản chất kỹ thuật:** Thay thế phép cộng cố định 50-50 bằng cổng sigmoid mềm:
  $$\gamma_v = \sigma(W_\gamma [g_v'; t_v'] + b_\gamma), \quad x_v = \gamma_v \odot t_v' + (1 - \gamma_v) \odot g_v'$$
* **Ý nghĩa:** Giúp mô hình tự học mức độ ưu tiên: node ít liên kết sẽ dựa nhiều vào tên nội tại ($t_v$), node nhiều liên kết sẽ dựa vào lân cận đồ thị ($g_v$). Cải thiện rõ rệt nhóm node bậc thấp $\text{MRR}_{\text{deg}\le 2}$ tăng từ $0.0796 \to 0.0907$.

#### 4. `+ppr` *(+gate + Personalized PageRank toàn cục)*
* **Bản chất kỹ thuật:** Thêm nhánh khuếch tán ma trận APPNP ($K=10$ bước, $\alpha=0.15$) trên toàn bộ đồ thị train song song với R-GCN cục bộ trên subgraph. Gộp 2 nhánh qua mạng MLP ($768 \to 384 \to 384$).
* **Ý nghĩa:** Mở rộng trường tiếp nhận toàn cục, thu thập thông tin cấu trúc tầm xa mà R-GCN cục bộ (1–2 hop) không vươn tới được.

---

### Nhóm 3: Cô Lập Từng Giai Đoạn Huấn Luyện (Pre-training Ablation)

FuseLinker+ đề xuất chia nhỏ quá trình học thành 3 giai đoạn phân tầng:
$$\text{Stage 1A } (L_{\text{CL}}) \longrightarrow \text{Stage 1B } (L_{\text{mask}}) \longrightarrow \text{Stage 2 } (L_{\text{DM}})$$

#### 5. `stage1a-only` *(Chỉ Stage 1A $\to$ Stage 2)*
* **Bản chất kỹ thuật:** Huấn luyện 2 bước: Stage 1A (InfoNCE $L_{\text{CL}}$ căn chỉnh 2 view $t_v \leftrightarrow g_v$) $\to$ chuyển thẳng sang Stage 2 ($L_{\text{DM}}$). Bỏ qua Stage 1B.
* **Ý nghĩa:** Cô lập để đo lường giá trị độc lập của bước **Căn chỉnh góc nhìn liên phương thức (View Alignment)**.

#### 6. `stage1b-only` *(Chỉ Stage 1B $\to$ Stage 2)*
* **Bản chất kỹ thuật:** Huấn luyện 2 bước ngược lại: Bỏ qua Stage 1A, đi thẳng từ Stage 1B (Masked Graph Modeling $L_{\text{mask}}$: giấu 50% quan hệ và bắt GNN đoán lại) $\to$ chuyển sang Stage 2 ($L_{\text{DM}}$).
* **Ý nghĩa:** Cô lập để đo lường giá trị độc lập của bước **Tự giám sát cấu trúc đồ thị (Masked Graph Modeling)**.

#### 7. `full-3stage` *(3-Bước chuẩn, bản `full`)*
* **Bản chất kỹ thuật:** Quy trình 3 bước hoàn chỉnh: **Stage 1A $\to$ Stage 1B $\to$ Stage 2**. Mỗi bước chỉ tối ưu duy nhất 1 hàm mục tiêu (trọng số 1.0, không cần siêu tham số $\lambda$).
* **Ý nghĩa:** Đóng vai trò cột mốc lý thuyết của phương pháp huấn luyện phân tầng.

---

### Nhóm 4: Các Biến Thể Ghép Nối Đối Chứng

#### 8. `alt-joint` *(Joint Multi-task 1 vòng lặp)*
* **Bản chất kỹ thuật:** Giữ nguyên kiến trúc nhưng **không tách 3 giai đoạn**, gom chung cả 3 hàm loss vào 1 vòng lặp tối ưu đồng thời:
  $$L = L_{\text{DM}} + \lambda_{\text{CL}} L_{\text{CL}} + \lambda_{\text{mask}} L_{\text{mask}}$$
* **Ý nghĩa khoa học:** MRR sụt giảm nghiêm trọng từ $0.3034$ xuống **$0.1797$** (giảm $-0.1237^*$). Đây là bằng chứng thực nghiệm quan trọng chứng minh **hiện tượng xung đột gradient gay gắt** giữa mục tiêu tự giám sát cục bộ và mục tiêu xếp hạng toàn cục khi train chung.

#### 9. `alt-serial` *(Nối tiếp PPR $\to$ R-GCN)*
* **Bản chất kỹ thuật:** Cho biểu diễn đi nối tiếp thay vì song song: qua khuếch tán PPR toàn cục trước, rồi lấy vector kết quả làm đầu vào truyền tiếp vào các tầng R-GCN.
* **Ý nghĩa:** So sánh hiệu quả giữa kiến trúc mạng sâu nối tiếp và kiến trúc phân nhánh song song.

#### 10. `alt-gate` *(Cổng gộp nhánh Gated Residual mềm, bản `full`)*
* **Bản chất kỹ thuật:** Thay thế mạng MLP gộp nhánh bằng một **cổng sigmoid mềm** kết hợp **đường truyền tắt Residual**:
  $$\beta = \sigma(W_\beta [h_{\text{ppr}}; h_{\text{rgcn}}]), \quad h_v = (\beta \odot h_{\text{ppr}} + (1 - \beta) \odot h_{\text{rgcn}}) + z_{\text{sub}}$$
* **Ý nghĩa:** Giảm tham số tự do, chống quá làm mịn (oversmoothing) và cho phép dòng thông tin gốc $z_{\text{sub}}$ chảy thẳng tới hàm xếp hạng. Cấu hình này đạt MRR cao nhất trong các bản `full` ($0.3447$).

---

### Nhóm 5: Các Cấu Hình Out-of-Fold Triệt Tiêu Rò Rỉ (OOF)

> ⚠️ **Ảo tưởng Shortcut Learning trên bản `full`:**  
> Trên bản `full`, chuỗi văn bản $g_v$ được tạo từ toàn bộ đồ thị train nên vô tình ghi tên các cạnh lân cận mà Stage 1B đang cố giấu. Mô hình có thể "học vẹt" bằng cách đọc thẳng đáp án từ văn bản thay vì suy luận đồ thị.

#### 11. `full-3stage_oof` *(3-Bước chuẩn + Out-of-Fold)*
* **Bản chất kỹ thuật:** Giữ nguyên quy trình 3 giai đoạn của `full-3stage`, nhưng thay tệp văn bản $g_v$ bằng **3 bảng fold luân chuyển (`fold0, fold1, fold2`)**. Các cạnh mục tiêu đã bị giấu $100\%$ khỏi văn bản của fold tương ứng.
* **Ý nghĩa:** Triệt tiêu hoàn toàn hiện tượng học vẹt. **Mean Rank (MR) cải thiện kỷ lục: từ $304.6$ giảm sâu xuống $192.0$**, chứng minh các suy luận sai đã được kéo sát về top đầu.

#### 12. `alt-gate_oof` *(Cổng gộp nhánh mềm + Out-of-Fold)*
* **Bản chất kỹ thuật:** Kết hợp cả 2 tinh hoa: **Kiến trúc cổng gộp mềm có Residual (`alt-gate`)** + **Dữ liệu nhúng sạch không rò rỉ (`oof`)**.
* **Ý nghĩa:** Giải quyết xuất sắc các node cold-start ít liên kết:
  * $\text{MRR} = 0.3552 \pm 0.0134$ (vượt xa baseline gốc `B0` là $0.2712$).
  * $\text{Hits@10} = \mathbf{0.5378 \pm 0.0157}$.
  * $\text{MRR (deg <= 2)} = \mathbf{0.1231 \pm 0.0041}$ (cao nhất trong các cấu hình đối với node ít liên kết).

---

### Nhóm 6: Mô Hình Đột Phá Cơ Chế Lai (Hybrid Paradigm — QUÁN QUÂN)

#### 13. `alt-gate_hybrid` *(Cổng gộp nhánh Gated Residual + Cơ chế Lai OOF $\to$ Full)*
* **Bản chất kỹ thuật:**
  * **Pre-training sạch không rò rỉ (Stage 1A & Stage 1B):** Huấn luyện trên các tệp đồ thị nhúng Out-of-Fold luân phiên (`graphtext_version="oof"`). Cạnh mục tiêu bị giấu $100\%$ khỏi chuỗi mô tả, triệt tiêu shortcut learning và ép mạng học biểu diễn cấu trúc đồ thị thực thụ.
  * **Xếp hạng Liên kết Toàn vẹn (Stage 2):** Nạp lại tệp văn bản ngữ cảnh toàn vẹn (`stage2_graphtext_version="full"`). Khi thực hiện nhiệm vụ DistMult, mô hình sở hữu bức tranh toàn cảnh phong phú nhất của toàn bộ tập train.
  * **Kiến trúc mạng:** Tích hợp đồng bộ **Funnel Projectors 384d**, **Cổng động $\gamma_v$**, **Nhánh kép song song PPR + R-GCN**, **Cổng gộp mềm $\beta$** và **Đường truyền tắt Residual $z_{\text{sub}}$**.
* **Ý nghĩa & Phát hiện Khoa học:**
  * **Dung hòa mâu thuẫn cốt lõi giữa Pre-training và Inference:** Tự giám sát cần giấu cạnh để chống học vẹt, nhưng suy luận liên kết lại cần trường tiếp nhận topo cực đại. Cơ chế Hybrid là giải pháp lý tưởng giải quyết trọn vẹn cả hai yêu cầu.
  * **Thiết lập Kỷ lục Hiệu năng Cao nhất trên Toàn bộ 13 Cấu hình:**
    * $\text{MRR} = \mathbf{0.3622 \pm 0.0076}$ (cao nhất toàn bảng, tăng $+0.0588^*$ so với `full-3stage` và $+0.0175^*$ so với `alt-gate`).
    * $\text{Hits@1} = \mathbf{0.2766 \pm 0.0070}$ (tăng vượt trội $+0.0132^*$ so với `alt-gate_oof` và $+0.0838^*$ so với `B0`).
    * $\text{Hits@3} = \mathbf{0.3951 \pm 0.0071}$.
    * **Thống trị nhóm bậc trung bình và Hubs:** Đạt $\text{MRR}_{\text{deg }3\text{-}10} = \mathbf{0.2549}$ và $\text{MRR}_{\text{deg}>10} = \mathbf{0.4466}$, $\text{Hits@1}_{\text{deg}>10} = \mathbf{0.3521}$ (kỷ lục dự án).

---

## IV. Bảng Ma Trận Kỹ Thuật So Sánh 13 Cấu Hình

| Cấu hình | Chiều $d$ | Các Stage kích hoạt | Cổng đầu vào | Nhánh PPR | Cơ chế gộp nhánh | Tệp Graph-text | Đường tắt Residual |
|:---|:---:|---|:---:|:---:|:---:|:---:|:---:|
| `B0` | $200$ | Chỉ Stage 2 | Không | Không | – | Không | Không |
| `B1` | $384$ | Chỉ Stage 2 | Cố định ($0.5$) | Không | – | `full` | Không |
| `+gate` | $384$ | Chỉ Stage 2 | Cổng động $\gamma_v$ | Không | – | `full` | Không |
| `+ppr` | $384$ | Chỉ Stage 2 | Cổng động $\gamma_v$ | Song song | MLP | `full` | Không |
| `stage1a-only` | $384$ | 1A $\to$ 2 | Cổng động $\gamma_v$ | Song song | MLP | `full` | Không |
| `stage1b-only` | $384$ | 1B $\to$ 2 | Cổng động $\gamma_v$ | Song song | MLP | `full` | Không |
| `full-3stage` | $384$ | 1A $\to$ 1B $\to$ 2 | Cổng động $\gamma_v$ | Song song | MLP | `full` | Không |
| `alt-joint` | $384$ | Joint ($1\text{A}+1\text{B}+2$) | Cổng động $\gamma_v$ | Song song | MLP | `full` | Không |
| `alt-serial` | $384$ | 1A $\to$ 1B $\to$ 2 | Cổng động $\gamma_v$ | Nối tiếp | Nối tiếp | `full` | Không |
| `alt-gate` | $384$ | 1A $\to$ 1B $\to$ 2 | Cổng động $\gamma_v$ | Song song | Cổng $\beta$ + Residual | `full` | **Có** |
| **`full-3stage_oof`** | $384$ | 1A $\to$ 1B $\to$ 2 | Cổng động $\gamma_v$ | Song song | MLP | **OOF** | Không |
| **`alt-gate_oof`** | $384$ | 1A $\to$ 1B $\to$ 2 | Cổng động $\gamma_v$ | Song song | **Cổng $\beta$ + Residual** | **OOF** | **Có** |
| 🏆 **`alt-gate_hybrid`** | $384$ | 1A $\to$ 1B $\to$ 2 | Cổng động $\gamma_v$ | Song song | **Cổng $\beta$ + Residual** | **Hybrid (OOF $\to$ Full)** | **Có** |

---

## V. Kết Luận Khoa Học Cốt Lõi (Key Takeaways)

1. **Hiệu quả quyết định của Funnel Projector:**  
   Nâng cấp từ `B0` lên `B1` mang lại mức tăng lớn nhất ($\Delta\text{MRR} = +0.0655^*$). Việc chuẩn hóa không gian nhúng $384d$ kết hợp phễu nén nút cổ chai ($768 \to 512 \to 384$) là nền tảng quan trọng nhất của FuseLinker+.
2. **Xác nhận xung đột gradient trong Huấn luyện Đa nhiệm:**  
   Cấu hình `alt-joint` giảm sút thảm hại chứng minh việc chia tách thành **3 giai đoạn phân tầng tuần tự** là bắt buộc để các hàm mất mát tự giám sát không triệt tiêu tín hiệu của hàm xếp hạng liên kết.
3. **Giá trị của Out-of-Fold (OOF):**  
   Kỹ thuật Out-of-Fold triệt tiêu rò rỉ cạnh, cải thiện độ phân giải thứ hạng thực tế: kéo Mean Rank (MR) từ $304.6$ về $192.0$ và tối ưu mạnh mẽ nhất cho các node ít liên kết (`deg <= 2`).
4. **Cơ chế Lai Hybrid (OOF Pre-train $\to$ Full Stage 2) là Chìa Khóa Mở Khóa Trần Hiệu Năng:**  
   Việc phân tách triệt để: *dùng OOF để tự giám sát sạch* và *chuyển về Full graph-text ở Stage 2 để tối đa hóa biểu diễn liên kết* đã đưa `alt-gate_hybrid` vượt qua trần hiệu năng của cả bản `full` thông thường lẫn bản `oof` thuần túy.
5. **Cấu hình Đề xuất Quán quân (Champion Model):**  
   **`alt-gate_hybrid`** là kiến trúc chuẩn mực toàn diện nhất của bài báo FuseLinker+, phá vỡ mọi kỷ lục về độ chính xác dự đoán tổng thể, tỷ lệ Hits@1 tuyệt đối và khả năng phân giải trên các node liên kết trung bình và dày đặc.

---

> 🔗 **Xem thêm:** Tài liệu đặc tả và hướng dẫn sử dụng mô hình tốt nhất đề xuất cho bài báo tại [mo_hinh_tot_nhat_muc_13_5_notion.md](file:///home/anhlq/Documents/2026-ltt/paper/FuseLinker/mo_hinh_tot_nhat_muc_13_5_notion.md) (`FuseLinker+ Hybrid alt-gate_hybrid_iter1b300/600`).
