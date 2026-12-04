# Cơ Chế Out-of-Fold (OOF) & Bản Chất Kỹ Thuật của "Fold" Trong FuseLinker+

Tài liệu này giải thích chi tiết, toàn diện về khái niệm **Fold**, hiện tượng **Rò rỉ văn bản / Học đường tắt (Shortcut Learning)**, và cơ chế **Out-of-Fold (OOF) Training & Evaluation** được áp dụng trong dự án **FuseLinker+**.

---

## 1. Khái niệm Cốt lõi: "Fold" trong FuseLinker+ là gì?

Trong học máy truyền thống, "Fold" thường được hiểu là kỹ thuật phân chia dữ liệu để đánh giá chéo ($K$-Fold Cross Validation). Tuy nhiên, trong dự án **FuseLinker+**, **Fold** được sử dụng với một vai trò kiến trúc hoàn toàn khác:

> **Out-of-Fold (OOF) trong FuseLinker+ là cơ chế phân tách và luân chuyển dữ liệu đa phương thức (Multimodal Data-Splitting Mechanism), được thiết kế chuyên biệt để triệt tiêu hiện tượng rò rỉ thông tin (Data Leakage) và ngăn chặn mạng nơ-ron học vẹt (Shortcut Learning) khi kết hợp giữa Mô hình ngôn ngữ lớn (LLM Text) và Mạng nơ-ron đồ thị (GNN).**

Cụ thể, tập cạnh huấn luyện $E_{\text{train}}$ được chia ngẫu nhiên thành **3 phần độc lập** ($K = 3$ folds, đánh số $0, 1, 2$ hoặc $1, 2, 3$), được lưu trữ tại `fp_folds.tsv`.

---

## 2. Nguồn gốc Vấn đề: Hiện tượng Shortcut Learning trên bản `full`

Để hiểu tại sao cần Fold, trước hết phải hiểu mô hình FuseLinker+ tiếp nhận dữ liệu đầu vào như thế nào:

### 2.1. Hai nguồn vector nhúng của mỗi node
1. **$t_v$ (Text Embedding nội tại / Intrinsic View):**
   * Mã hóa hồ sơ thuộc tính bản thể của node (tên chuẩn, tên đồng nghĩa, họ gen/protein, định nghĩa phân loại).
   * **Tuyệt đối không chứa cạnh đồ thị** $\to$ Nguồn này luôn sạch sẽ 100%.
2. **$g_v$ (Graph-text Embedding ngữ cảnh / Extrinsic View):**
   * Mã hóa các mối quan hệ lân cận $1$-hop của node trong đồ thị dưới dạng ngôn ngữ tự nhiên.
   * *Ví dụ cho gen PLCE1:*
     ```text
     Graph Context: Node 'PLCE1 (phospholipase C epsilon 1)' (Gene) has 9 connections.
     is part of pathways: Inositol phosphate metabolism; Phosphatidylinositol signaling...
     is associated with diseases: Nephrotic syndrome.
     ```

### 2.2. Cơ chế "Đọc lén" trên bản văn bản đầy đủ (`full`)
* Ở phiên bản ban đầu (`fp_graphtext_rich_<encoder>_768_full.npy`), văn bản $g_v$ được tổng hợp từ **toàn bộ tập train**.
* Do đó, nếu trong tập train có cạnh $(s, r, o)$ (ví dụ: `PLCE1` $\to$ `associated_with` $\to$ `Nephrotic syndrome`), thì trong câu văn bản của node $s$ **đã in sẵn tên của node $o$**.
* Khi bước vào huấn luyện ở **Stage 1B (Masked Graph Modeling)**:
  * Nhiệm vụ của mô hình là: giấu cạnh $(s, r, o)$ khỏi đồ thị con $g_{\text{sub}}$, bắt mô hình truyền tin qua các lớp R-GCN để suy luận ra loại quan hệ $r$.
  * Nhưng vì mạng nơ-ron nhận cả vector $g_s$ (vốn đã chứa chữ $o$), nó phát hiện ra một **"đường tắt gian lận" (Shortcut)**:
    $$\text{"Chỉ cần đọc lén tên node } o \text{ trong chuỗi text } g_s \text{ là đoán đúng } 100\% \text{ quan hệ } r\text{, không cần truyền tin qua GNN!"}$$

### 2.3. Hậu quả thực nghiệm của Shortcut Learning
1. **Học vẹt trên tập train:** Mô hình nhanh chóng đạt loss rất thấp ở Stage 1B trên tập train.
2. **Bùng nổ loss trên tập valid:** Khi kiểm tra trên tập valid (nơi không có đường tắt), hàm mất mát $L_{\text{mask}}$ **vọt từ $0.5785$ lên tới $1.4921$** chỉ sau $900$ iterations trên `kegg50k`.
3. **GNN bị triệt tiêu năng lực:** Do mạng MLP gộp nhánh đã quen ỷ lại vào text, các tầng R-GCN không học được các quy luật truyền tin cấu trúc, khiến hiệu năng xếp hạng ở Stage 2 bị suy giảm nặng nề.

---

## 3. Thiết kế Kỹ thuật & Quy Trình Huấn Luyện Luân Phiên 3 Fold

Để tước đoạt hoàn toàn "đường tắt" này, quy trình Out-of-Fold được thiết kế chặt chẽ như sau:

```text
Tập cạnh huấn luyện E_train:
[============================= 100% cạnh =============================]
|------ Fold 0 (33.3%) ------|------ Fold 1 (33.3%) ------|------ Fold 2 (33.3%) ------|
```

### 3.1. Nguyên tắc cốt lõi: Tạo Graph Embedding từ 2 Fold, Chấm điểm trên 1 Fold còn lại

Đúng như nguyên lý Out-of-Fold, tại bất kỳ thời điểm nào:
* **Tạo Graph Text Embedding:** Chỉ dùng các cạnh từ **2 fold** kết hợp lại.
* **Mục tiêu chấm điểm & tính loss:** Bắt buộc rút ra từ **1 fold còn lại** (fold đã bị giấu $100\%$ khỏi văn bản).

Cụ thể, chu trình huấn luyện diễn ra qua 3 trạng thái luân phiên:

| Lượt (Chu kỳ) | 2 Fold dùng để tạo Graph Embedding ($G_k$) | 1 Fold dùng làm đối tượng Chấm điểm & Train ($L_{\text{mask}}, L_{\text{DM}}$) | Hiện tượng Rò rỉ Văn bản |
|:---:|:---|:---|:---:|
| **Lượt 1** | Dùng cạnh của **Fold 1 + Fold 2** | Chấm điểm & tối ưu loss trên các cạnh thuộc **Fold 0** | **KHÔNG** (Fold 0 hoàn toàn vắng mặt trong text) |
| **Lượt 2** | Dùng cạnh của **Fold 0 + Fold 2** | Chấm điểm & tối ưu loss trên các cạnh thuộc **Fold 1** | **KHÔNG** (Fold 1 hoàn toàn vắng mặt trong text) |
| **Lượt 3** | Dùng cạnh của **Fold 0 + Fold 1** | Chấm điểm & tối ưu loss trên các cạnh thuộc **Fold 2** | **KHÔNG** (Fold 2 hoàn toàn vắng mặt trong text) |

Trong quá trình huấn luyện, vòng lặp cập nhật gradient (`train.py`) luân chuyển liên tục qua từng iteration:
$$\text{Fold 0} \longrightarrow \text{Fold 1} \longrightarrow \text{Fold 2} \longrightarrow \text{Fold 0} \dots$$

👉 **Ý nghĩa kỹ thuật:**
1. **$100\%$ các cạnh train đều được học:** Qua 3 lượt, không có cạnh nào bị bỏ rơi.
2. **Không bao giờ bị rò rỉ:** Tại mỗi bước cập nhật, cạnh mà mô hình đang phải đoán luôn bị giấu $100\%$ khỏi đoạn văn bản mà mô hình đang được đọc. Mạng nơ-ron **bắt buộc phải truyền tin qua R-GCN và PPR** để suy luận.

```mermaid
flowchart TD
    subgraph "Chuẩn bị Dữ liệu (Offline Data Build)"
        Train["Tập cạnh Train E_train"] --> Folds["Chia 3 Folds: Fold 0, Fold 1, Fold 2 (fp_folds.tsv)"]
        Folds --> G0["G_0 = Fold 1 + Fold 2"]
        Folds --> G1["G_1 = Fold 0 + Fold 2"]
        Folds --> G2["G_2 = Fold 0 + Fold 1"]
        G0 --> Emb0["fp_graphtext_rich_fold0.npy<br/>(100% KHÔNG chứa cạnh Fold 0)"]
        G1 --> Emb1["fp_graphtext_rich_fold1.npy<br/>(100% KHÔNG chứa cạnh Fold 1)"]
        G2 --> Emb2["fp_graphtext_rich_fold2.npy<br/>(100% KHÔNG chứa cạnh Fold 2)"]
    end

    subgraph "Vòng lặp Huấn luyện (Online Training Loop)"
        Iter["Iteration 'it'"] --> Switch["Chọn Fold k = (it - 1) % 3"]
        Switch --> LoadEmb["Nạp Embeddings fold k"]
        Switch --> SampleTarget["Lấy Cạnh CẦN ĐOÁN & TÍNH LOSS: Rút từ Fold k"]
        Switch --> SampleContext["Lấy Cạnh NGỮ CẢNH TRUYỀN TIN: Rút từ G_k"]
        
        LoadEmb --> Model["Mô hình FuseLinker+"]
        SampleTarget --> Model
        SampleContext --> Model
        
        Model --> Forward["R-GCN + PPR + Gated Fusion"]
        Forward --> Loss["Tính Loss L_mask hoặc L_DM"]
        Loss --> Backward["Cập nhật Gradient Thật sự qua Cấu trúc Đồ thị!"]
    end
```

---

### 3.3. Câu hỏi Chuyên sâu: Các node thuộc Fold 3 nhưng không có cạnh nào trong Fold 1, 2 thì xử lý ra sao?

Một câu hỏi mang tính bản chất: *Khi lấy thông tin các node trong Fold 1, 2 để chấm điểm các cạnh thuộc Fold 3, nếu một node $s$ hoặc $o$ trong cạnh mục tiêu $(s, r, o)$ của Fold 3 **hoàn toàn không có cạnh nào trong Fold 1 và 2** (tức là node bậc 0 trong đồ thị ngữ cảnh $G_3$), thì mô hình có chấm điểm và huấn luyện được không?*

**Câu trả lời:** Mô hình **hoàn toàn tính toán, chấm điểm và huấn luyện bình thường 100%**, nhờ 3 tầng "bảo hiểm kiến trúc" của FuseLinker+:

1. **Nguồn Text nội tại ($t_v$) luôn độc lập với đồ thị:**
   Vector $t_v$ mã hóa các thuộc tính bản thể (tên chuẩn, tên đồng nghĩa, họ gen/protein, định nghĩa phân loại). Mọi node trong $N$ node đều có sẵn vector $t_v$ đầy đủ từ đầu, bất kể node đó có cạnh hay không có cạnh trong Fold 1, 2.
2. **Mỏ neo định danh (Anchor Identity) trong Graph-text ($g_v$):**
   Khi một node có 0 cạnh trong $G_3$, quy trình tạo text ([verbalize_rich.py](file:///home/anhlq/Documents/2026-ltt/fuselinker_plus/embeddings/verbalize_rich.py#L52-L53)) gán câu:
   `"Graph Context: Node '<Tên thực thể>' (<Loại>) is an isolated entity with 0 connections in this subgraph."`
   Nhờ có **Tên và Loại thực thể làm mỏ neo**, LLM vẫn ánh xạ node này về đúng vùng không gian ngữ nghĩa phù hợp chứ không bị rỗng hay sụp đổ vector.
3. **Đường truyền tắt phần dư (Residual Connection quanh GNN):**
   Nếu R-GCN không có cạnh để truyền tin cho node này, thành phần $\text{GNN}(x_s) \approx 0$. Nhưng nhờ kết nối tắt Residual:
   $$h_s = \text{GNN}(x_s) + x_s$$
   vector ngữ nghĩa $x_s$ ban đầu (từ Funnel Projector) **vẫn được bảo toàn nguyên vẹn 100%** và truyền thẳng tới bộ chấm điểm DistMult $f(s, r, o) = (z_s \odot r) z_o^\top$.

> **Ý nghĩa khoa học:** Tình huống này thực chất chính là cơ chế **"tôi luyện" năng lực Quy nạp (Inductive Learning)**. Mô hình được rèn luyện để học cách: *"Khi một thực thể chưa từng có liên kết nào trong mạng, hãy dựa vào sức mạnh ngữ nghĩa của Text nội tại ($t_v$) và Mỏ neo định danh ($g_v$) để tìm ra liên kết chính xác!"*. Nhờ đó, khi bước vào tập Test thật sự của `suppkg_v1` (nơi có tới $2{,}877$ node bậc 0 hoàn toàn không xuất hiện trong train), mô hình vẫn đạt $\text{MRR} = 0.3746$ xuất sắc trên các node mới này.

---

### 3.4. Các node bị bậc 0 trong $G_3$ trong thực tế có phải là node bậc cao trong tập full không?

Một câu hỏi tự nhiên: *Liệu một node có bậc bằng 0 trong $G_3 = \text{Fold 1} \cup \text{Fold 2}$ thì trong tập `full` (toàn bộ đồ thị train) nó có thể có bậc cao không?*

* **Về mặt lý thuyết xác suất:**
  Nếu một node có bậc $d$ trong tập train, để toàn bộ $d$ cạnh của nó cùng rơi vào duy nhất Fold 3 (khiến nó bị bậc 0 trong $G_3$), xác suất là:
  $$P = \left(\frac{1}{3}\right)^d$$
  Xác suất này suy giảm theo hàm mũ cực nhanh ($d=1 \to 33.3\%$, $d=2 \to 11.1\%$, $d=5 \to 0.4\%$, $d=10 \to 0.0017\%$, $d=20 \to 10^{-10}$).

* **Số liệu thực tế trên đồ thị sinh học (`kegg50k` & `suppkg_v1`):**
  * Hơn **$95\%$** các node bị bậc 0 trong $G_k$ thực chất là các node **bậc 1** ($\approx 81\text{--}83\%$) hoặc **bậc 2** ($\approx 13\text{--}14\%$) trong tập `full`.
  * Chỉ có khoảng $3\%$ là node bậc 3, và dưới $0.1\%$ có bậc $5, 6, 7$.
  * **Tuyệt đối $0$ node nào có bậc $\ge 8$ (nhóm Hubs) bị rơi vào tình trạng bậc 0 trong $G_k$!**

* **Ý nghĩa:**
  * **Các node Hubs ($\text{deg} > 10$) luôn luôn an toàn:** Do có nhiều cạnh, các liên kết của Hub phân bổ đều vào cả 3 fold ($\approx 33\%$ mỗi fold). Trong bất kỳ đồ thị ngữ cảnh $G_k$ nào, Hubs luôn còn lại khoảng $67\%$ số cạnh để R-GCN và PPR truyền tin dày đặc, không bao giờ bị cô lập.
  * **Chỉ có các node đuôi dài (Long-tail, bậc 1 và 2) mới bị biến thành node cô lập tạm thời trong $G_k$:** Và điều này chính xác là bài toán mà chúng ta muốn mô hình rèn luyện để giải quyết.

---

## 4. Lúc Đánh giá (Validation & Test): Cơ Chế Chấm Điểm & Tính Không Rò Rỉ

Khi chuyển từ Train sang giai đoạn **Validation** và **Test**, quy trình chấm điểm hoạt động như sau:

### 4.1. Dùng file Embedding nào khi Test?
* Khi Test (và Valid), mô hình **không dùng 3 file fold nữa**, mà nạp bản đầy đủ **`full`** (`fp_graphtext_rich_<encoder>_768_full.npy`).
* Bản `full` này được tạo ra từ $100\%$ tập cạnh train.
* **Vì sao không bị rò rỉ cạnh test?**
  * Theo nguyên tắc phân chia dữ liệu Link Prediction chuẩn: **Tất cả các cạnh trong tập test tuyệt đối không xuất hiện trong tập train** ($E_{\text{test}} \cap E_{\text{train}} = \emptyset$).
  * Do tệp văn bản bản `full` được tổng hợp thuần túy từ $E_{\text{train}}$, nó **tự nhiên hoàn toàn sạch sẽ $100\%$**, không chứa bất kỳ cạnh test hay valid nào.
  * Vì vậy, lúc test, mô hình có được ngữ cảnh mạng lưới đầy đủ nhất từ train mà hoàn toàn không có nguy cơ rò rỉ đáp án test.

### 4.2. Chấm điểm với những node nào khi Test?
Một điểm quan trọng cần làm rõ: *Khi test, mô hình chấm điểm cạnh tranh với những node nào?*

* **Quy chuẩn Xếp hạng có lọc (Filtered Ranking trên Giao thức `full`):**
  * Với mỗi truy vấn test đuôi $(s, r, ?)$ hoặc đầu $(?, r, o)$, mô hình sẽ tính điểm liên kết giữa thực thể đã biết với **TẤT CẢ các node trong toàn bộ đồ thị tri thức ($N$ nodes)**, chứ không chỉ các node xuất hiện trong train.
  * Sau đó, lọc bỏ (filtered setting) tất cả các cạnh đúng đã biết khác trong toàn bộ cơ sở dữ liệu ($\text{train} \cup \text{valid} \cup \text{test}$).
  * Thực thể đích đúng phải cạnh tranh thứ hạng với toàn bộ các ứng viên còn lại trong $N$ node.
* **Sự khác biệt giữa các tập dữ liệu:**
  * **Trên `kegg50k`:** Do $100\%$ node đều xuất hiện trong train ($0$ node bậc 0 trong train, $N = 16{,}201$), nên *"toàn bộ node thuộc tập train"* **trùng khít $100\%$** với *"toàn bộ $N$ node của đồ thị"*.
  * **Trên các tập có node cô lập (như `suppkg_v1`):** Có $2{,}877$ node hoàn toàn không có cạnh nào trong train. Khi test, không gian ứng viên cạnh tranh vẫn bao gồm cả $2{,}877$ node này (tổng cộng $N = 38{,}915$ nodes).

---

## 5. Bằng chứng Thực nghiệm: Hiệu quả Đột phá của Cơ chế Fold

Trên tập dữ liệu chuẩn `kegg50k` (giao thức `full` ranking trên $16{,}201$ nodes), việc chuyển đổi từ bản `full` thông thường sang cơ chế Out-of-Fold (`_oof`) đem lại các bước tiến nhảy vọt:

| Chỉ số Đánh giá | `full-3stage` (Bản thường) | `full-3stage_oof` (Bản Out-of-Fold) | Mức độ Cải thiện ($\Delta$) | Ý nghĩa Kỹ thuật |
|---|:---:|:---:|:---:|---|
| **`valid L_mask` (Stage 1B)** | $1.4921$ *(bùng nổ)* | **$0.2587$** | **$-82.7\%$** | Triệt tiêu hoàn toàn hiện tượng học vẹt đường tắt văn bản. |
| **Mean Rank (MR)** | $304.6 \pm 24.6$ | **$192.0 \pm 16.8$** | **Giảm $112.6$ bậc** | Thứ hạng trung bình tốt hơn rõ rệt trên toàn bộ phổ phân phối lỗi. |
| **Overall MRR** | $0.3034 \pm 0.0043$ | **$0.3407 \pm 0.0038$** | **$+0.0374^*$** | Vượt qua sai số thống kê, tăng vọt năng lực xếp hạng top đầu. |
| **MRR nhóm đuôi dài (`deg <= 2`)** | $0.0782 \pm 0.0128$ | **$0.1227 \pm 0.0090$** | **$+79.4\%$** (so với B0) | Các thực thể hiếm được cứu vãn nhờ GNN học được cấu trúc thực thụ. |
| **Hits@1 nhóm đuôi dài (`deg <= 2`)** | $0.0405 \pm 0.0154$ | **$0.0701 \pm 0.0080$** | **Gấp $1.73$ lần** | Tỷ lệ đoán trúng vị trí số 1 tăng vượt bậc. |

> Khi kết hợp cơ chế Out-of-Fold với Cổng gộp nhánh mềm Gated Residual (**`alt-gate_oof`**), mô hình đạt đỉnh cao nhất toàn diện của dự án:
> * **$\text{MRR} = \mathbf{0.3552 \pm 0.0134}$**
> * **$\text{Hits@10} = \mathbf{0.5378 \pm 0.0157}$**
> * **$\text{MRR}(\text{deg} \le 2) = \mathbf{0.1231 \pm 0.0041}$**
> * **$\text{MRR}(\text{deg} > 10) = \mathbf{0.4337 \pm 0.0175}$**

---

## 6. Tham chiếu Triển khai trong Mã nguồn

Toàn bộ logic Fold được hiện thực hóa tại các module chuyên biệt:

1. **Sinh cấu trúc Folds & Bảng OOF:**
   * Phân chia tập fold: [data.py#L206-L246](file:///home/anhlq/Documents/2026-ltt/fuselinker_plus/data.py#L206-L246) (`load_folds`, `build_oof_folds`).
   * Lấy mẫu đồ thị con OOF không rò rỉ: [data.py#L365-L450](file:///home/anhlq/Documents/2026-ltt/fuselinker_plus/data.py#L365-L450) (`generate_oof_subgraph_batch`).
2. **Vòng lặp Huấn luyện luân chuyển Fold:**
   * Luân chuyển bảng embedding theo iteration: [train.py#L248-L262](file:///home/anhlq/Documents/2026-ltt/fuselinker_plus/train.py#L248-L262).
3. **Lệnh CLI chạy thực nghiệm Out-of-Fold:**
   ```bash
   # Chạy 3-stage chuẩn kết hợp Out-of-Fold:
   python -m fuselinker_plus.train --data kegg50k --config full-3stage --graphtext_version oof --seed 42 --run_suffix _oof

   # Chạy cấu hình tối ưu toàn diện alt-gate + Out-of-Fold:
   python -m fuselinker_plus.train --data kegg50k --config alt-gate --graphtext_version oof --seed 42 --run_suffix _oof
   ```

---

## 7. Kết luận

Cơ chế **Fold (Out-of-Fold)** là **hạt nhân phương pháp luận** giúp FuseLinker+ kết hợp thành công giữa Text và Graph:

> **Bằng cách tách biệt triệt để giữa "văn bản được đọc" (từ 2 fold) và "cạnh cần dự đoán" (từ 1 fold còn lại) thông qua 3 fold luân chuyển, Out-of-Fold đã xóa bỏ hoàn toàn hiện tượng học vẹt đường tắt, buộc mô hình phải phát huy tối đa năng lực truyền tin của mạng nơ-ron đồ thị R-GCN và nhánh khuếch tán tô-pô PPR.**
