# Giải thích Chi tiết Huấn luyện, Thước đo & Báo cáo Thực nghiệm FuseLinker+ (Cập nhật Đồng bộ 2026-11-18)

Tài liệu này đóng vai trò là tài liệu hướng dẫn kỹ thuật và phân tích chuyên sâu toàn diện, giải thích chi tiết toàn bộ các bảng kết quả thực nghiệm, thước đo đánh giá, quy trình huấn luyện và danh mục **18 cấu hình bóc tách (ablation study)** được trình bày trong [tien_trinh_fuselinker_plus.md](file:///home/anhlq/Documents/2026-ltt/plan/tien_trinh_fuselinker_plus.md), bám sát đặc tả tại [fuselinker_plus_prompt.md](file:///home/anhlq/Documents/2026-ltt/plan/fuselinker_plus_prompt.md) và thiết kế mô hình tại [model.markdown](file:///home/anhlq/Documents/2026-ltt/plan/model.markdown).

---

## 1. Hệ thống Thước đo & Giao thức Đánh giá (Evaluation Protocols & Metrics)

### 1.1. Hai Giao thức Đánh giá (`protocol`)

Trong bài toán dự đoán liên kết đồ thị tri thức (Knowledge Graph Link Prediction), mô hình được đánh giá trên hai giao thức khác nhau:

1. **Giao thức `full` (Filtered Ranking trên toàn bộ $N$ node):**
   * **Cơ chế:** Với mỗi bộ ba liên kết đúng $(s, r, o)$ trong tập test, mô hình thực hiện 2 truy vấn xếp hạng:
     - Truy vấn đuôi $(s, r, ?)$: Tính điểm số liên kết với tất cả $N$ thực thể trong toàn bộ đồ thị tri thức.
     - Truy vấn đầu $(?, r, o)$: Tính điểm số liên kết với tất cả $N$ thực thể trong toàn bộ đồ thị tri thức.
   * **Bộ lọc cạnh đúng (Filtered Setting):** Trước khi tính thứ hạng, các cạnh đúng khác đã tồn tại trong tập dữ liệu ($\text{train} \cup \text{valid} \cup \text{test}$) đều bị loại bỏ khỏi danh sách ứng viên (trừ chính cạnh mục tiêu). Điều này đảm bảo mô hình không bị phạt điểm oan khi xếp các cạnh đúng đã biết lên trên cạnh mục tiêu.
   * **Ý nghĩa:** Đây là giao thức **chuẩn mực vàng, khắt khe và thực tế nhất** ($N = 16{,}201$ trên `kegg50k`, $N = 38{,}915$ trên `suppkg_v1`), loại bỏ hoàn toàn hiện tượng "điểm cao ảo" do không gian ứng viên quá nhỏ.

2. **Giao thức `sampled` (100 Negative Candidates từ Test Nodes):**
   * **Cơ chế:** Với mỗi truy vấn $(s, r, ?)$ hoặc $(?, r, o)$, mô hình chỉ phải cạnh tranh thứ hạng giữa thực thể đúng và $100$ thực thể âm được lấy mẫu ngẫu nhiên từ danh sách các node xuất hiện trong tập kiểm thử (đã lọc các cạnh đúng).
   * **Ý nghĩa:** Đánh giá trong bối cảnh truy xuất ứng viên cục bộ (candidate re-ranking). Điểm số ở giao thức này thường cao hơn nhiều so với `full` (ví dụ MRR $\approx 0.7\text{--}0.8$), giúp nhận diện nhanh độ phân tách cục bộ nhưng dễ bị bão hòa sớm.

---

### 1.2. Các Thước đo Hiệu năng Xếp hạng (Ranking Metrics)

* **MRR (Mean Reciprocal Rank - Trung bình nghịch đảo thứ hạng):**
  $$\text{MRR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$$
  trong đó $|Q|$ là tổng số truy vấn đánh giá ($|Q| = 2 \times |E_{\text{test}}|$), $\text{rank}_i$ là thứ hạng của thực thể đích đúng trong danh sách đã lọc. Giá trị thuộc đoạn $[0, 1]$, **càng cao càng tốt**.
  - Xếp hạng 1: đóng góp $1.0$.
  - Xếp hạng 2: đóng góp $0.5$.
  - Xếp hạng 10: đóng góp $0.1$.
  - Xếp hạng > 100: đóng góp $< 0.01$ (gần như bị triệt tiêu). Do đó, MRR đặc biệt nhạy cảm với các dự đoán trong top đầu.

* **Hits@1, Hits@3, Hits@10 (Tỷ lệ trúng Top-K):**
  $$\text{Hits@}K = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \mathbb{I}(\text{rank}_i \le K)$$
  Tỷ lệ phần trăm các truy vấn mà đáp án đúng lọt vào top $K$ vị trí đầu bảng xếp hạng. Giá trị thuộc $[0, 1]$, **càng cao càng tốt**.
  - $\text{Hits@1}$: Thể hiện độ chính xác tuyệt đối (đứng số 1).
  - $\text{Hits@10}$: Thể hiện khả năng gom cụm ứng viên liên quan trong không gian hẹp.

* **MR (Mean Rank - Thứ hạng trung bình):**
  $$\text{MR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \text{rank}_i$$
  Giá trị nằm từ $1$ đến $N$, **CÀNG NHỎ CÀNG TỐT**.
  - Khác với MRR vốn chỉ nhạy với top đầu, MR nhạy cảm đồng đều với toàn bộ phổ phân phối lỗi.
  - Một mô hình có MRR tương đương nhưng MR giảm mạnh (ví dụ từ $441.1$ xuống $192.0$ trên `kegg50k`, hoặc từ $3295.5$ xuống $2208.6$ trên `suppkg_v1`) chứng tỏ các dự đoán sai đã được kéo về gần top hơn, triệt tiêu các dự đoán quá xa (error tail suppression).

---

### 1.3. Bốn Lát cắt Quy nạp (Inductive Slices $c_1 \dots c_4$)

Để đánh giá năng lực dự đoán thực tế của mô hình trong điều kiện tri thức đồ thị thay đổi liên tục, tập kiểm thử được phân hoạch thành 3 lát cắt rời nhau và 1 lát cắt tổng thể:

1. **`c1_train_seen` (Lát cắt Transductive):**
   * Gồm các cạnh $(s, r, o)$ mà **cả hai node** $s$ và $o$ đều đã từng xuất hiện ít nhất 1 lần trong tập huấn luyện ($\text{deg}_{\text{train}}(s) > 0$ và $\text{deg}_{\text{train}}(o) > 0$).
   * Kiểm tra khả năng suy diễn liên kết mới giữa các thực thể đã biết cấu trúc.

2. **`c2_one_seen` (Lát cắt Semi-inductive):**
   * Gồm các cạnh $(s, r, o)$ mà **đúng một node** đã có trong tập train, còn **node kia là thực thể hoàn toàn mới** ($\text{deg}_{\text{train}} = 0$, node bậc 0 cô lập).
   * Kiểm tra năng lực gắn kết một thực thể mới vào mạng lưới tri thức hiện có.

3. **`c3_both_unseen` (Lát cắt Fully-inductive / Zero-shot):**
   * Gồm các cạnh $(s, r, o)$ mà **cả hai node** đều là thực thể mới hoàn toàn, chưa từng xuất hiện trong bất kỳ cạnh huấn luyện nào ($\text{deg}_{\text{train}}(s) = 0$ và $\text{deg}_{\text{train}}(o) = 0$).
   * Kiểm tra khả năng dự đoán liên kết thuần túy dựa trên ngữ nghĩa văn bản và mỏ neo định danh mà không hề có bất kỳ cạnh lan truyền đồ thị nào trong quá trình học.

4. **`c4_overall` (Toàn bộ tập kiểm thử):**
   * Tổng hợp toàn bộ các truy vấn test: $c_4 = c_1 \cup c_2 \cup c_3$.

> **Đặc điểm phân bố giữa hai tập dữ liệu:**
> - Trên `kegg50k`: Toàn bộ $N = 16{,}201$ node đều có mặt trong tập train ($0$ node bậc 0). Do đó: $N(c_1) = 3{,}000$, $N(c_2) = 0$, $N(c_3) = 0$, $N(c_4) = 3{,}000$ và $c_1$ trùng khít hoàn toàn với $c_4$.
> - Trên `suppkg_v1`: Có tới $2{,}877$ node bậc 0 trong train. $33{,}612$ cạnh test được phân thành:
>   + $c_1$: $32{,}058$ cạnh ($95.38\%$)
>   + $c_2$: $1{,}520$ cạnh ($4.52\%$)
>   + $c_3$: $34$ cạnh ($0.10\%$)
>   + $c_4$: $33{,}612$ cạnh ($100\%$)

---

### 1.4. Phân tầng theo Bậc Node (Degree-stratified Profiling)

Hiệu năng của các mô hình GNN phụ thuộc rất lớn vào mật độ liên kết kề của node. Mô hình chia các truy vấn thành 3 nhóm bậc dựa trên bậc kề trong tập huấn luyện:
* **`deg <= 2` (Đuôi dài - Long tail):** Các node có rất ít cạnh liên kết ($\le 2$ cạnh). Nhóm này dễ bị suy thoái biểu diễn trong GNN (oversmoothing hoặc thiếu thông điệp truyền tin).
* **`deg 3-10` (Bậc trung bình):** Nhóm các node phổ thông trong đồ thị tri thức.
* **`deg > 10` (Hubs trung tâm):** Các node có bậc liên kết cao, kết nối dày đặc, chi phối luồng thông điệp của mạng.

---

### 1.5. Chẩn đoán Cổng $\gamma$ và Khoảng cách Hàm mất mát (Loss Diagnostics)

* **`gamma_all`, `gamma_deg_le2`, `gamma_deg_3_10`, `gamma_deg_gt10`:**
  Giá trị trung bình của cổng Gated Fusion $\gamma_v \in (0, 1)$ trên các nhóm node:
  $$x_v = \gamma_v \odot t_v' + (1 - \gamma_v) \odot g_v'$$
  $\gamma_v > 0.5$ nghĩa là mô hình thiên về nguồn văn bản nội tại ($t_v$), $\gamma_v < 0.5$ nghĩa là mô hình thiên về cấu trúc đồ thị ($g_v$).
* **`dm_train_eval` vs `dm_valid_eval`:**
  Giá trị hàm mất mát DistMult tính trên tập train và tập valid tại điểm checkpoint tốt nhất. Khoảng cách $\Delta L = \text{dm\_valid} - \text{dm\_train}$ phản ánh trực tiếp mức độ quá khớp (overfitting).

---

## 2. Danh mục Chi tiết Toàn bộ 18 Cấu hình Thử nghiệm (Ablation Taxonomies)

Để bóc tách độc lập giá trị khoa học của từng module kiến trúc, hệ thống được phân rã thành **18 cấu hình chuẩn hóa** thuộc 7 nhóm logic:

```mermaid
graph TD
    B0["B0: FuseLinker gốc (200d, clean)"] --> B1["B1: FuseLinker+ tối giản (384d, Funnel)"]
    B1 --> GATE["+gate: Cổng Gated Fusion động"]
    GATE --> PPR["+ppr: Nhánh PPR toàn cục"]
    
    subgraph "Huấn luyện Phân cấp & Biến thể"
        PPR --> S1A["stage1a-only: Chỉ Stage 1A -> 2"]
        PPR --> S1B["stage1b-only: Chỉ Stage 1B -> 2"]
        PPR --> F3S["full-3stage: 3-Bước Chuẩn (bản full)"]
        PPR --> JOINT["alt-joint: Joint multitask (1 loop)"]
        PPR --> SERIAL["alt-serial: Nối tiếp PPR -> R-GCN"]
        PPR --> ALTGATE["alt-gate: Cổng gộp nhánh Gated Residual"]
    end
    
    subgraph "Out-of-Fold (Chống Shortcut)"
        F3S --> F3SOOF["full-3stage_oof: 3-Bước + OOF"]
        ALTGATE --> AGATEOOF["alt-gate_oof: Gated Residual + OOF (Tối ưu)"]
        S1A --> S1AOOF["stage1a-only_oof: Stage 1A + OOF"]
    end
    
    subgraph "Bóc tách Sâu Các Khối"
        ALTGATE --> NOTEXT["only-graphtext: Bỏ text nội tại"]
        ALTGATE --> NOGRAPH["only-text: Bỏ graphtext lân cận"]
        ALTGATE --> NOGNN["no-gnn: Bỏ R-GCN & PPR"]
        ALTGATE --> ONLYPPR["only-ppr: Bỏ R-GCN, chỉ giữ PPR"]
        ALTGATE --> NORES["no-residual: Bỏ kết nối tắt Residual"]
    end
```

---

### Nhóm 1: Các Đường cơ sở (Baselines - Ký hiệu `B`)

1. **`B0` (FuseLinker gốc sạch / Original Clean):**
   * **Mô tả:** Tái hiện chính xác mã nguồn FuseLinker bài báo gốc: không gian ẩn $200d$, regularizer `bdd`, không có nhánh PPR, không có quy trình pre-train 3-stage.
   * **Tính "sạch":** Mã nguồn gốc vô tình đưa cạnh test vào đồ thị khi suy luận (rò rỉ cạnh test). `B0` khắc phục triệt để lỗi này, chỉ truyền tin trên đồ thị tập train.
   * **Vai trò:** Thiết lập "mốc sàn" (lower bound) khách quan để đo lường bước tiến của FuseLinker+.

2. **`B1` (FuseLinker+ tối giản / Minimalist Plus):**
   * **Mô tả:** Cấu hình FuseLinker+ ở dạng tinh gọn nhất:
     - Nâng không gian ẩn lên chuẩn $d = 384$.
     - Dùng 2 nguồn embedding `rich`: tên thực thể nội tại $t_v$ và ngữ cảnh đồ thị $g_v$.
     - Nén qua 2 mạng Funnel Projector độc lập ($768 \to 512 \to 384$) có LayerNorm và Dropout ($0.2$).
     - Gộp 2 nguồn bằng trọng số cố định $w = 0.5$ (`input_fusion="fixed"`).
     - Không dùng PPR (`use_ppr=0`) và không pre-train (chạy thẳng Stage 2 DistMult).
   * **Vai trò:** Đo lường giá trị độc lập của việc nâng cấp lên *Embedding Rich + Chiều ẩn 384d + Funnel Projector Bottleneck*.

---

### Nhóm 2: Bổ sung Từng Khối Kiến trúc (Ký hiệu `+`)

3. **`+gate` (B1 + Gated Fusion):**
   * **Mô tả:** Bắt đầu từ `B1`, thay thế việc cộng chia đôi ($w=0.5$) bằng cổng **Gated Fusion thích ứng** $\gamma_v = \sigma(W_\gamma [g_v'; t_v'] + b_\gamma)$. Cổng này tự học để quyết định node nào nên dùng nhiều thông tin bản thể ($t_v$) và node nào cần dựa vào lân cận ($g_v$).
   * **Vai trò:** Đo lường khả năng thích ứng động so với phép gộp thô 50-50.

4. **`+ppr` (+gate + Personalized PageRank toàn cục):**
   * **Mô tả:** Bắt đầu từ `+gate`, bổ sung thêm nhánh khuếch tán ma trận **Personalized PageRank (PPR)** toàn cục (APPNP $K=10$ bước, $\alpha=0.15$), chạy song song với R-GCN cục bộ trên subgraph.
   * **Vai trò:** Đo lường giá trị của trường tiếp nhận tô-pô toàn cục tầm xa hỗ trợ cho GNN cục bộ.

---

### Nhóm 3: Cô lập Từng Giai đoạn Huấn luyện (Ký hiệu `stage...`)

5. **`stage1a-only` (Chỉ Stage 1A $\to$ Stage 2):**
   * **Mô tả:** Bật đầy đủ kiến trúc (+gate, +ppr), nhưng quy trình huấn luyện chỉ gồm 2 bước: chạy **Stage 1A** (chỉ tối ưu Contrastive InfoNCE $L_{\text{CL}}$ để căn chỉnh 2 view $t_v \leftrightarrow g_v$) $\to$ chuyển thẳng sang **Stage 2** (DistMult). Bỏ qua hoàn toàn Stage 1B.
   * **Vai trò:** Cô lập và đo lường đóng góp riêng biệt của bước *Căn chỉnh góc nhìn (Cross-modal View Alignment)*.

6. **`stage1b-only` (Chỉ Stage 1B $\to$ Stage 2):**
   * **Mô tả:** Quy trình 2 bước ngược lại: Bỏ qua Stage 1A, đi thẳng từ **Stage 1B** (chỉ tối ưu Masked Graph Modeling $L_{\text{mask}}$: dự đoán loại quan hệ bị che trong subgraph) $\to$ chuyển sang **Stage 2**.
   * **Vai trò:** Cô lập và đo lường đóng góp riêng biệt của bước *Tự giám sát cấu trúc đồ thị (Masked Graph Modeling)*.

7. **`full-3stage` (3-Bước Chuẩn, bản `full`):**
   * **Mô tả:** Quy trình **3 bước phân tầng hoàn chỉnh**:
     - *Stage 1A:* Căn chỉnh view bằng $L_{\text{CL}}$ (~800 iter).
     - *Stage 1B:* Học cấu trúc bằng $L_{\text{mask}}$ (~1,200 iter).
     - *Stage 2:* Huấn luyện xếp hạng liên kết bằng $L_{\text{DM}}$ (~3,500 iter).
     Mỗi bước chỉ tối ưu **duy nhất 1 hàm loss** (trọng số $1.0$, không cần siêu tham số $\lambda$). Chạy trên tệp graph-text bản `full`.
   * **Vai trò:** Cấu hình chuẩn đầy đủ đóng vai trò cột mốc lý thuyết.

---

### Nhóm 4: Các Biến thể Ghép nối Đối chứng (Ký hiệu `alt-`)

8. **`alt-joint` (Joint Multi-task 1 vòng lặp):**
   * **Mô tả:** Giữ nguyên toàn bộ kiến trúc đầy đủ, nhưng **không chia thành 3 bước tuần tự** mà nhồi chung cả 3 hàm mất mát ($L_{\text{CL}} + L_{\text{mask}} + L_{\text{DM}}$) vào cùng 1 vòng lặp cập nhật gradient đồng thời (multitask truyền thống).
   * **Vai trò:** Chứng minh thực nghiệm hiện tượng **xung đột gradient** giữa mục tiêu tự giám sát cục bộ và mục tiêu xếp hạng toàn cục.

9. **`alt-serial` (Nối tiếp PPR $\to$ R-GCN):**
   * **Mô tả:** Thay vì chạy nhánh PPR và nhánh R-GCN song song rồi gộp lại (`branch_mode="parallel"`), cấu hình này cho biểu diễn đi **tuần tự**: qua khuếch tán PPR toàn cục trước, rồi lấy vector kết quả làm đầu vào truyền tin tiếp cho các lớp R-GCN (`branch_mode="serial"`).
   * **Vai trò:** So sánh giữa kiến trúc sâu nối tiếp và kiến trúc phân nhánh song song.

10. **`alt-gate` (Cổng gộp nhánh Gated Residual mềm, bản `full`):**
    * **Mô tả:** Thay vì dùng mạng MLP 2 lớp ($768 \to 384 \to 384$) để gộp 2 nhánh, cấu hình này sử dụng **cổng sigmoid mềm** $\beta \odot h_{\text{ppr}} + (1-\beta) \odot h_{\text{rgcn}}$ cộng thêm đường truyền tắt residual từ $z_{\text{sub}}$ (`branch_fusion="gate"`).
    * **Vai trò:** Giảm số tham số tự do, điều chuẩn cấu trúc mềm và hạn chế mô hình học đường tắt.

---

### Nhóm 5: Các Cấu hình Out-of-Fold Triệt tiêu Đường tắt (Ký hiệu đuôi `_oof`)

11. **`full-3stage_oof` (3-Bước Chuẩn + Out-of-Fold):**
    * **Mô tả:** Giữ nguyên kiến trúc `full-3stage`, nhưng thay thế tệp graph-text bản `full` bằng **3 bảng fold luân chuyển (`fold0, fold1, fold2`)**. Khi huấn luyện Stage 1B và Stage 2, các cạnh mục tiêu bắt buộc lấy từ `fold_k` (đã bị giấu 100% khỏi chuỗi văn bản của fold đó) và đồ thị truyền tin chỉ dùng $G_k = \text{train} \setminus \text{fold}_k$.
    * **Vai trò:** **Triệt tiêu hoàn toàn hiện tượng học vẹt (shortcut learning)** khi mô hình đọc được tên hàng xóm đích từ văn bản graph-text.

12. **`alt-gate_oof` (Cổng gộp nhánh mềm + Out-of-Fold — Tối ưu Toàn diện):**
    * **Mô tả:** Kết hợp cơ chế Out-of-Fold (loại bỏ rò rỉ cạnh văn bản) với Cổng gộp nhánh mềm Gated Residual (`alt-gate`).
    * **Vai trò:** Đạt đỉnh cao nhất về chất lượng dự đoán và độ ổn định trên toàn bộ các chỉ số của đồ thị tri thức.

13. **`stage1a-only_oof` (Stage 1A + Out-of-Fold):**
    * **Mô tả:** Chạy Stage 1A ($L_{\text{CL}}$) $\to$ Stage 2 ($L_{\text{DM}}$) trực tiếp trên nền tảng Out-of-Fold sạch, bỏ qua Stage 1B.
    * **Vai trò:** Đo lường sức mạnh thuần túy của bước căn chỉnh không gian chiếu khi không bị nhiễu bởi hiện tượng shortcut learning của Stage 1B.

---

### Nhóm 6: Bóc tách Nguồn Đầu vào Văn bản (Modality Ablation)

14. **`only-text` (Chỉ dùng Tên thực thể nội tại $t_v$):**
    * **Mô tả:** Bỏ hoàn toàn nguồn văn bản ngữ cảnh đồ thị $g_v$, chỉ dùng vector tên thực thể nội tại $t_v$ đi qua Funnel Projector $\to$ R-GCN + PPR $\to$ DistMult.
    * **Vai trò:** Đánh giá giới hạn của việc chỉ dựa vào ngữ nghĩa thuộc tính bản thể của node mà không có thông tin ngữ cảnh topo.

15. **`only-graphtext` (Chỉ dùng Văn bản Lân cận $g_v$):**
    * **Mô tả:** Bỏ hoàn toàn nguồn tên thực thể nội tại $t_v$, chỉ dùng vector văn bản lân cận $g_v$ đi qua Funnel Projector $\to$ R-GCN + PPR $\to$ DistMult.
    * **Vai trò:** Đánh giá giới hạn của việc chỉ dựa vào ngữ cảnh quan hệ lân cận mà thiếu đi định danh nội tại của node.

---

### Nhóm 7: Bóc tách Khối Mạng Đồ thị & Kết nối Tắt (Graph & Residual Ablation)

16. **`no-gnn` (Bỏ hoàn toàn R-GCN & PPR):**
    * **Mô tả:** Loại bỏ toàn bộ các tầng mạng đồ thị (không R-GCN, không PPR). Sau khi gộp $t_v$ và $g_v$ qua Funnel Projector và Gated Fusion, vector $x_v$ được đưa thẳng vào DistMult để dự đoán liên kết.
    * **Vai trò:** Trả lời câu hỏi cốt lõi: *"Mạng nơ-ron đồ thị R-GCN đóng góp bao nhiêu phần trăm hiệu năng so với các vector nhúng ngôn ngữ mạnh từ LLM?"*.

17. **`only-ppr` (Chỉ dùng Khuếch tán Tô-pô PPR):**
    * **Mô tả:** Bỏ hoàn toàn các lớp R-GCN, chỉ giữ lại nhánh khuếch tán ma trận PageRank cá nhân hóa (APPNP) trên toàn đồ thị.
    * **Vai trò:** Đánh giá sức mạnh của thuật toán lan truyền tô-pô thuần túy không qua học tham số quan hệ đa kiểu.

18. **`no-residual` (Bỏ Kết nối tắt Phần dư quanh GNN):**
    * **Mô tả:** Trong cấu hình `alt-gate`, ngắt bỏ đường truyền tắt $z_{\text{sub}}$ (đầu ra của khối Funnel Projector), chỉ lấy duy nhất đầu ra sau khi qua GNN để xếp hạng DistMult.
    * **Vai trò:** Kiểm tra hiện tượng suy thoái biểu diễn (oversmoothing) và triệt tiêu gradient khi thông tin đi qua các lớp quan hệ GNN.

---

## 3. Bảng Ma trận Tham số Kỹ thuật Chuẩn của 18 Cấu hình

| Cấu hình | Chiều $d$ | Số Stages | Đầu vào $t_v$ | Đầu vào $g_v$ | Tệp Graph-text | Nhánh PPR | Nhánh R-GCN | Cơ chế gộp nhánh | Kết nối Residual | Hàm Loss tối ưu |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `B0` | $200$ | 1 | Không | Không | Không | Không | Có | – | Không | Chỉ $L_{\text{DM}}$ |
| `B1` | $384$ | 1 | Có | Có | `full` | Không | Có | Cố định ($w=0.5$) | Không | Chỉ $L_{\text{DM}}$ |
| `+gate` | $384$ | 1 | Có | Có | `full` | Không | Có | Cổng động $\gamma_v$ | Không | Chỉ $L_{\text{DM}}$ |
| `+ppr` | $384$ | 1 | Có | Có | `full` | Song song | Có | MLP ($768 \to 384$) | Không | Chỉ $L_{\text{DM}}$ |
| `stage1a-only` | $384$ | 2 | Có | Có | `full` | Song song | Có | MLP | Không | 1A ($L_{\text{CL}}$) $\to$ 2 ($L_{\text{DM}}$) |
| `stage1b-only` | $384$ | 2 | Có | Có | `full` | Song song | Có | MLP | Không | 1B ($L_{\text{mask}}$) $\to$ 2 ($L_{\text{DM}}$) |
| `full-3stage` | $384$ | 3 | Có | Có | `full` | Song song | Có | MLP | Không | 1A $\to$ 1B $\to$ 2 |
| `alt-joint` | $384$ | 1 | Có | Có | `full` | Song song | Có | MLP | Không | Joint ($L_{\text{CL}} + L_{\text{mask}} + L_{\text{DM}}$) |
| `alt-serial` | $384$ | 3 | Có | Có | `full` | Nối tiếp | Có | Nối tiếp (PPR $\to$ R-GCN) | Không | 1A $\to$ 1B $\to$ 2 |
| `alt-gate` | $384$ | 3 | Có | Có | `full` | Song song | Có | Gated Residual Sigmoid | Có | 1A $\to$ 1B $\to$ 2 |
| `full-3stage_oof` | $384$ | 3 | Có | Có | **OOF** | Song song | Có | MLP | Không | 1A $\to$ 1B $\to$ 2 |
| `alt-gate_oof` | $384$ | 3 | Có | Có | **OOF** | Song song | Có | **Gated Residual Sigmoid** | **Có** | 1A $\to$ 1B $\to$ 2 |
| `stage1a-only_oof` | $384$ | 2 | Có | Có | **OOF** | Song song | Có | Gated Residual Sigmoid | Có | 1A $\to$ 2 |
| `only-text` | $384$ | 3 | Có | **Không** | Không | Song song | Có | Gated Residual Sigmoid | Có | 1A $\to$ 1B $\to$ 2 |
| `only-graphtext` | $384$ | 3 | **Không** | Có | `full` | Song song | Có | Gated Residual Sigmoid | Có | 1A $\to$ 1B $\to$ 2 |
| `no-gnn` | $384$ | 3 | Có | Có | `full` | **Không** | **Không** | – | Không | 1A $\to$ 1B $\to$ 2 |
| `only-ppr` | $384$ | 3 | Có | Có | `full` | **Có** | **Không** | – | Có | 1A $\to$ 1B $\to$ 2 |
| `no-residual` | $384$ | 3 | Có | Có | `full` | Song song | Có | Gated Sigmoid (no Res) | **Không** | 1A $\to$ 1B $\to$ 2 |

---

## 4. Cơ chế Huấn luyện 3 Giai đoạn Phân tầng & Hồ sơ Lượt lặp (Iteration Profiling)

### 4.1. Bản chất Toán học của 3 Giai đoạn

Thay vì dùng hệ số cân bằng $\lambda$ phức tạp dễ gây bất ổn định, FuseLinker+ tách biệt hoàn toàn quá trình huấn luyện thành 3 giai đoạn độc lập:

```text
[Stage 1A: View Alignment]       -->  [Stage 1B: Masked Graph Modeling]  -->  [Stage 2: DistMult Ranking]
Loss: L_CL (Contrastive InfoNCE)      Loss: L_mask (Cross Entropy)             Loss: L_DM (Margin Ranking)
Train: Projector (768 -> 384)         Train: GNN Backbone (PPR + R-GCN)        Train: DistMult Head + Backbone
Samples: 512 nodes / iter             Samples: 250 triples (125 masked)        Samples: 250 triples x 20 negs
```

1. **Stage 1A: Căn chỉnh Góc nhìn Liên phương thức (Cross-modal View Alignment):**
   * **Mục tiêu:** Kéo vector thuộc tính nội tại $t_v$ và vector ngữ cảnh đồ thị $g_v$ của cùng một node $v$ lại gần nhau trong không gian chiếu chung $384d$, đồng thời đẩy xa các node khác.
   * **Hàm mất mát:** InfoNCE đối xứng hai chiều:
     $$\mathcal{L}_{\text{CL}} = -\frac{1}{2B} \sum_{i=1}^B \left[ \log \frac{\exp(\text{sim}(t_i', g_i')/\tau)}{\sum_{j} \exp(\text{sim}(t_i', g_j')/\tau)} + \log \frac{\exp(\text{sim}(g_i', t_i')/\tau)}{\sum_{j} \exp(\text{sim}(g_i', t_j')/\tau)} \right]$$
     với nhiệt độ $\tau = 0.07$. Lấy mẫu ngẫu nhiên $512$ node trên toàn bộ $N$ node (bao phủ cả node bậc 0).

2. **Stage 1B: Tự giám sát Cấu trúc Đồ thị (Masked Graph Modeling):**
   * **Mục tiêu:** Khóa các mạng Funnel Projector từ Stage 1A. Trong mỗi subgraph batch gồm $B$ cạnh, chọn ngẫu nhiên $50\%$ số cạnh ($125$ cạnh với $B=250$), giấu loại quan hệ thực sự và bắt mạng GNN (R-GCN + PPR) dự đoán loại quan hệ $r \in \{0 \dots R-1\}$ dựa trên cấu trúc các cạnh còn lại.
   * **Hàm mất mát:** Cross-Entropy đa lớp:
     $$\mathcal{L}_{\text{mask}} = -\frac{1}{|E_{\text{mask}}|} \sum_{(s, r, o) \in E_{\text{mask}}} \log P(r \mid s, o, G_{\text{rem}})$$

3. **Stage 2: Tối ưu Hóa Xếp hạng Dự đoán Liên kết (DistMult Ranking):**
   * **Mục tiêu:** Nạp toàn bộ trọng số biểu diễn từ Stage 1B, kích hoạt DistMult Head để phân biệt cạnh đúng và 20 cạnh âm ngẫu nhiên.
   * **Hàm mất mát:** Margin-based Ranking Loss:
     $$\mathcal{L}_{\text{DM}} = \sum_{(s, r, o) \in E^+} \sum_{(s', r, o') \in E^-} \max(0, \gamma_m - f(s, r, o) + f(s', r, o'))$$
     với điểm số song tuyến tính $f(s, r, o) = (z_s \odot r) z_o^\top$.

---

### 4.2. Động lực Hội tụ và Ngưỡng Giới hạn (Iteration Profiling)

| Giai đoạn | Kegg50k ($B=250$) | SuppKG-v1 ($B=2000$) | Động lực Hội tụ & Bằng chứng Thực nghiệm | Cảnh báo Quá ngưỡng (Overfitting Threshold) |
|---|:---:|:---:|---|---|
| **Stage 1A** | **$800$ iters** | **$1{,}500$ iters** | Loss giảm cực nhanh từ $\approx 6.2 \to 4.0$ trong $400$ iters đầu, bão hòa dần ở $600\text{--}800$ iters. | **Không chạy quá $1{,}200$ iters** trên kegg50k; chạy quá lâu sẽ làm méo không gian ngữ nghĩa ban đầu của LLM. |
| **Stage 1B** | **$1{,}200$ iters** | **$800$ iters** | `valid L_mask` chạm đáy tại $1{,}200$ iters, mô hình hấp thụ đủ quy luật lan truyền cục bộ. | **Tuyệt đối không chạy quá $1{,}800$ iters** trên kegg50k. Vượt qua mốc này, mô hình học vẹt đồ thị con khiến valid loss bùng nổ khi sang Stage 2. |
| **Stage 2** | **$3{,}500$ iters** | **$2{,}200$ iters** | Đạt đỉnh cực đại tại $3{,}333 \pm 289$ iters. Sau mốc $3{,}600$, `train loss` tiếp tục giảm ($0.08 \to 0.05$) nhưng `valid MRR` chững lại. | Bật **Early Stopping với patience = 5** (đánh giá mỗi $200$ iters) để tự động dừng và lưu checkpoint tại điểm tối ưu tuyệt đối. |

> **Giải mã bước nhảy vọt của `suppkg_v1` khi chuyển sang $B=2000$:**
> Trên `suppkg_v1` ($N = 38{,}915$ nodes, $537{,}384$ cạnh hai chiều), nếu giữ nguyên batch size nhỏ $B=250$, sau $4{,}000$ iterations mô hình mới chỉ duyệt qua một tỷ lệ cạnh rất nhỏ (bị undertrained nghiêm trọng, MRR chỉ đạt $0.3518$). Khi tăng lên $B=2{,}000$, mỗi iteration xử lý lượng cạnh lớn gấp 8 lần, bao phủ toàn diện cấu trúc đồ thị thưa và đạt đỉnh hội tụ chỉ sau **$2{,}200$ iterations**, đưa MRR tăng vọt lên **$0.4459$** (tăng tương đối **$+26.7\%$**).

---

## 5. Phân tích Chuyên sâu Cơ chế Kỹ thuật từ Các Hiện tượng Thực nghiệm Then chốt

### 5.1. Vì sao Huấn luyện Đa nhiệm Joint (`alt-joint`) Thất bại Thảm hại?
* **Hiện tượng:** Trên `kegg50k`, khi gộp chung cả 3 hàm loss vào 1 vòng lặp (`alt-joint`), MRR rơi tự do xuống **$0.1797 \pm 0.0092$** (kém `full-3stage` tới **$-0.1237^*$** MRR và thua cả baseline gốc `B0` ở mức $0.2712$).
* **Cơ chế Kỹ thuật:** 
  - $L_{\text{CL}}$ ép biểu diễn $t_v$ và $g_v$ có góc cosine gần 0 (kéo sát nhau).
  - Trong khi đó, $L_{\text{DM}}$ lại yêu cầu kéo giãn khoảng cách giữa các thực thể để phân biệt các mối quan hệ ngữ nghĩa khác nhau trong không gian song tuyến tính DistMult.
  - Khi cập nhật gradient đồng thời trên cùng một ma trận trọng số trong 1 bước `backward()`, hai hướng gradient này **triệt tiêu lẫn nhau**, làm phá vỡ không gian vector và khiến mô hình không thể hội tụ. Việc tách thành 3 giai đoạn phân tầng tuần tự là điều kiện bắt buộc.

---

### 5.2. Hiện tượng Shortcut Learning và Đột phá của Out-of-Fold (`_oof`)
* **Hiện tượng:** Trên bản `full` (`fp_graphtext_rich_pubmedbert_768_full.npy`), văn bản $g_v$ được sinh ra từ toàn bộ tập train nên đã chứa sẵn tên của các node lân cận trong câu văn.
* **Cơ chế Đường tắt (Shortcut):** Khi huấn luyện Stage 1B ($L_{\text{mask}}$) với bộ gộp nhánh MLP ($768 \to 384 \to 384$), mạng MLP dư thừa tham số phát hiện ra rằng việc "đọc lén" tên hàng xóm trong vector text dễ hơn nhiều so với việc truyền tin qua các lớp R-GCN. Kết quả là `valid L_mask` trên `kegg50k` bùng nổ lên $1.4921$, làm mất tính khái quát hóa của GNN.
* **Giải pháp Out-of-Fold (`full-3stage_oof`):** 
  - Đồ thị train được chia thành 3 fold ngẫu nhiên: khi huấn luyện, các cạnh mục tiêu bắt buộc lấy từ $\text{fold}_k$, trong khi vector văn bản $g_v$ được trích xuất từ đồ thị $G_k = \text{train} \setminus \text{fold}_k$.
  - Tên của node đích hoàn toàn vắng mặt $100\%$ trong văn bản của $\text{fold}_k$, triệt tiêu hoàn toàn đường tắt văn bản.
* **Kết quả:** `valid L_mask` giảm từ $1.4921$ xuống **$0.2587$**; Mean Rank trên `kegg50k` giảm ngoạn mục từ $304.6$ xuống **$192.0 \pm 16.8$**; MRR nhóm node đuôi dài (`deg <= 2`) tăng vọt từ $0.0782$ lên **$0.1227 \pm 0.0090$** (+79.4% so với `B0`).

---

### 5.3. Cổng Gộp Nhánh Gated Residual (`alt-gate`) vs MLP Branch Fusion
* **Hiện tượng:** `alt-gate` vượt trội hơn `full-3stage` (dùng MLP) tới **$+0.0413^*$ MRR** ($0.3447$ so với $0.3034$ trên `kegg50k`).
* **Cơ chế Kỹ thuật:**
  - Mạng MLP 2 lớp có quá nhiều bậc tự do, dễ bị overfit vào các tổ hợp đặc trưng cục bộ.
  - Ngược lại, Cổng Sigmoid mềm $\beta \odot h_{\text{ppr}} + (1-\beta) \odot h_{\text{rgcn}}$ đóng vai trò như một **bộ điều chuẩn lồi (convex regularizer)**. Nó tự động cân chỉnh trọng số $\beta$: gán trọng số cao cho PPR trên các node ít liên kết (cần thông tin toàn cục) và gán trọng số cao cho R-GCN trên các node liên kết dày đặc (cần thông tin quan hệ đa kiểu cục bộ).

---

### 5.4. Khối Mạng Đồ thị R-GCN vs Không Dùng GNN (`no-gnn`)
* **Hiện tượng:**
  - Trên đồ thị lớn `suppkg_v1` ($N = 38{,}915$), cấu hình đầy đủ có R-GCN (`alt-gate_bs2000`) đạt MRR $0.4350$ (sampled) và $0.0295$ (full), Mean Rank $= 2208.6$.
  - Cấu hình `no-gnn` tụt xuống MRR $0.3880$ (sampled) và $0.0254$ (full), Mean Rank $= 2793.2$. Việc loại bỏ R-GCN làm tụt **$-0.0470$ MRR** và làm thứ hạng trung bình xấu đi tới **$584.6$ bậc**.
* **Ý nghĩa:** Mặc dù embedding văn bản từ LLM rất mạnh, R-GCN vẫn là thành phần sống còn để thực hiện **truyền tin cấu trúc quan hệ đa kiểu (multi-relational message passing)** mà vector văn bản tĩnh không thể thay thế.

---

### 5.5. Bóc tách Nguồn Văn bản: Tên Node ($t_v$) vs Lân cận ($g_v$) và Sức mạnh Hợp nhất
* **Sự đối lập giữa hai tập dữ liệu:**
  - Trên `kegg50k`: Tên thực thể mang tính định danh sinh học cao, nên `only-text` ($0.3052$) mạnh hơn `only-graphtext` ($0.2980$).
  - Trên `suppkg_v1`: Do đồ thị thưa và các thực thể có tính chức năng tương tác cao, văn bản lân cận $g_v$ chứa thông tin phong phú hơn, giúp `only-graphtext` đạt MRR **$0.3916$**, áp đảo `only-text` ($0.3398$, kém hơn $-0.0518$).
* **Sức mạnh Hợp nhất Đa phương thức:**
  - Khi kết hợp cả hai qua cổng `alt-gate_bs2000`, mô hình đạt đỉnh **$0.4350$ MRR**, vượt trội cả hai nhánh đơn lẻ ($+0.0434$ so với graphtext và $+0.0952$ so với text).
  - Phân tích theo bậc: Với node đuôi dài (`deg <= 2`), `only-text` mạnh hơn (`MRR = 0.2271` vs $0.1295$). Ngược lại với node bậc cao (`deg > 10`), `only-graphtext` vượt trội ($0.4336$ vs $0.3649$). Cơ chế Gated Fusion đã bù trừ hoàn hảo khoảng trống thông tin giữa hai nguồn.

---

### 5.6. Vai trò của Nhánh Tô-pô Toàn cục PPR (`only-ppr`)
* **Trên `kegg50k`:** Mô hình chỉ dùng khuếch tán PPR đạt MRR $0.3166$ (vượt xa `B0` ở mức $0.2712$). Đặc biệt trên nhóm node đuôi dài (`deg <= 2`), `only-ppr` đạt MRR tới **$0.1492$**, cao nhất trong toàn bộ các cấu hình đơn lẻ.
* **Trên `suppkg_v1`:** Do đồ thị cực kỳ thưa, ma trận PPR bị loãng, khiến `only-ppr` đơn độc bị sụt giảm nghiêm trọng (MRR chỉ $0.2226$, MR $= 7297.7$).
* **Kết luận:** PPR là kênh neo giữ tô-pô toàn cục tuyệt vời cho các node ít liên kết, nhưng **bắt buộc phải chạy song song (parallel)** với R-GCN chứ không thể đứng độc lập.

---

### 5.7. Khối Đường truyền Tắt Phần dư (Residual Connection - `no-residual`)
* **Hiện tượng:** Việc ngắt bỏ kết nối tắt residual (`no-residual`):
  - Trên `kegg50k`: MRR tụt từ $0.3447 \to 0.3270$, Mean Rank tăng từ $253.9 \to 261.4$.
  - Trên `suppkg_v1`: Full MRR tụt từ $0.0295 \to 0.0228$ (giảm tương đối **$-22.7\%$**) và Mean Rank xấu đi từ $2208.6 \to 2382.3$.
* **Cơ chế Kỹ thuật:** Residual Connection bảo toàn vector đặc trưng ngữ nghĩa ban đầu từ Funnel Projector, chống hiện tượng **oversmoothing** và triệt tiêu gradient khi thông điệp truyền qua nhiều tầng quan hệ GNN.

---

### 5.8. Năng lực Dự đoán Quy nạp Inductive ($c_2, c_3$) trên Đồ thị Lớn `suppkg_v1`
* **Thách thức của Node bậc 0:** Trên lát cắt Semi-inductive $c_2$ ($1{,}520$ cạnh nối 1 node mới bậc 0 vào đồ thị), các mô hình GNN truyền thống như `B0`, `B1` hoàn toàn bất lực (MRR của `B1` tụt xuống gần bằng 0: $0.0005$) vì node bậc 0 không có bất kỳ cạnh nào để truyền tin.
* **Cơ chế Giải quyết của FuseLinker+:**
  - Mở đầu tệp $g_v$ luôn có **Mỏ neo định danh (Anchor Identity)** chứa tên và loại thực thể, giúp LLM ánh xạ node về không gian ngữ nghĩa phù hợp thay vì gán vector rỗng.
  - **Stage 1A** thực hiện căn chỉnh $t_v \leftrightarrow g_v$ trên toàn bộ $N$ node (bao phủ cả $2{,}877$ node bậc 0).
  - Kết hợp với huấn luyện **Out-of-Fold**, `full-3stage_oof` đạt **`MRR = 0.3746`**, **`Hits@10 = 0.7293`**, **`MR = 9.5`** (giao thức `sampled`) và **`MRR = 0.0152`**, **`MR = 2420.3`** (giao thức `full`) trên lát cắt $c_2$.
  - Trên lát cắt Fully-inductive $c_3$ ($34$ cạnh nối giữa 2 node hoàn toàn mới), `full-3stage` đạt **`MRR(full) = 0.0269`**, gấp **$7.5$ lần** `B0` ($0.0036$) và **$12.8$ lần** `alt-joint` ($0.0021$).

---

## 6. Bảng Phán quyết Kiến trúc Toàn diện (Architecture Decision Matrix)

Tổng hợp toàn bộ các phát hiện thực nghiệm, dưới đây là bảng phán quyết chuẩn xác về các khối kiến trúc:

| Khối Kiến trúc | Quyết định | Tác động Định lượng ($\Delta \text{MRR}$) | Cơ chế Kỹ thuật & Bằng chứng Thực nghiệm |
| :--- | :---: | :---: | :--- |
| **Multitask Joint Training (`alt-joint`)** | ❌ **LOẠI BỎ** | **$-0.1237^*$** ($0.3034 \to 0.1797$) | Gây xung đột gradient trực tiếp giữa $L_{\text{CL}}$, $L_{\text{mask}}$ và $L_{\text{DM}}$ trong cùng 1 vòng lặp. |
| **MLP Branch Fusion (`branch_fusion="mlp"`)** | ❌ **LOẠI BỎ** | **$-0.0413^*$** ($0.3447 \to 0.3034$) | Mạng MLP dư thừa tham số dễ học vẹt đường tắt văn bản (text shortcut), triệt tiêu tín hiệu cấu trúc đồ thị. |
| **Serial Branch Connection (`alt-serial`)** | ❌ **LOẠI BỎ** | **$-0.0292$** ($0.3447 \to 0.3155$) | Xếp chồng PPR nối tiếp vào R-GCN làm tăng độ trễ tính toán nhưng không hiệu quả bằng phân tách song song. |
| **Single Modality Input (`only-text`, `only-graphtext`)** | ❌ **LOẠI BỎ** | **$-0.0434$ đến $-0.0952$** trên SuppKG | Mỗi loại văn bản chỉ mạnh ở một vùng bậc; dùng đơn lẻ làm mất thông tin bù trừ đa chiều. |
| **Gated Residual Sigmoid (`alt-gate`)** | ✅ **GIỮ LẠI** | **$+0.0413^*$** so với MLP | Trọng số cổng $\sigma(W [z_{\text{sub}}; z_{\text{ppr}}])$ thích ứng linh hoạt theo mật độ liên kết kề của từng node. |
| **Hierarchical 3-Stage Training** | ✅ **GIỮ LẠI** | Tối ưu Mean Rank: $252.1 \to \mathbf{192.0}$ | Phân tách không gian: Căn chỉnh liên phương thức ($L_{\text{CL}}$) $\to$ Học biểu diễn đồ thị ($L_{\text{mask}}$) $\to$ Phân loại liên kết ($L_{\text{DM}}$). |
| **Out-of-Fold Embeddings (`_oof`)** | ✅ **GIỮ LẠI** | Mean Rank: $304.6 \to \mathbf{192.0}$ | Triệt tiêu hoàn toàn hiện tượng rò rỉ cạnh test vào vector văn bản 1-hop, đảm bảo tính quy nạp chuẩn mực. |
| **Funnel Projector ($768 \to 512 \to 384$)** | ✅ **GIỮ LẠI** | **$+0.0655^*$** so với baseline B0 | Nén biểu diễn phi tuyến có điều hòa Dropout ($0.2$) và LayerNorm, chống suy biến không gian vector của LLM. |
| **Residual Connection quanh GNN** | ✅ **GIỮ LẠI** | $+0.0177$ (kegg), $+22.7\%$ Full MRR (suppkg) | Bảo toàn thông tin từ Projector gốc, chống suy giảm gradient và triệt tiêu hiện tượng oversmoothing. |
| **PPR Topological Branch (Parallel)** | ✅ **GIỮ LẠI** | Tăng vọt MRR node `deg <= 2` lên **$0.1492$** | Cung cấp thông tin tô-pô toàn cục tầm xa, bù đắp hữu hiệu cho các node có bậc lân cận thấp. |

---

## 7. Hướng dẫn Lệnh CLI Tái lập Thực nghiệm Toàn diện

Toàn bộ các kết quả trên đều có thể được tái lập chính xác $100\%$ thông qua các lệnh CLI chuẩn hóa:

```bash
# 1. Chạy toàn bộ 16 bài kiểm thử unit tests (kiểm tra data, model, evaluate):
/home/anhlq/Documents/2026-ltt/FuseLinker2026/.venv/bin/python -m unittest discover -s tests/fuselinker_plus/core -t . -v

# 2. Chạy Ablation 10 cấu hình nền tảng trên kegg50k qua 3 seeds (42, 43, 44):
bash /home/anhlq/Documents/2026-ltt/fuselinker_plus/run_ablation.sh kegg50k "42 43 44"

# 3. Chạy các cấu hình Out-of-Fold trên kegg50k:
for seed in 42 43 44; do
  /home/anhlq/Documents/2026-ltt/FuseLinker2026/.venv/bin/python -m fuselinker_plus.train \
    --data kegg50k --config full-3stage --graphtext_version oof --seed "$seed" --run_suffix _oof
  /home/anhlq/Documents/2026-ltt/FuseLinker2026/.venv/bin/python -m fuselinker_plus.train \
    --data kegg50k --config alt-gate --graphtext_version oof --seed "$seed" --run_suffix _oof
done

# 4. Chạy 6 cấu hình bóc tách sâu trên PubMedBERT (kegg50k và suppkg_v1):
for data in kegg50k suppkg_v1; do
  bs=$([ "$data" = "suppkg_v1" ] && echo 2000 || echo 250)
  for cfg in only-text only-graphtext no-gnn only-ppr no-residual stage1a-only_oof; do
    /home/anhlq/Documents/2026-ltt/FuseLinker2026/.venv/bin/python -m fuselinker_plus.train \
      --data "$data" --config "$cfg" --encoder pubmedbert --graph_batch_size "$bs" --seed 42
  done
done

# 5. Chạy cấu hình tối ưu chuẩn trên suppkg_v1 (batch size 2000):
/home/anhlq/Documents/2026-ltt/FuseLinker2026/.venv/bin/python -m fuselinker_plus.train \
  --data suppkg_v1 --config alt-gate --graph_batch_size 2000 --seed 42 --run_suffix _bs2000

# 6. Xuất báo cáo tổng hợp thống kê Mean ± Std và Bảng độ lệch Δ:
/home/anhlq/Documents/2026-ltt/FuseLinker2026/.venv/bin/python -m fuselinker_plus.summarize --dataset kegg50k
/home/anhlq/Documents/2026-ltt/FuseLinker2026/.venv/bin/python -m fuselinker_plus.summarize --dataset suppkg_v1
```
