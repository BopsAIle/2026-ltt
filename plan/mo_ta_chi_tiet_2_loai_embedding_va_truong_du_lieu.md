# TÀI LIỆU MÔ TẢ CHI TIẾT 2 LOẠI EMBEDDING VÀ CÁC TRƯỜNG DỮ LIỆU SỬ DỤNG
*(Hệ thống biểu diễn thực thể và cấu trúc đồ thị cho FuseLinker+)*

---

## I. NGUYÊN TẮC THIẾT KẾ CỐT LÕI

Để hai loại embedding vừa **giàu thông tin sinh học**, vừa **độc lập góc nhìn** (không bị trùng lặp / ăn gian khi học Contrastive Learning, đồng thời hỗ trợ tốt cho Gated Fusion và các node mới ở nhóm `c2`, `c3`), hệ thống tách bạch theo ranh giới:

1. **BÊN 1 — Embedding Thực thể & Ngữ nghĩa nội tại (`fp_name_rich` / Intrinsic View):**
   - Trả lời câu hỏi: *"Bản thân node này là thực thể y sinh gì?"*.
   - **Chỉ sử dụng thông tin nội tại** của node (Tên chuẩn, tên đồng nghĩa, vị trí di truyền, phân cấp y học).
   - **Tuyệt đối không dùng cạnh đồ thị**.
   - Bao phủ 100% kể cả các node cô lập chưa từng có cạnh trong tập train.

2. **BÊN 2 — Embedding Ngữ cảnh & Cấu trúc đồ thị (`fp_graphtext_rich` / Extrinsic View):**
   - Trả lời câu hỏi: *"Node này đứng ở đâu và tương tác với ai trong mạng?"*.
   - **Sử dụng cấu trúc tập cạnh `train`** (xếp hạng hàng xóm lai giữa Hub và độ đặc thù IDF, ghi nhận quy mô kết nối $n_r$, tóm tắt cấu trúc topo).
   - **Đặc biệt:** Luôn đưa **tên và loại của chính node vào câu mở đầu (Anchor Identity)** để làm mỏ neo định danh, triệt tiêu hoàn toàn hiện tượng sụp đổ biểu diễn (collapse) cho các node cô lập (degree = 0).

---

## II. BÊN 1: CHI TIẾT CÁC TRƯỜNG DỮ LIỆU ĐƯỢC THÊM VÀO CHO TỪNG LOẠI THỰC THỂ

Hiện tại code cũ (`names.py`) chỉ lấy đúng 1 tên ngắn (1–3 từ, ví dụ: `"PLCE1"`, `"hypertension"`). Thiết kế mới khai thác toàn bộ các trường sẵn có trong `fuselinker_plus/raw/`:

### 1. Thực thể GENE (Hetionet & KEGG50k)
* **Nguồn dữ liệu:** `fuselinker_plus/raw/ncbi/Homo_sapiens.gene_info.gz` (kết hợp `hsa.tsv` của KEGG).
* **Các trường cũ đang lấy:** Cột 3 (`Symbol`) và Cột 9 (`description`).
* **Các trường BỔ SUNG chi tiết:**
  - **`Synonyms` (Cột 5 trong gene_info):** Các ký hiệu gen viết tắt đồng nghĩa / alias (ví dụ: `PLCE`, `NPHS3`). Giúp mô hình ngôn ngữ nhận diện đúng các cách viết khác nhau trong các bài báo y văn PubMed.
  - **`type_of_gene` (Cột 10):** Phân loại sinh học của gen (`protein-coding`, `ncRNA`, `pseudo`, `snoRNA`, `tRNA`,...). Gen mã hóa protein có cơ chế tác động và tương tác hoàn toàn khác với ARN không mã hóa hay gen giả.
  - **`chromosome` (Cột 7) & `map_location` (Cột 8):** Vị trí nhiễm sắc thể và dải băng tế bào học (ví dụ: `10q23.33`). Các gen nằm cùng locus thường thuộc cùng cụm chức năng hoặc đồng biểu hiện.
  - **`Other_designations` (Cột 14):** Tên đầy đủ của các sản phẩm protein, enzyme và tên gọi lịch sử (ví dụ: `1-phosphatidylinositol 4,5-bisphosphate phosphodiesterase epsilon-1`). Cung cấp vốn từ vựng chức năng sinh hóa chi tiết nhất cho BERT.
* **Mẫu câu chuẩn (Template):**
  > `"Gene: PLCE1 (phospholipase C epsilon 1). Synonyms: NPHS3, PLCE. Biotype: protein-coding. Chromosome: 10 (10q23.33). Alternative product: 1-phosphatidylinositol 4,5-bisphosphate phosphodiesterase epsilon-1."`

---

### 2. Thực thể THUỐC / HỢP CHẤT (`Drug / Compound`) (KEGG, Hetionet, SuppKG)
* **Nguồn dữ liệu:** `fuselinker_plus/raw/kegg/drug.tsv`, `hetionet-v1.0-nodes.tsv`, `cui2name.json`.
* **Hiện trạng cũ:** Hàm `clean_kegg_drug` cắt bỏ toàn bộ tên biệt dược và chuẩn dược điển sau dấu `;`.
* **Các trường BỔ SUNG chi tiết:**
  - **`Trade / Brand Names (TN)` & Chuẩn Dược điển (`JAN/USAN/INN`, `USP`):** Các tên thương mại (ví dụ `Coretec (TN)`, `Adeflavin (TN)`) và mã dược điển quốc tế (INN, USAN). Nhiều tài liệu lâm sàng chỉ nhắc đến tên biệt dược phổ biến thay vì tên hóa học gốc.
  - **`Synonym & Chemical Names`:** Các tên gọi đồng nghĩa về thành phần hóa học (ví dụ: `Nadide` kèm `Nicotinamide adenine dinucleotide`).
  - **`Pharmacologic Class` (Hetionet) / `Semantic Group` (SuppKG):** Phân lớp dược lý học (ví dụ: `beta-lactam antibacterial`, `HMG-CoA reductase inhibitor`) hoặc nhóm ngữ nghĩa UMLS `Chemicals & Drugs`.
* **Mẫu câu chuẩn (Template):**
  > `"Drug: Olprinone hydrochloride hydrate. Brand and pharmacopoeia names: Coretec; JAN; USAN. Category: Chemicals & Drugs (cardiovascular agent, phosphodiesterase inhibitor)."`

---

### 3. Thực thể BỆNH HỌC (`Disease`) (KEGG, Hetionet, SuppKG)
* **Nguồn dữ liệu:** `fuselinker_plus/raw/kegg/disease.tsv`, `hetionet-v1.0-nodes.tsv`, `SemGroups.txt`, `SRDEF`.
* **Hiện trạng cũ:** Chỉ lấy cụm từ đầu tiên trước dấu `;` hoặc `|`.
* **Các trường BỔ SUNG chi tiết:**
  - **`Clinical Synonyms / Aliases`:** Giữ lại 2–3 thuật ngữ chẩn đoán tương đương (ví dụ `B-cell acute lymphoblastic leukemia` kèm `B-cell acute lymphocytic leukemia`).
  - **`UMLS Semantic Group & Semantic Type`:** Gán nhóm lớn `Disorders (DISO)` cùng loại chi tiết: `Neoplastic Process (neop)`, `Disease or Syndrome (dsyn)`, `Pathologic Function (patf)`.
  - **`Disease Hierarchy / Definition` (từ UMLS `SRDEF`):** Định nghĩa bản chất bệnh học (ác tính, rối loạn chuyển hóa hay truyền nhiễm).
* **Mẫu câu chuẩn (Template):**
  > `"Disease: B-cell acute lymphoblastic leukemia. Clinical synonyms: B-cell acute lymphocytic leukemia, precursor B-cell ALL. Category: Disorders (Neoplastic Process, malignant hematologic disease)."`

---

### 4. Thực thể THỰC PHẨM CHỨC NĂNG & DƯỢC LIỆU (`SuppKG_v1`)
* **Nguồn dữ liệu:** `supp_kg.json`, `cui2name.json`, `SemGroups.txt`, `SRDEF`.
* **Hiện trạng cũ:** Chỉ lấy `cui2name` hoặc `terms[0]`.
* **Các trường BỔ SUNG chi tiết:**
  - **`Expanded Terms`:** Trích xuất toàn bộ mảng `terms` (chọn 3–5 từ đồng nghĩa phong phú nhất, lọc bỏ trùng lặp).
  - **`Semantic Group`:** Map mã SemType (`bacs`, `hops`, `dsyn`, `phsu`,...) sang 15 nhóm ngữ nghĩa cấp cao trong `SemGroups.txt` (`Chemicals & Drugs`, `Disorders`, `Physiology`,...).
  - **`UMLS Tree Number & Definition`:** Cột 3 và 4 của file `SRDEF` (ví dụ `A1.4.1.1.1` — `Pharmacologic Substance`).
  - **Phân loại đặc thù iDISK:** Ghi rõ là `Dietary Supplement Product` (chế phẩm) hay `Dietary Supplement Ingredient` (hoạt chất/dược liệu).
* **Mẫu câu chuẩn (Template):**
  > `"Entity: Aflatoxin. Synonyms: AFB1, aflatoxins. Category: Chemicals & Drugs. Classification: Hazardous or Poisonous Substance (biologically active substance, UMLS A1.4.1.1.3)."`

---

### 5. Thực thể SINH HỌC KHÁC (`Pathway`, `Biological Process`, `Anatomy`)
* **Nguồn dữ liệu:** `pathway_hsa.tsv`, `hetionet-v1.0-nodes.tsv`.
* **Các trường BỔ SUNG chi tiết:**
  - **`Biological System / Aspect`:** Xác định rõ bản chất là quy trình sinh học tế bào (`Biological Process`), hoạt tính phân tử (`Molecular Function`), vị trí giải phẫu (`Anatomy / Tissue`).
  - **`Organism & Class Context`:** Đối với pathway, xác định hệ thống tín hiệu tế bào người (`Homo sapiens, cellular signaling pathway`).
* **Mẫu câu chuẩn (Template):**
  > `"Biological Pathway: cAMP signaling pathway. Category: Cellular Process (human signal transduction pathway)."`

---

## III. BÊN 2: CHI TIẾT CẢI TIẾN VĂN BẢN ĐỒ THỊ (`fp_graphtext_rich`)

### 1. Bốn Điểm Cải Tiến Cốt Lõi
1. **Thuật toán Top-$K$ xếp hạng lai (Hub + Độ đặc thù IDF):**
   - Không chọn thuần túy theo bậc cao nhất (vì 49% slot bị chiếm bởi các hub chung chung).
   - Với mỗi nhóm `(quan hệ, chiều)`, chọn ra:
     - **2 hàng xóm có bậc cao nhất** (nắm bối cảnh hệ thống).
     - **3–4 hàng xóm có điểm đặc thù cao nhất** theo trọng số nghịch đảo bậc:
       $$\text{specificity}(u) = \frac{1}{\log(2 + \text{deg}(u))}$$
       *(Giúp phản ánh chính xác các tương tác chuyên biệt của node)*.
2. **Đưa quy mô kết nối ($n_r$) và phân bố quan hệ vào câu:**
   - Liệt kê rõ số lượng cạnh thực tế (`targets 24 genes`, `part of 8 pathways`), phân tách rõ ràng bằng dấu chấm phẩy `; `.
3. **Tóm tắt vị trí cấu trúc (Topological Summary):**
   - Mở đầu bằng thông số topo trong đồ thị `train`: tổng bậc ($k$), bậc vào/ra, vai trò mạng (`leaf`, `moderate`, `hub`).
4. **Bổ sung ngữ cảnh 2-hop cho node bậc thấp (Degree = 1):**
   - Với các node chỉ có 1 cạnh nối vào 1 hub khổng lồ (như 409 gen khứu giác cùng nối vào `Olfactory transduction`), bổ sung thêm thông tin chức năng 2-hop của hub đích.

### 2. Quy Định Bắt Buộc: Mỏ Neo Định Danh Tên Node (Anchor Identity)
- Trong code cũ (`verbalize.py`), tên node bị cố tình loại bỏ. Điều này khiến toàn bộ các node cô lập (degree = 0 trong `train`) bị gán chung 1 câu `"No known connections."`, dẫn đến **sụp đổ biểu diễn (representation collapse - vector giống hệt nhau 100%)**.
- **Giải pháp:** Bắt buộc đưa tên và loại của chính node vào câu mở đầu. Khi đó, kể cả khi node có bậc 0, PubMedBERT vẫn đọc được tên của node và ánh xạ về không gian ngữ nghĩa phù hợp.

---

### 3. Mẫu Minh Họa Cụ Thể Cho 3 Trường Hợp Đồ Thị

#### Trường hợp A: Node có bậc trung bình/cao (Đủ nhiều kết nối)
*Ví dụ gen `PLCE1` (HSA:51196) trong đồ thị `kegg50k` (nối với 8 pathways và 1 disease):*
> `"Graph Context: Node 'PLCE1' (Gene) has degree 9 (in: 0, out: 9, role: moderate-degree bridge).`  
> `- Part of 8 pathways (3 specific: Rap1 signaling pathway; Thyroid hormone signaling pathway; Proteoglycans in cancer | 2 general hubs: Calcium signaling pathway; cAMP signaling pathway).`  
> `- Associated with 1 disease: Nephrotic syndrome (direct specific target)."`

#### Trường hợp B: Node bậc thấp (Leaf node / 1–2 cạnh) — Kèm ngữ cảnh 2-hop
*Ví dụ gen thụ thể khứu giác `OR2T1` trong `kegg50k` (chỉ có 1 cạnh duy nhất nối vào pathway `Olfactory transduction`):*
> `"Graph Context: Node 'OR2T1' (Gene) is a leaf node with degree 1 (in: 0, out: 1).`  
> `- Part of 1 pathway: Olfactory transduction (large sensory transduction cluster involving G-protein coupled receptor activity)."`

#### Trường hợp C: Node cô lập (Degree = 0 trong `train`) — Khắc phục sụp đổ biểu diễn
*Ví dụ 2 bệnh khác nhau `H00358` (Acute promyelocytic leukemia) và `H00394` (Gout) không có cạnh nào trong train:*
* **Code cũ (bị lỗi):**
  - Cả 2 đều sinh chuỗi: `"Disease. No known connections."` $\to$ **Vector trùng khít 100% ($\cos = 1.0$)**.
* **Thiết kế mới (đã đưa tên node vào):**
  - **Với `H00358`:**  
    > `"Graph Context: Node 'Acute promyelocytic leukemia' (Disease) is an isolated entity with degree 0. No observed connections in the training network."`
  - **Với `H00394`:**  
    > `"Graph Context: Node 'Gout' (Disease) is an isolated entity with degree 0. No observed connections in the training network."`
* **Hiệu quả:** PubMedBERT ánh xạ `Acute promyelocytic leukemia` vào cụm ung thư máu ác tính, và ánh xạ `Gout` vào cụm viêm khớp chuyển hóa. Không còn hiện tượng trùng lặp vector!

---

## IV. BẢNG KIỂM TRA ĐỘ BAO PHỦ 100% TRÊN 3 TẬP DỮ LIỆU

| Tiêu chí kiểm tra | `kegg50k` (16,201 nodes) | `hetionet_aligned` (19,930 nodes) | `suppkg_v1` (38,915 nodes) |
|---|:---:|:---:|:---:|
| **Tỷ lệ có tên chuẩn** | **99.71%** (16,154/16,201) | **100.0%** (19,930/19,930) | **100.0%** (38,915/38,915) |
| **Độ phủ chi tiết từ `raw/`** | Gen: 99.58%<br>Thuốc: 100.0%<br>Bệnh: 99.79% | Gen: 99.74%<br>Thuốc: 100.0%<br>Bệnh: 100.0% | Terms: 100.0%<br>Preferred name: 97.52%<br>SemTypes & SemGroups: 100.0% |
| **Node có cạnh trong `train`** | **16,201 (100.0%)** | 19,643 (98.56%) | 36,038 (92.61%) |
| **Node cô lập (bậc 0 trong `train`)** | **0 node (0.00%)** | **287 node (1.44%)** | **2,877 node (7.39%)** |
| **Xử lý node cô lập** | Không có | Mỏ neo định danh tên node | Mỏ neo định danh tên node |
| **TỔNG ĐỘ BAO PHỦ BÊN 1 & 2** | **100.0%** | **100.0%** | **100.0%** |

---

## V. THUẬT TOÁN GHÉP NỐI VÀ TỰ ĐỘNG HÓA PIPELINE

Quy trình hoàn toàn tự động 100% qua các script Python, không làm thủ công:
1. **Lập chỉ mục nhanh (Pre-indexing in RAM):**
   - Đọc các bảng tra cứu từ `raw/` vào các Python dictionary: tra cứu $O(1)$ theo mã định danh node.
2. **Ghép câu tự động theo Template Engine:**
   - Điền tự động các trường thông tin y sinh vào mẫu định dạng thống nhất.
3. **Phân tích danh sách kề & Tính điểm Hybrid Specificity:**
   - Duyệt ma trận kề tập `train`, tính bậc và điểm IDF của từng láng giềng.
4. **Mã hóa theo lô trên GPU (Batch Encoding):**
   - Sử dụng DataLoader theo độ dài chuỗi (length-bucketed batching) đưa qua PubMedBERT trên GPU RTX 4090, tận dụng cơ chế VectorCache MD5 để tối ưu hóa thời gian tính toán.
