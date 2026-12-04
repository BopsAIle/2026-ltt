# QUY TRÌNH CHUẨN TẠO 2 EMBEDDING ĐẦU VÀO (TEXT EMBEDDING & GRAPH EMBEDDING) CHO FUSELINKER+
*(Bản hợp nhất & chuẩn hóa — Cập nhật ngày 2026-11-16, đã đối chiếu thực nghiệm trên dữ liệu gốc)*

> [!WARNING]
> **Trạng thái file trên đĩa:** Các file `fp_*_rich*` hiện có trên đĩa (sinh ngày 13/11/2026) được tạo từ code bản nháp cũ (vẫn còn câu `Category: ...`, `Biotype`, `Location`; thiếu `fp_texts_rich_fold{k}.jsonl`; `fp_checks_rich.json` đang gán cứng chuỗi `"PASSED"`). Toàn bộ dữ liệu cần được **build lại hoàn toàn** theo đúng quy chuẩn trong tài liệu này.

---

## I. TỔNG QUAN & NGUYÊN TẮC THIẾT KẾ CỐT LÕI

Mô hình **FuseLinker+** nhận hai bảng embedding đầu vào độc lập cho mỗi node (kích thước $N \times 768$):
1. **Ô Text (`--text_embedding_file`):** **BÊN 1 — Text Embedding (Hồ sơ thực thể nội tại / Intrinsic View)**.
   - Trả lời câu hỏi: *"Bản thân node này là thực thể y sinh gì?"*.
   - **Chỉ sử dụng thông tin thuộc tính nội tại** (tên chuẩn, tên đồng nghĩa, họ gen/protein, định nghĩa phân loại).
   - **Tuyệt đối không dùng cạnh đồ thị** (đảm bảo không rò rỉ cạnh valid/test và bao phủ cho cả các node cô lập inductive $c_2, c_3$).
   - Dùng **một bản duy nhất** cho toàn bộ quá trình huấn luyện và đánh giá.
2. **Ô Knowledge / Domain (`--knowledge_embedding_file`):** **BÊN 2 — Graph Embedding (Ngữ cảnh cấu trúc đồ thị / Extrinsic View)**.
   - Trả lời câu hỏi: *"Node này đứng ở đâu và tương tác với ai trong mạng?"*.
   - Được chuyển hóa từ danh sách cạnh của tập đồ thị đưa vào (tập `train` cho bản `full`, hoặc $G_k = \text{train} \setminus \text{fold}_k$ cho bản fold).
   - Bắt buộc có **Mỏ neo định danh (Anchor Identity)** ở câu mở đầu (tên + loại của node) để khắc phục hiện tượng sụp đổ biểu diễn diện rộng ở các node bậc 0 và node chia sẻ cùng hàng xóm.
   - Dựng thành **4 phiên bản:** 1 bản `full` (cho đánh giá) và 3 bản **out-of-fold** (`fold0`, `fold1`, `fold2`) chia theo cặp node để chống rò rỉ khi huấn luyện.

> [!IMPORTANT]
> - **Poincaré Embedding bị loại bỏ hoàn toàn** (không tạo, không nạp, không dùng kể cả cho baseline).
> - Mô hình ngôn ngữ chuẩn: **PubMedBERT** (`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`, revision `e1354b7`), đầu ra $768$ chiều, masked mean-pooling, chuẩn hóa $L_2 = 1.0$.
> - **Độ dài token chuẩn hóa:** Đặt `max_len = 256` cho cả 3 encoder (PubMedBERT, BERT, Flan-T5), phủ 100% hồ sơ rút gọn mà không bị cắt cụt (hồ sơ dài nhất đo trên Flan-T5 là 231 token). **Lưu ý:** Bắt buộc đổi sang thư mục cache mới (hoặc thêm `max_len` vào khóa băm) vì `VectorCache` hiện tại chỉ lấy MD5 của chuỗi văn bản.

---

## II. BẢNG ĐỐI CHIẾU TIẾN HÓA: CÁC ĐIỂM CŨ/SAI ĐÃ BỊ LOẠI BỎ VS. CHUẨN MỚI NHẤT

| Hạng mục | Thiết kế cũ (❌ Đã loại bỏ) | Lý do loại bỏ / Khuyết điểm thực nghiệm | Thiết kế chuẩn mới nhất (✅ Giữ lại & Áp dụng) |
|---|---|---|---|
| **Bên 1: Câu loại cố định** | Chèn câu chung: `"Category: Pharmacological substance."`, `"Category: Pathological condition."` | Các node cùng loại có câu giống hệt nhau, chiếm token và làm loãng mean-pool của PubMedBERT. Hồ sơ cũ (gồm câu Category cùng các trường chung khác như SRDEF, Biotype, Location) cho AUC thấp hơn bản chỉ có tên: SuppKG −0.034, Kegg50k −0.016. Đo riêng từng trường ở SuppKG: định nghĩa semtype −0.025, semantic type −0.015. | **Loại bỏ 100% câu category cố định khỏi văn bản.** Thông tin loại chỉ lưu làm nhãn rời (`type`) trong JSON metadata. |
| **Bên 1: Định nghĩa semtype từ SRDEF** | Đưa định nghĩa semantic type (`SRDEF`) vào hồ sơ SuppKG. | Là định nghĩa của *loại*, không phải của node; khiến 72% node có một node khác gần trùng vector ($\cos \ge 0.95$). | **Loại bỏ hoàn toàn.** Không đưa định nghĩa type vào văn bản. |
| **Bên 1: Cơ chế & Công dụng của Thuốc** | Đưa `CLASS` ("Selective COX2 inhibitor"), `EFFICACY`, `Pharmacologic Class`, `TARGET` vào thuốc. | **Rò rỉ cạnh nghiêm trọng:** `TARGET` lộ nguyên văn 40% cạnh valid/test; `CLASS`/`EFFICACY` lộ theo nghĩa đích tác dụng và bệnh điều trị (`DRUG_TARGET_GENE`, `DRUG_EFFICACY_DISEASE`). | **Xếp vào nhóm CẤM / TRÁNH.** Thuốc chỉ giữ: Tên chính + Tên hoạt chất phụ. |
| **Bên 1: Mô tả bệnh & Chuỗi network** | KEGG Disease `DESCRIPTION` (kể gen đột biến), KEGG Network `DEFINITION` (`EGF -> EGFR -> ...`). | Rò rỉ nguyên văn các cạnh gen–bệnh (13% cạnh valid/test) và chuỗi gen của network (32% cạnh valid/test). | **Xếp vào nhóm CẤM / TRÁNH.** Network chỉ giữ tên; Bệnh chỉ giữ đồng nghĩa, bệnh cha/con và mục ICD-11 cuối. |
| **Bên 1: Tọa độ NST & Biotype** | Đưa `chromosome`, `map_location`, `type_of_gene`, `locus_type` vào Gen. | 97–99% gen là `protein-coding` (không mang thông tin phân biệt); tọa độ dải băng NST không liên quan chức năng và không giúp tăng AUC. | **Loại bỏ.** Chỉ giữ: Ký hiệu gen, tên mô tả, tên đồng nghĩa, tên khác của protein, họ gen (HGNC) và họ protein (UniProt). |
| **Bên 1: Bịa tên cho 47 node thiếu ở Kegg50k** | Dùng Entrez ID hiện đại hoặc mã chuột để gán tên (`BIRC2`, `LGR4`, `RORA`, `CTNNB1`,...). | **Sai lệch dữ liệu:** Hàng xóm thật trong train cho thấy đó là các thực thể hoàn toàn khác (`HSA:12127` nối với Telotristat — đích TPH; `HSA:16935` nối với Epacadostat — đích IDO1). Gán tên sai tạo nhiễu giả. | **Không bịa tên.** Giữ nguyên quy tắc `unnamed` kèm cờ `"no_name": true` (hoặc khôi phục từ bản lưu trữ KEGG cũ nếu xác minh được chính xác). |
| **Bên 2: Tiền tố `{type}. ` ở mỗi đoạn quan hệ** | Mở đầu mỗi đoạn quan hệ bằng `{type}. ` (ví dụ: `"Gene. is part of pathways..."`). | Lặp lại câu cố định trong cùng loại node, gây loãng mean-pool giống hệt lỗi câu Category ở Bên 1. Loại node đã có ở câu Anchor. | **Bỏ tiền tố `{type}. ` ở các đoạn quan hệ** (hoặc chuyển thành câu có chủ ngữ tên node). |
| **Bên 2: Tên node trong Graph-Text** | Cố tình giấu tên node ở Bên 2, chỉ mở đầu bằng loại node. | Gây trùng lặp hàng loạt: Kegg50k có 51% node (8,245 node) trùng text; mọi node bậc 0 cùng loại ra chung một câu `"No known connections"`. Gây false negatives trong InfoNCE. | **Bắt buộc có Mỏ neo định danh (Anchor Identity):** Đưa tên và loại của chính node vào câu mở đầu. |
| **Bên 2: Chọn Top-5 theo bậc** | Chọn 5 hàng xóm có degree cao nhất. | 36–49% ô hàng xóm bị chiếm bởi các node hub chung chung (`"extract"`, `"disease"`, `"cell"`, `"growth"`). | **Chiến lược xếp hạng Lai:** Chọn 2 Hub (bậc cao nhất) + 3 Đặc thù (bậc thấp nhất trong phần còn lại). |
| **Bên 2: Ngữ cảnh 2-hop cho node bậc 1** | Thêm thông tin 2-hop cho node chỉ có 1 cạnh. | 83.2% node bậc 1 ở Kegg50k chia sẻ hàng xóm với node bậc 1 khác (409 gen cùng nối vào `Olfactory transduction`), 2-hop giống hệt nhau không giúp phân biệt. | **Chốt KHÔNG làm 2-hop.** Giữ mô tả 1-hop trực tiếp. |
| **Bên 2: Dấu phân cách hàng xóm** | Dùng dấu phẩy `, ` để nối tên hàng xóm. | Nhiều tên gốc đã chứa dấu phẩy (đếm trên `fp_names.json`: Hetionet **1,031 tên**, Kegg50k **740 tên**, SuppKG **2,493 tên**) gây nhập nhằng ranh giới. | **Chuẩn hóa dùng dấu chấm phẩy `; `.** |

---

## III. BÊN 1: CHI TIẾT TEXT EMBEDDING (HỒ SƠ THỰC THỂ NỘI TẠI)

### 1. Nguyên tắc trích xuất & Độ dài
- Chỉ lấy các trường thuộc nhóm **DÙNG** đã qua kiểm toán rò rỉ và đánh giá thực nghiệm ngày 15/11/2026.
- Khi một trường không có dữ liệu cho node đang xét, **bỏ qua hoàn toàn cụm đó** (không sinh nhãn rỗng kiểu `"Synonyms: ."`).
- Xếp các trường theo thứ tự ưu tiên cố định: **Câu tên $\to$ Đồng nghĩa $\to$ Tên khác $\to$ Họ/Nhóm $\to$ Định nghĩa**.
- Đặt `max_len = 256` token cho cả 3 encoder.

### 2. Nguồn dữ liệu, Quy tắc làm sạch & Mẫu câu chuẩn cho từng loại node

#### 2.1. Gen (`Gene`) — Kegg50k (8,881 nodes) & Hetionet (18,270 nodes)
* **Nguồn dữ liệu:**
  - `fuselinker_plus/raw/ncbi/Homo_sapiens.gene_info.gz` (cột 3 `Symbol`, cột 9 `description`, cột 5 `Synonyms`, cột 14 `Other_designations`).
  - `fuselinker_plus/raw/hgnc/hgnc_complete_set.txt` (`gene_group` — Họ gen theo HGNC, nối qua `entrez_id`).
  - `fuselinker_plus/raw/uniprot/uniprot_human_reviewed.tsv` (`Protein families` — Họ protein theo UniProt Swiss-Prot, nối qua `GeneID`).
* **Quy tắc chọn & giới hạn số mục:**
  - `Synonyms`: Lấy tối đa **6** mục đầu tiên theo thứ tự trong `gene_info`.
  - `Also known as`: Duyệt tuần tự cột `Other_designations` theo đúng thứ tự xuất hiện trong file NCBI, bỏ các tên trùng (không phân biệt hoa/thường) với `Symbol` hoặc `description`, lấy tối đa **2** mục đầu tiên.
  - `Gene family`: Lấy tối đa **3** nhóm từ `gene_group` của HGNC.
  - `Protein family`: Lấy tối đa **1** mục từ `Protein families` của UniProt.
* **Mẫu câu chuẩn:**
  ```text
  Gene: {Symbol} ({description}). Synonyms: {Synonyms}. Also known as: {Other_designations}. Gene family: {gene_group}. Protein family: {protein_family}.
  ```
* **Ví dụ thực tế trích xuất từ nguồn (Gen `PLCE1`, Entrez `51196`):**
  > `Gene: PLCE1 (phospholipase C epsilon 1). Synonyms: NPHS3, PLCE, PPLC. Also known as: 1-phosphatidylinositol 4,5-bisphosphate phosphodiesterase epsilon-1; PLC-epsilon-1. Gene family: Phospholipases; C2 domain containing phospholipases.`  
  > *(Ghi chú: Trong dữ liệu thật, cột `Protein families` của UniProt cho `PLCE1` để trống nên cụm `Protein family` tự động được lược bỏ).*

#### 2.2. Thuốc / Hợp chất (`Drug / Compound`)
* **Kegg50k (4,670 drugs):**
  - **Nguồn:** `fuselinker_plus/raw/kegg/drug.tsv` (mỗi dòng gồm các tên phân tách bởi `; `).
  - **Quy tắc làm sạch tag dược điển và lọc tên:**
    - Trong `drug.tsv`, cuối mỗi tên thường có một hoặc nhiều thẻ ngoặc đơn như `(JAN)`, `(USP)`, `(INN)`, `(USAN)`, hoặc thẻ ghép `(JAN/USAN/INN)`, `(JP19/USP)`, `(TN)`.
    - Tên có chứa thẻ `(TN)` là tên thương mại/biệt dược $\to$ **loại bỏ hoàn toàn** (vì thực nghiệm cho thấy làm giảm AUC −0.006).
    - Với tên chính (mục đầu tiên) và các tên hoạt chất phụ còn lại: Dùng vòng lặp cắt bỏ mọi thẻ dược điển ở cuối chuỗi theo biểu thức chính quy chỉ khớp các từ khóa dược điển, đơn lẻ hoặc ghép bằng `/`. Danh sách từ khóa (đã đối chiếu toàn bộ thẻ cuối tên trong `drug.tsv`): `JAN`, `USAN`, `INN`, `prop.INN`, `BAN`, `DCF`, `USP`, `USP` kèm số La Mã (`USP XXX`, `USP XXXII`), `JP\d+`, `Non-JPS`, `NF`, `BP`, `EP`. Ví dụ regex cho một thẻ:
      ```text
      \s*\((?:JAN|USAN|INN|prop\.INN|BAN|DCF|USP(?: [IVXLC]+)?|JP\d+|Non-JPS|NF|BP|EP)(?:/(?:JAN|USAN|INN|prop\.INN|BAN|DCF|USP(?: [IVXLC]+)?|JP\d+|Non-JPS|NF|BP|EP))*\)\s*$
      ```
      Nhờ đó cắt sạch các thẻ ghép như `Tilmacoxib (JAN/USAN/INN)` mà **không cắt nhầm** hậu tố đồng vị/hóa học như `(123I)` trong `Iomazenil (123I) (JAN/INN)`, `(99mTc)`, hay cụm mô tả như `(genetical recombination)`.
    - Lấy tối đa **3** tên hoạt chất phụ đưa vào `Other names` (bỏ tên trùng với tên chính sau khi đã cắt thẻ).
  - **Mẫu câu chuẩn:**
    ```text
    Drug: {Name}. Other names: {Other_names}.
    ```
  - **Ví dụ thực tế trên Kegg50k:**
    - Với `D02042` (`Olprinone hydrochloride hydrate (JAN); Coretec (TN)`): Do `Coretec (TN)` bị loại bỏ nên không còn tên phụ $\to$
      > `Drug: Olprinone hydrochloride hydrate.`
    - Với `D01441` (`Imatinib mesylate (USAN); Imatinib mesilate (JAN); Gleevec (TN); Glivec (TN)`): Loại bỏ 2 biệt dược `(TN)`, cắt thẻ `(USAN)` và `(JAN)` $\to$
      > `Drug: Imatinib mesylate. Other names: Imatinib mesilate.`

* **Hetionet (1,524 compounds):**
  - **Nguồn:** `fuselinker_plus/raw/hetionet/hetionet-v1.0-nodes.tsv`.
  - **Mẫu câu chuẩn:**
    ```text
    Compound: {Name}.
    ```
  - **Ví dụ thực tế (`Compound::DB00982`):**
    > `Compound: Isotretinoin.`

#### 2.3. Bệnh học (`Disease`)
* **Kegg50k (1,873 diseases):**
  - **Nguồn:** `kegg/disease.tsv`, flat file `kegg/flat/disease.txt`, cây BRITE ICD-11 `kegg/brite/br08403.keg`.
  - **Các trường dùng & giới hạn:**
    - Tên chính (mục đầu trong `disease.tsv`).
    - `Synonyms`: Các tên sau dấu `;` trong `disease.tsv` (tối đa **4**).
    - `Broader disease`: Trường `SUPERGRP` trong `disease.txt`, bỏ mã `[DS:...]` ở cuối (tối đa **3**).
    - `Subtypes`: Trường `SUBGROUP` trong `disease.txt`, bỏ mã `[DS:...]` (tối đa **4**).
    - `ICD-11 entity`: Mục phân loại ICD-11 ngay phía trên bệnh trong cây `br08403.keg`, bỏ mã số ở đầu (tối đa **1**).
  - **Mẫu câu chuẩn:**
    ```text
    Disease: {Name}. Synonyms: {Synonyms}. Broader disease: {SUPERGRP}. Subtypes: {SUBGROUP}. ICD-11 entity: {ICD11_leaf}.
    ```
  - **Ví dụ thực tế (`H00001`):**
    > `Disease: B-cell acute lymphoblastic leukemia. Synonyms: B-cell acute lymphocytic leukemia. Broader disease: Non-Hodgkin lymphoma. Subtypes: Philadelphia chromosome positive acute lymphoblastic leukemia; B-cell lymphoblastic lymphoma. ICD-11 entity: Precursor B-lymphoblastic neoplasms.`

* **Hetionet (136 diseases):**
  - **Nguồn:** `hetionet-v1.0-nodes.tsv`, Disease Ontology `disease_ontology/doid.obo`.
  - **Các trường dùng & giới hạn:**
    - Tên chính từ `nodes.tsv`.
    - `Synonyms`: Chỉ lấy các dòng `synonym:` mang nhãn `EXACT` trong `doid.obo`, bỏ tên trùng tên chính (tối đa **5**).
    - `Definition`: Trường `def:` trong `doid.obo` (đổi dấu `_` thành khoảng trắng, bỏ phần `[url:...]` ở cuối).
  - **Mẫu câu chuẩn:**
    ```text
    Disease: {Name}. Synonyms: {Synonyms}. Definition: {Definition}.
    ```
  - **Ví dụ thực tế (`Disease::DOID:10763`):**
    > `Disease: hypertension. Synonyms: HTN; hyperpiesia; vascular hypertensive disorder. Definition: An artery disease characterized by chronic elevated blood pressure in the arteries.`

#### 2.4. Pathway & Network — Kegg50k (329 pathways, 448 networks)
* **Nguồn:** `kegg/pathway_hsa.tsv` (kèm `pathway_map.tsv`), `kegg/network.tsv`.
* **Làm sạch:** Pathway bỏ hậu tố `" - Homo sapiens (human)"`.
* **Mẫu câu chuẩn:**
  ```text
  KEGG pathway: {Name}.
  KEGG network: {Name}.
  ```
* **Ví dụ thực tế:**
  > `KEGG pathway: Olfactory transduction.`  
  > `KEGG network: EGF-EGFR-RAS-ERK signaling pathway.`

#### 2.5. Thực thể SuppKG (`suppkg_v1` — 38,915 nodes)
* **Nguồn:** `adint/cui2name.json` (tên chính cho 97.5% node), `suppkg_v1/supp_kg.json` (dùng `terms[0]` làm fallback cho 2.5% node còn lại), NCI Thesaurus `ncit/Thesaurus.OWL.zip` (nối qua thuộc tính `P207` UMLS CUI; các node `DC...` của iDISK tra bằng cách đổi tiền tố `DC` thành `C`).
* **Quy tắc lọc đồng nghĩa `P90` từ NCIt (tối đa 5 mục, giữ nguyên thứ tự xuất hiện của các dòng `P90` trong file `Thesaurus.owl`, không sắp xếp lại):**
  1. Bỏ các chuỗi trùng với tên chính hoặc trùng với `terms` của SuppKG (so sánh sau khi chuyển về chữ thường và bỏ dấu câu).
  2. Bỏ các chuỗi dài hơn **40 ký tự** (loại bỏ tên danh pháp hóa học IUPAC dài).
  3. Bỏ các chuỗi chứa **dãy từ 3 chữ số liên tiếp trở lên** (regex `\d{3,}`), giúp loại bỏ các mã số đăng ký như `"C.I. 75300"` nhưng vẫn giữ được tên như `"C.I. Natural Yellow 3"`.
* **Mẫu câu chuẩn:**
  ```text
  Entity: {Name}. Also called: {Synonyms_NCIt}.
  ```
* **Ví dụ thực tế (`DC0010467` — Curcumin):**
  > `Entity: Curcumin. Also called: C.I. Natural Yellow 3; Diferuloylmethane; Turmeric Yellow.`
  > *(Trong file NCIt, các `P90` của `C401` theo thứ tự: tên IUPAC dài (bỏ, > 40 ký tự), `C.I. 75300` (bỏ, có `\d{3,}`), `C.I. Natural Yellow 3`, `CURCUMIN`/`Curcumin`/`curcumin` (bỏ, trùng tên chính), `Diferuloylmethane`, `Turmeric Yellow`).*

#### 2.6. Xử lý 47 node Kegg50k bị gỡ khỏi KEGG hiện tại
- Gồm 3 pathway, 4 bệnh, 10 gen (mã đã rút) và 30 network không còn trong các bảng tra cứu hiện tại.
- **Quy tắc nhất quán giữa Bên 1 và Bên 2:**
  - Không bịa đặt tên từ nguồn ngoài không khớp ngữ cảnh.
  - Gán cờ `"no_name": true`.
  - Trường `name` (dùng khi xuất hiện làm hàng xóm ở Bên 2): đặt là `"an unnamed <type>"` (ví dụ `"an unnamed KEGG network"`).
  - Trường `profile` (dùng cho Bên 1): đặt là `"{Type}: an unnamed {type} (ID: {node_id})."` (giữ kèm mã ID như trong `names_rich.py` để 30 network không bị suy biến về cùng một vector giống hệt nhau ở Bên 1, đồng thời ghi nhận rõ đây là token định danh giữ chỗ cho các node mất tên).

---

## IV. BÊN 2: CHI TIẾT GRAPH EMBEDDING (NGỮ CẢNH CẤU TRÚC ĐỒ THỊ)

### 1. Thuật toán phân đoạn & Xây dựng Text
Với mỗi node $u$, văn bản đồ thị được dựng bằng hàm thuần từ danh sách cạnh của **một đồ thị đầu vào cụ thể** (tập `train` cho bản `full`, hoặc $G_k = \text{train} \setminus \text{fold}_k$ cho bản fold $k$):

#### Bước 1: Đoạn mở đầu — Mỏ neo định danh (Anchor Identity)
- **Tên hiển thị ở Anchor:** Sử dụng trường `name` chuẩn của node trong bảng tên (tức đối với gen là dạng `'SYMBOL (description)'`, ví dụ `'PLCE1 (phospholipase C epsilon 1)'`; đối với các loại khác là tên chính đã làm sạch).
- **Cách tính và hiển thị bậc:**
  - Sau khi loại bỏ self-loop và gộp các cạnh trùng, tổng bậc $d$ là tổng số cạnh duy nhất nối với node $u$.
  - Phân tách rõ cạnh có hướng (`in`, `out`) và cạnh đối xứng/vô hướng. Cạnh đối xứng là **mọi quan hệ được khai báo `sym` trong `relation_phrases.yaml`** (hiện gồm `GiG`, `GcG`, `CrC`, `DrD` ở Hetionet và `COEXISTS_WITH`, `INTERACTS_WITH` ở SuppKG; Kegg50k không có):
    - Nếu node chỉ có cạnh có hướng (như toàn bộ Kegg50k): in `(in: {in_deg}, out: {out_deg}, role: {role})`.
    - Nếu node có cạnh đối xứng: không cộng dồn cạnh đối xứng vào cả `in` lẫn `out` (tránh làm `in + out > d`), mà in thành `(in: {in_deg}, out: {out_deg}, undirected: {sym_deg}, role: {role})` (hoặc chỉ in `(undirected: {sym_deg}, role: {role})` nếu cả đồ thị chỉ đang xét các cạnh vô hướng).
  - Nhãn `role` theo tổng bậc $d$: `leaf node` ($d=1$), `sparse node` ($2 \le d \le 5$), `moderate-degree bridge` ($6 \le d \le 50$), `hub node` ($d > 50$).
- **Mẫu câu Anchor:**
  - Khi $d > 0$:
    ```text
    Graph Context: Node '{name}' ({type}) has {d} connections (in: {in}, out: {out}, role: {role}).
    ```
  - Khi $d = 0$ (Node cô lập trong đồ thị đang xét):
    ```text
    Graph Context: Node '{name}' ({type}) is an isolated entity with 0 connections in the training network.
    ```

#### Bước 2: Các đoạn mô tả quan hệ (Mỗi cặp `(quan hệ, chiều)` là một đoạn riêng)
Gom các hàng xóm của node $u$ theo từng `(r, dir)`, loại bỏ hàng xóm có `name` trùng với `name` của chính node $u$.
- **Bậc dùng để xếp hạng hàng xóm:** `deg[v]` phải được tính trên **chính đồ thị đầu vào của phiên bản đang dựng** (tập `train` cho bản `full`, $G_k$ cho bản `fold{k}`), không dùng bậc tính trên `train` đầy đủ cho các bản fold. Nếu không, cạnh thuộc $\text{fold}_k$ vẫn gián tiếp ảnh hưởng tới việc chọn hàng xóm.
- **Cách đếm `n_r`:** `n_r` là số hàng xóm **còn lại sau khi** bỏ self-loop và bỏ hàng xóm trùng tên, để con số `({n_r} connections)` khớp với danh sách được liệt kê. Tổng bậc $d$ ở Anchor vẫn đếm mọi cạnh duy nhất (kể cả cạnh tới hàng xóm trùng tên).
- **Cấu trúc đoạn (không lặp lại tiền tố `{type}. ` ở đầu câu):**
  ```text
  {relation_phrase} ({n_r} connections): {neighbors_string}.
  ```
  *(Nếu $n_r = 1$ thì dùng `(1 connection)`).*
- **Quy tắc chọn và nối tên hàng xóm trong `{neighbors_string}`:**
  - Dùng dấu chấm phẩy `; ` để ngăn cách giữa các hàng xóm (tuyệt đối không dùng dấu phẩy `, `).
  - **Khi $n_r \le 5$:** Liệt kê toàn bộ hàng xóm, sắp xếp theo `(deg[v], idx[v])` tăng dần (bậc thấp trước, cùng chiều với phần "đặc thù" của chiến lược lai; `idx[v]` là chỉ số hàng của node để phá hòa). Không duyệt trực tiếp trên `set` để kết quả không phụ thuộc `PYTHONHASHSEED`.
  - **Khi $n_r > 5$ (Chiến lược Xếp hạng Lai):**
    - **2 Hub:** Sắp xếp hàng xóm theo `(-deg[v], idx[v])`, lấy 2 node có bậc cao nhất.
    - **3 Đặc thù:** Trên phần hàng xóm còn lại, sắp xếp theo `(deg[v], idx[v])` (tương ứng với độ đặc thù $\text{specificity}(v) = \frac{1}{\log(2 + \text{deg}(v))}$ giảm dần), lấy 3 node có bậc thấp nhất.
    - Định dạng chuỗi:
      ```text
      {đặc_thù_1}; {đặc_thù_2}; {đặc_thù_3}; general hubs: {hub_1}; {hub_2}
      ```

### 2. Ví dụ minh họa thực tế chuẩn xác từ dữ liệu

#### A. Node bậc trung bình (`HSA:51196` — Gen `PLCE1` trong `kegg50k`)
- Trong tập `train` của Kegg50k, `HSA:51196` là đuôi (`in`) của 8 cạnh `PATHWAY_GENE` và 1 cạnh `DISEASE_GENE` $\to$ `d = 9`, `in = 9`, `out = 0`.
- Bậc của 8 pathway nối với `PLCE1` trong `train`:
  - 2 Hub bậc cao nhất: `Calcium signaling pathway` (bậc 661), `cAMP signaling pathway` (bậc 380).
  - 3 Pathway bậc thấp nhất (đặc thù nhất) trong 6 pathway còn lại: `Inositol phosphate metabolism` (bậc 75), `AGE-RAGE signaling pathway in diabetic complications` (bậc 88), `Phosphatidylinositol signaling system` (bậc 97). *(3 pathway ở giữa bị lược bỏ là Thyroid hormone 112, Proteoglycans in cancer 187, Rap1 signaling 198).*
- **Các đoạn văn bản sinh ra:**
  ```text
  [Đoạn 0 - Anchor (w_0 = log(1 + 9))]:
  Graph Context: Node 'PLCE1 (phospholipase C epsilon 1)' (Gene) has 9 connections (in: 9, out: 0, role: moderate-degree bridge).

  [Đoạn 1 - Pathway (w_1 = log(1 + 8))]:
  is part of pathways (8 connections): Inositol phosphate metabolism; AGE-RAGE signaling pathway in diabetic complications; Phosphatidylinositol signaling system; general hubs: Calcium signaling pathway; cAMP signaling pathway.

  [Đoạn 2 - Disease (w_2 = log(1 + 1))]:
  is associated with diseases (1 connection): Nephrotic syndrome.
  ```

#### B. Node bậc 1 (`HSA:26696` — Gen khứu giác `OR2T1` trong `kegg50k`)
```text
[Đoạn 0 - Anchor (w_0 = log(1 + 1))]:
Graph Context: Node 'OR2T1 (olfactory receptor family 2 subfamily T member 1)' (Gene) has 1 connection (in: 1, out: 0, role: leaf node).

[Đoạn 1 - Pathway (w_1 = log(1 + 1))]:
is part of pathways (1 connection): Olfactory transduction.
```

#### C. Node cô lập thực tế (Degree = 0 trong tập `train`)
> [!NOTE]
> Trong tập `train` bản `full`, Kegg50k không có node nào bậc 0 ($0 / 16,201$). Node bậc 0 chỉ xuất hiện ở **Hetionet** ($287$ node, gồm $277$ `Gene` và $10$ `Compound`, không có `Disease`), ở **SuppKG v1** ($2,877$ node), hoặc xuất hiện thêm trong các bản `fold0/1/2` khi rút bớt $1/3$ cạnh train.

*Ví dụ 2 node `Compound` bậc 0 trong tập `train` của Hetionet (`Compound::DB00529` và `Compound::DB00558`):*
- Với `Compound::DB00529`:
  > `Graph Context: Node 'Foscarnet' (Compound) is an isolated entity with 0 connections in the training network.`
- Với `Compound::DB00558`:
  > `Graph Context: Node 'Zanamivir' (Compound) is an isolated entity with 0 connections in the training network.`

Do câu mở đầu chứa tên thực thể riêng biệt của từng node, các node cô lập có tên khác nhau sẽ sinh ra các chuỗi văn bản khác nhau và không bị suy biến về cùng một vector đơn nhất như câu `"Compound. No known connections."` của bản cũ.

### 3. Công thức gộp đoạn thành Vector Đồ thị
Mỗi node $u$ có $M$ đoạn văn bản ($1$ đoạn mở đầu + $M-1$ đoạn quan hệ). Mỗi đoạn $i$ được mã hóa qua PubMedBERT (masked mean-pooling + chuẩn hóa $L_2$) thành vector $v_i \in \mathbb{R}^{768}$.

Vector tổng hợp $g_u$ được tính bằng trung bình có trọng số rồi chuẩn hóa $L_2$:
- Trọng số đoạn mở đầu: $w_0 = \log(1 + \max(1, d))$
- Trọng số đoạn quan hệ thứ $r$: $w_r = \log(1 + n_r)$

$$g_u^{\text{raw}} = \frac{\sum_{i=0}^{M-1} w_i v_i}{\sum_{i=0}^{M-1} w_i}, \quad g_u = \frac{g_u^{\text{raw}}}{\|g_u^{\text{raw}}\|_2} \in \mathbb{R}^{768}$$

---

## V. CƠ CHẾ 3-FOLD OUT-OF-FOLD & QUY TẮC SỬ DỤNG KHI HUẤN LUYỆN

### 1. Cách dựng 3 bảng Out-of-Fold
- Tập cạnh `train` được chia thành 3 phần rời nhau $\text{fold}_0, \text{fold}_1, \text{fold}_2$ theo cặp node không thứ tự (`fp_folds.tsv`, seed 42).
- Với mỗi $k \in \{0, 1, 2\}$, chỉ đưa tập cạnh giữ lại $G_k = \text{train} \setminus \text{fold}_k$ (chiếm $\approx 2/3$ số cạnh train) vào hàm verbalize để tạo ra bảng `fp_graphtext_rich_pubmedbert_768_fold{k}.npy`. Như vậy, toàn bộ các cạnh thuộc $\text{fold}_k$ đều **vắng mặt** trong văn bản hàng xóm của bảng `fold{k}`.

### 2. Nguyên tắc phối hợp giữa Bảng Embedding và Tập Cạnh trong lúc Train
> [!IMPORTANT]
> Hiện tại `train.py` đang nạp một bảng cố định cho cả lần chạy. Khi nâng cấp sang cơ chế out-of-fold, bắt buộc phải tuân thủ đúng luồng sau cho mỗi iteration:
> 1. **Chọn một fold $k \in \{0, 1, 2\}$ cho cả iteration:** Trong một lượt forward, mỗi node chỉ có một vector biểu diễn đầu vào, nên không thể nạp bảng fold theo từng cạnh riêng lẻ mà phải chọn một bảng `fold{k}` cho toàn bộ iteration đó.
> 2. **Tách biệt rạch ròi vai trò của $G_k$ và $\text{fold}_k$:**
>    - **Các cạnh mục tiêu cần dự đoán** (cả cạnh bị che $E_{\text{mask}}$ lẫn cạnh positive đưa vào chấm điểm DistMult) **bắt buộc phải lấy từ $\text{fold}_k$** (tập cạnh đã bị giấu khỏi văn bản của bảng `fold{k}`).
>    - **Đồ thị truyền tin (message passing cho R-GCN và PPR)** **chỉ được phép dùng các cạnh thuộc $G_k = \text{train} \setminus \text{fold}_k$**.
>    - *Lý do:* Nếu lấy cạnh positive của DistMult từ $G_k$, tên của hàng xóm đích đã nằm sẵn trong văn bản của bảng `fold{k}`, khiến mô hình học lối tắt *"hàng xóm có tên trong text $\to$ có cạnh"* (lối tắt này không tồn tại khi đánh giá trên `valid`/`test`). Ngược lại, nếu để cạnh $\text{fold}_k$ nằm trong đồ thị message passing thì cạnh cần đoán lại lọt qua đường GNN.
> 3. **Khi đánh giá (`valid` / `test`):** Nạp bảng `fp_graphtext_rich_pubmedbert_768_full.npy` và dùng toàn bộ tập `train` làm đồ thị truyền tin.
> 4. **Hạn chế đã biết (Known Limitation):** Vì mỗi bảng `fold{k}` chỉ được dựng từ $G_k$ ($\approx 2/3$ cạnh train), con số `has {d} connections`, `({n_r} connections)` và nhãn `role` khi train sẽ thấp hơn khoảng $1/3$ so với bảng `full` lúc eval. Cần ghi nhận rõ sự dịch chuyển phân phối bậc này khi phân tích kết quả.

---

## VI. ĐẶC TRƯNG SỐ ĐỒ THỊ (`fp_graphfeat_rich`)

Song song với embedding văn bản, hệ thống xuất bảng đặc trưng số đã chuẩn hóa z-score (kích thước $N \times D_{\text{feat}}$), tính riêng trên từng tập cạnh của 4 phiên bản (`full`, `fold0`, `fold1`, `fold2`):
- **Hetionet:** 32 cột.
- **Kegg50k:** 28 cột.
- **SuppKG v1:** 38 cột.
- **Cờ `no_train_edges`:** Ở mỗi phiên bản (`full` hay `fold{k}`), cờ này phải được tính từ chính tập cạnh của phiên bản đó (đã sửa lỗi rò rỉ từ ngày 08/11/2026, bắt buộc giữ nguyên).

---

## VII. CẤU TRÚC FILE ĐẦU RA & QUY TẮC KIỂM TOÁN CHẤT LƯỢNG

### 1. Danh sách file đầu ra tại `FuseLinker2026/fuselinker/<dataset>/`
```text
fuselinker/<dataset>/
├── fp_names_rich.json                                       # Mỗi node: name, profile (Bên 1), type, source, no_name, fields
├── fp_name_rich_pubmedbert_768.npy                         # BÊN 1: Text Embedding (N × 768)
├── fp_graphtext_rich_pubmedbert_768_full.npy               # BÊN 2: Graph Embedding bản Full (N × 768)
├── fp_graphtext_rich_pubmedbert_768_fold0.npy              # BÊN 2: Graph Embedding fold 0 (N × 768)
├── fp_graphtext_rich_pubmedbert_768_fold1.npy              # BÊN 2: Graph Embedding fold 1 (N × 768)
├── fp_graphtext_rich_pubmedbert_768_fold2.npy              # BÊN 2: Graph Embedding fold 2 (N × 768)
├── fp_graphfeat_rich_{full,fold0,fold1,fold2}.npy          # Đặc trưng số đồ thị
├── fp_texts_rich_{full,fold0,fold1,fold2}.jsonl            # Đoạn text + trọng số + danh sách ID hàng xóm
├── fp_folds.tsv                                            # Bảng phân chia 3 fold của tập train
├── fp_manifest_rich.json                                   # Checksum MD5 đầu vào/ra, model revision, max_len=256, n_truncated
└── fp_checks_rich.json                                     # Kết quả kiểm tra thực tế (tuyệt đối không gán cứng)
```

### 2. Quy tắc kiểm toán rò rỉ theo Bộ ba & ID thực thể
> [!CAUTION]
> **Không kiểm tra rò rỉ bằng cách so khớp cặp node $(u, v)$ hoặc so khớp chuỗi tên:**
> 1. **Trùng cặp node khác quan hệ / khác chiều:** Ở Hetionet, có **1.06% bộ ba của `valid`** (594) và **1.09% bộ ba của `test`** (614) mà cặp node đó cũng nối với nhau trong `train` bằng chiều ngược lại hoặc bằng một quan hệ khác. Ví dụ (không liệt kê đủ, đếm theo bộ ba valid+test): `Gr>G` chiều ngược lại (khoảng 530), `Gr>G` $\leftrightarrow$ `GiG` giữa hai gen (khoảng 520), `GcG` với `GiG`/`Gr>G` (khoảng 60), `DaG` $\leftrightarrow$ `DuG`/`DdG` giữa bệnh và gen (khoảng 90), và các quan hệ thuốc–gen `CbG`/`CuG`/`CdG` (khoảng 17). Việc node $v$ xuất hiện ở đoạn quan hệ `GiG` của node $u$ trong `train` khi cặp $(u, v)$ có cạnh `Gr>G` trong `test` là hoàn toàn hợp lệ.
> 2. **Trùng tên giữa các node khác nhau:** Kegg50k có **202 node trùng tên** (ví dụ `"Tuberculosis"` vừa là Disease `H00342` vừa là Pathway `hsa05152`; hoặc 3 cặp thuốc trùng tên `Teriparatide acetate`, `Angiotensin II`, `Gatifloxacin`). So khớp chuỗi tên sẽ gây báo động giả hoặc bỏ lọt.
>
> **Quy chuẩn cài đặt trong `verbalize_rich.py` và `checks_rich.py`:**
> - Khi xuất `fp_texts_rich_{full,fold0,fold1,fold2}.jsonl`, mỗi đoạn quan hệ phải lưu rõ cấu trúc: `{"rel": r, "dir": direction, "weight": n_r, "neighbor_ids": [...], "text": "..."}`.
> - **Kiểm tra trên bản `full`:** Với mọi bộ ba $(h, r, t)$ trong `valid` và `test`, kiểm tra $t$ không nằm trong `neighbor_ids` của đoạn `(r, "out")` (hoặc `"sym"`) của $h$, và $h$ không nằm trong `neighbor_ids` của đoạn `(r, "in")` (hoặc `"sym"`) của $t$. Số vi phạm phải bằng **0**.
> - **Kiểm tra trên bản `fold{k}`:** Thực hiện cùng phép kiểm tra trên với mọi bộ ba $(h, r, t) \in \text{fold}_k$. Số vi phạm phải bằng **0**.

### 3. Các kiểm tra bắt buộc khác trong `checks_rich.py`
1. **Hình dạng & Chuẩn hóa:** Ma trận đạt kích thước $(N, 768)$, khớp thứ tự `node_order(dataset)` và `entity2index.pkl`; không có `NaN`/`Inf`; chuẩn $L_2 = 1.0 \pm 10^{-5}$.
2. **Đếm số vector trùng nhau:** Báo cáo số hàng có vector trùng khít ($\cos \ge 1 - 10^{-6}$) ở cả Bên 1 và Bên 2 (trên bản build cũ 13/11, Kegg50k vẫn còn 3 cặp vector trùng do 3 cặp thuốc KEGG trùng tên và cùng kết nối; cần đo và báo cáo con số thực tế sau khi build lại).
3. **Đo độ độc lập hai góc nhìn & AUC:** Báo cáo cosine Bên 1 $\leftrightarrow$ Bên 2 sau khi trừ vector trung bình (mean-centering) và điểm AUC dự đoán cạnh trên mẫu âm cùng loại + cùng nhóm bậc.

---

## VIII. SƠ ĐỒ TỔNG HỢP PIPELINE TẠO EMBEDDING

```mermaid
flowchart TD
    subgraph S1["1. DỮ LIỆU NGUỒN (fuselinker_plus/raw/)"]
        raw_ncbi["NCBI Gene / HGNC / UniProt"]
        raw_kegg["KEGG REST / Flat / BRITE"]
        raw_do["Hetionet nodes.tsv / Disease Ontology"]
        raw_supp["cui2name / supp_kg.json / NCI Thesaurus"]
        train_edges["Tập cạnh Train (Graph Triples)"]
    end

    subgraph S2["2. BÊN 1: TEXT EMBEDDING (INTRINSIC VIEW)"]
        p1["Trích xuất các trường nhóm DÙNG\n(Bỏ Category cố định, bỏ SRDEF def, bỏ cơ chế/đích)"]
        p2["Ghép Profile Template theo thứ tự ưu tiên\n(Gene, Drug, Compound, Disease, Pathway, Network, SuppKG)"]
        p3["PubMedBERT Encode (max_len=256, cache mới)\n(Masked Mean-Pool + Chuẩn hóa L2)"]
        out_txt["fp_name_rich_pubmedbert_768.npy\n(N x 768 — 1 bản duy nhất)"]
        p1 --> p2 --> p3 --> out_txt
    end

    subgraph S3["3. BÊN 2: GRAPH EMBEDDING (EXTRINSIC VIEW)"]
        g1["Chia 3 Folds theo cặp node (fp_folds.tsv)\nTạo đồ thị G_k = train \\ fold_k"]
        g2["Verbalize: Đoạn mở đầu Anchor (name + type + bậc)\n+ Các đoạn quan hệ xếp hạng Lai (2 Hub + 3 Đặc thù)\n(Không lặp tiền tố {type}., phân tách bằng '; ')"]
        g3["Lưu fp_texts_rich_{full,fold0..2}.jsonl\n(Kèm danh sách neighbor_ids)"]
        g4["Encode từng đoạn (max_len=256)\n+ Gộp đoạn trọng số w = log(1 + n_r) + L2"]
        out_graph["fp_graphtext_rich_pubmedbert_768_{full,fold0,fold1,fold2}.npy\n(4 bảng N x 768)"]
        g1 --> g2 --> g3 --> g4 --> out_graph
    end

    subgraph S4["4. KIỂM ĐỊNH TỰ ĐỘNG (checks_rich.py)"]
        chk1["Assert hình dạng, thứ tự node, NaN/Inf, L2 = 1.0"]
        chk2["Kiểm toán rò rỉ theo bộ ba (h, r, dir, t) trên neighbor_ids = 0"]
        chk3["Báo cáo số vector trùng, Cosine (đã trừ mean) & AUC"]
        out_txt --> chk1
        out_graph --> chk1
        g3 --> chk2
        chk1 --> chk2 --> chk3
    end

    raw_ncbi --> p1
    raw_kegg --> p1
    raw_do --> p1
    raw_supp --> p1
    train_edges --> g1
```

*(Ghi chú: Phần kiến trúc huấn luyện mô hình dự đoán cạnh ở giai đoạn sau — như cách kết hợp hai view, các nhánh GNN/PPR, các hàm loss phụ và cách chuẩn hóa đầu vào — đang được thiết kế/thử nghiệm riêng và không cố định trong tài liệu đặc tả embedding này).*
