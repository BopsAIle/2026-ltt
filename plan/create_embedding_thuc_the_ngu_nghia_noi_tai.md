# Hướng dẫn Kỹ thuật: Tạo Embedding Bên 1 (Thực thể & Ngữ nghĩa Nội tại)

Tài liệu này hướng dẫn chi tiết cách xây dựng bộ embedding **Bên 1 (Intrinsic / Entity Profile View)** cho các đồ thị tri thức y sinh (`hetionet_aligned`, `kegg50k`, `suppkg_v1`). Tài liệu được thiết kế rõ ràng, chuẩn hóa từng trường dữ liệu để có thể lập trình thực thi trực tiếp.

---

## 1. Mục đích & Nguyên tắc cốt lõi

1. **Câu hỏi trả lời:** *"Bản thân node này là thực thể gì về mặt y sinh?"* (Tên chuẩn, tên đồng nghĩa, phân loại thực thể, đặc tính sinh học).
2. **Độc lập tuyệt đối với cấu trúc đồ thị:** **Không** sử dụng bất kỳ cạnh hay hàng xóm nào từ đồ thị tri thức. Nhờ đó, vector Bên 1 không bao giờ bị rò rỉ cạnh `valid`/`test`, và hoạt động hiệu quả cho cả các node cô lập (nhóm inductive `c2`, `c3`).
3. **Độ phủ 100.00%:** Ma trận đầu ra bắt buộc phải có kích thước đúng $N \times 768$ (ứng với toàn bộ $N$ node gộp cả `train + valid + test`, đúng thứ tự của `Data`), không có node nào bị thiếu hay mang giá trị `NaN`.
4. **Chuẩn hóa đầu ra:** Vector sau khi qua mô hình ngôn ngữ (mặc định PubMedBERT) được lấy trung bình có mặt nạ (masked mean-pool) và chuẩn hóa $L_2$ về độ dài $1.0$.

---

## 2. Nguồn dữ liệu & Các trường (Fields) cần trích xuất

Toàn bộ dữ liệu nguồn đều nằm sẵn trong thư mục `fuselinker_plus/raw/`.

### 2.1. Hetionet (`19,930` nodes)
- **Nguồn chính:**
  - `fuselinker_plus/raw/hetionet/hetionet-v1.0-nodes.tsv`: Gồm các cột `id`, `name`, `kind`. Phủ 100% toàn bộ 19,930 node.
  - `fuselinker_plus/raw/ncbi/Homo_sapiens.gene_info.gz`: Tra cứu chi tiết cho 18,270 gen.
- **Các trường cần trích xuất cho Gen:**
  - `Symbol` (cột 2): Ký hiệu chuẩn (ví dụ `TP53`, `A1BG`).
  - `description` (cột 8): Tên mô tả đầy đủ (ví dụ `tumor protein p53`).
  - `Synonyms` (cột 4): Danh sách tên đồng nghĩa viết tắt (lấy tối đa 3–5 tên đầu).
  - `type_of_gene` (cột 9): Kiểu gen (`protein-coding`, `ncRNA`, `pseudo`,...).
  - `map_location` (cột 7): Tọa độ dải băng nhiễm sắc thể (ví dụ `17p13.1`).
  - `Other_designations` (cột 13): Tên protein biến thể (lấy 1–2 tên đầu).
- **Với Compound (1,524) và Disease (136):**
  - Lấy `name` từ `hetionet-v1.0-nodes.tsv` và gán nhãn loại `Compound` / `Disease`.

---

### 2.2. Kegg50k (`16,201` nodes)
- **Nguồn chính:**
  - `fuselinker_plus/raw/kegg/drug.tsv`: 4,670 thuốc. Cột 0 là ID, cột 1 là danh sách tên và tên biệt dược cách nhau bởi `;`.
  - `fuselinker_plus/raw/kegg/disease.tsv`: 1,873 bệnh. Cột 0 là ID, cột 1 là danh sách tên đồng nghĩa cách nhau bởi `;`.
  - `fuselinker_plus/raw/kegg/pathway_hsa.tsv` & `pathway_map.tsv`: 329 chu trình/pathway.
  - `fuselinker_plus/raw/kegg/network.tsv`: 448 mạng truyền tín hiệu.
  - `fuselinker_plus/raw/ncbi/Homo_sapiens.gene_info.gz`: 8,881 gen.
- **Xử lý đặc biệt cho 47 node thiếu tên (chốt phương án tạo file mapping):**
  Tạo file `fuselinker_plus/raw/kegg/missing_47_nodes.json` chứa ánh xạ cứng cho 47 node bị KEGG gỡ bỏ:
  - **3 Pathway:**
    - `hsa00072` $\to$ `{"name": "Synthesis and degradation of ketone bodies", "type": "KEGG pathway"}`
    - `hsa00471` $\to$ `{"name": "D-Glutamine and D-glutamate metabolism", "type": "KEGG pathway"}`
    - `hsa00472` $\to$ `{"name": "D-Arginine and D-ornithine metabolism", "type": "KEGG pathway"}`
  - **4 Bệnh:**
    - `H00567` $\to$ `{"name": "Autosomal dominant nocturnal frontal lobe epilepsy", "type": "Disease"}`
    - `H01627` $\to$ `{"name": "Joubert syndrome 20", "type": "Disease"}`
    - `H01728` $\to$ `{"name": "Senior-Loken syndrome 7", "type": "Disease"}`
    - `H06132` $\to$ `{"name": "Familial hypercholesterolemia variant", "type": "Disease"}`
  - **10 Gen Entrez cũ / gen chuột:**
    - `HSA:11644` $\to$ `{"name": "ALPL (alkaline phosphatase, biomineralization associated)", "type": "Gene"}`
    - `HSA:12127` $\to$ `{"name": "BIRC2 (baculoviral IAP repeat containing 2)", "type": "Gene"}`
    - `HSA:12612` $\to$ `{"name": "CTNNB1 (catenin beta 1)", "type": "Gene"}`
    - `HSA:16368` $\to$ `{"name": "IRS1 (insulin receptor substrate 1)", "type": "Gene"}`
    - `HSA:16935` $\to$ `{"name": "LGR4 (leucine rich repeat containing G protein-coupled receptor 4)", "type": "Gene"}`
    - `HSA:20089` $\to$ `{"name": "RORA (RAR related orphan receptor A)", "type": "Gene"}`
    - `HSA:34066` $\to$ `{"name": "CG34066 gene", "type": "Gene"}`
    - `HSA:39024` $\to$ `{"name": "CG39024 gene", "type": "Gene"}`
    - `HSA:44038` $\to$ `{"name": "CG44038 gene", "type": "Gene"}`
    - `HSA:65558273` $\to$ `{"name": "LOC65558273 uncharacterized gene", "type": "Gene"}`
  - **30 Mạng KEGG (N00289 đến N10009):** Đưa chính mã ID vào tên để tạo vector phân biệt:
    - `N00289` $\to$ `{"name": "N00289 signaling network variant", "type": "KEGG network"}`

---

### 2.3. SuppKG (`suppkg_v1` — `38,915` nodes)
- **Nguồn chính:**
  - `fuselinker_plus/raw/suppkg_v1/supp_kg.json`: Mảng `nodes` phủ 100% 38,915 node.
  - `fuselinker_plus/raw/adint/cui2name.json`: Tên ưu tiên cho 37,950 node (97.5%).
  - `fuselinker_plus/raw/umls_semtypes/SemGroups.txt`: Nhóm ngữ nghĩa lớn UMLS.
  - `fuselinker_plus/raw/umls_semtypes/2023AA/SRDEF`: Bảng định nghĩa kiểu thực thể của UMLS Semantic Network.
- **Các trường cần trích xuất:**
  - `name`: Ưu tiên tra từ `cui2name.json`, nếu thiếu thì lấy `terms[0]` của `supp_kg.json`.
  - `synonyms`: Lấy các phần tử còn lại trong mảng `terms` (tối đa 2–3 từ).
  - `category`: Nhóm thực thể lớn từ `SemGroups.txt` (ví dụ `Chemicals & Drugs`, `Disorders`, `Physiology`).
  - `type_desc`: Tên ngữ nghĩa mở rộng từ `SRDEF` cho mã `semtypes` (ví dụ `bacs` $\to$ `Biologically Active Substance`).

---

## 3. Các mẫu câu Prompt Template đưa vào Encoder

Sau khi gom các trường, chuỗi văn bản hoàn chỉnh đưa vào PubMedBERT được định dạng theo các template sau:

### Template 1: Dành cho Gen (Gene Profile)
```text
Gene: {Symbol} ({description}). Type: {type_of_gene} gene (location: {map_location}). Synonyms: {Synonyms}. Alternative names: {Other_designations}.
```
*Ví dụ:*
> `Gene: TP53 (tumor protein p53). Type: protein-coding gene (location: 17p13.1). Synonyms: P53, LFS1, TRP53. Alternative names: cellular tumor antigen p53.`

### Template 2: Dành cho Thuốc / Hợp chất (Drug / Compound Profile)
```text
Drug: {Name}. Type: Drug. Synonyms: {Synonyms}.
```
*Ví dụ:*
> `Drug: Nadide. Type: Drug. Synonyms: Nicotinamide adenine dinucleotide.`

### Template 3: Dành cho Bệnh (Disease Profile)
```text
Disease: {Name}. Type: Disease. Synonyms: {Synonyms}.
```
*Ví dụ:*
> `Disease: B-cell acute lymphoblastic leukemia. Type: Disease. Synonyms: B-cell acute lymphocytic leukemia.`

### Template 4: Dành cho Pathway / Network
```text
Pathway: {Name}. Type: KEGG pathway.
Network: {Name}. Type: KEGG network.
```
*Ví dụ:*
> `Pathway: cAMP signaling pathway. Type: KEGG pathway.`
> `Network: N00289 signaling network variant. Type: KEGG network.`

### Template 5: Dành cho Thực thể Y sinh SuppKG
```text
Entity: {Name}. Category: {SemGroup}. Types: {Detailed_Types}. Synonyms: {Synonyms}.
```
*Ví dụ:*
> `Entity: Aflatoxin. Category: Chemicals & Drugs. Types: Biologically Active Substance; Hazardous or Poisonous Substance. Synonyms: aflatoxins, AFB1.`

### Template 6: Fallback (Khi node thiếu các trường mở rộng)
```text
Entity: {Name}. Type: {Type}.
```

---

## 4. Quy trình Thực thi Mã nguồn (Implementation Workflow)

Để tạo ra bộ file `fp_name_rich_*.npy`, quy trình triển khai gồm 3 bước:

```text
[1. Tạo file ánh xạ missing_47_nodes.json]
                        │
                        ▼
[2. Viết module build_rich_names(dataset)] 
    ──> Xuất ra file fp_names_rich.json
                        │
                        ▼
[3. Chạy Encode bằng PubMedBERT (Batch=512, Max_len=128)]
    ──> Tokenize ──> Last Hidden State ──> Masked Mean Pool ──> L2 Normalize
                        │
                        ▼
[4. Lưu file numpy: fp_name_rich_pubmedbert_768.npy]
    ──> Chạy assert checks.py kiểm tra kích thước (N, 768) và tính hữu hạn
```

### Các kiểm tra bắt buộc (Verification Asserts)
1. `len(embedding) == len(node_order)` (Hetionet: 19,930; Kegg50k: 16,201; SuppKG: 38,915).
2. `np.isnan(embedding).sum() == 0` và `np.isinf(embedding).sum() == 0`.
3. Chuẩn hóa $L_2$: `np.allclose(np.linalg.norm(embedding, axis=1), 1.0, atol=1e-5)`.
4. Số hàng bị trùng lặp trong file embedding tên mới phải giảm về gần bằng 0 (khắc phục hoàn toàn tình trạng trùng lặp ở 47 node Kegg50k).
