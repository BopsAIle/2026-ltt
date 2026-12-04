# Nguồn dữ liệu bổ sung cho hồ sơ node và cách xử lý text dài

*Cập nhật 2026-11-15. Bản trước (2026-11-11) chỉ liệt kê các file đã có trong `raw/`; bản này thêm các nguồn mới, kết quả đánh giá từng trường, và quy tắc xử lý độ dài text khi đưa vào encoder.*

Tài liệu này trả lời 3 câu hỏi cho việc dựng **hồ sơ node** (đoạn văn mô tả mỗi node, đưa qua PubMedBERT / BERT / Flan-T5 để ra text embedding, tức "Bên 1"):

1. Lấy thông tin từ nguồn nào, file nằm ở đâu, có đáng tin không.
2. Trong mỗi nguồn, trường nào được đưa vào hồ sơ và trường nào bị bỏ.
3. Khi hồ sơ dài thì xử lý thế nào.

Phạm vi: `kegg50k`, `hetionet_aligned`, `suppkg_v1`. ADInt làm ở đợt sau.

Tài liệu liên quan:
- `plan/ho_so_node_nguon_va_ro_ri.md`: số đo rò rỉ của từng trường và bảng giải thích thuật ngữ (mục 0 của file đó).
- `plan/l-n-k-ho-ch-t-o-joyful-dijkstra.md`: kế hoạch tổng (bước R1 dựng hồ sơ).

**Trạng thái:** bộ trường ở mục 1 là đề xuất rút ra từ phép đánh giá ngày 2026-11-15 (mục 8). Code `fuselinker_plus/embeddings/names_rich.py` và các file `fp_name_rich_*.npy` hiện tại **chưa** được dựng lại theo bộ này.

---

## 1. Tóm tắt: hồ sơ của từng loại node gồm những gì

| Dataset · loại node (số node) | Mẫu hồ sơ | Nguồn |
|---|---|---|
| Kegg50k, Hetionet · Gen (8.881 / 18.270) | `Gene: PLCE1 (phospholipase C epsilon 1). Synonyms: NPHS3, PLCE, PPLC. Also known as: <tên khác của protein>. Gene family: <họ gen>. Protein family: <họ protein>.` | NCBI Gene, HGNC, UniProt |
| Kegg50k · Thuốc (4.670) | `Drug: Olprinone hydrochloride hydrate. Other names: <tên hoạt chất khác>.` | KEGG `drug.tsv` |
| Kegg50k · Bệnh (1.873) | `Disease: B-cell acute lymphoblastic leukemia. Synonyms: … Broader disease: Non-Hodgkin lymphoma. Subtypes: … ICD-11 entity: Precursor B-lymphoblastic neoplasms.` | KEGG `disease.tsv`, KEGG flat file, KEGG BRITE br08403 |
| Kegg50k · Pathway (329) | `KEGG pathway: Olfactory transduction.` | KEGG `pathway_hsa.tsv` |
| Kegg50k · Network (448) | `KEGG network: EGF-EGFR-RAS-ERK signaling pathway.` | KEGG `network.tsv` |
| Hetionet · Thuốc (1.524) | `Compound: Isotretinoin.` | Hetionet `nodes.tsv` |
| Hetionet · Bệnh (136) | `Disease: hypertension. Synonyms: … Definition: An artery disease characterized by chronic elevated blood pressure in the arteries.` | Hetionet `nodes.tsv`, Disease Ontology |
| SuppKG v1 (38.915) | `Entity: <tên>. Also called: <đồng nghĩa NCIt>.` | `cui2name.json`, `supp_kg.json`, NCI Thesaurus |

Giới hạn số mục trong mỗi trường:

| Trường | Số mục tối đa | Độ phủ (Kegg50k / Hetionet hoặc dataset tương ứng) |
|---|---|---|
| Gen · `Synonyms` | 6 | 94% / 89% |
| Gen · `Also known as` | 2 | 98% / 97% |
| Gen · `Gene family` | 3 | 92% / 84% |
| Gen · `Protein family` | 1 | 80% / 73% |
| Thuốc Kegg50k · `Other names` | 3 | 18% |
| Bệnh Kegg50k · `Synonyms` | 4 | 27% |
| Bệnh Kegg50k · `Broader disease` | 3 | 33% |
| Bệnh Kegg50k · `Subtypes` | 4 | 21% |
| Bệnh Kegg50k · `ICD-11 entity` | 1 | 48% |
| Bệnh Hetionet · `Synonyms` | 5 | 86% |
| Bệnh Hetionet · `Definition` | 1 | 94% |
| SuppKG · `Also called` | 5 | 23% |

Node không có trường nào thì hồ sơ chỉ gồm câu tên.

Nguyên tắc chọn trường (lý do và số đo ở mục 8):
- **Giữ** trường mang thông tin riêng của từng node: tên khác, họ, định nghĩa.
- **Bỏ** câu giống nhau cho cả một loại node (ví dụ "Category: Pharmacological substance").
- **Bỏ** trường phân loại thô (semantic type, ATC cấp 1, loại pathway). Thông tin loại node vẫn được giữ làm **nhãn loại** (trường `type` trong `fp_names_rich.json`), chỉ là không viết vào đoạn văn.
- **Không dùng** trường nào thuộc nhóm CẤM hoặc TRÁNH trong `ho_so_node_nguon_va_ro_ri.md`.

---

## 2. Gen (Kegg50k và Hetionet)

### 2.1 NCBI Gene

* **`Homo_sapiens.gene_info.gz`** (5,2 MB, bản 2026-11-06)
  * Đường dẫn: `fuselinker_plus/raw/ncbi/Homo_sapiens.gene_info.gz`
  * Link: [https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz](https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz)
  * MD5: `af9b67425d8f1ad60e1c58173e9fd3af`
* **`gene_history.gz`** (163,9 MB): tra các mã gen đã bị huỷ hoặc đổi mã.
  * Đường dẫn: `fuselinker_plus/raw/ncbi/gene_history.gz`
  * Link: [https://ftp.ncbi.nlm.nih.gov/gene/DATA/gene_history.gz](https://ftp.ncbi.nlm.nih.gov/gene/DATA/gene_history.gz)
  * MD5: `f58ff3b825ce8cd532ca319fed869633`

File `gene_info` có 16 cột. Cách dùng từng cột:

| # | Cột | Nội dung | Dùng trong hồ sơ? |
|---|---|---|---|
| 1 | `#tax_id` | mã loài (`9606` = người) | không (chỉ để lọc) |
| 2 | `GeneID` | mã Entrez, ví dụ `51196` | không (là khoá nối) |
| 3 | `Symbol` | ký hiệu gen, ví dụ `PLCE1` | **có** (câu tên) |
| 4 | `LocusTag` | nhãn locus | không |
| 5 | `Synonyms` | ký hiệu đồng nghĩa, cách nhau bằng `\|` | **có** (`Synonyms`, tối đa 6) |
| 6 | `dbXrefs` | mã tham chiếu sang HGNC, Ensembl, MIM | không |
| 7 | `chromosome` | số nhiễm sắc thể | không |
| 8 | `map_location` | vị trí trên nhiễm sắc thể, ví dụ `10q23.33` | **không**: phân biệt được node nhưng không liên quan chức năng |
| 9 | `description` | tên đầy đủ, ví dụ `phospholipase C epsilon 1` | **có** (câu tên) |
| 10 | `type_of_gene` | loại gen | **không**: 97–99% gen là `protein-coding` |
| 11–13 | ký hiệu, tên, trạng thái theo HGNC | — | không (trùng cột 3 và 9) |
| 14 | `Other_designations` | các tên khác của protein | **có** (`Also known as`, tối đa 2, bỏ tên trùng `description`) |
| 15 | `Modification_date` | ngày cập nhật | không |
| 16 | `Feature_type` | — | không |

Lưu ý: 37 gen Kegg50k (0,4%) và 47 gen Hetionet (0,3%) không còn trong bản NCBI hiện tại vì mã đã bị rút. Các gen này chỉ có câu tên lấy từ dataset.

### 2.2 HGNC (mới)

* **`hgnc_complete_set.txt`** (17 MB, bản 2026-11-09, giấy phép CC0)
  * Đường dẫn: `fuselinker_plus/raw/hgnc/hgnc_complete_set.txt`
  * Link: [https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt](https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt)
  * MD5: `7c69fba9cf96520ccbeead1ada4ca1bd`
  * Nối với dataset qua cột `entrez_id`.

| Cột | Nội dung | Dùng? |
|---|---|---|
| `gene_group` | họ gen, ví dụ "Olfactory receptors, family 1" | **có** (`Gene family`, tối đa 3) |
| `locus_type` | loại gen theo HGNC | không: 97–99% gen cùng một giá trị |
| `uniprot_ids` | mã UniProt của protein | không (chỉ để đối chiếu) |

Cần theo dõi: họ gen có tương quan với pathway (họ "Olfactory receptors" gần trùng pathway "Olfactory transduction"). Đây là thuộc tính của gen chứ không phải danh sách cạnh, nhưng phần lợi của trường này có thể một phần là rò rỉ theo nghĩa. Bước R5 đo riêng.

### 2.3 UniProt (mới)

* **`uniprot_human_reviewed.tsv`** (6,7 MB, tải 2026-11-15, giấy phép CC BY 4.0)
  * Đường dẫn: `fuselinker_plus/raw/uniprot/uniprot_human_reviewed.tsv`
  * Link (một lần gọi, trả về toàn bộ 20.429 protein người đã được duyệt): `https://rest.uniprot.org/uniprotkb/stream?query=(organism_id:9606) AND (reviewed:true)&fields=accession,gene_primary,xref_geneid,protein_families,cc_subcellular_location,ft_domain&format=tsv`
  * MD5: `27f760e245b8a306e64b004745b3388e`
  * Nối với dataset qua cột `GeneID` (mã Entrez).

| Cột | Nội dung | Dùng? |
|---|---|---|
| `Protein families` | họ protein, ví dụ "Cytochrome P450 family" | **có** (`Protein family`) |
| `Subcellular location [CC]` | nơi protein hoạt động trong tế bào | không: kết quả trung tính |
| `Domain [FT]` | các miền của protein | không: chỉ phủ 41–44%, trùng thông tin với họ protein |

Các trường UniProt `FUNCTION` và `keywords` thuộc nhóm TRÁNH (nhắc tên protein khác và bệnh) nên không tải.

---

## 3. Thuốc, bệnh, pathway, network (Kegg50k): KEGG

KEGG chỉ cho phép dùng học thuật. **Không đăng lại file thô** kèm bài báo hay code; chỉ công bố script tải và danh sách mã.

### 3.1 Danh sách tên (đã có từ trước)

| Thực thể | File | Endpoint | MD5 |
|---|---|---|---|
| Thuốc | `fuselinker_plus/raw/kegg/drug.tsv` | [https://rest.kegg.jp/list/drug](https://rest.kegg.jp/list/drug) | `f815367c80fc5cd5eb85d27465f9724f` |
| Bệnh | `fuselinker_plus/raw/kegg/disease.tsv` | [https://rest.kegg.jp/list/disease](https://rest.kegg.jp/list/disease) | `5c2a8f09a05aac2b24e12418f773ff15` |
| Gen người | `fuselinker_plus/raw/kegg/hsa.tsv` | [https://rest.kegg.jp/list/hsa](https://rest.kegg.jp/list/hsa) | `35732b9c225951a987b9eda7a1036b29` |
| Network | `fuselinker_plus/raw/kegg/network.tsv` | [https://rest.kegg.jp/list/network](https://rest.kegg.jp/list/network) | `d044597fb27254b5a41c6f8395a3296a` |
| Pathway người | `fuselinker_plus/raw/kegg/pathway_hsa.tsv` | [https://rest.kegg.jp/list/pathway/hsa](https://rest.kegg.jp/list/pathway/hsa) | `0219298c76e3092cef40342c3f9c508a` |
| Pathway tham chiếu | `fuselinker_plus/raw/kegg/pathway_map.tsv` | [https://rest.kegg.jp/list/pathway](https://rest.kegg.jp/list/pathway) | `cc7812c087e434aa17d221111755e569` |

Tài liệu API: [https://www.kegg.jp/kegg/rest/keggapi.html](https://www.kegg.jp/kegg/rest/keggapi.html)

Quy tắc làm sạch tên:
* **Thuốc:** mỗi dòng có nhiều tên cách nhau bằng `;`. Tên đầu tiên là tên chính. Bỏ thẻ trong ngoặc ở cuối: `(JAN)`, `(USP)`, `(JAN/USAN/INN)`, `(TN)`…; lặp lại tới khi hết thẻ (ví dụ `Iomazenil (123I) (JAN/INN)`).
* **Thuốc, tên phụ:** tên có thẻ `(TN)` là biệt dược, **không dùng**. Các tên còn lại là tên hoạt chất khác, **dùng** trong `Other names` (tối đa 3).
* **Bệnh:** tên đầu tiên là tên chính; các tên sau dấu `;` là đồng nghĩa (`Synonyms`, tối đa 4).
* **Pathway:** bỏ đuôi ` - Homo sapiens (human)`.

### 3.2 Mục chi tiết của bệnh, pathway, network (mới)

Tải bằng `https://rest.kegg.jp/get/<mã>` (10 mã mỗi lần gọi), ngày 2026-11-15. Mỗi file gộp mọi mục của một loại, các mục cách nhau bằng dòng `///`.

| File | Số mục có trên KEGG / số node | MD5 |
|---|---|---|
| `fuselinker_plus/raw/kegg/flat/disease.txt` | 1.869 / 1.873 | `fd4134658d9291a907d18c7d8dbaa7d4` |
| `fuselinker_plus/raw/kegg/flat/pathway.txt` | 324 / 329 | `0f70eef563f62e9ccf6441b7b9901a71` |
| `fuselinker_plus/raw/kegg/flat/network.txt` | 418 / 448 | `c70f3b6ff8c1e76ee0efe40d7ad510bb` |

Một số node không còn mục trên KEGG (4 bệnh, 5 pathway, 30 network) vì KEGG đã gỡ. Các node này chỉ có câu tên.

Các trường của mục bệnh:

| Trường | Nội dung | Dùng? |
|---|---|---|
| `SUPERGRP` | bệnh cha (nhóm rộng hơn) | **có** (`Broader disease`, tối đa 3, bỏ mã `[DS:…]`) |
| `SUBGROUP` | bệnh con | **có** (`Subtypes`, tối đa 4) |
| `CATEGORY` | loại bệnh rất thô (41 giá trị) | không: kết quả trung tính |
| `DESCRIPTION` | đoạn văn mô tả, kể tên gen | không: nhóm TRÁNH |
| `GENE`, `DRUG`, `PATHWAY`, `NETWORK` | danh sách hàng xóm | không: nhóm CẤM (chính là cạnh) |

Mục pathway và network không đóng góp trường nào: `CLASS` của pathway và `TYPE` của network đều làm kết quả giảm; các trường còn lại thuộc nhóm CẤM. Hai file này được giữ để tái lập phép đánh giá.

### 3.3 Cây phân loại BRITE (mới)

| File | Nội dung | Link | MD5 | Dùng? |
|---|---|---|---|---|
| `fuselinker_plus/raw/kegg/brite/br08403.keg` | cây bệnh theo ICD-11 | [https://rest.kegg.jp/get/br:br08403](https://rest.kegg.jp/get/br:br08403) | `3660d962c601117ceba8a7ba1ea2a98b` | **có**: lấy mục ICD-11 ngay phía trên bệnh (`ICD-11 entity`), bỏ mã số ở đầu |
| `fuselinker_plus/raw/kegg/brite/br08303.keg` | cây thuốc theo ATC | [https://rest.kegg.jp/get/br:br08303](https://rest.kegg.jp/get/br:br08303) | `6156fa10225c00c87fa987a15ba228cb` | không: ATC cấp 1 trung tính, làm 12% thuốc gần trùng vector |

Chỉ dùng cây `br08403`. Các cây BRITE khác của bệnh (ví dụ `br08402`, phân loại theo pathway) liệt kê network nên thuộc nhóm CẤM. Đường đi ICD-11 đầy đủ (chương › nhóm › nhóm con) cũng không dùng: dài 22 token và làm 19% bệnh gần trùng vector.

---

## 4. Hetionet

### 4.1 Danh sách node (đã có từ trước)

* **`hetionet-v1.0-nodes.tsv`** (2,5 MB)
  * Đường dẫn: `fuselinker_plus/raw/hetionet/hetionet-v1.0-nodes.tsv`
  * Link: [https://raw.githubusercontent.com/hetio/hetionet/master/describe/nodes/hetionet-v1.0-nodes.tsv](https://raw.githubusercontent.com/hetio/hetionet/master/describe/nodes/hetionet-v1.0-nodes.tsv)
  * Zenodo: [https://zenodo.org/records/268568](https://zenodo.org/records/268568)
  * MD5: `d2789861ab5b977dcee3c23ac9c9f7ce`
  * 3 cột `id`, `name`, `kind`. Cho tên của thuốc và bệnh. Gen lấy tên từ NCBI (mục 2.1); 18.223 trong 18.270 gen có trong bản NCBI hiện tại.

File này là ảnh chụp năm 2015–2016. Có 7 trong 136 tên bệnh đã đổi trong Disease Ontology hiện tại (ví dụ "primary biliary cirrhosis" nay là "primary biliary cholangitis"). Hồ sơ giữ tên của Hetionet làm tên chính.

### 4.2 Disease Ontology (mới)

* **`doid.obo`** (7,3 MB, bản 2026-10-29, giấy phép CC0)
  * Đường dẫn: `fuselinker_plus/raw/disease_ontology/doid.obo`
  * Link: [https://raw.githubusercontent.com/DiseaseOntology/HumanDiseaseOntology/main/src/ontology/doid.obo](https://raw.githubusercontent.com/DiseaseOntology/HumanDiseaseOntology/main/src/ontology/doid.obo)
  * MD5: `77870a22ee0dd78e4d46035103fd3836`
  * Nối qua mã `DOID:…`; phủ 136/136 bệnh.

| Trường | Nội dung | Dùng? |
|---|---|---|
| `synonym` (loại `EXACT`) | tên đồng nghĩa | **có** (`Synonyms`, tối đa 5, bỏ tên trùng tên chính) |
| `def` | định nghĩa một câu | **có** (`Definition`; đổi dấu `_` thành dấu cách) |
| `is_a` | bệnh cha | không: không cải thiện kết quả |

Lưu ý: 96 trong 136 định nghĩa ghi nguồn trích là Wikipedia. Khi viết bài nên gọi là "định nghĩa của Disease Ontology". Với chỉ 136 node, phép đánh giá không đo được khác biệt giữa có và không có hai trường này.

---

## 5. SuppKG v1 (và ADInt ở đợt sau)

### 5.1 Tên node

* **`supp_kg.json`** (359 MB; file nén `supp_kg.json.tar.bz2`)
  * Đường dẫn: `fuselinker_plus/raw/suppkg_v1/supp_kg.json`
  * MD5: `fb782902a8ff43e26d02db35ffe60413`
  * Mỗi node có mã CUI, đúng 1 chuỗi tên (`terms`) và danh sách mã semantic type (`semtypes`).
  * Chuỗi `terms` do máy trích từ bài báo PubMed: toàn chữ thường, có chuỗi lỗi như `*^patient`. Chỉ dùng làm tên chính khi `cui2name.json` không có (965 node, 2,5%); không đưa vào trường đồng nghĩa.
* **`cui2name.json`** (5,6 MB)
  * Đường dẫn: `fuselinker_plus/raw/adint/cui2name.json`
  * MD5: `55fc8ce5216d2531271011bb2c3bd05e`
  * **Nguồn gốc (sửa so với bản trước):** file do nhóm tác giả ADInt phát hành trên Google Drive (repo `zhang-informatics/ADInt`), không phải bản UMLS chính thức. Cho tên chính của 97,5% node SuppKG.
  * **Chưa kiểm chứng được đây là "tên ưu tiên" của UMLS:** với các node có trong NCI Thesaurus, chỉ 49% tên trùng tên ưu tiên của NCIt; 13% số tên trong file viết hoa toàn bộ (ví dụ "DAMAGE LIVER"). Tên vẫn đúng thực thể (90% có trong danh sách tên của MedGen). Khi có giấy phép UMLS, thay bằng tên ưu tiên lấy từ `MRCONSO.RRF`.

### 5.2 UMLS Semantic Network: dùng làm nhãn loại, không viết vào text

* **`SemGroups.txt`** (5,5 KB): gom 127 semantic type về 15 nhóm.
  * Đường dẫn: `fuselinker_plus/raw/umls_semtypes/SemGroups.txt`
  * Link: [https://lhncbc.nlm.nih.gov/semanticnetwork/download/SemGroups.txt](https://lhncbc.nlm.nih.gov/semanticnetwork/download/SemGroups.txt)
  * MD5: `cbfa64ad20a6624ef9438861b8f1241d`
* **`SRDEF`** (41,6 KB, bản 2023AA): đổi mã 4 ký tự (`aapp`, `orch`, `phsu`, `dsyn`) thành tên semantic type đầy đủ, kèm định nghĩa của từng type.
  * Đường dẫn: `fuselinker_plus/raw/umls_semtypes/2023AA/SRDEF` (gói gốc `sn_current.tgz`)
  * Link: [https://download.nlm.nih.gov/umls/kss/semnet/sn_current.tgz](https://download.nlm.nih.gov/umls/kss/semnet/sn_current.tgz)
  * MD5: `93f701ae6b0cdf2be7bfc95ebe6a4e33`
* Hai mã riêng của iDISK: `dsp` = "Dietary Supplement Product", `sdsi` = "Dietary Supplement Ingredient".

**Thay đổi so với bản trước:** semantic group, semantic type và câu định nghĩa của semantic type **không còn được viết vào hồ sơ**.
- Câu định nghĩa trong `SRDEF` là của cả loại, mọi node cùng type có cùng câu này. Thêm nó làm 72% node có một node khác gần như trùng vector, và là trường hại nhất trong phép đánh giá.
- Semantic group và type cũng làm kết quả giảm.
- Cả hai vẫn được giữ làm nhãn loại node (trường `type`), dùng cho việc chọn đáp án sai cùng loại và cho đặc trưng loại nếu mô hình cần.

### 5.3 NCI Thesaurus (mới)

* **`Thesaurus.OWL.zip`** (46 MB nén, 755 MB giải nén, bản 26.10d ngày 2026-10-26, giấy phép CC BY 4.0)
  * Đường dẫn: `fuselinker_plus/raw/ncit/Thesaurus.OWL.zip`
  * Link: [https://evs.nci.nih.gov/ftp1/NCI_Thesaurus/Thesaurus.OWL.zip](https://evs.nci.nih.gov/ftp1/NCI_Thesaurus/Thesaurus.OWL.zip)
  * MD5: `024c240106dad56f7a3333e4a7a3915d`
  * Nối qua thuộc tính `P207` (mã CUI của UMLS). Node `DC…` của iDISK tra bằng cách bỏ chữ `D` ở đầu. Phủ 31,9% node SuppKG.

| Thuộc tính | Nội dung | Dùng? |
|---|---|---|
| `P90` | tên đồng nghĩa | **có** (`Also called`, tối đa 5) |
| lớp cha (`rdfs:subClassOf`) | khái niệm rộng hơn | không: trung tính; với hoá chất còn là cơ chế (nhóm TRÁNH) |
| `P97` | định nghĩa | không: làm kết quả giảm nhẹ; với hoá chất thuộc nhóm TRÁNH |
| `P302` | công dụng điều trị | không: nhóm CẤM |

Quy tắc lọc đồng nghĩa `P90`: bỏ tên trùng với tên chính hoặc với `terms` (so sánh không phân biệt hoa thường và dấu câu); bỏ tên dài hơn 40 ký tự (tên hoá học đầy đủ); bỏ tên chứa dãy 3 chữ số trở lên (mã số như "C.I. 75300").

---

## 6. Nguồn đã khảo sát nhưng không đưa vào hồ sơ

Các file này vẫn được lưu trong `raw/` để tái lập phép đánh giá.

| Nguồn | File | MD5 | Lý do không dùng |
|---|---|---|---|
| `dhimmel/drugbank` (thuốc Hetionet: `type`, `groups`, mã ATC) | `fuselinker_plus/raw/drugbank_dhimmel/drugbank.tsv` | `fe2db4d7cc55dccccde06a9dad7024ba` | `type`: cả 1.524 thuốc đều là "small molecule". `groups` và ATC làm kết quả giảm nhẹ. Dữ liệu là DrugBank 4.2 năm 2015 nên trạng thái thuốc đã cũ. |
| MedGen (SuppKG: định nghĩa, tên) | `fuselinker_plus/raw/medgen/MGDEF.RRF.gz`, `MGCONSO.RRF.gz` | `a902c6cfc80ffce4b9472f46f137ae7b`, `6ebdb1c3ce1fb6bf16c28b4cb2661ba1` | Định nghĩa không cải thiện kết quả. Phần lớn định nghĩa MedGen lấy lại từ NCI nên không phải nguồn độc lập. |
| Cây ATC của KEGG | `fuselinker_plus/raw/kegg/brite/br08303.keg` | (mục 3.3) | ATC cấp 1 trung tính; từ cấp 2 trở đi nêu công dụng (nhóm TRÁNH). |
| Mục chi tiết pathway, network | `fuselinker_plus/raw/kegg/flat/pathway.txt`, `network.txt` | (mục 3.2) | `CLASS`, `TYPE` làm kết quả giảm. |
| Mục chi tiết gen của KEGG (`MOTIF`, `ORTHOLOGY`) | chưa tải toàn bộ | — | Mới đo trên mẫu 100 gen; thông tin miền đã có từ UniProt. |
| UMLS `MRCONSO.RRF`, `MRDEF.RRF` | chưa có | — | Đang chờ giấy phép. Khi có: thay tên chính của SuppKG và ADInt, thêm đồng nghĩa. |
| iDISK | không tải được | — | Kho gốc ghi "no longer available" hoặc "embargoed". |
| DrugBank chính thức | không tải được | — | Cần tài khoản. |

---

## 7. Mức độ tin cậy của nguồn

| Nguồn | Đơn vị duy trì | Đánh giá | Bằng chứng đã kiểm tra |
|---|---|---|---|
| NCBI Gene | NIH/NLM | cao | ký hiệu gen trùng HGNC 99,6–99,9%, trùng KEGG 99,7% |
| HGNC | Uỷ ban danh pháp gen người | cao | mọi dòng ở trạng thái "Approved" |
| UniProt | EMBL-EBI / SIB / PIR | cao | chỉ lấy phần Swiss-Prot (đã được chuyên gia duyệt) |
| KEGG | Kanehisa Lab, Kyoto | cao | biên soạn thủ công; là nguồn gốc của Kegg50k |
| NCI Thesaurus | Viện Ung thư Quốc gia Mỹ | cao | 0,4% khái niệm khớp với SuppKG đã lỗi thời; ánh xạ CUI không nhập nhằng |
| UMLS Semantic Network | NLM | cao | bản 2023AA, phần này rất ít thay đổi |
| Disease Ontology | Đại học Maryland | khá | ontology có kiểm duyệt, nhưng 96/136 định nghĩa trích từ Wikipedia |
| Hetionet `nodes.tsv` | Himmelstein và cộng sự | khá | ảnh chụp 2015–2016; 7/136 tên bệnh đã đổi |
| `cui2name.json` | nhóm tác giả ADInt | trung bình | file không chính thức; tên đúng thực thể nhưng không chắc là tên chuẩn |
| `terms` của SuppKG | máy trích từ PubMed | thấp | chuỗi thô, chỉ dùng khi không có tên khác |

---

## 8. Vì sao chọn bộ trường này (phép đánh giá 2026-11-15)

### 8.1 Cách đánh giá

Mỗi trường được so với hồ sơ "chỉ có tên", trên toàn bộ node của loại đó, theo 3 tiêu chí:

1. **Lượng thông tin và chi phí:** bao nhiêu node có giá trị khác nhau, tốn bao nhiêu token.
2. **Độ tách biệt:** sau khi thêm trường, tỉ lệ node có một node cùng loại gần như trùng vector (cosine ≥ 0,95) tăng hay giảm.
3. **Tín hiệu dự đoán cạnh:** huấn luyện một mô hình nhỏ chỉ dùng vector text (không dùng mã node, không dùng đồ thị), học trên cạnh train, chấm AUC trên cạnh valid+test. Đáp án sai được chọn cùng loại và cùng nhóm bậc với đáp án đúng. Lặp 5 seed.

Encoder: PubMedBERT, `max_len` 512 để việc cắt không ảnh hưởng tới phép so sánh.

### 8.2 Kết quả trên cả dataset

AUC của mô hình nhỏ (cao hơn là tốt hơn):

| Dataset | Chỉ tên | Mọi trường nhóm DÙNG | Bộ rút gọn (mục 1) | File `fp_name_rich` hiện tại |
|---|---|---|---|---|
| Kegg50k | 0,936 | 0,938 | **0,942** | 0,920 |
| Hetionet | 0,766 | 0,774 | 0,770 | 0,771 |
| SuppKG v1 | 0,670 | 0,661 | **0,672** | 0,636 |

Sai số khoảng ±0,002 ở Kegg50k và SuppKG, ±0,008 ở Hetionet. Ở Hetionet các phương án chưa phân biệt được với nhau.

### 8.3 Kết quả từng trường

Cột "Thay đổi AUC" là chênh lệch so với "chỉ tên" khi thêm đúng một trường, tính trên các cạnh valid+test có chạm tới loại node đó.

| Loại node | Trường | Phủ | Token (trung vị) | Thay đổi AUC | Quyết định |
|---|---|---|---|---|---|
| Gen Kegg50k / Hetionet | đồng nghĩa | 94% / 89% | 16 / 14 | −0,002 / −0,007 (trong sai số) | giữ: giảm node gần trùng vector từ 10–12% xuống 2% |
| | tên khác của protein | 98% / 97% | 18 | +0,001 / **+0,012** | giữ |
| | họ gen (HGNC) | 92% / 84% | 10 | +0,003 / +0,006 | giữ |
| | họ protein (UniProt) | 80% / 73% | 10 / 9 | 0,000 / **+0,008** | giữ |
| | loại gen | 100% | 8 | +0,001 / +0,002 | bỏ: gần như không có thông tin |
| | `locus_type` | 99% / 100% | 10 | +0,001 / 0,000 | bỏ: như trên |
| | vị trí nhiễm sắc thể | 99% / 100% | 8 | −0,004 / +0,006 | bỏ |
| | vị trí trong tế bào | 91% / 87% | 7 | 0,000 / +0,002 | bỏ |
| | miền | 41% / 44% | 7 / 6 | −0,001 / +0,006 | bỏ |
| Thuốc Kegg50k | tên hoạt chất khác | 18% | 10 | +0,001 | giữ |
| | biệt dược | 57% | 7 | −0,006 | bỏ |
| | ATC cấp 1 | 67% | 9 | −0,001 | bỏ |
| Bệnh Kegg50k | đồng nghĩa | 27% | 10 | +0,001 | giữ |
| | bệnh cha | 33% | 10 | +0,005 | giữ |
| | bệnh con | 21% | 21 | +0,001 | giữ |
| | mục ICD-11 cuối | 48% | 11 | 0,000 | giữ |
| | `CATEGORY` | 100% | 6 | 0,000 | bỏ |
| | đường đi ICD-11 | 99% | 22 | −0,006 | bỏ |
| Pathway | `CLASS` | 97% | 9 | **−0,008** | bỏ |
| Network | `TYPE` | 93% | 5 | −0,002 | bỏ |
| Thuốc Hetionet | `type` | 100% | 5 | **−0,010** | bỏ |
| | `groups` | 100% | 4 | **−0,006** | bỏ |
| | ATC cấp 1 | 82% | 9 | −0,002 | bỏ |
| Bệnh Hetionet | đồng nghĩa | 86% | 20 | 0,000 | giữ |
| | định nghĩa | 94% | 21 | +0,002 | giữ |
| | bệnh cha | 100% | 8 | 0,000 | bỏ |
| SuppKG | đồng nghĩa NCIt | 23% | 12 | +0,002 | giữ |
| | `terms` của SuppKG | 37% | 7 | −0,003 | bỏ |
| | semantic group | 100% | 7 | **−0,013** | bỏ khỏi text |
| | semantic type | 100% | 8 | **−0,015** | bỏ khỏi text |
| | định nghĩa semantic type | 100% | 36 | **−0,025** | bỏ |
| | lớp cha NCIt (không tính hoá chất) | 15% | 7 | −0,001 | bỏ |
| | định nghĩa (không tính hoá chất) | 21% | 26 | −0,003 | bỏ |

Bộ rút gọn cho cả nhóm bệnh Kegg50k đạt +0,010 (sai số 0,005); cho gen Hetionet đạt +0,013 (sai số 0,005).

### 8.4 Ba kết luận

1. **Câu giống nhau cho cả một loại node làm hỏng vector.** Encoder lấy trung bình trên mọi token, nên câu chung chiếm chỗ của phần riêng. File `fp_name_rich` hiện tại kém hơn "chỉ tên" ở Kegg50k (−0,016) và SuppKG (−0,034) vì các câu "Category: …" và định nghĩa semantic type.
2. **Trường phân loại không giúp.** Một phần do cách chấm: đáp án sai đã cùng loại với đáp án đúng, nên thông tin loại không phân biệt được gì. Vì vậy thông tin loại được giữ làm nhãn riêng thay vì viết vào text.
3. **Trường có ích là trường riêng của từng node**, nhưng mức lợi nhỏ. Tên node đã mang phần lớn tín hiệu.

### 8.5 Giới hạn của phép đánh giá

- Bộ rút gọn được chọn sau khi xem kết quả trên valid+test, nên phần hơn của nó (+0,002 đến +0,006) có thể hơi lạc quan. Phần chắc chắn là tác hại của câu cố định và trường phân loại.
- Mô hình thử nhỏ, không có đồ thị, không phải R-GCN thật. Bước R5 cần đo lại trên mô hình thật.
- ATC của thuốc Hetionet cho kết quả trái chiều: cosine thô tăng 0,008, mô hình có huấn luyện giảm 0,002.
- Bệnh Hetionet chỉ có 136 node nên không đo được khác biệt.
- Rò rỉ theo nghĩa của họ gen chưa được loại trừ (mục 2.2).

---

## 9. Xử lý text dài khi đưa vào encoder

### 9.1 Giới hạn của 3 encoder (đã chạy thử trên GPU)

| Encoder | Model | Giới hạn token | 512 | 600 |
|---|---|---|---|---|
| PubMedBERT | `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` | 512, cứng | chạy được | lỗi |
| BERT | `google-bert/bert-base-uncased` | 512, cứng | chạy được | lỗi |
| Flan-T5 | `google/flan-t5-base` (chỉ phần encoder) | không có giới hạn cứng; được huấn luyện ở 512 | chạy được | chạy được |

Giới hạn tính cả 2 token đặc biệt ở đầu và cuối. Code hiện tại (`encode.py`) đặt `MAX_LEN = 128` cho cả ba.

Cùng một đoạn văn, ba encoder cho số token khác nhau. PubMedBERT ít token nhất vì từ vựng của nó có sẵn từ y sinh; BERT và Flan-T5 phải chẻ các từ này thành nhiều mảnh. Vì vậy phải kiểm tra độ dài theo **encoder tốn token nhất** (Flan-T5).

### 9.2 Độ dài đo được

Nếu ghép **mọi** trường nhóm DÙNG, tỉ lệ hồ sơ vượt 128 token:

| Loại node | PubMedBERT | BERT | Flan-T5 |
|---|---|---|---|
| Gen Kegg50k | 14% | 47% | 59% |
| Gen Hetionet | 9,5% | 36% | 47% |
| Bệnh Hetionet | 1,5% | 4,4% | 11% |
| Bệnh Kegg50k | 0,2% | 2,1% | 5,1% |
| SuppKG | 1,2% | 2,5% | 4,5% |
| Thuốc, pathway, network | 0% | 0% | 0% |

Vượt 256 token: nhiều nhất 0,3%. Vượt 512: chỉ 0,02–0,04% node SuppKG (vài định nghĩa dài tới 1.619 token).

Với **bộ rút gọn** ở mục 1 (trung vị / phân vị 95 / dài nhất, tính theo token):

| Loại node | PubMedBERT | BERT | Flan-T5 | Vượt 128 (Flan-T5) |
|---|---|---|---|---|
| Gen Kegg50k | 68 / 97 / 160 | 83 / 123 / 200 | 90 / 140 / 231 | 9,3% |
| Gen Hetionet | 64 / 92 / 160 | 76 / 116 / 200 | 82 / 131 / 231 | 5,8% |
| Bệnh Hetionet | 47 / 100 / 155 | 59 / 116 / 196 | 66 / 128 / 218 | 5,1% |
| Bệnh Kegg50k | 25 / 57 / 113 | 32 / 74 / 134 | 34 / 80 / 150 | 0,4% |
| SuppKG | 9 / 31 / 99 | 10 / 39 / 123 | 12 / 44 / 126 | 0% |
| Thuốc Kegg50k | 9 / 22 / 72 | 11 / 27 / 85 | 11 / 29 / 110 | 0% |
| Pathway, network, thuốc Hetionet | ≤ 26 | ≤ 37 | ≤ 40 | 0% |

Hồ sơ dài nhất là 231 token (gen, Flan-T5). **Không hồ sơ nào vượt 256.**

### 9.3 Cắt bớt không phải là vấn đề chính

Thử với hồ sơ đầy đủ mọi trường: mã hoá ở `max_len` 128 và ở 512 cho AUC (tính bằng cosine giữa hai vector) gần như bằng nhau, chênh nhiều nhất 0,002 ở mọi loại node. Lý do: phần bị cắt nằm ở cuối, là các trường ít giá trị.

Vấn đề thật là **loãng**: vector của hồ sơ là trung bình của mọi token, nên càng nhiều câu chung chung thì phần riêng của node (tên) càng chiếm ít. Tăng `max_len` không chữa được điều này; chọn bớt trường mới chữa được.

### 9.4 Quy tắc áp dụng

1. **Chọn trường trước, kéo dài sau.** Chỉ dùng các trường ở mục 1. Không thêm câu cố định theo loại node.
2. **Giới hạn số mục trong mỗi trường** theo bảng ở mục 1 (ví dụ tối đa 6 ký hiệu đồng nghĩa, 2 tên khác của protein).
3. **Xếp trường theo thứ tự ưu tiên cố định:** câu tên → đồng nghĩa → tên khác → họ / nhóm → định nghĩa. Encoder cắt từ cuối, nên nếu có bị cắt thì mất phần ít quan trọng nhất và không bao giờ mất tên.
4. **Đặt `max_len = 256` cho cả 3 encoder.** Giá trị này phủ 100% hồ sơ của bộ rút gọn ở cả ba encoder. Không cần 512.
5. **Định nghĩa dạng văn tự do phải có trần riêng.** Hiện chỉ bệnh Hetionet có định nghĩa (dài nhất 155 token PubMedBERT cho cả hồ sơ). Nếu sau này thêm định nghĩa từ UMLS `MRDEF` cho SuppKG hoặc ADInt: chỉ lấy câu đầu tiên, tối đa khoảng 60 token, vì định nghĩa NCIt/MedGen có cái dài hơn 1.500 token.
6. **Ghi lại số hồ sơ bị cắt.** `Encoder` đã đếm (`n_truncated`); con số phải được ghi vào manifest cho từng encoder và phải bằng 0 với bộ rút gọn. Nếu khác 0, xem lại trường nào quá dài thay vì tăng `max_len`.
7. **Dùng cùng một đoạn văn cho cả 3 encoder.** Không rút gọn riêng cho BERT hay Flan-T5, để ba encoder so sánh được với nhau.

### 9.5 Việc cần đổi trong code khi dựng lại

- `encode.py`: `MAX_LEN = 128` → `256`.
- **Bộ nhớ đệm vector:** `VectorCache` lấy khoá là md5 của chuỗi, không tính `max_len`. Chuỗi nào đã được mã hoá ở 128 sẽ bị trả lại vector cũ. Khi đổi `max_len` phải dùng thư mục cache mới (hoặc thêm `max_len` vào khoá).
- `names_rich.py`: bỏ các câu `Category: …`, bỏ `Domain` / `Classification` / `Definition` của semantic type khỏi hồ sơ SuppKG, thêm các trường mới ở mục 1, sửa việc bỏ thẻ tên thuốc để lặp tới khi hết thẻ.
- Chi phí: ở 256 token, PubMedBERT và BERT vẫn mã hoá hàng trăm hồ sơ mỗi giây; Flan-T5 chậm hơn khoảng 4 lần. Toàn bộ 3 dataset vẫn xong trong vài phút mỗi encoder.

---

## 10. Bảng kiểm tra toàn vẹn (checksum)

Mọi file nằm trong `fuselinker_plus/raw/` và được ghi trong `fuselinker_plus/raw/MD5SUMS`. Lần kiểm tra 2026-11-15: 33/33 dòng khớp.

File đã có từ trước:

```text
d2789861ab5b977dcee3c23ac9c9f7ce  ./hetionet/hetionet-v1.0-nodes.tsv
fb782902a8ff43e26d02db35ffe60413  ./suppkg_v1/supp_kg.json
b8f3681d6c99d44c94603eaf50934762  ./suppkg_v1/supp_kg.json.tar.bz2
f58ff3b825ce8cd532ca319fed869633  ./ncbi/gene_history.gz
af9b67425d8f1ad60e1c58173e9fd3af  ./ncbi/Homo_sapiens.gene_info.gz
cc7812c087e434aa17d221111755e569  ./kegg/pathway_map.tsv
f815367c80fc5cd5eb85d27465f9724f  ./kegg/drug.tsv
d044597fb27254b5a41c6f8395a3296a  ./kegg/network.tsv
5c2a8f09a05aac2b24e12418f773ff15  ./kegg/disease.tsv
0219298c76e3092cef40342c3f9c508a  ./kegg/pathway_hsa.tsv
35732b9c225951a987b9eda7a1036b29  ./kegg/hsa.tsv
cbfa64ad20a6624ef9438861b8f1241d  ./umls_semtypes/SemGroups.txt
bde9d87a2341eac672c1b43f991b79a5  ./umls_semtypes/sn_current.tgz
55fc8ce5216d2531271011bb2c3bd05e  ./adint/cui2name.json
93f701ae6b0cdf2be7bfc95ebe6a4e33  ./umls_semtypes/2023AA/SRDEF
```

File thêm ngày 2026-11-15:

```text
7c69fba9cf96520ccbeead1ada4ca1bd  ./hgnc/hgnc_complete_set.txt
27f760e245b8a306e64b004745b3388e  ./uniprot/uniprot_human_reviewed.tsv
77870a22ee0dd78e4d46035103fd3836  ./disease_ontology/doid.obo
024c240106dad56f7a3333e4a7a3915d  ./ncit/Thesaurus.OWL.zip
a902c6cfc80ffce4b9472f46f137ae7b  ./medgen/MGDEF.RRF.gz
6ebdb1c3ce1fb6bf16c28b4cb2661ba1  ./medgen/MGCONSO.RRF.gz
fe2db4d7cc55dccccde06a9dad7024ba  ./drugbank_dhimmel/drugbank.tsv
6156fa10225c00c87fa987a15ba228cb  ./kegg/brite/br08303.keg
3660d962c601117ceba8a7ba1ea2a98b  ./kegg/brite/br08403.keg
fd4134658d9291a907d18c7d8dbaa7d4  ./kegg/flat/disease.txt
0f70eef563f62e9ccf6441b7b9901a71  ./kegg/flat/pathway.txt
c70f3b6ff8c1e76ee0efe40d7ad510bb  ./kegg/flat/network.txt
```
