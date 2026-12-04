# Báo cáo: tạo embedding tên node và text-đồ thị cho FuseLinker+

*Ngày 2026-11-08. Kế hoạch gốc: `/home/anhlq/.claude/plans/l-n-k-ho-ch-t-o-joyful-dijkstra.md`.*

## 1. Tóm tắt

- **Đã làm xong bước 0–8 cho 3 bộ dữ liệu:** Hetionet (`hetionet_aligned`), Kegg50k và bộ mới `suppkg_v1`. ADInt (bước 9) để đợt sau, đúng như kế hoạch.
- **Poincaré bị bỏ hoàn toàn.** Ô đó được thay bằng **embedding text-đồ thị**. Mỗi node được mô tả bằng một đoạn text gồm tên loại của nó, theo sau là tối đa 5 hàng xóm có bậc cao nhất cho mỗi (quan hệ, chiều). Đoạn text này được đưa qua một encoder ngôn ngữ.
- **3 encoder**, đều 768 chiều:
  - PubMedBERT (encoder chính);
  - BERT-base;
  - Flan-T5-base (chỉ dùng phần encoder).
- **Mỗi bộ dữ liệu, mỗi encoder có:**
  - 1 bảng tên node;
  - 4 bảng text-đồ thị: bản `full` và 3 bản out-of-fold `fold0`, `fold1`, `fold2`;
  - 4 bảng đặc trưng số (dùng chung cho mọi encoder);
  - file fold, text đọc được, manifest và kết quả kiểm tra.
- **SuppKG cũ được thay bằng `suppkg_v1`.** Bộ này dựng lại từ SuppKG v1 gốc và không còn rò rỉ: số triple test trùng, ngược hoặc cùng cặp với train đều bằng 0. Baseline không học tốt nhất giảm từ MRR 0.414 xuống 0.061.
- **Mọi kiểm tra bắt buộc đều pass** trên cả 3 bộ: thứ tự hàng, không có NaN, vector có độ dài 1, không rò rỉ cạnh valid/test hay cạnh của fold vào text, và file đã ghi khớp với code. **44/44 unit test pass.**
- **FuseLinker gốc nạp được file mới** (`fp_name_pubmedbert_768.npy` cùng `fp_graphtext_pubmedbert_768_full.npy` trên `hetionet_aligned`). Lần chạy thử 20 vòng không rơi về embedding ngẫu nhiên.
- **Reviewer độc lập tìm ra 1 lỗi rò rỉ nghiêm trọng** trong đặc trưng số của các fold. Lỗi này đã được sửa, có test riêng và assert riêng (mục 7).

**Hai việc đang chờ bạn quyết định:**
1. Cách xử lý tên các node iDISK (`DC…`) trong SuppKG. Nhiều node mang tên lạ, ví dụ "bill henderson protocol" thật ra là *Diet*. Xem mục 9.1.
2. Có thêm encoder lớn hay không: PMC-LLaMA-7B (4096 chiều) hoặc Llama-3.2-3B (3072 chiều). Mỗi model tốn khoảng 7–10GB đĩa, trong khi đĩa chỉ còn khoảng 24GB.

---

## 2. Bối cảnh và các quyết định đã chốt

| Mục | Quyết định |
|---|---|
| Dataset đợt này | Kegg50k, Hetionet (`hetionet_aligned`), SuppKG v1 mới. ADInt để sau |
| SuppKG | bộ mới `suppkg_v1` dựng từ `supp_kg.json` (v1, 2021); thư mục `suppkg/` cũ không bị đụng tới |
| Encoder chính | PubMedBERT `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`, mean-pool, 768 chiều |
| Encoder thêm (theo yêu cầu sau) | BERT-base `google-bert/bert-base-uncased`, Flan-T5-base `google/flan-t5-base` (chỉ dùng phần encoder) |
| Tên node (e_txt) | tạo lại cho mọi dataset bằng cùng encoder; giữ nguyên file của tác giả để chạy baseline |
| Text-đồ thị | mở đầu bằng **tên loại** của node, không có tên của chính node; mỗi (quan hệ, chiều) một đoạn; tối đa **5 hàng xóm có bậc cao nhất**; không ghi số cạnh |
| Gộp các đoạn | trung bình có trọng số w_r = log(1 + n_r), rồi chuẩn hoá L2 |
| Chống rò rỉ | 3 fold out-of-fold trên cạnh train, chia theo cặp node không thứ tự |
| Poincaré | bỏ hẳn: không tạo và không dùng, kể cả cho baseline |
| Mặc định giữ nguyên | không gắn nhãn `[hub]`; không ghi loại sau tên hàng xóm; tên gen dạng "SYMBOL (tên đầy đủ NCBI)" |

---

## 3. Vị trí code, dữ liệu và output

### 3.1. Code và test

- **Code:** `fuselinker_plus/embeddings/`, khoảng 2,000 dòng tính cả test.

  | File | Bước | Nội dung |
  |---|---|---|
  | `common.py` | 0 | đọc split (`.txt` cho Kegg50k, `.tsv` cho các bộ khác), `node_order`, md5, I/O |
  | `names.py` | 1 | bảng tên và tên loại, làm sạch tên |
  | `build_suppkg_v1.py` | 2 | dựng `suppkg_v1`, kiểm tra rò rỉ, baseline không học |
  | `relation_phrases.yaml`, `relation_phrases.py` | 3 | bảng cụm từ quan hệ viết tay và hàm đọc |
  | `verbalize.py` | 4 | dựng text-đồ thị (hàm thuần, nhận danh sách cạnh) |
  | `encode.py` | 5 | danh sách encoder, mean-pool có mask, cache theo md5, gộp đoạn |
  | `features.py` | 6 | đặc trưng số, z-score |
  | `folds.py` | 7 | chia 3 fold out-of-fold |
  | `build.py` | 5–7 | chạy cả chuỗi bước 5–7 cho một dataset và ghi manifest |
  | `checks.py` | 8 | các assert và phép đo trên file thật, ghi `fp_checks.json` |

- **Test:** `tests/fuselinker_plus/embeddings/`, gồm 6 file và 44 test (unittest).

### 3.2. Dữ liệu tải về (chỉ đọc)

`fuselinker_plus/raw/`, md5 của từng file nằm trong `raw/MD5SUMS`:

| Thư mục | Nội dung |
|---|---|
| `kegg/` | KEGG REST list: `hsa`, `drug`, `disease`, `network`, `pathway_hsa`, `pathway_map` |
| `ncbi/` | `Homo_sapiens.gene_info.gz`, `gene_history.gz` |
| `hetionet/` | `hetionet-v1.0-nodes.tsv` |
| `suppkg_v1/` | `supp_kg.json` (và bản nén `.tar.bz2`) |
| `adint/` | `cui2name.json` |
| `umls_semtypes/` | UMLS Semantic Network 2023AA (`SRDEF`, …), `SemGroups.txt` |

### 3.3. Output trong mỗi thư mục dataset

Các file nằm trong `FuseLinker2026/fuselinker/<dataset>/`. **Chỉ thêm file mới có tiền tố `fp_`, không ghi đè file cũ nào.**

| File | Nội dung |
|---|---|
| `fp_names.json` | tên đã làm sạch, tên loại, nguồn, cờ `no_name` |
| `fp_name_{pubmedbert,bert,flant5}_768.npy` | embedding tên node (e_txt), N × 768 |
| `fp_graphtext_{encoder}_768_{full,fold0,fold1,fold2}.npy` | embedding text-đồ thị, N × 768 |
| `fp_graphfeat_{full,fold0,fold1,fold2}.npy` | đặc trưng số đã chuẩn hoá: Hetionet 32 cột, Kegg50k 28 cột, SuppKG 38 cột |
| `fp_folds.tsv` | fold của từng cạnh train |
| `fp_texts_full.jsonl` | toàn bộ text-đồ thị bản full, để đọc lại |
| `fp_manifest.json` | nguồn, md5 đầu vào và đầu ra, encoder (model, revision, dtype, số chuỗi bị cắt), tham số |
| `fp_checks.json` | kết quả kiểm tra của bước 8 |

Dung lượng `fp_*`: Hetionet 912MB, Kegg50k 727MB, `suppkg_v1` 1.9GB (gồm cả split và provenance). Cache vector có 3 thư mục `fuselinker_plus/cache/{pubmedbert,bert,flant5}_768/`, khoảng 650MB mỗi thư mục.

### 3.4. Thứ tự hàng

- **Quy tắc:** code train của FuseLinker nối train → valid → test, rồi gán chỉ số theo **lần xuất hiện đầu tiên**, đầu trước đuôi (`common/data_loader.py`). Mọi file `.npy` đều theo đúng quy tắc này.
- **Kiểm chứng cho Kegg50k và Hetionet:** thứ tự khớp với `entity2index.pkl` hiện có.
- **Kiểm chứng của reviewer:** reviewer dựng lại thứ tự bằng pandas, đúng cách script train đọc dữ liệu, và kết quả khớp cả 3 bộ.

---

## 4. Các bước đã làm

### Bước 0–1. Bảng tên và tên loại

| Dataset | Số node | Nguồn tên | Không có tên |
|---|---|---|---|
| Hetionet | 19,930 | `hetionet-v1.0-nodes.tsv`; 18,223 gen được bổ sung tên đầy đủ từ NCBI | 0 |
| Kegg50k | 16,201 | NCBI `gene_info` cho gen (8,844), KEGG REST cho các loại khác (7,281), `gene_history` cho gen đã đổi mã (20) | **47** |
| `suppkg_v1` | 38,915 | tên ưu tiên trong ADInt `cui2name.json` (37,950 node, 97.5%), còn lại lấy `terms[0]` của SuppKG v1 (965) | 0 |

- **Tên loại:**
  - Kegg50k suy từ tiền tố ID (Gene / Drug / Disease / KEGG network / KEGG pathway).
  - Hetionet dùng Gene / Compound / Disease.
  - SuppKG ghép toàn bộ semtype của node, đổi sang tên đầy đủ theo bảng UMLS (418 tổ hợp khác nhau). Riêng hai semtype của iDISK đặt tay: `dsp` → "Dietary Supplement Product", `sdsi` → "Dietary Supplement Ingredient".
- **Làm sạch tên:**
  - gen dạng "SYMBOL (tên đầy đủ NCBI)";
  - thuốc KEGG giữ tên đầu tiên, bỏ `(JAN)`, `(USP)`, `(TN)`;
  - pathway bỏ đuôi " - Homo sapiens (human)".
- **47 node Kegg50k không có tên:** đã bị gỡ khỏi KEGG hiện tại (4 bệnh, 30 network, 3 pathway, 10 gen chuột hoặc mã đã rút). Các node này dùng tên "an unnamed <loại>" và có cờ `no_name`.

### Bước 2. Dựng `suppkg_v1`

**Cách dựng:**
- giữ 15 quan hệ như bản local;
- mỗi CUI là một node (không còn hậu tố `_semtype`);
- bỏ 89 self-loop;
- COEXISTS_WITH và INTERACTS_WITH gom về 1 triple cho mỗi cặp;
- chia 80/10/10 theo **cặp node không thứ tự**, seed 42;
- **giữ lại** các triple valid/test có node chưa xuất hiện trong train.

| | `suppkg` cũ | `suppkg_v1` mới |
|---|---|---|
| Số node | 43,474 | **38,915** (train 36,038) |
| Số triple train / valid / test | 244,788 / 30,599 / 30,599 | **268,692 / 33,579 / 33,612** |
| Triple test trùng / ngược / cùng cặp với train | có (39% test chép ngược được) | **0 / 0 / 0** (valid cũng vậy) |
| Baseline không học tốt nhất (MRR full filtered, test) | 0.414 | **0.061** (độ phổ biến theo quan hệ) |

**Các con số khác:**
- **Triple có node chưa thấy trong train:**
  - valid: 1,575 triple (1,519 node);
  - test: 1,554 triple (1,478 node).

  Nhóm này nên được báo cáo riêng khi đánh giá.
- **Phân bố bậc trong train:**

  | Bậc | 1 | 2 | 3–5 | 6–10 | 11–50 | 51–500 | > 500 |
  |---|---|---|---|---|---|---|---|
  | Số node | 12,298 (34%) | 5,506 | 6,879 | 4,090 | 5,226 | 1,941 | 98 |

  Bậc cao nhất là 3,611, trung vị 3.
- **Baseline chép ngược** (0.049) giờ thấp hơn baseline độ phổ biến (0.061). Đây là dấu hiệu rò rỉ kiểu chép ngược đã hết.
- **File kèm theo:**
  - split, `entity2index` / `relation2index` (khớp với `Data` của FuseLinker);
  - `fp_provenance.tsv`: PMID, độ tin cậy, câu trích; 117MB;
  - `fp_build_stats.json`, `README.md`.

### Bước 3. Bảng cụm từ quan hệ

File `relation_phrases.yaml`. Mỗi quan hệ có một cụm cho chiều ra và một cụm cho chiều vào; quan hệ đối xứng chỉ có một cụm. Chiều của từng quan hệ đã được đối chiếu với loại node ở đầu và đuôi trong train.

| Bộ | Số quan hệ | Ghi chú |
|---|---|---|
| Kegg50k | 9 | ghi cả loại của hàng xóm, ví dụ `DRUG_TARGET_GENE` → "targets genes" / "is targeted by drugs" |
| Hetionet | 13 | GiG, GcG, CrC, DrD là đối xứng (dữ liệu đã lưu 1 lần mỗi cặp); Gr>G có hướng (2,204 cặp điều hoà hai chiều thật) |
| SuppKG | 15 | COEXISTS_WITH, INTERACTS_WITH là đối xứng |

Bạn đã đồng ý giữ nguyên bản nháp. Còn 2 cụm từ có thể muốn xem lại: ASSOCIATED_WITH chiều vào ("has as associated factor") và PREDISPOSES chiều vào ("is predisposed to by").

### Bước 4. Dựng text-đồ thị

**Cách dựng:**
- chỉ dùng cạnh của đồ thị được đưa vào: train cho bản full, hoặc train trừ fold k cho bản fold k;
- bỏ cạnh trùng; bậc tính trên chính đồ thị đó;
- top-5 xếp theo bậc giảm dần, bằng bậc thì theo chỉ số node.

**Ví dụ.** Một node bậc thấp ở Kegg50k:
```
Drug. targets genes: DLL4 (delta like canonical Notch ligand 4).
Drug. targets pathways: Notch signaling pathway.
```
Một node bậc cao ở Hetionet (Temsirolimus), cắt ngắn:
```
Compound. downregulates: PCNA (proliferating cell nuclear antigen), RPS4Y1 (...), CDC20 (...), NME1 (...), STUB1 (...).
Compound. upregulates: MCOLN1 (...), MAL (...), MYC (...), CES1 (...), HDAC6 (...).
Compound. binds: CYP3A4 (...), ABCB1 (...), MTOR (...), CYP3A5 (...), CYP3A7 (...).
Compound. resembles: Sirolimus, Everolimus, Tacrolimus, Pimecrolimus.
Compound. treats: kidney cancer.
```
Node không có cạnh nào chỉ có đúng một đoạn: `"<Loại>. No known connections."`

| | Hetionet | Kegg50k | `suppkg_v1` |
|---|---|---|---|
| Số đoạn / node (trung bình, cao nhất) | 3.2, 10 | 1.6, 4 | 2.8, 21 |
| Số token PubMedBERT / đoạn (p95, cao nhất) | 71, 107 | 62, 104 | 37, 83 |
| Node "No known connections" | 287 (đều chỉ có ở valid/test) | 3 (do bỏ hàng xóm trùng tên) | 2,877 (đều chỉ có ở valid/test) |
| Số node có text giống hệt node khác (đo trước khi bỏ hàng xóm trùng tên) | 1,101 | 8,245 (51%) | 5,677 (2,831 là "No known connections") |
| Số hàng thừa trong bảng embedding full (N − số hàng khác nhau) | 943 | 6,650 | 4,650 |
| Tỉ lệ ô hàng xóm do hub top 1% chiếm | 36% | 42% | 49% |

- **Text trùng ở Kegg50k chủ yếu là cấu trúc thật** của đồ thị. Ví dụ 409 gen có chung đúng một text: "Gene. is part of pathways: Olfactory transduction." Các node này vẫn phân biệt được nhờ embedding tên, trọng số n_r và đặc trưng số.
- **Hub chiếm nhiều ô** là hệ quả trực tiếp của quy tắc "chọn bậc cao nhất". Với SuppKG, quy tắc này đẩy các hub chung chung lên đầu danh sách: "drug", "extract", "disease", "*^patient".

### Bước 5. Encode

**Cấu hình:**
- max_len 128, batch 512;
- mean-pool trên lớp ẩn cuối, có mask, rồi chuẩn hoá L2;
- mọi chuỗi duy nhất của cả 4 bản được encode **một lần**;
- cache theo md5 của chuỗi, mỗi encoder một thư mục cache riêng.

| Encoder | dtype khi chạy | Revision | Chuỗi bị cắt ở 128 token (Hetionet / Kegg50k / SuppKG) | Thời gian encode (Hetionet) |
|---|---|---|---|---|
| PubMedBERT | fp16 | `e1354b7…` | 0 / 0 / 0 | 18s (133k đoạn) |
| BERT-base | fp16 | `86b5e09…` | 37 / 52 / 2 | 24s |
| Flan-T5-base | **fp32** (T5 ở fp16 dễ ra NaN) | `7bcac57…` | 361 / 313 / 1 | 100s |

**Xác minh PubMedBERT độc lập:**
- Mình chạy lại PubMedBERT ở fp32 bằng code riêng, không dùng `encode.py` và cache, rồi so với file đã lưu. Trên 200 tên và 100 text-đồ thị mỗi bộ, cosine đều bằng **1.00000**. Vì vậy fp16 và cache không làm lệch vector.
- Trọng số nạp đủ. Phần "UNEXPECTED" chỉ là 9 tham số `cls.*` của đầu MLM, không dùng khi lấy embedding.

### Bước 6. Đặc trưng số

| Cột | Ý nghĩa |
|---|---|
| `log1p_out`, `log1p_in`, `log1p_deg` | log(1 + bậc ra / bậc vào / tổng bậc) |
| `frac_<quan hệ>_<out/in/sym>` | tỉ lệ cạnh của node thuộc từng (quan hệ, chiều) |
| `n_nbr_types` | số loại hàng xóm khác nhau |
| `log_pagerank` | PageRank (α = 0.85), tự viết bằng numpy vì môi trường không có scipy |
| `core_number`, `clustering` | k-core và hệ số phân cụm (networkx) |
| `no_edges`, `no_name`, `no_train_edges` | các cờ 0/1 |

Chuẩn hoá z-score bằng thống kê của bản full, áp dụng chung cho cả 3 fold. Các cờ 0/1 để nguyên, không chuẩn hoá.

### Bước 7. Out-of-fold

- **Cách chia:** mỗi cặp node không thứ tự của train được gán vào fold 0/1/2 (seed 42, cân bằng theo số cặp), ghi trong `fp_folds.tsv`.
- **Số cạnh mỗi fold:**

  | Bộ | fold0 | fold1 | fold2 |
  |---|---|---|---|
  | Hetionet | 149,823 | 149,864 | 149,833 |
  | Kegg50k | 19,027 | 19,027 | 19,026 |
  | SuppKG | 89,577 | 89,610 | 89,505 |

- **Bản `fold{k}`** dựng text và đặc trưng từ train trừ fold k.
- **Cách dùng ở giai đoạn 2** (thuộc kế hoạch riêng):
  - mỗi lượt chọn một fold k;
  - `E_mask` = fold k, hoặc một phần của fold k;
  - `E_obs` = hai fold còn lại;
  - đầu vào là bảng text `fold{k}`.

  Khi đó đồ thị và text thấy đúng cùng một tập cạnh.

### Bước 8. Kiểm tra

Lệnh: `python -m fuselinker_plus.embeddings.checks --data <dataset>`. Lệnh trả mã lỗi khác 0 nếu có assert nào fail.

**Các assert (đều pass trên cả 3 bộ):**
- số hàng = số node; thứ tự khớp `entity2index.pkl`; không có NaN; vector embedding có độ dài 1;
- md5 của mọi file output khớp với manifest;
- `fp_texts_full.jsonl` khớp với text dựng lại từ code;
- lấy 500 hàng ngẫu nhiên của mỗi bảng, gộp lại từ cache, kết quả khớp file `.npy`;
- text bản full không liệt kê triple nào của valid/test;
- text bản fold k không liệt kê cặp nào của fold k;
- không node nào có hàng xóm trùng tên với chính nó trong text;
- trong mỗi bản, các node không có cạnh không phân biệt được với nhau qua đặc trưng số (trừ cờ `no_name`).

---

## 5. Kết quả kiểm tra

### 5.1. Phép đo chung (PubMedBERT)

| | Hetionet | Kegg50k | `suppkg_v1` |
|---|---|---|---|
| Cạnh valid/test so với cặp ngẫu nhiên, AUC (bản xáo hàng) | 0.838 (0.495) | 0.690 (0.491) | 0.881 (0.509) |
| Probe đoán loại node từ text-đồ thị (lớp đa số) | 0.999 (0.917) | 0.998 (0.546) | 0.990 (0.098, 126 lớp) |
| Probe đoán loại node từ tên | 0.999 | 0.982 | 0.474 |
| Cặp valid/test cũng có trong train qua quan hệ khác (do dataset, không do pipeline) | 1,208 | 0 | 0 |

### 5.2. So 3 encoder

Số trong bảng là AUC của cosine(h, t), so với negative **cùng loại và cùng nhóm bậc** với đuôi, đo trên cạnh valid và test.

| Encoder | Hetionet: tên / text-đồ thị | Kegg50k: tên / text-đồ thị | SuppKG: tên / text-đồ thị |
|---|---|---|---|
| PubMedBERT | 0.521 / **0.561** | 0.576 / **0.639** | 0.538 / 0.539 |
| BERT-base | 0.515 / 0.550 | 0.528 / 0.583 | 0.516 / 0.538 |
| Flan-T5-base | 0.509 / 0.548 | 0.535 / 0.552 | 0.499 / 0.522 |

- **PubMedBERT tốt nhất hoặc ngang bằng ở mọi ô**, rõ nhất ở Kegg50k.
- **Text-đồ thị chỉ thêm ít tín hiệu** khi negative đã cùng loại và cùng bậc: khoảng +0.04 ở Hetionet, +0.06 ở Kegg50k, gần 0 ở SuppKG. Điều này khớp với các probe trước đây.
- **Flan-T5 yếu nhất.** Ở SuppKG, embedding tên của nó gần như không có tín hiệu (0.499).
- Ở SuppKG, 2,331 negative phải lấy theo cách dự phòng (chỉ cùng loại), vì có quá nhiều tổ hợp semtype. Hai bộ kia không có trường hợp nào.

### 5.3. Vì sao cần out-of-fold

Số trong bảng là AUC trên **cạnh của fold k** (trung bình 3 fold), ở node bậc 1–2. Nhóm bậc tính trên đồ thị train trừ fold k.

| Encoder | Hetionet: bản fold → bản full | Kegg50k: bản fold → bản full | SuppKG: bản fold → bản full |
|---|---|---|---|
| PubMedBERT | 0.546 → 0.664 | 0.648 → 0.751 | 0.538 → 0.617 |
| BERT-base | 0.550 → 0.651 | 0.578 → 0.660 | 0.540 → 0.620 |
| Flan-T5-base | 0.536 → 0.635 | 0.537 → 0.639 | 0.522 → 0.578 |

Bản full đã "thấy" cạnh cần đoán nên được điểm cao giả tạo, mạnh nhất ở node bậc thấp. Nếu ở giai đoạn 2 dùng bảng full khi che cạnh, mô hình sẽ học được qua text chính những cạnh bị che.

### 5.4. Chạy thử FuseLinker

- **Lệnh:** `task_node_mask/train_upgrade_base2.py` trên `hetionet_aligned`, với `--text_embedding_file fp_name_pubmedbert_768.npy --knowledge_embedding_file fp_graphtext_pubmedbert_768_full.npy`, 20 vòng, checkpoint lưu ở scratchpad.
- **Kết quả:**
  - Cả hai file nạp thành công, không rơi về embedding ngẫu nhiên, đủ 19,930 node.
  - Các file `*.pkl` trong thư mục dataset không bị đổi.
  - Lần chạy này chỉ để kiểm tra việc nạp file; điểm số không dùng để so sánh.
- **Chưa chạy thử:** file BERT và Flan-T5. Hai file này cùng kích thước N × 768 với file PubMedBERT.

---

## 6. Phát hiện quan trọng về dữ liệu

1. **Tên node DC của SuppKG bị sai** (chưa sửa, xem 9.1).
   - Có 2,729 node có mã `DC…` (khái niệm của iDISK). Chúng chiếm **26% số ô hàng xóm** trong text SuppKG.
   - Nhiều node mang một từ đồng nghĩa lạ thay vì tên thông dụng. Cả `terms` của v1 lẫn cui2name của ADInt đều cho cùng chuỗi đó, nên lỗi nằm ở dữ liệu gốc.
   - Câu trích trong `fp_provenance.tsv` cho thấy nghĩa thật:

     | Node | Bậc | Tên hiện tại | Nghĩa thật |
     |---|---|---|---|
     | DC0012155 | 2104 | bill henderson protocol | Diet |
     | DC0525033 | 1189 | blis k12 | Probiotics |
     | DC0012854 | 1063 | adn | DNA |
     | DC0033684 | 1063 | beef protein isolate | Proteins |
     | DC0242726 | 999 | abscess root | Plant Roots |

   - Mã DC chính là "D" + CUI của UMLS. Nhưng dữ liệu có sẵn trên máy chỉ sửa được 30/2,729 node.
2. **SemRep tạo nhiều hub chung chung trong SuppKG:** "extract" (bậc 3,611), "disease", "*^patient", "drug", "cell", "growth". Quy tắc top-5 theo bậc khiến các hub này chiếm nhiều chỗ trong text của node bậc cao.
3. **Kegg50k: 51% node có text-đồ thị giống hệt node khác** (trước khi bỏ hàng xóm trùng tên). Đây chủ yếu là cấu trúc thật của đồ thị; chỉ 647 node trùng là do cắt còn top-5.
4. **Hetionet có 1,208 cặp valid/test cũng có trong train** qua một quan hệ khác. Đây là đặc điểm của split gốc, nên tách riêng khi đánh giá.

---

## 7. Review độc lập và các lỗi đã sửa

Sau bước 8, một reviewer mới (subagent, model Opus) đọc toàn bộ code và tự chạy thêm các kiểm tra chỉ đọc. Reviewer xác nhận:
- thứ tự hàng khớp FuseLinker trên cả 3 bộ;
- bảng đã lưu khớp đúng với cache;
- md5 khớp với manifest;
- không có cạnh valid/test nào lọt vào text.

**Các lỗi reviewer tìm ra:**

| # | Mức | Lỗi | Đã sửa thế nào |
|---|---|---|---|
| 1 | **Nghiêm trọng** | Cờ `no_train_edges` trong `fp_graphfeat_fold{k}` được tính trên **toàn bộ** train, nên nó đánh dấu đúng các node là đầu mút của cạnh bị che: 100% node bị đánh dấu là đầu mút của fold k (ở SuppKG chiếm 6.5% cạnh fold, Kegg50k 14%). | Cờ giờ tính trên đồ thị của chính bản đó. Có thêm test và assert "các node không có cạnh phải không phân biệt được với nhau". Assert này đã bắt được lỗi trên file cũ của SuppKG, và pass với file mới. |
| 2 | Quan trọng | Tên của chính node vẫn lọt vào text qua một hàng xóm **trùng tên**: 88 node Kegg50k (ví dụ bệnh "Tuberculosis" nối với pathway "Tuberculosis") và 4 node SuppKG. | Hàng xóm trùng tên (so không phân biệt hoa thường) bị bỏ, hàng xóm kế tiếp lấy chỗ. Nhóm nào chỉ còn hàng xóm trùng tên thì bị bỏ (3 node Kegg50k thành "No known connections"). |
| 3 | Quan trọng | `checks` chỉ chạy lại code chứ không đối chiếu file đã ghi. | Thêm phần so md5 với manifest, so `jsonl` với text dựng lại, và gộp lại mẫu hàng từ cache để so với `.npy`. |
| 7 | Nâng lên Quan trọng | Nhãn `dsp` đặt là "Dietary Supplement", trong khi kế hoạch ghi "Dietary Supplement Product". | Đã đổi đúng như kế hoạch và tạo lại toàn bộ file. |
| – | (tự phát hiện) | Probe đoán loại node bản đầu không chuẩn hoá đầu vào, chỉ đạt 0.81–0.97. Nguyên nhân là probe học chưa đủ, không phải text thiếu tín hiệu. | Probe giờ chuẩn hoá theo thống kê tập train và học 3000 bước, đạt 0.99–1.00. Có test tái hiện lỗi. |

Mỗi lỗi đều có test được viết trước và đã fail trước khi sửa. Sau khi sửa, cả 3 bộ được build lại, `checks` pass và toàn bộ test pass.

---

## 8. Các quyết định mình tự đưa ra (cần bạn biết)

| Quyết định | Lý do | Nếu sai thì sao |
|---|---|---|
| Hiểu "làm tiếp bước 3" là giữ nguyên bảng cụm từ đã soạn | bạn không sửa cụm nào | phải sửa yaml và chạy lại bước 4–8 (vài phút) |
| Tạm giữ nguyên tên các node DC của SuppKG | bạn chưa chọn cách xử lý | 26% số ô hàng xóm trong SuppKG mang tên lạ; sửa sau chỉ cần encode lại phần đổi |
| Bậc = số triple kề sau khi bỏ trùng (triple đối xứng tính 1 cho mỗi đầu) | nhất quán giữa text, đặc trưng và kiểm tra | thứ tự top-5 đổi chút ít |
| Bỏ self-loop khỏi text | tránh tên của chính node lọt vào text | không ảnh hưởng: cả 3 bộ đều không có self-loop |
| Node chỉ có đoạn "No known connections" (n_r = 0) lấy luôn vector của đoạn đó | log(1 + 0) = 0 sẽ gây chia cho 0 | không có |
| Các đoạn của một node xếp theo n_r giảm dần | để đọc cho dễ | không ảnh hưởng embedding |
| Trong đặc trưng số, cạnh đối xứng tính là cả cạnh ra lẫn cạnh vào; cờ 0/1 không chuẩn hoá z-score | giữ ý nghĩa của các cờ | thang đo của vài cột khác đi |
| Cache vector lưu fp16 | tiết kiệm đĩa | sai số độ dài vector dưới 2.5e-4; gộp xong lại chuẩn hoá L2 |
| Flan-T5 chạy fp32 | T5 ở fp16 dễ tràn số ra NaN | chậm hơn khoảng 4 lần |
| Mẫu text cho C3b chọn xoay vòng theo nhóm bậc và theo loại node | chọn ngẫu nhiên thì Hetionet ra toàn Gene | không có |
| Negative cho AUC: cùng loại và cùng nhóm bậc với đuôi, không nối với đầu ở bất kỳ split nào; thiếu thì lấy cùng loại | phép đo công bằng hơn negative ngẫu nhiên | 2,331 negative dự phòng ở SuppKG |
| Workspace không phải git repo nên không commit | không có repo | không có lịch sử để quay lại; tiến độ ghi trong memory của Claude |

---

## 9. Việc còn mở và hạn chế

### 9.1. Tên node DC của SuppKG (cần bạn chọn)
1. **(Đề xuất)** Tải bảng tên ưu tiên (preferred name) của iDISK từ bản phát hành công khai, đổi tên các node DC, rồi chạy lại bước 1 và 4–8 cho `suppkg_v1`. Thời gian chạy lại vài phút, nhờ cache.
2. Chờ licence UMLS rồi tra tên các CUI tương ứng trong MRCONSO. Cách này phủ đầy đủ nhưng phải chờ.
3. Giữ nguyên và ghi chú hạn chế này trong bài.

### 9.2. Thêm encoder lớn (cần bạn chọn)
Trên máy đã có sẵn PMC-LLaMA-7B (4096 chiều; tác giả cũng dùng loại này) và Llama-3.2-3B (3072 chiều; thay cho Llama-2, vì không có quyền tải Llama-2).
- **Dung lượng:** mỗi model cần khoảng 7–10GB cho cả 3 bộ (tên + 4 bảng text), trong khi đĩa còn khoảng 24GB.
- **Thời gian:** PMC-LLaMA-7B khoảng 1–2 giờ, Llama-3.2-3B khoảng 30–60 phút.
- **Cách lấy embedding:** với LLM cần chọn cách khác mean-pool của BERT, ví dụ mean-pool lớp cuối hoặc token cuối. Việc này cần thống nhất trước khi chạy.

### 9.3. Lỗi nhỏ đã ghi lại, chưa sửa
- Khoá cache chỉ là md5 của chuỗi. Nếu đổi revision của model hoặc `max_len` mà giữ cùng thư mục cache, vector cũ sẽ bị dùng lại. Ghi `keys.txt` cũng chưa an toàn khi bị ngắt giữa chừng.
- Dấu phân cách ", " giữa các hàng xóm dễ nhầm với tên có sẵn dấu phẩy: Hetionet 928 tên, Kegg50k 644, SuppKG 2,176.
- Test thứ tự của `suppkg_v1` so `entity2index.pkl` với chính hàm đã tạo ra nó, nên không thể fail. Tuy vậy reviewer đã kiểm tra độc lập bằng pandas.
- Manifest chưa có hash của code; chưa liệt kê `fp_build_stats.json` / `fp_checks.json`; mới ghi đường dẫn `raw/MD5SUMS` chứ chưa ghi md5 của nó.
- Flan-T5 có khoảng 0.2% chuỗi bị cắt ở 128 token (Hetionet, Kegg50k).

### 9.4. Đợt sau
- **ADInt (bước 9):**
  - quyết định dùng split local hay dựng `adint_v1` từ `ADIntKG.tsv`;
  - tên lấy từ `cui2name.json` (đã đủ 100%), gen dạng số bổ sung tên NCBI;
  - khoảng 155k node, cần ước lượng thời gian encode.
- **Giai đoạn 2 (kế hoạch riêng):**
  - nạp bảng theo fold trong vòng train;
  - `E_mask` lấy từ fold k, đầu vào dùng bảng `fold{k}`;
  - đánh giá valid/test dùng bảng `full`;
  - báo kết quả riêng cho nhóm node bậc thấp và nhóm triple có node chưa thấy trong train.

---

## 10. Cách chạy lại

Chạy từ `/home/anhlq/Documents/2026-ltt`. `PY` là môi trường có transformers: `PY=/home/admin/miniconda3/envs/vllm/bin/python`.

```bash
# test (44 test)
HF_HUB_OFFLINE=1 $PY -m unittest discover -s tests/fuselinker_plus/embeddings -t .

# bước 1: bảng tên (ghi fp_names.json)
$PY -m fuselinker_plus.embeddings.names --data hetionet_aligned   # hoặc kegg50k / suppkg_v1

# bước 2: dựng lại suppkg_v1 (cần --overwrite nếu thư mục đã có dữ liệu)
$PY -m fuselinker_plus.embeddings.build_suppkg_v1 --overwrite

# bước 4 riêng: xem text mẫu và thống kê token
HF_HUB_OFFLINE=1 $PY -m fuselinker_plus.embeddings.verbalize --data hetionet_aligned --no_write

# bước 5–7: folds, text, encode, đặc trưng, manifest
HF_HUB_OFFLINE=1 $PY -m fuselinker_plus.embeddings.build \
    --data hetionet_aligned kegg50k suppkg_v1 --encoders pubmedbert bert flant5

# bước 8: kiểm tra (mã lỗi khác 0 nếu có assert fail; ghi fp_checks.json)
$PY -m fuselinker_plus.embeddings.checks --data suppkg_v1
```

Nạp vào FuseLinker gốc (môi trường `FuseLinker2026/.venv`, chạy trong `FuseLinker2026/fuselinker/`):

```bash
../.venv/bin/python task_node_mask/train_upgrade_base2.py --data hetionet_aligned \
    --text_embedding_file fp_name_pubmedbert_768.npy \
    --knowledge_embedding_file fp_graphtext_pubmedbert_768_full.npy \
    --model_state_file <đường dẫn checkpoint>
```

Thay `pubmedbert` bằng `bert` hoặc `flant5` để dùng encoder khác. Lưu ý: script này ghi lại `entity2index.pkl` trong thư mục dataset mỗi lần chạy. Nội dung ghi ra giống hệt file cũ, nên không ảnh hưởng gì.
