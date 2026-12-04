# Kế hoạch tạo 2 embedding đầu vào (text embedding + graph embedding) cho FuseLinker+

*Bản sửa 2026-11-13. Thay bản 2026-11-08 (tên node + text-đồ thị). Thiết kế chi tiết các trường dữ liệu và mẫu câu nằm trong `plan/mo_ta_chi_tiet_2_loai_embedding_va_truong_du_lieu.md`; kế hoạch này nói làm thế nào, theo thứ tự nào, và kiểm tra ra sao.*

## Context

FuseLinker nhận hai bảng embedding đầu vào cho mỗi node:
- ô **text** (`--text_embedding_file`);
- ô **domain / knowledge** (`--knowledge_embedding_file`), trước đây là Poincaré.

Bản kế hoạch trước điền hai ô đó bằng (1) embedding **tên node** ngắn và (2) embedding **text-đồ thị** không chứa tên node, top-5 hàng xóm theo bậc, không ghi số cạnh. Kết quả đo (C4, 2026-11-08) cho thấy hai vấn đề: tên ngắn quá nghèo thông tin (AUC matched-negative chỉ 0.52–0.58), và text-đồ thị bị trùng lặp nặng (Kegg50k 51% node có text giống hệt nhau; node bậc 0 cùng một câu "No known connections" nên trùng vector 100%).

Bản này thay hai ô bằng hai embedding mới:

| Ô của FuseLinker | Bản cũ | **Bản mới** |
|---|---|---|
| text | tên node ngắn (`fp_name_pubmedbert_768.npy`) | **Text embedding** = hồ sơ thực thể nội tại (Bên 1, `fp_name_rich_pubmedbert_768.npy`) |
| domain / knowledge | text-đồ thị bản cũ (`fp_graphtext_pubmedbert_768_*.npy`) | **Graph embedding** = text ngữ cảnh đồ thị có mỏ neo định danh (Bên 2, `fp_graphtext_rich_pubmedbert_768_*.npy`) |

Poincaré vẫn **bỏ hẳn** (không tạo, không dùng, kể cả baseline).

## Thay đổi so với bản trước

| Mục | Bản 2026-11-08 | Bản này |
|---|---|---|
| Text embedding | 1 tên ngắn ("PLCE1 (phospholipase C epsilon 1)") | hồ sơ nhiều trường theo loại node: tên, đồng nghĩa, biotype, vị trí NST, tên sản phẩm, tên biệt dược, nhóm/loại ngữ nghĩa UMLS… **Không dùng cạnh** |
| Graph text: tên chính node | **không** có | **có**, ở câu mở đầu (anchor identity) |
| Graph text: số cạnh | không ghi | **ghi** n_r cho từng (quan hệ, chiều), và bậc / bậc vào / bậc ra / vai trò mạng ở câu mở đầu |
| Chọn hàng xóm | top-5 bậc cao nhất | **lai**: 2 hub (bậc cao nhất) + 3 đặc thù (specificity = 1/log(2+deg), tức bậc thấp nhất) |
| Node bậc 1 | chỉ tên hàng xóm | giữ nguyên, **không** thêm 2-hop (quyết định 2026-11-13, dẫn chứng ở điểm 3) |
| Node bậc 0 | "<Loại>. No known connections." | câu mở đầu có tên + loại → không còn trùng vector |
| Những gì giữ nguyên | encoder PubMedBERT mean-pool 768; gộp đoạn w_r = log(1 + n_r); 3 fold out-of-fold; thứ tự node; `suppkg_v1`; đặc trưng số; bảng cụm từ quan hệ | |

## Quyết định đã chốt

| Mục | Quyết định |
|---|---|
| Dataset đợt này | Kegg50k, `hetionet_aligned`, `suppkg_v1`. ADInt để đợt sau |
| Encoder | PubMedBERT (`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`, revision `e1354b7…`), mean-pool có mask, L2, 768 chiều |
| Text embedding (Bên 1) | chỉ thông tin nội tại của node, lấy từ `fuselinker_plus/raw/`. **Không có thông tin cạnh của bất kỳ split nào** |
| Graph embedding (Bên 2) | mỗi node = 1 đoạn mở đầu (tên, loại, bậc, vai trò) + mỗi (quan hệ, chiều) một đoạn; chỉ dựng từ cạnh của đồ thị được đưa vào (train, hoặc train trừ fold k) |
| Gộp đoạn | trung bình có trọng số w = log(1 + n_r); đoạn mở đầu có w = log(1 + max(1, bậc)) |
| Chống rò rỉ | 3 fold out-of-fold trên cạnh train, chia theo cặp node (`fp_folds.tsv`, seed 42; đã xác minh md5 trùng bản 2026-11-08) |
| SuppKG | dùng `suppkg_v1/` đã dựng (C2 đã duyệt), không đụng `suppkg/` |

## Điểm cần bạn quyết (trước C1')

Đây là những chỗ tài liệu thiết kế ghi một trường, nhưng dữ liệu thực tế không có hoặc có rủi ro. Mặc định tôi đề xuất được in đậm.

1. **Trường không có nguồn.** Các nguồn trong `plan/nguon_du_lieu_bo_sung_node.md` chính là các file đang có trong `raw/`. Độ phủ đo trên node thật ngày 2026-11-13:

   | Dataset · loại (số node) | Trường **có** nguồn (độ phủ) | Trường trong mẫu câu **không** có nguồn |
   |---|---|---|
   | Kegg50k · Gene (8,881) | description 99.6%, Synonyms 94.1%, type_of_gene 99.6%, map_location 99.1%, Other_designations 98.8% | — |
   | Hetionet · Gene (18,270) | description 99.7%, Synonyms 88.9%, type_of_gene 99.7%, map_location 99.7%, Other_designations 99.6% | — |
   | Kegg50k · Drug (4,670) | tên chính 100%; có ≥ 2 tên 61.1%; có tên biệt dược `(TN)` 57.2% | nhóm dược lý, nhóm ngữ nghĩa |
   | Kegg50k · Disease (1,873) | tên chính 99.8%; có tên đồng nghĩa 26.9% | nhóm UMLS, semantic type, định nghĩa |
   | Kegg50k · Pathway (329), Network (448) | tên | nhóm chu trình ("Cellular Process…") |
   | Hetionet · Compound (1,524), Disease (136) | **chỉ tên** | mọi trường khác |
   | SuppKG v1 (38,915) | tên ưu tiên (`cui2name`) 97.5%; semtype và semantic group 100%; tree number và định nghĩa của semtype 100% | 3–5 từ đồng nghĩa: `supp_kg.json` chỉ có **đúng 1 term mỗi node**, nên tối đa có 2 tên (term + tên `cui2name`) |

   Thêm một lưu ý: "Definition" trong `SRDEF` là định nghĩa của **semantic type**, không phải của thực thể. Mọi node cùng type có cùng câu này, nên nó chỉ lặp lại type, làm câu dài thêm (SuppKG có 294 chuỗi bị cắt).
   Code hiện tại còn thêm các câu cố định theo loại ("Category: Pharmacological substance.", "Category: Pathological condition.", …). Các câu này giống nhau cho mọi node cùng loại nên không thêm thông tin.

   **Khảo sát nguồn bổ sung (2026-11-13):** xem `plan/ho_so_node_nguon_va_ro_ri.md`. Đã đo 8 nguồn (KEGG flat file, HGNC, UniProt, Disease Ontology, dhimmel/drugbank, Pharmacologic Class của Hetionet, NCI Thesaurus, MedGen) theo độ phủ và mức lộ cạnh, cho từng loại node. Mỗi trường được xếp vào nhóm CẤM / TRÁNH / DÙNG.
   **Đề xuất:** chỉ đưa trường nhóm DÙNG vào hồ sơ (mẫu ở mục 4 của tài liệu). Bỏ các câu Category cố định và Definition của semtype. Không viết tay, không dùng LLM. *(Chờ bạn chốt.)*
2. **Đồng nghĩa gen chứa ký hiệu bệnh.** Ví dụ alias của POU4F3 là `DFNA15, DFNA42, DFNA52`, tức locus điếc di truyền. Như vậy quan hệ gen–bệnh lọt vào Bên 1 qua tri thức bên ngoài.
   Đo nhanh ngày 2026-11-13 (tên đầu kia xuất hiện nguyên văn trong hồ sơ): Hetionet 0.12%, Kegg50k 1.0% (ví dụ Insulin → INSR "insulin receptor", đã có từ bản tên cũ), SuppKG 1.05% (phần lớn khớp nhầm từ chung). Phép khớp chữ không bắt được kiểu `DFNA15` ↔ "hearing loss".
   **✔ Đã chốt (2026-11-13): A.** Giữ nguyên tên đồng nghĩa, báo cáo con số trong R5.
3. **✔ Đã chốt (2026-11-13): KHÔNG làm 2-hop.** Dẫn chứng trên train full (node bậc 1, gom theo hàng xóm duy nhất của chúng):

   | Dataset | Node bậc 1 | Cùng chung hàng xóm với ≥ 1 node bậc 1 khác | Trong nhóm ≥ 100 node | Nhóm lớn nhất |
   |---|---|---|---|---|
   | Kegg50k | 5,453 (33.7%) | 83.2% | 12.5% | 409 gen → Olfactory transduction; 157 → MicroRNAs in cancer; 117 → Ribosome |
   | Hetionet | 1,320 (6.6%) | 58.0% | 13.7% | 181 gen → UBC (GiG); 41 → azoospermia; 33 → APP |
   | SuppKG v1 | 12,298 (31.6%) | 70.4% | 4.8% | 284 → "*^patient"; 188 → "disease"; 115 → "extract"; 94 → "water" |

   Trong mỗi nhóm, ngữ cảnh 2-hop **giống hệt nhau** cho mọi node, nên không giúp phân biệt chúng. Với node bậc 1 đứng một mình, 2-hop chỉ mô tả hàng xóm, mà tên hàng xóm đã có trong text, và GNN ở giai đoạn sau tự lan truyền thông tin nhiều bước.
4. **Tên chính node trong graph text** làm hai view gần nhau hơn (xem hiện trạng bên dưới: cosine giữa Bên 1 và Bên 2 trung bình 0.986).
   **✔ Đã chốt (2026-11-13): A — giữ tên chính node trong câu mở đầu.** Không dựng biến thể không tên.

## Hiện trạng (kiểm tra 2026-11-13)

Đã có bản cài đặt đầu tiên của bản mới: `names_rich.py`, `verbalize_rich.py`, `build_rich.py`, `checks_rich.py`, chạy lúc 04:17–04:26 hôm nay cho cả 3 dataset. Các file output đều có, đúng kích thước, không NaN, không trùng vector.

Những chỗ chưa đạt, cần sửa trong các bước bên dưới:

| # | Vấn đề | Mức độ |
|---|---|---|
| a | `checks_rich.py` ghi `"leakage_check": "PASSED"` **cứng**, không kiểm tra gì. Phải dùng lại phép kiểm tra thật của `checks.py` (không cặp valid/test nào trong text full; không cặp fold k nào trong text fold k) | nghiêm trọng |
| b | Các file bản cũ (`fp_name_pubmedbert_768.npy`, `fp_graphtext_pubmedbert_768_*.npy`, `fp_graphfeat_*.npy`) **đã biến mất** khỏi cả 3 thư mục dataset, trái quy tắc "chỉ thêm, không ghi đè". Cần tạo lại để làm đối chứng | cao |
| d | Chưa có unit test nào cho các module `*_rich` | trung bình |
| e | Cosine Bên 1 ↔ Bên 2 trung bình 0.986 (std 0.004). Một phần do PubMedBERT mean-pool vốn bất đẳng hướng, nhưng chưa đo sau khi trừ vector trung bình, và chưa đo AUC từng view như C4 | cần đo |
| f | SuppKG có 294 chuỗi bị cắt ở 128 token (Kegg 2, Hetionet 1) | thấp |
| g | Hồ sơ thuốc / bệnh / pathway có câu "Category: …" cố định theo loại; SuppKG có Definition của semtype (giống nhau trong cùng type) | trung bình |
| h | `/code-review` 2026-11-13: thứ tự hàng xóm không cố định khi n_r ≤ 5 (lặp theo set, đổi theo hash seed); `--k` < 2 chọn sai; `build_rich` ghi lại `fp_folds.tsv` và dùng lại `fp_names_rich.json` cũ mà không kiểm tra; nhãn thuốc chỉ bỏ được 1 tag (D02283 "Iomazenil (123I)", "Olprinone hydrochloride hydrate (JAN)"); thiếu SRDEF / SemGroups thì im lặng gán "Entity"; manifest thiếu md5 và tham số; code trùng lặp với `verbalize.py` | cao |

## Vị trí code và dữ liệu

- **Code:** `fuselinker_plus/embeddings/`. **Test:** `tests/fuselinker_plus/embeddings/`. Chạy unittest bằng `python -m unittest discover -s tests/fuselinker_plus/embeddings -t .` (chưa cài pytest).
- **Raw (chỉ đọc):** `fuselinker_plus/raw/{kegg,ncbi,hetionet,suppkg_v1,adint,umls_semtypes}/`, có `MD5SUMS`.
- **Output** trong thư mục dataset, chỉ thêm file, tiền tố `fp_`:

| File | Nội dung |
|---|---|
| `fp_names_rich.json` | mỗi node: `name` (ngắn, dùng khi làm hàng xóm), `profile` (hồ sơ Bên 1), `type`, `source`, `no_name`, và **mới:** `fields` (trường nào lấy từ nguồn nào) |
| `fp_name_rich_pubmedbert_768.npy` | **text embedding** → `--text_embedding_file` |
| `fp_graphtext_rich_pubmedbert_768_{full,fold0,fold1,fold2}.npy` | **graph embedding** → `--knowledge_embedding_file` |
| `fp_graphfeat_rich_{full,fold0,fold1,fold2}.npy` | đặc trưng số (như cũ) |
| `fp_texts_rich_{full,fold0,fold1,fold2}.jsonl` | text từng đoạn + trọng số, để đọc lại |
| `fp_manifest_rich.json`, `fp_checks_rich.json` | nguồn, md5, tham số; kết quả kiểm tra |
| `fp_folds.tsv` | dùng chung với bản cũ, không đổi |

- **Môi trường:** `/home/admin/miniconda3/envs/vllm/bin/python` với `HF_HUB_DISABLE_XET=1`. Cache vector md5 ở `fuselinker_plus/cache/pubmedbert_768`.

### Thứ tự hàng (không đổi)

Code train nối train → valid → test và gán chỉ số theo lần xuất hiện đầu tiên (`common/data_loader.py:16-35`). Mọi `.npy` theo đúng `node_order(dataset)` trong `common.py`; assert bằng `entity2index.pkl` của Kegg50k và `hetionet_aligned`.

## Các bước

### R0. Khôi phục bản cũ làm đối chứng
- Chạy lại `build.py` (bản 2026-11-08) cho 3 dataset. Toàn bộ vector đã nằm trong cache md5, nên mỗi bộ chỉ mất khoảng 1 phút.
- So md5 với `fp_manifest.json` cũ để chắc chắn tạo lại đúng y bản cũ.
- Sửa `build_rich.py` để không bao giờ xoá hay ghi đè file không có hậu tố `_rich`.

### R1. Text embedding — Bên 1 (`names_rich.py`)
Mỗi loại node có một template. Chỉ điền trường có thật trong `raw/`, thiếu thì bỏ cả cụm (không để "Synonyms: ." rỗng).

| Loại | Nguồn | Trường dùng |
|---|---|---|
| Gene (Kegg, Hetionet) | NCBI `gene_info` (+ `hsa.tsv`, `gene_history.gz`); *đề xuất thêm:* HGNC, UniProt, KEGG gene `MOTIF` / `ORTHOLOGY` | Symbol, description, Synonyms (tối đa 5), type_of_gene, map_location, Other_designations (tối đa 2); *thêm:* HGNC locus_type + gene_group, họ protein, miền Pfam, vị trí trong tế bào. **Cấm** KEGG PATHWAY / BRITE / DISEASE / DRUG_TARGET / NETWORK; **tránh** UniProt FUNCTION và keywords |
| Drug (Kegg50k) | `kegg/drug.tsv`; *đề xuất thêm:* KEGG DRUG flat file | tên chính sạch hết tag + tối đa 4 tên phụ; "brand name"; *thêm:* ATC **cấp 1**. **Cấm** TARGET / EFFICACY / PATHWAY / DISEASE / BRITE; **tránh** CLASS, COMMENT, ATC cấp ≥ 2 |
| Compound (Hetionet) | `nodes.tsv`; *đề xuất thêm:* dhimmel/drugbank + cây ATC KEGG | tên; *thêm:* type, groups, ATC cấp 1. **Tránh** description, categories, Pharmacologic Class |
| Disease (Kegg50k) | `kegg/disease.tsv`; *đề xuất thêm:* KEGG DISEASE flat file | tên + tối đa 3 tên đồng nghĩa; *thêm:* CATEGORY, nhánh ICD-11, SUBGROUP / SUPERGRP. **Cấm** GENE / DRUG / PATHWAY / NETWORK; **tránh** DESCRIPTION |
| Disease (Hetionet) | `nodes.tsv`; *đề xuất thêm:* Disease Ontology | tên; *thêm:* synonyms, is_a, definition |
| Pathway / Network (Kegg50k) | `kegg/pathway_*.tsv`, `network.tsv`; *đề xuất thêm:* KEGG flat file | tên; *thêm:* pathway CLASS, network TYPE. **Cấm** network CLASS / DEFINITION; **tránh** pathway DESCRIPTION |
| SuppKG v1 | `supp_kg.json`, `cui2name.json`, `SemGroups.txt`, `SRDEF`; *đề xuất thêm:* NCI Thesaurus, MedGen; UMLS khi có licence | tên ưu tiên; term gốc nếu khác; semantic group + type; *thêm:* synonyms, lớp cha, definition (NCIt / MedGen, phủ 32.7%). **Không** thêm Definition của semtype; **cấm** NCIt P302 |

Không thêm câu "Category" cố định theo loại: loại node đã có ở đầu câu.

Quy tắc chung:
- Nguồn mới chép vào `raw/<nguồn>/` kèm md5, và bổ sung vào `plan/nguon_du_lieu_bo_sung_node.md`.
- Bước R5 thêm phép **ablation từng trường**: AUC theo từng quan hệ khi có và khi bỏ trường đó, để bắt rò rỉ theo nghĩa mà so khớp chữ không thấy.
- Hồ sơ ≤ 128 token PubMedBERT. Nếu dài hơn thì cắt theo **thứ tự ưu tiên trường** (bỏ Other_designations trước, rồi bớt synonyms), không để tokenizer cắt mù.
- Ghi `fields` cho từng node để thống kê độ phủ từng trường.
- Áp dụng điểm quyết định 1 và 2.

→ **Điểm duyệt C1':** bảng độ phủ từng trường theo loại × dataset, 30 hồ sơ mẫu mỗi bộ, phân bố độ dài token, danh sách trường đã bỏ vì không có nguồn.

### R2. Graph embedding — Bên 2 (`verbalize_rich.py`)
Hàm thuần, nhận danh sách cạnh của **một** đồ thị (train hoặc train trừ fold k). Mọi số liệu (bậc, n_r, hub) đều tính trên chính đồ thị đó.

1. Bỏ trùng, bỏ self-loop, gom quan hệ đối xứng (như bản cũ). Bậc = số triple duy nhất.
2. **Đoạn mở đầu (anchor):**
   `Graph Context: Node '<name>' (<type>) has <d> connections (in: a, out: b, role: <leaf|sparse|moderate|hub>).`
   Bậc 0 → `... is an isolated entity with 0 connections in the training network.`
3. **Mỗi (quan hệ, chiều)** một đoạn:
   `<type>. <cụm quan hệ> (<n_r> connections): <đặc thù 1..3>; general hubs: <hub 1..2>.`
   - n_r ≤ 5: liệt kê hết, không chia nhóm.
   - n_r > 5: 2 hub = bậc cao nhất; 3 đặc thù = bậc thấp nhất trong phần còn lại. Bằng bậc thì xếp theo chỉ số node.
   - Bỏ hàng xóm trùng tên với chính node (như bản cũ).
4. Không thêm ngữ cảnh 2-hop (điểm 3).
5. Xuất `[(đoạn, trọng số)]` và ghi `fp_texts_rich_<version>.jsonl` cho cả 4 bản (để kiểm tra rò rỉ trên file thật).

→ **Điểm duyệt C3':** 20 node mẫu mỗi bộ (đủ các nhóm bậc 0 / 1 / 2–5 / 6–50 / >50), thống kê token, tỉ lệ text trùng nhau (so với 51% của bản cũ ở Kegg50k).

### R3. Encode (`build_rich.py` + `encode.py`)
- Gom chuỗi duy nhất của hồ sơ + mọi đoạn của 4 bản, encode một lần (fp16, batch 512, max_len 128, cache md5).
- Bên 1: 1 chuỗi / node → L2.
- Bên 2: gộp đoạn với trọng số ở trên → L2.
- Ghi số chuỗi bị cắt vào manifest; mục tiêu là 0 cho Bên 1.

### R4. Đặc trưng số và out-of-fold
Giữ nguyên `features.py` và `folds.py`. `no_train_edges` trong bản fold k lấy từ chính cạnh của bản đó (lỗi rò rỉ đã sửa ngày 2026-11-08, phải giữ).

### R5. Kiểm tra (`checks_rich.py` + `tests/`)
**Unit test mới** (`test_names_rich.py`, `test_verbalize_rich.py`) trên đồ thị nhỏ tự tạo:
- chọn 2 hub + 3 đặc thù đúng, và n_r ≤ 5 thì không chia nhóm;
- quan hệ đối xứng không in hai lần;
- bậc 0 thì có tên trong câu; hai node bậc 0 khác tên cho text khác nhau;
- text fold k không chứa cặp nào thuộc fold k; text full không chứa cặp nào của valid/test;
- hồ sơ Bên 1 không phụ thuộc vào danh sách cạnh (đổi cạnh thì hồ sơ không đổi);
- trường thiếu thì không sinh cụm rỗng.

**Kiểm tra trên dữ liệu thật:**
1. Hình dạng, NaN, chuẩn L2, thứ tự khớp `entity2index.pkl`; md5 các file khớp manifest.
2. **Rò rỉ thật** (thay cho chuỗi "PASSED" cứng): quét `fp_texts_rich_*.jsonl`, với mỗi cạnh valid/test (và cạnh fold k cho bản fold k) kiểm tra tên đầu kia có nằm trong danh sách hàng xóm của node không. Phải bằng 0.
3. **Rò rỉ tri thức ở Bên 1:** tỉ lệ triple valid/test mà tên của node này xuất hiện nguyên văn trong hồ sơ của node kia. Chỉ báo cáo, quyết định theo điểm 2.
4. Trùng vector: số hàng trùng của Bên 1 và Bên 2, tách theo nhóm bậc.
5. Độ độc lập hai view: cosine Bên 1 ↔ Bên 2 **sau khi trừ vector trung bình**; CKA tuyến tính giữa hai ma trận (chỉ báo cáo).
6. **AUC như C4** (h → t, negative cùng loại + cùng nhóm bậc, trên valid+test; bản fold đo trên cạnh của chính fold đó), theo nhóm bậc, cho các đầu vào:
   - tên cũ, text-đồ thị cũ (từ R0);
   - Bên 1, Bên 2 full, Bên 2 fold;
   - nối Bên 1 ‖ Bên 2.

   Điều cần trả lời: hồ sơ giàu có hơn tên ngắn không; Bên 2 có hơn bản cũ không, nhất là nhóm bậc 0–2; và Bên 2 còn đóng góp gì khi đã có Bên 1.
7. Chênh lệch full vs fold trên cạnh train (như bản cũ) để xác nhận vẫn cần out-of-fold.

→ **Điểm duyệt C4':** bảng kết quả R5 cho 3 bộ, kèm so sánh với C4 cũ.

### R6 (đợt sau). ADInt
Như bước 9 bản cũ: quyết định split, tên từ `cui2name.json`, gen dạng số bổ sung trường NCBI, chạy lại R1–R5. Khoảng 155k node, cần ước lượng thời gian encode.

## Thứ tự thực hiện và điểm duyệt

| Bước | Nội dung | Kết thúc bằng |
|---|---|---|
| — | bạn trả lời 4 điểm quyết định | |
| R0 | khôi phục bản cũ | (không cần duyệt) |
| R1 | hồ sơ Bên 1 | **C1'** |
| R2 | graph text Bên 2 | **C3'** |
| R3–R5 | encode, đặc trưng, fold, kiểm tra thật, unit test | **C4'** |

Mỗi bước làm Hetionet trước (tên đủ, thứ tự đã khớp), rồi Kegg50k, rồi `suppkg_v1`.

Không sửa code train của FuseLinker trong kế hoạch này. Việc nạp bảng theo fold ở giai đoạn 2 là kế hoạch riêng.

## Cách xác minh tổng thể
- `python -m unittest discover -s tests/fuselinker_plus/embeddings -t .` pass hết, kể cả test cũ.
- `python -m fuselinker_plus.embeddings.checks_rich --data <dataset>`: mọi assert về thứ tự, md5 và rò rỉ phải pass, và rò rỉ phải được **tính ra** chứ không ghi cứng.
- Chạy thử FuseLinker gốc (`task_node_mask/train_upgrade_base2.py`, số iteration nhỏ) trên `hetionet_aligned` với `--text_embedding_file fp_name_rich_pubmedbert_768.npy --knowledge_embedding_file fp_graphtext_rich_pubmedbert_768_full.npy`. Mục đích chỉ là xác nhận file nạp được, đúng kích thước, không rơi về embedding ngẫu nhiên.
