# Case study #5: bệnh hiếm mới (vắng mặt trong PrimeKG) → gene gây bệnh

Bản kế hoạch này đồng thời là **bản tiền đăng ký**. Nó được viết ngày 2026-12-04, **trước khi** FL++
được chạy trên bất kỳ truy vấn nào của case này. Các số đã biết trước khi viết chỉ gồm Pop và PhenoCopy
từ `research_notes/.../data_new_entities/out` (n3c). Mọi thay đổi sau ngày này phải ghi ở mục
"Nhật ký sửa đổi" cuối file, kèm lý do.

## 1. Câu hỏi thực tế

Một nhóm bác sĩ di truyền mô tả một **hội chứng mới**. Họ biết tên tạm gọi và danh sách triệu chứng
(các mã HPO, ví dụ "co giật", "chậm nói", "mắt xếch"), nhưng chưa biết gene nào gây bệnh. Câu hỏi đặt ra
là: trong 27,671 gene của PrimeKG, nên xem gene nào trước?

- **Truy vấn**: bệnh mới. Bệnh này **không phải node của PrimeKG**, nên mô hình chưa từng thấy nó.
- **Đáp án**: gene. Gene này là node đã có trong PrimeKG (bậc train trung vị 127).
- **Đáp án đúng** lấy từ GenCC, ở mức Definitive, Strong hoặc Moderate. GenCC theo giấy phép CC0 và được
  công bố **sau** PrimeKG.

Đây là phép thử trực tiếp cho niche duy nhất FL++ còn được cho là có: một node mới chỉ có text đi vào làm
truy vấn. Case #1 không chứng minh được niche này: nncopy đạt 0.411, cao hơn FL++ 0.271. Case #5 dùng
một tập sạch hơn và thực tế hơn.

## 2. Dữ liệu (đã có, cần đóng băng)

| nguồn | phiên bản | đường dẫn hiện tại | việc cần làm |
|---|---|---|---|
| GenCC submissions | 2026-11-29 | `research_notes/.../data_new_entities/dl_gencc/` | copy sang `external/`, ghi md5 |
| HPO `phenotype.hpoa` | 2026-09-02 | `.../dl_hpo/` | copy, ghi md5 |
| MONDO `mondo.obo` | 2026-12-01 | **scratchpad cũ (có thể bị xoá)** | copy **ngay** sang `external/` |
| HPO `hp.obo` | bản mới nhất | chưa có | tải về (dùng cho tên thuật ngữ và cây phả hệ) |
| PrimeKG | bản của dự án | `fuselinker_plus/raw/primekg/`, `FuseLinker2026/fuselinker/primekg/` | chỉ đọc |
| FL++ PrimeKG | `best_pubmedbert_rich/seed42_iter1b600/best.pt` | `fuselinker_plus/runs/primekg/` | chỉ đọc; **chỉ có seed 42** |
| KLaR PrimeKG | `KLaR_pubmedbert_E64_K4_seed42` | `klar/output/primekg/` | chỉ đọc |

### Tập truy vấn: dựng lại từ n3, có thêm kiểm tra

1. Lấy các bệnh MONDO còn hiệu lực, **không có trong PrimeKG**, có gene GenCC ở mức Def/Strong/Mod, và
   gene đó là node gene của PrimeKG. Tập này có 1,037 bệnh.
2. **Lọc rò rỉ, chặt hơn n3.** Loại bệnh nếu tên, từ đồng nghĩa hoặc định nghĩa của nó chứa đáp án dưới
   bất kỳ dạng nào sau đây:
   - ký hiệu gene;
   - **alias của gene trong NCBI**;
   - **tên đầy đủ của gene**.

   n3 mới chỉ kiểm tra ký hiệu gene.
3. Giữ bệnh có ≥3 thuật ngữ HPO và có ngày chú giải HPO đầu tiên ≥ 2021-07-01. Đến đây còn 519 bệnh /
   519 cặp. Con số này sẽ giảm thêm sau bước 2.
4. **Kiểm tra trùng lặp ẩn với PrimeKG.** Gắn cờ những bệnh có xref OMIM hoặc Orphanet đã nằm trong một
   node bệnh *gộp* của PrimeKG, hoặc có tên gần trùng với một node PrimeKG. Báo cáo kết quả hai lần: có và
   không có nhóm này.
5. **Tách theo thời gian.** Tách theo ngày chú giải HPO đầu tiên, và cố định việc tách ngay bây giờ:
   - **DEV**: 2021-07-01 đến 2022-12-31, khoảng 252 bệnh. Dùng để chọn siêu tham số, chọn biến thể và ra
     quyết định đi tiếp hay dừng.
   - **TEST**: từ 2023-01-01 trở đi, khoảng 267 bệnh. Chỉ chạy **một lần**, sau khi mọi lựa chọn đã cố định
     trên DEV.

## 3. FL++ nhận một bệnh mới như thế nào

Đọc mã `fuselinker_plus/model.py` cho thấy: node có bậc 0 bị ép `gamma_eff = 0` và `struct_emb·deg_conf = 0`.
Như vậy biểu diễn của node đó **chỉ đến từ name-text**, sau đó đi qua RGCN và PPR với self-loop. Đây chính là
cơ chế mà case #1 đã dùng cho node unseen. Thêm node mới cần ba việc:

- nối M hàng mới vào `name_table`, `graphtext_table`, `struct_emb` (đặt bằng 0), `has_deg` và `deg_conf`;
- tăng `num_nodes`;
- dựng lại `CompactRelationGraph` và PPR.

Có hai biến thể, đều được tiền đăng ký:

| biến thể | FL++ thấy gì | lý do |
|---|---|---|
| **A: chỉ text** | node cô lập; name-text = hồ sơ bệnh | đúng kịch bản "node mới chỉ có text" |
| **B: text + cạnh triệu chứng** | A, cộng các cạnh `disease_phenotype_positive` tới những node phenotype HPO đã có trong PrimeKG (trung vị 18 cạnh/bệnh); graph-text dựng bằng đúng `verbalize_rich` | thực tế nhất: bác sĩ *có* danh sách triệu chứng, và KG đã có sẵn loại quan hệ này |

Với biến thể B, **mọi baseline đồ thị cũng được dùng đúng các cạnh này**, để hai bên so sánh công bằng.

**Hồ sơ text** viết theo đúng khuôn của hồ sơ bệnh trong PrimeKG (`Disease: … Definition: … Symptoms: …`):

- **T1**: tên bệnh, cộng định nghĩa MONDO nếu có. Chỉ 10/519 bệnh có định nghĩa.
- **T2**: T1, cộng `Symptoms:` chứa tên các thuật ngữ HPO, sắp theo tần suất.

T1 hay T2 sẽ được chọn trên DEV. Vectơ được mã hoá bằng PubMedBERT, qua đúng pipeline
`fuselinker_plus/embeddings/encode.py`.

**Kiểm tra bắt buộc trước khi đọc số.** Sau khi thêm M node ở biến thể A, MRR c4 và c2 của PrimeKG phải
**giữ nguyên** so với `case-study/primekg/out/step0.csv` (|Δ| ≤ 0.0002). Với biến thể B, báo cáo mức trôi.

## 4. Baseline (bắt buộc theo bài học của case #3 và #4)

| tên | ý tưởng | dùng thông tin gì |
|---|---|---|
| Pop | bậc `disease_protein` của gene trong train | không |
| PhenoCopy | Jaccard HPO, khớp mã chính xác, với các bệnh trong train → gene của chúng (đã có trong n3c) | HPO |
| PhenoCopy-prop | như trên, nhưng lan truyền theo cây HPO kèm trọng số IC (giống Resnik/Phenodigm) | HPO và cây HPO |
| **nncopy** | chép gene của k bệnh train gần nhất theo cosine name-text; k chọn trên DEV | text |
| **SiblingCopy** | chép gene của bệnh PrimeKG cùng "gốc tên" trong một dãy đánh số (vd. "spermatogenic failure N"; 222/519 bệnh thuộc dạng này) | tên |
| ParentCopy | chép gene của bệnh tổ tiên MONDO có trong PrimeKG (trúng 36/519) | cây MONDO |
| PPR | Personalized PageRank từ các node phenotype của bệnh; α chọn trên DEV | đồ thị và HPO |
| **DWPC / metapath** | D–P–D–G, D–P–G (`phenotype_protein`), D–P–P–D–G, damping chọn trên DEV; thêm một LR trên các DWPC, fit trên DEV | đồ thị và HPO |
| Text-only | cosine giữa hồ sơ bệnh và hồ sơ gene | text |
| KLaR+NN | thay z của bệnh mới bằng z của bệnh train gần nhất về tên (cách đã dùng ở case #1) | text |
| Ensemble | trung bình hạng của ba baseline mạnh nhất trên DEV | — |

Mọi baseline thưa được **tie-break theo Pop**, như ở #4. Bỏ tie-break sẽ làm baseline yếu đi một cách giả
tạo.

**Tuỳ chọn (chỉ làm nếu kết quả là GO):** Phen2Gene hoặc một bộ chấm kiểu Exomiser dựng trên
`genes_to_phenotype` của HPO **phát hành ≤ 2021-06**. Bản HPO mới đã chứa sẵn đáp án, nên không được dùng.

## 5. Chỉ số và thống kê

- **Hạng filtered** trên toàn bộ 27,671 gene, tức ràng buộc theo kiểu node. Cùng quy ước với `cs1_common.rank_queries`.
- Các chỉ số: MRR, H@10, **H@100** (độ dài danh sách một phòng lab thực sự xem xét) và H@500.
- **Bootstrap ghép cặp** 2,000 lần, lấy mẫu lại theo bệnh. Tính Δ của FL++ so với *từng* baseline.
- **Đối chứng âm khớp bậc.** Với mỗi cặp đúng, lấy 10 gene sai có cùng bin bậc `disease_protein`, rồi tính
  AUROC. Đây là phép đo đã quyết định kết quả ở case #4.
- **Phân tầng tiền đăng ký:**
  - gene đáp án có hay không có cạnh `disease_protein` trong train (213/519 cặp *không có*);
  - bệnh có hay không thuộc một dãy đánh số;
  - số HPO ≤ 10 so với > 10;
  - năm 2023 so với ≥2024.
- Đo thêm tỉ lệ top-10 bị chiếm bởi 20 gene bậc cao nhất, để kiểm tra mô hình có phải chỉ đoán gene hub hay không.

## 6. Tiêu chí thành công (cố định từ bây giờ)

**Cổng đi tiếp hay dừng (trên DEV, khoảng một ngày làm việc):**

- **GO** nếu biến thể FL++ tốt nhất có MRR **và** H@100 trên DEV ≥ baseline mạnh nhất (ước lượng điểm).
- Nếu không, ghi nhận kết quả âm, vẫn chạy TEST một lần để lưu hồ sơ, và **không** đầu tư thêm (không train
  seed mới, không dựng Phen2Gene-2021).

**Thành công trên TEST** đòi hỏi cả ba điều kiện:

- **(a)** Với biến thể và hồ sơ text đã chọn trên DEV, ΔMRR của FL++ so với baseline mạnh nhất có CI95 nằm
  hoàn toàn trên 0. Baseline mạnh nhất cũng được chọn trên DEV, gồm cả Ensemble.
- **(b)** ΔH@100 so với baseline đó lớn hơn 0, CI95 nằm trên 0.
- **(c)** AUROC khớp bậc của FL++ cao hơn mọi baseline và CI95 nằm trên 0.5.

Nếu (a) và (b) đạt nhưng (c) trượt, kết luận là "thắng nhờ bậc", không phải thành công.

## 7. Các bước và thời gian ước tính

| bước | việc | ra | ước tính |
|---|---|---|---|
| S0 | đóng băng đầu vào (copy MONDO khỏi scratchpad, tải `hp.obo`, ghi md5) | `external/`, `out/s0_inputs.json` | 0.5 h |
| S1 | dựng tập truy vấn, lọc rò rỉ mở rộng, cờ trùng lặp, tách DEV/TEST | `out/queries.tsv`, `out/s1_audit.md` | 1 h |
| S2 | hồ sơ T1/T2, mã hoá PubMedBERT; graph-text cho biến thể B | `emb/new_*.npy` | 1.5 h |
| S3 | chèn node vào FL++ (A, B), kiểm tra tái lập c4/c2, chấm điểm | `ranks/flpp_*.npz` | 2–3 h (GPU) |
| S4 | toàn bộ baseline mục 4, tune trên DEV | `ranks/*.npz` | 2–3 h |
| S5 | **cổng DEV** → quyết định GO hoặc NO-GO | `out/dev_gate.md` | 0.5 h |
| S6 | chạy TEST một lần, bootstrap, phân tầng, AUROC khớp bậc | `out/results_test.md` | 1 h |
| S7 | ví dụ minh hoạ (chỉ những ca FL++ đứng top-10 *và* mọi baseline > 100) và báo cáo tiếng Việt cho người ngoài ngành | `reports/Case study #5 — kết quả.md` | 1–2 h |
| (S8) | *nếu GO:* train FL++ PrimeKG seed 43/44; dựng Phen2Gene-2021; đóng băng xếp hạng trên các cặp GenCC "Limited" để chấm lại năm 2027 | — | 1–2 ngày |

Từ S0 đến S7 mất khoảng 1.5 ngày. Python dùng `FuseLinker2026/.venv/bin/python`.

## 8. Rủi ro đã biết

- **Chỉ có một seed**, nên CI chỉ phản ánh độ biến thiên theo truy vấn, chưa phản ánh độ biến thiên khi train.
- **Lệch phân phối text.** Hồ sơ bệnh trong PrimeKG lấy từ Mayo/Orphanet, còn T2 dùng danh sách HPO. Đây là
  lý do có hai biến thể T1/T2 và chọn giữa chúng trên DEV.
- Biến thể B thêm cạnh vào node phenotype, nên biểu diễn của node cũ trôi nhẹ. Cả M bệnh mới được chèn
  cùng lúc; với 30 bệnh của DEV, kết quả sẽ được đối chiếu với cách chèn từng bệnh một.
- **`phenotype_protein`** trong PrimeKG đến từ chú giải gene của HPO. Nếu một chú giải trước 2021 đã gắn
  triệu chứng với gene đáp án, metapath D–P–G sẽ bắt được. Điều đó là hợp lệ, nhưng phải báo cáo riêng.
- Bộ mã hoá PubMedBERT (dữ liệu tới khoảng 2020) không thể đã học các liên kết gene–bệnh từ 2023 trở đi.

## Nhật ký sửa đổi
- 2026-12-04: bản đầu.
- 2026-12-04 (S1, trước khi chạy FL++): bộ lọc rò rỉ mở rộng loại thêm 138 bệnh, phần lớn vì từ đồng nghĩa viết tắt
  (ví dụ "BBS20") cũng là alias của gene trong HGNC/NCBI. Tập còn lại: **DEV 123 / TEST 261**, thay vì ~252 / ~267.
  4 bệnh TEST bị gắn cờ: 3 ca tên HPO nêu đúng protein đáp án (THPO, AMT, APOA1) và 1 ca trùng với node PrimeKG
  (MONDO:800448). Cả 4 **bị loại khỏi phân tích chính** và chỉ dùng trong phân tích độ nhạy.
- 2026-12-04 (S4, **sau** khi đã thấy số DEV): sửa lỗi SiblingCopy. PrimeKG gộp các bệnh cùng dãy đánh số vào một node
  mang đúng tên gốc, nên baseline giờ khớp cả tên đó. Độ phủ tăng từ 1/384 lên 78/384. Lần sửa này chỉ làm baseline mạnh
  hơn; DEV MRR của nó tăng từ 0.0010 lên 0.0015 và quyết định cổng không đổi.
- 2026-12-04 (S5): **cổng DEV = NO-GO**. Xem `out/dev_gate.md`.
