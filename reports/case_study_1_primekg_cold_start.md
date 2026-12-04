# Case study #1 — PrimeKG cold-start: FuseLinker++ so với KLaR, FuseLinker gốc và 3 baseline

Ngày chạy: 2026-12-01. Code, rank và bảng: `case-study/primekg/` (scripts/, ranks/, out/). Excel: `case-study/primekg/out/case_study_1_primekg.xlsx` (mỗi bảng một sheet). Hình: `case-study/primekg/out/fig_mrr_by_degree.png`.

## Kết luận ngắn

Case study này **dùng được, nhưng phải đổi cách kể** so với `reports/Case study cho FuseLinker.md`.

1. **Bằng chứng tốt.** Ở c2, khi node mới là *query* và đáp án là node đã thấy, FL++ đạt MRR 0.271. Baseline mạnh nhất chỉ đạt 0.074 (popularity), còn KLaR + NN-text đạt 0.072. Cả ba encoder đều cho kết quả này.
   - Lợi thế vẫn còn trên tập con "sạch", tức các query mà tên đáp án không chung từ nào với query và không nằm trong hồ sơ text của query: FL++ − Popularity = **+0.089**, CI95 [0.072, 0.105].
   - Lợi thế không chỉ nằm ở các quan hệ ontology.
2. **Hướng ngược lại thất bại.** Khi đáp án là node mới, FL++ chỉ đạt MRR 0.011, trong khi baseline chỉ-text đạt 0.078. Ở c3 (cả hai đầu đều mới): chỉ-text 0.216, FL++ 0.080. Nên không được viết "FL++ giải quyết cold-start" một cách chung chung.
3. **Câu chuyện thuốc–bệnh (Sebelipase, Racecadotril…) không đứng được như một phát hiện.**
   - Hồ sơ text của thuốc chứa sẵn trường *Indication/Description* của DrugBank. Ví dụ: Sebelipase alfa "indicated for … Lysosomal Acid Lipase (LAL) deficiency"; Clobutinol "may prolong the QT interval".
   - Trong 29 dự đoán "mới" ở top-10 của FL++, chỉ 1 có bằng chứng mạnh: Racecadotril → diarrheal disease. Nhưng đó chính là nhãn mà text đã nói sẵn.
4. **Hai con số reviewer sẽ thấy, phải báo:**
   - Trên toàn bộ subset 50k (c4), **popularity 0.212 > FL++ 0.196**, chủ yếu do `anatomy_protein_present`.
   - FuseLinker gốc (B0) gần như không học được trên PrimeKG: c4 = 0.067.

## 1. Thiết lập

| Thành phần | Chi tiết |
|---|---|
| Dữ liệu | PrimeKG, 129,375 node, 30 quan hệ, train/valid/test = 3,240,037 / 405,009 / 405,018. Có 7,268 node không có cạnh train (unseen). |
| Lát cắt | **c2** = triple test có đúng một đầu unseen: 4,038 triple, 8,076 query (2 chiều). **c3** = cả hai đầu unseen: 39 triple. Thêm subset 50k (`RandomState(42)`) để đối chiếu với bài. |
| Giao thức | **Chính**: full filtered trên toàn bộ 129,375 node, lọc train+valid+test, hoà tính nửa hạng (giống `evaluate.full_ranks`). **Phụ**: type-constrained, chỉ giữ ứng viên thuộc kiểu node từng làm đáp án của (r, chiều) trong train. |
| FL++ | `runs/primekg/best_<enc>_rich/seed42_iter1b600/best.pt`, 3 encoder |
| KLaR | `klar/output/primekg/KLaR_<enc>_E64_K4_seed42/best_model.pt`, 3 encoder |
| FuseLinker gốc (B0) | Train mới: R-GCN gốc, cùng hai đầu vào text rich, PubMedBERT, 40,000 bước × 250 cạnh lấy mẫu (công thức gốc), chọn checkpoint theo valid 25k. Mất 52 phút. |
| Popularity | Điểm = số lần node làm đáp án của (r, chiều) trong train |
| Chỉ text | cos(name_rich[q], name_rich[c]), bỏ qua quan hệ |
| KLaR + NN-text | Node unseen u nhận z của node seen cùng kiểu có cosine name_rich lớn nhất (kiểu Nadkarni). Đáp án seen: chỉ thay ở phía query. Đáp án unseen: thay cả ở phía ứng viên. |

Hai điểm lệch khỏi plan, cả hai đều không đổi ngữ nghĩa:

- **Forward R-GCN của B0 lúc eval.** Lớp `bdd` của DGL gom một khối trọng số cho *mỗi cạnh*, tức ~160 GB trên 6.5M cạnh, nên OOM cả GPU lẫn CPU. Tôi viết lại forward theo từng quan hệ (`train_b0_primekg.py`). Đã kiểm khớp DGL: sai lệch tối đa 3.6e-7. Phần train vẫn dùng nguyên code gốc.
- **KLaR + NN-text: chỉ thay phía query khi đáp án seen.** Nếu thay cả phía ứng viên, bản sao của node seen sẽ cạnh tranh với chính bản gốc. Khi đó c4 tụt từ 0.127 xuống 0.062, c2 tụt từ 0.043 xuống 0.041.

## 2. Bước 0: kiểm chứng checkpoint — ĐẠT

| Mô hình | Encoder | c4 tái tạo / đã báo | c2 tái tạo / đã báo |
|---|---|---|---|
| FL++ | PubMedBERT | 0.1958 / 0.1958 | 0.1407 / 0.1407 |
| FL++ | BERT | 0.1880 / 0.1880 | 0.1079 / 0.1079 |
| FL++ | FLAN-T5 | 0.1855 / 0.1855 | 0.1275 / 0.1275 |
| KLaR | PubMedBERT | 0.1273 / 0.1273 | 0.0106 / 0.0105 |
| KLaR | BERT | 0.1288 / 0.1286 | 0.0073 / 0.0073 |
| KLaR | FLAN-T5 | 0.1177 / 0.1178 | 0.0036 / 0.0035 |

- Sai lệch lớn nhất là 0.0002 (ngưỡng 0.002).
- Rank của `rank_queries` trùng hoàn toàn với `evaluate.full_ranks` (max diff = 0).
- Popularity được tính lại độc lập bằng numpy cho 300 query: 0 sai lệch.
- γ trung bình của node unseen = 0 (theo thiết kế `use_deg_gate`), nên không dùng γ làm bằng chứng.

## 3. T1 — MRR theo lát cắt (full filtered, PubMedBERT; Popularity không cần encoder)

| Lát cắt | n query | FL++ | B0 | KLaR | KLaR+NN | Chỉ text | Popularity |
|---|---:|---:|---:|---:|---:|---:|---:|
| c2 tổng | 8,076 | **0.141** | 0.002 | 0.010 | 0.043 | 0.074 | 0.037 |
| c2 · đáp án seen (query = node mới) | 4,038 | **0.271** | 0.004 | 0.020 | 0.072 | 0.070 | 0.074 |
| c2 · đáp án unseen (đáp án = node mới) | 4,038 | 0.011 | 0.000 | 0.000 | 0.014 | **0.078** | 0.000 |
| c2 · ontology | 6,566 | **0.150** | 0.000 | 0.010 | 0.045 | 0.091 | 0.039 |
| c2 · sinh–dược | 718 | **0.061** | 0.001 | 0.001 | 0.016 | 0.000 | 0.007 |
| c2 · sinh–dược · đáp án seen | 359 | **0.116** | 0.002 | 0.001 | 0.030 | 0.000 | 0.015 |
| c2 · còn lại | 792 | **0.142** | 0.018 | 0.022 | 0.052 | 0.001 | 0.047 |
| c2 · đáp án seen · **sạch** | 1,789 | **0.231** | 0.008 | 0.022 | 0.078 | 0.005 | 0.141 |
| c2 · đáp án seen · mọi từ của tên đáp án có trong hồ sơ query | 1,025 | **0.321** | 0.001 | 0.016 | 0.076 | 0.163 | 0.006 |
| c3 | 78 | 0.080 | 0.006 | 0.000 | 0.016 | **0.216** | 0.000 |
| c2 trong subset 50k (đối chiếu bài) | 970 | **0.141** | 0.003 | 0.011 | 0.041 | 0.077 | 0.036 |
| c4 subset 50k | 100,000 | 0.196 | 0.067 | 0.127 | 0.128 | 0.007 | **0.212** |

Định nghĩa các họ quan hệ:
- **Ontology** = anatomy/molfunc/bioprocess/phenotype/cellcomp/pathway/disease/exposure với chính nó.
- **Sinh–dược** = drug_protein, indication, contraindication, off-label, disease_protein, drug_drug.
- **"Sạch"** = tên đáp án không có từ nội dung nào chung với tên query, và không xuất hiện trong hồ sơ text của query.

Ba encoder cho cùng kết luận:

| | PubMedBERT | BERT | FLAN-T5 |
|---|---:|---:|---:|
| FL++ c2 · đáp án seen | 0.271 | 0.225 | 0.240 |
| KLaR+NN c2 · đáp án seen | 0.072 | 0.083 | 0.073 |
| FL++ trên tập "sạch" | 0.231 | 0.180 | 0.194 |

Type-constrained gần như không đổi gì: FL++ 0.142, chỉ-text 0.079. Nghĩa là các mô hình đã tự xếp đúng kiểu node.

**Paired bootstrap (1000 lần, FL++ PubMedBERT − mô hình khác, full):**

| So với | c2 tổng | c2 đáp án seen | c2 đáp án unseen | c2 seen · sạch |
|---|---|---|---|---|
| Popularity | +0.104 [0.098, 0.110] | +0.197 [0.187, 0.208] | +0.011 [0.010, 0.012] | **+0.089 [0.072, 0.105]** |
| Chỉ text | +0.067 [0.060, 0.073] | +0.201 [0.189, 0.212] | **−0.067 [−0.072, −0.063]** | +0.225 [0.210, 0.243] |
| KLaR + NN-text | +0.098 [0.092, 0.104] | +0.199 [0.188, 0.209] | **−0.003 [−0.005, −0.001]** | +0.153 [0.138, 0.167] |
| KLaR | +0.131 [0.125, 0.137] | +0.251 [0.240, 0.261] | +0.011 [0.010, 0.012] | +0.209 [0.194, 0.225] |
| B0 | +0.139 [0.133, 0.145] | +0.267 [0.256, 0.278] | +0.011 [0.010, 0.012] | +0.222 [0.206, 0.237] |

Với BERT và FLAN-T5, mọi hiệu ở cột "sạch" vẫn dương: so với Popularity là +0.039 và +0.053, CI không chứa 0.

Theo từng quan hệ (sheet `T1_by_relation`): với đáp án seen, FL++ thắng mọi baseline ở 21/24 quan hệ. Ví dụ `drug_protein` 0.112 (Pop 0.015, KLaR+NN 0.032, text 0.000) và `molfunc_molfunc` 0.384. FL++ chỉ thua ở `exposure_exposure` (12 query, Pop 0.215), `anatomy_protein_absent` (5 query) và `drug_drug` (3 query).

**Hình** `fig_mrr_by_degree.png`: MRR c2 theo bậc của đáp án.
- Plan chia "≤2"; tôi tách thành "0" và "1–2", vì 4,038/4,634 query trong "≤2" có bậc 0, tức chính là đáp án unseen.
- FL++ tăng dần: 0.011 → 0.143 → 0.271 → 0.302.
- Chỉ-text cao nhất ở bậc 1–2 (0.199), rồi giảm.
- Popularity chỉ có điểm ở bậc >10 (0.122).

![MRR theo bậc đáp án](../case-study/primekg/out/fig_mrr_by_degree.png)

**T4 — Jaccard@10 giữa top-10 của FL++ và Popularity** (trung bình trên c2): 0.064. FL++ không chỉ chép lại danh sách hub. Ngoại lệ là họ "còn lại" với đáp án seen: Jaccard 0.40, và ở đó FL++ gần với popularity hơn.

## 4. T2 — 12 triple thuốc–bệnh của c2 (rank full filtered, PubMedBERT)

| Thuốc | Quan hệ | Bệnh | deg(node seen) | FL++ | B0 | KLaR | KLaR+NN | Text | Pop |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Nifurtoinol | indication | urinary tract infection | 48 | **1** | 33,637 | 32,179 | 1,461 | 32,262 | 17 |
| Chlorhexidine* | off-label | denture stomatitis | 22 | **3** | 57,915 | 19,157 | 137 | 3,119 | 271 |
| Sebelipase alfa | indication | lysosomal lipid storage disorder | 24 | **9** | 2,625 | 47,114 | 1,323 | 4,639 | 1,063 |
| Almitrine | indication | COPD, severe early onset | 91 | **13** | 1,821 | 23,851 | 211 | 2,531 | 444 |
| Colestilan chloride | indication | hyperlipidemia | 71 | **21** | 2,002 | 54,914 | 597 | 33,022 | 204 |
| Sebelipase alfa | indication | lysosomal acid lipase deficiency ⚠ | 39 | 39 | 66,067 | 26,179 | 1,000 | **26** | 65,326 |
| Sebelipase alfa | indication | Wolman disease | 33 | **39** | 1,825 | 10,118 | 1,186 | 3,158 | 65,326 |
| Quinidine* | contraindication | obsolete left bundle branch block | 2083 | **43** | 1,174 | 6,624 | 956 | 2,770 | 496 |
| Clobutinol | contraindication | long QT syndrome ⚠ | 141 | 112 | 1,656 | 21,614 | 3,090 | 4,650 | **49** |
| Tetramethrin | indication | Pthirus pubis infestation | 3 | **116** | 11,542 | 54,999 | 16,777 | 3,095 | 753 |
| Acetarsol | indication | amoebiasis (E. histolytica) | 23 | **308** | 68,681 | 2,610 | 471 | 6,735 | 511 |
| Racecadotril | indication | acute diarrhea ⚠ | 2 | **4,766** | 89,380 | 74,038 | 8,486 | 4,953 | 65,328 |

Chú thích:
- Bảng chỉ cho chiều "node mới → đáp án seen". \* = node mới là bệnh, không phải thuốc.
- ⚠ = tên bệnh (hoặc QT) nằm nguyên văn trong hồ sơ text của thuốc.
- Với Almitrine (COPD) và Nifurtoinol ("Anti-Infective Agents, Urinary"), hồ sơ cũng gợi ý đáp án, nhưng không khớp nguyên văn.

Đọc bảng:
- FL++ đứng đầu ở 10/12 triple.
- Chiều ngược (bệnh seen → thuốc mới) thì yếu: FL++ chỉ tốt ở Sebelipase (rank 1, 14, 2), còn lại rank từ 47 đến 3,586 (sheet `T2_drug_disease`).
- Racecadotril là ví dụ ngược: tên đáp án có sẵn trong hồ sơ mà FL++ vẫn xếp rank 4,766. Vậy FL++ không đơn thuần so chuỗi.
- n = 12 là quá nhỏ cho bất kỳ khẳng định thống kê nào.

## 5. T3 + T6 — top-10 type-constrained của 3 thuốc và bằng chứng ngoài

**FL++** (danh sách đầy đủ của mọi mô hình ở sheet `T3_top10`):
- **Sebelipase alfa → indication:** familial chylomicronemia, hyperlipoproteinemia, familial LPL deficiency, chylomicron retention disease, hypoalphalipoproteinemia, FCHL-LPL related, primary biliary cholangitis, *lysosomal lipid storage disorder (held-out test)*, lipodystrophy, LPAC.
- **Racecadotril → indication:** constipation, dyspepsia, peptic ulcer, gastrin secretion abnormality, IBS, peptic esophagitis, *diarrheal disease*, hypercalcemia, gastric ulcer, hyperinsulinism.
- **Clobutinol → contraindication:** hypotensive disorder, liver disease, paralytic ileus, pyoureter, gallbladder disease, intestinal obstruction, peptic ulcer, GERD, *sudden cardiac arrest*, diabetic ketoacidosis.

Các mô hình khác:
- **KLaR và B0 cho cùng một danh sách cho cả 3 thuốc** (bệnh da / glycogen storage…). Với node không có cạnh, chúng không tạo được biểu diễn riêng.
- **Popularity** trả về hypertension, rhinitis, … cho mọi thuốc.

**T6 — bằng chứng cho 29 dự đoán "mới" của FL++.** Nguồn: CTD chemical–disease (bản tải 2026-12-01, chỉ dùng DirectEvidence) và ClinicalTrials.gov API v2. Tôi đọc từng NCT để kiểm vai trò của thuốc.

| Dự đoán | Bậc | Outcome | Ghi chú |
|---|---|---|---|
| Racecadotril → diarrheal disease | **T0** | POS | Đã phê duyệt cho tiêu chảy cấp. CTD therapeutic (PMID 1624154, 3481337, 3519939). Thử nghiệm Ph3 có kết quả NCT03463512, NCT03473561; Ph4 NCT01577043; thêm 5 thử nghiệm hiệu quả khác. Đã loại 2 NCT PK và 1 NCT không dùng thuốc làm can thiệp. **Đây là khái niệm cha của đáp án held-out, và hồ sơ text đã ghi "Acute Diarrhea".** |
| Clobutinol → sudden cardiac arrest | **T4** | HARM (đúng hướng chống chỉ định) | CTD marker/mechanism "Arrhythmias, Cardiac" (PMID 19034038). Suy luận qua KCNH2 (hERG) → long QT/TdP. Hồ sơ text đã ghi "may prolong the QT interval… cardiac arrhythmia". |
| Sebelipase → hypoalphalipoproteinemia; → FCHL | T5 | — | Đây là kiểu hình lipid của LAL-D, hoặc chẩn đoán phân biệt; không phải chỉ định riêng. |
| Racecadotril → constipation | T5 | NEG | Táo bón là tác dụng phụ; ngược với tác dụng của thuốc. |
| 24 dự đoán còn lại | T6 | — | Không có dòng CTD direct, không có NCT. Các bệnh LPL/chylomicron là "hàng xóm từ vựng" của *lipase*, nhưng là enzyme khác (LPL, không phải LAL), nên sai cơ chế. Danh sách của Clobutinol trùng phần lớn với popularity (liver/gallbladder disease, pyoureter, DKA). |

Tóm lại: **1/29 có bằng chứng mạnh và 1/29 có bằng chứng cơ chế, nhưng cả hai đều là thông tin hồ sơ text đã cho sẵn.** Không có phát hiện mới nào thật sự được hỗ trợ.

## 6. T5 — cơ chế: hàng xóm gần nhất trong không gian tên (PubMedBERT)

- **Sebelipase alfa:** Vestronidase alfa, Migalastat, Taliglucerase alfa, Alglucosidase alfa, Elosulfase alfa. Tất cả là thuốc trị bệnh tích trữ lysosome (cos 0.994). Migalastat có cạnh train tới "lysosomal lipid storage disorder" và "chylomicron retention disease". Điều đó giải thích vì sao hai bệnh này nằm trong top-10.
- **Racecadotril:** Rebamipide, Itopride (dạ dày) và Camylofin, Tiratricol, Magaldrate.
- **Clobutinol:** Prenylamine, Clofedanol, Normethadone, Benfluorex, Nomifensine. Clofedanol cũng là thuốc ho và có 20 chống chỉ định trong train.
- Cosine giữa các node thuốc đều ≈ 0.99 (không gian dị hướng), nên thứ hạng hàng xóm mang ít thông tin. Đây là cơ chế gợi ý, không phải bằng chứng nhân quả.

## 7. Diễn giải trung thực

1. **Lợi thế không chỉ nằm ở ontology.**
   - Ontology: 0.150 so với text 0.091.
   - Sinh–dược với đáp án seen: 0.116, gấp ~4 lần KLaR+NN (0.030) và ~8 lần popularity.
   - Trên tập "sạch" FL++ vẫn đạt 0.231; text chỉ đạt 0.005, nên phần này không đến từ so trùng từ vựng.
   - Tuy vậy, ở các query có tên đáp án nằm trong hồ sơ text, FL++ đạt 0.321, cao hơn tập "sạch" 0.09. Một phần lợi thế đúng là đọc lại thông tin đã có trong text.
2. **FL++ chỉ giúp được một chiều.** Đáp án unseen: 0.011. c3: 0.080. Chỉ-text thắng cả hai, với CI không chứa 0.
   - Cách hiểu hợp lý: với node unseen, γ = 0 và đầu vào của nó chỉ đi qua đường text. Ở phía query điều đó đủ để định hướng. Nhưng ở phía ứng viên, node unseen không cạnh tranh được với node seen, vì node seen có biểu diễn cấu trúc với norm lớn hơn.
   - Đây là một hạn chế của FL++ cần nêu, hoặc một hướng cải tiến (ví dụ chuẩn hoá điểm theo bậc, hay trộn với điểm text).
3. **B0 so với FL++.** B0 (FuseLinker gốc, cùng đầu vào) đạt c4 0.067 và c2 0.002, thấp hơn cả popularity. Nên dùng B0 làm mốc rằng "đầu vào text không đủ, kiến trúc mới quan trọng". Tuy vậy:
   - Valid MRR của B0 còn dao động và đạt cao nhất ở bước cuối (0.067 tại bước 40k), nên có thể chưa hội tụ.
   - Có thể có lệch giữa train và eval: train trên subgraph 250 cạnh, eval trên đồ thị đầy đủ có hub.
   - Đừng diễn giải B0 như "FuseLinker gốc tối ưu".
4. **Baseline chỉ-text** đạt 0.074 trên c2, tức khoảng một nửa FL++. Nó mạnh nhất ở đúng chỗ FL++ yếu: đáp án mới, và c3.
5. **So với bài:** con số "13× KLaR" (0.141 so với 0.011) là đúng nhưng dễ gây hiểu lầm. KLaR không có cơ chế nào cho node unseen. So với baseline cold-start công bằng (KLaR+NN 0.043, text 0.074), hệ số là 2–3×, và cần tách theo chiều.

## 8. Đề xuất cho bài báo

- **Giữ:**
  - Lát cắt c2 tách theo chiều, kèm 3 baseline và bootstrap.
  - Tập "sạch" như bằng chứng chống lại giải thích "trùng tên".
  - Bảng theo quan hệ (đặc biệt `drug_protein`).
  - Hình theo bậc (đã tách bậc 0).
- **Đổi:**
  - Câu chuyện Sebelipase/Racecadotril chuyển thành *minh hoạ cơ chế* (đọc được hồ sơ, tìm đúng vùng bệnh), không phải "phát hiện".
  - Báo thẳng rằng hồ sơ có trường Indication.
  - Thêm cột "đáp án nằm trong text" vào T2.
- **Báo:**
  - c4 popularity 0.212 > FL++ 0.196 trên PrimeKG (do `anatomy_protein_present`: pop 0.485 so với FL++ 0.404, 37% số query).
  - Thất bại ở chiều đáp án mới và ở c3.
- **Thí nghiệm nên làm tiếp (chưa làm):** re-encode `name_rich` của thuốc *không có* trường Indication/Description/Mechanism, rồi chạy lại inference FL++ trên c2. Không cần train lại nếu chỉ thay bảng đầu vào lúc eval, nhưng chính xác nhất là train lại. Thí nghiệm này sẽ đo được phần lợi thế đến từ nhãn có sẵn trong text.

## 9. Giới hạn

- Một seed (42) cho mọi mô hình.
- FL++ dùng budget stage-1b 600 bước. B0 chỉ có PubMedBERT và có thể chưa hội tụ.
- 12 triple thuốc–bệnh và 3 thuốc ở T3 là n rất nhỏ.
- Thang bằng chứng T6 do tôi gán bằng tay. Việc so tên bệnh PrimeKG (MONDO) với CTD (MeSH) và CT.gov dùng gốc từ, nên có thể bỏ sót đồng nghĩa.
- γ = 0 cho node unseen là do thiết kế, nên không dùng làm bằng chứng.
- KLaR + NN-text là phiên bản tôi tự cài theo ý của Nadkarni, không phải code gốc của bài đó.

## Phụ lục: file

| File | Nội dung |
|---|---|
| `scripts/cs1_common.py` | loader FL++/KLaR, `rank_queries` (full + type-constrained), scorer cho text/pop/NN |
| `scripts/cs1_step0_reproduce.py` → `out/step0_reproduce.json` | Bước 0 |
| `scripts/train_b0_primekg.py` | wrapper train B0 + forward R-GCN per-relation (`--selftest`) |
| `runs/B0_pubmedbert/seed42/` | log, best.pt, test_results.json của B0 |
| `scripts/cs1_rank_all.py` → `ranks/*.npz` | rank cho mọi mô hình × query |
| `scripts/cs1_analyze.py` → `out/T1…T5*.csv`, `out/leak_flags.csv` | các bảng |
| `scripts/cs1_evidence.py`, `scripts/cs1_t6_grade.py` → `out/T6_*.csv` | bằng chứng ngoài (CTD tại `external/ctd/`) |
| `scripts/cs1_figure.py` → `out/fig_mrr_by_degree.{png,csv}` | hình |
| `scripts/build_xlsx.py` → `out/case_study_1_primekg.xlsx` | gom mọi bảng (cần openpyxl, không có trong `.venv`) |
