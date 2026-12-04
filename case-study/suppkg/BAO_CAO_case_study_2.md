# Case study #2 — SuppKG: kết quả thực thi

*Ngày chạy: 2026-12-01. Mọi con số trong file này được sinh từ các file trong [out/](out/) bằng các script trong [scripts/](scripts/). Cách chạy lại ở cuối file.*

## Tóm tắt — đọc phần này trước

1. **Checkpoint tái tạo khớp tuyệt đối.** FL++ seed 42/43/44, KLaR seed 42/43/44 và Popularity đều cho test MRR trùng với số đã log (|Δ| < 0.00001; với FL++ trùng cả `gamma_all`/`gamma_deg_le2`). Như vậy `use_deg_gate=1` là đúng. Lần chạy thứ hai trong `train.log` đúng là lần chạy ứng với `best.pt`. Chi tiết: [out/reproduce_check.json](out/reproduce_check.json).
2. **Giả thuyết chính của case study #2 không đứng được.** Báo cáo gốc chọn colostrinin (bậc 0) làm "ngôi sao", nhưng với query `(colostrinin, TREATS, ?)`, FL++ chỉ xếp Alzheimer **hạng 163** (trung vị 3 seed là 96). KLaR xếp hạng 23, Popularity hạng 19. Trên cả 19 triple AD, FL++ seed 42 **thua** Popularity 7/12 (median rank 30 so với 18). **Không được dùng colostrinin làm ví dụ cho thế mạnh cold-start của FL++.**
3. **Bằng chứng vững thật sự nằm ở số liệu tổng hợp, không ở giai thoại.** Trên 1,520 query c2 mà đáp án là node đã thấy (đúng kiểu câu hỏi "node mới → nó nối với gì"), FL++ có MRR 0.124, Popularity 0.092, KLaR 0.049. So cặp từng query: FL++ thắng Popularity **919 / thua 527** (Wilcoxon p ≈ 3·10⁻²³) và thắng KLaR **1155 / thua 321**. Ngay cả trên toàn test, nơi MRR gần ngang (0.063 so với 0.061), FL++ vẫn thắng Popularity ở **56% query** (median rank 213 so với 330).
4. **Phụ lục B có một tín hiệu đẹp, nhưng kèm cảnh báo rò rỉ.** Với ginkgo, FL++ xếp **warfarin hạng 7** trong khi KLaR xếp hạng 1283 và Popularity hạng 1201. Tuy nhiên đồ thị có node `DC0330205` "Adiantifolia" (rất có thể là một tên khác của ginkgo) **đã có cạnh INTERACTS_WITH với warfarin trong train**. Đây vì thế là "gộp alias" hơn là phát hiện mới.

**Đề xuất:** đóng khung lại case study #2 quanh điểm 3 (bảng số liệu so cặp) và dùng ví dụ ginkgo–warfarin cùng St John's wort làm minh hoạ, ghi rõ cảnh báo alias. Giữ bảng 19 triple AD như một **kết quả âm tính trung thực**. Không đưa colostrinin vào phần "điểm mạnh".

---

## 1. Bối cảnh: chiều của câu hỏi quyết định mọi thứ

Nguồn: [out/slices_c2_direction.tsv](out/slices_c2_direction.tsv). Tất cả là MRR full filtered, tính trên cả hai chiều query.

| Mô hình | c4 tổng | c2 tổng | **c2: đáp án là node đã thấy** | c2: đáp án là node mới | bậc đáp án ≤2 | 3–10 | >10 |
|---|---|---|---|---|---|---|---|
| FL++ (TB 3 seed) | 0.0632 | 0.0624 | **0.1242** | 0.0006 | 0.0013 | 0.0071 | 0.0742 |
| KLaR (TB 3 seed) | 0.0502 | 0.0243 | 0.0486 | 0.0001 | 0.0011 | 0.0038 | 0.0591 |
| Popularity | 0.0610 | 0.0461 | 0.0922 | 0.0000 | 0.0001 | 0.0004 | 0.0724 |
| *số query* | 67,224 | 3,040 | 1,520 | 1,520 | 4,169 | 6,453 | 56,602 |

- Hỏi theo chiều "cái gì nối với node mới" (đáp án là node mới) thì **mọi mô hình đều ≈ 0**.
- Hỏi theo chiều "node mới nối với gì" thì FL++ hơn Popularity khoảng 35% và hơn KLaR khoảng 2.5 lần.
- KLaR seed 44 là outlier (c4 0.034), nên trung bình KLaR bị kéo xuống. Lấy riêng seed 42, KLaR c4 = 0.0598.

## 2. So cặp từng query (cơ sở định lượng cho phần định tính)

Nguồn: [out/paired_stats.tsv](out/paired_stats.tsv). Dùng seed 42; "thắng" nghĩa là FL++ có rank nhỏ hơn.

| Lát cắt | n query | so với | FL++ thắng / hoà / thua | median rank FL++ / đối thủ | Wilcoxon p |
|---|---|---|---|---|---|
| c4 toàn test | 67,224 | Popularity | 37,672 / 561 / 28,991 | 213 / 330 | < 1e-300 |
| c4 toàn test | 67,224 | KLaR | 32,088 / 786 / 34,350 | 213 / 223 | 1e-53 (*KLaR thắng nhiều query hơn*) |
| **c2, đáp án đã thấy** | 1,520 | Popularity | **919 / 74 / 527** | **120 / 266** | 3e-23 |
| **c2, đáp án đã thấy** | 1,520 | KLaR | **1,155 / 44 / 321** | **120 / 776** | 5e-97 |
| 19 triple AD (chiều tail) | 19 | Popularity | 7 / 0 / 12 | 30 / 18 | 0.016 (*Pop tốt hơn*) |
| 19 triple AD (chiều tail) | 19 | KLaR | 6 / 0 / 13 | 30 / 11 | 0.24 |

Cách đọc bảng:
- So với KLaR trên toàn test, FL++ có MRR cao hơn nhưng *thua* ở số query thắng. Lợi thế MRR của FL++ đến từ việc đẩy được nhiều đáp án lên rất cao, chứ không phải thắng đều.
- Lợi thế rõ ràng và nhất quán chỉ nằm ở **c2, chiều đáp án đã thấy**.

## 3. Phần A: 19 triple TREATS/PREVENTS → Alzheimer's Disease bị giữ lại trong test

Nguồn: [out/tableA.tsv](out/tableA.tsv), chứa thêm rank khi lọc type, rank chiều head và câu nguồn đầy đủ.
- Rank ở đây là rank của AD cho query `(head, r, ?)`, full filtered trên 38,915 node.
- "Trung vị" là trung vị qua 3 seed.
- Nhãn lấy từ [annotations/heads_A.tsv](annotations/heads_A.tsv). **Bạn cần duyệt lại các nhãn này.**

| Head (tên trong KG) | Quan hệ | Bậc train | Nhãn | FL++ s42 | FL++ trung vị | KLaR s42 | KLaR trung vị | Pop | PMID (conf) |
|---|---|---|---|---|---|---|---|---|---|
| **colostrinine** | TREATS | 0 | specific | 163 | 96 | 23 | 29 | 19 | 19536420 (0.917) |
| Andri (= Bacopa monnieri) | PREVENTS | 14 | specific | 16 | 54 | 65 | 65 | 22.5 | 31391778 (0.873) |
| Anapsos | TREATS | 17 | specific | 52 | 52 | 169 | 154 | 18 | 11196347 (0.923) |
| Bing tang cao (= Scoparia dulcis) | TREATS | 20 | specific | 20 | 30 | 2 | 17 | 16 | 23844333 (0.913) |
| clinical treatment | TREATS | 20 | extraction_error | 34 | 10 | 15 | 30 | 18 | 17557127 (0.909) |
| Pigment | TREATS | 34 | generic | 7 | 8 | 20 | 9 | 19 | 26053508 (0.917) |
| derivatives | TREATS | 55 | generic | 3 | 4 | 1 | 1 | 15 | 30036601 (0.826) |
| Ammocallis rosea (= dừa cạn) | TREATS | 66 | specific | 188 | 167 | 10 | 13 | 18 | 23844333 (0.886) |
| tetrandrine | TREATS | 99 | specific | 41 | 14 | 18 | 27 | 15 | 21496499 (0.936) |
| chloroform | TREATS | 103 | extraction_error | 84 | 45 | 4 | 35 | 20 | 12677532 (0.518) |
| Catechin | PREVENTS | 124 | specific | 16 | 1 | 107 | 54 | 20.5 | 20050972 (0.927) |
| Catechin | TREATS | 124 | specific | 33 | 33 | 55 | 6 | 17 | 27176468 (0.912) |
| astaxanthin | TREATS | 162 | mapping_suspect | 38 | 38 | 7 | 7 | 16 | 28335462 (0.939) |
| Conclude | TREATS | 290 | extraction_error | 59 | 76 | 7 | 15 | 18 | 27176468 (0.79) |
| Dopamine | TREATS | 302 | specific_weak | 10 | 10 | 6 | 10 | 18 | 27176468 (0.615) |
| Docosahexaenoic Acids | PREVENTS | 367 | specific | 6 | 6 | 11 | 11 | 15.5 | 27239755 (0.922) |
| Docosahexaenoic Acids | TREATS | 367 | specific | 5 | 5 | 3 | 1 | 11 | 17442823 (0.906) |
| Supplementation | PREVENTS | 1110 | generic | 30 | 21 | 24 | 24 | 4 | 16774490 (0.94) |
| Supplementation | TREATS | 1110 | generic | 23 | 12 | 2 | 2 | 3 | 29268059 (0.93) |

Nhận xét:
- **Popularity xếp AD ở hạng 15–20 cho gần như mọi head.** AD là một trong những đáp án TREATS phổ biến nhất trong train, nên baseline này đạt median 18 mà không cần đọc gì. Đây là mức nền khó vượt cho bất kỳ query "→ AD" nào.
- FL++ thắng rõ ở DHA (5–6), Catechin-PREVENTS (trung vị 1), Pigment, derivatives và Dopamine. Nó thua nặng ở colostrinin (163), Ammocallis rosea (188) và chloroform (84).
- **Phương sai giữa các seed lớn.** Catechin-PREVENTS có rank 16 ở seed 42 nhưng trung vị 1. Colostrinin có 163 ở seed 42 và trung vị 96. Vì vậy MRR trung bình 3 seed của FL++ trên 19 dòng là 0.140, cao hơn Pop (0.083), dù seed 42 thua. **Không nên rút kết luận từ 19 dòng.**
- Chỉ có 9/17 head là chất cụ thể. 3 head là lỗi trích xuất, 3 head là từ chung chung, astaxanthin có nghi vấn ánh xạ ("Microalgae" bị gán thành astaxanthin), và Dopamine là trường hợp yếu.
- Lưu ý về tên node DC: các tên "Andri", "Bing tang cao", "Ammocallis rosea" là synonym iDISK (tiếng Hindi, tiếng Trung, tên Latin cũ). Đây là vấn đề "tên DC" còn bỏ ngỏ. Ca FL++ thua nặng nhất (Ammocallis rosea, rank 188, trong khi KLaR xếp 10) rơi vào nhóm tên lạ này. Bing tang cao cũng hơi kém Pop (20 so với 16). Rất có thể tên lạ làm hỏng kênh text, nhưng chỉ có 3 ca nên chưa đủ để khẳng định.

## 4. Hai node cold-start: colostrinin (test) và Galanthus nivalis (valid)

Nguồn: [out/cold_start_AD.tsv](out/cold_start_AD.tsv), [out/topk_colostrinin.tsv](out/topk_colostrinin.tsv), [out/topk_galanthus.tsv](out/topk_galanthus.tsv), [out/nn_colostrinin.tsv](out/nn_colostrinin.tsv).

| Query | Cạnh AD nằm ở | FL++ s42 / trung vị | KLaR s42 / trung vị | Pop | Lọc type "Disease or Syndrome": FL++ / KLaR / Pop |
|---|---|---|---|---|---|
| (colostrinine, TREATS, ?) | test | 163 / 96 | 23 / 29 | 19 | 64 / **2** / 7 |
| (Galanthus nivalis, TREATS, ?) | valid | 20 / 20 | 26 / 33 | 20 | 9 / 12 / 7 |

**Vì sao FL++ thất bại với colostrinin?** Có ba manh mối:

1. **Top-10 bệnh mà FL++ dự đoán cho colostrinin phần lớn là bệnh đường ruột hoặc nhiễm trùng:** Colitides, Inflammatory Bowel Diseases, Infection, Chronic ulcerative colitis, Adaptive colitis. Không lọc type thì có thêm Diarrhea ở hạng 9. Sữa non (colostrum) được nghiên cứu chủ yếu cho tiêu chảy, nhiễm trùng và viêm ruột. Nghĩa là mô hình *có* đọc ra "đây là thứ từ sữa non", nhưng gán cho nó công dụng phổ biến nhất của sữa non, không phải công dụng hiếm là Alzheimer. Đây là một sai số "hợp lý", và đáng kể trong bài như một ví dụ thất bại có thể giải thích được.
2. **Không gian tên PubMedBERT gần như chỉ mã hoá hình thức chữ.** 5 tên gần colostrinine nhất là Colforsin, casuarictin, catharinine, sanguinine và coniferin, tất cả có cosine 0.985–0.987. Đây là các từ cùng đuôi "-in/-ine", không liên quan về nghĩa. Cosine cao đồng loạt cho thấy không gian bị dồn về một hướng (anisotropy), nên tên đơn lẻ mang rất ít tín hiệu.
3. **Trong không gian cuối của FL++, colostrinin nằm cạnh các node bậc 0 khác:** baeocystin, salivaricin A, casuarinin, lactalbumin… (cả 5 đều có bậc 0). Các node cold-start tụ thành một cụm riêng. Có một điểm thú vị: lactalbumin (protein sữa) và salivaricin A (peptide của lợi khuẩn) là láng giềng *có nghĩa*, khớp với manh mối 1.

**Galanthus nivalis** (hoa giọt tuyết, nguồn của galantamine): FL++ xếp AD hạng 20, đúng bằng Popularity. Không có ưu thế nào để kể.

## 5. Phụ lục B: tương tác thảo dược–thuốc (dự đoán mới, không phải ground truth)

Nguồn: [out/partB_topk.tsv](out/partB_topk.tsv), [out/partB_warfarin.tsv](out/partB_warfarin.tsv), [out/partB_known_partners.tsv](out/partB_known_partners.tsv).
- Lọc mọi partner đã biết ở cả hai chiều.
- Loại các node alias của chính cây đó khỏi danh sách.

**Partner đã biết trong đồ thị:**
- St John's wort (`DC0813171`): drug, Insulin, Protein complex, Serotonin Uptake Inhibitors (train); Aspirin (valid).
- Ginkgo leaf (`DC0872895`): nifedipine, "bill henderson protocol" (train); Calcium Channel Blockers (test).
- Rank của cạnh test duy nhất (Calcium Channel Blockers ↔ ginkgo leaf), theo cặp head/tail-query: FL++ 393 / 1780, KLaR 123 / 615, Pop 1140 / 2780. FL++ không tốt ở cạnh này.

**Top-10 của FL++** (seed 42; danh sách của KLaR và Pop có trong file):

| # | St John's wort | Ginkgo biloba leaf |
|---|---|---|
| 1 | Antidepressive Agents | drug |
| 2 | Cytochrome P-450 CYP2D6 | Hydrocortisone |
| 3 | Lipids | extract |
| 4 | Mebubarbital | Losartan |
| 5 | Neurotransmitter Receptor | Epinephrine |
| 6 | receptor | Norepinephrine |
| 7 | artificial sugar | **warfarin** |
| 8 | Serotonin | Argipressin |
| 9 | acides gras cetylated | Analgesics |
| 10 | huang-lien-chieh-tu-tang | Conclude |

So sánh với hai mô hình còn lại:
- Top-10 của Popularity **giống hệt nhau cho cả hai cây**: extract, adn, beef protein isolate, enzyme, water…
- Top-10 của KLaR chủ yếu là các node chung chung hoặc thực vật: extract, Flowers, Flavonoids, blis k12…
- FL++ là mô hình duy nhất cho ra danh sách **đặc thù cho từng cây**:
  - St John's wort được nối với thuốc chống trầm cảm, serotonin và enzyme CYP. Đây chính là cơ chế đã biết: St John's wort được dùng như thuốc chống trầm cảm và là chất cảm ứng enzyme CYP.
  - Ginkgo được nối với warfarin, thuốc huyết áp và hormone mạch máu.

**Rank của warfarin** (`C0043031`):

| | FL++ | KLaR | Pop |
|---|---|---|---|
| ginkgo leaf | **7** | 1283 | 1201.5 |
| St John's wort | 203 | 1848 | 1199 |

⚠ **Cảnh báo rò rỉ qua alias:** node `DC0330205` "Adiantifolia" có CUI liền kề `DC0330206` (= Ginkgo biloba). Theo kiến thức thực vật học, *Salisburia adiantifolia* là tên cũ của ginkgo, **nhưng điều này chưa được kiểm chứng trong iDISK**. Node này có cạnh `INTERACTS_WITH warfarin` **trong train**. Vì vậy ginkgo–warfarin đã có mặt trong đồ thị train, chỉ dưới một tên khác. Hạng 7 nên được trình bày là "mô hình gom được tri thức đang bị phân mảnh qua các alias", không phải "phát hiện mới". KLaR có cùng dữ liệu train nhưng không làm được điều này.

**Bằng chứng ngoài, sơ bộ.** Chỉ dựa trên hai nguồn đã trích trong báo cáo gốc, chưa tra thêm:
- *ginkgo + warfarin* là tương tác có ghi nhận nguy cơ chảy máu (NCCIH Herb-Drug Interactions, 12/2024).
- *St John's wort* là chất cảm ứng CYP450 và P-glycoprotein, có tương tác với thuốc chống trầm cảm (NCCIH; AAFP 2017).
- **Cần kiểm thêm:**
  - CYP2D6 cụ thể (y văn chủ yếu nói CYP3A4/2C19, nên CYP2D6 có thể không đúng);
  - Mebubarbital, Losartan, Hydrocortisone;
  - với mỗi partner, tách "đã xác nhận ở người" khỏi "chỉ in vitro".

  File `annotations/evidence_B.tsv` chưa được tạo; đây là việc còn lại.

## 6. Ý nghĩa cho bài báo

- **Không viết** "FL++ khôi phục colostrinin → Alzheimer từ cái tên". Số liệu nói điều ngược lại.
- **Có thể viết** (đã có số và kiểm định):
  - "Trên SuppKG, khi một đầu mút chưa từng xuất hiện trong train và câu hỏi là *node mới nối với gì*, FL++ xếp đáp án tốt hơn baseline độ phổ biến ở 919/1,446 query không hoà (median rank 120 so với 266, p ≈ 3·10⁻²³) và tốt hơn KLaR ở 1,155/1,476 query."
  - "MRR tổng gần ngang Popularity (0.063 so với 0.061) che đi việc FL++ thắng 56% query."
- **Minh hoạ định tính tốt nhất là Phụ lục B**, không phải Phần A: danh sách của FL++ đặc thù cho từng cây, còn Popularity cho cùng một danh sách cho mọi cây. Phải kèm cảnh báo alias cho ca ginkgo–warfarin.
- **Phần A nên được trình bày như một kết quả âm tính trung thực.** AD là một đáp án phổ biến, Popularity đã đạt median 18, và FL++ không vượt được trên 19 dòng. Ca thất bại colostrinin → bệnh đường ruột là ví dụ thất bại có thể giải thích được, nên giữ lại.

## 7. Hạn chế

- SuppKG trong máy là phiên bản dẫn xuất của nhóm tác giả FuseLinker, không phải SuppKG v1 gốc.
- Ground truth của Phần A chỉ ở mức "y văn có câu nói vậy" (T5), cộng với nhiễu SemRep.
- Tên các node DC là synonym iDISK lạ, chưa được sửa, và có thể làm hỏng kênh text (xem Ammocallis rosea).
- Phương sai giữa các seed lớn với từng triple riêng lẻ. Seed 42 là seed chính, cột trung vị là để kiểm tra độ ổn định.
- Phần B chưa đối chiếu bằng chứng đầy đủ. Nhận định "Adiantifolia = ginkgo" mới là suy luận.

## 8. Phương pháp và tái tạo

- **Checkpoint**
  - FL++: `fuselinker_plus/runs/suppkg_v1/alt-gate_hybrid_pubmedbert_rich/seed{42,43,44}_iter1b600/best.pt`, nạp bằng `build_model` + `remove_auxiliary_heads` + `EvalContext(need_compact=True)` + `embed_all`.
  - KLaR: `klar/output/suppkg_v1/KLaR_pubmedbert_E64_K4_seed{42,43,44}/best_model.pt`. Checkpoint được lưu bằng phiên bản code cũ, có buffer cạnh chưa sắp theo quan hệ. Adapter giữ buffer đồ thị dựng lại từ train (cùng tập cạnh, đã assert) và chỉ nạp trọng số học được. MRR tái tạo khớp 100%.
  - Popularity: số lần mỗi node đứng ở vị trí đáp án của quan hệ r trong train.
- **Xếp hạng:** full filtered trên 38,915 node, loại mọi positive train/valid/test trừ chính đáp án, hoà tính nửa (`1 + #lớn hơn + 0.5·#bằng`), không lọc type trừ các cột ghi rõ.
- **Kiểm chéo:** rank do adapter tính cho 19 triple AD trùng 100% với mảng `full_ranks` ở cả 7 checkpoint ([out/crosscheck_tableA.json](out/crosscheck_tableA.json)).
- **Chạy lại:**
  ```bash
  cd case-study/suppkg/scripts
  export PYTHONPATH=/home/anhlq/Documents/2026-ltt DGLBACKEND=pytorch
  PY=/home/anhlq/Documents/2026-ltt/FuseLinker2026/.venv/bin/python
  $PY s0_reproduce.py --model pop
  for s in 42 43 44; do $PY s0_reproduce.py --model flplus --seed $s; $PY s0_reproduce.py --model klar --seed $s; done
  $PY s1_slices.py && $PY s2_tableA.py && $PY s3_partB.py && $PY s4_stats.py
  ```
  Toàn bộ chạy trong khoảng 3 phút trên GPU 24 GB.
