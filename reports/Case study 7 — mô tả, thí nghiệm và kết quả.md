# Case study #7: FL++ trên các cạnh "không có đường ngắn" trong đồ thị

*Bản chốt, 2026-12-07.* Đăng ký trước: `case-study/nopath_cs7/PREREG.md` (viết ngày 2026-12-06, **trước** mọi lần chạy
xác nhận). Kết quả gốc: `case-study/nopath_cs7/KET_QUA.md`, log `case-study/nopath_cs7/out/cs7_eval.txt`.

---

## 1. Tóm tắt

Các phương pháp đồ thị không học (PPR, Adamic–Adar, DWPC…) dự đoán một cạnh dựa trên các đường đi ngắn sẵn có giữa
hai node. Khi đáp án **không có đường đi nào dài ≤ 2 bước** tới node query, các phương pháp này gần như không có tín
hiệu. Câu hỏi của case study: **trong đúng tình huống đó, FL++ (text + biểu diễn đồ thị có học) có xếp đáp án tốt hơn
mọi baseline không?**

- Dữ liệu: Kegg50k. Hai tập xác nhận chưa từng dùng để chọn giả thuyết:
  - **V** = tập valid Kegg50k (3,000 triple × 2 chiều).
  - **N** = các cạnh KEGG thêm sau 2020 của case study 3A (thuốc→bệnh `ded_clean` và bệnh→gen `dg_strict` đã bỏ phần
    rò rỉ tên đồng nghĩa).
- Kết quả: **cả hai tiêu chí đăng ký trước đều đạt.**

| Tiêu chí | n | FL++ | Baseline mạnh nhất | Δ [CI95] | Seed tệ nhất − baseline |
|---|---|---|---|---|---|
| **P1** Kegg50k valid, không đường ≤ 2 | 3,076 | **0.397** | PPR 0.362 | **+0.035 [+0.021, +0.049]** | +0.034 |
| **P2** KEGG-2026, không đường ≤ 2 | 2,954 | **0.093** | PPR-rw 0.085 | **+0.008 [+0.001, +0.016]** | +0.005 |

- Đối chứng: khi **có** đường ≤ 2 thì PPR thắng FL++ rõ (−0.090 trên V, −0.100 trên N).
- Luận điểm đề xuất: *FL++ và PPR bổ sung cho nhau. Khi có đường ngắn, lan truyền đồ thị là đủ và PPR thắng. Khi không có
  đường ngắn (≈ 51% cạnh valid, ≈ 89% cạnh mới KEGG-2026), FL++ thắng mọi baseline, kể cả nncopy, PPR, DWPC và KLaR.*
- Cần nói rõ: đây là **lần thử thứ 7** (các case study #1–#6 phần lớn thất bại); P2 đạt **sát ngưỡng**; mức tăng
  tuyệt đối nhỏ.

---

## 2. Nguồn gốc giả thuyết (nói thẳng)

Giả thuyết sinh ra từ việc phân tích tập **test** Kegg50k (gọi là "case B"). Trên lát "sạch lexical và không có đường
2 bước", FL++ (giao thức slot) đạt 0.371 so với baseline tốt nhất nncopy 0.344, chênh +0.027 CI [+0.012, +0.043].

Con số này là **khám phá**: lát được chọn *sau khi* nhìn dữ liệu test, nên không được coi là bằng chứng. Vì vậy
giả thuyết được đăng ký trước, rồi kiểm tra trên hai tập khác (V và N) mà chưa ai cắt lát theo đường đi.

---

## 3. Giả thuyết và định nghĩa

> **H:** Khi đáp án **không có đường đi độ dài ≤ 2** (bất kỳ quan hệ nào, vô hướng, trong đồ thị **train** Kegg50k) tới
> node query, FL++ xếp hạng đáp án tốt hơn mọi baseline.

- **"Không đường ≤ 2"**: không có cạnh trực tiếp và không có hàng xóm chung giữa query và đáp án trong đồ thị train
  (ma trận kề đối xứng A; kiểm tra A[q,a] = 0 và A²[q,a] = 0).
- **"Sạch lexical"** (chỉ áp cho V): tên lõi của đáp án không xuất hiện trong hồ sơ text của query, và ngược lại.
  Bộ lọc này loại các trường hợp FL++ "đọc" được đáp án ngay trong text. Trên V nó chỉ loại 1.2% số dòng.

Tỉ lệ có đường ≤ 2:

| Tập | Có đường ≤ 2 | Không đường ≤ 2 |
|---|---|---|
| V (6,000 dòng) | 48.6% | 51.4% |
| N (3,332 dòng sau khi bỏ rò rỉ) | 11.3% | 88.7% |

Cạnh mới KEGG-2026 phần lớn nối các node **xa nhau** trong đồ thị cũ. Đó đúng là vùng mà heuristic đồ thị yếu.

---

## 4. Dữ liệu

| Tập | Nguồn | Quy mô | Ghi chú |
|---|---|---|---|
| **V** | Valid Kegg50k, 9 quan hệ | 3,000 triple × 2 chiều = 6,000 dòng | Cùng thời điểm với train (≈ 2018) |
| **N / `ded_clean`** | Case study 3A: thuốc→bệnh (DRUG_EFFICACY_DISEASE) KEGG thêm sau 2020-08 | 1,103 cạnh × 2 chiều | Đã bỏ cạnh "đường tắt" (thuốc cùng tập đích, dạng muối) |
| **N / `dg` sạch** | Case study 3A: bệnh→gen (DISEASE_GENE) `dg_strict` | 563 cạnh × 2 chiều | Đã bỏ 453/1,016 cạnh bị cờ rò rỉ tên đồng nghĩa gen (`out_A4/synleak_flags.npz`) |

Định nghĩa "cạnh mới", cách định tuổi Kegg50k và cách dựng các tập N: xem
`reports/Case study 3A — mô tả, thí nghiệm và kết quả.md`, mục 2.

---

## 5. Mô hình và giao thức đánh giá

**Mô hình** (giống case study 3A, không train lại):

| Mô hình | Mô tả |
|---|---|
| **FL++** | Checkpoint `best_pubmedbert_rich`, seed 42/43/44, chỉ train trên train Kegg50k. Reciprocal rank lấy trung bình 3 seed |
| KLaR | 3 seed, cùng encoder PubMedBERT |
| Pop | Độ phổ biến của ứng viên trong quan hệ đó |
| PC / AA | Số hàng xóm chung; Adamic–Adar |
| **PPR** | Personalized PageRank với toán tử APPNP của FL++ (α = 0.15, K = 10) |
| **PPR-rw** | PPR random-walk cổ điển (α = 0.15, K = 20) |
| **nncopy** | Mượn cạnh của 10 node có tên gần nhất (PubMedBERT), trọng số cosine |
| DWPC | Chỉ trên N: mọi metapath của A4, lấy **metapath tốt nhất trên chính dữ liệu đánh giá** (có lợi cho baseline) |

Mọi đặc trưng đồ thị chỉ dùng đồ thị train Kegg50k.

**Giao thức:**
- **Slot protocol (`--typed 2`)**: ứng viên = các node từng điền vào "ô" (quan hệ r, phía đầu/đuôi) trong train, cộng
  đáp án. Xếp hạng filtered, hoà tính nửa hạng. Baseline phá hoà bằng Pop.
- **Chỉ số:** MRR. Cả hai chiều: *side0* = cho đuôi, đoán đầu; *side1* = cho đầu, đoán đuôi.
- **CI95:** bootstrap theo thực thể query (nhóm = chiều × node query), 2,000 lần lặp.
- Kiểm tra DWPC dùng file A4 với giao thức `typed = 1` (xếp hạng mọi node cùng loại), nên số FL++ ở đó khác số chính.

---

## 6. Tiêu chí đăng ký trước

Ba điều kiện cho mỗi tiêu chí: (i) MRR FL++ − MRR baseline mạnh nhất > 0; (ii) cận dưới CI95 > 0; (iii) seed FL++ tệ
nhất vẫn hơn baseline mạnh nhất.

- **P1** — V, gộp hai chiều, lát không đường ≤ 2 và sạch lexical.
- **P2** — N, gộp `ded_clean` + `dg` sạch, hai chiều, lát không đường ≤ 2.
- **P3** (đối chứng) — lát **có** đường: FL++ không cần thắng; báo cáo nguyên trạng.

Case study **đạt chỉ khi P1 và P2 cùng đạt**. Kết quả theo từng ô (quan hệ × chiều) chỉ để mô tả. Không được thêm lát
hay ngưỡng mới sau khi nhìn V hoặc N.

---

## 7. Kết quả

### 7.1. P1 — Kegg50k valid (ĐẠT)

| Lát | n | FL++ | PPR | nncopy | PPR-rw | KLaR | Pop | PC | AA | Δ vs mạnh nhất [CI95] |
|---|---|---|---|---|---|---|---|---|---|---|
| **Không đường, sạch (P1)** | 3,076 | **0.397** | 0.362 | 0.355 | 0.309 | 0.257 | 0.060 | 0.036 | 0.036 | **+0.035 [+0.021, +0.049]** |
| └ side0 (đoán đầu) | 1,538 | 0.469 | 0.439 | **0.535** | 0.361 | 0.306 | 0.055 | 0.045 | 0.045 | −0.066 vs nncopy |
| └ side1 (đoán đuôi) | 1,538 | **0.325** | 0.285 | 0.175 | 0.258 | 0.208 | 0.064 | 0.026 | 0.026 | +0.040 [+0.021, +0.060] |
| Có đường (đối chứng) | 2,914 | 0.581 | **0.671** | 0.388 | 0.564 | 0.371 | 0.084 | 0.419 | 0.415 | −0.090 |
| Toàn bộ V | 6,000 | 0.486 | **0.511** | 0.371 | 0.433 | 0.312 | 0.071 | 0.222 | 0.220 | −0.025 |

- Trên lát không đường, PC/AA rơi về mức gần Pop (0.036), đúng như dự đoán "đồ thị mù".
- FL++ thắng ở 1,497 dòng, thua ở 1,019 dòng.
- Thắng gộp **đến từ chiều side1**. Ở side0, nncopy (mượn cạnh theo tên) thắng FL++.
- Trên toàn bộ V (không cắt lát), PPR thắng FL++. Như vậy FL++ không phải tốt hơn nói chung; lợi thế của nó tập trung
  ở vùng không có đường ngắn.

### 7.2. P2 — Cạnh mới KEGG-2026 (ĐẠT, sát ngưỡng)

| Lát | n | FL++ | PPR-rw | PPR | nncopy | KLaR | Pop | PC | AA | Δ vs mạnh nhất [CI95] |
|---|---|---|---|---|---|---|---|---|---|---|
| **Gộp, không đường (P2)** | 2,954 | **0.093** | 0.085 | 0.077 | 0.061 | 0.058 | 0.028 | 0.020 | 0.020 | **+0.008 [+0.001, +0.016]** |
| Gộp, có đường (đối chứng) | 378 | 0.322 | 0.399 | **0.422** | 0.149 | 0.125 | 0.021 | 0.356 | 0.387 | −0.100 |

Theo từng ô (lát không đường, chỉ mô tả):

| Ô | n | FL++ | Baseline mạnh nhất | Δ [CI95] |
|---|---|---|---|---|
| `ded_clean` side0 (bệnh → ?thuốc) | 1,034 | **0.067** | PPR-rw 0.060 | +0.007 [−0.005, +0.018] |
| `ded_clean` side1 (thuốc → ?bệnh) | 1,034 | 0.138 | **PPR-rw 0.140** | −0.001 [−0.016, +0.012] |
| `dg` side0 (gen → ?bệnh) | 443 | **0.098** | PPR-rw 0.085 | +0.013 [−0.006, +0.036] |
| `dg` side1 (bệnh → ?gen) | 443 | **0.046** | nncopy 0.037 | +0.009 [−0.008, +0.026] |

- FL++ đứng đầu ở 3/4 ô, nhưng **không ô nào có CI > 0 riêng lẻ**. Chỉ khi gộp mới đạt; cận dưới CI chỉ +0.0007.
- MRR tuyệt đối trên cạnh mới thấp (≈ 0.09): đây là bài toán khó với mọi phương pháp.

### 7.3. Kiểm tra DWPC (giao thức typed = 1, lát không đường)

| Tập | FL++ | DWPC tốt nhất |
|---|---|---|
| `ded_clean` | **0.099** | 0.077 (`dwpc_ded_ded_ded`) |
| `dg` sạch | **0.071** | 0.043 (`dwpc_dg_dg_dg`) |

Dù DWPC được chọn metapath ngay trên dữ liệu đánh giá (thiên vị baseline), FL++ vẫn cao hơn. Phần này không có CI.

---

## 8. Kết luận

1. **Giả thuyết H được xác nhận trên hai tập độc lập** với tập sinh ra giả thuyết: valid Kegg50k (P1, rõ) và cạnh mới
   KEGG-2026 (P2, sát ngưỡng).
2. **FL++ và các phương pháp đồ thị bổ sung cho nhau.** Có đường ngắn → PPR thắng rõ (≈ 0.09–0.10 MRR). Không có đường
   ngắn → FL++ thắng mọi baseline, gồm PPR, PPR-rw, nncopy, DWPC và KLaR.
3. Cơ chế có lý do *trước*: khi đồ thị không có đường nối, chỉ text và biểu diễn đã học mới mang tín hiệu. Đây là
   khác biệt với các case study trước, nơi lát thắng thường được tìm ra sau khi nhìn kết quả.
4. Vùng này **không nhỏ**: khoảng một nửa cạnh valid và gần 9/10 cạnh mới KEGG-2026 nằm trong đó.

**Câu nên viết:** "When the answer has no path of length ≤ 2 to the query in the training graph, FL++ ranks it better
than every graph heuristic (PPR, DWPC), name-based copying and KLaR — confirmed on Kegg50k validation and, narrowly, on
KEGG edges curated after the snapshot; where short paths exist, PPR remains stronger."

**Câu không nên viết:** "FL++ outperforms PPR on Kegg50k" (sai trên toàn bộ V); "a router choosing PPR or FL++ improves
results" (xem mục 9); "FL++ wins in every relation/direction" (side0 của V thua nncopy; không ô nào của N đạt riêng).

---

## 9. Giới hạn

- **Lần thử thứ 7.** Các case study #1–#6 phần lớn thất bại. Giả thuyết sinh ra từ test Kegg50k (+0.027, chỉ là khám
  phá). Bài viết phải nêu điều này.
- **P2 qua sát ngưỡng** (cận dưới CI +0.0007) và mức tăng tuyệt đối nhỏ (+0.008 MRR). P1 mạnh hơn nhiều.
- **Không đồng đều theo chiều:** trên V, side0 thua nncopy (0.469 vs 0.535); toàn bộ phần thắng gộp đến từ side1.
- **Checkpoint FL++/KLaR được chọn theo MRR trên toàn bộ valid** (không theo lát này). Điều này có thể làm P1 hơi lạc
  quan cho mô hình học. Nó không ảnh hưởng P2.
- **Không thể dùng như một bộ định tuyến ở mức query.** Muốn biết "có đường ≤ 2 hay không" cần biết đáp án, nên quy tắc
  "PPR khi có đường, FL++ khi không" không áp dụng được lúc dự đoán. Kết quả là phân tích theo lát, không phải phương pháp.
- **Chỉ Kegg50k.** Hetionet và PrimeKG chưa kiểm (trên Hetionet PPR vốn yếu, nncopy là baseline mạnh nhất).
- Kiểm tra DWPC dùng giao thức khác (typed = 1) và không có CI.
- Các giới hạn chung của dữ liệu KEGG-2026 (tái phát hiện chứ không phải khoa học mới; lỗi ID gen bị cắt trong
  DRUG_TARGET_GENE): xem báo cáo 3A, mục 8.

---

## 10. Phụ lục: tái lập

Chạy từ `/home/anhlq/Documents/2026-ltt` bằng `FuseLinker2026/.venv/bin/python`.

| Thành phần | Đường dẫn |
|---|---|
| Đăng ký trước | `case-study/nopath_cs7/PREREG.md` |
| Rank V (slot protocol) | `case-study/kegg50k/scripts/score_new_edges.py --set kegg_valid --typed 2` → `case-study/kegg50k/out/kegg_valid__typed2.npz` (set `kegg_valid` được thêm vào script cho case study này) |
| Rank N | `case-study/kegg50k/out/{ded_clean,dg_strict}__typed2.npz` (từ 3A) |
| DWPC + FL++ typed = 1 | `case-study/kegg50k/out_A4/{ded_clean,dg_strict}__side{0,1}.npz` |
| Cờ rò rỉ tên đồng nghĩa | `case-study/kegg50k/out_A4/synleak_flags.npz` |
| Đánh giá | `case-study/nopath_cs7/scripts/cs7_eval.py` → `case-study/nopath_cs7/out/cs7_eval.txt` |
| Tóm tắt kết quả gốc | `case-study/nopath_cs7/KET_QUA.md` |
