# Bước 1: Sửa cách đo trên SuppKG

*Ngày 2026-11-02.*

Số liệu tính trực tiếp từ `FuseLinker2026/fuselinker/suppkg/{train,valid,test}.tsv` bằng script [`scripts/step1_tags_baselines.py`](scripts/step1_tags_baselines.py). Kết quả nằm trong [`outputs/`](outputs/).

Tên thuốc và bệnh trong các ví dụ được suy từ mã UMLS theo trí nhớ, vì máy chưa có file tên. Các tên này khớp với cạnh TREATS tương ứng nên khá chắc, nhưng cần UMLS để xác nhận.

Bước 1 **không sửa dữ liệu và không train lại**. Nó chỉ thay cách đọc kết quả: thay vì một con số MRR cho cả tập test, ta có một bảng điểm tách theo từng loại câu hỏi.

---

## 1. Mục tiêu

Trả lời câu hỏi: **mô hình giỏi thật, hay chỉ giỏi chép?**

Hiện tại 39.3% cạnh test của SuppKG có thể trả lời bằng cách lật ngược một cạnh đã có trong train. Vì vậy MRR tổng trộn lẫn hai thứ:

- **điểm "chép"**: dùng lại thứ đã thấy;
- **điểm "suy luận"**: dự đoán được quan hệ chưa thấy.

Với bài toán tìm thuốc mới, chỉ điểm "suy luận" mới có giá trị.

---

## 2. Nhắc lại cách chấm điểm

### 2.1. Mỗi cạnh test sinh ra 2 câu hỏi

Ví dụ với cạnh test (Memantine, TREATS, Alzheimer):

| Câu hỏi | Đáp án |
|---|---|
| (Memantine, TREATS, **?**): thay đuôi | Alzheimer |
| (**?**, TREATS, Alzheimer): thay đầu | Memantine |

### 2.2. Mô hình xếp hạng ứng viên

Mô hình chấm điểm cho mọi node rồi sắp xếp từ cao xuống thấp. Hạng của đáp án đúng là thứ ta quan tâm.

**Filtered.** Trước khi tính hạng, bỏ khỏi danh sách các node *cũng là đáp án đúng* đã có trong dữ liệu (train, valid hoặc test). Ví dụ, nếu "Memantine TREATS Sa sút trí tuệ" có thật thì không phạt mô hình vì xếp "Sa sút trí tuệ" trên Alzheimer.

| Hạng ban đầu | Node | Sau khi lọc |
|---|---|---|
| 1 | Sa sút trí tuệ (cũng đúng) | bị bỏ |
| 2 | Chuột | hạng 1 |
| 3 | **Alzheimer** | **hạng 2** |

### 2.3. Từ hạng ra điểm

- Điểm một câu hỏi = **1 / hạng**. Hạng 1 được 1.0, hạng 2 được 0.5, hạng 10 được 0.1.
- **MRR** = trung bình của 1/hạng trên mọi câu hỏi. MRR bằng 1.0 nghĩa là luôn đúng ở vị trí đầu.
- **Hits@k** = tỷ lệ câu hỏi có đáp án nằm trong top k.

### 2.4. So với bao nhiêu ứng viên?

| Giao thức | Ứng viên | Đoán bừa được |
|---|---|---|
| `sampled`: giao thức gốc của FuseLinker | đáp án + 20 node ngẫu nhiên lấy từ các node trong test | MRR 0.174 |
| `full`: dùng trong bước 1 | toàn bộ 43,474 node | MRR ≈ 0.0002 |

Giao thức `sampled` quá dễ. Trên nó, một luật không học gì (đúng loại node + chép cạnh ngược) đã đạt MRR 0.657 và H@10 0.90. Log FuseLinker gốc báo MRR khoảng 0.73. Vì vậy **bước 1 dùng giao thức `full`**. Giao thức `sampled` chỉ giữ lại để so với paper.

---

## 3. Vì sao một con số MRR không đủ

Lấy hai mô hình giả định:

| | Câu chép được (39%) | Câu phải suy luận (61%) | **MRR tổng** |
|---|---|---|---|
| Mô hình A, chỉ giỏi chép | 1.00 | 0.18 | **0.50** |
| Mô hình B, suy luận tốt | 0.70 | 0.37 | **0.50** |

Hai mô hình cùng MRR 0.50, nhưng B suy luận tốt gấp đôi A. Con số tổng không phân biệt được.

---

## 4. Việc 1: gắn nhãn cho từng cạnh valid và test

### 4.1. Định nghĩa nhãn

Với mỗi cạnh (h, r, t), **chỉ so với tập train**. Xét lần lượt từ trên xuống; cạnh khớp điều kiện nào trước thì nhận nhãn đó.

| Thứ tự | Nhãn | Điều kiện | Ví dụ |
|---|---|---|---|
| ① | `reverse` | cạnh ngược (t, r, h) có trong train | train: Vitamin D INTERACTS_WITH Canxi → test: Canxi INTERACTS_WITH Vitamin D |
| ② | `same_pair` | cùng cặp node, khác quan hệ, có trong train (bất kể chiều) | train: X TREATS Y → test: X PREVENTS Y |
| ③ | `alias` | bỏ hậu tố loại node (`_orch`, `_phsu`…) thì cặp khái niệm đã có trong train | train: `C0025242_orch` (memantine) TREATS AD → valid: `C0025242_phsu` (memantine) TREATS AD |
| ④ | `unseen` | h hoặc t không xuất hiện trong train | |
| ⑤ | `clean` | không thuộc nhóm nào ở trên | |

Giải thích từng nhãn:

- **`reverse`:** mô hình đã thấy đúng sự thật này, chỉ là viết theo chiều kia. Với hai quan hệ hai chiều COEXISTS_WITH và INTERACTS_WITH, lật ngược là đúng hiển nhiên.
- **`same_pair`:** mô hình biết sẵn hai node này có liên hệ, chỉ cần đoán loại quan hệ.
- **`alias`:** SuppKG tách một khái niệm thành nhiều node theo loại; 6,127 khái niệm thành 13,229 node. Các node "anh em" có vector văn bản trùng hệt nhau, nên mô hình gần như được cho sẵn đáp án.
  - Ví dụ thật khác: metformin (C0025598), `_phsu` TREATS tiểu đường type 2 nằm trong train, `_orch` TREATS tiểu đường type 2 nằm trong valid.
- **`unseen`:** đồ thị không có thông tin gì về node này. Chỉ embedding văn bản/miền giúp được.
- **`clean`:** mô hình phải thực sự suy luận.

**Vì sao xét theo thứ tự?** Một cạnh có thể thỏa nhiều điều kiện. Xét theo thứ tự thì mỗi cạnh nhận đúng một nhãn, cộng các nhóm lại vừa bằng 100%. Thứ tự đi từ dễ chép nhất đến khó nhất.

**Vì sao chỉ so với train?** Mô hình chỉ học từ train. Rò rỉ nghĩa là đáp án đã nằm sẵn trong thứ mô hình được học.

### 4.2. Tách thêm theo hướng của quan hệ

- **Hai chiều:** COEXISTS_WITH ("được nhắc cùng nhau") và INTERACTS_WITH ("tương tác").
- **Có hướng:** 13 quan hệ còn lại (TREATS, CAUSES, INHIBITS…).

Phần **`clean` có hướng** là chỉ số chính. Phần hai chiều ít giá trị cho bài toán thuốc và là loại cạnh nhiễu nhất: hai chất chỉ cần được nhắc chung một câu là có cạnh.

### 4.3. Kết quả gắn nhãn

| Nhãn | Valid: có hướng | Valid: hai chiều | Valid: tổng | Test: có hướng | Test: hai chiều | Test: tổng | % test |
|---|---|---|---|---|---|---|---|
| `reverse` | 29 | 12,000 | 12,029 | 32 | 11,990 | 12,022 | 39.3 |
| `same_pair` | 1,398 | 181 | 1,579 | 1,375 | 167 | 1,542 | 5.0 |
| `alias` | 821 | 145 | 966 | 813 | 123 | 936 | 3.1 |
| `unseen` | 1,072 | 244 | 1,316 | 1,149 | 230 | 1,379 | 4.5 |
| `clean` | **12,289** | 2,420 | 14,709 | **12,264** | 2,456 | 14,720 | 48.1 |
| Tổng | | | 30,599 | | | 30,599 | 100 |

Valid và test có phân bố gần như giống hệt nhau, nên chọn checkpoint trên valid theo cùng nhãn là hợp lý (mục 8).

Số cạnh `clean` có hướng trên test, theo quan hệ:

| Quan hệ | Số cạnh | | Quan hệ | Số cạnh |
|---|---|---|---|---|
| TREATS | 2,629 | | AUGMENTS | 783 |
| AFFECTS | 2,597 | | DISRUPTS | 721 |
| CAUSES | 1,655 | | PREVENTS | 453 |
| ASSOCIATED_WITH | 990 | | PRODUCES | 383 |
| INHIBITS | 935 | | PREDISPOSES | 257 |
| STIMULATES | 819 | | COMPLICATES | 26 |
| | | | MANIFESTATION_OF | 16 |

### 4.4. File nhãn

Nhãn chỉ phụ thuộc dữ liệu, không phụ thuộc mô hình. Vì vậy tính một lần và dùng chung cho mọi lần chạy:

- [`outputs/valid_tags.tsv`](outputs/valid_tags.tsv)
- [`outputs/test_tags.tsv`](outputs/test_tags.tsv)

Cột: `h`, `r`, `t`, `tag`, `direction`. Thứ tự dòng giống hệt file gốc.

---

## 5. Việc 2: tính MRR riêng cho từng nhóm

Mỗi câu hỏi đã có hạng của đáp án. Gom hạng theo nhãn của cạnh (cả 2 câu hỏi của một cạnh mang nhãn của cạnh đó), rồi tính MRR, H@1, H@10 cho từng nhóm. Mẫu bảng báo cáo:

| Nhóm | Số cạnh test | MRR | H@1 | H@10 |
|---|---|---|---|---|
| Toàn bộ (để so với paper) | 30,599 | | | |
| `reverse` | 12,022 | | | |
| `same_pair` | 1,542 | | | |
| `alias` | 936 | | | |
| `unseen` | 1,379 | | | |
| `clean` hai chiều | 2,456 | | | |
| **`clean` có hướng: chỉ số chính** | **12,264** | | | |

Khi so mô hình mới với mô hình cũ, **nhìn dòng in đậm trước**.

---

## 6. Việc 3: MRR macro (trung bình đều theo quan hệ)

**Vấn đề.** Trong nhóm `clean` có hướng, TREATS có 2,629 cạnh còn PREVENTS chỉ 453. MRR thường cho mỗi cạnh một phiếu, nên quan hệ đông cạnh quyết định kết quả.

**MRR macro** cho mỗi quan hệ một phiếu: tính MRR cho từng quan hệ, rồi lấy trung bình các con số đó.

Ví dụ với 3 quan hệ (số liệu giả định):

| Quan hệ | Số cạnh | MRR |
|---|---|---|
| AFFECTS | 2,597 | 0.40 |
| TREATS | 2,629 | 0.30 |
| PREVENTS | 453 | 0.10 |

- MRR thường = (2,597×0.40 + 2,629×0.30 + 453×0.10) / 5,679 ≈ **0.33**
- MRR macro = (0.40 + 0.30 + 0.10) / 3 = **0.27**

Macro thấp hơn vì nó lộ ra mô hình kém ở PREVENTS ("phòng ngừa"), một quan hệ quan trọng cho bài toán thuốc.

**Cách báo cáo:**

- **Macro 13:** đủ 13 quan hệ có hướng.
- **Macro 11:** bỏ COMPLICATES (26 cạnh) và MANIFESTATION_OF (16 cạnh). Hai quan hệ này quá ít mẫu: đoán đúng thêm 1 cạnh là MRR nhảy cả chục điểm phần trăm.
- Kèm bảng MRR từng quan hệ, ghi rõ số cạnh, để người đọc tự thấy quan hệ nào ít mẫu.

---

## 7. Việc 4: vạch baseline (luật không học gì)

### 7.1. Các baseline

Mỗi baseline cho điểm mọi ứng viên bằng một luật đơn giản, rồi xếp hạng theo đúng giao thức `full` filtered như mô hình.

| Tên trong script | Baseline | Cách cho điểm ứng viên e | Bắt được mẹo gì |
|---|---|---|---|
| `degree` | Phổ biến | số cạnh của e trong train | "đáp án thường là hub" |
| `type` | Đúng loại | tỷ lệ loại node của e ở vị trí đó, với quan hệ r, trong train. Ví dụ đuôi TREATS 40% là `dsyn` thì mọi node `dsyn` được 0.4; hòa thì xếp theo bậc | "TREATS thì đuôi là bệnh" |
| `relpop` | Phổ biến theo quan hệ | số lần e làm đuôi (hoặc đầu) của quan hệ r trong train; hòa thì xếp theo loại | gộp hai mẹo trên |
| `rev_relpop` | Chép ngược + phổ biến theo quan hệ | nếu (e, r, node hỏi) có trong train thì xếp e lên đầu; còn lại như `relpop` | chép sự thật hai chiều |

### 7.2. Kết quả trên test (MRR / H@10, giao thức `full` filtered)

| Nhóm | `degree` | `type` | `relpop` | `rev_relpop` |
|---|---|---|---|---|
| Toàn bộ | 0.008 / 0.013 | 0.012 / 0.028 | 0.028 / 0.056 | **0.414 / 0.435** |
| `reverse` | 0.005 / 0.006 | 0.009 / 0.020 | 0.015 / 0.031 | **0.999 / 1.000** |
| `same_pair` | 0.011 / 0.024 | 0.021 / 0.053 | 0.044 / 0.099 | 0.039 / 0.090 |
| `alias` | 0.015 / 0.019 | 0.017 / 0.042 | 0.053 / 0.089 | 0.051 / 0.088 |
| `unseen` | 0.013 / 0.022 | 0.008 / 0.017 | 0.027 / 0.049 | 0.027 / 0.049 |
| `clean` hai chiều | 0.005 / 0.007 | 0.007 / 0.017 | 0.017 / 0.036 | 0.017 / 0.036 |
| **`clean` có hướng** | 0.011 / 0.018 | 0.015 / 0.035 | **0.040 / 0.078** | 0.037 / 0.075 |

MRR macro của các baseline trên `clean` có hướng:

| Baseline | MRR thường | Macro 13 | Macro 11 |
|---|---|---|---|
| `degree` | 0.011 | 0.007 | 0.008 |
| `type` | 0.015 | 0.016 | 0.016 |
| `relpop` | **0.040** | **0.045** | **0.041** |
| `rev_relpop` | 0.037 | 0.043 | 0.039 |

### 7.3. Đọc bảng baseline

1. **Gần như toàn bộ MRR 0.414 của luật chép đến từ nhóm `reverse`.** Trên nhóm này luật chép đúng 99.9%. Đây là bằng chứng trực tiếp rằng MRR tổng trên SuppKG bị nhóm chép được chi phối.
2. **Trên nhóm `clean` có hướng, luật tốt nhất chỉ đạt MRR 0.040 (H@10 0.078).** Đây là vạch mà mô hình phải vượt rõ. Khoảng cách giữa 0.414 và 0.040 cho thấy hai nhóm khó dễ khác nhau đến mức nào.
3. **Trên `clean`, luật chép thấp hơn một chút so với `relpop` (0.037 so với 0.040).** Theo định nghĩa, đáp án của cạnh `clean` không bao giờ là một cạnh ngược có trong train, nên luật chép chỉ đẩy ứng viên sai lên đầu.
4. **Nhóm `same_pair` và `alias` dễ hơn `clean` một chút** ngay cả với luật đơn giản (0.044–0.053 so với 0.040). Mô hình học được sẽ khai thác hai nhóm này mạnh hơn nhiều, vì nó thấy được cặp node hoặc node anh em.

Tệp hạng chi tiết của các baseline: [`outputs/test_baseline_ranks.tsv`](outputs/test_baseline_ranks.tsv).

---

## 8. Việc 5: chọn checkpoint theo valid `clean` có hướng

**Chọn checkpoint là gì.** Trong lúc train, cứ vài vòng lại chấm trên valid và giữ phiên bản mô hình có điểm valid cao nhất. Chỉ phiên bản đó được chấm trên test.

**Vấn đề nếu chọn theo MRR tổng.** Valid cũng có 39.3% cạnh `reverse` (mục 4.3). Chọn theo MRR tổng là vô tình giữ phiên bản chép giỏi nhất, chưa chắc là phiên bản suy luận giỏi nhất. Kết quả bị lệch ngay từ khâu chọn, trước cả khi chấm test.

**Cách làm:**

- Chọn checkpoint theo **MRR `clean` có hướng trên valid**: 12,289 cạnh, tức 24,578 câu hỏi.
- Nếu chấm `full` trên chừng đó vẫn chậm, lấy một mẫu con **cố định** khoảng 3,000 cạnh `clean` có hướng của valid, với seed cố định, và dùng cùng mẫu đó cho mọi lần chạy.
- Ghi rõ trong báo cáo checkpoint được chọn theo tiêu chí nào.

---

## 9. Đọc kết quả thế nào

### 9.1. Các tình huống thường gặp

| Tình huống | Nghĩa là |
|---|---|
| MRR tổng cao, nhưng `clean` có hướng ≈ 0.040 (vạch `relpop`) | Mô hình chủ yếu chép và học độ phổ biến, chưa học được gì thật |
| Mô hình mới hơn mô hình cũ ở tổng, nhưng bằng nhau ở `clean` có hướng | Phần hơn đến từ chép giỏi hơn; cải tiến không có giá trị thật |
| `unseen` tăng rõ khi thêm embedding văn bản | Embedding văn bản đúng là giúp node mới, đúng lập luận của FuseLinker |
| MRR thường tăng, macro giảm | Mô hình tốt lên ở quan hệ đông cạnh nhưng kém đi ở quan hệ hiếm |
| `alias` cao bất thường so với `clean` | Mô hình đang dựa vào vector văn bản trùng nhau của node anh em |

### 9.2. Quy tắc coi một cải tiến là thật

1. Chạy ít nhất 3 seed khác nhau cho mỗi cấu hình. Chạy lại cùng seed chỉ cho cùng kết quả.
2. Cải tiến được tính khi MRR `clean` có hướng tăng **nhiều hơn độ lệch chuẩn giữa các seed**. Ví dụ dao động ±0.01 thì phải tăng hơn 0.01.
3. Kiểm tra thêm MRR macro 11 không giảm quá mức dao động.

---

## 10. Kiểm tra code đã làm đúng chưa

| # | Kiểm tra | Kết quả mong đợi | Trạng thái |
|---|---|---|---|
| 1 | Đếm nhãn trên test | 12,022 / 1,542 / 936 / 1,379 / 14,720, tổng 30,599 | ✅ đã khớp |
| 2 | Luật chép (`rev_relpop`) trên nhóm `reverse` | H@1 gần 1 | ✅ MRR 0.999, H@10 1.000 |
| 3 | Luật chép trên nhóm `clean` | không cao hơn `relpop`, vì đáp án `clean` không bao giờ chép được | ✅ 0.037 ≤ 0.040 |
| 4 | Code xếp hạng `full` trên đồ thị đồ chơi 5–6 node, hạng đúng tính bằng tay | khớp từng câu hỏi | chưa làm, sẽ làm cùng code đánh giá của FuseLinker+ |
| 5 | Chạy code đánh giá của mô hình với "mô hình giả" cho điểm bằng `relpop` | ra đúng số ở mục 7.2 | chưa làm |

---

## 11. Đã có gì và việc còn lại

**Đã có:**

- [`scripts/step1_tags_baselines.py`](scripts/step1_tags_baselines.py): gắn nhãn valid/test và tính 4 baseline theo nhóm.
  - Chạy bằng `FuseLinker2026/.venv/bin/python -I scripts/step1_tags_baselines.py FuseLinker2026/fuselinker/suppkg solve_suppKG/outputs`.
  - Khoảng vài phút trên CPU.
- [`outputs/valid_tags.tsv`](outputs/valid_tags.tsv), [`outputs/test_tags.tsv`](outputs/test_tags.tsv): file nhãn.
- [`outputs/test_baseline_ranks.tsv`](outputs/test_baseline_ranks.tsv): hạng của từng baseline cho từng câu hỏi test.

**Còn lại, chờ duyệt trước khi code:**

1. Mở rộng phần đánh giá `full` của FuseLinker+ để nhận file nhãn và in các bảng ở mục 5, 6, 7.
2. Thêm cờ chọn checkpoint theo valid `clean` có hướng (mục 8).
3. Test cho kiểm tra số 4 và 5 ở mục 10.
4. Nếu còn checkpoint FuseLinker cũ: chấm lại bằng cách đo mới, encode trên đồ thị train, để biết mô hình hiện tại đứng ở đâu so với vạch 0.040.
