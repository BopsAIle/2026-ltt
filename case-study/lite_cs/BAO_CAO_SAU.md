# Đào sâu case study #9 và #10 — PrismLink-Lite

Tiếp theo [`KET_QUA.md`](KET_QUA.md). Năm phân tích bổ sung, chạy ngày **2026-12-19**:

| Mã | Câu hỏi | Tệp kết quả |
|---|---|---|
| D1 | Lite có còn thắng khi đối thủ không phải PPR mà là **20 mô hình**, gồm 10 KGE cổ điển đã tinh chỉnh? | `out/deep_D1_rivals.txt` |
| D2 | **Bộ phận nào** của Lite tạo ra lợi thế? | `out/deep_D2_decompose.txt`, `out/deep_D2_ablation.txt` |
| D3 | Lợi thế **nằm ở đâu** — loại truy vấn nào? | `out/deep_D3_slices.txt` |
| D4 | Các liên kết **mới** Lite đề xuất có đúng không, đối chiếu KEGG hôm nay? | `out/deep_D4_novel_*.txt` |
| D5 | Lite **hỏng ở đâu**, có quy luật không? | `out/deep_D5_errors.txt` |

**Kết luận đã thay đổi sau khi đào sâu.** Trước đó #9 trông mạnh hơn #10. Sau năm phân tích này thì
ngược lại về mặt *thực tiễn*: #9 là kết quả benchmark mạnh hơn, nhưng **#10 mới là case study có giá
trị ứng dụng thật**, vì chỉ #10 chuyển được lợi thế đó thành những dự đoán mới mà KEGG sau này xác nhận.

---

## D1. Thử lại với 20 đối thủ, trong đó có 10 KGE cổ điển đã tinh chỉnh

Trong `KET_QUA.md`, Lite chỉ phải đấu 7 baseline không học. Đó là sân chơi dễ. Ở đây Lite đấu thêm:
10 mô hình KGE cổ điển (TransE, TransR, RotatE, DistMult, ComplEx, Analogy, RESCAL, ProjE, ConvE,
R-GCN) đã dò siêu tham số (dim × lr × N3, chọn theo valid MRR, 3 seed — `baselines_kge/`), cùng
PrismLink, FL++ v1 và KLaR. Tất cả trên **cùng giao thức untyped** của Bảng 1 trong bài báo.

Điều này quan trọng vì memory dự án ghi: trên toàn bộ Kegg50k, **ComplEx 0.579 > FL++ 0.491**.
Nghĩa là KGE cổ điển từng đánh bại mô hình tiền nhiệm, nên bắt buộc phải kiểm tra.

### #9 — DRUG_TARGET_GENE

Chiều **thuốc → gen** (650 cạnh test):

| # | Mô hình | MRR | H@1 | H@10 |
|---:|---|---:|---:|---:|
| **1** | **PrismLink-Lite** | **0.9127** | **0.860** | **0.968** |
| 2 | R-GCN (tinh chỉnh) | 0.8899 | 0.825 | 0.952 |
| 3 | ComplEx (tinh chỉnh) | 0.8877 | 0.832 | 0.954 |
| 4 | RESCAL | 0.8845 | 0.823 | 0.945 |
| 5 | DistMult | 0.8831 | 0.826 | 0.942 |
| 6 | Analogy | 0.8824 | 0.818 | 0.949 |
| 7 | PrismLink | 0.8799 | 0.797 | 0.963 |
| 10 | PPR | 0.8713 | 0.834 | 0.937 |
| 16 | KLaR | 0.6724 | 0.406 | 0.886 |

Hiệu số có CI95 dương với **cả năm** đối thủ mạnh nhất: R-GCN +0.0228 [+0.0106,+0.0349],
ComplEx +0.0250 [+0.0137,+0.0367], RESCAL +0.0282, DistMult +0.0296, Analogy +0.0303. **Hạng 1/21.**

Chiều **gen → thuốc**: Lite cũng hạng 1/21 (0.7732), nhưng **không tách được khỏi DistMult**
(+0.0068, CI95 [−0.0142,+0.0307]) và Analogy (+0.0158, CI95 [−0.0039,+0.0392]). Chỉ thắng có ý nghĩa
trước RESCAL, PrismLink, R-GCN. → Ở chiều này, phát biểu đúng là *"ngang bằng DistMult đã tinh chỉnh,
hơn phần còn lại"*, không phải *"thắng tất cả"*.

### #10 — DISEASE_GENE

Chiều **gen → bệnh** (chiều đã tiền đăng ký):

| # | Mô hình | MRR | H@1 | H@10 |
|---:|---|---:|---:|---:|
| **1** | **PrismLink-Lite** | **0.4255** | **0.236** | **0.627** |
| 2 | PrismLink | 0.3930 | 0.209 | 0.591 |
| 3 | FL++ v1 | 0.3640 | 0.132 | 0.614 |
| 4 | ComplEx | 0.3537 | 0.191 | 0.586 |
| 5 | RotatE | 0.3505 | 0.209 | 0.577 |
| 6 | PPR-rw | 0.3450 | 0.227 | 0.555 |
| 19 | KLaR | 0.1499 | 0.014 | 0.377 |

Thắng có ý nghĩa **cả năm** đối thủ mạnh nhất: PrismLink +0.0325 [+0.0054,+0.0596],
FL++ v1 +0.0615, ComplEx +0.0718, RotatE +0.0750, PPR-rw +0.0805. **Hạng 1/21.**

Chiều **bệnh → gen**: hạng 1/21 (0.2626) nhưng chỉ thắng có ý nghĩa R-GCN; PrismLink, ComplEx,
TransE, Analogy đều nằm trong CI.

> **Tóm lại D1:** Lite đứng hạng 1 trong cả bốn ô, nhưng chỉ có **hai ô** là thắng cách biệt có ý
> nghĩa trước mọi đối thủ: *thuốc → gen* (#9) và *gen → bệnh* (#10). Hai ô còn lại là ngang bằng
> với KGE cổ điển đã tinh chỉnh. Đây là phát biểu chính xác nên dùng trong bài báo.

## D2. Lợi thế đến từ đâu

### D2a. Phân rã điểm số của chính mô hình đã huấn luyện

Điểm triển khai = `decoder` + `blend × kênh cấu trúc`, với `blend = 0.40` chọn trên valid ở Stage 3.
Chấm lại cùng bộ trọng số theo ba cách:

| | thuốc → gen | gen → thuốc | bệnh → gen | gen → bệnh |
|---|---:|---:|---:|---:|
| **đầy đủ (triển khai)** | **0.9130** | **0.7741** | **0.2771** | **0.4260** |
| chỉ decoder nơ-ron | 0.8992 | 0.7503 | 0.2550 | 0.3772 |
| chỉ kênh cấu trúc | 0.8672 | 0.7118 | 0.2163 | 0.3649 |
| đầy đủ − chỉ decoder | +0.0138 | +0.0237 | +0.0221 | **+0.0489** |
| đầy đủ − chỉ cấu trúc | +0.0458 | +0.0623 | +0.0608 | +0.0611 |

Tất cả hiệu số đều có CI95 dương. **Không nửa nào một mình đạt được điểm triển khai.** Riêng ở ô
quan trọng nhất của #10 (gen → bệnh), chỉ decoder được 0.3772 — vẫn trên ComplEx 0.3537 nhưng thấp
hơn hẳn 0.4260 của bản trộn. Nói cách khác, **phần lớn khoảng cách của #10 đến từ việc trộn**, không
phải từ một nhánh riêng lẻ.

### D2b. Ablation huấn luyện lại (3 seed, cùng ngân sách)

| Biến thể bị bỏ | thuốc → gen | gen → thuốc | bệnh → gen | gen → bệnh |
|---|---:|---:|---:|---:|
| **kênh cấu trúc** (`--use_struct_pairwise 0`) | **−0.0186** ✓ | **−0.0288** ✓ | **−0.0284** ✓ | **−0.0322** ✓ |
| embedding id (`--use_e_id 0`) | −0.0136 ✓ | −0.0381 ✓ | −0.0207 ns | +0.0160 ns |
| Stage-1A InfoNCE (`--stage1a_steps 0`) | −0.0038 ns | +0.0057 ns | +0.0034 ns | −0.0090 ns |
| nhánh RotatE (`--use_rotate 0`) | +0.0029 ns | −0.0026 ns | +0.0114 ns | +0.0052 ns |

(✓ = CI95 không chứa 0; dấu âm = bỏ đi thì kém đi.)

Ba điều đáng nói:

1. **Kênh cấu trúc là thành phần duy nhất không thể bỏ** — bỏ đi là mất 0.019–0.032 ở *cả bốn ô*,
   đều có ý nghĩa thống kê.
2. **Stage-1A InfoNCE không đóng góp gì trên Kegg50k.** Đây là bước căn chỉnh văn bản ↔ đồ thị mà
   ghi chép dự án cho là quan trọng — nhưng nó quan trọng cho **PrimeKG lát cắt nút mới (c2)**,
   còn ở hai case study này (nút đều đã thấy trong train) nó vô tác dụng.
3. **Nhánh RotatE cũng không đóng góp gì** ở cả bốn ô. Tức là với riêng hai bài toán này, Lite
   **vẫn còn cắt gọn được nữa** — đúng tinh thần "Lite" mà dự án đang theo đuổi.

## D3. Lợi thế nằm ở loại truy vấn nào

Chia theo ba tiêu chí quyết định việc một phương pháp rẻ tiền *có thể* hoạt động hay không.

### #9 — thuốc → gen

| Lát cắt | n | Lite | Đối thủ mạnh nhất | Chênh lệch |
|---|---:|---:|---|---|
| tất cả | 650 | 0.9127 | R-GCN 0.8899 | +0.0228 ✓ |
| **thuốc ít dữ liệu (bậc ≤ 5)** | 264 | **0.8527** | PrismLink 0.8014 | **+0.0513** ✓ |
| đáp án phổ biến (bậc > 20) | 498 | 0.9559 | R-GCN 0.9439 | +0.0120 ✓ |
| có đường ≤ 2 bước | 440 | 0.9166 | PrismLink 0.9071 | +0.0094 ns |
| **không có đường ≤ 2 bước** | 210 | 0.9045 | R-GCN 0.9155 | **−0.0110** ns |
| đáp án hiếm (bậc ≤ 5) | 36 | 0.6530 | ComplEx 0.6846 | −0.0316 ns |

Lợi thế lớn nhất và chắc chắn nhất nằm ở **thuốc được nghiên cứu ít** (≤ 5 đích đã biết): +0.0513.
Đó đúng là tình huống thực tiễn cần mô hình nhất — thuốc mới, thuốc ít tài liệu.

Đáng chú ý: giả thuyết "Lite thắng khi không có đường đi ngắn" (vốn là nền của case study #7 cũ)
**không đúng ở đây** — ở lát cắt không có đường ≤ 2 bước, Lite còn hơi kém R-GCN.

### #10 — gen → bệnh

| Lát cắt | n | Lite | Đối thủ mạnh nhất | Chênh lệch |
|---|---:|---:|---|---|
| tất cả | 220 | 0.4255 | PrismLink 0.3930 | +0.0325 ✓ |
| **đáp án bậc 6–20** | 86 | 0.4203 | PrismLink 0.3560 | **+0.0643** ✓ |
| **gen ít dữ liệu (bậc ≤ 5)** | 117 | 0.4672 | PrismLink 0.4198 | **+0.0474** ✓ |
| có đường ≤ 2 bước | 107 | 0.5444 | RotatE 0.4933 | +0.0511 ns |
| không có đường ≤ 2 bước | 113 | 0.3129 | PrismLink 0.3022 | +0.0107 ns |
| **đáp án hiếm (bậc ≤ 5)** | 81 | 0.3877 | PPR 0.4639 | **−0.0762 ✗** |

**Đây là điểm yếu quan trọng nhất tìm được:** với các **bệnh hiếm** (bậc ≤ 5, tức rất ít gen đã biết),
Lite **thua PPR có ý nghĩa thống kê** (−0.0762, CI95 [−0.1582, −0.0011]). Mà bệnh hiếm lại chính là
nhóm mà di truyền lâm sàng cần nhất. Phải nói rõ điều này trong bài báo, không được lờ đi.

## D4. Các dự đoán **mới** có đúng không — đối chiếu KEGG hôm nay

Phần đánh giá giữ-lại hỏi "mô hình xếp hạng cạnh ta giấu đi ở đâu". Phòng thí nghiệm hỏi ngược lại:
"trong những liên kết **chưa ai biết** mà mô hình đề xuất, bao nhiêu cái là thật?"

Cách làm: với mỗi thực thể truy vấn, xếp hạng toàn bộ ứng viên, **bỏ mọi ứng viên đã là cạnh trong
Kegg50k** (nên cái còn lại là đề xuất mới hoàn toàn), lấy top-k, rồi đối chiếu với
`new_edge_sets.json` — tập các cạnh KEGG **đang có hôm nay** nhưng Kegg50k không chứa.
Vì KEGG chỉ ghi những gì đã được giám tuyển, con số này là **cận dưới**.

### #10 — DISEASE_GENE (1.193 cạnh đối chiếu, 1.016 trong đó là KEGG thêm sau 2020)

| Mô hình | P@1 | P@5 | P@10 | P@20 | số đề xuất được xác nhận (top-20) |
|---|---:|---:|---:|---:|---:|
| **PrismLink-Lite** | **0.0211** | **0.0129** | **0.0089** | **0.0058** | **148** |
| DistMult (tinh chỉnh) | 0.0151 | 0.0099 | 0.0072 | 0.0046 | 119 |
| ComplEx (tinh chỉnh) | 0.0151 | 0.0093 | 0.0071 | 0.0043 | 117 |
| R-GCN (tinh chỉnh) | 0.0145 | 0.0086 | 0.0063 | 0.0044 | 105 |
| PPR | 0.0127 | 0.0084 | 0.0063 | 0.0046 | 104 |
| PPR-rw | 0.0109 | 0.0076 | 0.0053 | 0.0039 | 88 |
| nncopy | 0.0097 | 0.0075 | 0.0050 | 0.0032 | 83 |
| Adamic–Adar | 0.0006 | 0.0025 | 0.0022 | 0.0017 | 36 |
| pop | 0.0006 | 0.0004 | 0.0005 | 0.0005 | 8 |
| ngẫu nhiên | 0.0001 | 0.0001 | 0.0001 | 0.0001 | — |

Bootstrap ghép cặp theo thực thể truy vấn: Lite **thắng có ý nghĩa mọi đối thủ** ở P@5, P@10, P@20
(vs DistMult P@10 +0.0018 [+0.0007,+0.0028]; vs ComplEx +0.0019 [+0.0010,+0.0028]; vs R-GCN +0.0026
[+0.0015,+0.0037]; vs PPR +0.0027 [+0.0014,+0.0040]). Chỉ ở P@1 so với ComplEx là chưa tách được
(+0.0060, CI chứa 0). Độ làm giàu so với ngẫu nhiên: **53,7×**.

R-GCN — mô hình KGE cổ điển mạnh nhất trên valid (MRR 0.5839) — chỉ xác nhận được 105 cạnh, thua Lite
có ý nghĩa ở cả bốn mức k. Đây là phép thử khó nhất của D4 và Lite vẫn giữ vị trí dẫn đầu.

Và quan trọng nhất: cột "chỉ tính cạnh thêm sau 2020" gần như không giảm (P@1 0.0187 so với 0.0211),
tức **các đề xuất được xác nhận hầu hết là liên kết KEGG mới bổ sung về sau**, không phải liên kết
cũ bị bỏ sót. Một số ví dụ đã được xác nhận (dấu * = KEGG thêm sau 2020):

| Bệnh | Gen Lite đề xuất | |
|---|---|---|
| Tuberculosis | IFNG | * |
| Cytochrome c oxidase deficiency | COA6 | * |
| Hepatocellular carcinoma | APC | * |
| Hypogonadotropic hypogonadism | FSHB | * |
| Optic atrophy | AFG3L2 | * |
| Deafness, autosomal recessive | PDZD7 | * |
| Ovarian cancer | AKT1 | * |
| Disorders of mitochondrial fatty-acid oxidation | ACADSB | * |

### #9 — DRUG_TARGET_GENE: **kết quả âm tính**

| Mô hình | P@1 | P@5 | P@10 | P@20 |
|---|---:|---:|---:|---:|
| Adamic–Adar | **0.0308** | 0.0106 | 0.0065 | 0.0039 |
| ComplEx | 0.0231 | **0.0148** | **0.0094** | 0.0057 |
| DistMult | 0.0180 | 0.0112 | 0.0077 | 0.0050 |
| R-GCN | 0.0170 | 0.0097 | 0.0077 | 0.0049 |
| PrismLink-Lite | 0.0148 | 0.0110 | 0.0083 | **0.0058** |
| PPR | 0.0081 | 0.0131 | 0.0090 | **0.0062** |

Lite **thua** ComplEx ở P@1/P@5/P@10 (CI âm), thua Adamic–Adar ở P@1, thua PPR ở P@5/P@10; chỉ thắng
R-GCN và DistMult từ P@10 trở đi.
Tức là **lợi thế xếp hạng trên dữ liệu giữ lại của #9 KHÔNG chuyển thành khả năng đề xuất đích
tác dụng mới tốt hơn.**

Một lưu ý giảm nhẹ, nhưng không xoá được kết luận: trong 1.509 cạnh đối chiếu của quan hệ này, có
870 thuộc nhóm `truncation_fix` — cạnh vốn đã tồn tại nhưng bị cắt khi dựng bộ dữ liệu, thường là
những cạnh "hiển nhiên" nên thiên vị các phương pháp cấu trúc thuần. Nhóm thật sự mới (sau 2020) chỉ
có 75 cạnh, quá ít để phân biệt (P@1 ≈ 0,001 cho mọi mô hình). Vì vậy D4 cho #9 nên được báo cáo là
**"không kết luận được, nghiêng về âm tính"**, chứ không phải bằng chứng mạnh theo chiều nào.

## D5. Lite hỏng ở đâu

### Phân bố hạng (giao thức ràng buộc kiểu)

| | hạng 1 | 2–3 | 4–10 | 11–50 | 51–200 | > 200 |
|---|---:|---:|---:|---:|---:|---:|
| thuốc → gen, Lite | **86,2%** | 4,5% | 2,9% | 1,7% | 0,5% | 0,9% |
| thuốc → gen, PPR | 83,4% | 5,8% | 4,5% | 4,8% | 0,6% | 0,9% |
| gen → bệnh, Lite | **23,6%** | 12,3% | 14,5% | 23,2% | 5,9% | 8,2% |
| gen → bệnh, PPR-rw | 22,7% | 18,2% | 14,5% | 20,5% | 12,3% | 11,8% |

### Lỗi có quy luật không

* #9 thuốc → gen: chỉ **9/650 (1,4%)** truy vấn bị xếp > 50, và **67%** trong số đó PPR cũng hỏng
  → phần lớn là ca khó với mọi phương pháp.
* #9 gen → thuốc: 51/650 (7,8%) hỏng, **82%** PPR cũng hỏng. Quy luật rõ: ca hỏng là
  **gen trung tâm (bậc trung vị 49) ghép với thuốc rất hiếm (bậc trung vị 2)** — ví dụ
  HRH1 → Difeterol (Lite 36, PPR 1), ADRB2 → Racephedrine (Lite 22, PPR 1). Khi một thụ thể nổi
  tiếng phải ghép với một thuốc vô danh, một liên kết cấu trúc duy nhất là quyết định, và PPR
  bắt được còn điểm trộn của Lite thì không.
* #10 bệnh → gen: 69/220 (31,4%) hỏng, 72% PPR cũng hỏng; ca hỏng tập trung ở **đáp án hiếm**
  (bậc trung vị 2 so với 5 toàn cục). Ví dụ điển hình: *L-2-hydroxyglutaric aciduria → L2HGDH*
  (Lite 10, PPR 1), *Eosinophil peroxidase deficiency → EPX* (Lite 8, PPR 1) — những ca mà tên gen
  gần như chứa luôn tên bệnh và cặp bệnh–gen gần như cô lập trong đồ thị.

Kết luận D5 khớp với D3: **điểm yếu duy nhất có hệ thống của Lite là các đáp án bậc rất thấp (1–2)**,
nơi một cạnh cấu trúc đơn lẻ đủ để trả lời và việc trộn nhiều tín hiệu lại làm loãng tín hiệu đó.
Đây là gợi ý cải tiến cụ thể: thêm một quy tắc ưu tiên khi ứng viên có đúng một liên kết cấu trúc
mạnh với truy vấn.

---

## Phán quyết sau khi đào sâu

| | Case study #9 (thuốc–đích) | Case study #10 (gen–bệnh) |
|---|---|---|
| Thắng 7 baseline rẻ tiền (test) | ✅ cả 2 chiều, CI dương | ✅ cả 2 chiều, CI dương |
| Thắng 20 đối thủ kể cả KGE tinh chỉnh | ✅ chiều thuốc→gen; **ngang DistMult** ở chiều ngược | ✅ chiều gen→bệnh; ngang ComplEx ở chiều ngược |
| Mọi seed đều thắng | ✅ | ✅ |
| Lợi thế tập trung ở nhóm đáng giá | ✅ thuốc ít dữ liệu (+0.051) | ✅ gen ít dữ liệu (+0.047) |
| Có ô thua rõ | ⚠️ không có đường ≤2 bước (ns) | ❌ **bệnh hiếm, thua PPR −0.076** |
| Đề xuất liên kết **mới** đúng hơn đối thủ | ❌ **không** (ComplEx/AA/PPR tốt hơn) | ✅ **có**, thắng mọi đối thủ, 148 cạnh được KEGG xác nhận |
| Xác nhận trên dữ liệu tương lai | ⚠️ n=75, không kết luận được | ⚠️ lát cắt tiền đăng ký n=74 hạng 2; các lát cắt lớn hơn hạng 1 |

**Nên viết vào bài báo như thế nào:**

* **#9** là bằng chứng *benchmark*: trên một nhiệm vụ cụ thể, có ý nghĩa dược học, Lite vượt 10 mô
  hình KGE đã tinh chỉnh và PrismLink, với khoảng cách lớn nhất ở nhóm thuốc ít dữ liệu. Không nên
  quảng cáo nó như công cụ khám phá đích tác dụng mới — D4 không ủng hộ điều đó.
* **#10** là bằng chứng *ứng dụng*: Lite xếp hạng gen–bệnh tốt nhất trong 21 phương pháp, **và** các
  liên kết mới nó đề xuất được KEGG xác nhận nhiều hơn mọi đối thủ. Nhưng phải kèm cảnh báo: với
  bệnh hiếm, PPR tốt hơn.
* **Lite còn cắt gọn được nữa** cho hai nhiệm vụ này: Stage-1A InfoNCE và nhánh RotatE không đóng
  góp gì có ý nghĩa trên Kegg50k (chúng chỉ cần cho lát cắt nút mới của PrimeKG). Kênh cấu trúc là
  thứ duy nhất không bỏ được.

## Chạy lại

```bash
cd /home/anhlq/Documents/2026-ltt
PY="PYTHONPATH=. FuseLinker2026/.venv/bin/python"
# D1
$PY case-study/lite_cs/scripts/deep_rivals.py   DRUG_TARGET_GENE DISEASE_GENE
# D2
./case-study/lite_cs/scripts/train_abl.sh                      # 12 lần train, ~45 phút
$PY case-study/lite_cs/scripts/deep_ablation.py DRUG_TARGET_GENE DISEASE_GENE
$PY case-study/lite_cs/scripts/deep_decompose.py DRUG_TARGET_GENE DISEASE_GENE
# D3 / D5
$PY case-study/lite_cs/scripts/deep_slices.py   DRUG_TARGET_GENE DISEASE_GENE
$PY case-study/lite_cs/scripts/deep_errors.py   DRUG_TARGET_GENE DISEASE_GENE
# D4 (cần checkpoint KGE)
./case-study/lite_cs/scripts/train_kge_ckpt.sh
$PY case-study/lite_cs/scripts/deep_novel.py DISEASE_GENE      --models=lite,ComplEx,DistMult,ppr,pprrw,nncopy,aa
$PY case-study/lite_cs/scripts/deep_novel.py DRUG_TARGET_GENE  --models=lite,ComplEx,DistMult,ppr,pprrw,nncopy,aa
```

Thay đổi ngoài thư mục `case-study/lite_cs/`: thêm cờ `--save_ckpt` vào
`baselines_kge/run_kge.py` (bản gốc ở `.bak_ckpt`) để lấy được **điểm số** chứ không chỉ hạng của
ComplEx/DistMult/R-GCN, phục vụ D4. Không sửa gì khác.
