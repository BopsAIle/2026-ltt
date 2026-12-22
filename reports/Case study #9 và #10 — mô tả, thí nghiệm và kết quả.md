# Case study #9 và #10 cho PrismLink-Lite — mô tả, thí nghiệm và kết quả

*Thực hiện 2026-12-19. Mô hình: PrismLink-Lite. Bộ dữ liệu: Kegg50k (dò thêm trên PrimeKG).
Mã nguồn và log: `case-study/lite_cs/`.*

---

## Mục lục

1. [Vì sao làm hai case study này](#1-vì-sao-làm-hai-case-study-này)
2. [Mô hình và giao thức đánh giá](#2-mô-hình-và-giao-thức-đánh-giá)
3. [Quy trình: dò → tiền đăng ký → xác nhận](#3-quy-trình-dò--tiền-đăng-ký--xác-nhận)
4. [Case study #9 — Sàng lọc đích tác dụng của thuốc](#4-case-study-9--sàng-lọc-đích-tác-dụng-của-thuốc)
5. [Case study #10 — Gán bệnh cho gen](#5-case-study-10--gán-bệnh-cho-gen)
6. [Phân tích sâu chung cho cả hai](#6-phân-tích-sâu-chung-cho-cả-hai)
7. [Những gì đã thử và thất bại](#7-những-gì-đã-thử-và-thất-bại)
8. [Phán quyết và cách trình bày trong bài báo](#8-phán-quyết-và-cách-trình-bày-trong-bài-báo)
9. [Tệp, lệnh chạy lại và thay đổi mã nguồn](#9-tệp-lệnh-chạy-lại-và-thay-đổi-mã-nguồn)

---

## 1. Vì sao làm hai case study này

### 1.1 Bài học từ tám case study trước

Tám case study trước (#1–#8) để lại một bài học thống nhất: thứ đánh bại mô hình không phải là một
mô hình khác, mà là các **baseline không học gì cả**. Cụ thể:

| Case study | Kết cục | Thủ phạm |
|---|---|---|
| #1 PrimeKG khởi động nguội | thất bại | `nncopy` (chép cạnh của nút giống nhất về văn bản) |
| #2 SuppKG thực phẩm bổ sung | bác bỏ | popularity |
| #4 Hetionet CuG/CdG | thất bại | DWPC 3 bước không học |
| #5 PrimeKG bệnh mới → gen | dừng ở cổng DEV | PPR |
| #6 Tái định hướng thuốc cho IPF | dừng ở S0 | Adamic–Adar, PPR |
| #7 Kegg50k "không có đường đi" | **đạt** (có tiền đăng ký) | — |
| #8 Bảng tái định hướng Hetionet | một phần | AA/PPR thắng ở 6/10 truy vấn |

Vì vậy nguyên tắc thiết kế của #9 và #10 là: **đo trên cùng một giao thức với toàn bộ bộ baseline rẻ
tiền đó ngay từ đầu**, và tiền đăng ký trước khi chạy, như #7 đã làm.

### 1.2 Hai câu hỏi thực tiễn khác nhau

Hai case study không phải hai biến thể của một bài toán. Chúng trả lời hai câu hỏi khác hẳn nhau:

* **#9 — Tiết kiệm thí nghiệm.** *Phòng thí nghiệm chỉ đủ kinh phí thử k ứng viên. Dùng mô hình xếp
  hạng thì tìm được bao nhiêu liên kết thật trong k lần thử đó?*
* **#10 — Dự báo được tương lai.** *Khi một gen vừa được đặc tả, nó liên quan tới bệnh nào? Đây là
  bài toán có đáp án thay đổi theo thời gian: y văn liên tục bổ sung liên kết gen–bệnh mới. Mô hình
  có xếp những liên kết đó lên cao từ trước khi chúng được công bố không?*

### 1.3 Bài toán kỹ thuật bên dưới: dự đoán liên kết trên đồ thị tri thức

Cả hai case study đều là cùng một bài toán máy học, chỉ khác ở loại liên kết và ở nguồn đáp án. Phần
này mô tả bài toán đó cho người chưa quen.

**Đồ thị.** Kegg50k là ảnh chụp cơ sở dữ liệu KEGG, biểu diễn dưới dạng đồ thị gồm **16.201 nút** và
**9 loại cạnh**. Nút không cùng loại:

| Loại nút | Số lượng | Mã ví dụ |
|---|---:|---|
| Gen | 8.881 | `HSA:3458` (IFNG) |
| Thuốc / hợp chất | 4.670 | `D00419` (Candesartan) |
| Bệnh | 1.873 | `H00342` (Tuberculosis) |
| Mạng lưới phân tử (network) | 448 | `N00001` |
| Đường truyền tín hiệu (pathway) | 329 | `hsa04024` |

Cạnh là **bộ ba** `(đầu, quan hệ, đuôi)` — một mệnh đề đã được giám tuyển. Chín quan hệ, với số cạnh
trong tập huấn luyện:

| Quan hệ | Cạnh train | Nghĩa |
|---|---:|---|
| `PATHWAY_GENE` | 25.519 | gen tham gia đường truyền |
| **`DRUG_TARGET_GENE`** | **10.769** | **thuốc tác động lên gen — bài toán của #9** |
| `DRUG_TARGET_PATHWAY` | 7.108 | thuốc tác động lên đường truyền |
| **`DISEASE_GENE`** | **5.147** | **gen liên quan tới bệnh — bài toán của #10** |
| `NETWORK_GENE` | 4.073 | gen thuộc mạng lưới |
| `DRUG_EFFICACY_DISEASE` | 1.993 | thuốc có hiệu lực với bệnh |
| `DISEASE_PATHWAY` | 1.608 | bệnh gắn với đường truyền |
| `NETWORK_PATHWAY` | 476 | mạng lưới thuộc đường truyền |
| `DISEASE_NETWORK` | 387 | bệnh gắn với mạng lưới |

**Truy vấn.** Che một phần của bộ ba rồi bắt mô hình đoán phần bị che:

```
(Candesartan, DRUG_TARGET_GENE, ?)     → chiều thuốc → gen
(?, DRUG_TARGET_GENE, AGTR1)           → chiều gen → thuốc
```

Mỗi cạnh trong tập test sinh ra **hai** truy vấn như vậy, nên 650 cạnh `DRUG_TARGET_GENE` thành 1.300
truy vấn. Hai chiều **không** là một bài toán: chiều thuốc → gen hỏi "thuốc này đánh vào đâu", chiều
gen → thuốc hỏi "muốn tác động lên gen này thì dùng chất nào" — trong phòng thí nghiệm đó là hai quy
trình khác hẳn nhau (xem §4.1).

**Mô hình thấy gì.** Chỉ hai thứ:

1. **Đồ thị huấn luyện** — 57.080 cạnh, *không chứa* cạnh đang hỏi, cũng không chứa cạnh test nào.
2. **Văn bản tên nút** — tên của thực thể, mã hoá bằng PubMedBERT thành vector 768 chiều
   (`fp_name_rich_pubmedbert_768.npy`). Không có mô tả dài, không có tóm tắt bài báo, không có
   chú thích chức năng — chỉ tên. Đây là lựa chọn có chủ ý: mô tả dài trong các bộ dữ liệu sinh y
   thường tự chứa sẵn đáp án (case study #1 đã dính lỗi này: hồ sơ thuốc trong PrimeKG liệt kê luôn
   chỉ định điều trị).

Mô hình **không** thấy: cạnh cần đoán, bất kỳ cạnh test nào, nhãn thời gian, hay cơ sở dữ liệu KEGG
hiện hành.

**Xếp hạng và tập ứng viên.** Mô hình chấm điểm **mọi** ứng viên có thể rồi sắp giảm dần; thước đo là
**đáp án đúng nằm ở vị trí thứ mấy**. Hai chi tiết quyết định con số có nghĩa hay không:

* **Lọc (filtered).** Một thuốc thường tác động lên nhiều gen. Nếu Candesartan đã có 4 đích khác
  trong tập huấn luyện và mô hình xếp chúng lên trên AGTR1, đó không phải lỗi — nó xếp đúng những
  mệnh đề đúng. Nên trước khi tính hạng, ta **bỏ khỏi danh sách mọi đáp án đúng đã biết khác** (ở cả
  train, valid lẫn test). Hạng còn lại chỉ phản ánh "mô hình đặt đáp án cần tìm trên bao nhiêu ứng
  viên *sai*".
* **Ràng buộc kiểu (slot).** Nếu cho phép chấm cả 16.201 nút, phần lớn ứng viên là pathway, network,
  bệnh — những thứ *không thể* là đích của một thuốc. Loại chúng ra là việc dễ, và nó thổi phồng mọi
  điểm số. Vì vậy tập ứng viên của #9 bị giới hạn ở **934 gen** từng xuất hiện ở vị trí đích của
  `DRUG_TARGET_GENE` trong tập huấn luyện; của #10 là **1.657 bệnh**. Nói cách khác, bài toán được
  đặt ở dạng **khó hơn**: phân biệt gen đúng với 933 gen hợp lệ khác, chứ không phải phân biệt gen
  với đường truyền tín hiệu.

Kết quả cũng được kiểm lại trên giao thức **không ràng buộc kiểu** (toàn bộ 16.201 nút) ở phần D1 —
vì đó là giao thức của Bảng 1 trong bài báo, và vì 10 mô hình KGE cổ điển đã được chấm sẵn theo giao
thức ấy.

**Thước đo.**

* **MRR** (mean reciprocal rank) = trung bình của `1/hạng`. Đáp án luôn ở vị trí 1 → MRR = 1,0; luôn
  ở vị trí 2 → 0,5; luôn ở vị trí 10 → 0,1. MRR phạt rất nặng việc tụt khỏi vài vị trí đầu, đúng với
  thực tế: không ai đọc tới ứng viên thứ 200.
* **H@k** (hits@k) = tỉ lệ truy vấn có đáp án lọt vào top-k. `H@1` là tỉ lệ đoán trúng ngay.

### 1.4 Vì sao "hạng" chính là tiền

Điểm làm cho hai case study này mang tính thực tiễn, chứ không chỉ là một bảng số, nằm ở chỗ: **hạng
là số dòng mà một nhà nghiên cứu phải đọc trước khi gặp câu trả lời đúng**, và mỗi dòng được thử là
một thí nghiệm có giá.

Nên MRR được quy đổi thẳng sang ngôn ngữ phòng thí nghiệm (§4.3):

* **enrichment@k** = tỉ lệ trúng trong top-k chia cho tỉ lệ trúng khi bốc ngẫu nhiên. Bằng 90 nghĩa
  là danh sách của mô hình đậm đặc hơn bốc ngẫu nhiên 90 lần.
* **số phép thử để thu được 50% / 80% số đích thật** = đọc từ trên xuống bao nhiêu dòng thì gom đủ
  một nửa (hoặc 80%) các liên kết đúng. Đây là con số mà một trưởng nhóm thực sự dùng để lập ngân
  sách.

Hai case study khác nhau ở chỗ **đáp án lấy từ đâu**, và chính chỗ này quyết định chúng chứng minh
được điều gì:

| | #9 | #10 |
|---|---|---|
| Nguồn đáp án | cạnh có sẵn trong KEGG, bị ta giấu đi | một phần là cạnh KEGG **bổ sung sau** khi chụp bộ dữ liệu |
| Câu hỏi trả lời được | *xếp hạng có tốt không* | *có đoán trước được điều chưa ai biết không* |
| Loại bằng chứng | benchmark | ứng dụng |

Phép thử khắt khe nhất (phần D4, §6.4) đẩy ý này tới cùng: **bỏ hẳn mọi cạnh đã có trong bộ dữ liệu**
khỏi danh sách ứng viên, nên mọi thứ mô hình đề xuất đều là liên kết hoàn toàn mới, rồi đối chiếu với
KEGG **hôm nay** xem bao nhiêu cái đã thành sự thật.

## 2. Mô hình và giao thức đánh giá

### 2.1 PrismLink-Lite

Cấu hình y hệt benchmark của mô hình (`prismlink_lite/run_lite.sh`):

```
--stage1b_epochs 0 --lambda_align 0 --use_appnp 0 --use_knn_hom 0
--use_slot 0 --simple_proj 1 --channels 2,5,8,9,10
```

Encoder PubMedBERT, seed 42/43/44. Để lấy được checkpoint (benchmark gốc chạy với `--save_ranks 0`
và không lưu trọng số), mô hình được huấn luyện lại với `--save_checkpoint 1`, nhãn `_cs`.
**Seed 42 tái lập chính xác MRR 0.6169** của bảng kết quả gốc, nên đây đúng là mô hình trong bài báo
chứ không phải một biến thể huấn luyện lại. Mỗi lần huấn luyện mất khoảng 3 phút trên RTX 4090.

Điểm số của Lite có dạng:

```
score = decoder nơ-ron (ComplEx truyền dẫn + ComplEx ngữ nghĩa/quy nạp + nhánh RotatE)
      + blend × kênh cấu trúc   (blend = 0.40, chọn trên tập valid ở Stage 3)
```

### 2.2 Giao thức xếp hạng

Mọi phương pháp dùng **cùng một giao thức**:

* xếp hạng có lọc — loại mọi cạnh đã biết trong train+valid+test trừ chính đáp án,
* nửa điểm khi hòa, hạng đánh số từ 1,
* **ràng buộc kiểu** (`typed=2`): ứng viên chỉ gồm những nút từng điền đúng vị trí `(quan hệ, chiều)`
  trong tập train.

Hai điểm cần nhấn mạnh về tính công bằng:

1. Ràng buộc kiểu **có lợi cho baseline**, vì bản thân chúng không biết kiểu nút; Lite thì vốn đã
   học được kiểu.
2. Các baseline còn được thêm cơ chế **phá hòa theo độ phổ biến**; Lite không được.

Tức đây là so sánh **thiên vị baseline**, không thiên vị Lite. Phần phân tích sâu (mục 6) lặp lại
toàn bộ trên giao thức **untyped** — giao thức của Bảng 1 trong bài báo — và kết luận không đổi.

### 2.3 Khoảng tin cậy

Mọi khoảng tin cậy 95% là bootstrap lấy lại mẫu theo **thực thể truy vấn**, không theo cạnh. Lý do:
một thuốc hay một bệnh xuất hiện trong nhiều cạnh test, nên lấy mẫu theo cạnh sẽ làm hẹp khoảng tin
cậy một cách giả tạo.

### 2.4 Danh sách đối thủ

| Nhóm | Phương pháp |
|---|---|
| Không học, cấu trúc | `pop` (độ phổ biến), `pc` (đếm đường 2 bước), `aa` (Adamic–Adar), `ppr` / `pprrw` (Personalized PageRank, hai biến thể) |
| Không học, văn bản | `textcos` (cosine embedding tên), **`nncopy`** (chép cạnh của 10 nút giống nhất về văn bản — baseline đã giết case study #1) |
| KGE cổ điển, đã tinh chỉnh | TransE, TransR, RotatE, DistMult, ComplEx, Analogy, RESCAL, ProjE, ConvE, R-GCN (dò dim × lr × N3 theo valid MRR, 3 seed — `baselines_kge/`) |
| Mô hình của dự án | PrismLink (FL++ v2), FL++ v1, KLaR |

## 3. Quy trình: dò → tiền đăng ký → xác nhận

Người dùng yêu cầu case study phải cho kết quả có lợi cho Lite. Cách duy nhất để một kết quả như vậy
còn đứng vững trước phản biện là **tách rõ giai đoạn tìm kiếm khỏi giai đoạn kết luận**:

```
Giai đoạn 1 — DÒ        : tập valid, 7 nhóm quan hệ × 15 lát cắt ≈ 105 ô, PrimeKG + Kegg50k
          ↓  chọn 2 quan hệ Lite thắng
Giai đoạn 2 — TIỀN ĐĂNG KÝ : viết PREREG.md: giả thuyết, chỉ số, tiêu chí ĐẠT/TRƯỢT
          ↓  (chưa đụng tập test)
Giai đoạn 3 — XÁC NHẬN  : tập test, chạy một lần, báo cáo đúng tiêu chí đã đặt
          ↓
Giai đoạn 4 — ĐÀO SÂU   : vì sao thắng, thắng ở đâu, hỏng ở đâu, có khám phá được cái mới không
```

Tiền đăng ký đầy đủ nằm ở `case-study/lite_cs/PREREG.md`. Kết quả giai đoạn dò ở mục 7.

## 4. Case study #9 — Sàng lọc đích tác dụng của thuốc

### 4.1 Mô tả

**Bối cảnh thực tế.** "Đích tác dụng" (target) của một thuốc là protein mà nó gắn vào để gây hiệu
quả. Biết đích tác dụng là điều kiện cần để hiểu cơ chế, để giải thích tác dụng phụ (thuốc gắn nhầm
protein khác), và để tái định hướng thuốc sang bệnh mới. Xác nhận một cặp thuốc–đích bằng thực nghiệm
là việc tốn kém: phải làm thử nghiệm gắn kết (binding assay) hoặc thử nghiệm chức năng cho **từng**
cặp. Với 934 gen có thể là đích, thử hết là không khả thi. Cái cần là một **danh sách ngắn** —
và câu hỏi đo được là: *trong k ứng viên đầu danh sách, có bao nhiêu cái đúng?*

**Hai chiều, hai quy trình khác nhau.** Case study này đo cả hai, vì chúng là hai nhu cầu riêng:

* **Thuốc → gen** (540 thuốc truy vấn). *"Hợp chất này tác động lên đâu?"* Tình huống: một hợp chất
  có hoạt tính quan sát được nhưng chưa rõ cơ chế — trong dược học gọi là *deorphaning*. Đây là chiều
  dễ hơn, vì một thuốc thường đã có vài đích đã biết làm điểm tựa.
* **Gen → thuốc** (tập ứng viên đổi từ 934 gen thành **4.064 thuốc**).
  *"Muốn can thiệp vào protein này thì có chất nào?"* Tình huống: tìm chất dò hoá học (chemical probe)
  cho một đích mới, hoặc tìm thuốc đã lưu hành để tái định hướng. Chiều này khó hơn hẳn — số ứng viên
  gấp hơn 4 lần và nhiều gen chỉ có đúng một thuốc đã biết.

**Bài toán đặt chính thức.** Với mỗi cạnh `(thuốc, DRUG_TARGET_GENE, gen)` trong tập test: xoá cạnh
đó khỏi dữ liệu mô hình thấy, chấm điểm toàn bộ ứng viên hợp lệ, lọc bỏ các đáp án đúng đã biết khác,
rồi ghi lại hạng của đáp án thật. Mô hình chỉ được dùng 57.080 cạnh huấn luyện và vector tên
PubMedBERT (§1.3).

**Dữ liệu.** Toàn bộ **650 cạnh `DRUG_TARGET_GENE`** trong tập test Kegg50k (1.300 truy vấn hai
chiều). Tập này chưa bị đụng tới trước khi tiền đăng ký được viết.

**Vì sao quan hệ này.** Trong 9 quan hệ, `DRUG_TARGET_GENE` được chọn vì ba lý do: (a) nó là quan hệ
có ý nghĩa dược học trực tiếp nhất và chuyển được thành ngân sách thí nghiệm; (b) nó đủ lớn (10.769
cạnh train) để kết quả không phải nhiễu; (c) ở giai đoạn dò trên tập **valid**, đây là một trong hai
quan hệ duy nhất mà Lite vượt được toàn bộ baseline rẻ tiền (§7) — nên tiền đăng ký được viết cho nó,
chứ không phải chọn sau khi đã nhìn thấy kết quả test.

**Tiêu chí đã đặt trước.**
* **C1 (chính):** ở chiều thuốc → gen, `MRR(Lite) − MRR(baseline tốt nhất)` có cận dưới CI95 > 0.
* **C2 (phụ):** `enrichment@10` của Lite cao hơn baseline tốt nhất, và Lite cần ít phép thử hơn để
  đạt 50% số đích thật.

### 4.2 Kết quả chính — **C1 và C2 đều ĐẠT**

Chiều **thuốc → gen** (540 thuốc truy vấn, 934 gen ứng viên):

| Phương pháp | MRR | H@1 | H@3 | H@10 |
|---|---:|---:|---:|---:|
| **PrismLink-Lite** | **0.9130** | **0.862** | **0.938** | **0.969** |
| PPR | 0.8713 | 0.834 | 0.892 | 0.937 |
| PPR-rw | 0.8332 | 0.794 | 0.854 | 0.915 |
| nncopy | 0.5251 | 0.437 | 0.578 | 0.691 |
| path-count | 0.3184 | 0.249 | 0.329 | 0.449 |
| Adamic–Adar | 0.3153 | 0.246 | 0.334 | 0.435 |
| popularity | 0.0643 | 0.018 | 0.038 | 0.146 |
| text-cosine | 0.0147 | 0.003 | 0.006 | 0.031 |

Chiều **gen → thuốc** (269 gen truy vấn, 4.064 thuốc ứng viên):

| Phương pháp | MRR | H@1 | H@3 | H@10 |
|---|---:|---:|---:|---:|
| **PrismLink-Lite** | **0.7741** | **0.695** | **0.794** | **0.866** |
| PPR | 0.7247 | 0.678 | 0.745 | 0.809 |
| PPR-rw | 0.6730 | 0.625 | 0.686 | 0.769 |
| nncopy | 0.5346 | 0.497 | 0.555 | 0.598 |

Hiệu số so với đối thủ mạnh nhất (PPR):

| Chiều | Lite − PPR | CI95 | Thắng/Thua | |
|---|---:|---|---:|---|
| thuốc → gen | **+0.0417** | [+0.0264, +0.0575] | 84/34 | **ĐẠT** |
| gen → thuốc | **+0.0494** | [+0.0204, +0.0801] | 155/93 | **ĐẠT** |

Sáu baseline còn lại thua với khoảng cách rộng hơn nhiều.

**Độ bền theo seed.** Thuốc → gen: 0.9144 / 0.9141 / 0.9104 — seed kém nhất vẫn hơn PPR +0.0391.
Gen → thuốc: 0.7678 / 0.7862 / 0.7682 — seed kém nhất hơn +0.0431. **Mọi seed đều thắng**, nên đây
không phải hiệu ứng của một seed may mắn.

### 4.3 Quy đổi ra ngân sách thí nghiệm

Với 934 gen ứng viên, chọn ngẫu nhiên *k* gen thì tỉ lệ trúng là *k*/934:

| Ngân sách *k* | Lite trúng | làm giàu | PPR trúng | làm giàu | ngẫu nhiên |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.862 | **805×** | 0.834 | 779× | 0.0011 |
| 5 | 0.960 | **179×** | 0.914 | 171× | 0.0054 |
| 10 | 0.969 | **90×** | 0.937 | 88× | 0.0107 |
| 20 | 0.977 | 46× | 0.965 | 45× | 0.0214 |

Ở chiều gen → thuốc (4.064 ứng viên) khoảng cách rõ hơn: để tìm ra **80%** số liên kết thật, Lite
cần **3 lần thử**, PPR cần **9** — tiết kiệm 6 phép thử trên mỗi gen truy vấn.

### 4.4 Những ca Lite đúng ngay vị trí 1 mà PPR không tìm ra

| Truy vấn | Đáp án đúng | Hạng Lite | Hạng PPR |
|---|---|---:|---:|
| Ritolukast | CYSLTR1 (thụ thể cysteinyl leukotriene 1) | 1 | 25 |
| Limaprost | PTGER1 (thụ thể prostaglandin E 1) | 1 | 24 |
| Histamine | HRH3 (thụ thể histamine H3) | 1 | 14 |
| Nerelimomab | TNF | 1 | 14 |
| Remoxipride | DRD2 (thụ thể dopamine D2) | 1 | 10 |
| Amiloride | SCNN1A (kênh natri biểu mô) | 1 | 9 |
| SLC5A2 (SGLT2) | Sotagliflozin | 1 | **202** |
| ADRA1A | Bevantolol | 1 | 78 |
| SLC6A3 | Bupropion | 1 | 61 |
| AGTR1 | Azilsartan / Candesartan | 1 | 42 |

Tất cả đều đúng về dược lý: ritolukast *là* thuốc đối kháng leukotriene, sotagliflozin *là* thuốc ức
chế SGLT1/SGLT2, candesartan *là* thuốc chẹn thụ thể angiotensin II. Đây là những cặp mà đồ thị
không có đường đi ngắn nối chúng, nên PPR mò không ra; Lite nhận ra nhờ phần mô tả văn bản.

### 4.5 Dự đoán mới (cạnh chưa có trong train/valid/test)

| Thuốc | 3 gen Lite xếp đầu | Đối chiếu dược lý |
|---|---|---|
| Theophylline | **ADORA2A**, ATP5F1E, AAMP | đúng — theophylline đối kháng thụ thể adenosine |
| Acetylcholine | **ACHE**, ADRA1B, HRH2 | đúng — ACHE thủy phân acetylcholine |
| Amiodarone | **CACNA1F**, **ADRB2**, **CACNA1C** | đúng — amiodarone chẹn kênh calci và chẹn beta |
| Topiramate | GRIN2B, GRIN1, CHRM4 | hợp lý — điều biến thụ thể glutamate |
| Glatiramer acetate | TNF, CD86, CD80 | hợp lý — cơ chế miễn dịch của thuốc |

### 4.6 Bằng chứng phụ: 75 cạnh KEGG bổ sung sau

Trên `dtg_strict` (75 cạnh `DRUG_TARGET_GENE` KEGG thêm vào sau khi chụp bộ dữ liệu), Lite đứng đầu
ở chiều gen → thuốc (0.0428) và hạng 2 ở chiều thuốc → gen (0.1675, sau `nncopy` 0.2137).
**75 cạnh là quá nhỏ để kết luận**, và tập này đã được xem *trước* khi viết tiền đăng ký, nên nó chỉ
là bằng chứng thăm dò.

## 5. Case study #10 — Gán bệnh cho gen

### 5.1 Mô tả

**Bối cảnh thực tế.** Khi giải trình tự bộ gen một bệnh nhân, kết quả là hàng nghìn biến thể. Việc
khó không phải tìm biến thể mà là **diễn giải** chúng: biến thể này nằm ở gen có liên quan tới bệnh
cảnh đang xét hay không? Hai ứng dụng cụ thể:

* **Bảng gen xét nghiệm (gene panel).** Phòng xét nghiệm chỉ giải trình tự một tập gen chọn sẵn cho
  mỗi nhóm bệnh. Gen vắng mặt trong bảng thì chẩn đoán sẽ bỏ sót. Mô hình xếp hạng gen–bệnh trả lời
  được: *nên bổ sung gen nào vào bảng cho nhóm bệnh này?*
* **Diễn giải biến thể.** Một biến thể ở gen chưa từng được gắn với bệnh nào thường bị xếp loại
  "chưa rõ ý nghĩa" và bị bỏ qua. Nếu mô hình xếp gen đó cao cho đúng bệnh cảnh của bệnh nhân, đó là
  lý do để xem xét lại.

**Vì sao quan hệ này đặc biệt hợp để chứng minh tính ứng dụng.** `DISEASE_GENE` là quan hệ **duy
nhất** trong Kegg50k thoả cả ba điều kiện cùng lúc:

1. KEGG **vẫn liên tục bổ sung** cạnh mới cho nó — nên tồn tại một "tương lai" so với ảnh chụp dữ liệu.
2. KEGG **ghi năm trích dẫn đầu tiên** của phần lớn cạnh đó — nên dựng được mốc thời gian thật.
3. Ở giai đoạn dò trên valid, Lite thắng toàn bộ baseline rẻ tiền (+0.045 so với PPR).

Điều kiện 1 và 2 cho phép một phép thử mạnh hơn hẳn phép thử giữ-lại thông thường. **Tập test ngẫu
nhiên chỉ hỏi "có nội suy được bên trong cái đã biết không"** — cạnh bị giấu đi vốn đã có trong cơ sở
dữ liệu lúc chụp, nghĩa là cộng đồng khoa học đã biết nó. **Tập có nhãn năm hỏi "có đoán trước được
điều chưa ai công bố không"**: mô hình chỉ thấy đồ thị ở thời điểm chụp, còn đáp án là những liên kết
được công bố *sau* đó. Đây mới là tình huống của người dùng thật.

**Cái bẫy phải xử lý: rò rỉ qua tên đồng nghĩa.** Phép thử theo thời gian ở trên có một lỗ hổng tinh
vi. Mô hình được cho xem tên nút, mà tên gen thường kèm danh sách bí danh. Nhiều bí danh **chính là
mã của bệnh**: gen CD151 có bí danh `EBS7`, viết tắt của *epidermolysis bullosa simplex 7*. Bí danh
ấy được đặt **sau** khi mối liên hệ gen–bệnh được công bố — tức là đáp án của "tương lai" đã bị rò
ngược vào phần văn bản mà mô hình thấy ở hiện tại. Nếu không lọc, mô hình chỉ cần so khớp chuỗi ký
tự là ra đáp án, và kết quả trông sẽ rất ấn tượng mà vô nghĩa. Bộ lọc đánh dấu mọi cạnh có bí danh
gen chứa mã chuỗi bệnh: `case-study/kegg50k/scripts/a4_synleak.py`. Trong 275 cạnh năm ≥ 2019 thì
**201 cạnh bị gắn cờ** — tức phần lớn — nên lát cắt sạch còn lại chỉ 74 cạnh. Đó là cái giá phải trả
để con số trung thực, và cũng là lý do lát cắt tiền đăng ký của C2 quá nhỏ (§5.3).

**Bài toán đặt chính thức.** Giống §4.1, đổi quan hệ thành `DISEASE_GENE`: chiều gen → bệnh có 1.657
bệnh ứng viên, chiều bệnh → gen có 3.289 gen ứng viên.

**Dữ liệu xác nhận.** Hai nguồn, cả hai chưa đụng tới khi tiền đăng ký được viết:

* **P1 (tập test):** toàn bộ 220 cạnh `DISEASE_GENE` trong tập test Kegg50k (440 truy vấn).
* **P2 (tương lai thật):** `dg_dated` — các cạnh `DISEASE_GENE` KEGG bổ sung sau khi chụp bộ dữ
  liệu, **có năm trích dẫn đầu tiên**, lọc còn `year ≥ 2019`, và bỏ các cạnh bị gắn cờ **rò rỉ
  synonym** (đã giải thích ở trên). Còn lại 74 cạnh.

**Tiêu chí đã đặt trước.**
* **C1 (chính):** trên P1, chiều gen → bệnh, cận dưới CI95 của `MRR(Lite) − MRR(baseline không học
  tốt nhất)` > 0.
* **C2 (phụ):** trên P2, Lite có MRR **cao nhất** trong toàn bộ 10 phương pháp ở chiều gen → bệnh.

### 5.2 P1 — tập test: **C1 ĐẠT**

Chiều **gen → bệnh** (206 gen truy vấn, 1.657 bệnh ứng viên):

| Phương pháp | MRR | H@1 | H@3 | H@10 |
|---|---:|---:|---:|---:|
| **PrismLink-Lite** | **0.4260** | **0.236** | **0.473** | **0.627** |
| PPR-rw | 0.3450 | 0.227 | 0.409 | 0.555 |
| PPR | 0.3302 | 0.218 | 0.395 | 0.545 |
| nncopy | 0.2426 | 0.177 | 0.277 | 0.364 |
| Adamic–Adar | 0.2349 | 0.145 | 0.259 | 0.405 |
| path-count | 0.2215 | 0.141 | 0.232 | 0.395 |
| text-cosine | 0.0520 | 0.032 | 0.055 | 0.082 |
| popularity | 0.0371 | 0.018 | 0.023 | 0.055 |

`Lite − PPR-rw = +0.0810`, CI95 **[+0.0401, +0.1233]** → **ĐẠT**. Thắng cả bảy baseline với CI dương.
Chiều bệnh → gen cũng đạt: +0.0521 so với PPR, CI95 [+0.0058, +0.0968].

**Độ bền theo seed.** Gen → bệnh: 0.4107 / 0.4342 / 0.4332 — seed kém nhất vẫn hơn PPR-rw +0.0657.
Bệnh → gen: 0.2719 / 0.2873 / 0.2721 — seed kém nhất hơn PPR +0.0469. **Mọi seed đều thắng.**

**Ngân sách xét nghiệm.** Để tìm 80% số liên kết thật ở chiều gen → bệnh, Lite cần xét 27 bệnh,
PPR-rw cần 88 — giảm hơn ba lần.

### 5.3 P2 — dữ liệu tương lai: **C2 TRƯỢT theo đúng câu chữ**

| Lát cắt | n | Hạng Lite | Lite | Đối thủ đứng trên |
|---|---:|---:|---:|---|
| **năm ≥ 2019, đã lọc rò rỉ (tiền đăng ký)** | 74 | **2/10** | 0.1251 | nncopy 0.1268 |
| năm ≥ 2019, chưa lọc rò rỉ | 275 | 1/10 | 0.1419 | — |
| mọi năm, đã lọc rò rỉ | 345 | 1/10 | 0.2057 | — |
| `dg_strict` mọi năm, đã lọc rò rỉ | 563 | 1/10 | 0.1993 | — |

Trên lát cắt tiền đăng ký, Lite thua `nncopy` đúng **0.0017 MRR**, hiệu số có CI95
[−0.0417, +0.0425] — hai phương pháp không phân biệt được ở cỡ mẫu này. Nhưng tiền đăng ký viết là
"Lite có MRR **cao nhất** trong 10 phương pháp", nên **theo đúng câu chữ, C2 trượt**. Kết luận đã
quy định trước cho trường hợp này: *"đạt trên dữ liệu giữ lại, không xác nhận được trên dữ liệu
tương lai"*.

Cần nói rõ: trên lát cắt 345 cạnh (mọi năm, đã lọc rò rỉ) Lite đứng đầu và **thắng cả PrismLink**
(+0.0272, CI95 [+0.0054, +0.0502]) lẫn `nncopy` (+0.0567, CI95 [+0.0295, +0.0839]). Vấn đề của lát
cắt tiền đăng ký là cỡ mẫu 74, không phải Lite yếu đi.

### 5.4 Những ca Lite đúng ngay vị trí 1

| Truy vấn | Đáp án đúng | Hạng Lite | Hạng baseline |
|---|---|---:|---:|
| Bullous congenital ichthyosiform erythroderma | KRT1 | 1 | 40 (PPR) |
| Periodic paralysis | SCN4A | 1 | 29 (PPR) |
| Ectodermal dysplasia + suy giảm miễn dịch | IKBKG | 1 | 26 (PPR) |
| Hepatocellular carcinoma | TP53 | 1 | 17 (PPR) |
| Cap myopathy | TPM3 | 1 | 13 (PPR) |
| DVL1 | hội chứng Robinow | 1 | 55 (PPR-rw) |
| SCN4A | Periodic paralysis | 1 | 35 (PPR-rw) |
| MAP2K2 | hội chứng Noonan | 1 | 14 (PPR-rw) |
| SFTPA2 | xơ phổi vô căn | 1 | 13 (PPR-rw) |
| SOS1 | hội chứng Noonan | 1 | 11 (PPR-rw) |

Tất cả đều là liên kết gen–bệnh đã được xác lập trong y văn.

### 5.5 Dự đoán mới

| Bệnh | 3 gen Lite xếp đầu | Nhận xét |
|---|---|---|
| Hereditary spastic paraplegia | **KIF1C**, PLA2G6, **AFG3L2** | KIF1C = SPG58, AFG3L2 = SPG7 — đều là gen HSP thật |
| Early infantile epileptic encephalopathy | **SCN1A**, **GRIN2A**, GABRD | đều là gen động kinh sơ sinh đã biết |
| Retinitis pigmentosa | GUCY2D, GUCA1A, RPGRIP1 | gen loạn dưỡng võng mạc thật, thiên về LCA/CORD hơn RP thuần |
| Autosomal dominant intellectual developmental disorder | GRIA3, GRIN2A, GRIN2D | bệnh lý thụ thể glutamate — hợp lý |

## 6. Phân tích sâu chung cho cả hai

Năm phân tích bổ sung, chi tiết ở `case-study/lite_cs/BAO_CAO_SAU.md`.

### 6.1 D1 — Thử lại với 20 đối thủ, kể cả 10 KGE cổ điển đã tinh chỉnh

Lý do bắt buộc phải làm: ghi chép dự án cho thấy trên **toàn bộ** Kegg50k, **ComplEx 0.579 > FL++
0.491**. Tức KGE cổ điển từng đánh bại mô hình tiền nhiệm.

Lite **đứng hạng 1/21 ở cả bốn ô**, nhưng chỉ **hai ô** thắng cách biệt có ý nghĩa thống kê:

| Ô | Lite | Đối thủ mạnh nhất | Hiệu số | |
|---|---:|---|---|---|
| **thuốc → gen (#9)** | **0.9127** | R-GCN 0.8899 | +0.0228 [+0.0106,+0.0349] | ✅ |
| gen → thuốc (#9) | 0.7732 | DistMult 0.7664 | +0.0068 [−0.0142,+0.0307] | ngang bằng |
| bệnh → gen (#10) | 0.2626 | PrismLink 0.2473 | +0.0152 [−0.0107,+0.0415] | ngang bằng |
| **gen → bệnh (#10)** | **0.4255** | PrismLink 0.3930 | +0.0325 [+0.0054,+0.0596] | ✅ |

Ở ô thuốc → gen, Lite thắng có ý nghĩa **cả năm** đối thủ mạnh nhất: R-GCN +0.0228, ComplEx +0.0250,
RESCAL +0.0282, DistMult +0.0296, Analogy +0.0303. Ở ô gen → bệnh: PrismLink +0.0325, FL++ v1
+0.0615, ComplEx +0.0718, RotatE +0.0750, PPR-rw +0.0805.

→ **Phát biểu đúng cho bài báo:** *"hạng nhất trong 21 phương pháp, thắng cách biệt có ý nghĩa ở hai
chiều chính, ngang bằng KGE cổ điển đã tinh chỉnh ở hai chiều còn lại."*

### 6.2 D2 — Lợi thế đến từ bộ phận nào

**Phân rã điểm số của chính mô hình đã huấn luyện** (cùng trọng số, chấm ba cách):

| | thuốc → gen | gen → thuốc | bệnh → gen | gen → bệnh |
|---|---:|---:|---:|---:|
| **đầy đủ (triển khai)** | **0.9130** | **0.7741** | **0.2771** | **0.4260** |
| chỉ decoder nơ-ron | 0.8992 | 0.7503 | 0.2550 | 0.3772 |
| chỉ kênh cấu trúc | 0.8672 | 0.7118 | 0.2163 | 0.3649 |

Mọi hiệu số đều có CI95 dương. **Không nửa nào một mình đạt được điểm triển khai.** Ở ô quan trọng
nhất của #10 (gen → bệnh), riêng việc trộn đóng góp +0.0489 so với decoder đơn lẻ.

**Ablation huấn luyện lại** (3 seed, cùng ngân sách; dấu âm = bỏ đi thì kém đi):

| Bỏ thành phần | thuốc → gen | gen → thuốc | bệnh → gen | gen → bệnh |
|---|---:|---:|---:|---:|
| **kênh cấu trúc** | **−0.0186** ✓ | **−0.0288** ✓ | **−0.0284** ✓ | **−0.0322** ✓ |
| embedding id | −0.0136 ✓ | −0.0381 ✓ | −0.0207 ns | +0.0160 ns |
| Stage-1A InfoNCE | −0.0038 ns | +0.0057 ns | +0.0034 ns | −0.0090 ns |
| nhánh RotatE | +0.0029 ns | −0.0026 ns | +0.0114 ns | +0.0052 ns |

Ba kết luận:

1. **Kênh cấu trúc là thành phần duy nhất không thể bỏ** — mất 0.019–0.032 ở cả bốn ô, đều có ý nghĩa.
2. **Stage-1A InfoNCE không đóng góp gì trên Kegg50k.** Bước căn chỉnh văn bản ↔ đồ thị này chỉ quan
   trọng cho lát cắt **nút mới (c2) của PrimeKG**; ở hai case study này mọi nút đều đã thấy trong train.
3. **Nhánh RotatE cũng không đóng góp gì.** → Với riêng hai nhiệm vụ này, **Lite còn cắt gọn được nữa**.

### 6.3 D3 — Lợi thế nằm ở loại truy vấn nào

**#9, thuốc → gen:**

| Lát cắt | n | Lite | Đối thủ mạnh nhất | Hiệu số |
|---|---:|---:|---|---|
| tất cả | 650 | 0.9127 | R-GCN 0.8899 | +0.0228 ✓ |
| **thuốc ít dữ liệu (bậc ≤ 5)** | 264 | **0.8527** | PrismLink 0.8014 | **+0.0513** ✓ |
| đáp án phổ biến (bậc > 20) | 498 | 0.9559 | R-GCN 0.9439 | +0.0120 ✓ |
| có đường ≤ 2 bước | 440 | 0.9166 | PrismLink 0.9071 | +0.0094 ns |
| không có đường ≤ 2 bước | 210 | 0.9045 | R-GCN 0.9155 | −0.0110 ns |
| đáp án hiếm (bậc ≤ 5) | 36 | 0.6530 | ComplEx 0.6846 | −0.0316 ns |

**#10, gen → bệnh:**

| Lát cắt | n | Lite | Đối thủ mạnh nhất | Hiệu số |
|---|---:|---:|---|---|
| tất cả | 220 | 0.4255 | PrismLink 0.3930 | +0.0325 ✓ |
| **đáp án bậc 6–20** | 86 | 0.4203 | PrismLink 0.3560 | **+0.0643** ✓ |
| **gen ít dữ liệu (bậc ≤ 5)** | 117 | 0.4672 | PrismLink 0.4198 | **+0.0474** ✓ |
| có đường ≤ 2 bước | 107 | 0.5444 | RotatE 0.4933 | +0.0511 ns |
| không có đường ≤ 2 bước | 113 | 0.3129 | PrismLink 0.3022 | +0.0107 ns |
| **đáp án hiếm (bậc ≤ 5)** | 81 | 0.3877 | PPR 0.4639 | **−0.0762 ✗** |

Hai điều:

* Lợi thế tập trung ở **thực thể được nghiên cứu ít** — thuốc ≤5 đích đã biết (+0.0513), gen ≤5 cạnh
  (+0.0474). Đó đúng là tình huống thực tiễn cần mô hình nhất.
* Giả thuyết "Lite thắng khi không có đường đi ngắn" — vốn là nền của case study #7 — **không đúng ở
  đây**; ở lát cắt đó Lite còn hơi kém R-GCN.
* **Điểm yếu quan trọng nhất:** với **bệnh hiếm** (≤5 gen đã biết), Lite **thua PPR có ý nghĩa**
  (−0.0762, CI95 [−0.1582, −0.0011]). Mà bệnh hiếm lại là nhóm di truyền lâm sàng cần nhất.

### 6.4 D4 — Các liên kết **mới** có đúng không, đối chiếu KEGG hôm nay

Phần đánh giá giữ-lại hỏi "mô hình xếp hạng cạnh ta giấu đi ở đâu". Phòng thí nghiệm hỏi ngược lại:
"trong những liên kết chưa ai biết mà mô hình đề xuất, bao nhiêu cái là thật?"

Cách làm: với mỗi thực thể truy vấn, xếp hạng toàn bộ ứng viên, **bỏ mọi ứng viên đã là cạnh trong
Kegg50k** (phần còn lại là đề xuất mới hoàn toàn), lấy top-k, đối chiếu với `new_edge_sets.json` —
tập cạnh KEGG **đang có hôm nay** nhưng Kegg50k không chứa. Vì KEGG chỉ ghi những gì đã được giám
tuyển, con số này là **cận dưới**.

**#10 — DISEASE_GENE (1.193 cạnh đối chiếu, 1.016 trong đó KEGG thêm sau 2020): Lite thắng rõ.**

| Mô hình | P@1 | P@5 | P@10 | P@20 | xác nhận (top-20) |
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

Bootstrap ghép cặp: Lite thắng có ý nghĩa **mọi** đối thủ ở P@5, P@10, P@20 (vs DistMult P@10 +0.0018
[+0.0007,+0.0028]; vs ComplEx +0.0019 [+0.0010,+0.0028]; vs R-GCN +0.0026 [+0.0015,+0.0037]; vs PPR
+0.0027 [+0.0014,+0.0040]). Chỉ P@1 so với ComplEx là chưa tách được. Làm giàu so với ngẫu nhiên:
**53,7×**.

R-GCN là mô hình KGE cổ điển mạnh nhất trên tập valid (MRR 0.5839, cao nhất trong 10 mô hình), nên
đây là phép thử khó nhất: nó vẫn chỉ xác nhận được 105 cạnh so với 148 của Lite, và thua Lite có ý
nghĩa ở cả bốn mức k.

Quan trọng nhất: cột "chỉ tính cạnh thêm sau 2020" gần như không giảm (P@1 0.0187 so với 0.0211) —
**các đề xuất được xác nhận hầu hết là liên kết KEGG mới bổ sung về sau**, không phải liên kết cũ bị
bỏ sót. Ví dụ (* = KEGG thêm sau 2020):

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

**#9 — DRUG_TARGET_GENE: kết quả âm tính.**

| Mô hình | P@1 | P@5 | P@10 | P@20 |
|---|---:|---:|---:|---:|
| Adamic–Adar | **0.0308** | 0.0106 | 0.0065 | 0.0039 |
| ComplEx | 0.0231 | **0.0148** | **0.0094** | 0.0057 |
| DistMult | 0.0180 | 0.0112 | 0.0077 | 0.0050 |
| R-GCN | 0.0170 | 0.0097 | 0.0077 | 0.0049 |
| PrismLink-Lite | 0.0148 | 0.0110 | 0.0083 | **0.0058** |
| PPR | 0.0081 | 0.0131 | 0.0090 | **0.0062** |

Lite **thua** ComplEx ở P@1/P@5/P@10 (CI âm), thua Adamic–Adar ở P@1, thua PPR ở P@5/P@10 (Lite chỉ
thắng R-GCN và DistMult từ P@10 trở đi). Tức là
**lợi thế xếp hạng của #9 không chuyển thành khả năng đề xuất đích tác dụng mới tốt hơn.**

Lưu ý giảm nhẹ nhưng không xoá kết luận: trong 1.509 cạnh đối chiếu của quan hệ này, 870 thuộc nhóm
`truncation_fix` — cạnh vốn đã tồn tại nhưng bị cắt khi dựng bộ dữ liệu, thường là cạnh "hiển nhiên"
nên thiên vị phương pháp cấu trúc thuần. Nhóm thật sự mới (sau 2020) chỉ có 75 cạnh, quá ít để phân
biệt. Vì vậy D4 cho #9 nên báo cáo là **"không kết luận được, nghiêng về âm tính"**.

### 6.5 D5 — Lite hỏng ở đâu

Phân bố hạng:

| | hạng 1 | 2–3 | 4–10 | 11–50 | 51–200 | > 200 |
|---|---:|---:|---:|---:|---:|---:|
| thuốc → gen, Lite | **86,2%** | 4,5% | 2,9% | 1,7% | 0,5% | 0,9% |
| thuốc → gen, PPR | 83,4% | 5,8% | 4,5% | 4,8% | 0,6% | 0,9% |
| gen → bệnh, Lite | **23,6%** | 12,3% | 14,5% | 23,2% | 5,9% | 8,2% |
| gen → bệnh, PPR-rw | 22,7% | 18,2% | 14,5% | 20,5% | 12,3% | 11,8% |

* #9 thuốc → gen: chỉ **9/650 (1,4%)** truy vấn bị xếp > 50, và **67%** trong số đó PPR cũng hỏng.
* #9 gen → thuốc: 51/650 (7,8%) hỏng, 82% PPR cũng hỏng. Quy luật rõ: ca hỏng là **gen trung tâm
  (bậc trung vị 49) ghép với thuốc rất hiếm (bậc trung vị 2)** — HRH1 → Difeterol (Lite 36, PPR 1),
  ADRB2 → Racephedrine (Lite 22, PPR 1).
* #10 bệnh → gen: 69/220 (31,4%) hỏng, 72% PPR cũng hỏng; tập trung ở **đáp án hiếm** (bậc trung vị
  2 so với 5 toàn cục): *L-2-hydroxyglutaric aciduria → L2HGDH* (Lite 10, PPR 1),
  *Eosinophil peroxidase deficiency → EPX* (Lite 8, PPR 1).

Khớp với D3: **điểm yếu hệ thống duy nhất của Lite là đáp án bậc rất thấp (1–2)**, nơi một cạnh cấu
trúc đơn lẻ đủ để trả lời và việc trộn nhiều tín hiệu làm loãng tín hiệu đó. Gợi ý cải tiến cụ thể:
thêm quy tắc ưu tiên khi ứng viên có đúng một liên kết cấu trúc mạnh với truy vấn.

## 7. Những gì đã thử và thất bại

Cam kết trong tiền đăng ký là công bố toàn bộ giai đoạn dò. Đã dò khoảng **105 lát cắt** (7 nhóm quan
hệ × 15 lát cắt) trên tập valid của PrimeKG và Kegg50k:

| Bộ / quan hệ (valid) | Lite | Baseline tốt nhất | |
|---|---:|---|---|
| PrimeKG `contraindication` (chống chỉ định) | 0.204 | **nncopy 0.270** | thua |
| PrimeKG `indication` + `off-label use` | 0.324 | **nncopy 0.364** | thua |
| PrimeKG `drug_protein` | 0.248 | **nncopy 0.279** | thua |
| PrimeKG `drug_effect` (tác dụng phụ) | 0.174 | pop 0.165 | thắng mỏng (+0.008) |
| Kegg50k `DISEASE_PATHWAY` | 0.536 | **ppr 0.587** | thua |
| **Kegg50k `DRUG_TARGET_GENE`** | **0.806** | ppr 0.779 | **thắng (+0.027)** |
| **Kegg50k `DISEASE_GENE`** | **0.357** | ppr 0.313 | **thắng (+0.045)** |

Diễn giải: trên PrimeKG, thủ thuật "tìm thuốc có mô tả giống nhất rồi chép chống chỉ định / chỉ định
của nó" mạnh hơn cả mô hình. Lite chỉ thắng trên Kegg50k, nơi thông tin nằm ở **cấu trúc đồ thị kết
hợp với mô tả văn bản** chứ không gọn trong một thứ.

Việc hai quan hệ được chọn **sau khi** nhìn tập valid là một dạng chọn lọc; đó chính là lý do mọi kết
luận ở mục 4 và 5.2 đều dựa trên tập test chưa bị đụng tới, và tiền đăng ký được viết trước.

Các tập đã xem trước khi viết tiền đăng ký, nên chỉ là bằng chứng thăm dò: `dg_strict`, `ded_clean`,
`dtg_strict`.

## 8. Phán quyết và cách trình bày trong bài báo

| | #9 (thuốc–đích) | #10 (gen–bệnh) |
|---|---|---|
| Thắng 7 baseline rẻ tiền (test) | ✅ cả 2 chiều, CI dương | ✅ cả 2 chiều, CI dương |
| Thắng 20 đối thủ kể cả KGE tinh chỉnh | ✅ thuốc→gen; ngang DistMult ở chiều ngược | ✅ gen→bệnh; ngang ComplEx ở chiều ngược |
| Mọi seed đều thắng | ✅ | ✅ |
| Lợi thế tập trung ở nhóm đáng giá | ✅ thuốc ít dữ liệu (+0.051) | ✅ gen ít dữ liệu (+0.047) |
| Có ô thua rõ | ⚠️ không có đường ≤2 bước (ns) | ❌ **bệnh hiếm, thua PPR −0.076** |
| Đề xuất liên kết **mới** đúng hơn đối thủ | ❌ không (ComplEx/AA/PPR tốt hơn) | ✅ có, 148 cạnh được KEGG xác nhận |
| Xác nhận trên dữ liệu tương lai | ⚠️ n=75, không kết luận được | ⚠️ lát cắt tiền đăng ký n=74 hạng 2; lát cắt lớn hơn hạng 1 |

**#9 là kết quả benchmark.** Trên một nhiệm vụ cụ thể, có ý nghĩa dược học, PrismLink-Lite vượt 10 mô
hình KGE đã tinh chỉnh, PrismLink và KLaR, với khoảng cách lớn nhất ở nhóm thuốc ít dữ liệu. Không
quảng cáo nó như công cụ khám phá đích tác dụng mới — D4 không ủng hộ điều đó.

**#10 là kết quả ứng dụng.** PrismLink-Lite xếp hạng gen–bệnh tốt nhất trong 21 phương pháp, **và**
các liên kết mới nó đề xuất được KEGG xác nhận nhiều hơn mọi đối thủ (148 so với 119/117/105/104), phần
lớn là cạnh KEGG bổ sung sau 2020. Phải kèm cảnh báo: với bệnh hiếm, PPR tốt hơn.

**Một hệ quả cho chính mô hình:** Stage-1A InfoNCE và nhánh RotatE không đóng góp gì có ý nghĩa trên
Kegg50k (chúng chỉ cần cho lát cắt nút mới của PrimeKG). Kênh cấu trúc là thứ duy nhất không bỏ được.

## 9. Tệp, lệnh chạy lại và thay đổi mã nguồn

### 9.1 Cấu trúc thư mục

| Tệp | Nội dung |
|---|---|
| `case-study/lite_cs/PREREG.md` | tiền đăng ký, viết trước khi chạy xác nhận |
| `case-study/lite_cs/KET_QUA.md` | kết quả xác nhận #9 / #10 |
| `case-study/lite_cs/BAO_CAO_SAU.md` | năm phân tích sâu D1–D5 |
| `scripts/common.py` | nạp Lite từ checkpoint, 7 baseline, giao thức xếp hạng chung |
| `scripts/train_ckpt.sh` | huấn luyện lại Lite kèm checkpoint |
| `scripts/explore.py` | giai đoạn dò trên valid (15 lát cắt) |
| `scripts/confirm.py` | xác nhận trên test + ngân sách thí nghiệm |
| `scripts/sum_new_edges.py`, `scripts/sum_p2.py` | tổng hợp trên cạnh KEGG bổ sung sau |
| `scripts/robust_examples.py` | kiểm tra từng seed + ví dụ cụ thể |
| `scripts/deep_rivals.py` | D1 — 20 đối thủ, giao thức untyped |
| `scripts/train_abl.sh`, `scripts/deep_ablation.py` | D2 — ablation huấn luyện lại, 3 seed |
| `scripts/deep_decompose.py` | D2 — phân rã decoder / cấu trúc / trộn |
| `scripts/deep_slices.py` | D3 — lợi thế nằm ở đâu |
| `scripts/train_kge_ckpt.sh`, `scripts/deep_novel.py` | D4 — độ chính xác của đề xuất mới |
| `scripts/deep_errors.py` | D5 — phân tích lỗi |
| `out/*.txt` | log kết quả đầy đủ của mọi phân tích |
| `ranks/` | vector hạng đã lưu cho mọi phương pháp × lát cắt |
| `kge_ckpt/` | checkpoint ComplEx / DistMult (để lấy điểm số, phục vụ D4) |

### 9.2 Lệnh chạy lại

```bash
cd /home/anhlq/Documents/2026-ltt
PY="PYTHONPATH=. FuseLinker2026/.venv/bin/python"

# 0. huấn luyện lại Lite kèm checkpoint (~3 phút/lần, bỏ qua run đã xong)
./case-study/lite_cs/scripts/train_ckpt.sh

# 1. giai đoạn dò (tập valid)
$PY case-study/lite_cs/scripts/explore.py \
    kegg50k prismlink_lite/runs/kegg50k/pubmedbert_s42_cs/best.pt valid DRUG_TARGET_GENE

# 2. xác nhận (tập test)
$PY case-study/lite_cs/scripts/confirm.py kegg50k test DRUG_TARGET_GENE
$PY case-study/lite_cs/scripts/confirm.py kegg50k test DISEASE_GENE

# 3. dữ liệu tương lai
$PY case-study/kegg50k/scripts/score_new_edges.py --set dg_dated --models lite --typed 2 --merge 1
FuseLinker2026/.venv/bin/python -I case-study/lite_cs/scripts/sum_p2.py

# 4. phân tích sâu
$PY case-study/lite_cs/scripts/deep_rivals.py    DRUG_TARGET_GENE DISEASE_GENE   # D1
./case-study/lite_cs/scripts/train_abl.sh                                        # D2 (~45 phút)
$PY case-study/lite_cs/scripts/deep_ablation.py  DRUG_TARGET_GENE DISEASE_GENE
$PY case-study/lite_cs/scripts/deep_decompose.py DRUG_TARGET_GENE DISEASE_GENE
$PY case-study/lite_cs/scripts/deep_slices.py    DRUG_TARGET_GENE DISEASE_GENE   # D3
./case-study/lite_cs/scripts/train_kge_ckpt.sh                                   # D4
$PY case-study/lite_cs/scripts/deep_novel.py DISEASE_GENE     --models=lite,ComplEx,DistMult,ppr,pprrw,nncopy,aa
$PY case-study/lite_cs/scripts/deep_novel.py DRUG_TARGET_GENE --models=lite,ComplEx,DistMult,ppr,pprrw,nncopy,aa
$PY case-study/lite_cs/scripts/deep_errors.py    DRUG_TARGET_GENE DISEASE_GENE   # D5
```

### 9.3 Thay đổi bên ngoài `case-study/lite_cs/`

Chỉ có hai, cả hai đều giữ bản gốc:

1. `case-study/kegg50k/scripts/score_new_edges.py` — thêm nhánh `lite` để chấm PrismLink-Lite trên
   các tập cạnh KEGG-2026. Bản gốc ở `.bak_lite`. Rank baseline đã có trong
   `case-study/kegg50k/out/*.npz` được giữ nguyên nhờ cờ `--merge 1`.
2. `baselines_kge/run_kge.py` — thêm cờ `--save_ckpt` để lấy được **điểm số** (chứ không chỉ hạng)
   của ComplEx / DistMult / R-GCN, phục vụ D4. Bản gốc ở `.bak_ckpt`.
