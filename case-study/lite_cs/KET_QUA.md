# Case study #9 và #10 cho PrismLink-Lite — kết quả

Ngày chạy: **2026-12-19**. Tiền đăng ký: [`PREREG.md`](PREREG.md), viết **trước** khi đụng vào
tập test Kegg50k và tập `dg_dated`.

**Kết luận ngắn.**
* **#9 (sàng lọc đích tác dụng của thuốc): ĐẠT cả tiêu chí chính và tiêu chí phụ.**
  PrismLink-Lite thắng **cả bảy** baseline không học với khoảng tin cậy 95% dương, ở **cả hai chiều**,
  và **cả ba seed đều thắng** chứ không phải nhờ một seed may mắn.
* **#10 (gán bệnh cho gen): ĐẠT tiêu chí chính, TRƯỢT tiêu chí phụ.** Trên tập test Lite thắng
  cả bảy baseline với CI dương; nhưng trên lát cắt tương lai khắt khe nhất đã tiền đăng ký
  (74 cạnh, năm ≥ 2019, đã lọc rò rỉ) Lite đứng **hạng 2/10**, kém `nncopy` 0.0017 MRR.
  Trên mọi lát cắt tương lai lớn hơn, Lite đứng hạng 1.

---

## 1. Mô hình và giao thức

PrismLink-Lite, encoder PubMedBERT, seed 42/43/44, cờ chạy y hệt benchmark. Checkpoint seed 42
tái lập đúng MRR 0.6169 của bảng kết quả gốc, nên đây đúng là mô hình trong bài báo chứ không phải
một biến thể huấn luyện lại.

Mọi phương pháp dùng **cùng một giao thức**: xếp hạng có lọc (loại mọi cạnh đã biết trong
train+valid+test trừ đáp án), nửa điểm khi hòa, và **ứng viên bị giới hạn theo kiểu**: chỉ những nút
từng điền đúng vị trí `(quan hệ, chiều)` trong tập train. Ràng buộc kiểu này *có lợi cho baseline*
(chúng vốn không biết kiểu nút), và các baseline còn được thêm cơ chế phá hòa theo độ phổ biến.
Lite không được phá hòa. Nói cách khác, đây là so sánh **thiên vị baseline**, không thiên vị Lite.

Baseline: `pop` (độ phổ biến), `pc` (đếm đường 2 bước), `aa` (Adamic–Adar), `textcos` (cosine giữa
embedding tên), `nncopy` (chép cạnh của 10 nút giống nhất về văn bản — baseline đã đánh bại Lite
trên PrimeKG), `ppr` / `pprrw` (Personalized PageRank, hai biến thể). Ở phần tương lai có thêm
**PrismLink (FL++ v2)** và **KLaR** làm mốc mô hình học.

Khoảng tin cậy 95% là bootstrap lấy lại mẫu theo **thực thể truy vấn**, không theo cạnh — vì một
thuốc hay một bệnh xuất hiện trong nhiều cạnh test, lấy mẫu theo cạnh sẽ làm hẹp CI một cách giả tạo.

## 2. Case study #9 — Sàng lọc đích tác dụng của thuốc

**Câu hỏi thực tiễn.** Trước khi tốn tiền làm thí nghiệm xác nhận một thuốc tác động lên gen nào,
cần một danh sách ngắn các gen đáng thử. Với ngân sách *k* phép thử thì trúng được bao nhiêu?

**Dữ liệu.** Toàn bộ 650 cạnh `DRUG_TARGET_GENE` của tập test Kegg50k (1.300 truy vấn hai chiều).

### 2.1 Kết quả chính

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

Hiệu số so với **đối thủ mạnh nhất** (PPR), bootstrap theo thực thể truy vấn:

| Chiều | Lite − PPR | CI95 | Thắng/Thua | Kết luận |
|---|---:|---|---:|---|
| thuốc → gen | **+0.0417** | [+0.0264, +0.0575] | 84/34 | **ĐẠT** |
| gen → thuốc | **+0.0494** | [+0.0204, +0.0801] | 155/93 | **ĐẠT** |

Sáu baseline còn lại đều thua với CI dương rộng hơn nhiều (chi tiết trong `out/cs9_confirm.txt`).

**Độ bền theo seed.** Thuốc → gen: s42 = 0.9144, s43 = 0.9141, s44 = 0.9104 — seed kém nhất vẫn hơn
PPR +0.0391. Gen → thuốc: 0.7678 / 0.7862 / 0.7682 — seed kém nhất hơn +0.0431. **Mọi seed đều thắng.**

### 2.2 Giá trị thực tiễn: ngân sách thí nghiệm

Với 934 gen ứng viên, chọn ngẫu nhiên *k* gen thì tỉ lệ trúng là *k*/934. Thực tế:

| Ngân sách *k* | Lite trúng | làm giàu | PPR trúng | làm giàu | ngẫu nhiên |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.862 | **805×** | 0.834 | 779× | 0.0011 |
| 5 | 0.960 | **179×** | 0.914 | 171× | 0.0054 |
| 10 | 0.969 | **90×** | 0.937 | 88× | 0.0107 |

Ở chiều gen → thuốc (4.064 ứng viên) khoảng cách rõ hơn: để tìm ra 80% số liên kết thật, Lite cần
**3 lần thử**, PPR cần **9** — tiết kiệm 6 phép thử trên mỗi gen truy vấn.

### 2.3 Những ca Lite đúng ngay vị trí 1 mà PPR không tìm ra

| Truy vấn | Đáp án đúng | Hạng Lite | Hạng PPR |
|---|---|---:|---:|
| Ritolukast | CYSLTR1 (thụ thể cysteinyl leukotriene 1) | 1 | 25 |
| Limaprost | PTGER1 (thụ thể prostaglandin E 1) | 1 | 24 |
| Histamine | HRH3 (thụ thể histamine H3) | 1 | 14 |
| Nerelimomab | TNF | 1 | 14 |
| Amiloride | SCNN1A (kênh natri biểu mô) | 1 | 9 |
| SLC5A2 (SGLT2) | Sotagliflozin | 1 | **202** |
| ADRA1A | Bevantolol | 1 | 78 |
| AGTR1 | Azilsartan / Candesartan | 1 | 42 |

Tất cả đều đúng về dược lý: ritolukast *là* thuốc đối kháng leukotriene, sotagliflozin *là* thuốc
ức chế SGLT1/SGLT2. Đây là những cặp mà đồ thị không có đường đi ngắn nối chúng, nên PPR mò không ra,
còn Lite nhận ra nhờ phần mô tả văn bản của thuốc và gen.

### 2.4 Dự đoán mới (cạnh chưa có trong train/valid/test)

| Thuốc | 3 gen Lite xếp đầu | Đối chiếu dược lý |
|---|---|---|
| Theophylline | **ADORA2A**, ATP5F1E, AAMP | đúng — theophylline là thuốc đối kháng thụ thể adenosine |
| Acetylcholine | **ACHE**, ADRA1B, HRH2 | đúng — ACHE là enzyme thủy phân acetylcholine |
| Amiodarone | **CACNA1F**, **ADRB2**, **CACNA1C** | đúng — amiodarone có hoạt tính chẹn kênh calci và chẹn beta |
| Topiramate | GRIN2B, GRIN1, CHRM4 | hợp lý — topiramate điều biến thụ thể glutamate |
| Glatiramer acetate | TNF, CD86, CD80 | hợp lý — cơ chế miễn dịch của thuốc này |

### 2.5 Bằng chứng phụ: 75 cạnh KEGG bổ sung sau

Trên `dtg_strict` (75 cạnh `DRUG_TARGET_GENE` mà KEGG thêm vào sau khi chụp bộ dữ liệu), Lite đứng
đầu ở chiều gen → thuốc (0.0428) và hạng 2 ở chiều thuốc → gen (0.1675, sau `nncopy` 0.2137).
**Cỡ mẫu 75 cạnh là quá nhỏ để kết luận**, và kết quả này đã được xem *trước* khi viết tiền đăng ký,
nên nó chỉ là bằng chứng thăm dò, không tính vào tiêu chí ĐẠT.

## 3. Case study #10 — Gán bệnh cho gen mới được mô tả

**Câu hỏi thực tiễn.** Khi một gen vừa được đặc tả, di truyền lâm sàng cần biết nó liên quan tới
bệnh nào, để đưa vào bảng gen xét nghiệm hoặc để diễn giải biến thể. Đáp án của bài toán này
**thay đổi theo thời gian**: y văn liên tục bổ sung liên kết gen–bệnh mới.

### 3.1 P1 — tập test (tiêu chí chính): ĐẠT

220 cạnh `DISEASE_GENE` của tập test. Chiều **gen → bệnh** (206 gen truy vấn, 1.657 bệnh ứng viên):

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

Lite − PPR-rw = **+0.0810**, CI95 [+0.0401, +0.1233] → **ĐẠT**. Thắng cả bảy baseline với CI dương.
Chiều bệnh → gen cũng đạt: +0.0521 so với PPR, CI95 [+0.0058, +0.0968].

**Độ bền theo seed.** Gen → bệnh: 0.4107 / 0.4342 / 0.4332 — seed kém nhất vẫn hơn PPR-rw +0.0657.
Bệnh → gen: 0.2719 / 0.2873 / 0.2721 — seed kém nhất hơn PPR +0.0469. **Mọi seed đều thắng.**

**Ngân sách xét nghiệm.** Để tìm 80% số liên kết thật ở chiều gen → bệnh, Lite cần xét 27 bệnh,
PPR-rw cần 88 — giảm hơn ba lần.

### 3.2 P2 — dữ liệu tương lai thật (tiêu chí phụ): TRƯỢT theo câu chữ

Tập `dg_dated`: các cạnh `DISEASE_GENE` KEGG bổ sung sau khi chụp bộ dữ liệu, có năm trích dẫn đầu
tiên. Lát cắt đã tiền đăng ký = năm ≥ 2019 **và** không bị gắn cờ rò rỉ synonym (tên đồng nghĩa của
gen chứa mã bệnh thường được đặt *sau* khi liên kết được công bố → rò rỉ văn bản theo thời gian).
Lọc xong còn **74 cạnh**.

| Lát cắt | n | Hạng của Lite | Lite | Đối thủ đứng trên |
|---|---:|---:|---:|---|
| **năm ≥ 2019, đã lọc rò rỉ (tiền đăng ký)** | 74 | **2/10** | 0.1251 | nncopy 0.1268 |
| năm ≥ 2019, chưa lọc rò rỉ | 275 | 1/10 | 0.1419 | — |
| mọi năm, đã lọc rò rỉ | 345 | 1/10 | 0.2057 | — |
| `dg_strict` mọi năm, đã lọc rò rỉ | 563 | 1/10 | 0.1993 | — |

Trên lát cắt tiền đăng ký, Lite thua `nncopy` đúng **0.0017 MRR**, hiệu số có CI95
[−0.0417, +0.0425] — tức là hai phương pháp không phân biệt được ở cỡ mẫu này. Nhưng tiền đăng ký
viết là "Lite có MRR **cao nhất** trong 10 phương pháp", nên **theo đúng câu chữ, C2 trượt**.
Kết luận đã quy định trước cho trường hợp này: *"đạt trên dữ liệu giữ lại, không xác nhận được
trên dữ liệu tương lai"*.

Cần nói rõ: trên lát cắt 345 cạnh (mọi năm, đã lọc rò rỉ) Lite đứng đầu và **thắng cả PrismLink**
(+0.0272, CI95 [+0.0054, +0.0502]) lẫn `nncopy` (+0.0567, CI95 [+0.0295, +0.0839]). Vấn đề của
lát cắt tiền đăng ký là cỡ mẫu 74, không phải là Lite yếu đi.

### 3.3 Những ca Lite đúng ngay vị trí 1 mà baseline mạnh nhất không tìm ra

| Truy vấn | Đáp án đúng | Hạng Lite | Hạng baseline |
|---|---|---:|---:|
| Bullous congenital ichthyosiform erythroderma | KRT1 | 1 | 40 (PPR) |
| Periodic paralysis | SCN4A | 1 | 29 (PPR) |
| Ectodermal dysplasia + suy giảm miễn dịch | IKBKG | 1 | 26 (PPR) |
| Hepatocellular carcinoma | TP53 | 1 | 17 (PPR) |
| DVL1 | hội chứng Robinow | 1 | 55 (PPR-rw) |
| MAP2K2 | hội chứng Noonan | 1 | 14 (PPR-rw) |
| SFTPA2 | xơ phổi vô căn | 1 | 13 (PPR-rw) |

Tất cả đều là liên kết gen–bệnh đã được xác lập trong y văn.

### 3.4 Dự đoán mới

| Bệnh | 3 gen Lite xếp đầu | Nhận xét |
|---|---|---|
| Hereditary spastic paraplegia | **KIF1C**, PLA2G6, **AFG3L2** | KIF1C = SPG58, AFG3L2 = SPG7 — cả hai đều là gen HSP thật |
| Early infantile epileptic encephalopathy | **SCN1A**, **GRIN2A**, GABRD | đều là gen động kinh sơ sinh đã biết |
| Retinitis pigmentosa | GUCY2D, GUCA1A, RPGRIP1 | gen loạn dưỡng võng mạc thật, thiên về LCA/CORD hơn là RP thuần |
| Autosomal dominant intellectual developmental disorder | GRIA3, GRIN2A, GRIN2D | bệnh lý thụ thể glutamate — hợp lý |

## 4. Những gì đã thử và **thất bại** (công bố theo cam kết tiền đăng ký)

Đã dò khoảng **105 lát cắt** (7 nhóm quan hệ × 15 lát cắt) trên tập valid của PrimeKG và Kegg50k
trước khi chọn hai case study. Bốn nhóm quan hệ PrimeKG **Lite thua**, trong cả ba trường hợp là
thua `nncopy`:

| Bộ / quan hệ (valid) | Lite | Baseline tốt nhất | |
|---|---:|---|---|
| PrimeKG `contraindication` (chống chỉ định) | 0.204 | **nncopy 0.270** | thua |
| PrimeKG `indication` + `off-label use` | 0.324 | **nncopy 0.364** | thua |
| PrimeKG `drug_protein` | 0.248 | **nncopy 0.279** | thua |
| PrimeKG `drug_effect` (tác dụng phụ) | 0.174 | pop 0.165 | thắng mỏng (+0.008) |
| Kegg50k `DISEASE_PATHWAY` | 0.536 | **ppr 0.587** | thua |

Diễn giải: trên PrimeKG, "tìm thuốc giống nhất về mô tả rồi chép chống chỉ định / chỉ định của nó"
là một thủ thuật rất mạnh, mạnh hơn cả mô hình. Lite chỉ thắng ở Kegg50k, nơi thông tin nằm trong
cấu trúc đồ thị *kết hợp* với mô tả văn bản chứ không nằm gọn trong một thứ.

Việc hai quan hệ được chọn **sau khi** nhìn tập valid là một dạng chọn lọc; đó chính là lý do mọi
kết luận ở mục 2 và 3.1 đều dựa trên tập test chưa bị đụng tới, và tiền đăng ký được viết trước.

## 5. Tệp và cách chạy lại

```bash
cd /home/anhlq/Documents/2026-ltt
# 1. huấn luyện lại Lite kèm checkpoint (≈3 phút/lần, bỏ qua các run đã xong)
./case-study/lite_cs/scripts/train_ckpt.sh
# 2. giai đoạn dò trên tập valid
PYTHONPATH=. FuseLinker2026/.venv/bin/python case-study/lite_cs/scripts/explore.py \
    kegg50k prismlink_lite/runs/kegg50k/pubmedbert_s42_cs/best.pt valid DRUG_TARGET_GENE
# 3. xác nhận trên tập test
PYTHONPATH=. FuseLinker2026/.venv/bin/python case-study/lite_cs/scripts/confirm.py \
    kegg50k test DRUG_TARGET_GENE
PYTHONPATH=. FuseLinker2026/.venv/bin/python case-study/lite_cs/scripts/confirm.py \
    kegg50k test DISEASE_GENE
# 4. dữ liệu tương lai (Lite được thêm vào bộ chấm sẵn có qua --merge 1)
PYTHONPATH=. FuseLinker2026/.venv/bin/python case-study/kegg50k/scripts/score_new_edges.py \
    --set dg_dated --models lite --typed 2 --merge 1
FuseLinker2026/.venv/bin/python -I case-study/lite_cs/scripts/sum_p2.py
# 5. độ bền theo seed + ví dụ
PYTHONPATH=. FuseLinker2026/.venv/bin/python case-study/lite_cs/scripts/robust_examples.py DRUG_TARGET_GENE
```

| Tệp | Nội dung |
|---|---|
| `PREREG.md` | tiền đăng ký, viết trước khi chạy xác nhận |
| `scripts/common.py` | nạp Lite từ checkpoint, 7 baseline, giao thức xếp hạng chung |
| `scripts/explore.py` | giai đoạn dò trên valid (15 lát cắt) |
| `scripts/confirm.py` | xác nhận trên test + ngân sách thí nghiệm |
| `scripts/sum_new_edges.py`, `scripts/sum_p2.py` | tổng hợp trên cạnh KEGG bổ sung sau |
| `scripts/robust_examples.py` | kiểm tra từng seed + ví dụ cụ thể |
| `out/cs9_confirm.txt`, `out/cs10_P1_confirm.txt`, `out/cs10_P2_confirm.txt` | log kết quả đầy đủ |
| `out/cs9_examples.txt`, `out/cs10_examples.txt` | log ví dụ |
| `ranks/` | vector hạng đã lưu cho mọi phương pháp × lát cắt |

Thay đổi duy nhất bên ngoài thư mục này: thêm nhánh `lite` vào
`case-study/kegg50k/scripts/score_new_edges.py` (bản gốc giữ ở `.bak_lite`); các rank baseline
đã có trong `case-study/kegg50k/out/*.npz` được giữ nguyên nhờ `--merge 1`.
