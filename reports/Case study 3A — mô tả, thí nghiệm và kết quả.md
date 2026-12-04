# Case study 3A: tái phát hiện các cạnh KEGG được thêm sau Kegg50k

*Bản chốt, 2026-12-04.* Đây là bản 3A gốc (các bước A1, A3, A4). Bản làm lại thử với mô hình train trên toàn bộ Kegg50k
(`case-study/kegg50k/out_all/`) **không** dùng cho case study này.

---

## 1. Tóm tắt

Kegg50k là một bản chụp của KEGG vào khoảng năm 2018. Từ đó tới nay, KEGG đã ghi thêm hàng nghìn quan hệ mới giữa
chính các thuốc, bệnh và gen có trong Kegg50k. Câu hỏi của case study: **mô hình chỉ học từ bản chụp cũ có xếp các
quan hệ được thêm về sau lên đầu danh sách không?**

- Đề thi: **1,103 cạnh thuốc→bệnh** (tập sạch) và **1,016 cạnh bệnh→gen** mà KEGG thêm sau 2020-08-04. Cả hai đầu
  của mỗi cạnh đều đã có trong Kegg50k.
- Mô hình: FL++ (checkpoint benchmark `best_pubmedbert_rich`, 3 seed), so với KLaR và 7 baseline không học.
- Kết quả chính:
  1. **FL++ thắng rõ KLaR và Pop** ở mọi tập và mọi chiều, CI95 không chứa 0.
  2. **FL++ đứng một mình ngang các baseline không học mạnh nhất**: PPR random-walk về cấu trúc, nncopy về tên.
     FL++ chỉ thắng mọi baseline một cách vững ở chiều bệnh→?gen.
  3. **Bộ xếp hạng lai (đồ thị + nncopy + FL++) tốt nhất ở 7/8 ô.** Nó tăng MRR khoảng 14–16% so với FL++ đơn lẻ, và
     **phần tăng này là riêng của FL++**: thay FL++ bằng KLaR thì không tăng gì.
- Luận điểm đề xuất cho bài báo: *FL++ mang tín hiệu mà các phương pháp đồ thị (PPR, DWPC), phương pháp dựa trên tên
  (nncopy) và KLaR không có. Thêm FL++ vào một bộ xếp hạng đồ thị + text giúp tái phát hiện tốt hơn các quan hệ
  thuốc–bệnh và bệnh–gen mà KEGG ghi thêm về sau.*

---

## 2. Dữ liệu

### 2.1. Kegg50k và thời điểm dựng

Kegg50k (Mohamed, Nováček & Nounu, ACM SAC 2019) có 16,201 node, 9 quan hệ và 63,080 triple (train/valid/test =
57,080 / 3,000 / 3,000). Bài gốc không công bố phiên bản KEGG. Thời điểm dựng được suy ra bằng cách đối chiếu ID node
với các snapshot KEGG MEDICUS lưu tại DBCLS:
- Node mới nhất là D11095 và H02194.
- Snapshot 2017-12-15 thiếu 44 thuốc và 205 bệnh của Kegg50k.
- Snapshot 2020-08-04 có đủ mọi thuốc và gần như mọi bệnh.

→ Kegg50k được dựng **giữa 2017-12 và 2020-08**, nhiều khả năng năm 2018.

Kegg50k **không phải mẫu con ngẫu nhiên**. Xét các cạnh có ở cả snapshot 2017 lẫn 2020 và có hai đầu thuộc Kegg50k,
Kegg50k chứa 99.7% cạnh bệnh–gen và 98.9% cạnh thuốc–bệnh. Vì vậy, một cạnh có trong KEGG hôm nay mà vắng trong
Kegg50k gần như chắc chắn là cạnh **được thêm sau**, không phải cạnh bị bỏ sót khi lấy mẫu.

### 2.2. Định nghĩa "cạnh mới"

> Triple thuộc một quan hệ của Kegg50k, **hai đầu đều là node Kegg50k**, có trong KEGG REST ngày 2026-12-02, **vắng
> trong train/valid/test của Kegg50k** và **vắng trong snapshot KEGG MEDICUS 2020-08-04** (DBCLS).

### 2.3. Các tập cạnh

| Tập | n cạnh | Mô tả |
|---|---|---|
| **`ded_clean`** (tập chính 1) | 1,103 | Thuốc→bệnh (DRUG_EFFICACY_DISEASE). Đã bỏ 541 cạnh "đường tắt": thuốc khác có **tập đích giống hệt** đã nối với cùng bệnh trong train, hoặc thuốc là **dạng muối** của một thuốc đã có chỉ định đó (trùng từ đầu của tên) |
| **`dg_strict`** (tập chính 2) | 1,016 | Bệnh→gen (DISEASE_GENE), toàn bộ cạnh mới |
| `ded_strict` | 1,644 | Thuốc→bệnh, toàn bộ cạnh mới |
| `dg_dated` năm ≥ 2019 | 275 | Cạnh bệnh→gen có bài trích dẫn sớm nhất của KEGG từ 2019 trở đi, tức "khoa học mới thật" (lấy từ 546 cạnh xác định được năm) |
| `dtg_strict` | 75 | Thuốc→gen. Quá nhỏ, chỉ báo cáo phụ |

Ghi chú khi diễn giải:
- Nhiều cạnh thuốc→bệnh mới là KEGG **bắt kịp** các chỉ định đã ghi trên nhãn từ lâu của thuốc cũ (corticosteroid,
  thuốc alkyl hoá, platin). Vì vậy cả tập này được gọi là "**tái phát hiện** các sự thật được tuyển chọn sau snapshot".
  Chữ "khoa học mới" chỉ dùng cho tập năm ≥ 2019.
- 341/583 thuốc có cạnh thuốc→bệnh mới **chưa có chỉ định nào** trong Kegg50k. 479/1,016 cạnh bệnh→gen mới trỏ tới gen
  **chưa có bệnh nào** trong train.

---

## 3. Các mô hình được so sánh

| Mô hình | Loại | Mô tả |
|---|---|---|
| **FL++** | học | Checkpoint benchmark `fuselinker_plus/runs/kegg50k/best_pubmedbert_rich/seed{42,43,44}_full1vsall` (test MRR Kegg50k 0.4884 / 0.4942 / 0.4899). Train trên tập train Kegg50k. Encoder text PubMedBERT. Điểm = DistMult |
| **KLaR** | học | Checkpoint `klar/output/KLaR_pubmedbert_E64_K4_seed{42,43,44}` (test MRR 0.327 / 0.302 / 0.328). Đối thủ chính trong bài báo |
| Pop | không học | Độ phổ biến của ứng viên trong quan hệ đó (số cạnh train) |
| CN / PC / AA | không học | Số hàng xóm chung; Adamic–Adar |
| **PPR** | không học | Personalized PageRank với chính toán tử APPNP của FL++ (Â chuẩn hoá đối xứng có self-loop, α = 0.15, K = 10), gieo tại node query |
| **PPR-rw** | không học | PPR random-walk cổ điển (P = D⁻¹A, α = 0.15, K = 20) |
| **nncopy** | không học, dùng text | Lấy 10 node có hồ sơ tên (PubMedBERT `fp_name_rich`) gần nhất với node query, rồi "mượn" các cạnh cùng quan hệ của chúng, có trọng số theo cosine |
| **DWPC** | không học | 9 metapath kiểu Rephetio cho mỗi quan hệ (damping 0.4, có kiểu quan hệ). Ví dụ thuốc→gen đích←thuốc→bệnh. Metapath tốt nhất được chọn trên valid+test Kegg50k |

Mọi đặc trưng đồ thị chỉ dùng **đồ thị train Kegg50k**, giống hệt đầu vào của FL++.

---

## 4. Giao thức đánh giá

- **Xếp hạng full filtered**, cả hai chiều (đoán đuôi và đoán đầu). Bộ lọc gồm mọi triple của Kegg50k cộng **mọi cạnh
  KEGG hiện biết** của quan hệ đó, trừ chính đáp án.
- **typed = 1 là số chính:** chỉ xếp hạng các node cùng loại với đáp án (ví dụ đoán bệnh thì xếp 1,873 bệnh). Mọi mô
  hình đều nhận cùng ràng buộc này. typed = 0 (xếp toàn bộ 16,201 node) chỉ báo cáo phụ: PPR thất bại ở chế độ này vì
  xếp các hub sai loại lên đầu, nên so sánh sẽ thiên vị FL++.
- **Chỉ số:** MRR (hạng 1 = 1, hạng 2 = 1/2, …), hoà tính nửa hạng. Kèm H@10 và AUROC ghép cặp cùng decile bậc.
- **3 seed** cho FL++ và KLaR. Với mỗi cạnh, reciprocal rank lấy trung bình qua seed. Báo cáo thêm seed tệ nhất.
- **CI95 bằng bootstrap theo thực thể query** (2,000–10,000 lần lặp), vì nhiều cạnh chung một query.
- **Đăng ký trước:** tiêu chí của A4 được ghi vào `case-study/kegg50k/PLAN_A4.md` trước khi chạy trên các cạnh 2026.
  Mọi thay đổi sau đó đều có trong nhật ký của file đó.

Đoán mò cho MRR khoảng 0.004 (1,873 bệnh) hoặc 0.001–0.002 (8,881 gen, 4,670 thuốc).

---

## 5. Các thí nghiệm

| Bước | Câu hỏi | Script | Kết quả lưu ở |
|---|---|---|---|
| A0 | Nạp lại checkpoint có ra đúng rank test Kegg50k không? | `scripts/dump_ranks.py`, `score_new_edges.py --set kegg_test` | `ranks_test/` |
| A1 | FL++ có thắng KLaR, Pop, CN trên cạnh mới không? | `scripts/score_new_edges.py` | `out/A1_ket_qua.md` |
| A3 | FL++ có thắng các baseline không học mạnh (nncopy, PC/AA, PPR, PPR-rw) không? | `score_new_edges.py --typed 0/1/2`, `summarize_A3.py` | `out/A3_ket_qua.md`, `out/A3_summary.csv` |
| A4 | (a) DWPC có thắng FL++ không? (b) Bộ lai có FL++ có tốt hơn bộ lai không FL++ không? | `scripts/a4_stack.py --mode dev / final`, `a4_summary.py` | `out_A4/A4_ket_qua.md`, `out_A4/summary_table.md` |
| A4-rò rỉ | Rò rỉ theo thời gian qua tên đồng nghĩa của gen | `scripts/a4_synleak.py` | `out_A4/synleak.txt` |

### 5.1. Thiết kế bộ xếp hạng lai (A4)

- Đặc trưng cho mỗi cặp (query, ứng viên):
  - **đồ thị:** log độ phổ biến, log bậc, PPR, PPR-rw (chuẩn hoá z theo query) và 9 DWPC;
  - **text không học:** nncopy và chỉ báo nncopy > 0;
  - **FL++:** điểm DistMult chuẩn hoá z theo query.
- Mô hình: hồi quy logit có điều kiện (softmax trên mọi ứng viên cùng loại, đã lọc), L2 = 1e-2, LBFGS. Một mô hình cho
  mỗi (quan hệ, chiều), không tinh chỉnh siêu tham số.
- Ba bộ lai:
  - `S1` = đồ thị + nncopy (không có mô hình học);
  - `S2` = S1 + FL++ (mỗi seed một bộ);
  - đối chứng `S1+KLaR` = KLaR ngồi vào chỗ của FL++.
- **Dữ liệu fit:** cạnh valid + test của Kegg50k cùng quan hệ (thuốc→bệnh 167, bệnh→gen 439). Các cạnh này không được
  dùng để train FL++. Cạnh KEGG 2026 không bao giờ được dùng để fit hay chọn bất cứ thứ gì.
- **DEV:** trước khi chấm cạnh 2026, chạy 2-fold valid↔test trong Kegg50k. DEV cho S2 − S1 = +0.011 (không có ý nghĩa,
  n = 167), +0.030, +0.026, +0.038 (CI > 0), tức cùng hướng với kết quả cuối.

### 5.2. Tiêu chí đăng ký trước (4 ô chính = `ded_clean` và `dg_strict` × 2 chiều, typed = 1)

- **G:** báo cáo FL++ − DWPC tốt nhất.
- **C1:** S2 − S1 > 0, CI không chứa 0, ở ≥ 3/4 ô; không ô nào âm có ý nghĩa.
- **C2:** S2 − max(mọi mô hình đơn, kể cả FL++) > 0, CI không chứa 0, ở ≥ 3/4 ô.
- **C3:** seed FL++ tệ nhất vẫn cho S2 − S1 > 0 ở các ô đạt C1.

---

## 6. Kết quả

### 6.1. FL++ đơn lẻ so với các baseline (A1 + A3, typed = 1, MRR trung bình 3 seed)

| Tập | Chiều | FL++ | KLaR | Pop | nncopy | PPR | PPR-rw | FL++ − KLaR [CI95] | FL++ − baseline mạnh nhất [CI95] |
|---|---|---|---|---|---|---|---|---|---|
| ded_clean | thuốc → ?bệnh | **0.150** | 0.099 | 0.030 | 0.076 | 0.115 | 0.147 | **+0.051** [+0.033, +0.070] | PPR-rw +0.003 [−0.012, +0.017] |
| ded_clean | bệnh → ?thuốc | **0.067** | 0.038 | 0.036 | 0.051 | 0.045 | 0.055 | **+0.029** [+0.018, +0.042] | PPR-rw **+0.012** [+0.001, +0.024] |
| dg_strict | bệnh → ?gen | **0.070** | 0.026 | 0.004 | 0.043 | 0.053 | 0.046 | **+0.044** [+0.033, +0.058] | PPR **+0.018** [+0.005, +0.030] |
| dg_strict | gen → ?bệnh | **0.201** | 0.074 | 0.060 | 0.174 | 0.150 | 0.184 | **+0.127** [+0.112, +0.144] | PPR-rw +0.017 [−0.002, +0.034] |
| ded_strict | thuốc → ?bệnh | **0.258** | 0.135 | 0.056 | 0.149 | 0.197 | 0.240 | **+0.123** [+0.104, +0.144] | PPR-rw **+0.019** [+0.005, +0.032] |
| ded_strict | bệnh → ?thuốc | **0.078** | 0.046 | 0.036 | 0.047 | 0.054 | 0.065 | **+0.032** [+0.023, +0.042] | PPR-rw **+0.012** [+0.003, +0.022] |
| dg năm ≥ 2019 | bệnh → ?gen | **0.018** | 0.008 | 0.001 | 0.002 | 0.017 | 0.016 | **+0.010** [+0.005, +0.017] | PPR +0.001 [−0.009, +0.011] |
| dg năm ≥ 2019 | gen → ?bệnh | 0.129 | 0.035 | 0.076 | **0.138** | 0.057 | 0.078 | **+0.093** [+0.069, +0.119] | nncopy −0.010 [−0.040, +0.021] |

CN, PC và AA không bao giờ là baseline mạnh nhất (MRR 0.01–0.12). Với typed = 0, FL++ dẫn ở hầu hết các ô (ví dụ
`ded_clean` thuốc→?bệnh: FL++ 0.141, KLaR 0.089, nncopy 0.076, PPR 0.010), nhưng như đã nói ở mục 4, so sánh này thiên
vị FL++.

**Đọc bảng:**
- **FL++ > KLaR ở mọi ô** (+0.010 đến +0.127). Ở 4 tập chính (`ded_clean`, `ded_strict`, `dg_strict`, `dg_dated`),
  seed FL++ tệ nhất vẫn hơn seed KLaR tốt nhất.
- Trước PPR-rw và nncopy, FL++ thắng có ý nghĩa ở 4/8 ô. Ở 4 ô còn lại thì hoà, kể cả hai ô chính `ded_clean`
  thuốc→?bệnh và `dg_strict` gen→?bệnh. Tiêu chí ban đầu "thắng mọi baseline ở cả 4 ô chính" **không đạt**.

### 6.2. Cổng DWPC (A4-G)

Ở case study #4 (Hetionet), baseline metapath kiểu Rephetio thắng FL++. Trên Kegg50k thì ngược lại: **FL++ thắng DWPC
tốt nhất ở cả 4 ô chính**, CI > 0.

| Ô | FL++ − DWPC tốt nhất [CI95] |
|---|---|
| ded_clean thuốc → ?bệnh | +0.053 [+0.037, +0.072] |
| ded_clean bệnh → ?thuốc | +0.014 [+0.002, +0.025] |
| dg_strict bệnh → ?gen | +0.027 [+0.013, +0.043] |
| dg_strict gen → ?bệnh | +0.091 [+0.070, +0.110] |

### 6.3. Bộ xếp hạng lai (A4, typed = 1, CI95 bootstrap 10k theo thực thể query)

| Tập | Chiều | FL++ | Baseline đơn tốt nhất khác | S1 | S1+KLaR | **S2** | S2 − S1 | S2 − max(đơn) | S2 − (S1+KLaR) |
|---|---|---|---|---|---|---|---|---|---|
| ded_clean | thuốc → ?bệnh | 0.150 | PPR-rw 0.147 | 0.156 | 0.158 | **0.170** | **+0.014** [+0.006, +0.022] | **+0.021** [+0.010, +0.033] | **+0.013** [+0.005, +0.021] |
| ded_clean | bệnh → ?thuốc | 0.067 | PPR-rw 0.055 | 0.064 | 0.064 | **0.067** | +0.003 [−0.003, +0.009] | −0.000 [−0.007, +0.006] | +0.003 [−0.003, +0.008] |
| dg_strict | bệnh → ?gen | 0.070 | PPR 0.053 | 0.067 | 0.067 | **0.081** | **+0.014** [+0.007, +0.021] | +0.010 [−0.000, +0.021] | **+0.013** [+0.007, +0.020] |
| dg_strict | gen → ?bệnh | 0.201 | PPR-rw 0.184 | 0.206 | 0.210 | **0.233** | **+0.027** [+0.017, +0.037] | **+0.032** [+0.021, +0.044] | **+0.023** [+0.014, +0.033] |
| ded_strict | thuốc → ?bệnh | 0.258 | PPR-rw 0.240 | 0.285 | 0.286 | **0.295** | **+0.010** [+0.002, +0.018] | **+0.036** [+0.026, +0.047] | **+0.009** [+0.002, +0.016] |
| ded_strict | bệnh → ?thuốc | 0.078 | PPR-rw 0.065 | 0.079 | 0.080 | **0.086** | **+0.007** [+0.002, +0.012] | **+0.008** [+0.002, +0.015] | **+0.006** [+0.002, +0.011] |
| dg năm ≥ 2019 | bệnh → ?gen | 0.018 | PPR 0.017 | 0.023 | 0.021 | **0.028** | +0.005 [−0.004, +0.015] | **+0.010** [+0.001, +0.022] | **+0.007** [+0.001, +0.015] |
| dg năm ≥ 2019 | gen → ?bệnh | 0.129 | **nncopy 0.138** | 0.123 | 0.124 | 0.137 | +0.014 [−0.007, +0.034] | −0.001 [−0.027, +0.024] | +0.014 [−0.005, +0.033] |

**Đối chiếu tiêu chí:**

| Tiêu chí | Kết quả | Kết luận |
|---|---|---|
| G | FL++ thắng DWPC ở 4/4 ô | FL++ qua cổng |
| C1 | 3/4 ô đạt; ô `ded_clean` bệnh→?thuốc: +0.003 [−0.003, +0.009] | **Đạt** |
| C2 | 2 ô đạt rõ; ô `dg_strict` bệnh→?gen ở biên (+0.010, CI [−0.0002, +0.021], Wilcoxon p = 8e-5); ô `ded_clean` bệnh→?thuốc hoà | **Không đạt chặt** (2 rõ + 1 biên) |
| C3 | Seed tệ nhất: +0.010, +0.012, +0.025 | **Đạt** |

**Đọc bảng:**
- S2 là bộ xếp hạng tốt nhất ở 7/8 ô. Ở ô thứ 8, S2 hoà nncopy. So với FL++ đơn lẻ, MRR tăng khoảng 14–16% ở các ô
  chính (thuốc→?bệnh sạch 0.150 → 0.170; gen→?bệnh 0.201 → 0.233; bệnh→?gen 0.070 → 0.081).
- **Phần tăng là riêng của FL++:**
  - S1+KLaR ≈ S1 (Δ ≤ 0.003, mọi CI chứa 0);
  - S2 − (S1+KLaR) > 0 có ý nghĩa ở 6/8 ô;
  - trong bộ lai, FL++ có trọng số lớn nhất (khoảng 0.8–1.6 sau chuẩn hoá, so với ≤ 0.66 cho mọi đặc trưng khác).
- **AUROC ghép cặp cùng decile bậc** (kiểm soát "chỉ đoán node hub"): FL++ là mô hình đơn tốt nhất ở 7/8 ô.
  - `ded_clean` thuốc→?bệnh: PPR-rw 0.855, FL++ 0.893–0.915, S2 0.912–0.918.
  - `dg_strict` gen→?bệnh: PPR-rw 0.779, FL++ 0.842–0.861.
- Bộ lai nhỏ nhất `FL++ + PPR-rw` (2 đặc trưng) cũng hơn FL++ đơn lẻ có ý nghĩa ở 4/8 ô.

### 6.4. Kiểm tra rò rỉ theo thời gian qua tên đồng nghĩa của gen

Hồ sơ text của gen lấy từ NCBI gene_info **bản 2026**. Khi một gen được công bố là gây ra một thể bệnh, gen thường được
gắn thêm một tên đồng nghĩa là mã của thể bệnh đó. Ví dụ CD151 có "EBS7" (*epidermolysis bullosa simplex 7*), FTH1 có
"NBIA9", KIF1C có "SPG58". Các tên này thường được thêm **sau** khi cạnh gen–bệnh được công bố.

- Bộ dò tự động gắn cờ **453/1,016 cạnh bệnh→gen (45%)**. Ở tập năm ≥ 2019 là 201/275 (73%). Kiểm tra tay 15 cạnh lấy
  ngẫu nhiên: cả 15 đều là mã bệnh thật.
- **Thuốc→bệnh không bị ảnh hưởng:** 0/1,103 cặp có từ của bên này xuất hiện trong hồ sơ bên kia, vì hồ sơ thuốc chỉ
  chứa tên.
- Rò rỉ giúp **mọi** phương pháp dùng text như nhau. Trên các cạnh bị gắn cờ, nncopy 0.230 so với FL++ 0.227.

**Kết quả trên 563 cạnh bệnh→gen sạch (không bị gắn cờ):**

| Chiều | FL++ | Baseline đơn tốt nhất khác | S1 | S2 | S2 − S1 | FL++ − baseline tốt nhất |
|---|---|---|---|---|---|---|
| bệnh → ?gen | 0.078 | PPR 0.049 | 0.066 | **0.084** | **+0.018** [+0.011, +0.026] | **+0.029** [+0.010, +0.049] |
| gen → ?bệnh | 0.180 | PPR-rw 0.179 | 0.175 | **0.198** | **+0.023** [+0.012, +0.034] | +0.000 [−0.023, +0.025] |

→ Trên phần sạch, kết luận chính vẫn đứng: FL++ làm bộ lai tốt lên ở cả hai chiều. Ở chiều bệnh→?gen, FL++ đơn lẻ còn
thắng PPR rõ hơn. Ở chiều gen→?bệnh, S2 chỉ hơn PPR-rw +0.018 với CI [−0.001, +0.038], tức là ở biên. **Số chính cho
bệnh→gen trong bài báo nên lấy từ phần sạch.**

### 6.5. Ví dụ minh hoạ (cạnh thật mà KEGG thêm sau 2020, phần thuốc→bệnh không bị rò rỉ)

- **Gatifloxacin → viêm bờ mi (blepharitis).** Năm 2018, gatifloxacin (kháng sinh nhỏ mắt) chỉ có một chỉ định là viêm
  kết mạc do vi khuẩn. Trên đồ thị gần như không có lối nào nối nó với viêm bờ mi. PPR, DWPC và nncopy xếp bệnh này ở
  hạng 250–312; **FL++ xếp hạng 1–2** trong 1,873 bệnh; KLaR xếp hạng 8.
- **Viêm kết mạc do vi khuẩn → levofloxacin.** Năm 2018, levofloxacin chỉ được ghi cho các nhiễm trùng toàn thân. Viêm
  kết mạc được chữa bởi gatifloxacin, cùng họ fluoroquinolone. Các baseline không học xếp levofloxacin ở hạng 114–124;
  **FL++ xếp hạng 1–2** trong 4,670 thuốc.

---

## 7. Kết luận

1. Trên các cạnh KEGG thêm sau 2020, **FL++ thắng KLaR và Pop rõ ràng và ổn định** ở mọi tập, mọi chiều và mọi seed.
2. **FL++ đứng một mình ngang các baseline không học mạnh nhất** (PPR-rw, nncopy) ở phần lớn các ô. Nó thắng vững ở
   chiều bệnh→?gen (kể cả trên phần sạch), ở chiều bệnh→?thuốc và trên toàn bộ tập thuốc→bệnh.
3. **FL++ mang tín hiệu riêng.** Thêm FL++ vào bộ lai đồ thị + text làm kết quả tốt lên có ý nghĩa (C1, C3 đạt), còn
   thêm KLaR thì không. Kết quả này vẫn đứng trên phần bệnh→gen sạch.
4. FL++ thắng DWPC kiểu Rephetio trên Kegg50k, khác với Hetionet.

**Câu nên viết:** "FL++ captures signal that graph-propagation (PPR, DWPC), name-similarity (nncopy) and KLaR do not:
adding it to a graph + text ranker improves prospective rediscovery of drug–disease and disease–gene links curated into
KEGG after the snapshot, whereas adding KLaR does not."

**Câu không nên viết:** "FL++ outperforms all baselines on future KEGG edges", và "FL++ discovers new biology" (đây là tái
phát hiện; chỉ tập năm ≥ 2019 mới gần với "khoa học mới", và tập này còn yếu).

---

## 8. Giới hạn

- **Mức tăng tuyệt đối nhỏ:** +0.01 đến +0.03 MRR, dù ổn định qua seed và có ý nghĩa thống kê. C2 không đạt chặt.
- **Bệnh→?thuốc trên tập sạch không cải thiện được** bằng bộ lai (S2 = FL++).
- **Tập "khoa học mới" (năm ≥ 2019) vẫn yếu** về giá trị tuyệt đối (MRR 0.02 ở chiều đoán gen). Sau khi bỏ phần rò rỉ
  chỉ còn 74 cạnh, quá ít để kết luận.
- **Rò rỉ tên đồng nghĩa của gen** ảnh hưởng 45% cạnh bệnh→gen. Vì vậy số bệnh→gen chính phải lấy từ phần sạch.
- **Mô hình chỉ được train trên tập train Kegg50k** (57,080 cạnh): 6,000 cạnh valid/test cũng có từ 2018 nhưng không
  dùng để train, vì chúng được dùng để fit bộ lai. Mọi baseline cũng chỉ dùng đồ thị train, nên so sánh vẫn công bằng.
- **Checkpoint FL++ được chọn theo valid MRR**, nên đặc trưng FL++ trên valid hơi lạc quan. Điều này chỉ có thể làm bộ
  lai đặt trọng số FL++ quá cao, tức là làm *giảm* kết quả trên cạnh 2026, không làm tăng.
- **Tái lập:** checkpoint FL++ được train ngày 2026-11-28 lúc 02:12. Code train (`model.py`, `train.py`, `evaluate.py`)
  đã được sửa sau đó, nên train lại bằng code hiện tại cho mô hình khác. Phần suy luận vẫn tái lập chính xác (MRR test
  0.4884 / 0.4942 / 0.4899), nên mọi số trong file này tái tạo được từ checkpoint. Cần lưu trữ các checkpoint
  `best_pubmedbert_rich/seed*_full1vsall` cùng bài báo.
- Lỗi dữ liệu có sẵn trong Kegg50k: 1,398/12,004 cạnh DRUG_TARGET_GENE (11.6%) trỏ tới gen có ID bị cắt mất chữ số cuối
  (ví dụ `HSA:1133` → `HSA:113`). Lỗi này không nằm trong hai quan hệ được chấm, nhưng nằm trong đồ thị train của mọi
  mô hình.
- Chỉ dùng một encoder (PubMedBERT) và một đồ thị (KEGG).

---

## 9. Phụ lục: tái lập

Thư mục làm việc: `case-study/kegg50k/`. Python có DGL: `FuseLinker2026/.venv/bin/python`. Chạy từ
`/home/anhlq/Documents/2026-ltt`. Không đặt `CS_VARIANT`, hoặc đặt `CS_VARIANT=orig`, sẽ cho đúng bản 3A này.

| Thành phần | Đường dẫn |
|---|---|
| Tập cạnh mới | `data/new_edge_sets.json`, `data/ded_strict_clean.json`, `data/dg_strict_dated.json`, `data/truncated_edges.json` |
| Ghi chú dựng dữ liệu (định tuổi, đối chiếu snapshot) | `research_notes/Case study mới cho FuseLinker/kegg50k_temporal_validation.md` |
| Embedding FL++ / KLaR đã dump | `emb/kegg50k__flpp_s*_emb.pt`, `emb/kegg50k__klar_s*_z.pt` |
| A1 + A3 | `scripts/score_new_edges.py --set <tập> --typed <0/1/2>`; `scripts/summarize_A3.py` → `out/` |
| A4 | `scripts/a4_stack.py --mode dev` rồi `--mode final`; `scripts/a4_summary.py` → `out_A4/` |
| Rò rỉ synonym | `scripts/a4_synleak.py` → `out_A4/synleak.txt`, `out_A4/synleak_flags.npz` |
| Đăng ký trước + nhật ký | `PLAN_A4.md` |
| Báo cáo từng bước | `out/A1_ket_qua.md`, `out/A3_ket_qua.md`, `out_A4/A4_ket_qua.md` |
| Bản giải thích cho người ngoài ngành | `reports/Case study 3A — giải thích cho người ngoài ngành.md` |
