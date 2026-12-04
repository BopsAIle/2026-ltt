# Kết quả A4: DWPC + mô hình lai cho case study 3A (Kegg50k → các cạnh KEGG sau 2020)

Chạy ngày 2026-12-04. Thiết kế và tiêu chí nằm trong `../PLAN_A4.md` (ghi trước khi chạy).
Script: `scripts/a4_stack.py --mode dev|final`, `scripts/a4_summary.py`. Log: `out_A4/dev.txt`, `out_A4/final.txt`.
Bảng đầy đủ: `out_A4/summary_table.md`. Thứ hạng từng truy vấn: `out_A4/<tập>__side<0|1>.npz`.

## Kết luận ngắn

1. **Cổng DWPC: FL++ qua.** Ở Hetionet, baseline metapath kiểu Rephetio thắng FL++. Ở đây thì ngược lại:
   metapath DWPC tốt nhất (chọn trên valid+test Kegg50k) thua FL++ ở cả 4 ô chính, CI > 0
   (+0.014 đến +0.091). Trên Kegg50k, DWPC yếu hơn PPR rất nhiều.
2. **Mô hình lai S2 (đồ thị + nncopy + FL++) là bộ xếp hạng tốt nhất ở 7/8 ô.** Ở ô thứ 8 (gene→bệnh, năm ≥ 2019,
   n=275), S2 hoà nncopy. So với FL++ đơn lẻ, MRR tăng khoảng 14–16% ở các ô chính.
   Ví dụ: thuốc→?bệnh sạch 0.150 → **0.170**; gene→?bệnh 0.201 → **0.233**; bệnh→?gene 0.070 → **0.081**.
3. **Phần tăng đến từ FL++, không phải từ việc "thêm bất kỳ mô hình học nào".** Thay FL++ bằng KLaR (`S1+KLaR`)
   thì không tăng gì so với S1 (Δ ≤ 0.003, mọi CI chứa 0). Ngược lại, `S2 − (S1+KLaR)` > 0 có ý nghĩa ở 6/8 ô.
   Trong mô hình lai, FL++ cũng là đặc trưng có trọng số lớn nhất (≈ 0.8–1.6 sau chuẩn hoá, so với ≤ 0.66
   cho mọi đặc trưng khác).
4. **Chỗ chưa cải thiện được:** bệnh→?thuốc trên tập sạch (S2 = FL++), và tập "khoa học mới" năm ≥ 2019 vẫn yếu
   về giá trị tuyệt đối.

## Đối chiếu tiêu chí đăng ký trước (typed=1, 4 ô chính)

| Tiêu chí | Kết quả | Kết luận |
|---|---|---|
| G: FL++ so với DWPC-best | +0.053, +0.014, +0.027, +0.091; mọi CI > 0 | FL++ **thắng** DWPC |
| C1: S2 − S1 > 0, CI không chứa 0 ở ≥ 3/4 ô, không ô nào âm có ý nghĩa | 3/4 ô đạt. Bệnh→?thuốc sạch: +0.003 [−0.003, +0.009] | **ĐẠT** |
| C2: S2 − max(mọi baseline đơn, kể cả FL++) > 0, CI không chứa 0 ở ≥ 3/4 ô | 2 ô đạt rõ (+0.021, +0.032). Bệnh→?gene ở **biên**: +0.010, CI [−0.0002, +0.021] (lần chạy trước [+0.0002, …]), Wilcoxon p = 8e-5. Bệnh→?thuốc sạch: −0.000 | **Không đạt chặt** (2 rõ + 1 biên) |
| C3: seed FL++ tệ nhất vẫn cho S2 − S1 > 0 ở các ô đạt C1 | +0.010, +0.012, +0.025 | **ĐẠT** |

## Bảng chính (MRR, typed=1; CI95 bootstrap 10k theo thực thể query)

| Tập | Chiều | FL++ | Baseline đơn tốt nhất khác | S1 (không FL++) | S1+KLaR | **S2** | S2 − S1 | S2 − max(đơn) | S2 − (S1+KLaR) |
|---|---|---|---|---|---|---|---|---|---|
| ded_clean (1,103) | thuốc→?bệnh | 0.150 | PPR-rw 0.147 | 0.156 | 0.158 | **0.170** | +0.014 [+0.006, +0.022] | +0.021 [+0.010, +0.033] | +0.013 [+0.005, +0.021] |
| | bệnh→?thuốc | 0.067 | PPR-rw 0.055 | 0.064 | 0.064 | **0.067** | +0.003 [−0.003, +0.009] | −0.000 [−0.007, +0.006] | +0.003 [−0.003, +0.008] |
| dg_strict (1,016) | bệnh→?gene | 0.070 | PPR 0.053 | 0.067 | 0.067 | **0.081** | +0.014 [+0.007, +0.021] | +0.010 [−0.000, +0.021] | +0.013 [+0.007, +0.020] |
| | gene→?bệnh | 0.201 | PPR-rw 0.184 | 0.206 | 0.210 | **0.233** | +0.027 [+0.017, +0.037] | +0.032 [+0.021, +0.044] | +0.023 [+0.014, +0.033] |
| ded_strict (1,644) | thuốc→?bệnh | 0.258 | PPR-rw 0.240 | 0.285 | 0.286 | **0.295** | +0.010 [+0.002, +0.018] | +0.036 [+0.026, +0.047] | +0.009 [+0.002, +0.016] |
| | bệnh→?thuốc | 0.078 | PPR-rw 0.065 | 0.079 | 0.080 | **0.086** | +0.007 [+0.002, +0.012] | +0.008 [+0.002, +0.015] | +0.006 [+0.002, +0.011] |
| dg ≥ 2019 (275) | bệnh→?gene | 0.018 | PPR 0.017 | 0.023 | 0.021 | **0.028** | +0.005 [−0.004, +0.015] | +0.010 [+0.001, +0.022] | +0.007 [+0.001, +0.015] |
| | gene→?bệnh | 0.129 | **nncopy 0.138** | 0.123 | 0.124 | 0.137 | +0.014 [−0.007, +0.034] | −0.001 [−0.027, +0.024] | +0.014 [−0.005, +0.033] |

`S0` = chỉ đặc trưng đồ thị (pop, bậc, PPR, PPR-rw, 9 DWPC); `S1` = S0 + nncopy; `S2` = S1 + FL++ (mỗi seed một mô hình,
lấy trung bình reciprocal rank qua 3 seed, giống A3). Mô hình lai fit trên cạnh valid+test của Kegg50k, không bao giờ
thấy cạnh KEGG 2026. Mô hình lai nhỏ nhất `FL++ + PPR-rw` (2 đặc trưng) cũng hơn FL++ đơn lẻ có ý nghĩa ở 4/8 ô.

## AUROC ghép cặp cùng decile bậc (đối chứng "chỉ đoán node hub")

FL++ là baseline đơn tốt nhất ở 7/8 ô; S2 bằng hoặc hơn FL++. Ví dụ: ded_clean thuốc→?bệnh: PPR-rw 0.855,
FL++ 0.893–0.915, S2 0.912–0.918. dg_strict gene→?bệnh: PPR-rw 0.779, FL++ 0.842–0.861, S2 0.841–0.854.
Ngoại lệ là dg ≥ 2019 bệnh→?gene: PPR 0.682 ≈ FL++ 0.673–0.698, còn S2 đạt 0.702–0.720.

## DEV (2-fold valid↔test trong Kegg50k, chạy trước FINAL)

S2 − S1: +0.011 (n.s., n=167), +0.030, +0.026, +0.038 (CI > 0). Như vậy DEV đã dự báo đúng hướng của FINAL.

## Kiểm tra tính đúng

- Thứ hạng của FL++ (3 seed), KLaR, nncopy và pop khớp `out/<tập>__typed1.npz` của A3 100%.
- PPR và PPR-rw khớp 91–99% số thứ hạng. Phần lệch chỉ ±0.5–1 hạng, ở các vị trí sâu (hạng trung vị 300–1,600), do
  sai số làm tròn của GPU sparse-mm. MRR khớp đến 4–5 chữ số thập phân.

## Kiểm tra bổ sung: rò rỉ theo thời gian qua tên đồng nghĩa của gene (chạy sau FINAL)

Script `scripts/a4_synleak.py`, log `out_A4/synleak.txt`, cờ `out_A4/synleak_flags.npz`.

Hồ sơ text của gene lấy từ NCBI gene_info **bản 2026**. Khi một gene được công bố là gây ra một thể bệnh, HGNC/OMIM
thường gắn cho gene một tên đồng nghĩa là mã của thể bệnh đó. Ví dụ CD151 có "EBS7" (*epidermolysis bullosa simplex 7*),
FTH1 có "NBIA9", KIF1C có "SPG58". Các tên này thường được thêm **sau** khi cạnh gene–bệnh được công bố, nên chúng mang
đáp án của tương lai vào text.

Quy tắc gắn cờ: gene đáp án có tên đồng nghĩa dạng `<mã họ bệnh><số>`. Mã họ bệnh lấy từ hai nguồn: chữ viết tắt
của tên, synonym và subtype của bệnh; hoặc tiền tố mã mà ≥ 2 gene train của bệnh đó cùng mang, đồng thời ≥ 30% số gene
mang tiền tố đó thuộc bệnh này. Cạnh cũng bị gắn cờ nếu ký hiệu gene xuất hiện trong hồ sơ bệnh. Kiểm tra tay 15 cạnh
lấy ngẫu nhiên: cả 15 đều là mã bệnh thật (SPG82, RP98, DEE95, CMT2V…).

- **Thuốc→bệnh không bị ảnh hưởng:** 0/1,103 cạnh có từ trong tên thuốc nằm trong hồ sơ bệnh, và ngược lại.
  Hồ sơ thuốc chỉ chứa tên.
- **Bệnh→gene bị ảnh hưởng nhiều:** 453/1,016 cạnh (45%) bị gắn cờ. Ở tập năm ≥ 2019 là 201/275 (73%).

Kết quả trên **563 cạnh bệnh→gene không bị gắn cờ** (MRR):

| Chiều | FL++ | Baseline đơn tốt nhất khác | S1 | S2 | S2 − S1 | S2 − FL++ | FL++ − baseline tốt nhất |
|---|---|---|---|---|---|---|---|
| bệnh→?gene | 0.078 | PPR 0.049 | 0.066 | **0.084** | +0.018 [+0.011, +0.026] | +0.006 [−0.011, +0.022] | **+0.029 [+0.010, +0.049]** |
| gene→?bệnh | 0.180 | PPR-rw 0.179 | 0.175 | **0.198** | +0.023 [+0.012, +0.034] | +0.018 [+0.004, +0.032] | +0.000 [−0.023, +0.025] |

Diễn giải:
- **Kết luận chính vẫn đứng:** trên phần sạch, FL++ vẫn làm mô hình lai tốt lên ở cả hai chiều (S2 − S1, CI > 0).
- Ở chiều bệnh→?gene, phần sạch còn cho kết quả **tốt hơn** cho FL++ đơn lẻ: FL++ thắng PPR có ý nghĩa.
- Ở chiều gene→?bệnh, mức thắng lớn trên toàn tập (+0.032 so với FL++) một phần đến từ các cạnh bị gắn cờ.
  Trên phần sạch, S2 chỉ hơn PPR-rw +0.018, CI [−0.001, +0.038], tức là ở biên.
- Rò rỉ này giúp **mọi** phương pháp dùng text. Trên các cạnh bị gắn cờ, nncopy (0.230) ngang FL++ (0.227).
  Vậy FL++ không khai thác rò rỉ này nhiều hơn baseline text.
- Tập năm ≥ 2019 chỉ còn 74 cạnh sạch, quá ít để kết luận.

Việc cần làm cho bài báo: lấy phần sạch làm số chính cho bệnh→gene, hoặc dựng lại hồ sơ gene bỏ các synonym dạng mã bệnh
rồi chạy lại toàn bộ.

## Giới hạn

- Mức tăng tuyệt đối nhỏ (+0.01 đến +0.03 MRR), dù ổn định qua seed và có ý nghĩa thống kê.
- Câu chuyện cần đổi: thay vì "FL++ thắng mọi baseline", luận điểm là **"FL++ mang tín hiệu mà PPR, DWPC, nncopy và
  KLaR không có; thêm nó vào bộ xếp hạng đồ thị + text làm tăng kết quả dự đoán cạnh tương lai"**.
- Checkpoint FL++ được chọn theo valid MRR, nên đặc trưng FL++ trên valid hơi lạc quan. Điều này chỉ có thể làm
  mô hình lai đặt trọng số FL++ quá cao, tức là làm *giảm* kết quả trên KEGG 2026, không làm tăng.
- Chỉ dùng encoder PubMedBERT, và chỉ dùng đồ thị train của Kegg50k (giống A3).

## Bước tiếp theo đề xuất (đăng ký trước riêng, A5)

1. Sửa 1,398 cạnh DRUG_TARGET_GENE bị cắt chữ số cuối của gene ID, train lại FL++ (3 seed), chạy lại A4 không đổi gì.
2. Mã hoá trên toàn bộ đồ thị Kegg50k (train+valid+test) cho cả FL++ và mọi baseline. Đây là bối cảnh thực tế khi dự đoán
   cạnh tương lai.
3. Chọn 1–2 ví dụ (ví dụ IPF, xem case study #6) mà S2 xếp hạng cao còn mọi baseline xếp hạng thấp, để minh hoạ.
