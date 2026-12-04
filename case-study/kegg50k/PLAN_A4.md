# A4: cải thiện case study 3A bằng DWPC + mô hình lai (đăng ký trước, 2026-12-04)

Viết TRƯỚC khi chạy bất cứ thứ gì trên các cạnh KEGG 2026. Mọi thay đổi sau khi xem kết quả trên
tập KEGG 2026 phải ghi vào "Nhật ký sửa đổi" ở cuối file.

## Câu hỏi

A3 cho thấy FL++ chỉ hoà PPR-rw (cấu trúc) và nncopy (text) ở typed=1. Hai câu hỏi:
1. **Cổng (gate):** baseline metapath kiểu Rephetio (DWPC) — loại đã thắng FL++ ở case study #4 — có
   thắng FL++ trên tập KEGG 2026 không?
2. **Cải thiện:** một bộ xếp hạng lai `S2 = đồ thị + text không học + FL++` có vượt rõ cả FL++ lẫn
   bộ lai không có FL++ (`S1`) không? Nếu có, FL++ mang tín hiệu mà PPR/DWPC/nncopy không có.

## Thiết kế (cố định trước)

- Quan hệ: DRUG_EFFICACY_DISEASE (ded) và DISEASE_GENE (dg), cả hai chiều. Xếp hạng typed=1, lọc giống
  hệt `score_new_edges.py` (Kegg50k total + mọi cạnh KEGG hiện biết của quan hệ đó, trừ đáp án).
- Đồ thị cho mọi đặc trưng: **chỉ train Kegg50k** (giống A3).
- Đặc trưng cho cặp (query q, ứng viên c):
  - đồ thị: log1p(độ phổ biến slot của c), log1p(bậc của c), PPR và PPR-rw (log, chuẩn hoá z theo query),
    9 metapath DWPC (damping 0.4, có kiểu quan hệ, train-only; danh sách trong `scripts/a4_stack.py`);
  - text không học: nncopy (log1p) + chỉ báo nncopy > 0;
  - FL++: điểm DistMult chuẩn hoá z theo query (mỗi seed một mô hình lai riêng).
- Bộ lai: hồi quy logit có điều kiện (softmax trên toàn bộ ứng viên cùng loại, đã lọc), L2 = 1e-2,
  LBFGS, một mô hình cho mỗi (quan hệ, chiều). Không tinh chỉnh siêu tham số.
  - `S0` = chỉ đồ thị; `S1` = S0 + nncopy; `S2` = S1 + FL++.
- Dữ liệu fit: **cạnh valid + test của Kegg50k** cùng quan hệ (ded 167, dg 439). Không bao giờ dùng
  cạnh KEGG 2026 để fit hay chọn gì.
- Kiểm tra DEV (trước khi đụng KEGG 2026): 2-fold valid↔test trong Kegg50k.
- Baseline đơn: FL++, PPR, PPR-rw, nncopy, pop, và **DWPC-best** = metapath đơn có MRR cao nhất trên
  valid+test Kegg50k của (quan hệ, chiều) đó (chọn trước, rồi mới chấm KEGG 2026).

## Tiêu chí chính (4 ô: ded_clean và dg_strict × 2 chiều, typed=1)

- **G (cổng):** báo cáo FL++ − DWPC-best. Nếu DWPC-best thắng FL++ có ý nghĩa ở ≥ 2/4 ô thì ghi rõ
  "FL++ đơn lẻ thua DWPC" (không dừng, vì câu hỏi 2 vẫn có nghĩa).
- **C1:** `S2 − S1 > 0` với CI95 (bootstrap theo thực thể query) không chứa 0 ở ≥ 3/4 ô, và không ô nào
  âm có ý nghĩa.
- **C2:** `S2 − max(mọi baseline đơn, kể cả FL++)` > 0 với CI không chứa 0 ở ≥ 3/4 ô.
- **C3:** seed FL++ tệ nhất vẫn cho `S2 − S1 > 0` ở các ô đạt C1.
- Phụ: ded_strict, dg_dated năm ≥ 2019, AUROC ghép cặp cùng decile bậc, H@10.

## Nhật ký sửa đổi

- 2026-12-04, sau FINAL lần 1: PPR/PPR-rw đơn lẻ được xếp hạng bằng điểm gốc thay cho log(x+1e-9) dạng float32, để
  khớp A3. Mô hình lai không đổi, và các số FINAL không đổi quá 0.0001.
- 2026-12-04, sau FINAL lần 1: thêm đối chứng phụ `S1+KLaR` (thay FL++ bằng KLaR trong mô hình lai). Mục đích là kiểm tra
  xem phần tăng có riêng của FL++ không. Đây là phân tích phụ, không đổi tiêu chí chính.
- 2026-12-04, sau FINAL: phát hiện rò rỉ theo thời gian qua tên đồng nghĩa của gene (NCBI 2026 chứa mã thể bệnh như
  EBS7, SPG82), ảnh hưởng 45% cạnh dg_strict. Đã thêm phân tích trên phần không bị gắn cờ (`scripts/a4_synleak.py`).
  Phân tích này không đổi tiêu chí, nhưng các số bệnh→gene trên toàn tập phải đọc kèm nó.
- Kết quả: `out_A4/A4_ket_qua.md`.
- 2026-12-04 (sau FINAL), theo quyết định của người dùng: làm lại case study với mô hình train trên **toàn bộ Kegg50k**
  (train+valid+test). Không còn cạnh chưa thấy để fit bộ lai, nên trọng số được fit trên valid+test bằng mô hình/đặc trưng
  chỉ train trên tập train (phiên bản `cur`: code FL++ hiện tại). Trọng số này rồi được áp lên mô hình/đặc trưng của đồ thị đầy đủ
  (`a4_stack.py --mode fitsave` → `--mode apply`). Tiêu chí không đổi. Kết quả: `out_all/KET_QUA_train_full.md`, `out_all_A4/`.
