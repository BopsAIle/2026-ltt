# Thiết kế: Bản đồ án tốt nghiệp FuseLinker-MoE (tiếng Việt, LaTeX → PDF)

Ngày: 2026-12-19 · Trạng thái: chờ duyệt

## 1. Ý đồ và lý do

Chủ dự án đã có một bản đồ án hoàn chỉnh cho kiến trúc **PrismLink**
(`main_with_cs7.pdf`, 88 trang, trên Google Drive — chỉ còn bản PDF, không còn
mã nguồn ở máy này). Nay cần **một bản đồ án tương đương cho kiến trúc
FuseLinker-MoE (FL-MoE)**, dùng được để nộp/bảo vệ: cùng khung thể thức
(hai trang bìa, lời cam đoan, lời cảm ơn, tóm tắt Việt–Anh, mục lục, bốn danh
mục, mở đầu, các chương, tài liệu tham khảo, phụ lục), nhưng nội dung kể câu
chuyện riêng của FL-MoE.

Câu chuyện đó là: *bỏ bớt mà mạnh hơn*. FL++ v2/PrismLink đạt hiệu năng cao
bằng một kiến trúc chồng ghép (4 giai đoạn / 5 bước, 2 nhánh GNN, 4 đầu giải
mã, bộ máy cấu trúc 11 kênh) — dễ bị phản biện là "over-engineering".
FL-MoE rút còn 2 bước huấn luyện, một xương sống R-GCN, ba chuyên gia phân vai
rõ ràng và 4 kênh đường đi, cắt 48,7–75,1 % tham số khả huấn, mà vẫn vượt toàn
bộ đối chuẩn trên 12/12 tổ hợp (4 KG × 3 bộ mã hóa).

Toàn bộ số liệu đã có sẵn: bài báo hai cột `paper/fuselinker_moe_vi/` (đã biên
dịch, 2026-12-16) và `fuselinker_moe/BAO_CAO_FUSELINKER_MOE.md`. Công việc ở
đây là **chuyển thể và mở rộng thành thể thức đồ án**, không chạy lại thí
nghiệm, không sinh số mới.

## 2. Mục tiêu

- Một thư mục LaTeX độc lập, biên dịch được bằng `xelatex` sẵn có trên máy, ra
  `main.pdf` một cột khổ A4, ước lượng 80–95 trang.
- Đủ thể thức đồ án Việt Nam: 2 trang bìa (placeholder cho tên trường/khoa/tác
  giả/GVHD), Lời cam đoan, Lời cảm ơn, Tóm tắt, Abstract, Mục lục, Danh mục
  hình vẽ, Danh mục bảng biểu, Danh mục chữ viết tắt, Danh mục ký hiệu toán học.
- 8 chương theo phương án A (mục 5), 3 phụ lục.
- Mọi con số, bảng, hình **khớp tuyệt đối** với `paper/fuselinker_moe_vi/` và
  `fuselinker_moe/results/*.jsonl` (các lượt `_v4`).
- Giữ nguyên tinh thần báo cáo trung thực của bản mẫu: nêu rõ tiêu chí C2 chưa
  đạt chặt, ngân sách ngắn trên PrimeKG, c2a/c3 còn thấp trên Hetionet/SuppKG,
  phát hiện router cố định 0,5/0,5 ngang router học trên Hetionet.

## 3. Không làm (non-goals)

- Không huấn luyện lại, không đánh giá lại, không sinh checkpoint mới.
- Không sửa bất kỳ file nào trong `paper/fuselinker_moe_vi/`, `fuselinker_moe/`,
  `fuselinker_v2/`, `prismlink_lite/` — chỉ đọc.
- Không viết bản tiếng Anh.
- Không đưa PrismLink-Lite (`prismlink_lite/`, các lượt `_lite1/_lite2`) vào đồ
  án: đó là dòng nghiên cứu khác, chưa thuộc phạm vi FL-MoE.
- Không điền thông tin định danh thật (tên trường, tên tác giả, GVHD): để
  placeholder đúng như bản mẫu.

## 4. Điều kiện chống (anti-goals) — làm là hỏng

- **Bịa số.** Mọi giá trị phải truy được về bài báo FL-MoE, báo cáo MoE, hoặc
  file kết quả. Thiếu số thì viết "chưa đánh giá", không nội suy.
- **Nhận vơ kết quả của PrismLink/FL++ v2 thành của FL-MoE.** Hai mô hình có số
  khác nhau (ví dụ KEGG50k 0,5954 vs 0,6009; PrimeKG 0,3529 vs 0,2928). Nội dung
  Chương 1–2 dùng chung được (dữ liệu, giao thức), nội dung Chương 3–8 thì không.
- **Giấu điểm yếu.** Bản mẫu được đánh giá cao vì minh bạch; bỏ mục hạn chế là
  đi ngược mục đích.
- **Sao chép nguyên văn bản mẫu PrismLink.** Khung thể thức thì theo, câu chữ
  phải viết lại cho FL-MoE.

## 5. Các phương án đã cân nhắc

| | Mô tả | Đánh đổi |
|---|---|---|
| **A (đã chọn)** | 8 chương: tách riêng Ch.3 "Từ FL++ v2 đến FL-MoE" và Ch.6 "AUC/AURC + nội tại MoE" | Dài thêm ~5 trang; bù lại đóng góp đặc trưng của FL-MoE (tinh gọn) có chỗ đứng riêng, chương thực nghiệm không quá tải |
| B | 7 chương, trùng khít bản mẫu | Ngắn hơn ~8 trang, bám mẫu nhất; nhưng phần tinh gọn chìm thành một bảng, Ch.5 phình to |
| C | 10 chương, mỗi case study một chương | Mỗi case study đủ "đặt vấn đề → đăng ký trước → kết quả → giới hạn"; nhưng case study Hetionet không có tiêu chí đăng ký trước nên mỏng, bố cục lệch |

Chủ dự án chọn **A** (2026-12-19).

## 6. Quyết định về cách làm

**Công cụ.** `xelatex` (đã có), `\documentclass[12pt,a4paper,oneside]{report}`,
font `TeX Gyre Termes` + `TeX Gyre Heros` qua `fontspec` — giống preamble bài
báo FL-MoE nên các hình TikZ/pgfplots chạy lại được nguyên vẹn. Mục lục và các
danh mục sinh tự động (`\tableofcontents`, `\listoffigures`, `\listoftables`);
danh mục viết tắt và ký hiệu làm thủ công bằng `longtable` (như bản mẫu).

**Vị trí.** `paper/fuselinker_moe_thesis/` — thư mục mới, cạnh
`paper/fuselinker_moe_vi/`, không đụng vào nó.

```
paper/fuselinker_moe_thesis/
  main.tex              % chỉ gồm \input, dễ bật/tắt từng chương
  preamble.tex          % font, màu, tcolorbox, titlesec, hyperref, lệnh viết tắt
  frontmatter/          % 01_bia1 02_bia2 03_camdoan 04_camon 05_tomtat
                        % 06_abstract 07_viettat 08_kyhieu
  chapters/             % 00_modau 01_tongquan 02_dulieu 03_tinhgon 04_phuongphap
                        % 05_thucnghiem 06_auc_moe 07_casestudy 08_ketluan
  appendix/             % A_sieuthamso B_vanban C_solieu
  bib/                  % thebibliography thủ công, chép từ bài báo + bổ sung
  figures/              % các file fig_*.tex chép từ bài báo (bản sao, không symlink)
```

Chép các hình thành bản sao thay vì `\input` xuyên thư mục: bài báo và đồ án sẽ
trôi khác nhau (đồ án cần hình to hơn, một cột), và một symlink hỏng sẽ làm vỡ
cả hai.

**Kích thước hình.** Bài báo dùng `figure*` hai cột; đồ án một cột nên đổi hết
thành `figure` và chỉnh `\resizebox{\textwidth}`. `groupplot` 4-by-1 trong
`fig_main`/`fig_dynamics` đổi thành 2-by-2 cho vừa bề ngang.

**Nguồn số liệu, theo thứ tự ưu tiên.**
1. `paper/fuselinker_moe_vi/sections/*.tex` — nguồn chuẩn, đã rà.
2. `fuselinker_moe/BAO_CAO_FUSELINKER_MOE.md` — cho Chương 3 (bảng so sánh
   FL++ v2 ↔ FL-MoE, số tham số, log router/Path-4Ch, unit test).
3. `fuselinker_moe/results/results_*.jsonl` (lượt `_v4`), `case_studies/out_*`
   — khi cần số chi tiết hơn bài báo.
4. `main_with_cs7.pdf` (bản mẫu PrismLink) — **chỉ** cho Chương 1–2 (kiểm toán
   dữ liệu, đặc tả 4 bộ chuẩn, cơ chế OOF, Probe AUC) và cho thể thức.

Khi (1) và (2) lệch nhau thì theo (1), và ghi chú lý do vào CHANGELOG của thư
mục nếu khác biệt đáng kể.

**Bản đồ nội dung từng chương** (nguồn → đích):

| Chương | Nội dung chính | Lấy từ |
|---|---|---|
| Mở đầu | Tính cấp thiết, 4 câu hỏi nghiên cứu Q1–Q4 viết lại cho FL-MoE (Q3 đổi thành "kiến trúc MoE 3 chuyên gia tinh gọn có thay được kiến trúc chồng ghép không"), 6 hạng mục phạm vi, phương pháp, 5 đóng góp, bố cục | ref ch. Mở đầu + `01_intro.tex` |
| 1 | KG y sinh, 3 đặc thù cấu trúc; xếp hạng toàn bộ có lọc, Pop, c1–c4 + c2q/c2a; thêm mục mới về AUC_rank/ROC/PR/AURC; lược khảo KGE·GNN·đường đi·PLM; MoE thưa; mổ xẻ FuseLinker và KLaR; bảng đối sánh đa chiều có cột FL-MoE | ref ch.1 + `01_intro.tex`, `02_related.tex`, `04_experiments.tex` (định nghĩa AUC/AURC) |
| 2 | Kiểm toán 4 khuyết tật FuseLinker gốc; 4 bộ chuẩn sạch; nhúng 2 góc nhìn 3-fold OOF + Probe AUC + 44 kiểm thử | ref ch.2 + `04_experiments.tex` (Bảng dữ liệu), `03_method.tex` (mục 2.2) |
| 3 | **Mới.** Chẩn đoán dư thừa của FL++ v2; 6 quyết định tinh gọn (bảng); bảng tham số FL++ v2 ↔ FL-MoE theo từng bộ; nguyên tắc "giữ 3 trụ cột, bỏ phần còn lại"; 3 unit test bảo chứng | `BAO_CAO_FUSELINKER_MOE.md` mục 1–3 |
| 4 | Định nghĩa bài toán; biểu diễn 2 góc nhìn OOF; encoder chung + cổng bậc + R-GCN cân bằng quan hệ; 3 chuyên gia; router bị chặn [0,30;0,70] + KL; Path-4Ch LOO + bù S_text; Mệnh đề bất biến + chứng minh; huấn luyện 2 bước; quy mô tham số | `03_method.tex` (gần như trọn vẹn, giãn ra một cột) |
| 5 | Thiết lập công bằng; bảng chính 4 KG × 3 bộ mã hóa; đối chuẩn 10 KGE/GNN; c2q/c2a; phân tầng theo bậc; ablation 10 cấu hình (khớp hạt giống 42) | `04_experiments.tex` mục 4.1–4.5 |
| 6 | AUC_rank, ROC/PR xác suất, AURC/E-AURC (3 KG × 3 hạt giống); giải phẫu router theo bậc/quan hệ; trọng số 4 kênh theo từng KG; MRR theo 13 quan hệ Hetionet; hội tụ, độ nhạy β, hiệu quả tham số | `04_experiments.tex` mục AUC/AURC + `fig_moe_internals`, `fig_dynamics` |
| 7 | CS1 KEGG hậu-2020 (8 ô, G/C1/C2/C3, AUROC ghép bậc, kiểm toán đồng nghĩa, ví dụ định tính); CS2 tái định vị Hetionet (10 truy vấn, top-10 Imatinib/Sorafenib/Alzheimer); CS3 path>2 (P1/P2 + đối chứng) | `04b_casestudies.tex` |
| 8 | Trả lời Q1–Q4; tổng kết đóng góp; 8 nhóm hạn chế; 5 hướng phát triển | `05_discussion.tex` + ref ch.7 |
| A | Siêu tham số 4 bộ + lệnh tái lập | `07_appendix.tex` |
| B | Khuôn mẫu văn bản hóa 2 góc nhìn, quy chuẩn làm sạch | ref phụ lục B + ch.2 |
| C | typed=0/1/2; sampled-100; ablation chi tiết; tham số d=512 vs preset | `07_appendix.tex` + `04_experiments.tex` |

**Tóm tắt và Abstract.** Viết mới, không bê nguyên phần tóm tắt bài báo: thể
thức đồ án cần Mục tiêu / Phương pháp / Kết quả / Kết luận và kết bằng *Từ
khóa*. Abstract là bản dịch sát của Tóm tắt.

**Thứ tự thi công.** Dựng khung (preamble + main + bìa) và biên dịch thử trước,
rồi mới viết nội dung từng chương, biên dịch lại sau mỗi chương để lỗi LaTeX
không dồn lại. Chương 4, 5, 7 nặng nhất vì nhiều bảng.

**Nghiệm thu.** (a) `xelatex` chạy 3 lượt, 0 lỗi, không còn tham chiếu `??`;
(b) đối chiếu từng con số trong bảng chính, bảng KGE, bảng ablation, bảng case
study với file `.tex` nguồn; (c) mục lục, danh mục hình/bảng sinh đúng; (d) đọc
soát một lượt toàn bộ PDF.

## 7. Phần để người thi công tự quyết

- Cách đánh số hình/bảng trong chương (`1.1`, `1.2`…) và vị trí float cụ thể.
- Chia nhỏ các bảng rộng của bài báo (bảng 10 KGE/GNN 17 cột) thành 2 bảng hoặc
  xoay ngang (`landscape`) cho vừa một cột — chọn khi thấy kết quả thật.
- Câu chữ, độ dài từng đoạn, mức chi tiết của các ví dụ định tính.
- Có thêm hình minh họa 4 lát cắt c1–c4 cho Chương 1 hay không (bản mẫu có,
  bài báo FL-MoE không có) — nếu vẽ thì bằng TikZ, không dùng ảnh ngoài.

## 8. Rủi ro đã biết

- **Hình hai cột xuống một cột có thể vỡ bố cục.** Xử lý bằng `resizebox` và
  đổi `groupplot` sang lưới 2 hàng; biên dịch kiểm tra ngay sau khi chép hình.
- **Bản mẫu chỉ còn PDF**, nên thể thức phải dựng lại từ đầu; bản mới sẽ giống
  về cấu trúc, không giống tuyệt đối về trình bày.
- **Thời lượng.** 8 chương + 3 phụ lục là khối lượng lớn; nếu cần cắt, cắt theo
  thứ tự: Phụ lục C → Chương 6 (gộp vào 5) → ví dụ định tính của Chương 7.
