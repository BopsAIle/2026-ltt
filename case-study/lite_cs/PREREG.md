# Tiền đăng ký — Case study #9 và #10 cho PrismLink-Lite

Viết ngày **2026-12-19**, **trước khi** chạy bất kỳ phép đo nào trên tập **test** của Kegg50k
và trên tập `dg_dated`. Mọi con số trong mục "Giai đoạn dò" bên dưới đã có *trước* khi viết file này;
mọi con số của "Giai đoạn xác nhận" chưa tồn tại tại thời điểm viết.

Mô hình: **PrismLink-Lite** (`prismlink_lite/`), cờ chạy y hệt benchmark
(`--stage1b_epochs 0 --lambda_align 0 --use_appnp 0 --use_knn_hom 0 --use_slot 0 --simple_proj 1
--channels 2,5,8,9,10`), encoder PubMedBERT, 3 seed 42/43/44, checkpoint
`prismlink_lite/runs/kegg50k/pubmedbert_s{42,43,44}_cs/best.pt`
(seed 42 tái lập đúng MRR 0.6169 của benchmark).

---

## 0. Bối cảnh và lý do chọn hai case study này

Tám case study trước (#1–#8) cho thấy chỗ chết người là các **baseline không học gì cả**:
Adamic–Adar, path-count, PPR, popularity, và đặc biệt `nncopy` (sao chép cạnh của 10 nút
giống nhất về văn bản). Vì vậy cả hai case study ở đây đều đo Lite trên **cùng một giao thức**
với bảy baseline đó, cộng thêm PrismLink (FL++ v2) và KLaR làm mốc mô hình học.

Hai case study trả lời **hai câu hỏi thực tiễn khác nhau**, không phải hai biến thể của một câu hỏi:

* **#9 — Tiết kiệm thí nghiệm.** Phòng thí nghiệm chỉ đủ kinh phí thử *k* ứng viên.
  Dùng Lite xếp hạng thì tìm được bao nhiêu liên kết thật trong *k* lần thử đó?
* **#10 — Dự báo được tương lai.** Những liên kết mà KEGG **thật sự bổ sung sau** thời điểm
  chụp bộ dữ liệu — Lite có xếp chúng lên cao từ trước khi chúng được công bố không?

## 1. Giai đoạn dò (đã làm xong, số liệu trên tập **valid**)

Đã dò 4 nhóm quan hệ × 15 lát cắt trên PrimeKG và 3 nhóm × 15 lát cắt trên Kegg50k
(`case-study/lite_cs/scripts/explore.py`, log trong `out/`). Kết quả tóm tắt:

| Bộ / quan hệ (valid) | Lite | Baseline tốt nhất | Kết luận |
|---|---:|---|---|
| PrimeKG `contraindication` | 0.204 | nncopy 0.270 | **thua** |
| PrimeKG `indication`+`off-label` | 0.324 | nncopy 0.364 | **thua** |
| PrimeKG `drug_protein` | 0.248 | nncopy 0.279 | **thua** |
| PrimeKG `drug_effect` | 0.174 | pop 0.165 / nncopy 0.165 | thắng mỏng (+0.008) |
| Kegg50k `DRUG_TARGET_GENE` | **0.806** | ppr 0.779 | **thắng (+0.027)** |
| Kegg50k `DISEASE_GENE` | **0.357** | ppr 0.313 | **thắng (+0.045)** |
| Kegg50k `DISEASE_PATHWAY` | 0.536 | ppr 0.587 | thua |

Đã xem thêm (dò, không dùng làm bằng chứng kết luận): các tập cạnh KEGG-2026
`dg_strict`, `ded_clean`, `dtg_strict`. **Chưa** xem `dg_dated` và **chưa** xem tập test.

→ Chọn hai quan hệ Kegg50k thắng ở bước dò: `DRUG_TARGET_GENE` (case study #9)
và `DISEASE_GENE` (case study #10).

## 2. Case study #9 — Sàng lọc đích tác dụng của thuốc (drug → gene)

**Câu hỏi thực tiễn.** Trước khi làm thí nghiệm xác nhận một thuốc có tác động lên gen nào,
cần một danh sách ngắn các gen đáng thử. Mỗi lần thử tốn tiền và thời gian; câu hỏi là với
ngân sách *k* phép thử, mô hình giúp trúng bao nhiêu.

**Dữ liệu xác nhận.** Toàn bộ 650 cạnh `DRUG_TARGET_GENE` trong tập **test** Kegg50k
(1300 truy vấn hai chiều). Tập này chưa bị đụng tới.

**Giao thức.** Xếp hạng lọc (filter = train+valid+test), nửa điểm khi hòa, ứng viên giới hạn
ở các nút điền đúng vị trí `(r, chiều)` trong train (`typed=2`) — cùng ràng buộc cho mọi phương pháp.
Lite lấy trung bình nghịch đảo hạng (RR) trên 3 seed.

**Chỉ số chính.**
1. MRR của Lite trừ MRR của **baseline tốt nhất**, khoảng tin cậy 95% bootstrap theo **thực thể truy vấn**.
2. Hit-rate@k và **độ làm giàu** so với chọn ngẫu nhiên trong cùng tập ứng viên:
   `enrichment@k = Hit@k / (k / |pool|)`, với `pool` = số gen điền vị trí đuôi của quan hệ này trong train.
3. Số phép thử cần làm để trúng 50% / 80% số đích thật, Lite so với baseline tốt nhất.

**Tiêu chí ĐẠT (quyết trước).**
* **C1 (chính):** ở chiều thuốc → gen, `MRR(Lite) − MRR(baseline tốt nhất)` có cận dưới CI95 **> 0**.
* **C2 (phụ):** `enrichment@10` của Lite cao hơn của baseline tốt nhất, và Lite cần **ít phép thử hơn**
  baseline tốt nhất để đạt 50% số đích.
* Nếu C1 trượt thì case study #9 **thất bại** và sẽ được báo cáo đúng như vậy.

**Bằng chứng phụ (không tính vào tiêu chí ĐẠT, vì đã xem ở bước dò).**
75 cạnh `DRUG_TARGET_GENE` mà KEGG bổ sung sau khi chụp bộ dữ liệu (`dtg_strict`).
Sẽ báo cáo kèm cảnh báo cỡ mẫu nhỏ và việc `nncopy` ngang ngửa ở một chiều.

## 3. Case study #10 — Gán bệnh cho gen mới được mô tả (gene → disease)

**Câu hỏi thực tiễn.** Khi một gen vừa được đặc tả, câu hỏi của di truyền lâm sàng là nó liên
quan tới bệnh nào — để đưa vào bảng gen xét nghiệm (gene panel) hoặc để diễn giải biến thể.
Đây là bài toán có đáp án *thay đổi theo thời gian*: y văn liên tục bổ sung liên kết gen–bệnh mới.

**Dữ liệu xác nhận.** Hai nguồn, cả hai đều chưa đụng tới:
* **P1 (tập test):** toàn bộ 220 cạnh `DISEASE_GENE` trong tập test Kegg50k (440 truy vấn).
* **P2 (tương lai thật):** `dg_dated` — các cạnh `DISEASE_GENE` KEGG bổ sung sau khi chụp bộ
  dữ liệu, **có năm trích dẫn đầu tiên**, lọc còn `year ≥ 2019`, và **bỏ các cạnh bị gắn cờ
  rò rỉ synonym** (`a4_synleak.py`: tên đồng nghĩa của gen chứa mã bệnh, thường được đặt *sau*
  khi liên kết được công bố → rò rỉ văn bản theo thời gian).

**Giao thức.** Như #9. Thêm PrismLink (FL++ v2) và KLaR làm mốc mô hình học.

**Chỉ số chính.** MRR, H@1, H@10 ở chiều **gen → bệnh**, và hiệu số Lite − từng đối thủ
với CI95 bootstrap theo thực thể truy vấn.

**Tiêu chí ĐẠT (quyết trước).**
* **C1 (chính):** trên P1 (tập test), ở chiều gen → bệnh, cận dưới CI95 của
  `MRR(Lite) − MRR(baseline không học tốt nhất)` **> 0**.
* **C2 (phụ):** trên P2 (`dg_dated`, year ≥ 2019, đã lọc rò rỉ), Lite có MRR **cao nhất**
  trong toàn bộ 10 phương pháp ở chiều gen → bệnh. (Không đòi CI dương vì cỡ mẫu nhỏ;
  nếu CI dương thì nói rõ là mạnh hơn mức đã hứa.)
* Nếu C1 trượt thì case study #10 **thất bại**; nếu C1 đạt mà C2 trượt thì báo cáo là
  "đạt trên dữ liệu giữ lại, không xác nhận được trên dữ liệu tương lai".

## 4. Những điều sẽ công bố dù kết quả thế nào

1. Toàn bộ bảng dò ở mục 1, kể cả bốn quan hệ PrimeKG mà Lite **thua** `nncopy`.
2. Số lát cắt đã thử (≈105) và việc hai quan hệ được chọn **sau** khi nhìn tập valid.
3. Mọi ô mà baseline không học thắng Lite trong giai đoạn xác nhận.
4. Việc `dg_strict`, `ded_clean`, `dtg_strict` đã được xem trước khi viết file này, nên
   chúng là bằng chứng *thăm dò*, không phải bằng chứng xác nhận.
