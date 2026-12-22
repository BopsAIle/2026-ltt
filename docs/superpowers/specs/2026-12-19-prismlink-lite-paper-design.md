# Thiết kế: Bộ thí nghiệm + paper cho PrismLink-Lite

Ngày: 2026-12-19 · Trạng thái: chờ duyệt

## 1. Ý định và lý do

`prismlink_lite/` là bản cắt gọn của PrismLink (`fuselinker_v2`): bỏ Stage-1B, `L_align`,
APPNP, kNN-homolog, slot head, projector đầy đủ, và 6/11 kênh cấu trúc. Benchmark đầy đủ
(2026-12-18, 3 hạt giống × 3 bộ mã hóa) cho thấy nó **không hề kém đi** mà còn tốt hơn:

| MRR `c4` (PubMedBERT) | KEGG50k | Hetionet | SuppKG | PrimeKG |
|---|---:|---:|---:|---:|
| Best KGE/GNN | 0,5804 (RGCN) | 0,1023 (RotatE) | 0,0938 (RotatE) | 0,2784 (RGCN) |
| FuseLinker-MoE | 0,6009 | 0,1207 | 0,1055 | ~0,2928–0,3037 |
| PrismLink | 0,5930 | 0,1201 | 0,0972 | 0,3529 |
| **PrismLink-Lite** | **0,6169** | **0,1254** | **0,1099** | 0,3443 |

Lite vượt FL-MoE ở cả 4 KG và vượt PrismLink ở 3/4. Nhưng **chưa có paper nào cho Lite**, và
bộ thí nghiệm hiện tại mỏng hơn hẳn paper FL-MoE: thiếu ablation trên toàn bộ test, thiếu
AUC/AURC, thiếu phân tích nội bộ. Việc cần làm là chạy bù bộ thí nghiệm đó rồi viết paper.

**Lý do:** đây là mô hình tốt nhất trong ba mô hình của dự án, và là mô hình gọn nhất — nhưng
hiện chỉ tồn tại dưới dạng một bảng số trong `summary_lite.md`.

## 2. Mục tiêu

1. **Chạy đủ bộ thí nghiệm theo khuôn paper FL-MoE**, kết quả lưu ra tệp tái lập được trên đĩa.
2. **Thư mục paper riêng** `paper/prismlink_lite_vi/`, tiếng Việt, 2 cột, dựng được PDF bằng
   `xelatex`, cấu trúc bám theo `paper/fuselinker_moe_vi/`.
3. Paper định vị Lite là **mô hình thứ ba, vượt cả PrismLink lẫn FuseLinker-MoE**, với luận
   điểm "gọn nhất mà vẫn đứng đầu".

## 3. Không làm (non-goals)

- Không sửa `prismlink_lite/model.py` hay `train.py` để cải thiện điểm. Kiến trúc đã chốt;
  mọi thay đổi code chỉ để **thêm cờ ablation** hoặc **xuất thêm số liệu**.
- Không chạy lại 10 baseline KGE/GNN, KLaR, Pop — số liệu và file hạng đã có.
- Không động vào `.tex` của `paper/fuselinker_plus_vi` và `paper/fuselinker_moe_vi`.
- Không làm case study mới. Dùng #9 và #10 đã có trong `case-study/lite_cs/`.
- Không chạy ablation trên PrimeKG (mỗi run tốn nhất, và FL-MoE cũng chỉ ablation 2 KG).

## 4. Phản mục tiêu (coi là thất bại dù chạy xong)

- **Số trong paper không khớp tệp kết quả trên đĩa.** Mọi con số phải truy được về một tệp
  trong `prismlink_lite/results/` hoặc `case-study/lite_cs/out/`.
- **Ablation lệch giao thức.** Δ phải tính đối chiếu cấu hình đầy đủ **cùng hạt giống 42, cùng
  bộ mã hóa, cùng lát `c4`** — nếu so Δ với trung bình 3 hạt giống thì dấu có thể sai.
- **Giấu điểm yếu.** Paper bắt buộc nêu rõ: SuppKG `c2` của Lite (0,0450) thấp hơn Pop (0,0461)
  và thấp hơn PrismLink (0,0595); PrimeKG thua PrismLink 0,0086; CS#10 trượt tiêu chí C2 đã
  tiền đăng ký; Lite thua `nncopy` trên mọi quan hệ PrimeKG đã thử.

## 5. Ràng buộc

- 1 GPU 24 GB dùng chung → giữ `--vram_frac`, chạy tuần tự theo làn như `run_lite.sh`.
- Môi trường Python: `FuseLinker2026/.venv/bin/python`, `PYTHONPATH=/home/anhlq/Documents/2026-ltt`.
- Mỗi run: KEGG ~173 s, Het ~410 s, SuppKG ~347 s, PrimeKG ~220 s.
- **Đã kiểm tra:** splits + embedding của cả 4 bộ dữ liệu còn đủ trên máy (935 M / 1,2 G /
  2,4 G / 6,3 G), nên không cần tải lại từ Drive.
- **File hạng chỉ chứa `ranks`, không chứa điểm số** → ROC/PR-AUC/AURC bắt buộc phải nạp
  checkpoint và chấm lại, không suy ra được từ file hạng.
- Checkpoint `_cs` đã có: KEGG (s42/43/44), Het (s42/43/44), PrimeKG (s42). **Thiếu SuppKG.**
- Lite **không có router và không có "chuyên gia"** → khối "phân tích nội bộ MoE" của FL-MoE
  không bê nguyên được.

## 6. Các phương án đã cân nhắc

| Phương án | Nội dung | Đánh đổi |
|---|---|---|
| **(A) — đã chọn** | Mở rộng `run_lite.sh` thêm pha ablation; viết `prismlink_lite/eval_auc_aurc.py` phỏng theo `fuselinker_moe/eval_auc_aurc.py` | Tái dùng bộ nạp dữ liệu + bộ lọc + `FilterIndex` đã kiểm chứng ⇒ số mới cùng giao thức với bảng chính. Phải viết lại phần tách nhánh cho Lite |
| (B) | Trỏ thẳng script của FL-MoE vào checkpoint Lite | Rẻ nhất, nhưng script hard-code `FuseLinkerMoE` + `CompactPathEngine` (3 chuyên gia, router). Lite không có ⇒ phải mổ nhiều chỗ bên trong, **rủi ro ra số sai mà không báo lỗi** |
| (C) | Harness mới hoàn toàn trong thư mục paper | Sạch, nhưng viết lại từ đầu phần nạp/lọc/đánh giá ⇒ rủi ro lệch giao thức so với bảng chính đã công bố |

Chọn **(A)**: rủi ro lệch số thấp nhất, và người dùng đã giao phần "làm thế nào".

## 7. Quyết định của chủ dự án

| Hạng mục | Quyết định |
|---|---|
| Định vị | Mô hình thứ 3, bảng chính có đủ 10 KGE/GNN + KLaR + Pop + PrismLink + FuseLinker-MoE |
| Tên | **PrismLink-Lite**, thư mục `paper/prismlink_lite_vi/` |
| Phạm vi chạy | Đầy đủ theo khuôn FL-MoE (~35 run, ~3–4 giờ) |

## 8. Bộ thí nghiệm

### Khối A — Ablation trên toàn bộ test (PubMedBERT, hạt giống 42)

Trên **KEGG50k và Hetionet**. Δ đối chiếu cấu hình đầy đủ cùng hạt giống 42.

| # | Biến thể | Cờ | Tương ứng trong FL-MoE |
|---|---|---|---|
| 1 | bỏ toàn bộ 5 kênh cấu trúc | `--use_struct_pairwise 0` | bỏ Path-4Ch |
| 2 | bỏ hiệu chỉnh OOF kênh | `--stage3_steps 0` | bỏ hiệu chỉnh B2a |
| 3 | bỏ nhánh RotatE | `--use_rotate 0` | bỏ chuyên gia RotatE |
| 4 | bỏ R-GCN | `--rgcn_layers 0` | bỏ R-GCN (L=0) |
| 5 | bỏ bảng OOF góc nhìn B | `--use_oof_stage1 0` | bỏ bảng OOF góc B |
| 6 | bỏ embedding định danh | `--use_e_id 0` | bỏ Sem-ComplEx |
| 7 | bỏ Stage-1A InfoNCE | `--stage1a_steps 0` | (mới, riêng của Lite) |
| 8 | bỏ mất mát lạnh | `--lambda_cold_q 0 --lambda_cold_a 0` | bỏ `L_cold` |
| 9 | bỏ 2 kênh sao chép văn bản | `--channels 2,5,8` | bỏ bù bậc 0 `S_text` |
| 10 | trộn cố định 1,0 thay vì chọn trên valid | `--fixed_blend 1.0` *(cờ mới)* | router cố định 0,5/0,5 |
| 11 | bỏ cổng `P_type` | `--use_ptype 0` *(cờ mới)* | bỏ cổng `P_type` |

⇒ 11 × 2 KG = **22 run**.

Thêm **bỏ từng kênh một** (leave-one-channel-out), chỉ trên KEGG50k, để biện minh cho việc
giữ đúng 5 kênh: bỏ lần lượt kênh 2 / 5 / 8 / 9 / 10 ⇒ **5 run**.

> Hai cờ `--fixed_blend` và `--use_ptype` chưa tồn tại. Phải thêm vào `train.py` /
> `structural.py` dưới dạng **chỉ tắt tính năng**, mặc định giữ nguyên hành vi hiện tại. Bản
> gốc lưu thành `.bak_abl` theo đúng thói quen của dự án (xem `run_kge.py.bak_ckpt`).
> Sau khi thêm, **phải chạy lại 1 run KEGG s42 mặc định và đối chiếu MRR = 0,6169** để chứng
> minh không làm xê dịch kết quả cũ.

### Khối B — Bù checkpoint SuppKG

3 run (`suppkg_v1`, PubMedBERT, hạt 42/43/44) với `--save_ranks 1 --save_checkpoint 1`,
tag `_cs`. Dùng cho khối C1. ⇒ **3 run**.

### Khối C — Phân tích (không cần huấn luyện lại)

| # | Nội dung | Nguồn |
|---|---|---|
| C1 | `AUC_rank`, `ROC_prob`, `PR_1:1`, `PR_1:100`, `AURC@10`, `E-AURC`, `AURC_MRR`, `AURC_margin` cho Lite + 2 nhánh tách hậu nghiệm (chỉ-giải-mã, chỉ-cấu-trúc) + KGE mạnh nhất, trên KEGG/Het/SuppKG × 3 hạt giống | `prismlink_lite/eval_auc_aurc.py` (mới) nạp checkpoint `_cs`; `AUC_rank` của 10 KGE lấy từ `baselines_kge/out/ranks/` |
| C2 | Phân tầng theo quan hệ (Het 13, KEGG 10): MRR + `AUC_rank` mỗi quan hệ | file hạng + chỉ số quan hệ của test |
| C3 | Trọng số 5 kênh cấu trúc theo từng KG | checkpoint `_cs` |
| C4 | Quét hệ số trộn β trên valid **và** test (lưới 0,20…2,75) để chứng minh không quá khớp valid | checkpoint `_cs` |
| C5 | Số tham số khả huấn + thời gian chạy, đối chiếu PrismLink và FL-MoE | khởi tạo mô hình + log |
| C6 | Lát lạnh `c2` tách chiều (`c2q`/`c2a`), `c3` | log benchmark đã có |
| C7 | Phân tầng theo bậc nút đáp án (`≤2` / `3–10` / `>10`) | log benchmark đã có |

### Khối D — Lưu kết quả

- `prismlink_lite/results/ablation_lite.md` + `ablation_lite.json`
- `prismlink_lite/results/auc_aurc_lite.json`
- `prismlink_lite/results/analysis_lite.md` (C2–C7)
- `prismlink_lite/results/summary_lite.md` giữ nguyên, chỉ bổ sung.
- Log thô: `prismlink_lite/out/logs/`.

Tổng: **30 run huấn luyện** + phân tích. Ước tính ~3 giờ.

## 9. Cấu trúc paper

`paper/prismlink_lite_vi/` theo khuôn `fuselinker_moe_vi` (preamble, `keybox`, `notebox`,
pgfplots, `xelatex`, tiếng Việt):

```
main.tex                  % 2 cột, tóm tắt toàn trang (Mục tiêu/Phương pháp/Kết quả/Kết luận)
sections/01_intro.tex
sections/02_related.tex
sections/03_method.tex    % kiến trúc Lite + bảng "đã cắt gì khỏi PrismLink"
sections/04_experiments.tex
sections/04b_casestudies.tex   % CS#9 + CS#10 (nêu rõ C2 trượt)
sections/05_discussion.tex     % hạn chế: SuppKG c2, PrimeKG, nncopy
sections/06_references.tex
sections/07_appendix.tex
sections/fig_*.tex
```

Bảng/hình bắt buộc:

1. Bảng thống kê 4 bộ dữ liệu.
2. **Bảng chính:** `c4` MRR/H@1/H@10/MR, 4 KG × 3 bộ mã hóa, có PrismLink + FL-MoE + 10 KGE/GNN + KLaR + Pop.
3. Bảng "cắt gì khỏi PrismLink" (7 mô-đun) + số tham số.
4. Bảng lát lạnh `c2q`/`c2a`/`c3`.
5. **Bảng ablation** + hình thanh ngang Δ.
6. Bảng AUC/PR/AURC.
7. Hình: trọng số kênh, phân tầng quan hệ, quét β, hội tụ.
8. Case study #9/#10.

## 10. Các điểm tôi tự chốt (kiểm lại giúp khi đọc)

Đọc lại bản thiết kế ở vai người thực thi, có mấy chỗ còn hở. Tôi chốt như sau:

1. **"2 nhánh tách hậu nghiệm" ở C1 là gì:** `chỉ-giải-mã` = điểm ComplEx + RotatE với hệ số
   trộn kênh β = 0; `chỉ-cấu-trúc` = điểm 5 kênh cấu trúc đứng một mình. Cả hai tách từ **cùng
   một checkpoint huấn luyện chung**, không huấn luyện lại — giống chú thích `‡` của FL-MoE.
2. **Chọn KGE nào vào bảng AUC:** 3 mô hình đứng đầu theo `c4` MRR của từng bộ dữ liệu, đúng
   cách FL-MoE làm (KEGG: ComplEx/RotatE/TransE; Het: RGCN/ComplEx/RotatE; SuppKG: RGCN/ComplEx).
3. **`PR_1:100`:** 1 dương : 100 âm lấy mẫu, tái dùng nguyên hàm của
   `fuselinker_moe/eval_auc_aurc.py` để hai paper so được với nhau.
4. **Độ tin cậy cho AURC:** MSP (softmax lớn nhất) và margin (hiệu hai điểm cao nhất), y như
   FL-MoE, để cột `AURC@10(MSP)` và `AURC@10(Margin)` đối chiếu trực tiếp được.
5. **PrimeKG chỉ so với dòng 1 200 bước của FL-MoE**, có chú thích ngân sách. Dòng 600 bước
   không đưa vào bảng chính.
6. **Leave-one-channel-out đưa vào phụ lục**, không vào bảng ablation chính, để bảng chính đối
   xứng với bảng của FL-MoE.
7. **Tham chiếu:** tái dùng `06_references.tex` của FL-MoE làm nền, bổ sung trích dẫn cho
   PrismLink và các baseline mới nhắc tới.

## 11. Để người thực thi tự quyết

- Đặt tên cụ thể cho từng tag run và từng cột bảng.
- Hình vẽ bằng `pgfplots` hay ảnh xuất sẵn — miễn `xelatex` dựng được.
- Thứ tự mục 1–2 và cách dẫn tài liệu tham khảo (tái dùng `06_references.tex` của FL-MoE).
- Có gộp leave-one-channel-out vào bảng ablation chính hay tách phụ lục.

## 12. Rủi ro

| Rủi ro | Xử lý |
|---|---|
| Thêm cờ ablation làm xê dịch kết quả cũ | Chạy lại 1 run mặc định, đối chiếu MRR 0,6169 trước khi chạy cả khối A |
| `--rgcn_layers 0` hoặc `--use_e_id 0` gây lỗi | Chạy thử 1 run trước, sửa trước khi chạy hàng loạt |
| PrimeKG 3 hạt giống quá tốn | Giữ nguyên 1 hạt giống như benchmark, ghi rõ trong paper |
| So FL-MoE không công bằng trên PrimeKG (ngân sách khác) | Chỉ so với dòng 1 200 bước của FL-MoE, chú thích ngân sách |
