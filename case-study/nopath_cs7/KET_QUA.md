# Case study #7 — FL++ trên các cạnh "không có đường ngắn" (2026-12-06)

Prereg: `PREREG.md` (viết TRƯỚC khi chạy). Script: `scripts/cs7_eval.py`; log: `out/cs7_eval.txt`.
Rank valid: `case-study/kegg50k/out/kegg_valid__typed2.npz` (thêm set `kegg_valid` vào `score_new_edges.py`).

## Giả thuyết
Khi đáp án KHÔNG có đường đi ≤ 2 bước tới node query trong đồ thị train, các heuristic đồ thị (PC, AA,
PPR, DWPC) gần như "mù"; FL++ (text + đồ thị, có học) xếp hạng đáp án tốt hơn mọi baseline.

## Kết quả (cả hai tiêu chí prereg ĐẠT)
| | n | FL++ | baseline mạnh nhất | Δ [CI95, bootstrap theo entity] | seed tệ nhất |
|---|---|---|---|---|---|
| **P1** Kegg50k valid, không đường ≤2, sạch lexical | 3,076 | **0.397** | PPR 0.362 | **+0.035 [+0.021, +0.049]** | +0.034 |
| **P2** KEGG-2026 cạnh mới (ded_clean + dg sạch synonym), không đường ≤2 | 2,954 | **0.093** | PPR-rw 0.085 | **+0.008 [+0.001, +0.016]** | +0.005 |
| Đối chứng: valid, CÓ đường ≤2 | 2,914 | 0.581 | PPR **0.671** | −0.090 | |
| Đối chứng: KEGG-2026, CÓ đường ≤2 | 378 | 0.322 | PPR **0.422** | −0.100 | |

DWPC (A4, giao thức typed=1, lấy DWPC tốt nhất ngay trên dữ liệu đánh giá — có lợi cho baseline), lát không đường:
ded_clean FL++ 0.099 vs 0.077; dg 0.071 vs 0.043.

## Cách kể
FL++ và PPR **bổ sung cho nhau**: có đường ngắn → PPR thắng rõ; không có đường ngắn (≈51% valid,
≈89% cạnh mới KEGG-2026) → FL++ thắng mọi baseline, kể cả nncopy, PPR, DWPC, KLaR. Đây là cơ chế có lý do
trước (đồ thị không có tín hiệu, text + biểu diễn học mới có), và được xác nhận trên 2 tập chưa từng dùng để chọn giả thuyết.

## Phải nói rõ khi viết
- Đây là lần thử thứ 7; giả thuyết sinh ra từ test Kegg50k (case B, +0.027) — số đó chỉ là khám phá.
- P2 qua sát ngưỡng (CI dưới +0.0007). Theo từng ô (quan hệ × chiều) trên KEGG-2026 không ô nào có CI > 0
  riêng lẻ; chỉ gộp mới đạt. P1 mạnh hơn nhiều.
- Trong P1, chiều head (side0) nncopy thắng FL++ (0.535 vs 0.469); thắng gộp đến từ chiều tail (+0.040).
- Checkpoint FL++/KLaR được chọn theo MRR trên toàn valid (không theo lát này).
- Chỉ Kegg50k; Hetionet/PrimeKG chưa kiểm (Hetionet: PPR yếu sẵn, nncopy là baseline mạnh nhất).
- Router "PPR khi có đường, FL++ khi không" KHÔNG dùng được ở mức query (cần biết đáp án) — không báo cáo.
