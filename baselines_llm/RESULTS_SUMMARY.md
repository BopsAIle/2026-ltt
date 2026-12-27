# Kết quả đối chuẩn 4 Baseline Text-only / LLM (Giao thức KLaR, $N_{\text{cand}}=100$)

## 1. Thiết lập thực nghiệm thống nhất
- **Tập dữ liệu & kích thước kiểm thử:** `KEGG50k` (full 3.000 test triples), `Hetionet` (3.000 mẫu cố định, seed 42), `SuppKG` (3.000 mẫu cố định, seed 42), `PrimeKG` (3.000 mẫu cố định từ tập 50.000 test, seed 42).
- **Giao thức ứng viên chung:** Mỗi truy vấn $(h, r, ?)$ gồm đúng **$N_{\text{cand}}=100$ ứng viên** (1 đáp án đúng + 99 mẫu âm lọc loại bỏ mọi bộ ba đúng trong `train ∪ valid ∪ test`), xáo trộn ngẫu nhiên cùng 1 tệp `.npz` cho **tất cả** mô hình.
- **Chế độ LLM:** Zero-shot tuyệt đối, không fine-tuning, không ví dụ in-context, tắt Chain-of-Thought (tắt `<think>` ở Qwen3-8B). Xếp hạng bằng hiệu log-xác suất không thiên lệch vị trí $\log P(\text{"Yes"}\mid h,r,t_k) - \log P(\text{"No"}\mid h,r,t_k)$ (hệ số tương quan vị trí–hạng $|r| \le 0.03$).
- **Phát hiện phương pháp luận (100-choice vs. Per-candidate Yes/No):** Khi nhồi cả 100 ứng viên vào 1 prompt trắc nghiệm dài ~2.000 token, `LLaMA2-7B` bị thiên lệch vị trí cực mạnh ($r=+0.750$) và sụp xuống mức ngẫu nhiên (`MRR=0.0478` trên KEGG50k), còn `Qwen3-8B` cũng chịu thiên lệch $r=+0.454$ (`MRR=0.3648` so với `0.53+` khi khử thiên lệch vị trí). Vì vậy bảng chính báo cáo chế độ Yes/No không thiên lệch vị trí (kèm dòng tham chiếu 100-choice MC cho Qwen3-8B).

## 2. Bảng tổng hợp MRR / Hits@1 / Hits@3 / Hits@10 trên cả 4 KG ($N_{\text{cand}}=100$)

| Mô hình | KEGG50k MRR | H@1 | H@3 | H@10 | Hetionet MRR | H@1 | H@3 | H@10 | SuppKG MRR | H@1 | H@3 | H@10 | PrimeKG MRR | H@1 | H@3 | H@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BioWordVec (cos h,t) | 0.1574 | 0.0607 | 0.1447 | 0.3577 | 0.1017 | 0.0487 | 0.0820 | 0.1827 | 0.1217 | 0.0547 | 0.1133 | 0.2337 | 0.2345 | 0.1587 | 0.2590 | 0.3620 |
| BioWordVec (cos h+r,t) | 0.1858 | 0.0803 | 0.1847 | 0.4037 | 0.0999 | 0.0437 | 0.0860 | 0.1787 | 0.1227 | 0.0510 | 0.1103 | 0.2523 | 0.1817 | 0.1183 | 0.1883 | 0.2900 |
| LLaMA2-7B (Yes/No logit) | 0.1610 | 0.0670 | 0.1473 | 0.3303 | 0.0818 | 0.0227 | 0.0603 | 0.1663 | 0.0937 | 0.0327 | 0.0713 | 0.1837 | 0.0628 | 0.0120 | 0.0397 | 0.1077 |
| DeepSeek-7B (Yes/No logit) | 0.2433 | 0.1280 | 0.2487 | 0.4530 | 0.0885 | 0.0267 | 0.0687 | 0.1740 | 0.1158 | 0.0457 | 0.0993 | 0.2300 | 0.1059 | 0.0410 | 0.0883 | 0.1940 |
| Qwen3-8B (100-choice MC) | 0.3648 | 0.2807 | 0.3910 | 0.5093 | 0.0996 | 0.0493 | 0.0833 | 0.1687 | 0.1510 | 0.0870 | 0.1467 | 0.2513 | 0.3925 | 0.2940 | 0.4350 | 0.5717 |
| Qwen3-8B (Yes/No logit) | 0.5262 | 0.4157 | 0.5650 | 0.7233 | 0.1356 | 0.0690 | 0.1227 | 0.2350 | 0.2738 | 0.1620 | 0.2937 | 0.4910 | 0.5364 | 0.3823 | 0.6143 | 0.8183 |
| **FuseLinker-MoE (PubMedBERT, s42)** | 0.9083 | 0.8600 | 0.9503 | 0.9830 | 0.6043 | 0.4743 | 0.6873 | 0.8557 | 0.7500 | 0.6380 | 0.8357 | 0.9447 | 0.9475 | 0.9173 | 0.9740 | 0.9943 |
| **PrismLink-Lite (PubMedBERT, s42)** | 0.9204 | 0.8780 | 0.9567 | 0.9850 | 0.6013 | 0.4760 | 0.6763 | 0.8487 | 0.7488 | 0.6373 | 0.8353 | 0.9410 | 0.9510 | 0.9260 | 0.9723 | 0.9947 |

## 3. Hạng trung bình (MR) và hệ số tương quan vị trí (`pos_rank_corr`)

| Mô hình | KEGG50k MR | Hetionet MR | SuppKG MR | PrimeKG MR | Max $|r_{\text{pos}}|$ |
|---|---:|---:|---:|---:|---:|
| BioWordVec (cos h,t) | 23.55 | 41.22 | 38.39 | 43.95 | — |
| BioWordVec (cos h+r,t) | 20.65 | 40.94 | 35.24 | 46.14 | — |
| LLaMA2-7B (Yes/No logit) | 26.38 | 41.14 | 39.08 | 39.29 | 0.0236 |
| DeepSeek-7B (Yes/No logit) | 21.61 | 39.89 | 37.45 | 35.89 | 0.0267 |
| Qwen3-8B (100-choice MC) | 25.82 | 46.48 | 40.61 | 22.38 | — |
| Qwen3-8B (Yes/No logit) | 9.79 | 36.99 | 22.12 | 6.88 | 0.0187 |
| FuseLinker-MoE (PubMedBERT, s42) | 1.81 | 6.62 | 3.03 | 1.24 | — |
| PrismLink-Lite (PubMedBERT, s42) | 1.71 | 6.81 | 3.12 | 1.24 | — |
