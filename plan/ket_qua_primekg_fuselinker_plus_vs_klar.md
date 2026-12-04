# Kết quả FuseLinker++ và KLaR trên PrimeKG

> Ngày chạy: 2026-11-27 · GPU: RTX 4090 · Seed: 42 (chạy 1 seed) · Mô hình đề xuất: **FuseLinker++** (`--config best` / `full_1vsall` Bilateral Cold-Start)

## 1. Dữ liệu

| Mục | Giá trị |
|---|---|
| Nguồn | Harvard Dataverse PrimeKG (`fuselinker_plus/raw/primekg/`) |
| Script xây dựng | `fuselinker_plus/embeddings/build_primekg.py` |
| Thư mục dataset | `FuseLinker2026/fuselinker/primekg/` |
| Số đỉnh / số quan hệ | 129,375 / 30 |
| Số cạnh sau khi khử chiều ngược | 4,050,064 (từ 8,100,498 dòng trong `kg.csv`) |
| Train / Valid / Test | 3,240,037 / 405,009 / 405,018 |
| Cách chia | 80/10/10 theo cặp đỉnh không thứ tự, seed 42 |
| Kiểm tra rò rỉ (exact / reverse / same_pair) | 0 / 0 / 0 cho cả valid và test |
| Cạnh test có đỉnh chưa xuất hiện trong train | 4,077 |

## 2. Thiết lập (giống nhau cho cả hai mô hình)

- Cùng file `train/valid/test` và cùng thứ tự đánh chỉ số thực thể.
- Embedding văn bản: các bảng `fp_*_rich_<encoder>_768` được sinh từ cùng pipeline `build_rich.py`.
  - FuseLinker++: `fp_name_rich` + `fp_graphtext_rich` (OOF fold0–2 ở Stage 1, full ở Stage 2).
  - KLaR: `text_emb_<encoder>.pt` = `fp_graphtext_rich_<encoder>_768_full.npy` (giống cách tạo `pro_data` của KLaR trên suppkg_v1 và hetionet_aligned).
- Ngân sách huấn luyện: 6 epoch × 100 bước × batch 2048 = 600 bước cho mỗi mô hình.
- Valid: chọn checkpoint trên tập con 25,000 cạnh valid (cùng seed 42).
- Test: tập con **50,000 / 405,018** cạnh test (cùng chỉ số, `RandomState(42)`), có cả truy vấn head và tail.
- Giao thức:
  - **Full filtered**: xếp hạng trên toàn bộ 129,375 thực thể, lọc mọi bộ ba đúng đã biết, hòa tính nửa hạng.
  - **Sampled filtered**: 100 ứng viên âm lấy ngẫu nhiên.
- Các lát cắt: `c1_train_seen` (n=49,504), `c2_one_seen` (n=485), `c3_both_unseen` (n=11), `c4_overall` (n=50,000).

## 3. Full filtered ranking (toàn bộ 129,375 thực thể)

### 3.1 `c4_overall`

| Encoder | Mô hình | MRR | H@1 | H@3 | H@10 | MR |
|---|---|:---:|:---:|:---:|:---:|:---:|
| PubMedBERT | **FuseLinker++** | **0.1958** | **0.1468** | **0.2048** | **0.2857** | **581.0** |
| | KLaR | 0.1273 | 0.0756 | 0.1360 | 0.2244 | 805.4 |
| BERT | **FuseLinker++** | **0.1880** | **0.1402** | **0.1967** | **0.2765** | **639.2** |
| | KLaR | 0.1286 | 0.0788 | 0.1369 | 0.2223 | 843.1 |
| Flan-T5 | **FuseLinker++** | **0.1855** | **0.1378** | **0.1944** | **0.2727** | **636.6** |
| | KLaR | 0.1178 | 0.0624 | 0.1289 | 0.2239 | 927.9 |

### 3.2 `c1_train_seen` (n = 49,504)

| Encoder | Mô hình | MRR | H@1 | H@3 | H@10 | MR |
|---|---|:---:|:---:|:---:|:---:|:---:|
| PubMedBERT | **FuseLinker++** | **0.1964** | **0.1476** | **0.2052** | **0.2857** | **574.6** |
| | KLaR | 0.1284 | 0.0763 | 0.1373 | 0.2265 | 737.2 |
| BERT | **FuseLinker++** | **0.1888** | **0.1411** | **0.1974** | **0.2770** | **631.2** |
| | KLaR | 0.1298 | 0.0795 | 0.1382 | 0.2243 | 770.1 |
| Flan-T5 | **FuseLinker++** | **0.1860** | **0.1384** | **0.1950** | **0.2730** | **625.5** |
| | KLaR | 0.1190 | 0.0630 | 0.1302 | 0.2261 | 796.8 |

### 3.3 `c2_one_seen` — một đỉnh chưa xuất hiện trong train (n = 485)

| Encoder | Mô hình | MRR | H@1 | H@3 | H@10 | MR |
|---|---|:---:|:---:|:---:|:---:|:---:|
| PubMedBERT | **FuseLinker++** | **0.1407** | **0.0711** | **0.1619** | **0.2753** | **1239.0** |
| | KLaR | 0.0105 | 0.0021 | 0.0093 | 0.0227 | 7545.9 |
| BERT | **FuseLinker++** | **0.1079** | **0.0526** | **0.1227** | **0.2258** | **1458.4** |
| | KLaR | 0.0073 | 0.0000 | 0.0041 | 0.0186 | 8160.2 |
| Flan-T5 | **FuseLinker++** | **0.1275** | **0.0732** | **0.1381** | **0.2443** | **1775.9** |
| | KLaR | 0.0035 | 0.0000 | 0.0021 | 0.0082 | 14208.7 |

### 3.4 `c3_both_unseen` — cả hai đỉnh chưa xuất hiện (n = 11)

| Encoder | Mô hình | MRR | H@1 | H@3 | H@10 | MR |
|---|---|:---:|:---:|:---:|:---:|:---:|
| PubMedBERT | **FuseLinker++** | **0.0889** | 0.0000 | **0.1364** | **0.3182** | **128.8** |
| | KLaR | 0.0002 | 0.0000 | 0.0000 | 0.0000 | 10543.0 |
| BERT | **FuseLinker++** | **0.0491** | 0.0000 | 0.0455 | **0.1364** | **371.9** |
| | KLaR | 0.0238 | 0.0000 | 0.0455 | 0.0455 | 6562.3 |
| Flan-T5 | **FuseLinker++** | **0.0677** | 0.0000 | **0.0909** | **0.1818** | **355.8** |
| | KLaR | 0.0045 | 0.0000 | 0.0000 | 0.0000 | 5091.9 |

> [!WARNING]
> `c3_both_unseen` chỉ có 11 cạnh (22 truy vấn), nên các con số ở lát cắt này dao động mạnh. Không nên dùng tỉ lệ ở đây làm kết luận chính.

## 4. Sampled filtered ranking (100 ứng viên âm)

| Encoder | Mô hình | c4 MRR | c4 H@1 | c4 H@10 | c4 MR | c1 MRR | c2 MRR | c2 H@10 | c3 MRR |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| PubMedBERT | **FuseLinker++** | **0.5442** | **0.4027** | **0.8179** | **6.9** | **0.5412** | **0.8468** | **0.9515** | **0.9545** |
| | KLaR | 0.5183 | 0.3690 | 0.8075 | 7.1 | 0.5177 | 0.5789 | 0.8680 | 0.3915 |
| BERT | **FuseLinker++** | **0.5323** | **0.3885** | **0.8130** | **7.0** | **0.5295** | **0.8135** | **0.9443** | **0.9129** |
| | KLaR | 0.5083 | 0.3584 | 0.8029 | 7.3 | 0.5077 | 0.5753 | 0.8443 | 0.5489 |
| Flan-T5 | **FuseLinker++** | **0.5331** | **0.3898** | **0.8141** | **7.0** | **0.5302** | **0.8244** | **0.9495** | **0.9470** |
| | KLaR | 0.5075 | 0.3575 | 0.8001 | 7.4 | 0.5083 | 0.4283 | 0.7773 | 0.7332 |

## 5. MRR tốt nhất trên valid (25k cạnh, full)

| Encoder | FuseLinker++ | KLaR |
|---|:---:|:---:|
| PubMedBERT | **0.1955** | 0.1252 |
| BERT | **0.1892** | 0.1273 |
| Flan-T5 | **0.1851** | 0.1165 |

## 6. Nhận xét

1. FuseLinker++ cao hơn KLaR ở `c4_overall` (full) với cả 3 encoder: MRR cao hơn khoảng 46–57% tương đối (0.1855–0.1958 so với 0.1178–0.1286), H@1 cao gần gấp đôi.
2. Khoảng cách lớn nhất nằm ở `c2_one_seen` (full): FuseLinker++ đạt MRR 0.108–0.141, còn KLaR chỉ đạt 0.004–0.011. Điều này khớp với thiết kế cổng nhận biết bậc và hàm mất mát cold-start của FuseLinker++. Tuy vậy lát cắt này chỉ có 485 cạnh.
3. Với giao thức sampled, khoảng cách ở `c4_overall` nhỏ hơn nhiều (khoảng +2.4 đến +2.6 điểm MRR), vì 100 ứng viên ngẫu nhiên dễ hơn nhiều so với xếp hạng trên 129k thực thể.
4. PubMedBERT là encoder tốt nhất cho FuseLinker++. Với KLaR, PubMedBERT và BERT gần như ngang nhau, Flan-T5 thấp nhất.

## 7. Giới hạn (cần lưu ý khi đưa vào báo cáo)

- **Chỉ 1 seed (42)**, chưa có độ lệch chuẩn. Các dataset khác đang dùng 3 seed (42, 43, 44).
- **Test trên tập con 50,000 / 405,018 cạnh** (cùng chỉ số cho cả hai mô hình) để giới hạn thời gian đánh giá. Valid cũng dùng tập con 25,000 cạnh.
- **Ngân sách huấn luyện ngắn** (600 bước, mới phủ khoảng 38% số cạnh train một lần). Cả hai mô hình có thể chưa hội tụ. Valid MRR vẫn còn tăng ở epoch 6 với cả hai.
- Để KLaR chạy được trong 24 GB VRAM trên 6.48 triệu cạnh có hướng, lớp `RelationAwareRGNNLayer` trong `klar/klar/model/klar_net.py` đã được viết lại: sắp xếp cạnh theo quan hệ, gom tin nhắn trước rồi mới nhân `W_r`, và dùng gradient checkpointing. Về toán học thì tương đương bản gốc (chỉ đổi thứ tự phép tính), nhưng chưa có test đối chiếu số học với bản cũ.
- FuseLinker++ cũng có thay đổi cho PrimeKG: `load_kg` nhanh hơn (`_FastKG`), loss 1-vs-All chia chunk, giới hạn bước mỗi epoch (`max_steps_per_epoch_1vsall`), đánh giá trên tập con valid/test, và đánh giá sampled vector hóa trên GPU khi số cạnh lớn. Đánh giá sampled ở chế độ vector hóa không lọc các ứng viên âm là bộ ba đúng đã biết (chỉ loại chính đáp án), nên khác nhẹ so với `myutils.perturb_and_get_filtered_rank`. Cả hai mô hình đều dùng cùng cách tính này.
- `fp_graphfeat_rich_*` trên PrimeKG đặt cột `clustering` = 0 (đồ thị quá lớn để tính). Hai mô hình hiện không dùng file này.

## 8. File kết quả gốc

| Mô hình | Vị trí |
|---|---|
| FuseLinker++ | `fuselinker_plus/results/results.csv`, `fuselinker_plus/runs/primekg/best_<encoder>_rich/seed42_iter1b600/` (`train.log`, `test_results.json`) |
| KLaR | `klar/output/primekg/results_primekg_<encoder>.json`, `klar/output/primekg/results_primekg_all.json` |

## 9. Lệnh chạy lại

```bash
# FuseLinker++
for enc in pubmedbert bert flant5; do
  bash fuselinker_plus/run_best.sh primekg "$enc" 42 0
done

# KLaR
FuseLinker2026/.venv/bin/python klar/scripts/run_primekg.py
```
