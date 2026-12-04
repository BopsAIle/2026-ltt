# Kết quả bước A1: case study A (Kegg50k so với KEGG 2026)

Chạy ngày 2026-12-02 bằng `scripts/score_new_edges.py` trên CPU, khoảng 1 phút mỗi tập. Log đầy đủ nằm trong `out/<tập>__typed<0|1>.txt`; rank theo từng cạnh nằm trong `out/<tập>__typed<0|1>.npz`.

**Thiết lập:**
- FL++ dùng PubMedBERT `best_pubmedbert_rich`, KLaR dùng PubMedBERT; cả hai lấy trung bình 3 seed (42/43/44).
- Pop là relation popularity. CN là số hàng xóm chung trên đồ thị train vô hướng; điểm hoà tính nửa hạng, không phá hoà bằng Pop.
- Xếp hạng full filtered. Bộ lọc gồm mọi triple của Kegg50k cộng mọi cạnh KEGG hiện biết cho quan hệ đó.
- CI95 lấy bằng bootstrap theo thực thể query (2,000 lần).

## Bảng chính (typed = 0, xếp hạng trên toàn bộ 16,201 node)

| Tập | Chiều | n cạnh / n query | FL++ | KLaR | Pop | CN | FL++ − KLaR [CI95] | FL++ − Pop [CI95] | W/L so với Pop |
|---|---|---|---|---|---|---|---|---|---|
| Thuốc→bệnh **sạch** | thuốc → ? bệnh | 1,103 / 418 | **0.141** | 0.089 | 0.029 | 0.002 | +0.053 [0.035, 0.072] | +0.112 [0.090, 0.134] | 832/266 |
| | bệnh → ? thuốc | 1,103 / 269 | **0.061** | 0.036 | 0.036 | 0.001 | +0.025 [0.015, 0.036] | +0.025 [0.010, 0.041] | 856/247 |
| Thuốc→bệnh toàn bộ | thuốc → ? bệnh | 1,644 / 583 | **0.243** | 0.115 | 0.055 | 0.001 | +0.128 [0.107, 0.151] | +0.188 [0.168, 0.211] | 1315/309 |
| | bệnh → ? thuốc | 1,644 / 298 | **0.073** | 0.043 | 0.036 | 0.001 | +0.030 [0.021, 0.040] | +0.037 [0.024, 0.050] | 1372/270 |
| Bệnh→gen | bệnh → ? gen | 1,016 / 336 | **0.065** | 0.025 | 0.004 | 0.005 | +0.041 [0.029, 0.054] | +0.061 [0.045, 0.081] | 847/168 |
| | gen → ? bệnh | 1,016 / 888 | **0.192** | 0.062 | 0.060 | 0.004 | +0.130 [0.114, 0.147] | +0.132 [0.113, 0.153] | 627/388 |
| Bệnh→gen có năm | bệnh → ? gen | 546 / 196 | **0.038** | 0.015 | 0.002 | 0.002 | +0.022 [0.013, 0.033] | +0.036 [0.026, 0.048] | 437/109 |
| | gen → ? bệnh | 546 / 512 | **0.155** | 0.047 | 0.079 | 0.002 | +0.108 [0.088, 0.129] | +0.076 [0.050, 0.104] | 273/272 |
| **Bệnh→gen, năm ≥ 2019** | bệnh → ? gen | 275 | **0.017** | 0.008 | 0.001 | — | +0.010 [0.004, 0.016] | +0.017 [0.009, 0.026] | — |
| | gen → ? bệnh | 275 | **0.119** | 0.026 | 0.076 | — | +0.093 [0.069, 0.120] | +0.042 [0.012, 0.073] | — |
| Thuốc→gen (n nhỏ) | thuốc → ? gen | 75 / 25 | 0.142 | 0.090 | 0.023 | 0.002 | +0.052 [−0.002, 0.118] | +0.119 [0.054, 0.229] | 47/28 |
| | gen → ? thuốc | 75 / 40 | 0.020 | 0.012 | 0.001 | 0.001 | +0.008 [−0.006, 0.028] | +0.020 [0.006, 0.042] | 53/22 |

Với typed = 1 (chỉ xếp hạng các node cùng loại với đáp án), FL++ tăng nhẹ ở mọi ô và mọi kết luận vẫn giữ nguyên. Ví dụ ở thuốc→bệnh sạch, chiều đoán bệnh: FL++ 0.150, KLaR 0.099, Pop 0.030. Xem các file `*__typed1.txt`.

## Độ vững theo seed

Seed tệ nhất của FL++ trừ baseline mạnh nhất, trong đó KLaR được lấy ở seed tốt nhất của nó, vẫn dương ở mọi ô của 4 tập chính, ở cả typed = 0 và typed = 1:
- Mức nhỏ nhất là +0.014, ở thuốc→bệnh sạch, chiều đoán thuốc.
- Mức lớn nhất là +0.119.

## Đối chiếu với tiêu chí đã đặt trước (mục 5.4 của file hướng dẫn)

| Tiêu chí | Kết quả |
|---|---|
| 1. FL++ thắng **mọi** baseline ở `ded_clean` và `dg_strict`, cả hai chiều, CI không chứa 0 | **Đạt với KLaR, Pop, CN.** Chưa kiểm với nncopy, PC/AA, PPR (bước A3). nncopy là baseline mạnh nhất trên tập test (0.388), nên kết luận "thắng mọi baseline" **chưa được phép viết** |
| 2. Vững ở seed tệ nhất và ở typed = 1 | **Đạt** (với các baseline đã chạy) |
| 3. Ở `dg_dated` năm ≥ 2019, FL++ thắng Pop và KLaR | **Đạt** ở cả hai chiều, nhưng giá trị tuyệt đối thấp ở chiều đoán gen (0.017) |

## Lưu ý khi diễn giải

- **CN rất yếu (khoảng 0.001–0.005)** vì phần lớn ứng viên có 0 hàng xóm chung và ta không phá hoà. Ghi chú nghiên cứu trước đó báo CN khoảng 0.04–0.11, nhiều khả năng do phá hoà bằng Pop. Đừng dùng CN làm baseline đường tắt chính; hãy thêm PC/AA theo quan hệ ở bước A3.
- **Tập toàn bộ dễ hơn tập sạch rõ rệt** (thuốc→bệnh, chiều đoán bệnh: 0.243 so với 0.141). 541 cạnh "có shortcut" (dạng muối, hoặc thuốc khác có cùng tập đích) đóng góp phần chênh này. **Số dùng làm headline phải là tập sạch.**
- **Chiều "gen → ? bệnh" ở tập có năm:** FL++ chỉ thắng Pop 273/272 theo số cạnh, dù MRR hơn +0.076. Nghĩa là FL++ thắng lớn trên một số cạnh nhưng không thắng đều. Nên báo cáo cả hai con số.
- Chỉ mới chạy encoder PubMedBERT; BERT và Flan-T5 cần tạo emb trước bằng `dump_ranks.py`.
- Đây là "tái phát hiện các sự thật KEGG tuyển chọn sau snapshot". Chữ "khoa học mới" chỉ dùng cho tập năm ≥ 2019.
