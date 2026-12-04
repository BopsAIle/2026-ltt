# Kết quả bước A3: thêm nncopy, PC/AA và PPR (case study A, Kegg50k so với KEGG 2026)

Chạy ngày 2026-12-02 bằng `scripts/score_new_edges.py` (đã thêm các baseline) và `scripts/summarize_A3.py`. Bảng đầy đủ nằm trong `out/A3_summary.csv`, log nằm trong `out/<tập>__typed<0|1|2>.txt`. Kết quả A1 cũ được giữ trong `out_A1_backup/`.

## Kết luận ngắn

**Tiêu chí 1 (FL++ thắng mọi baseline ở `ded_clean` và `dg_strict`, cả hai chiều, CI không chứa 0) KHÔNG đạt.** Lợi thế của FL++ so với KLaR và Pop ở bước A1 là thật. Nhưng trước hai baseline không học là **PPR** và **nncopy**, lợi thế đó phần lớn biến mất:

- **PPR là đối thủ ngang FL++ khi xếp hạng có ràng buộc kiểu.** Với typed=1 (cả hai bên chỉ xếp hạng node cùng loại với đáp án), ở tập thuốc→bệnh sạch, chiều đoán bệnh, FL++ đạt 0.150 còn PPR random-walk đạt 0.147. Chênh lệch +0.003, CI [−0.012, +0.017].
- **nncopy là đối thủ ngang FL++ khi xếp hạng không ràng buộc kiểu.** Ở bệnh→gene, chiều đoán bệnh, FL++ đạt 0.192 còn nncopy đạt 0.174, +0.018, CI [+0.001, +0.036], tức là vừa đủ có ý nghĩa. Ở tập có năm ≥ 2019, nncopy **vượt** FL++ (0.138 so với 0.119), dù chênh lệch không có ý nghĩa thống kê.
- Ô duy nhất FL++ thắng mọi baseline một cách vững ở typed=0 và typed=1 là **bệnh→gene, chiều đoán gene** (`dg_strict`): +0.023 [0.008, 0.038] ở typed=0, +0.018 [0.005, 0.031] ở typed=1. Mức chênh này nhỏ về giá trị tuyệt đối.

## Kiểm tra tính đúng

- PC và AA trên test Kegg50k (`--typed 2`) khớp **100%** với `ranks_test/kegg50k__struct_*.npz` do `mine.py` tính. nncopy khớp 98.6% (MRR 0.3885 so với 0.3884); phần lệch đến từ sai số làm tròn của GPU so với CPU.
- FL++ và KLaR khớp A1 ở trên 99.7% số rank; phần lệch cũng do GPU so với CPU. CN thay đổi vì điểm của chính node query giờ được đặt về 0, trước đây nó tự xếp hạng 1.

## Phát hiện phụ quan trọng: PPR ngang FL++ ngay trên test Kegg50k

| Test Kegg50k (3,000 cạnh) | FL++ | PPR (toán tử FL++) | PPR-rw | nncopy | FL++ − PPR [CI95] |
|---|---|---|---|---|---|
| typed=1, đoán đuôi | 0.491 | 0.451 | 0.438 | 0.298 | +0.040 [0.027, 0.054] |
| typed=1, đoán đầu | 0.501 | **0.505** | 0.431 | 0.479 | −0.005 [−0.020, +0.010] |
| typed=2, đoán đầu | 0.506 | **0.553** | 0.441 | 0.479 | −0.046 [−0.079, −0.023] |

Con số "PC 0.225" trong báo cáo trước đã che mất điều này. PPR chỉ yếu ở typed=0 (0.06–0.11), vì khi đó nó xếp các node hub sai loại lên đầu. Như vậy, **câu "Kegg50k là dataset FL++ thắng baseline mạnh nhất với biên lớn (+0.102)" phải sửa**: biên đó có được là nhờ thiếu PPR. Case study B (các lát cắt thuốc→đích, thuốc→chỉ định trong `mine.py`) cũng phải được tính lại với PPR.

## Bảng chính: FL++ so với baseline mạnh nhất ở từng ô

`best` là baseline có MRR cao nhất trong ô, chọn trong số KLaR, Pop, CN, PC, AA, nncopy, PPR và PPR-rw. "Seed tệ" là seed FL++ tệ nhất trừ đi baseline đó, với KLaR lấy ở seed tốt nhất của nó. Ô in đậm là ô có CI không chứa 0 và FL++ thắng.

| Tập | Chiều | typed | FL++ | nncopy | PPR | PPR-rw | KLaR | best | FL++ − best [CI95] | Seed tệ |
|---|---|---|---|---|---|---|---|---|---|---|
| Thuốc→bệnh sạch (1,103) | thuốc→?bệnh | 0 | 0.141 | 0.076 | 0.010 | 0.012 | 0.089 | KLaR | **+0.053 [0.036, 0.071]** | +0.043 |
| | | 1 | 0.150 | 0.076 | 0.115 | 0.147 | 0.099 | PPR-rw | +0.003 [−0.012, 0.017] | +0.001 |
| | | 2 | 0.154 | 0.076 | 0.157 | 0.167 | 0.105 | PPR-rw | −0.014 [−0.029, 0.001] | −0.016 |
| | bệnh→?thuốc | 0 | 0.061 | 0.051 | 0.011 | 0.009 | 0.036 | nncopy | +0.010 [−0.001, 0.022] | +0.002 |
| | | 1 | 0.067 | 0.051 | 0.045 | 0.055 | 0.038 | PPR-rw | **+0.012 [0.000, 0.023]** | +0.004 |
| | | 2 | 0.071 | 0.051 | 0.069 | 0.074 | 0.042 | PPR-rw | −0.003 [−0.015, 0.009] | −0.012 |
| Thuốc→bệnh toàn bộ (1,644) | thuốc→?bệnh | 0 | 0.243 | 0.149 | 0.013 | 0.019 | 0.115 | nncopy | **+0.094 [0.066, 0.121]** | +0.091 |
| | | 1 | 0.258 | 0.149 | 0.197 | 0.240 | 0.135 | PPR-rw | **+0.019 [0.005, 0.033]** | +0.012 |
| | bệnh→?thuốc | 0 | 0.073 | 0.047 | 0.011 | 0.009 | 0.043 | nncopy | **+0.026 [0.016, 0.038]** | +0.019 |
| | | 1 | 0.078 | 0.047 | 0.054 | 0.065 | 0.046 | PPR-rw | **+0.013 [0.004, 0.022]** | +0.005 |
| Bệnh→gene (1,016) | bệnh→?gene | 0 | 0.065 | 0.043 | 0.014 | 0.009 | 0.025 | nncopy | **+0.023 [0.008, 0.038]** | +0.018 |
| | | 1 | 0.070 | 0.043 | 0.053 | 0.046 | 0.026 | PPR | **+0.018 [0.005, 0.031]** | +0.016 |
| | | 2 | 0.076 | 0.043 | 0.086 | 0.057 | 0.028 | PPR | −0.010 [−0.031, 0.008] | −0.012 |
| | gene→?bệnh | 0 | 0.192 | 0.174 | 0.025 | 0.040 | 0.062 | nncopy | **+0.018 [0.001, 0.036]** | +0.009 |
| | | 1 | 0.201 | 0.174 | 0.150 | 0.184 | 0.074 | PPR-rw | +0.017 [−0.001, 0.035] | +0.005 |
| Bệnh→gene, năm ≥ 2019 (275) | bệnh→?gene | 0 | 0.017 | 0.002 | 0.006 | 0.003 | 0.008 | KLaR | **+0.009 [0.004, 0.016]** | +0.003 |
| | | 1 | 0.018 | 0.002 | 0.017 | 0.016 | 0.008 | PPR | +0.001 [−0.008, 0.011] | −0.003 |
| | gene→?bệnh | 0 | 0.119 | **0.138** | 0.010 | 0.015 | 0.026 | nncopy | −0.019 [−0.049, 0.009] | −0.022 |
| | | 1 | 0.129 | **0.138** | 0.057 | 0.078 | 0.035 | nncopy | −0.010 [−0.040, 0.019] | −0.016 |
| Thuốc→gene (75) | thuốc→?gene | 0 | 0.142 | **0.214** | 0.009 | 0.021 | 0.090 | nncopy | −0.072 [−0.231, 0.107] | −0.094 |
| | gene→?thuốc | 0 | 0.020 | **0.040** | 0.003 | 0.001 | 0.012 | nncopy | −0.019 [−0.051, 0.003] | −0.026 |

PC và AA không bao giờ là baseline mạnh nhất. Chúng đạt 0.01–0.12 tuỳ ô, xem CSV. Kết quả cho `dg_dated` (546 cạnh) và toàn bộ dòng typed=2 cũng nằm trong CSV.

## Đối chiếu tiêu chí đặt trước

| Tiêu chí | Kết quả |
|---|---|
| 1. Thắng **mọi** baseline ở `ded_clean` và `dg_strict`, cả hai chiều, CI không chứa 0 | **Không đạt.** typed=0: `ded_clean` chiều đoán thuốc hoà nncopy. typed=1: `ded_clean` chiều đoán bệnh hoà PPR-rw, và `dg_strict` chiều đoán bệnh hoà PPR-rw |
| 2. Vững ở seed tệ nhất và ở typed=1 | Seed tệ nhất vẫn dương ở mọi ô ded/dg của typed 0 và 1, nhưng nhỏ (+0.001 đến +0.02 so với PPR/nncopy) |
| 3. Ở năm ≥ 2019, thắng Pop và KLaR | Đạt (như A1). Tuy vậy, so với nncopy thì thua ở chiều đoán bệnh, và hoà PPR ở chiều đoán gene |

## Diễn giải

- **Hai nguồn tín hiệu tách bạch, và FL++ chỉ nhỉnh hơn mỗi nguồn một chút.** PPR đại diện cho cấu trúc đồ thị (lan truyền trên train), còn nncopy đại diện cho text (mượn cạnh của các node có tên gần). FL++ cao hơn từng nguồn một chút, nhưng không vượt xa cả hai. Câu hỏi đáng thử tiếp: một tổ hợp không học (ví dụ trung bình rank của PPR-rw và nncopy) có bắt kịp FL++ không. Nếu có, đóng góp riêng của FL++ là rất nhỏ.
- **Lựa chọn typed quyết định baseline nào mạnh nhất.** Ở typed=0, PPR thất bại vì xếp hub sai loại lên đầu. Ở typed=1 và 2, PPR mạnh ngang FL++. Bài báo phải báo cáo typed=1 làm số chính, vì đó là so sánh công bằng: cả FL++ lẫn baseline đều nhận ràng buộc kiểu.
- **Câu chuyện "khoa học mới" (năm ≥ 2019) yếu nhất.** Giá trị tuyệt đối thấp (0.02 ở chiều đoán gene), và nncopy dẫn ở chiều đoán bệnh.
- Mọi phần trên mới chỉ dùng encoder PubMedBERT.
