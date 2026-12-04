# Case study B chạy lại với PPR (2026-12-02)

## Thiết lập

**Script.** Dùng `scripts/mine.py` (bản sao đã sửa của `mine.py` gốc), `scripts/famcheck.py` và `scripts/primekg_ppr.py`. Log nằm trong `out/out_*.txt`, bảng lát cắt trong `out/slices_*.csv`, rank theo từng query trong `out/perquery_*.npz`. Rank và embedding của Hetionet đã được chép từ scratchpad cũ sang `ranks/` và `emb/`.

**Baseline mới.**
- **PPR** dùng đúng toán tử lan truyền của FL++: APPNP trên đồ thị train vô hướng, Â = D^-1/2 (A+I) D^-1/2, α = 0.15, K = 10, khởi đầu tại node query.
- **PPR-rw** là PPR bước ngẫu nhiên kinh điển: α = 0.15, K = 20.
- Cả hai được chấm theo giao thức slot của `mine.py`: ứng viên là các node từng lấp slot (r, chiều) trong train, cộng đáp án. Điểm hoà được phá bằng Pop theo thứ tự từ điển chính xác.

**So sánh công bằng.** Cột **FL++slot** là FL++ được xếp hạng lại theo cùng giao thức slot (3 seed), nên FL++ được hưởng đúng ràng buộc kiểu mà baseline có. Mọi CI dưới đây là FL++slot trừ baseline mạnh nhất.

**Kiểm tra tính đúng.**
- PPR, PPR-rw và FL++slot trên test Kegg50k khớp rank `kegg_test --typed 2` tính độc lập ở bước A3: MRR trùng đến 4 chữ số, hơn 99.9% rank trùng tuyệt đối.
- PC trên PrimeKG khớp `primekg_check.py` cũ (0.131 / 0.120).

## Kết luận

**Lập luận chính của case study B, "lát cắt thuốc→đích/chỉ định là nơi FL++ thắng mọi baseline", không còn đứng được trên Kegg50k.** PPR, một phương pháp không học, thắng FL++ ở thuốc→đích, kể cả ở nhóm không cùng họ. Ở thuốc↔chỉ định thì hai bên hoà. Trên Hetionet CbG, FL++ vẫn thắng PPR, nhưng chỉ nhờ phần hoàn thiện họ gene. Trên PrimeKG drug_protein FL++ cũng thắng, nhưng chỉ có 1 seed và hồ sơ thuốc chứa text cơ chế.

## Kegg50k (test, 3 seed)

| Lát cắt | n | FL++ (gốc) | FL++slot | KLaR | nncopy | PPR | PPR-rw | Baseline mạnh nhất | FL++slot − mạnh nhất [CI95] | W/L |
|---|---|---|---|---|---|---|---|---|---|---|
| Toàn bộ test | 6,000 | 0.491 | 0.499 | 0.319 | 0.388 | **0.527** | 0.445 | PPR | **−0.027** [−0.037, −0.019] | 2082/2256 |
| Thuốc→gene, CLEAN | 383 | 0.829 | 0.833 | 0.658 | 0.462 | **0.864** | 0.832 | PPR | **−0.031** [−0.056, −0.006] | 42/69 |
| … nhóm cùng họ | 248 | 0.945 | 0.946 | 0.790 | 0.514 | 0.945 | 0.927 | PPR | +0.001 [−0.018, +0.022] | 14/14 |
| … **không cùng họ** | 135 | 0.617 | 0.625 | 0.414 | 0.366 | **0.714** | 0.657 | PPR | **−0.089** [−0.146, −0.030] | 28/55 |
| Gene→thuốc, CLEAN | 383 | 0.633 | 0.641 | 0.429 | 0.511 | **0.738** | 0.665 | PPR | **−0.097** [−0.131, −0.067] | 58/130 |
| Thuốc→bệnh, CLEAN | 69 | 0.546 | 0.569 | 0.205 | 0.300 | 0.558 | 0.508 | PPR | +0.010 [−0.065, +0.086] | 26/21 |
| Bệnh→thuốc, CLEAN | 69 | 0.359 | 0.370 | 0.136 | 0.227 | 0.344 | 0.366 | PPR-rw | +0.004 [−0.058, +0.067] | 28/30 |
| Toàn bộ, CLEAN, không có đường 2 bước | 2,754 | 0.367 | 0.371 | 0.230 | 0.344 | 0.326 | 0.271 | nncopy | **+0.027** [+0.012, +0.043] | 1592/792 |
| Đáp án có bậc ≤ 2 | 618 | 0.107 | 0.131 | 0.062 | 0.031 | **0.350** | 0.138 | PPR | **−0.222** | 159/442 |

**Giai thoại trong báo cáo.** Hạng là FL++ theo 3 seed, so với PPR:
- **Ixazomib → đa u tuỷ:** FL++ 7/1/1, PPR **1**. Không còn là giai thoại riêng của FL++.
- **Bệnh thần kinh do tiểu đường → pregabalin:** FL++ 1/2/3, PPR **1**.
- **DPP4 → anagliptin:** FL++ 2/3/1, PPR **1**.
- **Quinidine sulfate → rung nhĩ:** FL++ 1/3/1, PPR 6. FL++ nhỉnh hơn một chút.
- **Clofilium → KCNH2:** FL++ 1/1/1, PPR 141. Còn đứng được, nhưng là ca hoàn thiện họ gene.

**Phụ, liên quan bước A4a.** Test có cạnh Clofilium → **ARF1** (HSA:375). Đây gần như chắc chắn là KCNH2 (HSA:3757) bị cắt cụt ID. PPR xếp gene sai này hạng 1, còn FL++ xếp hạng 69–368.

## Hetionet (test, 3 seed)

| Lát cắt | n | FL++slot | KLaR | nncopy | PPR | PPR-rw | Baseline mạnh nhất | FL++slot − mạnh nhất [CI95] |
|---|---|---|---|---|---|---|---|---|
| Toàn bộ | 112,756 | 0.055 | 0.049 | **0.060** | 0.023 | 0.029 | nncopy | −0.005 [−0.006, −0.003] |
| CbG hợp chất→gene, CLEAN | 1,171 | **0.348** | 0.155 | 0.209 | 0.260 | 0.236 | PPR | **+0.088** [+0.068, +0.108] |
| … nhóm cùng họ | 847 | **0.419** | 0.192 | 0.225 | 0.303 | 0.268 | PPR | **+0.116** [+0.090, +0.142] |
| … không cùng họ | 324 | 0.163 | 0.059 | 0.167 | 0.147 | 0.153 | nncopy | −0.004 [−0.042, +0.035] |
| CbG gene→hợp chất, CLEAN | 1,171 | 0.258 | 0.095 | **0.283** | 0.151 | 0.146 | nncopy | **−0.025** [−0.045, −0.005] |
| CtD hợp chất→bệnh | 77 | 0.507 | 0.159 | 0.466 | 0.458 | 0.409 | nncopy | +0.041 [−0.048, +0.129] |
| CdG/CuG gene→hợp chất | 1,874–2,110 | 0.24–0.26 | 0.13–0.15 | 0.09–0.11 | 0.09 | 0.09 | KLaR | **+0.10 đến +0.11** |

Trên Hetionet, PPR yếu (toàn bộ 0.023) vì đồ thị dày và có nhiều hub. Mức thắng ở CbG hợp chất→gene giảm từ +0.137 (khi so với nncopy) xuống **+0.088 (khi so với PPR)**, và vẫn biến mất ở nhóm không cùng họ. CdG/CuG vẫn thắng rõ, nhưng như báo cáo trước đã nêu, cạnh LINCS nhiễu.

## PrimeKG (c4 subset 50k, chỉ seed 42)

| Lát cắt | n | FL++slot | KLaR | Pop | PC | PPR | PPR-rw | FL++slot − mạnh nhất [CI95] |
|---|---|---|---|---|---|---|---|---|
| drug_protein thuốc→protein, LEX-CLEAN | 306 | **0.207** | 0.039 | 0.101 | 0.120 | 0.141 | 0.119 | **+0.066** [+0.033, +0.101] so với PPR |
| drug_protein protein→thuốc, LEX-CLEAN | 306 | 0.092 | 0.011 | 0.029 | 0.073 | 0.089 | 0.068 | +0.003 [−0.030, +0.037] so với PPR |
| indication thuốc→bệnh, LEX-CLEAN | 105 | **0.168** | 0.018 | 0.028 | 0.022 | 0.068 | 0.062 | +0.100 [+0.034, +0.167] so với PPR |
| indication bệnh→thuốc, LEX-CLEAN | 105 | **0.207** | 0.027 | 0.145 | 0.053 | 0.132 | 0.132 | +0.062 [+0.005, +0.121] so với Pop |

**Lưu ý.** Hồ sơ thuốc PrimeKG chứa các trường Indication, Description và Mechanism của DrugBank. "LEX-CLEAN" chỉ loại các trường hợp tên lõi của đáp án xuất hiện nguyên văn trong hồ sơ. Nó không bắt được các câu như "a caspase inhibitor" khi đáp án là CASP3. Vì vậy chiến thắng ở PrimeKG chưa được coi là bằng chứng sạch.

## Diễn giải

- **Mẫu chung: FL++ chỉ thắng PPR ở nơi text mang thông tin.** Đó là tên gene cùng họ trên Hetionet và mô tả thuốc trên PrimeKG. Trên Kegg50k, hồ sơ chỉ có tên, nên tín hiệu đồ thị thuần (PPR) thắng FL++. Nghĩa là trên dữ liệu tuyển chọn sạch, FL++ **khai thác cấu trúc đồ thị kém hơn chính toán tử PPR mà nó tích hợp bên trong**.
- **FL++ chỉ thắng mọi baseline ở một lát cắt rộng của Kegg50k:** "CLEAN, không có đường 2 bước" (+0.027, thắng nncopy). Biên này nhỏ.
- **Đáp án bậc thấp (≤ 2) là điểm yếu lớn nhất của FL++** so với PPR: 0.131 so với 0.350. Điều này trái với kỳ vọng rằng text giúp node ít kết nối.
- **Hệ quả cho bài báo.** Không thể viết "case study B: FL++ thắng mọi baseline ở thuốc→đích". Có hai hướng:
  1. Trình bày B như một phân tích trung thực: FL++ thắng ở đâu (Hetionet CbG cùng họ, CdG/CuG) và thua ở đâu (Kegg50k so với PPR).
  2. Thử một bản FL++ kết hợp điểm PPR. Nếu tổ hợp này vượt cả hai, đó là một đóng góp phương pháp thật. Cách làm: fusion cố định không tinh chỉnh trên test, ví dụ reciprocal-rank fusion với k = 60, chọn trên valid.
