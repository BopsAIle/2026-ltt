# Case study 3A làm lại: train trên TOÀN BỘ Kegg50k, test trên cạnh KEGG mới (2026-12-04)

## 1. Thay đổi so với A1–A4

Theo quyết định ngày 2026-12-04, mô hình cho case study được train trên **train + valid + test của Kegg50k (63,080 cạnh)**. Trước đây mô hình chỉ được train trên tập train (57,080 cạnh). Cạnh cần đoán vẫn như cũ: các cạnh KEGG thêm sau 2020-08-04.

Kết quả benchmark gốc (FL++ so với KLaR trên test 3,000 cạnh), cùng các checkpoint và thư mục `out/`, `out_A4/`, **không bị đụng tới**.

| Thành phần | Làm gì | Ở đâu |
|---|---|---|
| Dữ liệu | `train.txt` = train+valid+test của Kegg50k. Thứ tự node giữ nguyên (đã kiểm tra). `valid/test.txt` là bản sao, chỉ để code chạy được, không dùng để đánh giá | `data_all/kegg50k_all/` |
| Embedding FL++ | Tên node (Bên 1) không phụ thuộc cạnh nên được chép sang. Graph-text full và 3 fold OOF, `fp_folds.tsv` và `fp_graphfeat` được sinh lại từ 63,080 cạnh bằng đúng code `build_rich`. Trên train gốc, code này tái tạo file gốc trùng md5 | `scripts/build_all_embeddings.py` |
| FL++ | Cấu hình `best` giống hệt checkpoint benchmark (PubMedBERT, rich, full1vsall), 3 seed. Lịch train cố định: stage 2 có 12 epoch, lấy epoch cuối. Ở benchmark gốc, cả 3 seed cũng chọn epoch cuối | `runs_all/flpp_seed*`, `scripts/train_all.sh` |
| KLaR | Corpus random walk được sinh lại trên đồ thị đầy đủ (trên train gốc, script tái tạo corpus trùng md5) và encode lại PubMedBERT. Số epoch cố định bằng epoch mà early stopping chọn khi chạy lại KLaR gốc: 30/27/30 (`runs_all/klar/repro_original_kegg50k.log`) | `klar_all/`, `runs_all/klar/` |
| Baseline (Pop, CN, PC, AA, nncopy, PPR, PPR-rw, DWPC) | Tính trên đồ thị đầy đủ | `CS_VARIANT=all` |
| Bộ xếp hạng lai A4 | Không còn cạnh nào chưa thấy để fit. Vì vậy trọng số được fit như A4: trên valid+test Kegg50k, với mô hình và đặc trưng **chỉ train trên tập train**. Sau đó áp nguyên trọng số này lên mô hình và đặc trưng của đồ thị đầy đủ. Cạnh 2026 không được dùng để fit hay chọn bất cứ thứ gì | `a4_stack.py --mode fitsave` rồi `--mode apply` |

Mọi script chọn phiên bản bằng `CS_VARIANT=orig|cur|all` (`scripts/variant.py`). Kết quả nằm trong `out_all/` và `out_all_A4/`.

### Phát hiện phụ: code FL++ đã đổi sau khi train checkpoint benchmark

`model.py`, `evaluate.py` và `train.py` được sửa ngày 2026-11-28 lúc 03:04–07:05. Các checkpoint `best_pubmedbert_rich/seed*_full1vsall` được train lúc 02:12 cùng ngày. Phần suy luận không đổi: code hiện tại tái tạo đúng MRR test của checkpoint cũ (0.4884 / 0.4942 / 0.4899). Nhưng train lại bằng code hiện tại với **cùng lệnh và cùng tập train** thì ra một mô hình khác:

| | test MRR Kegg50k (seed 42/43/44) | cổng γ (trọng số graph-text) |
|---|---|---|
| checkpoint benchmark (code cũ) | 0.488 / 0.494 / 0.490 | ≈ 0.65 |
| code hiện tại, chỉ tập train (`cur`, mốc đối chiếu) | 0.501 / 0.504 / 0.500 | ≈ 0.09 |

Phiên bản code cũ không còn (thư mục không phải git repo), nên mô hình train lại buộc phải dùng code hiện tại. Để tách ảnh hưởng của **dữ liệu** khỏi ảnh hưởng của **code**, tôi chạy thêm mốc `cur`: code hiện tại, chỉ tập train, chấm trên cùng các cạnh 2026. Bộ trọng số A4 cũng được fit từ mốc `cur`, vì mốc này cùng code với các mô hình `all`.

## 2. Kết quả chính (typed = 1: chỉ xếp hạng node cùng loại, đã lọc)

MRR lấy trung bình 3 seed. Hiệu số có CI95 bootstrap theo thực thể query. **In đậm** nghĩa là CI không chứa 0. Bảng đầy đủ cho 3 phiên bản và typed 0/1 nằm trong `out_all/compare_variants.md`.

| Tập | Chiều | FL++ (all) | KLaR (all) | nncopy | PPR-rw | FL++ − KLaR | FL++ − baseline mạnh nhất |
|---|---|---|---|---|---|---|---|
| ded_clean | thuốc → ?bệnh | 0.131 | 0.093 | 0.081 | **0.149** | **+0.038** | PPR-rw **−0.018** [−0.031, −0.005] |
| ded_clean | bệnh → ?thuốc | 0.058 | 0.038 | 0.055 | 0.059 | **+0.020** | PPR-rw −0.001 [−0.011, +0.008] |
| dg_strict | bệnh → ?gen | **0.060** | 0.026 | 0.042 | 0.049 | **+0.034** | PPR +0.007 [−0.005, +0.020] |
| dg_strict | gen → ?bệnh | 0.176 | 0.088 | 0.179 | **0.195** | **+0.089** | PPR-rw **−0.019** [−0.033, −0.003] |
| ded_strict | thuốc → ?bệnh | 0.240 | 0.135 | 0.153 | **0.247** | **+0.106** | PPR-rw −0.007 [−0.020, +0.006] |
| ded_strict | bệnh → ?thuốc | **0.074** | 0.045 | 0.050 | 0.071 | **+0.029** | PPR-rw +0.003 [−0.006, +0.011] |
| dg năm ≥ 2019 | bệnh → ?gen | **0.024** | 0.007 | 0.002 | 0.020 | **+0.017** | PPR-rw +0.004 [−0.008, +0.016] |
| dg năm ≥ 2019 | gen → ?bệnh | 0.111 | 0.045 | **0.140** | 0.088 | **+0.065** | nncopy **−0.029** [−0.054, −0.005] |

Đọc bảng:
- **FL++ thắng KLaR ở cả 8 ô**, với CI > 0; KLaR cũng đã được train lại trên dữ liệu đầy đủ. Đây vẫn là kết quả vững nhất.
- **FL++ đứng một mình không thắng ô nào so với baseline không cần học.** Nó thua PPR-rw có ý nghĩa ở 2/4 ô chính (thuốc→?bệnh sạch, gen→?bệnh) và thua nncopy ở gen→?bệnh năm ≥ 2019. Các ô còn lại hoà. Bản A3 cũ có 1 ô thắng mọi baseline (bệnh→?gen, +0.018), nay hết.
- typed = 0 (xếp hạng trên toàn bộ 16,201 node) trông tốt cho FL++: thắng mọi baseline ở thuốc→bệnh. Lý do là PPR/PPR-rw xếp nhầm các hub khác loại lên đầu. Như đã thống nhất ở A3, typed = 1 mới là phép so sánh công bằng.

## 3. Bộ xếp hạng lai A4 (đồ thị + nncopy + FL++)

| Tập | Chiều | FL++ | S1 (đồ thị+nncopy) | S1+KLaR | S2 (=S1+FL++) | S2 − S1 | S2 − max(mô hình đơn) | S2 − (S1+KLaR) |
|---|---|---|---|---|---|---|---|---|
| ded_clean | thuốc → ?bệnh | 0.131 | 0.165 | 0.168 | **0.172** | **+0.007** | **+0.023** (vs PPR-rw) | **+0.004** |
| ded_clean | bệnh → ?thuốc | 0.058 | 0.065 | 0.066 | **0.066** | +0.001 | +0.007 (vs PPR-rw), CI chứa 0 | +0.000 |
| dg_strict | bệnh → ?gen | 0.060 | 0.073 | 0.075 | **0.076** | +0.003 | **+0.016** (vs FL++) | +0.001 |
| dg_strict | gen → ?bệnh | 0.176 | 0.217 | 0.222 | **0.224** | **+0.007** | **+0.029** (vs PPR-rw) | +0.002 |
| ded_strict | thuốc → ?bệnh | 0.240 | 0.298 | 0.298 | **0.302** | +0.003 | **+0.054** | +0.004 |
| ded_strict | bệnh → ?thuốc | 0.074 | 0.084 | 0.085 | **0.086** | +0.002 | **+0.012** | +0.002 |
| dg ≥ 2019 | bệnh → ?gen | 0.024 | 0.024 | 0.023 | 0.024 | −0.000 | −0.000 | +0.001 |
| dg ≥ 2019 | gen → ?bệnh | 0.111 | 0.134 | 0.137 | **0.140** | +0.006 | +0.000 (vs nncopy) | +0.003 |

Đối chiếu tiêu chí đã đăng ký trước (4 ô chính: ded_clean và dg_strict × 2 chiều):

| Tiêu chí | Bản cũ (`out_A4`) | **Bản train full** |
|---|---|---|
| G: FL++ so với DWPC-best | FL++ thắng cả 4 ô | FL++ thắng 3/4 ô; ô bệnh→?thuốc hoà (+0.004, CI chứa 0) |
| C1: S2 > S1, CI > 0, ở ≥ 3/4 ô | Đạt (3/4) | **Không đạt** (2/4: thuốc→?bệnh, gen→?bệnh; mức tăng chỉ khoảng +0.007) |
| C2: S2 > mọi mô hình đơn, CI > 0, ở ≥ 3/4 ô | Không đạt (2 ô rõ + 1 ô sát ngưỡng) | **Đạt** (3/4) |
| C3: seed tệ nhất vẫn có S2 > S1 ở các ô đạt C1 | Đạt | Đạt (+0.005, +0.005) |
| Phụ: phần tăng là riêng của FL++, tức S2 > S1+KLaR | 6/8 ô | **1/8 ô** (thuốc→?bệnh sạch, +0.004) |

C2 đạt chủ yếu là nhờ **S1**: đồ thị + nncopy, không cần học. Riêng S1 đã vượt mọi mô hình đơn. Khi KLaR được train trên đồ thị đầy đủ, nó đóng góp vào bộ lai gần bằng FL++. Vì vậy câu "FL++ mang tín hiệu mà đồ thị và text không học không có" **không còn đứng vững** ở bản train full.

## 4. Tập con không bị rò rỉ tên đồng nghĩa của gen (dg_strict, 563/1,016 cạnh không bị gắn cờ)

Cờ rò rỉ giữ nguyên như A4, vì tập con không được phép đổi theo mô hình.

| Chiều | FL++ | PPR-rw | S2 | FL++ − PPR-rw | S2 − PPR-rw |
|---|---|---|---|---|---|
| bệnh → ?gen | 0.060 | 0.051 | 0.078 | +0.009 [−0.007, +0.028] | **+0.027** [+0.012, +0.041] |
| gen → ?bệnh | 0.150 | **0.187** | 0.189 | **−0.037** [−0.056, −0.018] | +0.002 [−0.015, +0.019] |

## 5. Phần thay đổi là do dữ liệu hay do code? (typed = 1, MRR của FL++)

| Ô | orig (code cũ, chỉ train) | cur (code mới, chỉ train) | all (code mới, train full) |
|---|---|---|---|
| ded_clean thuốc → ?bệnh | 0.150 | 0.123 | 0.131 |
| ded_clean bệnh → ?thuốc | 0.067 | 0.057 | 0.058 |
| dg_strict bệnh → ?gen | 0.070 | 0.055 | 0.060 |
| dg_strict gen → ?bệnh | 0.201 | 0.173 | 0.176 |

- **Thêm valid+test vào train** (cur → all) tăng FL++ khoảng +0.003 đến +0.008 MRR. Nhưng baseline cũng tăng (ví dụ PPR-rw 0.147 → 0.149, KLaR gen→?bệnh 0.074 → 0.088), nên khoảng cách gần như không đổi.
- **Phần lớn mức giảm so với A1–A4 đến từ code mới** (orig → cur: −0.010 đến −0.028). Code hiện tại cho MRR benchmark cao hơn (0.502 so với 0.491), nhưng tổng quát hoá **kém hơn** sang cạnh mới. γ giảm từ 0.65 xuống 0.09 gợi ý rằng mô hình mới gần như bỏ qua nhánh graph-text. Đây mới là suy đoán, chưa kiểm chứng.

## 6. Kết luận ngắn

1. Khi train trên toàn bộ Kegg50k, **FL++ vẫn thắng KLaR rõ ràng** ở mọi ô và mọi chiều.
2. **FL++ đứng một mình không vượt được baseline không học** (PPR-rw, nncopy) trên cạnh 2026 khi xếp hạng cùng loại. Ở 2–3 ô, nó thua có ý nghĩa.
3. Bộ lai đồ thị + nncopy + FL++ là mô hình tốt nhất ở 7/8 ô (đạt C2). Nhưng phần FL++ đóng góp thêm nhỏ (khoảng +0.007, không đạt C1) và **không còn khác** phần KLaR đóng góp.
4. Phiên bản code dùng cho bài báo cần được bạn quyết định. Checkpoint cũ cho kết quả case study tốt hơn rõ, nhưng code sinh ra nó không còn. Nếu bạn còn bản sao code ngày 2026-11-28 trước 03:04 (ví dụ trên máy Windows), tôi có thể train lại bản full bằng code đó.
