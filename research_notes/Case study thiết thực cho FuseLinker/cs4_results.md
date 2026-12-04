# Case study #4 — kết quả đầy đủ (Hetionet gene → hợp chất, CuG/CdG)

Ghi chú kỹ thuật. Tiền đăng ký: `case-study/hetionet_cs4/PREREG.md` (2026-12-02, viết trước khi xem
bất kỳ số nào trên khoá CTD). Mã + dữ liệu: `case-study/hetionet_cs4/` (xem `README.md` ở đó).
Đo lại và đóng kín ngày **2026-12-03**.

**Phán quyết: tiêu chí (a) FAIL, tiêu chí (b) FAIL, cho cả CdG và CuG.** Và không có lát cắt nào
trong 11 lát cắt × 2 khoá × 2 quan hệ mà FL++ vượt *mọi* baseline theo đúng ngưỡng tiền đăng ký.

## 0. Trạng thái trước phiên này

Pipeline đã chạy 2026-12-02 09:50–10:11 nhưng dừng nửa vời, và điều này đã suýt làm sai kết luận:

- `out/results_*.md` sinh lúc 10:06–10:07, trong khi `out/scored_*.npz` được ghi lại lúc 10:10–10:11.
  Bản `results` cũ vì vậy (i) chỉ có quy ước *retrieval*, (ii) không có dòng KLaR, (iii) **các baseline
  thưa chưa được tie-break theo popularity**. Riêng điểm (iii) làm lệch nhiều: `nncopy` P@100 trên
  khoá B là 0.0075 ở bản cũ so với **0.0188** ở bản đúng, `famcopy` 0.0097 → 0.0181,
  `mp_coperturb` 0.0107 → 0.0183. Nói cách khác bản cũ *làm yếu baseline một cách giả tạo*.
- `out/scored_klar_*.npz` thiếu hai trường `*_strict`, nên `s6_analyze.py` bản mới sẽ KeyError.

Đã làm trong phiên này: chạy lại `s5_klar` (cả hai quan hệ) → `s6` → mọi bảng được tạo lại từ
`scored_*.npz` mới nhất; thêm `assert` chốt quy ước hạng; viết `s7` (phân tầng), `s8` (ví dụ);
chạy biến thể độ nhạy PMID ≥ 29.3M.

## 1. Hai quy ước hạng, và vì sao bắt buộc phải có cả hai

`metrics.py` báo song song:

- **filtered** (`*_strict`): bỏ mọi đáp án đúng *khác* của cùng gene khỏi tập ứng viên trước khi tính
  hạng — quy ước của toàn bộ báo cáo trước (giao thức `tc` trong `data_niche/`).
- **retrieval**: giữ các đáp án khác trong danh sách, đúng như người sàng lọc thật nhìn thấy; P@k, R@k
  buộc phải dùng quy ước này.

Bản filtered tái lập **chính xác** bảng niche cũ, và đây là bằng chứng hai đợt đo nói về cùng một thứ:

| | CdG flpp_s42 | CdG pop | CdG nncopy | CuG flpp_s42 | CuG pop | CuG nncopy |
|---|---|---|---|---|---|---|
| bảng niche 2026-12-02 | 0.2306 | 0.0653 | 0.0904 | 0.2625 | 0.0660 | 0.1039 |
| khoá A, filtered | 0.2306 | 0.0653 | 0.0904 | 0.2625 | 0.0660 | 0.1039 |

Sáu số này giờ là `assert` trong `s6_analyze.py`. Chênh lệch -0.02 của FL++ mà `out/s0_check.md` ghi
nhận hôm 12-02 chỉ là chênh lệch giữa hai quy ước, không phải lỗi dữ liệu: FL++ đẩy nhiều đáp án
đúng lên đầu nên nó bị quy ước retrieval trừ điểm nhiều nhất.

## 2. Khoá A — nhãn LINCS nội bộ. Tiêu chí (a) FAIL

1,030 gene / 2,110 cặp (CdG) và 1,064 gene / 1,874 cặp (CuG); ứng viên = 1,524 hợp chất, lọc
train+valid+test. MRR filtered theo cặp:

| model | CdG | CuG | ghi chú |
|---|---|---|---|
| **mp_coperturb** (DWPC 3 bước, không học) | **0.3036** | **0.3457** | chọn trên valid, dựng chỉ từ train |
| rephetio_lr (LR trên 13 DWPC + log bậc) | 0.2861 | 0.3389 | fit trên cạnh valid |
| FL++ s42 / s43 / s44 | 0.2306 / 0.2444 / 0.2330 | 0.2625 / 0.2615 / 0.2659 | |
| KLaR s42 / s43 / s44 | 0.1393 / 0.1327 / 0.1279 | 0.1617 / 0.1495 / 0.1400 | |
| famcopy | 0.1031 | 0.1040 | |
| ens3 / pprrw / nncopy / ppr / pop | 0.094 / 0.091 / 0.090 / 0.084 / 0.065 | 0.101 / 0.093 / 0.104 / 0.084 / 0.066 | |
| text-only | 0.0039 | 0.0048 | |

Δ ghép cặp (FL++ 3 seed trừ baseline, bootstrap theo gene), trên `mrr_gene_strict`:

| baseline | CdG | CuG |
|---|---|---|
| pop | +0.1898 [+0.1727, +0.2071] | +0.2164 [+0.1984, +0.2350] |
| nncopy | +0.1659 [+0.1474, +0.1841] | +0.1765 [+0.1573, +0.1963] |
| pprrw | +0.1608 [+0.1442, +0.1770] | +0.1814 [+0.1658, +0.1984] |
| famcopy | +0.1450 [+0.1268, +0.1642] | +0.1740 [+0.1554, +0.1928] |
| KLaR s42 | +0.1072 [+0.0914, +0.1232] | +0.1021 [+0.0859, +0.1189] |
| **mp_coperturb** | **−0.0644 [−0.0804, −0.0473]** | **−0.0712 [−0.0876, −0.0545]** |
| **rephetio_lr** | **−0.0482 [−0.0637, −0.0314]** | **−0.0707 [−0.0875, −0.0551]** |

FL++ hạ mọi baseline rẻ *và* KLaR với biên rất rộng, nhưng thua hai baseline đường đi. Trung vị lần
trúng đầu: mp_coperturb 4 ứng viên, FL++ 6, pop 24. Đối chứng khớp bậc cũng cùng thứ tự:
mp_coperturb 0.852 [0.836, 0.867] / 0.861 [0.844, 0.877], FL++ 0.820 [0.802, 0.838] /
0.846 [0.828, 0.864], pop 0.714 / 0.726 — tức FL++ **có** học được thứ không phải bậc, chỉ là ít hơn
một bộ đếm đường đi không học.

**Đây chính là baseline mà báo cáo đề xuất #4 gọi là "điều kiện sống còn" và tự nhận là khoảng
trống**: "chiến thắng gene→hợp chất có thể một phần là mẫu đồng-nhiễu 3 bước mà một bộ đếm metapath
sẽ bắt được". Nó bắt được, và nhiều hơn phần "một phần".

## 3. Khoá B — y văn CTD, độc lập. Tiêu chí (b) FAIL

CTD `CTD_chem_gene_ixns.tsv.gz` (bản 2026-11-24), giữ `Homo sapiens` + đúng một hành động
`increases^expression` / `decreases^expression`, bỏ dòng "analog"; gene qua Entrez. Ánh xạ hoá chất
được **1,490/1,524** hợp chất Hetionet (97.8%) — nhưng **không qua InChIKey như PREREG dự định**: cột
đó rỗng ở cả 179,669 dòng của `CTD_chemicals.tsv.gz`, nên 100% ánh xạ là **khớp chuỗi tên/synonym**
(`{'name': 1300, 'synonym': 190}`); xem mục 8.7.
Chỉ **1.4%** cặp CTD đã có trong Hetionet → khoá ngoài gần như rời hẳn khoá trong.
Khoá B-novel: 64,490 cặp / 15,531 gene (CdG), 58,743 cặp / 14,879 gene (CuG). Tỉ lệ trúng khi bốc
bừa: **0.27% / 0.26%** — khớp với con số 0.8% của Gysi và cộng sự cùng bậc độ lớn. (Khoá A, theo
cùng giao thức 1,524 ứng viên: **0.1367% CdG / 0.1169% CuG**, tức ~731 và ~855 lần thử bừa. Con số
0.8% của báo cáo đề xuất tính trên 703 hợp chất và *mọi* cạnh CuG, không áp dụng ở đây.)

P@100 (số dẫn đầu của PREREG) và NNT@100 = 1/P@100:

| model | CdG P@100 | NNT | CuG P@100 | NNT |
|---|---|---|---|---|
| pprrw | **0.0206** | 49 | **0.0156** | 64 |
| ens / ens3 | 0.0207 / 0.0206 | 48 / 49 | 0.0156 / 0.0156 | 64 / 64 |
| ppr | 0.0192 | 52 | 0.0146 | 68 |
| pop | 0.0188 | 53 | 0.0136 | 73 |
| nncopy | 0.0188 | 53 | 0.0136 | 74 |
| mp_coperturb | 0.0183 | 55 | 0.0133 | 75 |
| rephetio_lr | 0.0188 | 53 | 0.0137 | 73 |
| **FL++ s42/43/44** | **0.0161 / 0.0164 / 0.0164** | 61–62 | **0.0124 / 0.0125 / 0.0126** | 80–81 |
| KLaR s42/43/44 | 0.0176 / 0.0176 / 0.0159 | 57–63 | 0.0135 / 0.0133 / 0.0138 | 72–75 |
| text-only | 0.0015 | 658 | 0.0015 | 669 |


Δ P@100 của FL++: **−0.0026 [−0.0027, −0.0025]** so với pop, **−0.0043** so với pprrw,
**−0.0025** so với nncopy, **−0.0020** so với mp_coperturb (CdG; CuG cùng dấu). FL++ chỉ thắng
text-only. Trên MRR filtered thì FL++ nhúc nhích hơn pop (+0.0009 [+0.0005, +0.0013]) nhưng thua
nncopy, ppr, pprrw, ens, ens3, famcopy, mp_*, rephetio_lr, KLaR s42/s43.

> **Cách phát biểu "chỉ thắng text-only".** Không được viết điều này thành "text vô dụng". Hồ sơ
> name-text của **Compound chỉ có đúng cái tên** (trung vị 22 ký tự, 0 trường bổ sung ở 100% node),
> theo một quyết định chống rò rỉ có chủ ý trong
> `plan/quy_trinh_tao_embedding_text_va_graph_chuan_nhat.md` (trường `TARGET` của DrugBank lộ nguyên
> văn 40% cạnh valid/test → cả nhóm bị cấm). Nên cosine gene↔hợp chất không có gì để so. Bằng chứng
> rằng text **có** thông tin: `nncopy` dùng **đúng cùng bảng embedding** đó và đạt 0.090–0.106, gấp
> hơn 20 lần. Mệnh đề đúng là FL++ khai thác text nhiều hơn cách rẻ nhất (+0.157 so với nncopy).
> Xem mục 8.9.

Đối chứng khớp bậc trên khoá B lại kể một chuyện khác và đáng giữ: FL++ 0.584 [0.580, 0.588] /
0.592 [0.588, 0.596] **cao hơn** pop 0.553 / 0.524, nncopy 0.550 / 0.523, mp_coperturb 0.554 / 0.523
— nhưng thấp hơn PPR 0.672 / 0.684 và PPR-rw 0.669 / 0.673. Tức FL++ không chỉ đoán theo bậc, nó chỉ
yếu hơn lan truyền trên đồ thị.

## 4. Độ nhạy: chỉ cặp CTD mà MỌI PMID ≥ 29,300,000 (≈ xuất bản từ 2018, sau Hetionet v1.0)

Đây là biến thể duy nhất trong ba biến thể của PREREG được chạy (lựa chọn của người dùng), và là
biến thể quan trọng nhất: nó biến khoá CTD thành khoá **thật sự tiền cứu**, chặn phản biện "CTD đã
nuôi LINCS/Hetionet". Độ phủ: 26,403 cặp / 12,828 gene (CdG) và 16,638 cặp / 9,851 gene (CuG) —
cả hai đều GO (≥ 300 gene). Tỉ lệ trúng khi bốc bừa tụt còn 0.14% / 0.11%.

| model | CdG P@100 (NNT) | CuG P@100 (NNT) |
|---|---|---|
| ens / ens3 | 0.0143 (70) / 0.0142 (70) | 0.0092 (109) / 0.0091 (110) |
| pprrw | 0.0140 (71) | 0.0089 (113) |
| ppr | 0.0129 (77) | 0.0080 (125) |
| rephetio_lr / pop / nncopy / mp_coperturb | 0.0124 / 0.0123 / 0.0122 / 0.0120 | 0.0066 / 0.0064 / 0.0065 / 0.0065 |
| **FL++ s42/43/44** | **0.0102 / 0.0105 / 0.0101** (96–99) | **0.0058 / 0.0058 / 0.0062** (162–172) |

Phán quyết (b) trên khoá tiền cứu: **FAIL** y như trên khoá đầy đủ (thua pop, nncopy, pprrw,
mp_best, rephetio_lr). Mọi phương pháp đồ thị đều hơn sàng lọc mù 5–9×, nhưng FL++ là phương pháp
đồ thị kém nhất trong bảng.

Và điểm nặng nhất của cả case study nằm ở đối chứng khớp bậc trên khoá tiền cứu CuG:

| model | matched AUROC [CI95], CuG post-2018 |
|---|---|
| ppr | 0.549 [0.542, 0.557] |
| pprrw | 0.539 [0.532, 0.546] |
| ens3 | 0.523 [0.515, 0.530] |
| **flpp_s42 / s43 / s44** | **0.503 [0.496, 0.511] / 0.510 [0.503, 0.518] / 0.489 [0.481, 0.496]** |
| nncopy / mp_coperturb / rephetio_lr / pop | 0.500 / 0.502 / 0.495 / 0.491 |

Khi âm tính được lấy ngay trong **cùng thập phân vị bậc** của hợp chất đúng, FL++ **không phân biệt
được** cặp hoá chất–gene mà y văn hậu-2018 xác nhận với cặp ngẫu nhiên cùng độ phổ biến: CI chứa
0.5. Đây đúng là câu quyết định của Na & Kim ("mọi khoảng tin cậy đều chứa 0.5"), tái hiện trên một
nhiệm vụ khác. Trên CdG post-2018 FL++ đạt 0.525 [0.519, 0.531] — trên ngẫu nhiên nhưng **thấp hơn**
pop 0.581 và nncopy 0.579.

## 5. Phân tầng (hậu nghiệm): ô con "gene chưa có cạnh của chính quan hệ đó" cũng không sống

Cơ chế thắng của `mp_coperturb` đòi gene truy vấn phải có ≥1 cạnh train của đúng quan hệ đó (metapath
gene–hợp chất–gene–hợp chất). Nên lát cắt `rdeg = 0` là nơi baseline thắng không có đường đi nào —
giả thuyết hậu nghiệm hiển nhiên, và nó đúng **một nửa**:

| khoá A, CdG | n gene | FL++ (3 seed) | mp_coperturb | rephetio_lr | nncopy | famcopy | KLaR s42 |
|---|---|---|---|---|---|---|---|
| rdeg = 0 | 110 | 0.163 | 0.073 | 0.134 | 0.150 | **0.164** | 0.128 |
| rdeg = 1–2 | 162 | 0.335 | 0.380 | 0.354 | — | — | — |
| rdeg = 3–9 | 336 | 0.302 | 0.401 | 0.378 | — | — | — |
| rdeg ≥ 10 | 422 | 0.222 | 0.305 | 0.278 | — | — | — |

Metapath sụp từ 0.40 xuống 0.073 đúng như dự đoán — **nhưng chỗ trống đó bị `famcopy` và `nncopy`
chiếm, không phải FL++**. Δ của FL++ so với nncopy là +0.0128 [−0.0433, +0.0700], so với famcopy
−0.0015 [−0.0605, +0.0540], so với rephetio_lr +0.0289 [−0.0214, +0.0837]: mọi CI chứa 0 (n = 110).
Trên CuG (n = 133) FL++ cũng không vượt rephetio_lr và cả ba seed KLaR theo ngưỡng tiền đăng ký.
Trên **khoá B**, cùng lát cắt `rdeg = 0` có n = 12,885 gene (CdG) — đủ lực thống kê — và ở đó FL++
thua 14 trong 15 baseline.

Bảng phán quyết toàn bộ (11 lát cắt × 2 khoá × 2 quan hệ): **không một lát cắt nào** FL++ vượt mọi
baseline với CI loại 0 và cả 3 seed dương. Chi tiết: `out/strata_CdG.md`, `out/strata_CuG.md`.

Vệ sinh theo Cattaneo (phân tầng theo bậc tổng của gene và theo số đáp án) không đổi kết luận: trên
khoá A, `mp_coperturb` + `rephetio_lr` thắng FL++ ở **cả 4 tứ phân vị bậc và cả 3 nhóm số đáp án**.

## 6. Hợp chất lăng nhăng và chồng lấn

Rủi ro #2 của báo cáo đề xuất được xác nhận bằng số. Top-10 của FL++(s42) trên khoá A/CdG bị chi
phối bởi: **Vorinostat (259/1,030 gene), Cerulenin (242), Temsirolimus (230), Vemurafenib (225),
Everolimus (220)**. Bậc train trung vị của hợp chất trong top-10: FL++ 198, pop 207, mp_coperturb
200; đáp án thật có bậc trung vị 170. Nghĩa là **mọi** model đều sàng hợp chất phổ biến, và chỉ đối
chứng khớp bậc (mục 3–4) mới tách được tín hiệu thật — đó là lý do nó phải là cột bắt buộc.

Jaccard top-100, FL++(s42) vs: mp_coperturb 0.560 / 0.521, pprrw 0.536 / 0.538, nncopy 0.542 / 0.530
(CdG / CuG, khoá A). Chồng lấn ~0.5 với mọi baseline nghĩa là **không** có luận điểm "FL++ góp tín
hiệu không trùng lặp" theo khuôn đồng thuận của Gysi. Và đồng thuận đo trực tiếp cũng xác nhận:
`crank` (nncopy+pprrw+rephetio_lr+pop) đạt 0.1352 trên khoá A/CdG, `crank_fl` (thêm FL++) 0.1742 (CuG: 0.1297 và 0.1803) —
cả hai đều **thấp hơn** từng thành viên mạnh nhất (mp_coperturb 0.3036), nên hợp nhất percentile
ngây thơ cũng không cứu được, đúng như cảnh báo "trên Kegg50k ens3 0.455 so với PPR 0.478".

## 7. Ví dụ: quy tắc cố định trước, và nó gần như rỗng

Quy tắc đặt trước: gene mà một đáp án đúng nằm trong **top-10 của cả 3 seed** FL++ *và* không model
nào khác có đáp án đúng nào trong top-30. Quét 15,538 + 14,909 gene × 2 khoá, kết quả: **1 ví dụ
duy nhất** — CCL2 → **Rosuvastatin** (CdG, khoá A/LINCS, FL++ hạng 9/5/4, mp_coperturb 32, mọi
baseline khác >100). Không có ví dụ nào trên khoá y văn. Quy tắc ngược (`mp_coperturb` ≤3 trong khi
FL++ mọi seed >50) cho 5 ví dụ, trong đó 4 trên khoá B.

Bảng "unique finds" đối xứng (model có đáp án trong top-10 của mình, mọi model khác rỗng ở top-30),
cộng cả hai quan hệ:

| model | khoá A | khoá B |
|---|---|---|
| klar_s42 | 2 | 125 |
| flpp_s42 / s43 / s44 | 2 / 3 / 2 | 81 / 62 / 48 |
| ppr | 0 | 65 |
| nncopy / famcopy / text | 1 / 0 / 0 | 19 / 18 / 18 |
| pop, pprrw, ens, ens3, mp_*, rephetio_lr, crank | 0 | 0 |

Đọc đúng bảng này: FL++ **có** tìm được 48–81 cặp mà không model nào khác thấy — nhưng các cặp đó
**không trùng nhau giữa 3 seed** (nên quy tắc 3-seed chỉ còn 1 ví dụ), và KLaR còn nhiều hơn.
Lưu ý số 0 của pop/mp_coperturb/pprrw là hệ quả của việc chúng tương quan cao với nhau, không phải
dấu hiệu chúng vô dụng — chỉ số này trừng phạt model có họ hàng trong bảng.

## 8. Sai lệch so với PREREG, và những gì chưa làm

1. **Hai quy ước hạng.** PREREG nói "rank = 1 + #greater + 0.5·#equal, filtered on train+valid+test"
   mà không nói rõ cách xử lý đồng-đáp-án. Cả hai được báo; bản filtered là bản so được với báo cáo
   cũ, và mọi phán quyết trong mục 2 yêu cầu **cả hai** CI cùng dấu.
2. **Chỉ 1 trong 3 biến thể độ nhạy** được chạy (PMID ≥ 29.3M). "Mọi loài" và "PMID ít thông lượng"
   chưa chạy; dữ liệu đã có sẵn trong `ctd_key.npz` (`*_any_*`, `*_nrow`) nên mỗi biến thể ~80s/quan hệ.
3. **Lát cắt `rdeg` là hậu nghiệm**, chọn sau khi thấy kết quả phẳng. Nó được báo như bằng chứng
   khai phá, và dù sao cũng không đạt.
4. **KLaR chỉ untyped**, không chạy cho biến thể post-2018.
5. Chưa truy ngược từng ví dụ ra PMID của CTD (chỉ còn 1 ví dụ nên giá trị thấp).
6. Nhãn LINCS nhiễu hai chiều: một cạnh CuG/CdG vắng không chứng minh hợp chất không tác động, nên
   P@100 trên khoá A là cận dưới. Nguồn CuG/CdG của Hetionet = LINCS L1000, đã xác minh trong
   `dhimmel/integrate`.
7. **Đường ánh xạ chính của khoá B không hoạt động** (phát hiện 2026-12-03). PREREG: "hoá chất CTD →
   DrugBank qua InChIKey đầy đủ, dự phòng khớp tên". Cột `InChIKey` của `CTD_chemicals.tsv.gz` rỗng
   ở **0/179,669** dòng, nên nhánh đó không khớp được gì và toàn bộ 1,490 ánh xạ là khớp chuỗi tên.
   Không đổi kết luận (mọi mô hình dùng cùng ánh xạ; FL++ thua *mọi* baseline), nhưng khoá B phải
   được mô tả là dựa trên khớp tên. Kiểm chéo được bằng `CasRN` (31.5% dòng có).
8. **Baseline còn thiếu, nhắm đúng ví dụ trưng bày duy nhất: `StemCopy`** (đếm thuốc cùng hậu tố
   USAN/INN trong train nối tới mỗi ứng viên). Cơ chế của CCL2 → Rosuvastatin ở mục 7 đã truy ra
   được và nó là cùng-hậu-tố: graph-text của CCL2 kể `is downregulated by: … Simvastatin …` (cạnh
   train), và trong name-text rosuvastatin có láng giềng Lovastatin 0.990 / Pravastatin 0.989 /
   **Cilastatin 0.988** / Simvastatin 0.985 — Cilastatin không liên quan dược lý, nên độ giống chủ
   yếu là **từ vựng**. `StemCopy` đã được viết cho PrimeKG (MRR 0.044–0.085 so với Pop 0.005–0.011,
   đã dùng để *loại* một phương án) nhưng chưa chạy ở đây; `mp_q_CrC` (cạnh "resembles" = giống cấu
   trúc hoá học, valid MRR 0.054) **không** thay thế được. Cho tới khi chạy, ví dụ ở mục 7 phải được
   đọc là **chưa được loại trừ**.
9. **Audit đầu vào text: không rò rỉ.** FL++ có hai bảng — name-text (nguồn ngoài, không dùng cạnh;
   Gene từ NCBI gene_info trung vị 235 ký tự, Compound chỉ tên 22 ký tự) và graph-text (cạnh train
   diễn giải thành câu, 5 hàng xóm bậc cao nhất mỗi segment, 4 phiên bản `full`/`fold0-2`). Kiểm
   trực tiếp: tên gene đáp án xuất hiện trong graph-text của hợp chất ở **0.1%** cặp **test**
   (1/1500) so với **14.9%** cặp train; với CCL2/Rosuvastatin, không chiều nào chứa tên chiều kia.
   `dump_emb.py` dùng `"full"` + `oof_tables=None`; `EvalContext`: *"the full train graph (never
   valid/test edges)"*. Huấn luyện: `graphtext_version='oof'` stage 1, `'full'` stage 2 — lối tắt
   "tên hàng xóm trong text" có mặt ở stage 2 nhưng chỉ với cạnh train, nên chỉ có thể làm hại.
10. **`cond_pop` cũng đuổi kịp ô `rdeg=0`** (ngoài famcopy 0.164 / nncopy 0.150 đã báo ở mục 5):
    popularity đếm chỉ trên gene train bậc 1–2 đạt 0.162 (CdG) / 0.153 (CuG) so với FL++ 0.165 /
    0.174; ΔMRR +0.004 [−0.055, +0.066] và +0.020 [−0.030, +0.067], seed tệ nhất âm ở CdG. Hub của
    nó khác hub toàn cục (Mebendazole / Homoharringtonine / Varenicline).
11. **Provenance embedding FL++**, không ghi trong ghi chú gốc, đã truy lại bằng so trọng số quan hệ
    (`max|Δw| = 0`): `alt-gate_hybrid_pubmedbert_rich/seed{42,43,44}_iter1b600/best.pt`.
12. **Chưa có trong `scripts/`** — nếu dùng cho bài báo phải đưa vào và chạy lại cùng phần còn lại:
    tỉ lệ nền khoá A (mục 3), `cond_pop` (8.10), kiểm rò rỉ text 0.1%/14.9% và láng giềng name-text
    của rosuvastatin (8.8–8.9), tỉ lệ hub trong top-10 (0.202/0.226 cho FL++ so với sự thật
    0.144/0.154 và pop 0.927/0.954). Và `StemCopy` (8.8) thì chưa chạy, chưa có số nào.

## 9. Hệ quả

- **Ô niche cuối cùng của FL++ không còn.** Hai dòng đầu bảng niche (CuG +0.159, CdG +0.141 so với
  "baseline tốt nhất") chỉ tồn tại vì bảng đó thiếu DWPC. Thêm một metapath không học, chọn trên
  valid, là mất cả hai.
- **Với case study #5**: pilot `disease_protein` phải có **DWPC/metapath đường đi** trong bảng ngay
  từ đầu, không chỉ nncopy/PhenoCopy/sibling-copy. Bài học đã lặp lại hai lần: baseline rẻ nhất mà
  bảng còn thiếu chính là baseline sẽ lật kết luận.
- **Đóng góp phương pháp còn lại là chắc**: `nncopy`, DWPC đồng-nhiễu, và đối chứng khớp bậc — ba
  baseline mà văn liệu time-split/cold-start gần như không báo — lần lượt hạ một model text-fusion
  trên chính ô niche của nó, và một trong ba đưa nó về mức ngẫu nhiên trên khoá tiền cứu.
