# Ô niche cuối cùng của FL++ thuộc về một bộ đếm đường đi không học

**Case study #4 đã chạy xong, và cả hai tiêu chí tiền đăng ký đều thất bại.** Trên khoá nội bộ
(nhãn LINCS, chính lát cắt làm nên hai dòng đầu bảng niche), một **bộ đếm đường đi đồng-nhiễu ba
bước không học** — DWPC `gene → hợp chất → gene → hợp chất`, damping 0.4, chọn trên valid, dựng chỉ
từ cạnh train — đạt MRR 0.3036 trên CdG và 0.3457 trên CuG, so với 0.2306–0.2444 và 0.2615–0.2659
của FL++; biên là **−0.064 [−0.080, −0.047]** và **−0.071 [−0.088, −0.055]**. Một hồi quy logistic
trên 13 đặc trưng DWPC cộng log bậc, fit trên valid, cũng thắng (−0.048 và −0.071). Trên khoá độc
lập — 64,490 cặp hoá chất–gene do người đọc y văn gắn nhãn trong CTD, chỉ 1.4% trùng Hetionet —
FL++ thua **pop, nncopy, PPR, PPR-rw, ens, ens3, famcopy, metapath, rephetio_lr** và KLaR (hai
trong ba seed trên CdG, cả ba trên CuG) ở precision@100, và chỉ thắng text-only. Khi khoá CTD được siết còn các cặp mà **mọi** PMID xuất bản
từ 2018 (sau Hetionet v1.0) để thành một khoá thật sự tiền cứu, kết luận không đổi, và một đối chứng
khớp bậc đưa nó tới chỗ nặng nhất: FL++ đạt AUROC **0.503 [0.496, 0.511]** trên CuG hậu-2018, tức
**không phân biệt được** cặp mà y văn xác nhận với một cặp ngẫu nhiên có cùng độ phổ biến.
Chi tiết, bảng và mã: [cs4_results.md](<../research_notes/Case study thiết thực cho FuseLinker/cs4_results.md>),
[case-study/hetionet_cs4/](../case-study/hetionet_cs4/).

Điều đáng nói nhất không phải FL++ thua, mà là **nó thua đúng baseline mà báo cáo đề xuất case study
này đã tự nhận là "điều kiện sống còn"**: "chiến thắng gene→hợp chất có thể một phần là mẫu đồng-nhiễu
3 bước mà một bộ đếm metapath sẽ bắt được". Bộ đếm đó bắt được, và nhiều hơn "một phần". Hai dòng đầu
của bảng niche (CuG +0.159, CdG +0.141 so với "baseline tốt nhất") tồn tại chỉ vì bảng ấy thiếu DWPC.

## Khoá A: FL++ hạ mọi baseline rẻ và cả KLaR, rồi thua hai bộ đếm đường đi

Dưới giao thức chỉ xếp hạng 1,524 node hợp chất, lọc train+valid+test, quy ước hạng *filtered* tái
lập **đúng từng chữ số** bảng niche cũ (CdG 0.2306 / 0.0653 / 0.0904 cho FL++ s42 / pop / nncopy; CuG
0.2625 / 0.0660 / 0.1039) — sáu số này giờ là `assert` trong mã, nên hai đợt đo chắc chắn nói về cùng
một thứ. FL++ vượt pop +0.19/+0.22, nncopy +0.17/+0.18, PPR-rw +0.16/+0.18, famcopy +0.15/+0.17,
KLaR +0.11/+0.10 — những biên rất rộng, mọi CI loại 0, cả ba seed. Rồi:

| Khoá A, MRR filtered theo cặp | CdG | CuG | trung vị lần trúng đầu |
|---|---|---|---|
| **mp_coperturb** (DWPC 3 bước, không học) | **0.3036** | **0.3457** | 4 ứng viên |
| rephetio_lr (LR trên DWPC + log bậc) | 0.2861 | 0.3389 | 4 |
| FL++ (3 seed) | 0.2306–0.2444 | 0.2615–0.2659 | 6 |
| KLaR (3 seed) | 0.1279–0.1393 | 0.1400–0.1617 | 13–14 |
| ens3 / PPR-rw / nncopy / pop | 0.094 / 0.091 / 0.090 / 0.065 | 0.101 / 0.093 / 0.104 / 0.066 | 19–24 |

Đối chứng khớp bậc xếp cùng thứ tự và nói thêm một điều công bằng với FL++: 0.820 [0.802, 0.838] và
0.846 [0.828, 0.864], cao hơn hẳn pop 0.714 / 0.726, nên **FL++ thật sự học được thứ không phải độ
phổ biến**. Nó chỉ học được ít hơn một công thức đếm đường đi mà ai cũng viết được trong một buổi
chiều, và công thức đó lại dùng đúng cùng một lượng thông tin.

## Khoá B: y văn không xác nhận thứ mà LINCS dạy được

Khoá CTD là phần đóng góp mới mà báo cáo đề xuất yêu cầu, và nó đã làm đúng việc của nó. Ánh xạ
1,490 trên 1,524 hợp chất Hetionet (97.8%); 64,490 cặp CdG và 58,743 cặp CuG; tỉ lệ trúng khi bốc bừa
0.27% và 0.26% — cùng bậc với con số 0.8% của Gysi và cộng sự. (Khoá A, cùng giao thức 1,524 ứng
viên: 0.137% CdG / 0.117% CuG. Con số 0.8% trong báo cáo đề xuất tính trên 703 hợp chất và *mọi*
cạnh CuG nên không áp dụng cho giao thức đã chạy.) Một sai lệch so với tiền đăng ký cần nói rõ: ánh
xạ đó **không đi qua InChIKey** như PREREG dự định — cột ấy rỗng ở cả 179,669 dòng của
`CTD_chemicals.tsv.gz` — nên 100% là khớp chuỗi tên/synonym. Điều này không đổi kết luận (mọi mô
hình dùng cùng ánh xạ, và FL++ thua *mọi* baseline ở đây), nhưng khoá B phải được mô tả là dựa trên
khớp tên, không phải khớp cấu trúc. Số dẫn đầu là precision@100 và số mẫu cần thử NNT = 1/P@100:

| Khoá B | CdG P@100 (NNT) | CuG P@100 (NNT) | Khoá B hậu-2018, CdG (NNT) | CuG (NNT) |
|---|---|---|---|---|
| PPR-rw / ens | 0.0206 (49) / 0.0207 (48) | 0.0156 (64) / 0.0156 (64) | 0.0140 (71) / 0.0143 (70) | 0.0089 (113) / 0.0092 (109) |
| pop / nncopy | 0.0188 (53) / 0.0188 (53) | 0.0136 (74) / 0.0136 (74) | 0.0123 (81) / 0.0122 (82) | 0.0064 (155) / 0.0065 (155) |
| metapath / rephetio_lr | 0.0183 (55) / 0.0188 (53) | 0.0133 (75) / 0.0137 (73) | 0.0120 (83) / 0.0124 (81) | 0.0065 (155) / 0.0066 (152) |
| **FL++ (3 seed)** | **0.0161–0.0164 (61–62)** | **0.0124–0.0126 (80–81)** | **0.0101–0.0105 (96–99)** | **0.0058–0.0062 (162–172)** |
| text-only | 0.0015 (658) | 0.0015 (669) | 0.0010 (980) | 0.0010 (1020) |

Mọi phương pháp đồ thị đều hơn sàng lọc mù 5–9 lần, nên câu chuyện "ưu tiên hoá sàng lọc" là thật —
chỉ không thuộc về FL++, vốn là phương pháp đồ thị kém nhất trong bảng. Khuôn hai khoá của Gysi dự
tính một kết quả đẹp hơn: thứ hạng đảo chiều giữa khoá đồng thuận và khoá thí nghiệm. Ở đây không có
đảo chiều nào để kể; baseline không học thắng ở **cả hai** khoá.

Phần duy nhất FL++ giữ được là nó không chỉ đoán theo bậc: khớp bậc trên khoá B đầy đủ, FL++ đạt
0.584 [0.580, 0.588] và 0.592 [0.588, 0.596], trên pop 0.553 / 0.524 và trên metapath 0.554 / 0.523,
nhưng dưới PPR 0.672 / 0.684. Trên khoá hậu-2018 thì kể cả phần đó cũng tan: CuG 0.503 [0.496, 0.511]
— CI chứa 0.5 — và CdG 0.525 [0.519, 0.531], thấp hơn pop 0.581. Đây đúng là câu quyết định của
Na & Kim, "mọi khoảng tin cậy đều chứa 0.5", tái hiện trên một nhiệm vụ khác và một họ mô hình khác.

## Ô con hậu nghiệm: metapath sụp đúng như dự đoán, nhưng chỗ trống thuộc về famcopy

Metapath đồng-nhiễu đòi gene truy vấn phải có ít nhất một cạnh train của chính quan hệ đó. Nên lát
cắt `rdeg = 0` là nơi nó không có đường đi nào để đếm — một giả thuyết hậu nghiệm hiển nhiên, và nó
đúng một nửa: metapath sụp từ 0.40 xuống **0.073**. Nhưng chỗ trống đó bị **famcopy 0.164** và
**nncopy 0.150** chiếm, trong khi FL++ đạt 0.163 — Δ so với famcopy là −0.0015 [−0.0605, +0.0540],
so với nncopy +0.0128 [−0.0433, +0.0700], so với rephetio_lr +0.0289 [−0.0214, +0.0837]: mọi khoảng
tin cậy chứa 0 với n = 110. Trên khoá y văn, cùng lát cắt có n = 12,885 gene — dư lực thống kê — và
FL++ thua 14 trong 15 baseline.

Quét toàn bộ **11 lát cắt × 2 khoá × 2 quan hệ** (bậc trong quan hệ, tứ phân vị bậc tổng theo vệ
sinh Cattaneo, số đáp án mỗi gene): **không một ô nào** FL++ vượt mọi baseline với CI loại 0 và cả ba
seed dương. Trên khoá A, metapath và rephetio_lr thắng ở cả bốn tứ phân vị bậc và cả ba nhóm số đáp án.

## Ba thứ còn lại, và chúng đều là bằng chứng âm chắc chắn

**Hợp chất lăng nhăng, đã định lượng.** Top-10 của FL++ trên CdG bị chi phối bởi Vorinostat
(259 trên 1,030 gene), Cerulenin (242), Temsirolimus (230). Bậc trung vị của hợp chất trong top-10:
FL++ 198, pop 207, metapath 200; đáp án thật 170. Mọi model đều sàng hợp chất phổ biến, nên đối chứng
khớp bậc không phải một cột phụ mà là cột duy nhất tách được tín hiệu thật.

**Không có "tín hiệu không trùng lặp".** Jaccard top-100 của FL++ với metapath 0.56 / 0.52, với
PPR-rw 0.54, với nncopy 0.54 / 0.53 — chồng lấn khoảng một nửa với *mọi* baseline. Vì vậy khuôn đồng
thuận của Gysi cũng không mở được: đồng thuận percentile `crank` đạt 0.135 và `crank_fl` (có FL++)
0.174 trên khoá A/CdG, cả hai **thấp hơn** thành viên mạnh nhất (metapath 0.304) — đúng như đã thấy
trên Kegg50k, hợp nhất percentile ngây thơ không bắt được baseline tốt nhất.

**Không có ví dụ để kể.** Quy tắc cố định trước: gene mà một đáp án đúng nằm trong top-10 của **cả
ba seed** FL++ và không model nào khác có đáp án nào trong top-30. Quét 30,447 gene × 2 khoá được
**một** ví dụ duy nhất: CCL2 → Rosuvastatin, trên khoá LINCS, không trên khoá y văn. Thước đo đối
xứng cho thấy vì sao: từng seed FL++ *có* 48–81 cặp mà không model nào khác thấy trên khoá B, nhưng
các cặp đó **không trùng nhau giữa ba seed** — và KLaR có 125.

**Và ví dụ duy nhất đó cũng chưa an toàn.** Cơ chế của nó đã truy ra được đến từng bước: graph-text
của CCL2 kể `is downregulated by: Dexamethasone, Simvastatin, Trametinib, …` — Simvastatin là một
cạnh **train**, hợp pháp — và trong không gian name-text, rosuvastatin có láng giềng Lovastatin
0.990 / Pravastatin 0.989 / **Cilastatin 0.988** / Simvastatin 0.985. Chuỗi suy luận "CCL2 đã bị
simvastatin hạ xuống → rosuvastatin ≈ simvastatin" đúng là cơ chế mà một mô hình hợp nhất *nên* có,
nhưng Cilastatin ở hạng ba cho thấy độ giống ấy chủ yếu là **từ vựng** (trong dữ liệu còn có
Nystatin, Pentostatin). Nếu vậy thì baseline đối chiếu đúng là **`StemCopy`** — đếm thuốc cùng hậu
tố USAN/INN nối tới mỗi ứng viên — thứ dự án **đã viết** cho PrimeKG (MRR 0.044–0.085 so với Pop
0.005–0.011, và đã dùng để *loại* một phương án case study) nhưng **chưa chạy trên CuG/CdG**, và
không nằm trong 16 mô hình của bảng. `mp_q_CrC` (cạnh "resembles" của Hetionet = giống *cấu trúc hoá
học*, valid MRR 0.054) không thay thế được, đúng như trường hợp Cilastatin cho thấy. Cho tới khi
chạy, ví dụ này phải được kể là **chưa loại trừ được**, không phải đã chứng minh.

**Hai điều kiểm thêm sau khi đóng phần đo, đều theo hướng bất lợi.** Thứ nhất, ô hậu nghiệm `rdeg=0`
còn bị một baseline thứ ba đuổi kịp ngoài famcopy và nncopy: `cond_pop` — popularity đếm **chỉ trên
gene train bậc 1–2** — đạt 0.162 (CdG) / 0.153 (CuG) so với FL++ 0.165 / 0.174, ΔMRR +0.004 [−0.055,
+0.066] và +0.020 [−0.030, +0.067], seed tệ nhất âm ở CdG. Hub của nó khác hub toàn cục
(Mebendazole / Homoharringtonine / Varenicline thay cho Temsirolimus / Bisacodyl), tức FL++ học được
sự phân biệt đó nhưng một bộ đếm năm dòng cũng học được. Thứ hai, **audit đầu vào text cho kết quả
sạch**: tên gene đáp án chỉ xuất hiện trong graph-text của hợp chất ở 0.1% cặp **test** (so với
14.9% cặp train), `dump_emb.py` dùng phiên bản `"full"` với `oof_tables=None`, và checkpoint sinh ra
embedding đã truy lại được (`alt-gate_hybrid_pubmedbert_rich/seed{42,43,44}_iter1b600`, khớp trọng
số quan hệ tuyệt đối). Nên không có lời giải thích "rò rỉ" nào cho kết quả, theo cả hai chiều.

**Một chỗ phải sửa cách phát biểu.** Câu "FL++ chỉ thắng text-only" ở trên **không** được đọc thành
"text vô dụng". Hồ sơ name-text của Compound chỉ có đúng cái tên (trung vị 22 ký tự, 0 trường bổ
sung ở 100% node) theo một **quyết định chống rò rỉ có chủ ý** — trường `TARGET` của DrugBank lộ
nguyên văn 40% cạnh valid/test nên cả nhóm bị cấm trong
`plan/quy_trinh_tao_embedding_text_va_graph_chuan_nhat.md`. Vậy cosine gene↔hợp chất không có gì để
so, và con số 0.0039/0.0048 là hệ quả của thiết kế dữ liệu. Bằng chứng rằng text **có** thông tin:
`nncopy` dùng *đúng cùng bảng embedding đó* và đạt 0.090–0.106, gấp hơn 20 lần. Mệnh đề đúng — và
vẫn là một điểm cộng thật cho FL++ — là nó khai thác text nhiều hơn cách rẻ nhất: +0.157 so với
nncopy trên khoá A.

## Viết gì, và làm gì tiếp

Khuôn dùng được là **tách bạch năng lực** kiểu Na & Kim, vì nó cho phép công bố một bài mà mô hình
thua ở các ô được định nghĩa trước: ba năng lực đã được đo riêng ở đây — xếp hạng trên nhãn thí
nghiệm (FL++ đứng thứ ba, sau hai bộ đếm đường đi), xếp hạng trên y văn (kém nhất trong các phương
pháp đồ thị), và phân tách ở mức khớp bậc trên khoá tiền cứu (ngẫu nhiên). Khuôn đồng thuận của Gysi
và khuôn "khoá khó hơn" của Dyport đều **không** dùng được, và lý do đã đo được chứ không phải phỏng
đoán: chồng lấn top-100 quá cao cho khuôn thứ nhất, và FL++ không có ô nào nó xếp cao hơn baseline
cho khuôn thứ hai.

Đóng góp còn lại là đóng góp phương pháp, và nó mạnh hơn bất kỳ con số MRR nào: **nncopy, DWPC
đồng-nhiễu, và đối chứng âm khớp bậc** — ba baseline mà văn liệu time-split/cold-start gần như không
báo cáo — lần lượt hạ một mô hình hợp nhất text trên chính ô niche cuối cùng của nó, và cái thứ ba
đưa nó về mức ngẫu nhiên trên khoá tiền cứu. Dự án này đã bị cùng một cú đánh ba lần: nncopy ở case
study #1, DWPC ở đây. Công bố chính xác cú đánh đó, kèm số và kèm mã, là kết quả thật của #4.

Việc phải làm trước khi viết bất kỳ dòng nào về #4: **chạy `StemCopy` trên CuG/CdG**, cộng một bản
"name-NN copy phía hợp chất" (cho gene g, lấy các hợp chất train của g rồi đề xuất các hợp chất có
name-text gần chúng). Chỉ inference, không train lại. Nếu một trong hai đưa Rosuvastatin vào top-10
của CCL2 thì ví dụ trưng bày duy nhất cũng mất, và mục "Không có ví dụ để kể" phải viết lại thành
"không có ví dụ nào".

Hệ quả trực tiếp cho **case study #5**: pilot `disease_protein` phải có **DWPC/metapath** trong bảng
ngay từ đầu, cạnh nncopy, sibling-copy và PhenoCopy. Bài học đã lặp lại hai lần không sai lần nào:
baseline rẻ nhất mà bảng còn thiếu chính là baseline sẽ lật kết luận.

Việc còn lại của #4 nếu muốn đóng kín hoàn toàn (mỗi mục dưới một giờ máy): hai biến thể độ nhạy CTD
còn lại (mọi loài; chỉ PMID ít thông lượng — dữ liệu đã nằm trong `ctd_key.npz`), và KLaR cho biến
thể hậu-2018. Không mục nào có khả năng đổi phán quyết.
