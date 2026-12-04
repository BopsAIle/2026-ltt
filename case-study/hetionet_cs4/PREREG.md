# Case study #4 — Đăng ký trước (viết 2026-12-02, TRƯỚC khi xem bất kỳ kết quả nào trên khoá CTD)

Câu hỏi người dùng: "Gene X đang tăng (hoặc giảm) biểu hiện. Trong ~1,550 hợp chất của Hetionet, nên thử hợp chất nào trước để đảo ngược nó?"
Truy vấn = gene (đã thấy trong train), đáp án = hợp chất. Quan hệ: CdG (hợp chất làm GIẢM biểu hiện gene, câu hỏi chính) và CuG (làm TĂNG).

## Dữ liệu
- Đồ thị: FuseLinker2026/fuselinker/hetionet_aligned (train/valid/test có sẵn). Nguồn CuG/CdG trong Hetionet = LINCS L1000
  (đã xác minh trong dhimmel/integrate/integrate.ipynb, mục "LINCS L1000 relationships").
- Khoá A (nội bộ, LINCS): cạnh test CuG/CdG. Ứng viên lọc bỏ cạnh train+valid đã biết.
- Khoá B (độc lập, y văn): CTD CTD_chem_gene_ixns.tsv.gz (report 2026-11-24). Giữ dòng Organism = Homo sapiens,
  InteractionActions đúng một hành động "increases^expression" (→ CuG) hoặc "decreases^expression" (→ CdG),
  bỏ dòng có "analog" trong Interaction. Hoá chất CTD → DrugBank qua InChIKey đầy đủ (CTD_chemicals.tsv.gz ↔
  raw/drugbank_dhimmel/drugbank.tsv), dự phòng khớp tên chính xác (không phân biệt hoa thường). Gene: NCBI GeneID = Entrez của Hetionet.
  Khoá B-novel (chính): cặp CTD (c, g) theo đúng chiều mà Hetionet KHÔNG có cạnh (c, r, g) ở train/valid/test;
  ứng viên = mọi Compound trừ các hợp chất Hetionet đã biết với (g, r) ở bất kỳ split nào.
  Gene đánh giá = gene có train degree > 0 và ≥ 1 đáp án B-novel.
- Độ nhạy (báo cáo, không dùng cho tiêu chí): mọi loài; chỉ PMID "ít thông lượng" (PMID góp < 200 dòng trong file CTD);
  chỉ cặp có mọi PMID ≥ 29,300,000 (~xuất bản từ 2018, sau Hetionet v1.0).

## Phương pháp so sánh (giao thức tc: chỉ xếp hạng node Compound)
FL++ (PubMedBERT rich, 3 seed 42/43/44, embedding đã dump trong research_notes/.../data_niche/emb_hetionet_s*.pt);
Pop; nncopy (10 node gần tên); PPR; PPR-rw; ens; ens3 (như slice_scorer.py); text-only (cosine hồ sơ);
famcopy (hợp chất tác động cùng chiều lên gene cùng họ HGNC / gốc ký hiệu ≥3 chữ);
metapath DWPC (damping 0.4) — chọn metapath đơn tốt nhất trên VALID; rephetio_lr = hồi quy logistic trên các DWPC
+ log bậc, fit trên cạnh VALID; KLaR (PubMedBERT, 3 seed) nếu nạp được checkpoint.
Đồng thuận CRank = trung bình percentile của {nncopy, pprrw, rephetio_lr, pop}, có và không có FL++.

## Thước đo
Khoá A: MRR theo query (như các báo cáo trước) + theo gene: P@10, P@100, rank lần trúng đầu, AP.
Khoá B: theo gene: P@20, P@100 (chính), NNT@100 = 1/P@100, rank lần trúng đầu, AP, AUROC khớp bậc
(âm tính lấy trong cùng thập phân vị bậc-r của hợp chất). Tỉ lệ nền = trung bình |đáp án|/|ứng viên|.
CI 95%: bootstrap theo gene (2,000 lần), so sánh ghép cặp.

## Go / no-go
Khoá B phải có ≥ 300 gene (cho mỗi quan hệ) có ≥ 1 đáp án B-novel. Nếu không: dừng khoá B, báo cáo độ phủ.

## Tiêu chí thành công (cố định)
(a) Khoá A: FL++ có ΔMRR > 0 so với MỌI baseline ở trên (kể cả metapath tốt nhất, rephetio_lr và KLaR),
    CI theo gene không chứa 0, ở cả 3 seed, cho cả CuG và CdG.
(b) Khoá B-novel: P@100 của FL++ > Pop, nncopy, PPR-rw, metapath tốt nhất, rephetio_lr, CI không chứa 0,
    ở cả 3 seed, cho CdG (câu hỏi chính); CuG báo cáo cùng tiêu chí.
Diễn giải: (a)+(b) đạt → case study thành công. (a) đạt, (b) không → khuôn hai khoá (Gysi 2021):
FL++ học tốt điều LINCS đo, không tốt hơn điều y văn xác nhận. (a) không đạt → mất ô niche cuối, chuyển dạng benchmark âm.
Bổ sung (không phải tiêu chí): CRank có FL++ vs không có FL++ trên khoá B (giá trị bổ sung).

---

# KẾT QUẢ (ghi 2026-12-03, sau khi đóng kín phần đo — phần tiền đăng ký ở trên không sửa một chữ)

**(a) FAIL** (cả CdG và CuG): FL++ thua `mp_coperturb` (DWPC 3 bước, không học, chọn trên valid)
−0.064 [−0.080, −0.047] và −0.071 [−0.088, −0.055] trên MRR filtered theo gene, và thua
`rephetio_lr` −0.048 và −0.071. FL++ thắng mọi baseline còn lại, kể cả KLaR, với biên rộng.

**(b) FAIL** (cả CdG và CuG, cả khoá B đầy đủ lẫn khoá hậu-2018): P@100 của FL++ thấp hơn pop,
nncopy, PPR-rw, mp_best và rephetio_lr. FL++ chỉ thắng text-only.

Diễn giải theo chính PREREG: "(a) không đạt → mất ô niche cuối, chuyển dạng benchmark âm." Đó là
kết luận được áp dụng.

Bổ sung ngoài tiêu chí:
- Khoá độ nhạy đã chạy: **chỉ PMID ≥ 29,300,000** (GO: 12,828 gene CdG / 9,851 gene CuG). Hai biến
  thể còn lại (mọi loài; PMID ít thông lượng) **chưa chạy**.
- Đối chứng khớp bậc trên khoá hậu-2018 CuG: FL++ 0.503 [0.496, 0.511] — **CI chứa 0.5**.
- Lát cắt hậu nghiệm `rdeg = 0` (nơi metapath không có đường đi): metapath sụp còn 0.073 nhưng
  famcopy 0.164 và nncopy 0.150 ngang FL++ 0.163, mọi CI chứa 0 (n = 110).
- Đồng thuận CRank có/không có FL++: 0.174 vs 0.135 trên khoá A/CdG, cả hai thấp hơn thành viên
  mạnh nhất (0.304) → giá trị bổ sung của FL++ không đủ để dựng khuôn đồng thuận.

Tường thuật đầy đủ: `research_notes/Case study thiết thực cho FuseLinker/cs4_results.md`;
báo cáo: `reports/Case study #4 — kết quả.md`; bản giải thích cho người ngoài ngành:
`reports/Case study #4 — giải thích cho người ngoài ngành.md`.

---

# SAI LỆCH SO VỚI TIỀN ĐĂNG KÝ (ghi 2026-12-03, sau audit)

Ghi lại để người đọc đối chiếu PREREG với code không phải tự tìm ra.

1. **Đường ánh xạ chính không hoạt động.** Phần "Dữ liệu" ở trên viết: *"Hoá chất CTD → DrugBank qua
   InChIKey đầy đủ … dự phòng khớp tên chính xác"*. Thực tế cột `InChIKey` trong
   `CTD_chemicals.tsv.gz` (bản 2026-11-24) **rỗng ở cả 179,669 dòng**, nên nhánh InChIKey của
   `s1_map_ctd.py` chạy đúng nhưng không khớp được gì: **100% của 1,490/1,524 hợp chất (97.8%) được
   ánh xạ bằng khớp chuỗi tên/synonym** (`{'name': 1300, 'synonym': 190}`). Không đổi kết luận — mọi
   mô hình dùng cùng một ánh xạ, và FL++ thua *mọi* baseline trên khoá B — nhưng phải nói rõ rằng
   khoá B dựa trên khớp tên, không phải khớp cấu trúc. Kiểm chéo khả thi: cột `CasRN` (31.5% dòng có)
   hoặc `PubChemCID` (7.2%).

2. **Tỉ lệ nền của khoá A chưa được báo.** Thước đo ở trên đòi "tỉ lệ nền = trung bình
   |đáp án|/|ứng viên|" và chỉ khoá B được báo (0.27% / 0.26%). Khoá A, theo đúng giao thức đã chạy
   (1,524 ứng viên, chỉ cạnh test): **CdG 0.1367% (2.05 đáp án/gene) và CuG 0.1169% (1.76/gene)**,
   tức bốc bừa phải thử ~731 và ~855 hợp chất. Con số **0.8%** trong báo cáo đề xuất
   (`reports/Case study thiết thực cho FuseLinker.md`) được tính trên 703 hợp chất và *mọi* cạnh
   CuG, nên **không áp dụng cho giao thức này**.

3. **Checkpoint sinh ra embedding FL++ không được ghi trong ghi chú gốc.** Đã truy lại bằng so trọng
   số quan hệ (`max|Δw| = 0`): `alt-gate_hybrid_pubmedbert_rich/seed{42,43,44}_iter1b600/best.pt`.

# BASELINE CÒN THIẾU (phát hiện sau khi đóng phần đo; không thuộc tiêu chí)

1. **`StemCopy`** — đếm các thuốc cùng hậu tố USAN/INN trong train nối tới mỗi ứng viên. Đã được
   viết cho PrimeKG (đạt MRR 0.044–0.085 so với Pop 0.005–0.011, và đã dùng để *loại* một phương án
   case study), nhưng **chưa chạy trên CuG/CdG**. Lý do nó quan trọng: cơ chế của ví dụ trưng bày
   duy nhất (CCL2 → Rosuvastatin) đã truy ra được và nó là **cùng-hậu-tố**: graph-text của CCL2 kể
   `is downregulated by: … Simvastatin …` (cạnh train) và trong name-text, rosuvastatin có láng giềng
   Lovastatin 0.990 / Pravastatin 0.989 / **Cilastatin 0.988** / Simvastatin 0.985 — Cilastatin
   không liên quan dược lý, nên độ giống chủ yếu là từ vựng. `mp_q_CrC` (cạnh "resembles" của
   Hetionet = giống cấu trúc hoá học, valid MRR 0.054) **không** thay thế được baseline này.

2. **`cond_pop`** — popularity đếm chỉ trên các gene train bậc 1–2. Trên lát cắt hậu nghiệm `rdeg=0`
   nó đạt MRR 0.162 (CdG) / 0.153 (CuG) so với FL++ 0.165 / 0.174; ΔMRR +0.004 [−0.055, +0.066] và
   +0.020 [−0.030, +0.067], seed tệ nhất âm ở CdG. Tức ô này cũng bị một quy tắc năm dòng đuổi kịp,
   độc lập với famcopy 0.164 / nncopy 0.150 đã báo ở trên. Hub của nó khác hub toàn cục
   (Mebendazole / Homoharringtonine / Varenicline, không phải Temsirolimus / Bisacodyl).

# AUDIT ĐẦU VÀO TEXT (2026-12-03): KHÔNG RÒ RỈ

FL++ có hai bảng text. **name-text** (`fp_name_rich_pubmedbert_768.npy`) không dùng cạnh đồ thị theo
quy chuẩn; Gene lấy từ NCBI gene_info (trung vị 235 ký tự, 3–4 trường), **Compound chỉ có tên**
(trung vị 22 ký tự, 0 trường ở 100% node) — đây là **quyết định chống rò rỉ có chủ ý** ghi trong
`plan/quy_trinh_tao_embedding_text_va_graph_chuan_nhat.md`: trường `TARGET` của DrugBank lộ nguyên
văn 40% cạnh valid/test nên cả nhóm trường bị cấm. **graph-text** diễn giải cạnh train thành câu,
mỗi segment kể 5 hàng xóm bậc cao nhất.

Kiểm trực tiếp: tên gene đáp án xuất hiện trong graph-text của hợp chất ở **0.1%** cặp **test**
(1/1500) so với **14.9%** cặp train. Với ví dụ CCL2/Rosuvastatin, `'CCL2'` không có trong text của
Rosuvastatin và ngược lại; cạnh nằm ở test. `dump_emb.py` dùng phiên bản `"full"` với
`oof_tables=None`; docstring của `EvalContext`: *"the full train graph (never valid/test edges)"*.

**Hệ quả cho cách phát biểu:** con số text-only 0.0039 / 0.0048 **không** chứng minh "text vô dụng";
nó chứng minh phía đáp án không có text để so. `nncopy` dùng **đúng cùng bảng embedding đó** và đạt
0.090–0.106, gấp hơn 20 lần. Mệnh đề đúng là FL++ khai thác text nhiều hơn cách rẻ nhất (+0.157 so
với nncopy), không phải rằng nó là thứ duy nhất dùng được text.
