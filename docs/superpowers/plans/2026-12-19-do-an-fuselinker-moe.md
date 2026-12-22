# Bản đồ án FuseLinker-MoE — Kế hoạch thi công

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Dựng `paper/fuselinker_moe_thesis/main.pdf` — bản đồ án tốt nghiệp tiếng Việt một cột cho kiến trúc FuseLinker-MoE, 8 chương + 3 phụ lục, mọi số liệu truy được về bài báo FL-MoE.

**Architecture:** Một thư mục LaTeX độc lập, `main.tex` chỉ gồm `\input`; mỗi chương một file để biên dịch và sửa riêng. Preamble chép từ bài báo FL-MoE (bỏ phần hai cột) nên các hình TikZ/pgfplots chép sang chạy được nguyên vẹn. Một script Python kiểm tra mọi số thập phân trong đồ án có xuất hiện ở nguồn gốc hay không — đó là "bài kiểm thử" của dự án này.

**Tech Stack:** XeLaTeX (TeX Gyre Termes/Heros, fontspec, unicode-math), TikZ + pgfplots 1.17, tcolorbox, booktabs/tabularx/longtable, hyperref; Python 3 cho script kiểm tra.

**Spec:** `docs/superpowers/specs/2026-12-19-do-an-fuselinker-moe-design.md`

## Global Constraints

- Thư mục đích: `paper/fuselinker_moe_thesis/`. **Chỉ đọc** `paper/fuselinker_moe_vi/`, `fuselinker_moe/`, `fuselinker_v2/`, `prismlink_lite/`.
- Biên dịch: `cd paper/fuselinker_moe_thesis && xelatex -interaction=nonstopmode -halt-on-error main.tex` (chạy 3 lượt để ổn định mục lục/tham chiếu).
- Lớp tài liệu: `\documentclass[12pt,a4paper,oneside]{report}`; lề `top=2.5cm,bottom=2.5cm,left=3.0cm,right=2.0cm` (chừa gáy đóng quyển); `\linespread{1.15}`.
- Tên tiếng Việt cho float: `\renewcommand{\figurename}{Hình}`, `\tablename` → `Bảng`, `\chaptername` → `Chương`, `\appendixname` → `Phụ lục`, `\refname`/`\bibname` → `Tài liệu tham khảo`, `\contentsname` → `Mục lục`, `\listfigurename` → `Danh mục hình vẽ`, `\listtablename` → `Danh mục bảng biểu`.
- Số thập phân viết kiểu Việt: `0{,}6009` (không dùng dấu chấm), giống bài báo.
- Lệnh viết tắt chép nguyên từ bài báo: `\FLmoe`, `\Etr`, `\Eva`, `\Ete`, `\V`, `\R`, `\degtr`, `\cs`, `\best`.
- Không có `figure*`/`table*` (một cột): mọi float hai cột của bài báo đổi thành `figure`/`table`.
- Thông tin định danh để nguyên placeholder dạng `[Tên trường Đại học – PLACEHOLDER]`.
- **Không chạy `git commit`** trong toàn bộ kế hoạch này; chủ dự án sẽ quyết định việc đưa vào git sau.
- Không đưa PrismLink-Lite (`prismlink_lite/`, lượt `_lite1`/`_lite2`) vào bất kỳ chương nào.

## Review Focus

1. **Số bịa.** Một con số không có trong bài báo FL-MoE, báo cáo MoE hay `results_*.jsonl` → Task 3 dựng `tools/check_numbers.py`, mọi task sau đều chạy nó.
2. **Nhầm số PrismLink/FL++ v2 thành FL-MoE.** `0{,}5954` (KEGG), `0{,}3529` (PrimeKG), `0{,}1196` (Hetionet), `0{,}0945` (SuppKG) là số của PrismLink; chỉ được xuất hiện khi đang nói về PrismLink/FL++ v2 → Task 3 thêm chế độ cảnh báo theo ngữ cảnh dòng.
3. **Tham chiếu hỏng.** `??` trong PDF do `\ref` tới nhãn chưa có, hoặc nhãn trùng giữa các chương → Task 12 soi `main.log` tìm `Reference .* undefined` và `multiply-defined`.
4. **Hình hai cột vỡ khi sang một cột.** `groupplot` 4-by-1 và TikZ kiến trúc rộng 14 cm tràn lề → Task 7–10 dựng ảnh từng trang hình và nhìn trực tiếp.
5. **Lỗi font tiếng Việt / tràn lề.** Ký tự thiếu glyph hoặc `Overfull \hbox` lớn ở bảng rộng → Task 1 chốt font, Task 12 soi log `Missing character` và `Overfull` > 20 pt.

---

### Task 1: Khung tài liệu và hai trang bìa

**Files:**
- Create: `paper/fuselinker_moe_thesis/main.tex`, `preamble.tex`, `build.sh`, `.gitignore`
- Create: `frontmatter/01_bia1.tex`, `frontmatter/02_bia2.tex`
- Nguồn tham chiếu: `paper/fuselinker_moe_vi/main.tex` (preamble), `/tmp/claude-1007/s/087598042400/scratchpad/ref/ref.txt` dòng 1–40 (nội dung bìa)

**Interfaces:**
- Produces: `main.tex` với thứ tự `\input` cố định cho mọi task sau: frontmatter 01→08, `\tableofcontents`, `\listoffigures`, `\listoftables`, chapters 00→08, bibliography, `\appendix` + A/B/C.
- Produces: `preamble.tex` định nghĩa `\FLmoe`, `\cs`, `\Etr`, `\Eva`, `\Ete`, `\V`, `\R`, `\degtr`, môi trường `keybox`/`notebox`, màu `accent/accentlight/flpp/klar/pop/ppr/okgreen/boxgray/rowgray`, `\newtheorem{proposition}{Mệnh đề}`, `\newtheorem{definition}{Định nghĩa}`.
- Produces: `build.sh` — chạy `xelatex` 3 lượt, trả mã lỗi khác 0 nếu lượt nào hỏng.

- [ ] **Step 1: Chép preamble bài báo và bỏ phần hai cột**

Chép `\usepackage` + định nghĩa màu/tcolorbox/titlesec/lệnh viết tắt từ `paper/fuselinker_moe_vi/main.tex` vào `preamble.tex`. Bỏ `twocolumn`, `columnsep`, `\dbltopfraction`, `\dblfloatsep`, `\dbltextfloatsep`, `fancyhdr` kiểu bài báo. Thêm `geometry` theo Global Constraints, `\usepackage{longtable,pdflscape,setspace}`, và `titlesec` cho `\chapter` (số chương lớn màu `accent`, tên chương sans-serif).

- [ ] **Step 2: Viết `main.tex` với toàn bộ `\input` và các file chương rỗng**

Tạo mọi file chương/phụ lục/frontmatter còn lại ở dạng rỗng (một dòng ghi chú `% TODO Task N`) để `main.tex` biên dịch được ngay từ bây giờ. Đánh số trang: frontmatter La Mã (`\pagenumbering{roman}`), từ Mở đầu trở đi Ả Rập.

- [ ] **Step 3: Viết hai trang bìa**

`01_bia1.tex` (bìa chính) và `02_bia2.tex` (bìa phụ) theo bố cục bản mẫu: cơ quan chủ quản → trường → khoa → "KHÓA LUẬN TỐT NGHIỆP / LUẬN VĂN THẠC SĨ" → ngành/mã số → tên đề tài in hoa → người thực hiện/MSSV/GVHD/khóa → địa danh, năm 2026. Tên đề tài: **"FUSELINKER-MOE: KIẾN TRÚC HỖN HỢP CHUYÊN GIA TINH GỌN CHO DỰ ĐOÁN LIÊN KẾT TRÊN ĐỒ THỊ TRI THỨC Y SINH"**. Bìa phụ thêm Phản biện 1/2 và Hội đồng chấm. Dùng `titlepage`, không đánh số trang.

- [ ] **Step 4: Biên dịch kiểm tra**

Run: `cd paper/fuselinker_moe_thesis && bash build.sh`
Expected: mã thoát 0, sinh `main.pdf` 2 trang bìa + các trang rỗng, `main.log` không có dòng `Missing character`.

- [ ] **Step 5: Nhìn trang bìa**

Run: `gs -q -dNOPAUSE -dBATCH -sDEVICE=png16m -r60 -dFirstPage=1 -dLastPage=2 -o /tmp/claude-1007/s/087598042400/scratchpad/t1_%d.png paper/fuselinker_moe_thesis/main.pdf`
Expected: dấu tiếng Việt hiện đủ, tên đề tài không tràn lề, không có hộp đen thiếu glyph.

---

### Task 2: Lời cam đoan, lời cảm ơn, tóm tắt, abstract, hai danh mục thủ công

**Files:**
- Create: `frontmatter/03_camdoan.tex`, `04_camon.tex`, `05_tomtat.tex`, `06_abstract.tex`, `07_viettat.tex`, `08_kyhieu.tex`

**Interfaces:**
- Consumes: `main.tex`, `preamble.tex` từ Task 1.
- Produces: các ký hiệu toán học được chốt ở `08_kyhieu.tex` phải dùng nhất quán ở Chương 4: $H_{\mathrm{sem}}, H_{\mathrm{cold}}, H^{\mathrm{rot}}_{\mathrm{full}}, E_{\mathrm{rot}}, \gamma_v, z_v, \pi, \pi_{\min}, \beta, S_{\mathrm{text}}, P_{\mathrm{type}}, \tilde{A}^r_{vu}, f_c, w_{q_r,c}, c_1\ldots c_4, c_{2q}, c_{2a}$.

- [ ] **Step 1: Lời cam đoan và lời cảm ơn**

Cam đoan: nêu tên đề tài, khẳng định số liệu xuất phát từ `fuselinker_moe/`, `fuselinker_plus/`, `baselines_kge/`, `case-study/` và nhật ký huấn luyện; liệt kê thẳng các hạn chế đã báo cáo trung thực (C2 chưa đạt chặt, $c_{2a}$ thấp trên Hetionet/SuppKG, ngân sách ngắn PrimeKG, router cố định ngang router học trên Hetionet). Cảm ơn: GVHD, khoa, các nhóm công bố FuseLinker/KLaR/KEGG50k/Hetionet/SuppKG/PrimeKG/PubMedBERT, gia đình.

- [ ] **Step 2: Tóm tắt tiếng Việt theo thể thức đồ án**

Bốn đoạn có nhãn in đậm **Mục tiêu / Phương pháp / Kết quả / Kết luận**, kết bằng dòng *Từ khóa*. Các số bắt buộc có mặt: tham số `9{,}32`–`34{,}05` triệu; MRR `0{,}6009\pm0{,}0009` (KEGG50k), `0{,}1207\pm0{,}0016` (Hetionet), `0{,}1055\pm0{,}0004` (SuppKG), `0{,}2928`–`0{,}3037` (PrimeKG 1 200 bước) và `0{,}2711`–`0{,}2820` (600 bước); 12/12 tổ hợp; $\mathrm{AUC}_{\mathrm{rank}}$ `0{,}99494 / 0{,}95140 / 0{,}96862 / 0{,}99626`; cắt tham số `48{,}7`–`75{,}1\%`. Từ khóa: đồ thị tri thức y sinh, dự đoán liên kết, hỗn hợp chuyên gia, khởi đầu lạnh, xếp hạng toàn bộ có lọc, dự đoán chọn lọc.

- [ ] **Step 3: Abstract**

Bản dịch sát của Step 2, cùng bốn nhãn **Objective / Methods / Results / Conclusion** và *Keywords*.

- [ ] **Step 4: Danh mục chữ viết tắt và danh mục ký hiệu**

`longtable` 3 cột (Chữ viết tắt | Tiếng Anh đầy đủ | Giải nghĩa tiếng Việt) và 2 cột (Ký hiệu | Ý nghĩa). Viết tắt bắt buộc có: AURC, AUROC, BDD, CE, CI, ComplEx, CSR, DWPC, GELU, GEMM, GNN, Hits@K, KEGG, KG/BioKG, KGE, KL, KLaR, LN, LOO, MoE, MR, MRR, MSP, OOF, PPR, PLM/LLM, PR-AUC, PubMedBERT, R-GCN, RotatE, ROC. Ký hiệu lấy đúng danh sách ở Interfaces.

- [ ] **Step 5: Biên dịch và kiểm tra thứ tự trang**

Run: `cd paper/fuselinker_moe_thesis && bash build.sh && pdfinfo main.pdf | grep Pages`
Expected: mã thoát 0; thứ tự bìa → cam đoan → cảm ơn → tóm tắt → abstract → mục lục → danh mục hình → danh mục bảng → viết tắt → ký hiệu, đánh số La Mã.

---

### Task 3: Script kiểm tra số liệu và phần Mở đầu

**Files:**
- Create: `paper/fuselinker_moe_thesis/tools/check_numbers.py`
- Create: `chapters/00_modau.tex`

**Interfaces:**
- Produces: `python3 tools/check_numbers.py [file.tex ...]` — không tham số thì quét mọi `.tex` trong `chapters/`, `frontmatter/`, `appendix/`. In báo cáo và trả mã thoát 1 nếu có số không truy được nguồn hoặc có số của PrismLink bị gán cho FL-MoE. Mọi task sau gọi nó.

- [ ] **Step 1: Viết `check_numbers.py`**

Hành vi: (a) trích mọi số dạng `N{,}DDDD`, `N{,}DD` và số nguyên ≥ 1 000 viết `1\,234` từ các file được quét; (b) dựng tập nguồn bằng cách trích cùng kiểu số từ `paper/fuselinker_moe_vi/sections/*.tex`, `fuselinker_moe/BAO_CAO_FUSELINKER_MOE.md` (chuyển `0.6009` → `0{,}6009` khi so) và mọi giá trị số trong `fuselinker_moe/results/results_*.jsonl` làm tròn 4 chữ số; (c) in các số có trong đồ án mà không có trong tập nguồn, kèm tên file và số dòng; (d) với 4 giá trị PrismLink `0{,}5954`, `0{,}3529`, `0{,}1196`, `0{,}0945`, cảnh báo nếu dòng chứa chúng **không** chứa một trong các chuỗi `PrismLink`, `FL++`, `v2`, `tiền nhiệm`; (e) mã thoát 1 khi có mục ở (c) hoặc (d). Cho phép danh sách miễn trừ trong `tools/allow_numbers.txt` (mỗi dòng một số + lý do) cho các số thể thức như năm, số trang, kích thước font.

- [ ] **Step 2: Chạy script trên các file đã có để xác nhận nó bắt được lỗi**

Run: `cd paper/fuselinker_moe_thesis && printf '0{,}9999 là số bịa\\n' > /tmp/claude-1007/s/087598042400/scratchpad/fake.tex && python3 tools/check_numbers.py /tmp/claude-1007/s/087598042400/scratchpad/fake.tex; echo "exit=$?"`
Expected: báo `0{,}9999` không truy được nguồn, `exit=1`.

- [ ] **Step 3: Chạy script trên `frontmatter/05_tomtat.tex` của Task 2**

Run: `cd paper/fuselinker_moe_thesis && python3 tools/check_numbers.py frontmatter/05_tomtat.tex; echo "exit=$?"`
Expected: `exit=0`. Nếu không, sửa số trong tóm tắt cho khớp nguồn (không sửa script để chiều lòng số sai).

- [ ] **Step 4: Viết phần Mở đầu**

Năm mục, không đánh số chương: (1) Tính cấp thiết và bối cảnh — ba đặc thù KG y sinh, ba dòng tiếp cận, và vấn đề độ phức tạp kiến trúc của thế hệ lai; (2) Mục tiêu, bốn câu hỏi nghiên cứu **Q1** khoảng cách tới Pop và 10 KGE/GNN khi xếp hạng toàn bộ, **Q2** khai thác văn bản láng giềng 1-hop mà không tạo lối tắt, **Q3** kiến trúc MoE ba chuyên gia tinh gọn có thay được kiến trúc chồng ghép bốn giai đoạn không và từng chuyên gia đóng góp bao nhiêu, **Q4** mô hình có tin cậy khi phải *từ chối trả lời* (AURC) và có giá trị ngoài phân chia ngẫu nhiên không; (3) Đối tượng và phương pháp; (4) Năm đóng góp (lấy ý từ `01_intro.tex` + Chương 3 của spec, thêm đóng góp về dự đoán chọn lọc); (5) Bố cục 8 chương. Nguồn: ref.txt phần "Mở đầu", `01_intro.tex`.

- [ ] **Step 5: Biên dịch và kiểm số**

Run: `cd paper/fuselinker_moe_thesis && bash build.sh && python3 tools/check_numbers.py; echo "exit=$?"`
Expected: build mã thoát 0, `exit=0`.

---

### Task 4: Chương 1 — Tổng quan bài toán và các công trình liên quan

**Files:**
- Create: `chapters/01_tongquan.tex`
- Nguồn: ref.txt ch.1 (dòng ~593–840), `02_related.tex`, `01_intro.tex`, `04_experiments.tex` (định nghĩa AUC/AURC)

**Interfaces:**
- Produces: `\label{ch:tongquan}`, `\label{def:kg}` (Định nghĩa 1.1), `\label{tab:slices}`, `\label{fig:slices}`, `\label{tab:compare_works}` — Chương 4–6 tham chiếu tới.

- [ ] **Step 1: Viết mục 1.1–1.2 (bài toán và giao thức)**

1.1 KG y sinh, Định nghĩa 1.1 bộ năm $G=(\V,\R,\mathcal{E},\mathcal{T},\tau)$, ba đặc thù cấu trúc (đuôi dài; Hetionet ba quan hệ gen–gen `84{,}4\%` còn điều trị `0{,}2\%`; đồ thị mở theo thời gian). 1.2 phân chia dữ liệu, hàm điểm, so sánh xếp hạng lọc theo mẫu âm với xếp hạng toàn bộ có lọc (công thức hạng + MRR/Hits@K/MR), baseline Pop, bốn lát cắt $c_1$–$c_4$ với tách $c_{2q}/c_{2a}$ (Bảng `tab:slices`).

- [ ] **Step 2: Viết mục 1.3 — thước đo phân biệt và dự đoán chọn lọc**

Mục mới so với bản mẫu: định nghĩa $\mathrm{AUC}_{\mathrm{rank}}(q)=1-\frac{r_q-1}{N_{\mathrm{cand}}(q)-1}$, ROC/PR trên xác suất hậu nghiệm ở tỷ lệ 1:1 và 1:100, đường cong Risk–Coverage với $\kappa_{\mathrm{MSP}}$ và $\kappa_{\mathrm{margin}}$, AURC và E-AURC. Chép công thức từ `04_experiments.tex` mục 4.1.

- [ ] **Step 3: Viết mục 1.4–1.5 — lược khảo và hai công trình bản lề**

1.4 bốn nhóm: KGE (TransE/TransR, RESCAL/DistMult, ComplEx/Analogy/RotatE, ProjE/ConvE + nhận định thiên vị hub của Bonner), GNN đa quan hệ (R-GCN, CompGCN, APPNP), suy luận đường đi (NBFNet, BioPathNet), PLM + MoE thưa (KG-BERT, BioBLP, Nadkarni, LukePi). 1.5 mổ xẻ FuseLinker (ghép LLM + Poincaré + R-GCN; hạn chế) và KLaR (4 khối, MoE thưa 64 chuyên gia; ba điểm nghẽn). Kết bằng Bảng `tab:compare_works` đối sánh đa chiều, cột cuối là FL-MoE với các ô: Dual-View 3-fold OOF · một xương sống R-GCN cân bằng quan hệ · ba chuyên gia + router bị chặn · 1-vs-All CE + lạnh song phương · bất biến bậc 0 · 9,32–34,05 M tham số.

- [ ] **Step 4: Vẽ Hình `fig:slices`**

TikZ thuần: ma trận 2×2 trạng thái (đầu đã thấy/mới) × (đáp án đã thấy/mới) ánh xạ sang $c_1, c_{2q}, c_{2a}, c_3$, kèm số truy vấn thực tế mỗi lát của 4 bộ dữ liệu lấy từ `tab:data` trong `04_experiments.tex`.

- [ ] **Step 5: Biên dịch, kiểm số, nhìn chương**

Run: `cd paper/fuselinker_moe_thesis && bash build.sh && python3 tools/check_numbers.py chapters/01_tongquan.tex; echo "exit=$?"`
Expected: build 0, `exit=0`. Sau đó dựng ảnh các trang của Chương 1 và kiểm tra `fig:slices` và `tab:compare_works` không tràn lề.

---

### Task 5: Chương 2 — Kiểm toán dữ liệu, bộ chuẩn sạch và nhúng hai góc nhìn

**Files:**
- Create: `chapters/02_dulieu.tex`
- Nguồn: ref.txt ch.2 (dòng ~843–1136), `04_experiments.tex` (Bảng `tab:data`), `03_method.tex` mục 2.2 + Hình `fig:emb`

**Interfaces:**
- Produces: `\label{ch:dulieu}`, `\label{tab:data}`, `\label{tab:audit}`, `\label{fig:emb}`, `\label{tab:probe_oof}`, `\label{tab:probe_vt}` — Chương 4, 5 và Phụ lục B tham chiếu.

- [ ] **Step 1: Mục 2.1 — kiểm toán pháp y quy trình FuseLinker gốc**

Bốn khuyết tật, mỗi cái một tiểu mục có số: rò rỉ đồ thị kiểm tra (baseline kề test `0{,}997` MRR so với `0{,}2712` trên đồ thị sạch) và `73{,}8\%` mẫu âm sai kiểu (heuristic kiểu+bậc `0{,}598` dưới 20 mẫu âm so với `0{,}071` xếp hạng toàn bộ); rò rỉ cạnh đảo ngược SuppKG (`39{,}3\%` trực tiếp, `51{,}9\%` gián tiếp, Pop `0{,}414` → `0{,}061`); kiểm toán ADInt và lý do loại; suy biến Poincaré (`41/38/89/112` vector) và lệch chỉ số hàng. Kết bằng Bảng `tab:audit` (khuyết tật | bằng chứng định lượng | biện pháp chuẩn hóa).

- [ ] **Step 2: Mục 2.2 — đặc tả bốn bộ chuẩn sạch**

Bảng `tab:data` (chép và giãn từ `04_experiments.tex`, thêm dòng kiểm toán rò rỉ `0/0/0` và phân bổ $c_1/c_2/c_3$), kèm bốn tiểu mục mô tả KEGG50k, Hetionet_aligned, SuppKG v1, PrimeKG với các con số đặc trưng trong ref.txt mục 2.2 (bậc trung bình, hub lớn nhất, tỷ lệ quan hệ, số nút bậc 0).

- [ ] **Step 3: Mục 2.3–2.4 — nhúng hai góc nhìn và cơ chế OOF**

Góc nhìn A (`fp_name_rich`) và B (`fp_graphtext_rich`) với bốn quy tắc dựng văn bản, chiến lược Hybrid Specificity 2 hub + 3 đặc thù, gộp đoạn trọng số $w_r=\log(1+n_r)$; cơ chế 3-fold OOF theo cặp đỉnh không thứ tự; Bảng `tab:probe_oof` (Probe AUC fold → full, chênh `+0{,}056`…`+0{,}118`) và `tab:probe_vt` (Probe AUC trên valid/test); 44 kiểm thử tự động, 0 vi phạm. Chép Hình `fig:emb` từ `03_method.tex` và giãn cho một cột.

- [ ] **Step 4: Biên dịch, kiểm số, nhìn chương**

Run: `cd paper/fuselinker_moe_thesis && bash build.sh && python3 tools/check_numbers.py chapters/02_dulieu.tex; echo "exit=$?"`
Expected: build 0, `exit=0`; `tab:data` 5 cột vừa bề ngang trang.

---

### Task 6: Chương 3 — Từ FL++ v2 đến FuseLinker-MoE

**Files:**
- Create: `chapters/03_tinhgon.tex`
- Nguồn: `fuselinker_moe/BAO_CAO_FUSELINKER_MOE.md` mục 1–3, `03_method.tex` (Bảng `tab:params`), `tests/fuselinker_moe/test_fuselinker_moe.py`

**Interfaces:**
- Produces: `\label{ch:tinhgon}`, `\label{tab:slim}` (6 quyết định tinh gọn), `\label{tab:params_cmp}` (tham số FL++ v2 ↔ FL-MoE), `\label{fig:slim}` — Chương 4 và 8 tham chiếu.

- [ ] **Step 1: Mục 3.1 — chẩn đoán độ phức tạp dư thừa**

Mô tả thế hệ FL++ v2: 4 giai đoạn / 5 bước (`1A → 1B-a → 1B-b → 2 → 3`), hai nhánh GNN song song, bốn đầu giải mã, bộ máy cấu trúc 11 kênh, cờ `use_cplx_id` rẽ nhánh theo bộ dữ liệu. Nêu ba hệ quả: số tham số lớn, khó quy trách nhiệm cho từng cơ chế, nguy cơ quá khớp trên KG thưa. Dẫn chứng từ chính ablation của FL++ v2 (bỏ GĐ 1A và 1B-a không giảm điểm).

- [ ] **Step 2: Mục 3.2 — sáu quyết định tinh gọn**

Bảng `tab:slim` 4 cột (Thành phần | FL++ v2 | FL-MoE | Lý do), sáu dòng: quy trình huấn luyện, bộ chiếu văn bản đầu vào, xương sống GNN, đầu giải mã → ba chuyên gia + router, hàm mất mát & điều chuẩn, bộ máy đường đi 11 → 4 kênh. Chép nội dung từ bảng cùng cấu trúc trong báo cáo MoE.

- [ ] **Step 3: Mục 3.3 — quy mô tham số và nguyên tắc "giữ ba trụ cột"**

Bảng `tab:params_cmp` 4 bộ dữ liệu: $|\V|$, $|\R|$, train/valid/test, tham số FL++ v2 ($d=512$), tham số FL-MoE (preset) và tỷ lệ giảm `-48{,}7\%` / `-62{,}5\%` / `-62{,}4\%` / `-75{,}1\%`. Thêm Hình `fig:slim`: biểu đồ cột ngang so tham số hai mô hình trên 4 bộ (pgfplots, số liệu đúng bảng). Nêu ba trụ cột được giữ (chuyên gia hình học RotatE, bộ máy đường đi, biểu diễn văn bản OOF) và căn cứ ablation.

- [ ] **Step 4: Mục 3.4 — bảo chứng tính đúng đắn bằng kiểm thử**

Ba kiểm thử trong `tests/fuselinker_moe/test_fuselinker_moe.py`: khử cạnh mục tiêu không rò rỉ và parity vector hóa; bất biến khởi đầu lạnh + biên router + parity theo chunk; forward/backward cho mọi cờ ablation. Ghi kết quả `Ran 3 tests ... OK`.

- [ ] **Step 5: Biên dịch, kiểm số**

Run: `cd paper/fuselinker_moe_thesis && bash build.sh && python3 tools/check_numbers.py chapters/03_tinhgon.tex; echo "exit=$?"`
Expected: build 0, `exit=0`. Lưu ý Review Focus #2: các số FL++ v2 trong chương này nằm trên dòng có chữ `FL++` nên script chấp nhận.

---

### Task 7: Chương 4 — Phương pháp FuseLinker-MoE

**Files:**
- Create: `chapters/04_phuongphap.tex`, `figures/fig_arch.tex`, `figures/fig_path_loo.tex`
- Nguồn: `03_method.tex` (gần như trọn vẹn)

**Interfaces:**
- Consumes: ký hiệu chốt ở Task 2, `\label{ch:dulieu}` cho mục biểu diễn văn bản.
- Produces: `\label{ch:phuongphap}`, `\label{eq:relbal}`, `\label{eq:hom_impute}`, `\label{eq:step1_loss}`, `\label{eq:step2a_loss}`, `\label{prop:inv}`, `\label{fig:arch}`, `\label{fig:path_loo}`, `\label{tab:params}` — Chương 5–8 tham chiếu.

- [ ] **Step 1: Chép hai hình và chuyển sang một cột**

Chép `fig_arch.tex`, `fig_path_loo.tex` sang `figures/`; đổi `figure*` → `figure`; `fig_arch` giữ `\resizebox{\textwidth}`; `fig_path_loo` bỏ `\resizebox{\columnwidth}` → `\textwidth`.

- [ ] **Step 2: Mục 4.1–4.3 — bài toán, biểu diễn, bộ mã hóa chung**

Định nghĩa bài toán và ký hiệu; biểu diễn hai góc nhìn OOF (tóm tắt, trỏ về Chương 2); chuẩn hóa z-score + chiếu tuyến tính đơn; cổng nhận thức theo bậc ngữ cảnh (hai phương trình $\gamma_v$, $z_v$, $z^c_v$); xương sống Residual R-GCN duy nhất với chuẩn hóa cân bằng quan hệ `eq:relbal` và công thức cập nhật tầng; Mệnh đề `prop:inv` kèm chứng minh.

- [ ] **Step 3: Mục 4.4 — ba chuyên gia và bộ định tuyến bị chặn**

Chuyên gia 1 `Sem-ComplEx`; Chuyên gia 2 `RotatE` Euclid với phần dư bị chặn; bộ định tuyến $\pi=\pi_{\min}+(1-2\pi_{\min})\mathrm{softmax}(\cdot)$, $\pi_{\min}=0{,}30$, và lý do hệ số nhân 2,0; Chuyên gia 3 `Path-4Ch` bốn kênh LOO + cổng $P_{\mathrm{type}}$ + bù đường đi đồng đẳng `eq:hom_impute`; điểm cuối hai tầng $s=s_{\mathrm{neural}}+\beta s_{\mathrm{path}}$.

- [ ] **Step 4: Mục 4.5–4.6 — huấn luyện hai bước và quy mô tham số**

Bước 1 (hàm mục tiêu `eq:step1_loss` với bốn thành phần), Bước 2a (`eq:step2a_loss`, tắt $E_{\mathrm{rot}}$, theo từng fold), Bước 2b (quét $\beta$ trên valid, 0 bước gradient). Thêm một thuật toán giả mã (`algorithm`-style bằng `tcolorbox`, 6 dòng) tổng kết hai bước — bản mẫu có, bài báo không. Bảng `tab:params` ($d=512$ và preset).

- [ ] **Step 5: Biên dịch, kiểm số, nhìn hình**

Run: `cd paper/fuselinker_moe_thesis && bash build.sh && python3 tools/check_numbers.py chapters/04_phuongphap.tex; echo "exit=$?"`
Expected: build 0, `exit=0`. Dựng ảnh trang chứa `fig:arch`: toàn bộ khối không tràn lề, chữ trong hình còn đọc được ở 100 %.

---

### Task 8: Chương 5 — Thực nghiệm đối sánh và nghiên cứu cắt bỏ

**Files:**
- Create: `chapters/05_thucnghiem.tex`, `figures/fig_main.tex`, `figures/fig_abl.tex`
- Nguồn: `04_experiments.tex` mục 4.1–4.5 (các bảng `tab:main`, `tab:kge_full`, `tab:cold`, `tab:abl`)

**Interfaces:**
- Consumes: `\label{ch:phuongphap}`, `\label{tab:slices}`, `\label{tab:data}`.
- Produces: `\label{ch:thucnghiem}`, `\label{tab:main}`, `\label{tab:kge_full}`, `\label{tab:cold}`, `\label{tab:deg}`, `\label{tab:abl}`, `\label{fig:main}`, `\label{fig:abl}`.

- [ ] **Step 1: Tách hai hình pgfplots ra file riêng và đổi lưới**

Cắt `groupplot` MRR 4-by-1 trong `04_experiments.tex` thành `figures/fig_main.tex` với `group size=2 by 2`; cắt biểu đồ ablation thành `figures/fig_abl.tex`, giữ `xbar`, tăng `width` lên `0.92\textwidth`.

- [ ] **Step 2: Mục 5.1–5.2 — thiết lập công bằng và kết quả chính**

Năm nguyên tắc đối chuẩn công bằng (đồng bộ phân chia, đồng bộ nguồn văn bản, đa hạt giống, xếp hạng toàn bộ có lọc, ngân sách PrimeKG 600/1 200 bước). Bảng `tab:main` giãn một cột — nếu vượt bề ngang thì tách thành hai bảng (KEGG50k + Hetionet; SuppKG + PrimeKG). Ba đoạn phân tích: nhất quán 12/12 tổ hợp, hiệu năng trên KG thưa/nhiều hub, ít phụ thuộc bộ mã hóa (biên độ $\le 0{,}011$).

- [ ] **Step 3: Mục 5.3 — đối chuẩn 10 KGE/GNN và lát lạnh**

Bảng `tab:kge_full` 17 cột: xoay ngang bằng `\begin{landscape}` hoặc tách theo bộ dữ liệu — chọn phương án nào đọc dễ hơn sau khi biên dịch thử cả hai. Bảng `tab:cold` ($c_{2q}/c_{2a}$) và Bảng `tab:deg` phân tầng theo bậc nút đáp án (KEGG50k `0{,}1841 / 0{,}4662 / 0{,}7180`; PrimeKG 600 và 1 200 bước).

- [ ] **Step 4: Mục 5.4 — nghiên cứu cắt bỏ**

Bảng `tab:abl` 10 cấu hình khớp hạt giống 42 + Hình `fig:abl`. Bốn nhận định, trong đó **nêu thẳng** hai điểm ngược giả định: router cố định `0,5/0,5` nhỉnh hơn router học trên Hetionet (`0{,}1226` so với `0{,}1222`) và cổng $P_{\mathrm{type}}$ gần như không đổi kết quả.

- [ ] **Step 5: Biên dịch, kiểm số, soi tràn lề**

Run: `cd paper/fuselinker_moe_thesis && bash build.sh && python3 tools/check_numbers.py chapters/05_thucnghiem.tex; echo "exit=$?" && grep -c "Overfull" main.log`
Expected: build 0, `exit=0`; mọi `Overfull \hbox` trong chương này < 20 pt (xem chi tiết bằng `grep -A1 Overfull main.log`).

---

### Task 9: Chương 6 — Đánh giá phân biệt, dự đoán chọn lọc và giải phẫu MoE

**Files:**
- Create: `chapters/06_auc_moe.tex`, `figures/fig_aurc_roc.tex`, `figures/fig_moe_internals.tex`, `figures/fig_dynamics.tex`
- Nguồn: `04_experiments.tex` mục AUC/AURC và mục phân tích cơ chế

**Interfaces:**
- Consumes: định nghĩa AUC/AURC ở Chương 1 (`\label{ch:tongquan}`), `\label{eq:hom_impute}`.
- Produces: `\label{ch:auc}`, `\label{tab:auc_aurc}`, `\label{fig:aurc_roc}`, `\label{fig:moe_internals}`, `\label{fig:dynamics}`.

- [ ] **Step 1: Chép ba hình và chuyển sang một cột**

`fig_aurc_roc.tex`, `fig_moe_internals.tex` (`group size=2 by 2`, giữ nguyên), `fig_dynamics.tex` (`3 by 1` → `2 by 2` hoặc thu `width` còn `4.6cm`, chọn sau khi biên dịch thử).

- [ ] **Step 2: Mục 6.1 — AUC xếp hạng, ROC/PR xác suất, AURC**

Bảng `tab:auc_aurc` (3 KG × {KGE mạnh nhất, 4 biến thể tách hậu nghiệm, FL-MoE đầy đủ}); so sánh $\mathrm{AUC}_{\mathrm{rank}}$ của FL-MoE với 10 KGE/GNN trên cả 4 bộ. Ba đoạn phân tích theo bộ dữ liệu, giữ nguyên nhận định trung thực rằng trên Hetionet nhánh `Neural MoE` có E-AURC thấp hơn ở vùng độ phủ rất thấp dưới $\kappa_{\mathrm{MSP}}$.

- [ ] **Step 3: Mục 6.2 — giải phẫu nội tại MoE**

Bốn tiểu mục bám Hình `fig:moe_internals`: router theo bậc; router theo từng quan hệ KEGG50k; trọng số 4 kênh `Path-4Ch` theo từng KG; MRR theo 13 quan hệ Hetionet (nêu rõ `Gr>G` chiếm 47 % truy vấn kéo MRR toàn cục xuống, trong khi `CtD` đạt `0{,}3671`).

- [ ] **Step 4: Mục 6.3 — động lực hội tụ, độ nhạy $\beta$, hiệu quả tham số**

Bám Hình `fig:dynamics`: ba đường hội tụ Bước 1; cực đại $\beta$ trên valid và test trùng khít (`0{,}65` KEGG50k, `2{,}15` Hetionet) ⇒ không quá khớp valid; tương quan tham số–MRR.

- [ ] **Step 5: Biên dịch, kiểm số, nhìn ba hình**

Run: `cd paper/fuselinker_moe_thesis && bash build.sh && python3 tools/check_numbers.py chapters/06_auc_moe.tex; echo "exit=$?"`
Expected: build 0, `exit=0`; dựng ảnh các trang hình: nhãn trục và chú giải không chồng nhau.

---

### Task 10: Chương 7 — Ba nghiên cứu tình huống

**Files:**
- Create: `chapters/07_casestudy.tex`, `figures/fig_casestudies.tex`
- Nguồn: `04b_casestudies.tex` toàn bộ; `fuselinker_moe/case_studies/out_*/summary_*.json|md` khi cần chi tiết

**Interfaces:**
- Produces: `\label{ch:cs}`, `\label{tab:cs_kegg}`, `\label{tab:cs_kegg_cmp}`, `\label{tab:cs_het}`, `\label{tab:cs_moe_top10}`, `\label{tab:cs_moe_sora}`, `\label{tab:cs7}`, `\label{fig:casestudies}`.

- [ ] **Step 1: Chép hình và mở đầu chương**

Chép `fig_casestudies.tex` (3 panel) sang `figures/`, đổi `figure*` → `figure`. Mở đầu chương nêu: dùng lại đúng ba checkpoint đã lưu, không huấn luyện lại, mọi tiêu chí giữ nguyên như đã đăng ký trước.

- [ ] **Step 2: Mục 7.1 — tái phát hiện cạnh KEGG hậu-2020**

Thiết kế dữ liệu (năm tập cạnh tương lai, mốc 2020-08-04), giao thức `typed=1` + bootstrap 10 000 lần, ba bộ xếp hạng lai `S1`/`S1+KLaR`/`S2`, bốn tiêu chí đăng ký trước. Bảng `tab:cs_kegg` (8 ô) và `tab:cs_kegg_cmp` (AUROC ghép thập phân vị bậc). Kết luận: **G, C1, C3 đạt; C2 chưa đạt chặt** — viết rõ, không làm mềm. Kiểm toán rò rỉ đồng nghĩa gen (`453/1\,016`, `201/275`, `0/1\,103`) và kết quả trên 563 cạnh sạch. Ba ví dụ định tính.

- [ ] **Step 3: Mục 7.2 — tái định vị thuốc trên Hetionet**

Bảng `tab:cs_het` (10 truy vấn), `tab:cs_moe_top10` (Imatinib + Alzheimer), `tab:cs_moe_sora` (Sorafenib). Nêu đủ: $p<0{,}05$ ở 8/8 thuốc, vượt cả ba baseline không học ở 4/8, Alzheimer `6/10` ($p=8{,}6\times10^{-4}$), và **đa xơ cứng chỉ `1/10`, $p=0{,}54$** — thua PPR-rw.

- [ ] **Step 4: Mục 7.3 — cặp không có đường đi ngắn**

Giả thuyết đăng ký trước, định nghĩa lát `path>2`, Bảng `tab:cs7` với P1/P2 và hai dòng đối chứng. Nêu rõ P1 và P2 đều ĐẠT kể cả ở hạt giống biên nhỏ nhất, nhưng ở lát `path\le2` của tập 2026 FL-MoE thấp hơn PPR `-0{,}0694`. Thêm hộp "Phạm vi tuyên bố khoa học" như bản mẫu: được phép khẳng định gì, không được suy diễn gì.

- [ ] **Step 5: Biên dịch, kiểm số**

Run: `cd paper/fuselinker_moe_thesis && bash build.sh && python3 tools/check_numbers.py chapters/07_casestudy.tex; echo "exit=$?"`
Expected: build 0, `exit=0`. Dựng ảnh trang chứa `fig:casestudies` và các bảng `tab:cs_kegg` (10 cột) / `tab:cs_het` (10 cột): ba panel của hình không chồng nhãn, hai bảng rộng không tràn lề.

---

### Task 11: Chương 8, tài liệu tham khảo và ba phụ lục

**Files:**
- Create: `chapters/08_ketluan.tex`, `bib/references.tex`, `appendix/A_sieuthamso.tex`, `appendix/B_vanban.tex`, `appendix/C_solieu.tex`
- Nguồn: `05_discussion.tex`, `07_appendix.tex`, `06_references.tex`, ref.txt ch.7 và phụ lục B

**Interfaces:**
- Consumes: mọi nhãn chương trước (Chương 8 trỏ ngược tới từng kết quả).
- Produces: `\label{app:hp}`, `\label{app:text}`, `\label{app:extra}`, `\label{tab:hp}`, `\label{tab:typed}`, `\label{tab:sampled}`.

- [ ] **Step 1: Chương 8 mục 8.1 — trả lời Q1–Q4**

Mỗi câu hỏi một tiểu mục, trả lời bằng số và trỏ tới bảng/chương tương ứng. Q4 gộp cả bằng chứng AURC (Chương 6) lẫn ba case study (Chương 7).

- [ ] **Step 2: Chương 8 mục 8.2–8.3 — hạn chế và hướng phát triển**

Tám nhóm hạn chế: ngân sách ngắn PrimeKG; $c_{2a}$/$c_3$ còn thấp trên Hetionet và SuppKG; MR tuyệt đối còn ~1 000–1 400; C2 chưa đạt chặt; đa xơ cứng thất bại; router học không thắng router cố định trên Hetionet; hiệu chỉnh nhiệt độ liên tầng ở Bước 2b; chưa đối sánh trực tiếp BioPathNet/LukePi. Năm hướng phát triển (lấy từ `05_discussion.tex` + ref ch.7, bỏ các hướng chỉ liên quan PrismLink).

- [ ] **Step 3: Tài liệu tham khảo**

Chép 41 mục `thebibliography` từ `06_references.tex`, bổ sung các nguồn Chương 1–2: KEGG (Kanehisa), NCBI Gene, DBCLS KEGG MEDICUS, Rephetio/DWPC, UMLS, iDISK, và `geifman` cho AURC nếu chưa có. Giữ nguyên khóa `\bibitem` của bài báo để mọi `\cite` chép sang vẫn khớp.

- [ ] **Step 4: Ba phụ lục**

A: Bảng `tab:hp` siêu tham số 4 bộ + hộp lệnh tái lập. B: khuôn mẫu `anchor_text` / `select_neighbours`, quy chuẩn làm sạch (bảng 3 cột: vấn đề | quy tắc | ý nghĩa). C: Bảng `tab:typed` (typed=0/1/2), Bảng `tab:sampled` (sampled-100 trên 4 KG), bảng ablation chi tiết H@1/H@10/MR và bảng tham số $d=512$ so với preset.

- [ ] **Step 5: Biên dịch toàn bộ, kiểm số toàn bộ**

Run: `cd paper/fuselinker_moe_thesis && bash build.sh && python3 tools/check_numbers.py; echo "exit=$?"`
Expected: build 0, `exit=0`, không còn file chương rỗng.

---

### Task 12: Soát cuối toàn tập

**Files:**
- Modify: bất kỳ file nào lộ lỗi
- Create: `paper/fuselinker_moe_thesis/README.md` (cách biên dịch, nguồn số liệu, trạng thái placeholder)

- [ ] **Step 1: Biên dịch sạch ba lượt và soi log**

Run: `cd paper/fuselinker_moe_thesis && bash build.sh && grep -nE "Reference .* undefined|multiply-defined|Missing character" main.log | head -40`
Expected: không dòng nào. Nếu có `??` thì sửa nhãn rồi chạy lại.

- [ ] **Step 2: Soi tràn lề nghiêm trọng**

Run: `cd paper/fuselinker_moe_thesis && grep -E "Overfull \\\\hbox \(([2-9][0-9]|[0-9]{3,})\." main.log | head -20`
Expected: rỗng. Mỗi dòng còn lại: thu `\tabcolsep`, hạ cỡ chữ bảng, hoặc xoay ngang bảng đó.

- [ ] **Step 3: Kiểm tra mục lục và hai danh mục**

Run: `cd paper/fuselinker_moe_thesis && pdfinfo main.pdf | grep Pages`
Expected: 80–95 trang. Dựng ảnh các trang mục lục/danh mục hình/danh mục bảng: đủ 8 chương + 3 phụ lục, số trang khớp, không mục nào thiếu.

- [ ] **Step 4: Đọc soát toàn bộ PDF**

Dựng ảnh mọi trang ở `-r60` và xem theo từng cụm 12 trang: lỗi chính tả tiếng Việt, hình bị cắt, bảng vỡ, trang trắng thừa, chú thích lạc khỏi bảng của nó.

- [ ] **Step 5: Viết README và báo cáo kết quả**

README ghi: lệnh biên dịch, vai trò `tools/check_numbers.py`, danh sách placeholder cần điền trước khi nộp, và nguồn của từng chương. Báo cho chủ dự án số trang thực tế, kết quả `check_numbers.py`, và những chỗ đã phải tự quyết (ví dụ xoay ngang bảng nào).
