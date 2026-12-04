# Hướng dẫn thực hiện case study mới cho FuseLinker++ trên Kegg50k

> Tài liệu này dùng để **đọc hiểu rồi tự làm**. Báo cáo nghiên cứu đầy đủ (lý do, nguồn, các phương án bị loại) nằm ở [Case study mới cho FuseLinker.md](Case%20study%20m%E1%BB%9Bi%20cho%20FuseLinker.md). Ở đây chỉ giữ những gì cần để làm: khái niệm, file, lệnh, cách đọc kết quả, cách viết vào bài.
>
> Ngày soạn: 2026-12-02. Mọi lệnh chạy từ thư mục `/home/anhlq/Documents/2026-ltt`.

---

## Mục lục

1. [Tóm tắt một trang](#1-tóm-tắt-một-trang)
2. [Khái niệm cần nắm trước khi làm](#2-khái-niệm-cần-nắm-trước-khi-làm)
3. [Vì sao chọn Kegg50k: những gì đã kiểm](#3-vì-sao-chọn-kegg50k-những-gì-đã-kiểm)
4. [Bản đồ file và môi trường](#4-bản-đồ-file-và-môi-trường)
5. [Case study A: KEGG 2026 chấm điểm mô hình train trên KEGG 2018](#5-case-study-a-kegg-2026-chấm-điểm-mô-hình-train-trên-kegg-2018)
6. [Case study B: thuốc → đích và thuốc → chỉ định](#6-case-study-b-thuốc--đích-và-thuốc--chỉ-định)
7. [Viết vào bài báo như thế nào](#7-viết-vào-bài-báo-như-thế-nào)
8. [Checklist và các bẫy thường gặp](#8-checklist-và-các-bẫy-thường-gặp)
9. [Pha hai: PrimeKG và Hetionet (khi còn thời gian)](#9-pha-hai-primekg-và-hetionet-khi-còn-thời-gian)

---

## 1. Tóm tắt một trang

**Vấn đề.** Hai case study cũ hỏng vì cùng một lý do:
- **PrimeKG:** hồ sơ text của thuốc chứa sẵn đáp án (trường Indication của DrugBank).
- **SuppKG:** baseline đếm tần suất (Popularity) đã ngang FL++.

**Giải pháp.** Làm hai case study mới, cả hai trên Kegg50k:

| | Case study A, "nhìn về tương lai" | Case study B, "nhìn lại quá khứ" |
|---|---|---|
| Câu hỏi | Mô hình train trên KEGG khoảng năm 2018 có xếp hạng cao các liên kết mà KEGG **mới thêm sau 2020** không? | Khi biết một thuốc, FL++ có đoán đúng gen đích và bệnh mà thuốc chữa tốt hơn mọi baseline không? |
| Dữ liệu | 1,103 cạnh thuốc→bệnh sạch; 1,016 cạnh bệnh→gen (546 cạnh có năm của bài trích dẫn) | Tập test Kegg50k sẵn có, chỉ lấy các query "sạch" |
| Trạng thái | **FL++ và KLaR chưa chạy.** Đã có script chạy được, đã kiểm trên tập test | **Đã có số** (FL++ thắng rõ). Còn thiếu một số baseline và phép kiểm soát |
| Chi phí | Khoảng 1 phút CPU cho mỗi tập cạnh | Mỗi việc còn lại dưới 10 phút |

**Thứ tự nên làm:**
1. Chạy case study A (mục 5).
2. Bổ sung các phép kiểm soát cho B (mục 6).
3. Viết bài (mục 7).

Không cần train lại mô hình nào.

---

## 2. Khái niệm cần nắm trước khi làm

### 2.1. Sinh học tối thiểu

| Khái niệm | Nghĩa đơn giản | Quan hệ trong Kegg50k |
|---|---|---|
| **Đích của thuốc (target)** | Gen hoặc protein mà phân tử thuốc gắn vào để tạo tác dụng | `DRUG_TARGET_GENE` (thuốc → gen) |
| **Chỉ định / hiệu lực (efficacy)** | Thuốc được dùng để chữa bệnh đó | `DRUG_EFFICACY_DISEASE` (thuốc → bệnh) |
| **Gen bệnh** | Gen mà đột biến của nó gây ra bệnh, hoặc liên quan chặt chẽ tới bệnh | `DISEASE_GENE` (bệnh → gen) |
| **Pathway** | Một chuỗi phản ứng sinh hoá, gồm nhiều gen | `PATHWAY_GENE`, `DRUG_TARGET_PATHWAY`, `DISEASE_PATHWAY` |
| **Network** | Một mạng tương tác nhỏ do KEGG vẽ, gồm vài gen | `NETWORK_GENE`, `NETWORK_PATHWAY`, `DISEASE_NETWORK` |
| **Họ gen (paralog)** | Các gen "anh em" có trình tự giống nhau. Tên thường chỉ khác số cuối: TUBB2A, TUBB3, TUBB4A… | — |
| **Dạng muối** | Cùng một hoạt chất nhưng khác phần muối: "quinidine" và "quinidine sulfate", "pralidoxime chloride" và "pralidoxime iodide". Về sinh học gần như là một thuốc | — |

**Mã ID trong Kegg50k:**

| Tiền tố | Loại node |
|---|---|
| `D…` | thuốc |
| `H…` | bệnh |
| `HSA:…` | gen người |
| `hsa…` | pathway |
| `N…` | network |

Mỗi quan hệ chỉ nối đúng một cặp loại node.

### 2.2. Đánh giá

- **Filtered ranking (full):** cho query `(h, r, ?)`, FL++ chấm điểm toàn bộ 16,201 node. Trước khi xếp hạng, ta bỏ đi các đáp án đúng *khác* đã biết, rồi xem đáp án cần kiểm đứng thứ mấy. Nếu điểm hoà thì tính nửa hạng (half ties). Đây đúng là cách `fuselinker_plus/evaluate.full_ranks` làm.
- **Hai chiều:** mỗi cạnh `(h, r, t)` cho hai query: đoán đuôi `(h, r, ?)` và đoán đầu `(?, r, t)`. Phải **báo cáo riêng từng chiều**, vì độ khó chênh nhau rất mạnh. Ví dụ, ở bệnh→gen, Pop chỉ đạt 0.004 khi đoán gen nhưng đạt 0.060 khi đoán bệnh.
- **MRR / H@k:** MRR là trung bình của 1/hạng. H@10 là tỉ lệ đáp án lọt top 10.
- **Ràng buộc kiểu (typed):** chỉ xếp hạng các node cùng loại với đáp án. Các baseline cấu trúc đều được ràng buộc kiểu, tức được ưu ái hơn FL++. Vì vậy nên báo cáo FL++ ở cả hai chế độ.

### 2.3. Các baseline: hiểu baseline nào kiểm điều gì

| Baseline | Cách làm | Nó kiểm tra phản biện nào |
|---|---|---|
| **Pop** (relation popularity) | Chấm điểm ứng viên bằng số lần nó xuất hiện ở vị trí đó của quan hệ r trong train | "Mô hình chỉ đoán các node phổ biến" |
| **CN / PC / AA** | Đếm hàng xóm chung, hoặc số đường đi 2 bước giữa query và ứng viên trong train (Adamic-Adar là PC có trọng số) | "Chỉ là đường tắt cấu trúc" |
| **nncopy** | Lấy 10 node có embedding tên gần query nhất, rồi chép các cạnh của chúng làm dự đoán. Không có bước học nào | "Text chỉ giúp mượn cạnh của node có tên giống". Đây là baseline **khó nhất** |
| **KLaR** | Mô hình học, thuần cấu trúc, có text | So với SOTA cùng loại |
| **PPR** | Personalized PageRank từ node query, không học | Reviewer sẽ đòi baseline này vì bản thân FL++ có nhánh PPR (Shomer et al., KDD 2025) |
| **Sao chép họ anh em** *(chưa có)* | Lấy các đích của thuốc trong train, rồi cộng thêm các gen cùng họ với chúng | "Chỉ là hoàn thiện họ gen" |
| **Hậu tố tên thuốc** *(chưa có)* | "-gliptin" → DPP4, "-tinib" → kinase… | "Chỉ là đọc danh pháp" |

### 2.4. Các loại rò rỉ phải lọc

| Loại | Ví dụ | Cách phát hiện |
|---|---|---|
| **Từ vựng (lex)** | Tên network "FLT3LG-FLT3-STAT5 signaling" chứa sẵn đáp án STAT5B | Tên đáp án xuất hiện trong hồ sơ text của query |
| **Cặp (pair)** | Query và đáp án đã nối nhau bằng một quan hệ khác trong train | Tra train |
| **Alias / dạng muối** | Pralidoxime **iodide** → ACHE, trong khi dạng chloride đã có cạnh này trong train | Bỏ các từ muối khỏi tên rồi so khớp. Danh sách từ muối hiện **chưa đủ** (thiếu "iodide") |
| **Họ gen** | Ixabepilone đã gắn 7 tubulin trong train, FL++ đoán ra tubulin thứ 8 | So "Gene family" trong hồ sơ, hoặc phần chữ đầu của ký hiệu gen |

### 2.5. Time-split / prospective rediscovery

Train trên snapshot cũ, rồi kiểm bằng các sự thật xuất hiện **sau** snapshot. Ưu điểm lớn nhất là không ai có thể nói "đáp án đã rò vào train", vì lúc train đáp án chưa tồn tại. Tiền lệ có Mayers et al. 2019 (AUROC 0.95 khi cross-validation, khoảng 0.80 khi time-split, khoảng 0.70 khi cách hơn 5 năm) và TxGNN (2/10 thuốc lọt top 5%). **Gần như không bài nào loại này so với Popularity.** Bạn làm điều đó là một đóng góp phương pháp luận.

### 2.6. Bootstrap theo thực thể query

Các cạnh mới dồn cục quanh vài hub (betamethasone có 44–48 cạnh mới). Nếu bootstrap theo từng cạnh, CI sẽ hẹp giả tạo. Vì vậy phải **lấy mẫu lại theo thực thể query**: mỗi lần rút một thực thể thì lấy tất cả cạnh của nó. Script đã làm sẵn bước này.

---

## 3. Vì sao chọn Kegg50k: những gì đã kiểm

Báo cáo trước loại Kegg50k vì "test-graph leak". **Leak đó chỉ có trong code FuseLinker gốc.** Trên pipeline FL++:

| Kiểm tra | Kết quả |
|---|---|
| Pipeline chỉ encode trên đồ thị train? | Đúng. `EvalContext` và PPR chỉ dựng từ train; graph-text sinh từ đúng 57,080 cạnh train |
| Có cặp test nào đã nối với nhau trong train không? | Không có (pair leak = 0.000) |
| Baseline đường tắt mạnh nhất dưới giao thức FL++ | PC 0.225 / AA 0.226, so với **0.997** trên code gốc |
| Hồ sơ thuốc có lộ chỉ định không? | Không. Chỉ có tên và synonym; các trường TARGET/PATHWAY/EFFICACY của KEGG đã bị cấm |
| Nạp lại checkpoint có ra đúng MRR không? | Đúng. FL++ 0.4884/0.4942/0.4899, KLaR 0.3267/0.3019/0.3279. Script mới cho rank **giống hệt** từng giá trị |

**Kegg50k tổng thể** (6,000 query, bootstrap CI95):

| FL++ | KLaR | Pop | PC | nncopy | FL++ − baseline tốt nhất |
|---|---|---|---|---|---|
| **0.491** | 0.319 | 0.071 | 0.225 | 0.388 | +0.102 [0.093, 0.112] |

So sánh: Hetionet FL++ 0.053 < nncopy 0.060; SuppKG FL++ 0.063 ≈ Pop 0.061.

**Lỗi dữ liệu cần biết (và có thể khai thác):** khi dựng Kegg50k, builder cắt mất chữ số cuối của ID gen cuối cùng trong mỗi nhóm đích. Ví dụ `[HSA:1128 1129 1131 1132 1133]` có `HSA:1133` (CHRM5) bị biến thành `HSA:113` (ADCY7, một gen khác hẳn). Lỗi này ảnh hưởng **1,398 trên 12,004 cạnh DRUG_TARGET_GENE (11.6%)**: 1,251 trong train, 78 trong valid, 69 trong test. Phải nêu điều này trong bài.

---

## 4. Bản đồ file và môi trường

### 4.1. Thư mục làm việc: `case-study/kegg50k/` (đã tạo sẵn)

```
case-study/kegg50k/
├── data/                      # danh sách cạnh KEGG mới (JSON, dùng ID KEGG)
│   ├── new_edge_sets.json     # {quan hệ: {strict_post2020, added_2018_2020_or_omitted,
│   │                          #            present_2017_omitted, truncation_fix}: [[h, t], ...]}
│   ├── ded_strict_clean.json  # 1,103 cạnh thuốc→bệnh sạch  [[drug, disease], ...]
│   ├── dg_strict_dated.json   # 546 cạnh bệnh→gen có năm     [[disease, gene, year], ...]
│   ├── truncated_edges.json   # {quan hệ: [[head, gen_sai, gen_đúng, split], ...]}
│   ├── new_drugs.json         # thuốc mới hoàn toàn sau 2020 (cho phần inductive tuỳ chọn)
│   └── dtp_new_undated.json   # thuốc→pathway mới, không xác định được ngày (không dùng)
├── emb/                       # embedding đã tính sẵn từ checkpoint (không cần GPU)
│   ├── kegg50k__flpp_s{42,43,44}_emb.pt   # {"emb": [16201,384], "w": quan hệ} — FL++ PubMedBERT
│   └── kegg50k__klar_s{42,43,44}_z.pt     # {"z": ...} — KLaR PubMedBERT
├── ranks_test/                # rank trên tập test Kegg50k (6,000 = 3,000 đoán đầu + 3,000 đoán đuôi)
│   └── kegg50k__{flpp_s42,...,klar_s44,pop,struct_pc,struct_aa,struct_nncopy,...}.npz
├── scripts/
│   ├── score_new_edges.py     # ★ script chính cho case study A (đã kiểm)
│   ├── dump_ranks.py          # tính lại emb/ranks từ checkpoint (nếu cần)
│   ├── mine.py                # tính bảng lát cắt + baseline PC/AA/nncopy + cờ rò rỉ
│   ├── examples.py, famcheck.py, famex.py   # giai thoại, phân tích họ gen
│   └── primekg_*.py
└── out/                       # kết quả chạy sẽ ghi vào đây
```

### 4.2. File khác cần biết

| File | Dùng làm gì |
|---|---|
| `FuseLinker2026/fuselinker/kegg50k/{train,valid,test}.txt` | Split gốc, dạng `head<TAB>relation<TAB>tail` |
| `FuseLinker2026/fuselinker/kegg50k/fp_names_rich.json` | Tên và hồ sơ text của từng node: `{id: {"name":…, "profile":…}}` |
| `FuseLinker2026/fuselinker/kegg50k/fp_name_rich_pubmedbert_768.npy`, `fp_graphtext_rich_pubmedbert_768_full.npy` | Hai bảng text đầu vào của FL++ |
| `fuselinker_plus/runs/kegg50k/best_{pubmedbert,bert,flant5}_rich/seed{42,43,44}_full1vsall/best.pt` | 9 checkpoint FL++ (config chính) |
| `klar/output/KLaR_{pubmedbert,bert,flant5}_E64_K4_seed{42,43,44}/best_model.pt` | 9 checkpoint KLaR của Kegg50k (nằm ở gốc `klar/output/`, không có thư mục con `kegg50k`) |
| `research_notes/Case study mới cho FuseLinker/data_local_mining/slices_kegg50k.csv` | Bảng MRR theo từng lát cắt cho mọi mô hình và baseline (case study B) |
| `research_notes/Case study mới cho FuseLinker/data_local_mining/perquery_kegg50k.npz` | Mảng theo từng query: `side, qrel, qnode, anode, qdeg, adeg, path2, lexleak, pairleak, alias, rk_flpp[3,6000], rk_klar[3,6000], rk_pop, rk_pc, rk_aa, rk_nncopy, rk_abl_*` |
| `research_notes/Case study mới cho FuseLinker/data_kegg50k_temporal/scripts/a1…a14.py, kg.py` | Script đã tạo ra các tập cạnh mới (để tái lập; file tải về nằm trong scratchpad, có thể đã bị xoá, nên phải tải lại từ KEGG REST) |

### 4.3. Môi trường

```bash
PY=FuseLinker2026/.venv/bin/python     # có DGL, torch; dùng cho mọi script ở đây
# thêm CPU=1 để ép chạy CPU (khi GPU đang bận); NT=16 = số luồng CPU
```

`python3` hệ thống không có numpy, nên đừng dùng nó. Env `vllm` không có DGL, chỉ dùng khi cần encode lại text (mục 5.6).

---

## 5. Case study A: KEGG 2026 chấm điểm mô hình train trên KEGG 2018

### 5.1. Ý tưởng

KEGG do người tuyển chọn bằng tay và được cập nhật liên tục. Kegg50k được dựng trong khoảng 2017-12 đến 2020-08, nhiều khả năng năm 2018. Mốc này suy ra bằng cách đối chiếu ID node với các snapshot KEGG MEDICUS lưu trữ tại DBCLS. Kegg50k **không phải mẫu con ngẫu nhiên**: nó chứa 99.7% cạnh bệnh–gen và 98.9% cạnh thuốc–bệnh có mặt ở cả snapshot 2017 lẫn 2020. Vì vậy một cạnh "có trong KEGG hôm nay, không có trong Kegg50k, không có trong snapshot 2020-08-04" gần như chắc chắn là **cạnh được thêm sau**.

**Định nghĩa "cạnh mới" (ghi nguyên văn vào bài):** triple thuộc một quan hệ của Kegg50k, hai đầu đều là node Kegg50k, có trong KEGG REST ngày 2026-12-02, vắng trong train/valid/test của Kegg50k, và vắng trong snapshot KEGG MEDICUS 2020-08-04 của DBCLS.

| Tập (tên `--set`) | n | Mô tả | Pop MRR (đuôi / đầu) |
|---|---|---|---|
| `ded_clean` | 1,103 | Thuốc→bệnh, **tập chính**. Đã bỏ 541 cạnh có shortcut: thuốc khác có tập đích giống hệt đã nối với cùng bệnh, hoặc là dạng muối | — |
| `ded_strict` | 1,644 | Thuốc→bệnh, toàn bộ | 0.056 / 0.036 |
| `dg_strict` | 1,016 | Bệnh→gen, toàn bộ, **tập chính thứ hai** | 0.004 / 0.060 |
| `dg_dated` | 546 | Bệnh→gen có năm của bài trích dẫn sớm nhất. 275 cạnh từ 2019 trở đi là "khoa học mới thật" | — |
| `dtg_strict` | 75 | Thuốc→gen. Quá nhỏ, chỉ báo cáo gộp | 0.023 / 0.001 |
| `ng_strict` | 55 | Network→gen. CN đã gần giải xong (0.331), nên không có nhiều thông tin | — |

**Lưu ý khi diễn giải:** nhiều cạnh thuốc→bệnh mới chỉ là KEGG *bắt kịp* các chỉ định đã ghi trên nhãn từ lâu của thuốc cũ (corticosteroid, platin). Vì vậy, gọi tập này là "**tái phát hiện các sự thật được tuyển chọn sau snapshot**". Chỉ dùng chữ "khoa học mới" cho tập `dg_dated` có năm ≥ 2019.

### 5.2. Bước A0: kiểm tra script (đã làm, nên chạy lại một lần)

```bash
CPU=1 NT=16 $PY case-study/kegg50k/scripts/score_new_edges.py --set kegg_test --models flpp,klar,pop --seeds 42 --boot 10
$PY -c "
import numpy as np
o=np.load('case-study/kegg50k/out/kegg_test__typed0.npz')
for k in ['flpp_s42','klar_s42','pop']:
    r=np.load(f'case-study/kegg50k/ranks_test/kegg50k__{k}.npz')['ranks']
    print(k, 'max diff', np.abs(r-o[k]).max(), 'MRR', (1/o[k]).mean())"
```

**Kỳ vọng:** `max diff 0.0` và MRR lần lượt 0.4884 / 0.3267 / 0.0711. Ngày 2026-12-02 đã chạy đúng như vậy (30 giây trên CPU). Bước này chứng minh cách chấm điểm và lọc của script mới **giống hệt** `evaluate.py`.

### 5.3. Bước A1: chạy các tập cạnh mới

```bash
for S in ded_clean ded_strict dg_strict dg_dated dtg_strict; do
  for T in 0 1; do
    CPU=1 NT=16 $PY case-study/kegg50k/scripts/score_new_edges.py --set $S --typed $T \
        --models flpp,klar,pop,cn 2>&1 | grep -v Warning | tee case-study/kegg50k/out/${S}__typed${T}.txt
  done
done
```

**Script làm những gì:**
- Đổi ID KEGG sang index. Báo số cạnh bị bỏ vì có node không thuộc Kegg50k; con số này phải bằng 0.
- **Lọc:** bỏ mọi triple Kegg50k, cộng **mọi cạnh KEGG hôm nay biết** cho quan hệ đó (mọi nhóm trong `new_edge_sets.json`), trừ chính đáp án. Không lọc thì xếp một đáp án mới trên một đáp án mới khác sẽ bị tính là sai.
- Chấm FL++ (3 seed, DistMult `(emb[h]*w[r]) @ embᵀ`), KLaR (3 seed, decoder riêng), Pop, CN.
- In MRR/H@10 riêng từng chiều, và `FL++ − baseline` kèm CI95 bootstrap theo thực thể query và số thắng/thua (W/L).
- Lưu `out/<set>__typed<T>.npz`. File có `triples` (index), `year`, và rank của từng mô hình (`flpp_s42`, …, `klar_s44`, `pop`, `cn`). Mỗi mảng dài 2E: E phần tử đầu là đoán đầu, E phần tử sau là đoán đuôi.

**Cách đọc output:**
```
== ded_clean predict TAIL  n_edges=1103 n_query_entities=…  typed=0
  flpp  MRR …  H@10 …
  klar  MRR …
  pop   MRR …
  FL++ - pop   = +…  CI95 [+…, +…]  W/L …/…
```
"predict TAIL" ở `ded_*` là **cho thuốc, đoán bệnh mới**. "predict HEAD" là **cho bệnh, đoán thuốc mới**. Ở `dg_*`, TAIL là "cho bệnh, đoán gen", HEAD là "cho gen, đoán bệnh".

**Muốn dùng encoder khác:** script đọc `emb/kegg50k__flpp_s{seed}_emb.pt`, hiện chỉ có PubMedBERT. Với BERT hoặc Flan-T5, tạo emb bằng `dump_ranks.py`, rồi đổi tên file hoặc sửa đường dẫn:
```bash
cd case-study/kegg50k/scripts && mkdir -p ranks
$PY dump_ranks.py kegg50k flpp flpp_bert_s42 /home/anhlq/Documents/2026-ltt/fuselinker_plus/runs/kegg50k/best_bert_rich/seed42_full1vsall
# ghi ranks/kegg50k__flpp_bert_s42_emb.pt  (và ranks trên test để so)
```

### 5.4. Bước A2: tiêu chí thành công (ghi ra TRƯỚC khi nhìn số)

Ghi vào sổ trước khi chạy, để không ai nói bạn chọn tiêu chí sau khi đã thấy kết quả:

1. **Chính:** trên `ded_clean` và `dg_strict`, ở **cả hai chiều**, FL++ (trung bình 3 seed) > mọi baseline (Pop, CN, PC/AA, nncopy, PPR, KLaR), và CI95 bootstrap theo thực thể không chứa 0.
2. **Độ vững:** điều trên vẫn đúng với seed tệ nhất của FL++ và ở chế độ `--typed 1`.
3. **Phụ:** trên `dg_dated` với năm ≥ 2019, FL++ > Pop và > KLaR.

**Kỳ vọng thực tế:**
- Các cạnh mới cách snapshot 6–8 năm. Mayers thấy hiệu năng tụt mạnh khi khoảng cách vượt 5 năm, nên MRR sẽ thấp hơn nhiều so với 0.491 trên test.
- **Một MRR 0.10–0.15 vẫn là kết quả tốt nếu Pop chỉ đạt khoảng 0.05.** Thứ đáng nói là *khoảng cách với baseline*, không phải con số tuyệt đối.
- Nếu FL++ không thắng, đó vẫn là một phát hiện trung thực có thể công bố. Khi đó case study B trở thành phần chính.

### 5.5. Bước A3: thêm các baseline còn thiếu (PC/AA, nncopy, PPR)

`score_new_edges.py` hiện có Pop và CN. Ba baseline còn lại đã được cài cho tập test trong `scripts/mine.py`, nên lấy lại logic từ đó. Cách làm: thêm một khối `if "nncopy" in models:` vào `score_new_edges.py` theo cùng mẫu với khối `cn`, tức là một hàm `fn(side, b)` trả về ma trận điểm `[B, N]`.

| Baseline | Hàm điểm `fn(side, b)` (q = node query) |
|---|---|
| **PC** | `(A[q] @ A)`: số đường đi 2 bước. Đây chính là khối `cn` hiện có, vì CN trên đồ thị vô hướng = PC 2 bước. Nếu muốn theo quan hệ thì dùng ma trận kề riêng từng quan hệ, xem `mine.py` |
| **AA** | `A[q] @ D⁻¹ @ A`, với `D = diag(log(bậc))` |
| **nncopy** | Lấy `X = fp_name_rich_pubmedbert_768.npy` đã chuẩn hoá L2. Với mỗi q, lấy 10 node cùng loại có cosine cao nhất (trừ chính q), rồi điểm của ứng viên c = tổng cosine của các hàng xóm đó có cạnh `(nb, r, c)` trong train. Phiên bản chuẩn nằm trong `mine.py` |
| **PPR** | Lan truyền `p ← α·e_q + (1−α)·P p` trên ma trận chuyển `P` của đồ thị train vô hướng (α = 0.15, 10–20 vòng), rồi lấy `p` làm điểm. Có thể dùng lại `appnp_propagate` trong `fuselinker_plus` |

Nhớ chạy lại cả với `--typed 1`, vì các baseline này vốn được báo cáo ở chế độ có ràng buộc kiểu.

### 5.6. Bước A4: ba thí nghiệm phụ

**(a) Phép thử ID bị cắt cụt (CHRM5 so với ADCY7).** Mô hình đã học cạnh sai `(thuốc, DRUG_TARGET_GENE, HSA:113)`. Câu hỏi là nó có xếp gen đúng `HSA:1133` lên cao hơn gen sai không. Nếu có, FL++ đang dựa vào sinh học trong text chứ không chỉ học thuộc cạnh.

```python
# chạy bằng $PY, từ /home/anhlq/Documents/2026-ltt
import json, sys, numpy as np, torch
sys.path.insert(0, "."); from fuselinker_plus import data as fdata
kg = fdata.load_kg("kegg50k"); E2I = kg.kg.entity2index
r = {kg.kg.index2relation[i][1]: i for i in range(kg.num_rels)}["DRUG_TARGET_GENE"]
T = json.load(open("case-study/kegg50k/data/truncated_edges.json"))["DRUG_TARGET_GENE"]
for s in (42, 43, 44):
    d = torch.load(f"case-study/kegg50k/emb/kegg50k__flpp_s{s}_emb.pt"); emb, w = d["emb"], d["w"]
    win = n = 0
    for h, wrong, right, split in T:
        if right not in E2I or h not in E2I or wrong not in E2I: continue
        sc = (emb[E2I[h]] * w[r]) @ emb.T
        n += 1; win += int(sc[E2I[right]] > sc[E2I[wrong]])
    print(s, f"gen đúng > gen sai: {win}/{n}")
```

Lưu ý: gen đúng có thể không có trong Kegg50k, khi đó không tính được. Hãy tách kết quả theo `split` (train/valid/test). Với các cạnh sai nằm trong train, mô hình đã *học* gen sai, nên nếu nó vẫn xếp gen đúng cao hơn thì bằng chứng rất mạnh.

**(b) Hồ sơ chỉ có tên (name-only).** Hồ sơ `fp_name_rich` được dựng năm 2026, nên danh sách phân nhóm bệnh hay synonym trong đó có thể phản ánh tri thức sau 2020. Cách kiểm:
1. Encode lại **chỉ tên** của mỗi node bằng PubMedBERT (env `vllm`, dùng cùng hàm encode trong `fuselinker_plus/embeddings/`, max_len 256).
2. Thay hàng `name_table.weight` của checkpoint bằng bảng mới (xem cách thay ở mục 6.4).
3. Tính lại `emb` bằng `embed_all`, rồi chạy lại A1.

Nếu kết quả gần như không đổi, rủi ro "rò rỉ theo thời gian qua text" đã được loại bỏ.

**(c) Thuốc mới hoàn toàn (inductive, tuỳ chọn).** `new_drugs.json` có 1,026 hoạt chất mới sau 2020 với 1,695 cạnh đích tới gen Kegg50k (ví dụ givinostat, taletrectinib). Phần này cần nối thêm hàng vào các bảng embedding (tên + graph-text "No known connections"), đặt `has_deg = 0` và `struct_emb = 0`. Nó tốn công hơn, nên chỉ làm khi A1 đã cho kết quả tốt. **Bắt buộc** kèm baseline hậu tố INN ("-tinib" → kinase).

### 5.7. Bước A5: query minh hoạ (chọn theo quy tắc, không chọn tay)

**Quy tắc:** với mỗi tập chính, chọn các thực thể query có ≥ 5 cạnh mới, rồi báo cáo hết. Các query dưới đây thoả quy tắc đó và đã có rank của Pop:

| Query | Lý do đáng xem | Pop |
|---|---|---|
| **Alzheimer disease (H00056) → gen** | Train có APOE, PSEN1, PSEN2. KEGG thêm sau: **TREM2, ABCA7, ADAM10** (gen nguy cơ AD17, AD9, AD18). Nối lại với hướng AD ban đầu của bạn | Hạng 2,148 / 6,080 / 6,080 trên 8,877 gen |
| **Early infantile epileptic encephalopathy (H00606) → gen** | 47 gen trong train, 43 gen mới, có các tiểu đơn vị thụ thể GABA (GABRA2, GABRA5, GABRB2, GABRG2). Query này **dễ dính hiệu ứng họ gen**, nên phải nói rõ | MRR 0.001 |
| **Cisplatin (D00275) → chỉ định mới** | Bậc 2 trong train (ung thư tinh hoàn, buồng trứng) nhưng có 25 chỉ định mới sạch (ung thư phổi, u trung biểu mô, thực quản, dạ dày…). Ca node bậc thấp | MRR 0.017 |
| **Chronic lymphocytic leukemia (H00005) → thuốc** | Phép thử ngược: Pop khá mạnh ở đây (9/33 đáp án trong top 10). FL++ có vượt được trên một hub không? | MRR 0.07 |

**In top-k cho một query** (ví dụ AD → gen, FL++ seed 42):
```python
import json, sys, torch; sys.path.insert(0, ".")
from fuselinker_plus import data as fdata
kg = fdata.load_kg("kegg50k"); E2I = kg.kg.entity2index; I2E = kg.kg.index2entity
NJ = json.load(open(f"{kg.data_dir}/fp_names_rich.json"))
r = {kg.kg.index2relation[i][1]: i for i in range(kg.num_rels)}["DISEASE_GENE"]
d = torch.load("case-study/kegg50k/emb/kegg50k__flpp_s42_emb.pt"); emb, w = d["emb"], d["w"]
q = E2I["H00056"]; sc = (emb[q] * w[r]) @ emb.T
known = {t for h, rr, t in kg.total_data.tolist() if h == q and rr == r}
new = {E2I[t] for h, t in json.load(open("case-study/kegg50k/data/new_edge_sets.json"))["DISEASE_GENE"]["strict_post2020"] if h == "H00056" and t in E2I}
gene = torch.tensor([str(I2E[i]).startswith("HSA:") for i in range(kg.num_nodes)])
sc[~gene] = -1e9; sc[list(known)] = -1e9
for k, i in enumerate(sc.argsort(descending=True)[:20].tolist(), 1):
    print(k, I2E[i], NJ.get(I2E[i], {}).get("name", "")[:50], "★ MỚI" if i in new else "")
```

---

## 6. Case study B: thuốc → đích và thuốc → chỉ định

### 6.1. Số đã có (Kegg50k, query CLEAN, trung bình 3 seed)

CLEAN nghĩa là không rò từ vựng, không có cặp đã nối trong train, và không có alias mang cùng cạnh.

| Lát cắt | n | FL++ | KLaR | nncopy | PC | Pop | Δ so với baseline tốt nhất [CI95] | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|
| Thuốc → gen đích | 383 | **0.829** | 0.658 | 0.462 | 0.349 | 0.062 | +0.171 [0.144, 0.200] | 9e-27 |
| Gen → thuốc | 383 | **0.633** | 0.429 | 0.511 | 0.159 | 0.018 | +0.122 [0.090, 0.154] | 4e-19 |
| Thuốc → bệnh | 69 | **0.546** | 0.205 | 0.300 | 0.145 | 0.067 | +0.247 [0.152, 0.344] | 5e-6 |
| Bệnh → thuốc | 69 | **0.359** | 0.136 | 0.227 | 0.133 | 0.058 | +0.131 [0.056, 0.206] | 1e-6 |
| Thuốc → gen, **không cùng họ** | 135 | **0.617** | 0.414 | 0.366 | 0.278 | — | +0.202 so với KLaR [0.148, 0.258] | — |

Nguồn: `slices_kegg50k.csv` (cột `MRR_flpp`, `MRR_klar`, …, `ci_lo`, `ci_hi`, `p_wilcoxon_best`) và `famcheck.py`.

**Bản lặp trên đồ thị khác:**
- Hetionet Compound–binds–Gene: 0.346 so với nncopy 0.209 (+0.137 [0.114, 0.160]). Nhưng trên các query **không cùng họ**, lợi thế biến mất (0.161 so với 0.167).
- PrimeKG drug_protein: 0.205 so với PC 0.120, chỉ 1 seed.

Vì vậy chỉ dùng hai bản lặp này làm minh hoạ có kèm cảnh báo.

### 6.2. Giai thoại

**Quy tắc chọn (cố định trước):** query CLEAN, FL++ rank ≤ 10 ở cả 3 seed, mọi baseline có rank > 30.

| Dùng được | FL++ (3 seed) | KLaR | Pop | Giải thích |
|---|---|---|---|---|
| **Quinidine sulfate → rung nhĩ** | 1/3/1 | 4380/385/405 | 210 | Thuốc chống loạn nhịp kinh điển. Không dạng muối nào có cạnh rung nhĩ trong train |
| **Ixazomib citrate → đa u tuỷ** | 7/1/1 | 1069/4/54 | 40 | Train chỉ có đích PSMB5 (proteasome). FL++ suy ra "ức chế proteasome → đa u tuỷ" giống bortezomib |
| **Bệnh thần kinh do tiểu đường → pregabalin** | 1/2/3 | 127/215/2445 | — | Chuyển tri thức trong nhóm đau thần kinh |
| **DPP4 → anagliptin** | 2/3/1 | — | 10,112 | Không phải hoàn thiện họ (anagliptin không có đích nào trong train). Nhiều khả năng FL++ đọc hậu tố "-gliptin", nên phải nói rõ |
| **Clofilium phosphate → KCNH2 (hERG)** | 1/1/1 | 67/156/818 | — | Hoàn thiện họ kênh kali, nhưng sinh học đúng |

| **Phải loại** | Lý do |
|---|---|
| Pralidoxime iodide → ACHE | Alias: dạng chloride/mesylate đã có cạnh trong train |
| Choline fenofibrate ← tăng triglyceride | Gần alias: fenofibrate đã có cạnh này trong train |
| Network FLT3LG-FLT3-STAT5 → STAT5B | Tên chứa sẵn đáp án |

### 6.3. Việc còn thiếu (theo thứ tự)

**B1. Mở rộng bộ dò alias.** Thêm các từ muối: iodide, bromide, mesylate, tosylate, besylate, fumarate, maleate, tartrate, succinate, acetate, phosphate, sulfate, hydrochloride, hydrobromide, sodium, potassium, calcium, hydrate, monohydrate, anhydrous… Thêm so khớp tiền tố: hai thuốc có cùng từ đầu dài ≥ 6 ký tự thì coi là alias. Chạy lại `mine.py`. Tỉ lệ alias 15.1% hiện tại chỉ là cận dưới.

**B2. Baseline sao chép họ anh em.** Với query thuốc q, điểm của gen c = 1 nếu c cùng "Gene family" (trong `profile` của `fp_names_rich.json`), hoặc cùng phần chữ đầu ký hiệu gen (≥ 3 chữ), với một đích của q trong train; ngược lại = 0. Phá hoà bằng Pop. Logic xác định họ gen có sẵn trong hàm `fam()` của `famcheck.py`. Báo cáo cột này cạnh nncopy trong bảng 6.1.

**B3. Baseline hậu tố tên thuốc.** Với mỗi hậu tố INN (lấy 4–6 ký tự cuối của tên thuốc), tính phân bố đích hoặc bệnh của *các thuốc khác cùng hậu tố trong train*, rồi dùng làm điểm. Nếu FL++ vẫn thắng baseline này ở lát thuốc→bệnh, luận điểm "FL++ không chỉ đọc danh pháp" đứng được.

**B4. Kiểm soát hoán vị text (mục 6.4).** Đây là phép thử quan trọng nhất cho câu hỏi "text đóng góp gì".

**B5. Kiểm tra giai thoại.** Với mỗi cặp giai thoại, grep trong `valid.txt` và `train.txt` (cả các dạng muối) để chắc cặp đó không có mặt.

**B6. Bằng chứng ngoài** cho 6–8 cặp: nhãn thuốc FDA/EMA, DrugBank, ChEMBL. Ghi nguồn và năm.

### 6.4. Kiểm soát hoán vị text: cách làm cụ thể

**Ý tưởng** (theo Sakai et al. 2023): tráo hàng text giữa các node **cùng loại**, sao cho không node nào giữ text của mình, rồi chấm lại.
- Nếu MRR ở lát thuốc→đích/chỉ định sụt mạnh (về gần Pop hoặc KLaR), FL++ đang dùng text **đặc thù cho từng thực thể**.
- Nếu gần như không đổi, "lợi ích của text" thực chất chỉ là prior theo loại node.

**Lưu ý kỹ thuật quan trọng:** checkpoint FL++ chứa ngay trong `state_dict` các bảng `name_table.weight` [16201, 768], `graphtext_table.weight` [16201, 768], và **`struct_emb.weight` [16201, 384]**. Bảng cuối là embedding riêng từng node, học từ cấu trúc. Vì vậy:
- Phải hoán vị **sau** `load_state_dict`. Nếu hoán vị file `.npy` trước khi nạp, checkpoint sẽ ghi đè lên.
- Cũng phải hoán vị `gt` truyền vào `EvalContext(full_graphtext_emb=gt)`.
- Nên chạy **ba biến thể**:
  1. Chỉ hoán vị `name_table`.
  2. Hoán vị cả `name_table` lẫn `graphtext_table`.
  3. Như (2), cộng thêm đặt `struct_emb` = 0.

  Biến thể 3 cho biết mô hình còn lại gì khi không có cả text lẫn ID.

**Khung code** (dựa trên nhánh `flpp` của `dump_ranks.py`):
```python
# sau: m = build_model(args, kg, gt, nm); m.load_state_dict(ckpt["state_dict"], strict=False)
import numpy as np, torch
TYPE = np.array([typ(str(kg.kg.index2entity[i])) for i in range(kg.num_nodes)])  # typ() như trong score_new_edges.py
rng = np.random.default_rng(0); perm = np.arange(kg.num_nodes)
for t in set(TYPE):
    idx = np.where(TYPE == t)[0]; p = rng.permutation(idx)
    while (p == idx).any(): p = rng.permutation(idx)      # derangement: không node nào giữ text của mình
    perm[idx] = p
P = torch.as_tensor(perm)
with torch.no_grad():
    m.name_table.weight.copy_(m.name_table.weight[P])                  # biến thể 1
    m.graphtext_table.weight.copy_(m.graphtext_table.weight[P])        # biến thể 2
    gt = gt[perm]                                                      # cho EvalContext
    # m.struct_emb.weight.zero_()                                      # biến thể 3
# rồi: ctx = EvalContext(..., full_graphtext_emb=gt, ...); emb,_,_ = embed_all(...); full_ranks(...)
```

Chưa ai kiểm hành vi của checkpoint khi đầu vào bị hoán vị, nên hãy chạy trên toàn bộ test trước để xem MRR tổng thay đổi thế nào. Sau đó mới tách theo lát cắt bằng `perquery_kegg50k.npz` (cột `qrel`, `side` và các cờ rò rỉ).

---

## 7. Viết vào bài báo như thế nào

### 7.1. Cấu trúc đề xuất cho phần Case study

1. **Một đoạn "vì sao Kegg50k"** (mục 3). Nói rõ leak 0.997 là của code gốc, còn dưới giao thức FL++ baseline đường tắt mạnh nhất chỉ đạt 0.225. Nêu lỗi cắt cụt ID.
2. **Case study A, prospective rediscovery:** định nghĩa cạnh mới (mục 5.1), bảng chính, query minh hoạ, ba thí nghiệm phụ.
3. **Case study B, retrospective drug-centric analysis:** bảng 6.1 có thêm cột họ anh em và hậu tố, hoán vị text, 4–5 giai thoại sạch, và **chủ động** nêu các giai thoại bị loại cùng lý do.
4. **Giới hạn:** hoàn thiện họ gen; Hetionet và SuppKG không có lợi thế tương tự; Kegg50k được dựng năm 2018 và có lỗi cắt cụt; các cạnh thuốc→bệnh mới phần lớn là KEGG bắt kịp chỉ định cũ.

### 7.2. Bảng chính của case study A (mẫu)

| Tập | Chiều | n cạnh / n query | FL++ | KLaR | nncopy | PPR | PC | Pop | Δ (FL++ − tốt nhất) [CI95 theo thực thể] |
|---|---|---|---|---|---|---|---|---|---|
| Thuốc→bệnh sạch | thuốc → ? bệnh | 1,103 / … | | | | | | | |
| | bệnh → ? thuốc | | | | | | | | |
| Bệnh→gen | bệnh → ? gen | 1,016 / … | | | | | | | |
| | gen → ? bệnh | | | | | | | | |
| Bệnh→gen, năm ≥ 2019 | cả hai | 275 / … | | | | | | | |

Thêm một cột "% thắng Pop theo cạnh" (W/L), vì người đọc hiểu nó dễ hơn MRR.

### 7.3. Câu nên viết và câu không nên viết

| Nên | Không nên |
|---|---|
| "FL++ recovers links curated into KEGG after the training snapshot better than popularity, path-based and structure-only baselines." | "FL++ discovers new drug indications." (Phần lớn là chỉ định cũ mà KEGG mới ghi nhận) |
| "On drug-target queries, a majority of wins are within-family completions; excluding them, FL++ still outperforms KLaR by +0.20 MRR." | Trình bày Ixabepilone→TUBB2A như một phát hiện |
| "On Hetionet and SuppKG, FL++ does not outperform a name-neighbour copy baseline / popularity." | Bỏ qua Hetionet và SuppKG |
| "We report popularity and nearest-neighbour baselines, which prior time-split studies omit." | Chỉ so với KLaR |

---

## 8. Checklist và các bẫy thường gặp

**Checklist:**
- [ ] A0: `kegg_test` khớp rank 0.0 (đã đạt)
- [ ] Ghi tiêu chí thành công (mục 5.4) trước khi chạy A1
- [ ] A1: chạy 5 tập × typed 0/1 với FL++ 3 seed, KLaR 3 seed, Pop, CN
- [x] A3: thêm PC/AA, nncopy, PPR vào script; chạy lại (2026-12-02, xem `case-study/kegg50k/out/A3_ket_qua.md`: tiêu chí 1 KHÔNG đạt — PPR/nncopy ngang FL++)
- [ ] A4a: phép thử CHRM5 so với ADCY7, tách theo split
- [ ] A4b: hồ sơ chỉ có tên (encode lại)
- [ ] A5: top-20 cho 4 query minh hoạ
- [ ] (Tuỳ chọn) A1 với BERT và Flan-T5 để có 9 checkpoint
- [ ] B1: mở rộng alias, chạy lại `mine.py`
- [ ] B2, B3: baseline họ anh em và hậu tố tên thuốc
- [ ] B4: hoán vị text, 3 biến thể
- [ ] B5, B6: kiểm tra giai thoại trong valid/train, lấy bằng chứng ngoài

**Bẫy:**
1. **Quên lọc các đáp án mới khác của cùng query.** Script đã xử lý; nếu viết code riêng thì đừng quên.
2. **Gộp hai chiều thành một MRR.** Pop chênh từ 0.004 đến 0.060 tuỳ chiều, nên số gộp sẽ che mất bức tranh thật.
3. **Bootstrap theo cạnh.** Phải theo thực thể query (script đã làm).
4. **So FL++ không ràng buộc kiểu với baseline có ràng buộc kiểu** mà không nói ra. Hãy báo cáo cả `--typed 1`. Ví dụ ixazomib: top-3 của FL++ là PSMB5 và proteasome, tức sai loại node.
5. **Dùng cạnh `truncation_fix` làm cạnh mới.** Đó là các cạnh đúng của lỗi cắt cụt, không phải cạnh mới. Script chỉ dùng chúng để lọc.
6. **Hoán vị text trước khi `load_state_dict`.** Checkpoint sẽ ghi đè (mục 6.4).
7. **Chọn giai thoại sau khi nhìn kết quả.** Dùng quy tắc ở mục 5.7 và 6.2.
8. **File trong scratchpad có thể mất.** Mọi thứ cần dùng đã được chép vào `case-study/kegg50k/` và `research_notes/Case study mới cho FuseLinker/data_*`. Các file tải về từ KEGG/DBCLS (dùng để dựng lại tập cạnh mới) thì không được chép; nếu cần tái lập, chạy lại `a1…a14.py` sau khi sửa đường dẫn `DL` trong `kg.py`.

---

## 9. Pha hai: PrimeKG và Hetionet (khi còn thời gian)

Cả hai dùng **DrugCentral** làm nguồn kiểm theo thời gian (CC BY-SA 4.0; ngày phê duyệt FDA tới 2026-03-26; ánh xạ qua DrugBank ID). Kết quả đếm ánh xạ nằm trong `research_notes/Case study mới cho FuseLinker/data_temporal/*.out`.

| Phương án | Dữ liệu | Vướng mắc | Cách xử lý |
|---|---|---|---|
| **PrimeKG P1**: thuốc đang thử nghiệm năm 2021, được duyệt sau đó | 48 thuốc đã là node PrimeKG, 44 chỉ định mới (ví dụ belzutifan → von Hippel–Lindau, inclisiran → xơ vữa động mạch, lecanemab → AD) | Hồ sơ thuốc chứa text thử nghiệm lâm sàng ("Lecanemab … in clinical trials for … Alzheimer's disease"); ít nhất 10/44 cặp bị lộ | Chạy hai nhánh: hồ sơ gốc và hồ sơ đã gỡ Description/Indication/trial (encode lại, thay `name_table`). n = 44, nên chỉ là bằng chứng phụ |
| **Hetionet H1**: hợp chất mới sau 2017 | 437 hợp chất mới; 162 cặp chỉ định, 2,515 cặp đích | Phải nối node mới vào bảng embedding; đáp án là hub (bậc trung vị 402); trên Hetionet nncopy vượt FL++; checkpoint có sẵn không phải config chính | Hồ sơ Hetionet chỉ có tên nên không rò. Giới hạn tập headline ở phê duyệt 2023–2025 (khoảng 38 hợp chất có chỉ định, khoảng 116 có đích) để tránh việc encoder đã thấy tên thuốc khi pretrain |

**SuppKG:** không nên dùng làm case study "FL++ mạnh". Không có lát cắt nào FL++ thắng rõ, và dữ liệu mới (SuppKG v2) nhiễu.

---

*Liên kết: báo cáo đầy đủ [Case study mới cho FuseLinker.md](Case%20study%20m%E1%BB%9Bi%20cho%20FuseLinker.md) · ghi chú nghiên cứu `research_notes/Case study mới cho FuseLinker/` · kết quả hai case study cũ: [case_study_1_primekg_cold_start.md](case_study_1_primekg_cold_start.md), [BAO_CAO_case_study_2.md](../case-study/suppkg/BAO_CAO_case_study_2.md)*
