# Case study #4 — Hetionet gene → hợp chất (CuG / CdG)

Câu hỏi: *"Gene X đang tăng (hoặc giảm) biểu hiện. Trong ~1,524 hợp chất của Hetionet, nên thử
hợp chất nào trước để đảo ngược nó?"* — truy vấn là **gene**, đáp án là **hợp chất**.

Tiền đăng ký: [PREREG.md](PREREG.md) (viết trước khi xem bất kỳ số nào trên khoá CTD).
Kết quả: [out/results_CdG.md](out/results_CdG.md), [out/results_CuG.md](out/results_CuG.md),
phân tầng [out/strata_CdG.md](out/strata_CdG.md) · [out/strata_CuG.md](out/strata_CuG.md),
độ nhạy `out/results_post2018_*.md`, ví dụ [out/examples.tsv](out/examples.tsv).
Tường thuật đầy đủ: `research_notes/Case study thiết thực cho FuseLinker/cs4_results.md`.

## Interpreter

```
PY=/home/anhlq/Documents/2026-ltt/FuseLinker2026/.venv/bin/python   # DGL + fuselinker_plus + klar
cd /home/anhlq/Documents/2026-ltt/case-study/hetionet_cs4
```

## Thứ tự chạy

| Bước | Lệnh | Vào | Ra |
|---|---|---|---|
| 0 | `$PY scripts/s0_check.py` | `out/scored_*.npz` | `out/s0_check.md` — đối chiếu với đợt đo niche cũ |
| 1 | `$PY scripts/s1_map_ctd.py` | `external/ctd/*.gz`, DrugBank | `out/ctd_key.npz` — CTD → node Hetionet |
| 2 | `$PY scripts/s2_build_keys.py` | `out/ctd_key.npz` | `out/keys.npz` + go/no-go |
| 3 | `$PY scripts/s3_fit_lr.py` | train+valid | `out/lr_<REL>.npz` — rephetio LR, fit trên **valid** |
| 4 | `$PY scripts/s4_score.py <REL>` | `keys`, `lr`, `emb_hetionet_s*.pt` | `out/scored_<REL>.npz` (~80s CPU) |
| 5 | `$PY scripts/s5_klar.py <REL>` | checkpoint KLaR | `out/scored_klar_<REL>.npz` (GPU, ~4 phút) |
| 6 | `$PY scripts/s6_analyze.py CdG CuG` | 4 + 5 | `out/results_<REL>.md|csv` + phán quyết (a)/(b) |
| 7 | `$PY scripts/s7_strata.py CdG CuG` | 4 + 5 | `out/strata_<REL>.md`, `out/strata.csv` |
| 8 | `$PY scripts/s8_examples.py CdG CuG` | 4 + 5 | `out/examples.tsv` + bảng "unique finds" |

Chạy lại bước 4 hoặc 5 thì **phải** chạy lại 6–8: chúng chỉ đọc file `.npz`, không tự phát hiện file cũ.

## Biến môi trường

- `CS4_TAG` — chọn biến thể khoá đáp án; chèn vào tên mọi file đọc/ghi.
  `""` = khoá tiền đăng ký; `"_post2018"` = khoá độ nhạy CTD. Dùng ở bước 2, 4, 6, 7, 8.
- `CS4_PMIN` — chỉ ở bước 2: giữ cặp CTD mà **mọi** PMID ≥ giá trị này.
  Biến thể đã chạy: `CS4_TAG=_post2018 CS4_PMIN=29300000` (≈ xuất bản từ 2018, sau Hetionet v1.0).
- `NT` — số thread CPU (mặc định 12 ở bước 4, 8 ở bước 5).

```
CS4_TAG=_post2018 CS4_PMIN=29300000 $PY scripts/s2_build_keys.py
for R in CdG CuG; do CS4_TAG=_post2018 $PY scripts/s4_score.py $R; done
CS4_TAG=_post2018 $PY scripts/s6_analyze.py CdG CuG
```

## Hai quy ước hạng — đọc trước khi so số

`metrics.py` báo **cả hai**, và bảng nào cũng in cả hai:

- **filtered** (`*_strict`, cột "MRR filtered") — bỏ mọi đáp án đúng *khác* của cùng gene ra khỏi
  tập ứng viên trước khi tính hạng. Đây là quy ước của mọi báo cáo trước trong dự án (giao thức `tc`
  trong `data_niche/`), nên **chỉ cột này so sánh được với bảng niche cũ**.
- **retrieval** (cột "MRR (pairs)"/"MRR (gene)") — các đáp án đúng khác vẫn nằm trong danh sách, đúng
  như người dùng thật nhìn thấy. P@k và R@k bắt buộc dùng quy ước này.

`s6_analyze.py` có `assert` chốt 6 số của bảng niche cũ (CdG flpp_s42 0.2306 / pop 0.0653 /
nncopy 0.0904; CuG 0.2625 / 0.0660 / 0.1039). Nếu assert vỡ thì tập ứng viên hoặc quy ước hạng đã
trôi, và không còn so được với bất kỳ báo cáo trước nào — sửa trước khi đọc kết quả.

## Lưu ý khi đọc bảng

- Mọi baseline thưa (`nncopy`, `famcopy`, `mp_*`) được **tie-break theo popularity**
  (`s4_score.py:219`), y như đợt đo niche cũ. Bỏ tie-break đi là làm yếu baseline một cách giả tạo:
  P@100 của `nncopy` trên khoá B tụt từ 0.0188 xuống 0.0075.
- `mp_best` chọn trên **valid**, không bao giờ trên test (`s4_score.py:151-172`); `rephetio_lr` fit
  trên cạnh **valid**. DWPC chỉ dựng từ cạnh **train** (`dwpc.py:37`).
- Bootstrap: 2,000 lần, lấy mẫu lại **theo gene**, ma trận resample chia sẻ (`stats.py`) nên các Δ
  ghép cặp so sánh được với nhau. Chạy lại cho ra số y hệt.
- `out/results_*.md` sinh ngày 2026-12-02 lúc 10:06–10:07 là **bản cũ** (quy ước retrieval, không có
  KLaR, baseline thưa chưa tie-break). Mọi số đã được tạo lại ngày 2026-12-03.
