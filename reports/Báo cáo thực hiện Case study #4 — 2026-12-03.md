# Báo cáo thực hiện — Case study #4 (Hetionet gene → hợp chất), 2026-12-03

Báo cáo này ghi **những gì đã làm trong phiên**, theo thứ tự, kèm lệnh, file và kiểm chứng. Kết quả
khoa học và cách diễn giải nằm ở [Case study #4 — kết quả.md](<Case study #4 — kết quả.md>) và
[cs4_results.md](<../research_notes/Case study thiết thực cho FuseLinker/cs4_results.md>).

**Tóm lại trong một câu:** case study #4 hoá ra *đã* được chạy ngày 2026-12-02 nhưng dừng nửa vời
với các bảng kết quả sai lệch; phiên này đóng kín phần đo, thêm ba phân tích còn thiếu, chạy biến thể
độ nhạy tiền cứu, và chốt phán quyết **(a) FAIL, (b) FAIL** cho cả CdG và CuG.

## 1. Phát hiện ban đầu: pipeline đã chạy, nhưng bảng trên đĩa không dùng được

Việc đầu tiên không phải lập kế hoạch mà là đọc trạng thái `case-study/hetionet_cs4/`. Ba điều quan
trọng phát hiện được:

| Phát hiện | Bằng chứng |
|---|---|
| #4 đã chạy 2026-12-02 09:50–10:11, memory ghi sai là "chưa chạy" | timestamp của `out/*`, `PREREG.md` |
| `out/results_*.md` (10:06–10:07) **cũ hơn** `out/scored_*.npz` (10:10–10:11) | timestamp; bảng cũ thiếu cột "MRR filtered" và thiếu KLaR |
| `out/scored_klar_*.npz` thiếu hai trường `*_strict` → `s6_analyze.py` sẽ KeyError | đọc key của npz |

Và quan trọng nhất: **bản `results` cũ làm yếu baseline một cách giả tạo**, vì lần chạy `s4` cuối
cùng (10:10) mới thêm tie-break theo popularity cho các scorer thưa. Hệ quả cụ thể trên khoá B:

| | bản cũ (10:06) | bản đúng |
|---|---|---|
| nncopy P@100 | 0.0075 | **0.0188** |
| famcopy P@100 | 0.0097 | **0.0181** |
| mp_coperturb P@100 | 0.0107 | **0.0183** |

Nếu viết báo cáo từ bản cũ thì kết luận "FL++ thắng nncopy trên khoá ngoài" sẽ sai hoàn toàn.

Cũng trong bước đọc này, một phép kiểm nhanh trên `scored_*.npz` cho thấy phán quyết thật: metapath
đồng-nhiễu `mp_coperturb` đạt MRR 0.3036/0.3457 so với FL++ 0.231/0.262 — tức **ô niche cuối cùng
đã mất**, trước khi viết một dòng kế hoạch nào. Kế hoạch vì vậy được xoay từ "chạy #4" sang "đóng kín
và viết kết quả âm", và bạn đã chọn hướng đó cùng với biến thể độ nhạy duy nhất (PMID ≥ 29.3M).

## 2. Đóng kín phần đo

```
PY=/home/anhlq/Documents/2026-ltt/FuseLinker2026/.venv/bin/python
cd /home/anhlq/Documents/2026-ltt/case-study/hetionet_cs4
$PY scripts/s5_klar.py CdG && $PY scripts/s5_klar.py CuG     # GPU, ~5 phút: thêm trường *_strict
$PY scripts/s6_analyze.py CdG CuG                            # tạo lại toàn bộ bảng
```

Kết quả: `out/results_{CdG,CuG}.{md,csv}` mới, mỗi khoá đủ **19 model** (3 FL++ + 13 baseline +
3 KLaR), cả hai quy ước hạng, phán quyết in tự động từ dữ liệu.

**Chốt chống trôi số.** Thêm `assert` vào `s6_analyze.py`: cột "MRR filtered" của khoá A phải khớp
đúng sáu số của bảng niche cũ (CdG 0.2306 / 0.0653 / 0.0904 và CuG 0.2625 / 0.0660 / 0.1039 cho
FL++ s42 / pop / nncopy). Assert này pass, và nó giải thích luôn chênh lệch −0.02 mà `out/s0_check.md`
ghi nhận hôm 12-02: đó chỉ là chênh lệch giữa hai quy ước hạng (filtered vs retrieval), không phải
lỗi dữ liệu — FL++ đẩy nhiều đáp án đúng lên đầu nên bị quy ước retrieval trừ điểm nhiều nhất.

## 3. Ba phân tích còn thiếu mà PREREG đã hứa

| Việc | File mới | Vì sao cần |
|---|---|---|
| Tách thống kê dùng chung | `scripts/stats.py` | `s6` và `s7` phải dùng **cùng** ma trận resample theo `(n, nb, seed)`, nếu không các Δ ghép cặp không so được với nhau |
| Phân tầng + lăng nhăng + AUROC khớp bậc có CI | `scripts/s7_strata.py` | 11 lát cắt × 2 khoá; cột matched AUROC chính là đối chứng âm khớp bậc PREREG đòi, nhưng trước đó chưa có CI |
| Ví dụ theo quy tắc cố định trước | `scripts/s8_examples.py` | Hạng ≤100 đọc trực tiếp từ danh sách top-100 đã lưu, nên **không cần chấm điểm lại** |

Đồng thời dọn trùng lặp: phần ghép KLaR (căn lại thứ tự gene) được chuyển từ trong `s6` ra
`cs4_common.load_scored()` để `s6`/`s7`/`s8` dùng chung một bản. Sau khi refactor, `results_CdG.md`
sinh lại **giống nhau từng byte** (`diff -q` sạch) — vừa chứng minh refactor không đổi hành vi, vừa
chứng minh bootstrap tái lập được.

## 4. Biến thể độ nhạy tiền cứu (PMID ≥ 29,300,000)

PREREG đòi "mọi PMID ≥ 29.3M" nhưng `keys.npz` chỉ lưu `pmax`; `pmin` đã có trong `ctd_key.npz`.
Thay vì copy script, thêm hai biến môi trường vào chính `s2_build_keys.py`, `s4_score.py`,
`s6_analyze.py`, `s7_strata.py`, `s8_examples.py`:

- `CS4_PMIN` — chỉ giữ cặp CTD mà **mọi** PMID ≥ giá trị này (chỉ dùng ở bước 2);
- `CS4_TAG` — chèn vào tên **mọi** file đọc/ghi, nên biến thể không bao giờ ghi đè khoá tiền đăng ký.

```
CS4_TAG=_post2018 CS4_PMIN=29300000 $PY scripts/s2_build_keys.py
for R in CdG CuG; do CS4_TAG=_post2018 $PY scripts/s4_score.py $R; done
CS4_TAG=_post2018 $PY scripts/s6_analyze.py CdG CuG
CS4_TAG=_post2018 $PY scripts/s7_strata.py CdG CuG
```

Độ phủ (in trước khi chạy tiếp, đúng thủ tục go/no-go của PREREG): **26,403 cặp / 12,828 gene**
(CdG) và **16,638 cặp / 9,851 gene** (CuG) → **GO** cả hai. Tỉ lệ trúng khi bốc bừa tụt từ
0.27%/0.26% xuống 0.14%/0.11%.

## 5. Những gì đo được

Phán quyết tiền đăng ký, in tự động từ dữ liệu, giống nhau trên cả ba khoá (A, B, B hậu-2018) và cả
hai quan hệ: **(a) FAIL** — FL++ thua `mp_coperturb` và `rephetio_lr`; **(b) FAIL** — FL++ thua pop,
nncopy, PPR-rw, mp_best, rephetio_lr ở P@100.

Năm số đáng nhớ nhất:

1. **Khoá A:** `mp_coperturb` (DWPC 3 bước, không học, chọn trên valid, dựng chỉ từ train)
   **0.3036 / 0.3457** so với FL++ **0.231–0.244 / 0.262–0.266**; Δ −0.064 [−0.080, −0.047] và
   −0.071 [−0.088, −0.055]. FL++ vẫn hạ pop/nncopy/PPR-rw/famcopy/KLaR với biên +0.10…+0.22.
2. **Khoá B:** FL++ P@100 0.0161–0.0164 / 0.0124–0.0126, dưới *mọi* baseline trừ text-only.
3. **Đối chứng khớp bậc** (có CI, mới thêm): khoá A FL++ 0.820 [0.802, 0.838] và 0.846, **trên**
   pop 0.714/0.726 — nên FL++ thật sự học được thứ không phải độ phổ biến; nhưng trên khoá hậu-2018
   CuG thì **0.503 [0.496, 0.511]**, CI chứa 0.5, tức ngẫu nhiên.
4. **Không lát cắt nào sống:** 11 lát cắt × 2 khoá × 2 quan hệ. Ô con hậu nghiệm `rdeg = 0` (nơi
   metapath không có đường đi) đúng là làm metapath sụp còn 0.073 — nhưng chỗ trống thuộc về
   `famcopy` 0.164 và `nncopy` 0.150, FL++ 0.163, mọi CI chứa 0 (n = 110).
5. **Ví dụ gần như rỗng:** quét 30,447 gene × 2 khoá theo quy tắc cố định trước được **1** ví dụ
   (CCL2 → Rosuvastatin, khoá LINCS). Bảng "unique finds" đối xứng giải thích vì sao: mỗi seed FL++
   có 48–81 cặp riêng trên khoá B nhưng **ba seed không trùng nhau**, còn KLaR có 125.

## 6. Kiểm chứng đã chạy

| # | Kiểm | Kết quả |
|---|---|---|
| 1 | `s6` không có cảnh báo KLaR; đủ 19 model mỗi khoá | pass |
| 2 | 6 hằng số của bảng niche cũ (assert trong `s6`) | pass |
| 3 | Phán quyết (a)/(b) in tự động từ dữ liệu, không gõ tay | pass |
| 4 | Bootstrap tái lập: chạy lại `s6` cho ra file **giống từng byte** | pass |
| 5 | `s7` tự kiểm: tổng n các tầng `rdeg` = số gene; `mrr_strict ≥ mrr_loose` theo từng gene | pass |
| 6 | `s2` in độ phủ + go/no-go ≥ 300 gene **trước** khi chạy `s4` biến thể | pass (GO) |
| 7 | Ví dụ duy nhất được tính lại **từ embedding thô**, bỏ qua mọi file metric | pass: hạng 9 / 5 / 4, đúng như báo cáo; và đúng là cạnh test bị giữ lại |

## 7. File đã tạo / sửa

**Mã** (`case-study/hetionet_cs4/scripts/`): mới `stats.py`, `s7_strata.py`, `s8_examples.py`;
sửa `cs4_common.py` (thêm `load_scored`), `s2_build_keys.py` (`CS4_PMIN`, `CS4_TAG`),
`s4_score.py` + `s6_analyze.py` (`CS4_TAG`, dùng `stats`, assert chốt số).
`dwpc.py`, `metrics.py`, `s0`, `s1`, `s3`, `s5` **không sửa**.

**Kết quả** (`case-study/hetionet_cs4/out/`): tạo lại `scored_klar_*.npz`, `results_{CdG,CuG}.{md,csv}`;
mới `strata_{CdG,CuG}.md`, `strata.csv`, `keys_post2018.npz`, `scored_post2018_*.npz`,
`results_post2018_*.{md,csv}`, `strata_post2018_*`, `examples.tsv`.

**Văn bản**: mới `case-study/hetionet_cs4/README.md` (thứ tự chạy, biến môi trường, hai quy ước hạng),
`research_notes/Case study thiết thực cho FuseLinker/cs4_results.md` (tường thuật kỹ thuật đầy đủ,
có mục "Sai lệch so với PREREG"), `reports/Case study #4 — kết quả.md` (báo cáo);
`PREREG.md` được **thêm** khối "KẾT QUẢ" ở cuối, phần tiền đăng ký không sửa một chữ.

**Memory**: thêm `case-study-4-hetionet-results.md`, sửa `case-study-4-5-practical-plan.md` (đang ghi
sai "#4 chưa chạy") và `MEMORY.md`.

## 8. Chưa làm, và tại sao

- Hai biến thể độ nhạy CTD còn lại (**mọi loài**; **chỉ PMID ít thông lượng**) — bạn chọn chỉ chạy
  biến thể hậu-2018. Dữ liệu đã nằm sẵn trong `ctd_key.npz` (`*_any_*`, `*_nrow`), mỗi biến thể
  ~80 giây/quan hệ nếu muốn chạy sau.
- **KLaR cho biến thể hậu-2018** (cần GPU ~5 phút).
- Tra PMID của CTD cho từng ví dụ — chỉ còn 1 ví dụ nên giá trị thấp.

Không mục nào trong ba mục trên có khả năng đổi phán quyết.

## 9. Việc tiếp theo nên làm

Hệ quả trực tiếp cho **case study #5**: pilot `disease_protein` phải có **DWPC/metapath** và **đối
chứng âm khớp bậc** trong bảng ngay từ đầu, cạnh nncopy, sibling-copy và PhenoCopy. Dự án đã bị cùng
một cú đánh hai lần — nncopy ở case study #1, DWPC ở #4 — và cả hai lần, baseline rẻ nhất mà bảng
còn thiếu chính là baseline lật kết luận.
