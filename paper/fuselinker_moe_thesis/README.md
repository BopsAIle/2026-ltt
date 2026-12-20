# Bản đồ án FuseLinker-MoE

Đồ án tốt nghiệp tiếng Việt, một cột, cho kiến trúc **FuseLinker-MoE**:
8 chương + 3 phụ lục, **88 trang** PDF (18 trang phần đầu đánh số La Mã +
70 trang thân bài đánh số Ả Rập).

## Biên dịch

```bash
cd paper/fuselinker_moe_thesis
bash build.sh          # xelatex 3 lượt, ghi build-pass{1,2,3}.log, exit != 0 nếu lượt nào hỏng
```

Yêu cầu: XeLaTeX, font TeX Gyre Termes/Heros, các gói `fontspec`,
`unicode-math`, `pgfplots` (≥ 1.17), `tcolorbox`, `booktabs`, `tabularx`,
`longtable`, `multirow`, `titlesec`, `fancyhdr`, `hyperref`.

Chạy ba lượt là bắt buộc: mục lục, danh mục hình/bảng và mọi `\ref` chỉ ổn
định từ lượt thứ ba.

## Kiểm tra số liệu — `tools/check_numbers.py`

Đây là **bài kiểm thử** của thư mục này. Nó làm bốn việc:

1. Trích mọi số thập phân kiểu Việt (`0{,}6009`), mọi số thập phân viết dấu
   phẩy thường (`84,4`, `1\,401,1`) và mọi số nguyên có dấu phân nhóm
   (`1\,200`) trong các file `.tex` của đồ án.
2. Dựng tập nguồn từ bài báo FL-MoE (`paper/fuselinker_moe_vi/`), báo cáo
   MoE (`fuselinker_moe/BAO_CAO_FUSELINKER_MOE.md`), các file kết quả
   `fuselinker_moe/results/results_*.jsonl` và tập giá trị trích từ bản đồ
   án PrismLink (`tools/sources/numbers_from_prismlink_thesis.txt`).
3. In ra mọi số có trong đồ án mà không có trong tập nguồn — tức là số bịa.
4. Cảnh báo khi một giá trị của PrismLink/FL++ v2 (`0,5954` KEGG50k,
   `0,3529` PrimeKG, `0,1196` Hetionet, `0,0945` SuppKG) xuất hiện trên một
   dòng không hề nói về PrismLink/FL++ v2 — tức là bị gán nhầm cho FL-MoE.

```bash
python3 tools/check_numbers.py                      # quét cả đồ án
python3 tools/check_numbers.py chapters/05_thucnghiem.tex   # quét một file
```

Mã thoát `0` nghĩa là mọi con số đều truy được nguồn. Nếu cần thêm một giá
trị hợp lệ mà script không tự tìm được nguồn (ví dụ một số do tính tay),
thêm nó vào `tools/allow_numbers.txt` kèm chú thích giải thích vì sao.

Trạng thái hiện tại: `exit=0`, tập nguồn 15 817 giá trị, 32 file được quét.

## Nguồn của từng chương

| Phần | Nguồn số liệu và nội dung |
|---|---|
| Mở đầu, Chương 1 | `paper/fuselinker_moe_vi/sections/01_intro.tex`, `02_related.tex`; thể thức và bố cục tham khảo bản đồ án PrismLink |
| Chương 2 (kiểm toán dữ liệu, bốn bộ chuẩn sạch, nhúng hai góc nhìn) | Báo cáo kiểm toán của dự án; `fuselinker_plus/embeddings/verbalize_rich.py`; `paper/fuselinker_moe_vi/sections/03_method.tex` |
| Chương 3 (từ FL++ v2 đến FL-MoE) | `fuselinker_moe/BAO_CAO_FUSELINKER_MOE.md` mục 1–3; `tests/fuselinker_moe/test_fuselinker_moe.py` |
| Chương 4 (kiến trúc, huấn luyện) | `paper/fuselinker_moe_vi/sections/03_method.tex`, `fig_arch.tex`, `fig_path_loo.tex` |
| Chương 5 (đối sánh, cắt bỏ) | `paper/fuselinker_moe_vi/sections/04_experiments.tex`; `fuselinker_moe/results/results_*.jsonl` (lượt `_v4`) |
| Chương 6 (AUC/PR/AURC, giải phẫu MoE) | `paper/fuselinker_moe_vi/sections/04_experiments.tex`, `fig_aurc_roc.tex`, `fig_moe_internals.tex`, `fig_dynamics.tex` |
| Chương 7 (ba nghiên cứu tình huống) | `paper/fuselinker_moe_vi/sections/04b_casestudies.tex`, `fig_casestudies.tex` |
| Chương 8 (kết luận) | Tổng hợp từ Chương 2–7; `05_discussion.tex` |
| Phụ lục A | `paper/fuselinker_moe_vi/sections/07_appendix.tex` |
| Phụ lục B | `fuselinker_plus/embeddings/verbalize_rich.py` (`anchor_text`, `select_neighbours`, `role`); quy tắc làm sạch của dự án |
| Phụ lục C | `paper/fuselinker_moe_vi/sections/07_appendix.tex`; `fuselinker_moe/results/results_*.jsonl` |

Thư mục `paper/fuselinker_moe_vi/`, `fuselinker_moe/`, `fuselinker_v2/` và
`prismlink_lite/` là **chỉ đọc** đối với bản đồ án này. Kết quả của
PrismLink-Lite (lượt `_lite1`, `_lite2`) **không** xuất hiện ở bất kỳ
chương nào.

## Placeholder cần điền trước khi nộp

Mọi chỗ cần điền đều có chuỗi `PLACEHOLDER`; tìm bằng
`grep -rn PLACEHOLDER --include='*.tex' .`

| File | Nội dung cần điền |
|---|---|
| `frontmatter/01_bia1.tex` | Bộ/cơ quan chủ quản, tên trường, khoa/viện, tên ngành, mã ngành, họ tên và mã số học viên, họ tên giảng viên hướng dẫn, khóa/niên khóa, địa danh |
| `frontmatter/02_bia2.tex` | Như trên, thêm họ tên người hướng dẫn khoa học, phản biện 1, phản biện 2, tên hội đồng chấm |
| `frontmatter/03_camdoan.tex` | Họ tên giảng viên hướng dẫn; địa danh, ngày tháng, họ tên tác giả |
| `frontmatter/04_camon.tex` | Họ tên giảng viên hướng dẫn, tên khoa/viện và tên trường; địa danh, ngày tháng, họ tên tác giả |
| `preamble.tex` | `pdfauthor` trong khối `\hypersetup` |

## Cấu trúc thư mục

```
main.tex            chỉ gồm \input, không có nội dung
preamble.tex        lớp tài liệu, font, màu, hộp, lệnh viết tắt (\FLmoe, \cs, \V, \R, ...)
build.sh            biên dịch ba lượt
frontmatter/        bìa 1, bìa 2, cam đoan, cảm ơn, tóm tắt, abstract, viết tắt, ký hiệu
chapters/           00_modau … 08_ketluan
figures/            hình TikZ/pgfplots, mỗi hình một file
appendix/           A_sieuthamso, B_vanban, C_solieu
bib/references.tex  47 mục, môi trường thebibliography thủ công (không dùng BibTeX)
tools/              check_numbers.py, allow_numbers.txt, sources/
```

## Điểm cần biết khi sửa

- Số thập phân viết kiểu Việt: `0{,}6009` trong văn xuôi, `0,6009` trong ô
  bảng. Số có dấu phân nhóm: `1\,200`; nếu có phần thập phân thì viết
  `1\,401{,}1`.
- Không dùng `figure*`/`table*` (tài liệu một cột).
- `\rowcolor` không dùng được trong `tabular*` có `@{\extracolsep{\fill}}`:
  nó chỉ tô nền phần ô, để trắng các khoảng giãn.
- Trang chỉ chứa float được đặt sát lề trên (`\@fptop = 0pt` ở cuối
  `preamble.tex`).
- Sau mỗi lần sửa: `bash build.sh && python3 tools/check_numbers.py`.
