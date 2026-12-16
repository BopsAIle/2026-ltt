# Case study 8: tái định vị thuốc trên Hetionet theo kiểu FuseLinker (2026-12-10)

Bài FuseLinker có một case study gồm hai bảng: các bệnh dự đoán cho Sorafenib và các thuốc dự đoán cho Parkinson, mỗi dòng kèm NCT hoặc PMID. Case study này làm lại cùng dạng đó với PrismLink (FL++ v2), có thêm ba kiểm soát mà bảng gốc không có:

1. Loại hết cạnh train ra khỏi ứng viên, và đánh dấu riêng các cạnh valid/test. Trong bảng gốc của FuseLinker, "Kidney cancer" là cạnh CtD có sẵn trong Hetionet.
2. Chấm bằng chứng tự động, theo cùng một luật cho mọi truy vấn, kể cả các truy vấn cho kết quả kém.
3. So với tỷ lệ nền (chọn 10 ngẫu nhiên) và với baseline Pop.

## Thiết lập
- Mô hình: `hetionet_aligned`, PubMedBERT, seed 42, tag `_v2_rotres`, train lại với `--save_checkpoint 1`. MRR test 0,1201 trùng đúng bảng chính. Checkpoint nằm ở `fuselinker_v2/runs/hetionet_aligned/pubmedbert_s42_cs8_ckpt/best.pt`. Lần train này có ghi thêm một dòng vào `results_v2.csv` và `results_hetionet_aligned.jsonl`, nhưng hai file đã được khôi phục từ bản sao lưu trong `bak/`.
- Chấm điểm: quan hệ CtD, chỉ dùng đồ thị train. Chế độ thuốc→bệnh xếp hạng 136 bệnh; chế độ bệnh→thuốc xếp hạng 1.524 thuốc.
- Bằng chứng (tra ngày 2026-12-10):
  - ClinicalTrials.gov API v2, khớp chặt: thử nghiệm can thiệp, thuốc hoặc tên đồng nghĩa có trong danh sách can thiệp, bệnh có trong danh sách bệnh hoặc tiêu đề.
  - Văn liệu tra qua Europe PMC (PMID của MEDLINE), vì NCBI E-utilities chặn IP của máy này.

## Kết quả (bảng đầy đủ trong `tables_cs8.tex`)

| Truy vấn | P@10 PrismLink | Tỷ lệ nền | P@10 Pop | p |
|---|---|---|---|---|
| Sorafenib | 10/10 | 0,29 | 4/10 | 2e-6 |
| Imatinib | 10/10 | 0,30 | 4/10 | 3e-6 |
| Thalidomide | 9/10 | 0,30 | 7/10 | 9e-5 |
| Sildenafil | 8/10* | 0,21 | 6/10 | 6e-5 |
| Sirolimus | 9/10 | 0,43 | 6/10 | 2e-3 |
| Metformin | 10/10 | 0,52 | 10/10 | 1e-3 |
| Atorvastatin | 7/10 | 0,37 | 8/10 | 0,03 |
| Valproic acid | 5/10 | 0,27 | 4/10 | 0,09 |
| Alzheimer (bệnh→thuốc) | 6/10 (đọc tay 7/10, thêm 1 liên quan) | 0,14 | 1/10 | 9e-4 |
| Multiple sclerosis | 3/10 | 0,07 | 1/10 | 0,03 |

## Đề xuất đưa vào bài
- **Bảng (a): Imatinib → bệnh.** Thuốc mới, cả 10 dòng có thử nghiệm. Pop chỉ đạt 4/10.
- **Bảng (b): Alzheimer → thuốc.** Bệnh mới, đối xứng với Parkinson trong bài gốc. Pop đạt 1/10.
- **Bảng Sorafenib:** đối chiếu trực tiếp với FuseLinker. Cả 10 dòng là thử nghiệm can thiệp, so với 6/10 thử nghiệm trong bảng gốc.
- **Bảng tổng hợp, bắt buộc phải có:** liệt kê mọi truy vấn đã thử. Hai bảng (a) và (b) được chọn *sau khi* xem kết quả; bảng tổng hợp là thứ giữ cho việc chọn này trung thực.
- **Không chọn:**
  - Metformin: Pop cũng đạt 10/10, nên không phân biệt được mô hình với baseline.
  - Atorvastatin: Pop thắng.
  - Valproic acid và MS: không có ý nghĩa thống kê, hoặc yếu.
  - Sildenafil: phần lớn số trúng là thử nghiệm trị rối loạn cương ở bệnh nhân mắc bệnh đó, không phải trị chính bệnh.

## Hạn chế (cần ghi trong bài)
- **Chỉ có 1 seed.** Chưa kiểm tra độ ổn định của top-10 qua seed 43 và 44 (mỗi seed khoảng 8 phút).
- **Kiểm định cạnh held-out yếu:** ung thư gan cho Sorafenib đứng hạng 18/134, phong cho Thalidomide hạng 38, Galantamine cho Alzheimer hạng 336, Fingolimod cho MS hạng 366. Các dòng "novel" trong bảng phần lớn là thử nghiệm *đã có từ trước khi Hetionet ra đời* (2017). Vì vậy đây là bằng chứng "khớp với thực tế", không phải dự báo tương lai.
- **Đặc thù của thuốc ung thư:** gần như mọi ung thư đều đã có thử nghiệm với Sorafenib hoặc Imatinib. P@10 = 10/10 phần lớn phản ánh việc mô hình biết "thuốc ung thư → bệnh ung thư"; Pop chỉ thua vì nó không phân biệt được loại bệnh.
- **Khớp chặt vẫn để lọt khớp lỏng:**
  - Citalopram bị tính trúng nhờ thử nghiệm escitalopram (bảng (b) đã dùng thử nghiệm citalopram thật, NCT00898807).
  - Pramipexole khớp với thử nghiệm dùng đồng phân R(+) (dexpramipexole).
  - "Hypertension" của Imatinib thực ra là tăng áp động mạch phổi (PAH).
- **Thuốc cho Alzheimer:** gabapentin, sertraline, citalopram và topiramate là thuốc điều trị triệu chứng (kích động, trầm cảm), không làm thay đổi tiến triển bệnh.

## Tái lập
```bash
PY=FuseLinker2026/.venv/bin/python; cd case-study/repurpose_cs8/scripts
CS8_TAG=drugs_all CS8_TOPK=200 $PY score.py drug Compound::DB00398 Compound::DB00331 Compound::DB01041 Compound::DB00203 Compound::DB00619 Compound::DB00877 Compound::DB00313 Compound::DB01076
CS8_TAG=ad_all CS8_TOPK=2000 $PY score.py disease Disease::DOID:10652 Disease::DOID:2377
$PY evidence.py ../out/pred_drugs_all.jsonl; $PY evidence.py ../out/pred_dis_eval.jsonl   # loose + Europe PMC
$PY strict_ct.py ../out/pred_drugs_all.jsonl ../out/pred_dis_eval.jsonl ../out/pred_dis_pop.jsonl
$PY summarize_strict.py   # -> out/summary_strict.md
```
Hai file `pred_dis_eval.jsonl` (top-20 cộng 80 ứng viên ngẫu nhiên, seed 0) và `pred_dis_pop.jsonl` được tạo bằng đoạn Python inline lúc chạy; nội dung đã lưu trong `out/`.

## Cập nhật 2026-12-10 (chiều): 3 seed, baseline AA/PPR, đã chèn vào bài
- Train thêm seed 43 và 44 (MRR test 0,1162 và 0,1224, trùng bảng chính). Checkpoint: `fuselinker_v2/runs/hetionet_aligned/pubmedbert_s{43,44}_cs8_ckpt/best.pt`. Các file kết quả của bài đã được khôi phục từ `bak/*.pre4344`.
- Thêm baseline không học AA và PPR-rw (`scripts/baselines.py`). Bảng trong bài dùng **trung bình hạng của 3 seed** (`scripts/ensemble.py`).
- Bảng tổng hợp đầy đủ nằm ở `out/summary_final.md`.
  - Imatinib 10/10/10 ở cả 3 seed. Sorafenib 10/10/8.
  - Alzheimer không ổn định: 6/3/6, top-10 chỉ trùng 2–3 thuốc giữa các seed; ensemble đạt 5/10.
  - PrismLink ngang hoặc thua ít nhất một baseline ở 6/10 truy vấn (Thalidomide, Sirolimus, Metformin, Atorvastatin, Valproic acid, MS).
- Bài: mục mới nằm ở `paper/fuselinker_plus_vi/sections{,_els}/08b_repurposing.tex`, được gọi từ `main.tex` và `main_elsevier.tex`. Phần giới thiệu và thảo luận có thêm một câu mỗi phần. Bản sao lưu trước khi sửa: `paper/fuselinker_plus_vi/backup_truoc_cs8/`.
- `tables_cs8_seed42_old.tex` là bảng cũ chỉ dùng seed 42, đã được thay bằng bản trong bài.
