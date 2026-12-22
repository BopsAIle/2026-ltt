# Ablation theo thành phần — PrismLink-Lite (PubMedBERT)

Δ là trung bình của hiệu **theo từng hạt giống** so với cấu hình đầy đủ cùng hạt giống. Dấu âm = bỏ thành phần đó làm mô hình **kém đi** (tức thành phần có ích).

## KEGG50k

Cấu hình đầy đủ: MRR 0,6169 ± 0,0003 (3 hạt giống)

| Biến thể | Cờ | #seed | MRR c4 | Δ trung bình | Δ (s42) | H@1 | H@10 | MR | c2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bỏ toàn bộ 5 kênh cấu trúc | `--use_struct_pairwise 0` | 3 | 0,5647 | −0,0521 | −0,0457 | 0,4839 | 0,7170 | 98 | nan |
| bỏ nhánh RotatE | `--use_rotate 0` | 3 | 0,6198 | +0,0029 | +0,0063 | 0,5384 | 0,7730 | 80 | nan |
| bỏ embedding định danh E_id | `--use_e_id 0` | 3 | 0,5993 | −0,0176 | −0,0257 | 0,5129 | 0,7643 | 80 | nan |
| bỏ Stage-1A InfoNCE | `--stage1a_steps 0` | 3 | 0,6154 | −0,0015 | −0,0026 | 0,5332 | 0,7712 | 72 | nan |

## Hetionet

Cấu hình đầy đủ: MRR 0,1254 ± 0,0002 (3 hạt giống)

| Biến thể | Cờ | #seed | MRR c4 | Δ trung bình | Δ (s42) | H@1 | H@10 | MR | c2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|

