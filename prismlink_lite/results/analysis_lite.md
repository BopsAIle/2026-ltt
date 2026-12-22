# Phân tích PrismLink-Lite (C2–C7)

## C3 — Trọng số 5 kênh cấu trúc (trung bình theo quan hệ, đã chuẩn hóa tổng = 1)

| Bộ dữ liệu | ppr_sym_ge2 | aa_2hop | rel_3hop_collab | sim_q | sim_a | blend β |
|---|---:|---:|---:|---:|---:|---:|
| KEGG50k | 0,152 | 0,204 | 0,139 | 0,220 | 0,285 | 0,40 |
| Hetionet | 0,155 | 0,187 | 0,324 | 0,145 | 0,188 | 1,25 |
| PrimeKG | 0,219 | 0,185 | 0,243 | 0,178 | 0,176 | 0,90 |

## C5 — Quy mô tham số và thời gian

| Bộ dữ liệu | Tham số khả huấn (triệu) | trong đó: kênh cấu trúc | Bước | Huấn luyện (s) | Tổng (s) |
|---|---:|---:|---:|---:|---:|
| KEGG50k | 19,55 | 396 | 8224 | 134,2 | 141,9 |
| Hetionet | 9,64 | 572 | 19456 | 406,2 | 424,9 |
| PrimeKG | 67,33 | 1320 | 1200 | 221,3 | 311,9 |

## C6/C7 — Lát khởi đầu lạnh và phân tầng theo bậc (PubMedBERT, trung bình các hạt giống)

| Bộ dữ liệu | #log | c4 | c1 | c2 | c2:q mới | c2:đáp án mới | c3 | deg≤2 | deg 3–10 | deg>10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| KEGG50k | 3 | 0,6169 | – | – | – | – | – | 0,2012 | 0,4944 | 0,7292 |
| Hetionet | 3 | 0,1254 | 0,1255 | 0,0996 | 0,1975 | 0,0017 | 0,0005 | 0,0160 | 0,0502 | 0,1293 |
| SuppKG | 3 | 0,1099 | 0,1131 | 0,0451 | 0,0884 | 0,0016 | 0,0143 | 0,0034 | 0,0108 | 0,1291 |
| PrimeKG | 1 | 0,3443 | 0,3459 | 0,1745 | 0,1660 | 0,1829 | 0,3224 | 0,1126 | 0,1046 | 0,3543 |

