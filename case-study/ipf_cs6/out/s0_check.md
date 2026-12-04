# S0 — kiểm tra tái lập

## hetionet_aligned — CtD: 77 test edges (head-side = query disease → drug)

- FL++ s42: max|Δrank| = 0, MRR mine 0.1382 vs stored 0.1382
- FL++ s43: max|Δrank| = 0, MRR mine 0.1415 vs stored 0.1415
- FL++ s44: max|Δrank| = 0, MRR mine 0.1282 vs stored 0.1282

| model | MRR (head-side) | H@10 | MRR (tail-side, drug→disease) |
|---|---|---|---|
| flpp_s42 | 0.1382 | 0.338 | 0.5110 |
| flpp_s43 | 0.1415 | 0.312 | 0.4955 |
| flpp_s44 | 0.1282 | 0.208 | 0.5019 |
| flppslot_s42 | 0.1610 | 0.338 | 0.5145 |
| flppslot_s43 | 0.1455 | 0.325 | 0.4989 |
| flppslot_s44 | 0.1353 | 0.208 | 0.5076 |
| klar_s42 | 0.0831 | 0.130 | 0.1324 |
| klar_s43 | 0.0730 | 0.156 | 0.1620 |
| klar_s44 | 0.0354 | 0.091 | 0.1820 |
| pop | 0.0490 | 0.143 | 0.1942 |
| struct_aa | 0.1539 | 0.286 | 0.3954 |
| struct_nncopy | 0.1147 | 0.208 | 0.4660 |
| struct_pc | 0.1284 | 0.247 | 0.3657 |
| struct_ppr | 0.1382 | 0.325 | 0.4580 |
| struct_pprrw | 0.1261 | 0.234 | 0.4087 |
| struct_textcos | 0.0670 | 0.091 | 0.1907 |

## kegg50k — DRUG_EFFICACY_DISEASE: 85 test edges (head-side = query disease → drug)

- FL++ s42: max|Δrank| = 0, MRR mine 0.3952 vs stored 0.3952
- FL++ s43: max|Δrank| = 0, MRR mine 0.4092 vs stored 0.4092
- FL++ s44: max|Δrank| = 0, MRR mine 0.3942 vs stored 0.3942

| model | MRR (head-side) | H@10 | MRR (tail-side, drug→disease) |
|---|---|---|---|
| abl_B0 | 0.0726 | 0.212 | 0.1616 |
| abl_B1 | 0.1651 | 0.341 | 0.3177 |
| abl_no-gnn | 0.2463 | 0.447 | 0.4178 |
| abl_only-graphtext | 0.1326 | 0.235 | 0.2520 |
| abl_only-ppr | 0.1979 | 0.376 | 0.2863 |
| abl_only-text | 0.1334 | 0.282 | 0.3057 |
| abl_stage1a-only | 0.2031 | 0.353 | 0.2779 |
| flpp_s42 | 0.3952 | 0.541 | 0.5734 |
| flpp_s43 | 0.4092 | 0.576 | 0.5539 |
| flpp_s44 | 0.3942 | 0.600 | 0.6050 |
| flppslot_s42 | 0.4001 | 0.541 | 0.5964 |
| flppslot_s43 | 0.4244 | 0.588 | 0.5705 |
| flppslot_s44 | 0.4053 | 0.612 | 0.6222 |
| klar_s42 | 0.1749 | 0.329 | 0.2225 |
| klar_s43 | 0.1794 | 0.306 | 0.2457 |
| klar_s44 | 0.1757 | 0.271 | 0.2100 |
| pop | 0.0712 | 0.129 | 0.0605 |
| struct_aa | 0.1310 | 0.247 | 0.1161 |
| struct_nncopy | 0.2778 | 0.412 | 0.3454 |
| struct_pc | 0.1128 | 0.247 | 0.1221 |
| struct_ppr | 0.4041 | 0.600 | 0.5702 |
| struct_pprrw | 0.4266 | 0.600 | 0.5465 |
| struct_textcos | 0.0356 | 0.035 | 0.0759 |
