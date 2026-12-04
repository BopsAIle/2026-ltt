# Step 0 — does this case study reproduce the earlier niche run?

Earlier run: data_niche/scores_hetionet_aligned.npz, protocol tc, MRR per query (per pair).
This case study, key A: same test edges, candidates = all 1,524 Compound nodes.

## CdG (2110 gene->compound test queries in the earlier file; 2110 pairs here)

| model | earlier tc MRR | this key A MRR (pairs) | diff |
|---|---|---|---|
| flpp_s42 | 0.2306 | 0.2080 | -0.0226 |
| flpp_s43 | 0.2444 | 0.2211 | -0.0234 |
| flpp_s44 | 0.2330 | 0.2125 | -0.0205 |
| pop | 0.0653 | 0.0631 | -0.0022 |
| nncopy | 0.0904 | 0.0522 | -0.0382 |
| ppr | 0.0837 | 0.0785 | -0.0052 |
| pprrw | 0.0910 | 0.0849 | -0.0060 |
| ens | 0.0952 | 0.0940 | -0.0011 |
| ens3 | 0.0944 | 0.0955 | +0.0011 |

## CuG (1874 gene->compound test queries in the earlier file; 1874 pairs here)

| model | earlier tc MRR | this key A MRR (pairs) | diff |
|---|---|---|---|
| flpp_s42 | 0.2625 | 0.2399 | -0.0226 |
| flpp_s43 | 0.2615 | 0.2380 | -0.0235 |
| flpp_s44 | 0.2659 | 0.2427 | -0.0231 |
| pop | 0.0660 | 0.0647 | -0.0013 |
| nncopy | 0.1039 | 0.0588 | -0.0451 |
| ppr | 0.0822 | 0.0789 | -0.0033 |
| pprrw | 0.0934 | 0.0907 | -0.0027 |
| ens | 0.0945 | 0.0999 | +0.0053 |
| ens3 | 0.1008 | 0.1002 | -0.0006 |

