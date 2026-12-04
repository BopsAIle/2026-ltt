# Local slice mining: where FL++ beats trivial, structural and text baselines robustly (existing checkpoints only)

Setup and provenance (applies to every section below)
- No training was done. The GPU was busy with another user's job (22.4 GB of 24 GB in use by `/home/hhbach/...aiGenDetection` at start), so every inference ran on CPU from the existing `best.pt` / `best_model.pt` files.
- Reloaded checkpoints reproduce the logged c4 full-filtered MRR:
  - Kegg50k FL++ `best_pubmedbert_rich/seed{42,43,44}_full1vsall`: 0.4884 / 0.4942 / 0.4899.
  - Kegg50k KLaR seeds 42/43/44: 0.3267 / 0.3019 / 0.3279. The json says 0.3264 / 0.3019 / 0.3279; the 0.0003 gap on seed 42 is probably tie handling.
  - Hetionet FL++ `alt-gate_hybrid_pubmedbert_rich/seed{42,43,44}_iter1b600`: 0.0527 / 0.0536 / 0.0518.
  - Hetionet KLaR: 0.0520 / 0.0483 / 0.0465.
  - Pop: Kegg 0.0711, Hetionet 0.0368.
  - SuppKG and PrimeKG reuse the saved case-study rank files (SuppKG FL++ and KLaR, 3 seeds each; PrimeKG seed 42).
  - Hetionet uses `alt-gate_hybrid_iter1b600` because `best_iter1b600` (0.055) has no checkpoint.
- Protocol: full filtered ranking against train+valid+test, ties counted as half, head queries first then tail queries. This is identical to `fuselinker_plus/evaluate.full_ranks`.
- Baselines added in this study. All of them are **type-constrained**: candidates = nodes that fill slot (r, side) in train, plus the answer. FL++ is not type-constrained, so these baselines are deliberately stronger than FL++'s setting.
  - **Pop**: relation-slot popularity.
  - **PC**: number of distinct 2-hop paths q–x–c in the undirected train graph, with Pop as tie-break.
  - **AA**: Adamic-Adar version of PC.
  - **textcos**: cosine of `fp_name_rich` PubMedBERT vectors.
  - **nncopy**: text-kNN copy. Take the 10 nearest neighbours of the query by name embedding and score c by Σ sim·1[(q′, r, c) ∈ train]. This is a no-learning "copy the edges of similarly named nodes" baseline.
- Leak flags per query:
  - `lex`: the answer's short name (gene symbol, or the name before " (") appears as a whole word in the query's profile/name, or the other way round.
  - `pair`: q and a are already linked in train by any relation, in either direction.
  - `alias`: a node with the same normalised name, salt/hydrate words stripped (e.g. "Ixazomib citrate" → "ixazomib"), carries the same edge in train.
  - **CLEAN** = none of the three.
  - `2hop` flag = the answer has at least one 2-hop train path to the query.
- Cosine-based alias detection is unusable here. The PubMedBERT name vectors are extremely anisotropic: random-pair cosine median is 0.967 (Kegg), 0.982 (Hetionet) and 0.960 (SuppKG), and nearest-neighbour cosine is ≥0.99 for 92% of Kegg nodes. That is why alias detection uses name normalisation instead.
- Scripts and outputs live in the session scratchpad. They are not durable, so copy them if needed. All under `/tmp/claude-1007/-home-anhlq-Documents-2026-ltt/27c5d958-2ab9-4a55-96f0-9de1c2740f49/scratchpad/cs3_mining/`:
  - scripts: `dump_ranks.py`, `mine.py`, `examples.py`, `primekg_rel.py`, `primekg_check.py`, `famcheck.py`, `famex.py`
  - tables: `slices_<ds>.csv`
  - per-query arrays: `perquery_<ds>.npz`
  - console outputs: `out_*.txt`
  - rank files: `ranks/`

## Q1. Per relation × direction and per answer-degree bucket: FL++ vs KLaR vs Pop (and structural/text baselines), with paired statistics

### Takeaway
FL++'s advantage is large and robust only on **Kegg50k** (+0.10 MRR over the best per-slice baseline overall, CI [0.093, 0.112]) and on a few **Hetionet compound↔gene** slices (CbG, CdG, CuG; +0.03 to +0.14). On **SuppKG** FL++ ≈ Pop everywhere. On **Hetionet overall**, the trivial text-kNN copy baseline (0.060) actually **beats** FL++ (0.053).

### Cited Findings
**Overall c4 (MRR; FL++ is the mean of 3 seeds)** — [slices_kegg50k.csv / slices_hetionet_aligned.csv / slices_suppkg_v1.csv](file:///tmp/claude-1007/-home-anhlq-Documents-2026-ltt/27c5d958-2ab9-4a55-96f0-9de1c2740f49/scratchpad/cs3_mining/)

| dataset | FL++ | KLaR | Pop | PC | AA | nncopy | textcos | FL++ − best baseline [95% bootstrap CI] | W/L FL++ vs Pop |
|---|---|---|---|---|---|---|---|---|---|
| kegg50k (6,000 q) | 0.491 | 0.319 | 0.071 | 0.225 | 0.226 | 0.388 | 0.040 | +0.102 vs nncopy [0.093, 0.112]; worst seed +0.100 | 5462/425 |
| hetionet_aligned (112,756 q) | 0.053 | 0.049 | 0.037 | 0.039 | 0.040 | **0.060** | 0.010 | −0.007 vs nncopy [−0.008, −0.006] | 68322/44253 |
| suppkg_v1 (67,224 q) | 0.063 | 0.050 | 0.061 | 0.042 | 0.041 | 0.057 | 0.007 | +0.002 vs Pop [0.001, 0.004] | 40640/26449 |
| primekg c4 50k subset (100,000 q) | 0.196 | 0.127 | 0.212 | n/a | n/a | n/a | 0.007 | −0.016 vs Pop | — |

**Kegg50k, per relation, CLEAN queries** (rows with a near-zero or negative margin are listed separately below) — [slices_kegg50k.csv](file:///tmp/claude-1007/-home-anhlq-Documents-2026-ltt/27c5d958-2ab9-4a55-96f0-9de1c2740f49/scratchpad/cs3_mining/slices_kegg50k.csv)

| slice (CLEAN) | n | FL++ (seed min–max) | KLaR | nncopy | PC/AA | Pop | Δ vs best [CI] | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|
| DRUG_TARGET_GENE, drug→? gene | 383 | 0.829 (0.824–0.834) | 0.658 | 0.462 | 0.349 | 0.062 | +0.171 vs KLaR [0.144, 0.200] | 9e-27 |
| DRUG_TARGET_GENE, gene→? drug | 383 | 0.633 (0.628–0.638) | 0.429 | 0.511 | 0.159 | 0.018 | +0.122 vs nncopy [0.090, 0.154] | 4e-19 |
| DRUG_EFFICACY_DISEASE, drug→? disease | 69 | 0.546 (0.517–0.563) | 0.205 | 0.300 | 0.145 | 0.067 | +0.247 vs nncopy [0.152, 0.344] | 5e-6 |
| DRUG_EFFICACY_DISEASE, disease→? drug | 69 | 0.359 (0.354–0.367) | 0.136 | 0.227 | 0.133 | 0.058 | +0.131 [0.056, 0.206] | 1e-6 |
| NETWORK_GENE, network→? gene | 206 | 0.706 (0.690–0.715) | 0.394 | 0.496 | 0.110 | 0.081 | +0.211 [0.159, 0.265] | 6e-10 |
| NETWORK_GENE, gene→? network | 206 | 0.753 | 0.442 | 0.701 | 0.146 | 0.043 | +0.051 [0.002, 0.105] | 0.07 |
| DISEASE_GENE, gene→? disease | 215 | 0.366 | 0.151 | 0.238 | 0.235 | 0.038 | +0.128 [0.083, 0.173] | 5e-9 |
| PATHWAY_GENE, pathway→? gene | 1289 | 0.200 | 0.111 | 0.071 | 0.114 | 0.058 | +0.086 vs AA [0.067, 0.107] | — |

Kegg50k slices where FL++ does **not** win (CLEAN):

| slice (CLEAN) | n | FL++ | best baseline | Δ [CI] |
|---|---|---|---|---|
| PATHWAY_GENE, gene→? pathway | 1289 | 0.498 | **nncopy 0.628** | −0.130 [−0.153, −0.106] |
| DISEASE_PATHWAY, disease→? pathway | 83 | 0.631 | AA 0.668 | −0.036 (n.s.) |
| DISEASE_PATHWAY, pathway→? disease | 83 | 0.268 | AA 0.311 | −0.043 |
| DRUG_TARGET_PATHWAY, pathway→? drug | 225 | 0.191 | AA 0.178 | ≈0 |
| DISEASE_NETWORK | 32 | — | PC/AA | −0.05 to −0.13 |

**Kegg50k by answer degree** (all queries):
- deg ≤2 (618 q): FL++ 0.107 vs AA 0.092, +0.015 [−0.008, 0.040], not significant.
- deg 3–10 (1,481 q): FL++ 0.373 vs KLaR 0.190 / nncopy 0.192, +0.181 [0.165, 0.197].
- deg >10 (3,901 q): FL++ 0.596 vs nncopy 0.520, +0.077 [0.063, 0.091].
- Source: [slices_kegg50k.csv](file:///tmp/claude-1007/-home-anhlq-Documents-2026-ltt/27c5d958-2ab9-4a55-96f0-9de1c2740f49/scratchpad/cs3_mining/slices_kegg50k.csv)

**Hetionet** (relation codes: C = Compound, G = Gene, D = Disease; b = binds, d = downregulates, u = upregulates, t = treats, p = palliates, i = interacts, c = covaries, r> = regulates, a = associates). Source: [out_hetionet_aligned.txt](file:///tmp/claude-1007/-home-anhlq-Documents-2026-ltt/27c5d958-2ab9-4a55-96f0-9de1c2740f49/scratchpad/cs3_mining/out_hetionet_aligned.txt)

FL++ wins clearly on:

| slice | n | FL++ | KLaR | nncopy | Pop | Δ vs best [CI] | worst seed |
|---|---|---|---|---|---|---|---|
| CbG, compound→? bound gene (CLEAN) | 1171 | 0.346 | 0.155 | 0.209 | 0.154 | +0.137 [0.114, 0.160] | +0.130 |
| CuG, gene→? compound | 1874 | 0.263 | 0.150 | 0.105 | 0.066 | +0.112 [0.100, 0.123] | — |
| CdG, gene→? compound | 2110 | 0.236 | 0.133 | 0.091 | 0.065 | +0.102 [0.093, 0.112] | — |
| CdG / CuG, compound→? gene | ~2000 each | 0.090 | — | 0.057 | — | +0.033 [≈0.024, 0.044] | — |

FL++ is not significant or loses on:

| slice | n | FL++ | best baseline | Δ [CI] |
|---|---|---|---|---|
| CtD, compound→? disease | 77 | 0.503 | nncopy 0.466 (AA 0.395, Pop 0.194) | +0.037 [−0.057, 0.137] |
| CtD, disease→? compound | 77 | 0.136 | AA 0.154 | — |
| CpD (palliates), compound→? disease | 38 | 0.374 | nncopy 0.383 | — |
| GiG, gene→? gene | 14,838 | 0.065 | nncopy 0.137 | −0.07 |
| GiG, reverse direction | 14,838 | 0.036 | nncopy 0.103 | — |
| GcG | 6,270 | 0.026 | KLaR 0.051 | — |
| CrC (compound resembles compound) | 654 | 0.169 | AA 0.361 | −0.19 |
| DaG, disease→? gene | 1,236 | 0.219 | nncopy 0.257 | — |
| CbG, gene→? compound | 1,187 | 0.256 | nncopy 0.284 | −0.028 |

Hetionet answer-degree buckets are uninformative: 95% of queries have an answer degree above 10.

**SuppKG** — [out_suppkg_v1.txt](file:///tmp/claude-1007/-home-anhlq-Documents-2026-ltt/27c5d958-2ab9-4a55-96f0-9de1c2740f49/scratchpad/cs3_mining/out_suppkg_v1.txt)
- The largest positive margins are small:

| slice | n | FL++ | best baseline | Δ [CI] |
|---|---|---|---|---|
| PRODUCES, ?→tail | 782 | 0.130 | nncopy 0.072 / Pop 0.069 | +0.057 [0.040, 0.076] |
| AUGMENTS, head? | 1,626 | 0.093 | 0.052 | +0.041 [0.030, 0.052] |
| AUGMENTS, tail? | 1,626 | 0.110 | Pop 0.071 | +0.039 [0.026, 0.052] |
| CAUSES, tail? | 2,850 | 0.110 | Pop 0.094 | +0.017 [0.008, 0.024] |

- Pop wins on:
  - TREATS tail? (4,474 q): Pop 0.142 vs FL++ 0.110, −0.032 [−0.040, −0.024].
  - INHIBITS head?: −0.015.
  - INTERACTS_WITH and COEXISTS_WITH, both directions: −0.007.
- c2 (one endpoint unseen, 3,040 q): FL++ 0.062 vs nncopy 0.055, +0.007 [0.001, 0.013].
- `suppkg_v1` has `pair` leak 0.000 and alias 0.006. Unlike the old `suppkg`, which had 39% reverse leakage, the v1 split appears de-duplicated.

**PrimeKG c4 50k subset, per relation**. The rank files come from the case study #1 run (`case-study/primekg/ranks`); PC was computed only for the listed relations. Source: [out_primekg_rel.txt](file:///tmp/claude-1007/-home-anhlq-Documents-2026-ltt/27c5d958-2ab9-4a55-96f0-9de1c2740f49/scratchpad/cs3_mining/out_primekg_rel.txt), [out_primekg_check.txt](file:///tmp/claude-1007/-home-anhlq-Documents-2026-ltt/27c5d958-2ab9-4a55-96f0-9de1c2740f49/scratchpad/cs3_mining/out_primekg_check.txt)
- Large FL++ margins on lex-clean queries:

| relation, query | n | FL++ | Pop | PC | KLaR | W/L vs PC |
|---|---|---|---|---|---|---|
| pathway_protein, protein→? pathway | 517 | 0.379 | 0.027 | 0.336 | 0.051 | 251/172 |
| pathway_protein, pathway→? protein | 517 | 0.216 | 0.024 | 0.114 | — | 318/167 |
| cellcomp_protein, protein→? cellular compartment | 1019 | 0.411 | 0.220 | 0.283 | — | — |
| molfunc_molfunc, head? (GO term→? parent term) | 158 | 0.347 | 0.086 | 0.107 | — | — |
| drug_protein, drug→? protein | 318 | 0.205 | 0.101 | 0.120 | — | 185/103 |
| indication, drug→? disease | 124 | 0.168 | 0.028 | 0.022 | — | — |

- Pop wins on:
  - anatomy_protein_present head? (18,729 q): 0.248 vs FL++ 0.095. This one slice drives the aggregate Pop > FL++.
  - drug_drug both directions (16,406 q each): −0.004 / −0.009.
  - drug_effect: ≈0.

### Inferences
- The robust FL++ wins share one pattern. Given a drug or compound (or a gene for the reverse query), they predict its **molecular targets** or **indications**. This holds on Kegg50k, Hetionet CbG and PrimeKG drug_protein. "Pathway/disease membership" relations that are well explained by shared neighbours (DISEASE_PATHWAY, DRUG_TARGET_PATHWAY, DISEASE_NETWORK, Hetionet CrC/CtD) are where structural baselines match or beat FL++.
- The nncopy baseline is the most important new floor. It beats FL++ on Hetionet overall, on Hetionet GiG/DaG and on Kegg PATHWAY_GENE gene→pathway, i.e. wherever similarly named genes (paralogues in one family) share neighbours. Any case study should report nncopy next to Pop.
- On Kegg50k the FL++ gain is largest for mid-degree answers (3–10). There is no robust gain for answers with degree ≤2.

### Gaps
- PrimeKG: PC/AA/nncopy were computed only for the 8 relations listed. KLaR+NN and text-only rows come from case study #1. No multi-seed runs exist for PrimeKG or Hetionet ablations.
- Hetionet answer-degree buckets were not informative (almost all answers have degree >10). A query-degree split was saved in `perquery_*.npz` (`qdeg`) but not analysed.

## Q2. Is the FL++ Kegg50k pipeline free of the original test-graph leak, and where does FL++ win beyond a 2-hop path baseline?

### Takeaway
Yes, as far as these checks reach:
- FL++ encodes on the train graph only.
- `fp_graphtext_rich_full` was built from the 57,080 train edges.
- Kegg50k has no train/test pair overlap.
- The best no-learning shortcut baseline under FL++'s protocol reaches only MRR 0.225–0.226 (PC/AA), versus 0.997 for the original code's test-graph adjacency baseline.

FL++ beats the 2-hop baselines by a wide margin on drug→target, drug→indication, network→gene and gene→disease queries, including queries that have **no** 2-hop path at all. It does **not** beat them on the pathway-shortcut relations flagged in memory.

### Cited Findings
- `EvalContext` is documented as "the full train graph (never valid/test edges)" and builds its graph from `kg.train_data`. The PPR adjacency is built from `kg.train_data` too. — [fuselinker_plus/train.py, class EvalContext](file:///home/anhlq/Documents/2026-ltt/fuselinker_plus/train.py)
- The graph-text manifest records `"train_edges": 57080`, with full = 57,080 and folds of about 38k. So the neighbourhood verbalisation uses train edges only. — [fp_manifest_rich.json](file:///home/anhlq/Documents/2026-ltt/FuseLinker2026/fuselinker/kegg50k/fp_manifest_rich.json)
- Leak flags over the 6,000 Kegg test queries: pair (q, a linked in train by any relation) **0.000**; lexical (answer name inside query profile) 0.012; same-normalised-name alias 0.151. — [mine.py output](file:///tmp/claude-1007/-home-anhlq-Documents-2026-ltt/27c5d958-2ab9-4a55-96f0-9de1c2740f49/scratchpad/cs3_mining/slices_kegg50k.csv)
- Kegg drug profiles contain only the name (plus `other_names` for 839 of 4,670 drugs), with no indication or mechanism fields. So the PrimeKG-style DrugBank profile leak does not apply here. — [fp_names_rich.json field counts](file:///home/anhlq/Documents/2026-ltt/FuseLinker2026/fuselinker/kegg50k/fp_names_rich.json)
- Under the FL++ protocol, PC MRR is 0.225 and AA 0.226 (type-constrained). FL++ gets 0.491. The original FuseLinker code's test-graph adjacency baseline was 0.997. — [slices_kegg50k.csv](file:///tmp/claude-1007/-home-anhlq-Documents-2026-ltt/27c5d958-2ab9-4a55-96f0-9de1c2740f49/scratchpad/cs3_mining/slices_kegg50k.csv); memory `kegg50k-pipeline-audit.md`
- The shortcut noted in memory reproduces: 86.8% of DRUG_TARGET_PATHWAY and 88.4% of DISEASE_PATHWAY test queries have a 2-hop train path. On exactly these relations PC/AA tie or beat FL++:
  - DISEASE_PATHWAY tail: FL++ 0.641 vs AA 0.672.
  - DISEASE_PATHWAY head: FL++ 0.283 vs AA 0.324.
  - DRUG_TARGET_PATHWAY head: FL++ 0.183 vs AA 0.171.
  - DISEASE_NETWORK head: FL++ 0.778 vs PC 0.829.
- Queries **without** any 2-hop path (3,038 of 6,000): FL++ 0.402 vs PC/AA 0.034, KLaR 0.258, nncopy 0.363. On CLEAN & no-2-hop queries (2,754): FL++ 0.367 vs nncopy 0.344, only +0.024 [0.010, 0.038], because this subset is dominated by PATHWAY_GENE, where nncopy is strong.
- Per relation on CLEAN & no-2-hop queries (FL++ per seed / KLaR per seed / nncopy / Pop):
  - DRUG_TARGET_GENE drug→gene (n=114): 0.783/0.755/0.771 vs KLaR 0.649/0.594/0.653, nncopy 0.387, Pop 0.026.
  - DRUG_EFFICACY_DISEASE drug→disease (n=58): 0.517/0.515/0.554 vs KLaR 0.18–0.22, nncopy 0.318, Pop 0.063.
  - NETWORK_GENE network→gene (n=42): 0.71–0.77 vs KLaR 0.39–0.46, nncopy 0.414.

### Inferences
- The "Kegg50k is leaky" verdict in the earlier report applies to the original FuseLinker code, not to FL++'s pipeline. Kegg50k can therefore be used as a case-study dataset if it is reported with PC/AA/nncopy floors and the alias filter. Caveat: the 3,000-triple test set is small and per-relation n is 32–1,298.
- What FL++ exploits beyond 2-hop paths is mostly **(a) gene-family / drug-class regularities** in text and graph-text (see Q4), and **(b) longer paths**, such as drug→target←other drug→disease. 3-hop baselines were not computed.

### Gaps
- No 3-hop or metapath (e.g. drug–gene–drug–disease) baseline was computed. Some no-2-hop wins could be 3-hop shortcuts.
- The alias detector misses some salt words. "iodide" is not in the list, so Pralidoxime iodide vs Pralidoxime chloride/mesylate (which carry the ACHE edge in train) was not flagged. The 15.1% alias rate is therefore a lower bound.
- Lexical-leak detection is whole-word only. Partial symbol matches are missed, e.g. network "FLT3LG-FLT3-STAT5 signaling" vs gene "STAT5B". KEGG network names often embed member gene symbols, so NETWORK_GENE is probably more leaky than its 5% lex flag suggests.

## Q3. Hetionet and SuppKG: are there specific relations where FL++ clearly beats Pop and KLaR even though the aggregate margin is thin?

### Takeaway
- **Hetionet**: yes. Compound–binds–Gene (compound→gene), and gene→compound for both down- and up-regulation (CdG/CuG), are robust FL++ wins (+0.10 to +0.14, worst seed ≥ +0.097).
- **Hetionet Compound–treats–Disease** is not significant (n=77).
- **SuppKG**: no relation shows a large margin. TREATS (supplement→condition) is a Pop win; only AUGMENTS/PRODUCES show modest, statistically clear gains, and their examples look like text-mining noise.

### Cited Findings
- **Hetionet CbG compound→gene** (biology: which protein a drug physically binds), CLEAN, 1,171 q:
  - FL++ 0.346 (H@10 0.586) vs nncopy 0.209, AA 0.186, KLaR 0.155, Pop 0.154. Δ +0.137 [0.114, 0.160]; W/L vs Pop 912/232, vs KLaR 901/255.
  - No-2-hop subset (404 q): FL++ 0.197 vs Pop 0.135 / KLaR 0.114 / PC 0.011.
  - Source: [out_hetionet_aligned.txt](file:///tmp/claude-1007/-home-anhlq-Documents-2026-ltt/27c5d958-2ab9-4a55-96f0-9de1c2740f49/scratchpad/cs3_mining/out_hetionet_aligned.txt)
- **Hetionet CdG / CuG gene→compound** (biology: which compounds lower or raise this gene's expression in LINCS L1000 cell experiments):
  - CdG: 0.236 vs KLaR 0.133, +0.102 [0.093, 0.112].
  - CuG: 0.263 vs KLaR 0.150, +0.112 [0.100, 0.123].
  - About 92% of queries have a 2-hop path, yet PC is only 0.086–0.095.
- **Hetionet CtD (treats)**, 77 q per direction:
  - compound→disease: FL++ 0.503 vs nncopy 0.466, AA 0.395, Pop 0.194; +0.037 [−0.057, 0.137].
  - disease→compound: FL++ 0.136 vs AA 0.154.
  - Only one CtD query passes the strict "FL++ ≤10 in all seeds and every baseline >10" filter (Teniposide → lymphatic system cancer).
- **Hetionet failure modes**:
  - GiG (gene–gene interaction, 29,676 q): nncopy 0.137/0.103 vs FL++ 0.065/0.036.
  - CrC: AA 0.36 vs FL++ 0.17.
  - Together these explain why nncopy (0.060) > FL++ (0.053) overall.
- **SuppKG TREATS** (4,474 q per direction):
  - tail?: Pop 0.142 > nncopy 0.128 > FL++ 0.110 > KLaR 0.091.
  - head?: Pop 0.065 vs FL++ 0.061.
  - Source: [out_suppkg_v1.txt](file:///tmp/claude-1007/-home-anhlq-Documents-2026-ltt/27c5d958-2ab9-4a55-96f0-9de1c2740f49/scratchpad/cs3_mining/out_suppkg_v1.txt)
- **SuppKG INTERACTS_WITH** (the supplement–drug interaction relation): FL++ 0.029/0.032 vs Pop 0.035/0.039. Pop wins both directions by about 0.007.
- **SuppKG AUGMENTS** (+0.04): top FL++-only examples are text-mined pairs such as "Naphthaleneacetic Acids → Arctium", "Hydrogen Peroxide → Angelica China" and "Bitter Root ← cylindrospermopsin". FL++ ranks them 1/1/1 while baselines rank them above 30, but they read as plant-hormone/assay noise rather than meaningful supplement biology. — [examples.py output](file:///tmp/claude-1007/-home-anhlq-Documents-2026-ltt/27c5d958-2ab9-4a55-96f0-9de1c2740f49/scratchpad/cs3_mining/examples.py)

### Inferences
- For Hetionet, the defensible story is drug–target binding (CbG). It replicates the Kegg DRUG_TARGET_GENE result on an independent KG. CtD is too small (77 test edges) to support a claim.
- SuppKG should not host a new "FL++ wins" case study. Its best use remains the c2 answer-seen result from case study #2.

### Gaps
- The `suppkg_v1` TREATS→AD slice and the clean directed subset of the older suppkg version were not re-examined.
- No KLaR+NN or text-only ranks exist for Hetionet or SuppKG beyond what is shown.

## Q4. Concrete test triples where FL++ ranks the held-out answer highly and KLaR/Pop/structural/text baselines do not, with leak checks

### Takeaway
Plenty of strong examples exist. However, **most drug→target wins are "gene-family completion"**: the drug already binds siblings of the answer in train (e.g. 7 other tubulins). That is not leakage, but it is a fairly easy inference. Among examples that are not family completion, the best are:
- Kegg Ixazomib citrate → multiple myeloma.
- Quinidine sulfate → atrial fibrillation.
- DPP4 → Anagliptin (the drug-name stem "-gliptin").
- PrimeKG gene→pathway/compartment pairs.

### Cited Findings
Selection rule: CLEAN query; FL++ rank ≤10 in every seed; KLaR median rank and Pop, PC, AA, nncopy and textcos ranks all >30. Ranks are listed as FL++ s42/s43/s44 | KLaR s42/s43/s44 | Pop | PC | nncopy. Source: [examples.py](file:///tmp/claude-1007/-home-anhlq-Documents-2026-ltt/27c5d958-2ab9-4a55-96f0-9de1c2740f49/scratchpad/cs3_mining/examples.py); train-neighbour checks from [famex.py](file:///tmp/claude-1007/-home-anhlq-Documents-2026-ltt/27c5d958-2ab9-4a55-96f0-9de1c2740f49/scratchpad/cs3_mining/famex.py) and a direct read of kegg50k/train.txt.

**Kegg50k DRUG_TARGET_GENE** (3 of 383 clean drug→gene queries qualify; 2 of 383 gene→drug)

| query → answer | FL++ | KLaR | Pop / PC / nncopy | leak check |
|---|---|---|---|---|
| Clofilium phosphate → KCNH2 (hERG potassium channel; clofilium is a class-III antiarrhythmic K⁺-channel blocker) | 1/1/1 | 67/156/818 | 133 / 133 / 136 | Clean. Family completion: train targets are KCND1, KCNH1, KCNT2 (other K⁺ channels). |
| Prinomastat → MMP13 (matrix metalloproteinase) | 4/2/4 | 2/52/42 | 576 / 590 / 579 | Family completion: train targets MMP14, MMP9, MMP3, MMP2. |
| Mipsagargin → ATP2A2 (SERCA2 calcium pump) | 4/1/1 | 497/40/161 | 464 / 464 / 465 | Family completion: train target ATP2A1. |
| DPP4 → Anagliptin (a DPP-4-inhibitor antidiabetic) | 2/3/1 | 64/6/70 | 10112 / 4045 / 4045 | Not family completion: Anagliptin has no train target, only "Type 2 diabetes". FL++'s #1 is Talabostat, another DPP inhibitor. Likely driven by the "-gliptin" naming and the diabetes link. KLaR seed 43 ranks it 6. |
| ACHE → Pralidoxime iodide | 2/5/2 | 150/9/80 | 10092 / 179 / 4025 | **ALIAS LEAK**: Pralidoxime chloride (D00469) and mesylate (D05590) have the ACHE edge in train. Missed by the salt list. Do not use. |

**Kegg50k DRUG_EFFICACY_DISEASE** (4 of 69 clean drug→disease queries qualify; 2 of 69 disease→drug)

| query → answer | FL++ | KLaR | Pop / PC / nncopy | leak check |
|---|---|---|---|---|
| Quinidine sulfate → Atrial fibrillation | 1/3/1 | 4380/385/405 | 210 / 213 / 211 | Clean. No quinidine salt has an AF edge in train; all quinidine salts carry the same SCN-channel targets. Biologically correct: quinidine is a classic AF antiarrhythmic. |
| Ixazomib citrate → Multiple myeloma | 7/1/1 | 1069/4/54 | 40 / 40 / 42 | Clean. Ixazomib (D10130) and the citrate both have only PSMB5 (proteasome subunit) in train; no MM edge. FL++ infers proteasome inhibitor → myeloma, as for bortezomib (a 3-hop pattern). Caveat: FL++'s top-3 for this query are PSMB5, "Proteasome" and PSMB1 (wrong type, untyped ranking). |
| Cinacalcet hydrochloride → Primary hyperparathyroidism | 2/2/5 | 48/194/39 | 8292 / 386 / 386 | Weak: train already has "Secondary hyperparathyroidism" and "Parathyroid carcinoma" for this drug (near-name disease transfer). |
| Cyclophosphamide → Burkitt lymphoma | 3/5/4 | 40/70/19 | 155 / 155 / 156 | Clean. Train has ≥8 other cancers (Hodgkin lymphoma, CLL, AML, B-ALL, myeloma...), so this is "more of the same class". |
| Diabetic neuropathy → Pregabalin | 1/2/3 | 127/215/2445 | 228 / 230 / 230 | Clean. Train has pregabalin → postherpetic neuralgia and fibromyalgia (neuropathic-pain class). |
| Hypertriglyceridemia → Choline fenofibrate | 2/1/6 | 97/72/19 | 658 / 658 / 658 | **Near-alias**: Fenofibrate (D00565) has hypertriglyceridemia in train. "Choline fenofibrate" normalises to "choline fenofibrate", so the alias check missed it. Do not use. |

**Kegg50k other relations**

| relation: query → answer | FL++ | KLaR | Pop / nncopy | leak check |
|---|---|---|---|---|
| NETWORK_GENE: FLT3LG-FLT3-STAT5 signaling → STAT5B | 1/1/1 | 47/29/77 | 166 / 33 | **Partial lexical leak** ("STAT5" is in the network name). |
| NETWORK_GENE: HCMV US28 to GNB/G-PI3K-NFKB → NFKBIA | 1/3/4 | — | — | Partial lexical overlap ("NFKB"). |
| DISEASE_GENE: TBXA2R → Bleeding disorder platelet-type | 2/2/2 | 3/381/32 | 210 / 210 | Clean by flags. Biologically plausible: the thromboxane receptor is a platelet receptor. |
| DISEASE_GENE: CTRC (chymotrypsin C) → Tropical calcific pancreatitis | 3/4/6 | 61/32/39 | 608 / 609 | Clean by flags. |

**Hetionet CbG compound→gene** (25 of 1,171 clean queries qualify). All of these are **family completion**:

| query → answer | FL++ | KLaR | Pop / PC / nncopy | train targets of the drug (same family) |
|---|---|---|---|---|
| Ixabepilone → TUBB2A (tubulin) | 1/1/1 | 146/31/9 | 279 / 83 / 280 | 7 β-tubulins |
| Diclofenamide → CA5A (carbonic anhydrase) | 1/1/1 | 57/5/61 | 141 / 40 / 156 | CA1/2/4/5B/6/12/14 |
| Galantamine → CHRNB2 (nicotinic receptor) | 1/1/2 | 114/145/17 | 438 / 70 / 442 | 10 CHRN subunits |
| Pethidine → GRIN2B (NMDA receptor) | 1/2/1 | 50/133/100 | 186 / 38 / 186 | GRIN1/2A/2C/2D |
| Amantadine → GRIN3B | 2/1/2 | 68/66/53 | 335 / 114 / 343 | GRIN1/2A/2B/2C |
| Fospropofol → GABRG1 (GABA-A receptor) | 2/1/3 | 74/86/87 | 86 / 124 / 92 | GABRA1/2/3/6, GABRB1/2, GABRD, GABRG3 |
| Flavoxate → PDE4C | 1/1/5 | 1877/73/276 | 192 / 321 / 200 | PDE4B/4D/7A/7B/8A/8B |

- The biology of all seven is correct (e.g. galantamine is an Alzheimer's drug acting on cholinergic receptors).

**Family-completion quantified** — [famcheck.py](file:///tmp/claude-1007/-home-anhlq-Documents-2026-ltt/27c5d958-2ab9-4a55-96f0-9de1c2740f49/scratchpad/cs3_mining/famcheck.py)
- "Sibling" = the drug has a train target sharing an NCBI gene-family label or a ≥3-letter symbol stem with the answer.
- Kegg DRUG_TARGET_GENE drug→gene, CLEAN:
  - 65% of queries are sibling cases. On these: FL++ 0.945 vs KLaR 0.790, nncopy 0.514.
  - On the 135 non-sibling queries: FL++ 0.617 vs KLaR 0.414 / nncopy 0.366 / PC 0.278. FL++ − KLaR = +0.202 [0.148, 0.258].
- Hetionet CbG compound→gene, CLEAN:
  - 72% are sibling cases. On these: FL++ 0.416 vs nncopy 0.225, KLaR 0.192.
  - On the 324 **non-sibling** queries: FL++ 0.161 ≈ nncopy 0.167 ≈ PC 0.161 (Pop 0.111, KLaR 0.059). **The Hetionet advantage disappears.**

**PrimeKG c4 subset, lex-clean** (FL++ ≤5; KLaR, Pop and PC all >50) — [out_primekg_check.txt](file:///tmp/claude-1007/-home-anhlq-Documents-2026-ltt/27c5d958-2ab9-4a55-96f0-9de1c2740f49/scratchpad/cs3_mining/out_primekg_check.txt)

| relation: query → answer | FL++ | KLaR | Pop | PC | note |
|---|---|---|---|---|---|
| pathway_protein: AMY1A (salivary amylase) → "Digestion of dietary carbohydrate" | 1 | 70 | 1026 | 1028 | |
| pathway_protein: GLYAT → "Conjugation of benzoate with glycine" | 2 | 395 | 1280 | 1280 | Gene full name "glycine-N-acyltransferase" paraphrases the pathway. |
| pathway_protein: DAO → "Glyoxylate metabolism and glycine degradation" | 3 | 1540 | 452 | 474 | |
| cellcomp_protein: KCNE2 (K⁺ channel subunit) → "voltage-gated potassium channel complex" | 1 | 125 | 154 | 164 | Paraphrase of the gene name. |
| drug_protein: Emricasan (pan-caspase inhibitor) → CASP3 | 1 | 400 | 332 | 346 | |
| drug_protein: Aclidinium (COPD antimuscarinic) → CHRM5 | 1 | 372 | 104 | 62 | |
| indication: Halofantrine → P. falciparum malaria | 5 | 2096 | 258 | 436 | Caution: PrimeKG drug profiles contain DrugBank indication text (case study #1). |
| indication: Tetracycline → chancroid | 1 | 541 | 166 | 238 | Same caution. |

- In the PrimeKG c4 subset, 15.3% of indication queries already have the exact disease name in the drug profile.

### Inferences
- Treat drug→target "discoveries" as **family-level transfer**. They are useful as a sanity case study ("FL++ completes target families that KLaR and path counting miss"), but they will not impress as novel discovery. To be honest, report a "sibling-family copy" baseline next to them; it was not computed here.
- The cleanest single anecdotes are Quinidine sulfate→AF and Ixazomib citrate→multiple myeloma (Kegg drug→indication). Each needs a check that the pair is not in valid (valid triples are filtered but should be checked) and an external citation.
- Do not use: Pralidoxime iodide→ACHE (alias), Choline fenofibrate←hypertriglyceridemia (near-alias), FLT3LG network→STAT5B (lexical), any PrimeKG indication example without stripping indication fields.

### Gaps
- No "sibling-family copy" or drug-class (ATC/name-stem) baseline was computed. It is the obvious next floor for the drug→target slice. Estimated runtime is under 5 min on CPU.
- External evidence (DrugBank/ChEMBL/literature) for the listed pairs was not gathered. That was out of scope (local only).
- Whether held-out pairs appear in valid.txt was not checked per example.

## Q5. Is there a text-ablation or profile-stripping comparison showing text contributes beyond leaks?

### Takeaway
Only partially. The Kegg50k ablations with checkpoints (only-text, only-graphtext, no-gnn, only-ppr, B0, B1) were trained under an older, weaker protocol (about 0.27–0.39 MRR, not `full1vsall`), so they are confounded by training protocol. The `full1vsall`-protocol ablations (`ablation_no_*`, about 0.44–0.50) have **no checkpoints** and no text-free variant. No profile-stripped run exists for any dataset.

### Cited Findings
- **Kegg50k per-relation MRR on CLEAN queries** for the ablation checkpoints, all seed 42 except FL++ — [slices_kegg50k.csv columns MRR_abl_*](file:///tmp/claude-1007/-home-anhlq-Documents-2026-ltt/27c5d958-2ab9-4a55-96f0-9de1c2740f49/scratchpad/cs3_mining/slices_kegg50k.csv)

| model | overall CLEAN | DRUG_TARGET_GENE drug→gene | DRUG_EFFICACY_DISEASE drug→disease |
|---|---|---|---|
| FL++ best | 0.455 | 0.829 | 0.546 |
| no-gnn | 0.352 | 0.723 | 0.419 |
| B1 | 0.308 | 0.714 | 0.285 |
| only-ppr | 0.288 | 0.723 | 0.272 |
| only-text | 0.278 | 0.656 | 0.286 |
| only-graphtext | 0.268 | 0.657 | 0.256 |
| B0 | 0.248 | 0.664 | 0.150 |

- Logged aggregate c4 MRR of these ablations — [results.csv](file:///home/anhlq/Documents/2026-ltt/fuselinker_plus/results/results.csv):
  - checkpointed, old protocol: only-text 0.305, only-graphtext 0.298, only-ppr 0.317, no-gnn 0.385, B0 0.275, B1 0.340, stage1a-only 0.314.
  - `full1vsall` ablations, 3 seeds each, no checkpoint: no_rgcn 0.473–0.478, no_ppr 0.471–0.477, no_struct_emb 0.479–0.485, no_freeze 0.501–0.504, no_branch_gate 0.435–0.449.
  - So no single graph branch is critical at the final protocol.
- SuppKG text ablations (only-text 0.021, no-gnn 0.025) are far below Pop (0.061) and the FL++ best (0.063). They are uninformative. — [results.csv](file:///home/anhlq/Documents/2026-ltt/fuselinker_plus/results/results.csv)
- PrimeKG: case study #1 has text-only and KLaR+NN rows. On c2 answer-seen, FL++ 0.271 vs text-only 0.070 and KLaR+NN 0.072. The suggested indication-stripped rerun was never done. — [T1_mrr_full.csv](file:///home/anhlq/Documents/2026-ltt/case-study/primekg/out/T1_mrr_full.csv); memory `case-study-1-primekg-results.md`
- Text alone as a no-learning scorer (textcos) is near zero everywhere: Kegg 0.040, Hetionet 0.010, SuppKG 0.007. The name-neighbour copy (nncopy) is strong (Kegg 0.388, Hetionet 0.060). So text helps by **grouping similar entities whose edges can be copied**, not by matching query and answer names directly.

### Inferences
- The cleanest available text-contribution evidence is indirect. On Kegg CLEAN queries FL++ beats nncopy by +0.089 [0.078, 0.101] and KLaR (a text+graph model) by about +0.17. On the non-sibling drug→target subset it beats KLaR by +0.20. A proper "text helps beyond leaks" claim still needs one of:
  - a text-free FL++ at the `full1vsall` protocol (training, not allowed here), or
  - an inference-time ablation that zeroes or permutes `fp_name_rich` / `fp_graphtext_rich` rows for the query node in the existing checkpoint. This is cheap (seconds on CPU), but checkpoint behaviour under input permutation is untested.

### Gaps
- The inference-time text-permutation ablation was not run because of time. It is the recommended next step.
- No profile-stripping comparison exists for Kegg, Hetionet or SuppKG.

## Q6. Ranked candidate case studies (dataset + slice + concrete entities)

### Takeaway
Ranked by size of the effect × robustness × leak-cleanliness × story value:
1. Kegg drug→indication.
2. Cross-KG drug→target family completion (Kegg + Hetionet CbG + PrimeKG drug_protein).
3. PrimeKG gene→pathway/compartment annotation.
4. Hetionet gene→perturbing-compound (CdG/CuG).
5. (negative/control) Hetionet GiG and SuppKG TREATS, where trivial baselines win.

### Cited Findings
1. **Kegg50k DRUG_EFFICACY_DISEASE (drug → disease it treats, and the reverse).**
   - Statistics, CLEAN, n=69 per direction:
     - drug→disease: FL++ 0.546 (seeds 0.517–0.563) vs nncopy 0.300, KLaR 0.205, PC 0.145, Pop 0.067. Δ +0.247 [0.152, 0.344], p=5e-6.
     - disease→drug: +0.131 [0.056, 0.206].
     - No-2-hop subset (n=58): FL++ 0.52–0.55 vs KLaR 0.18–0.22.
   - Entities:
     - Quinidine sulfate→Atrial fibrillation: FL++ 1/3/1, KLaR 4380/385/405, Pop 210.
     - Ixazomib citrate→Multiple myeloma: FL++ 7/1/1, KLaR 1069/4/54, Pop 40.
     - Cyclophosphamide→Burkitt lymphoma: FL++ 3/5/4, KLaR 40/70/19, Pop 155.
     - Diabetic neuropathy→Pregabalin: FL++ 1/2/3, KLaR 127/215/2445, Pop 228.
   - Risks: small n; class-level transfer; Kegg profiles have no indication leak.
   - Source: [slices_kegg50k.csv](file:///tmp/claude-1007/-home-anhlq-Documents-2026-ltt/27c5d958-2ab9-4a55-96f0-9de1c2740f49/scratchpad/cs3_mining/slices_kegg50k.csv)
2. **Drug → target protein across three KGs.**
   - Kegg DRUG_TARGET_GENE drug→gene, CLEAN (n=383): 0.829 vs KLaR 0.658, nncopy 0.462, PC 0.349; Δ +0.171 [0.144, 0.200].
   - Hetionet CbG compound→gene, CLEAN (n=1,171): 0.346 vs nncopy 0.209; Δ +0.137 [0.114, 0.160].
   - PrimeKG drug_protein drug→protein, lex-clean (n=306): 0.205 vs PC 0.120 / Pop 0.101.
   - Entities:
     - Kegg: Clofilium phosphate→KCNH2 (1/1/1 vs KLaR 67/156/818), Prinomastat→MMP13, DPP4→Anagliptin.
     - Hetionet: Ixabepilone→TUBB2A, Galantamine→CHRNB2, Diclofenamide→CA5A, Pethidine→GRIN2B.
     - PrimeKG: Emricasan→CASP3 (FL++ 1 vs KLaR 400, Pop 332), Aclidinium→CHRM5.
   - Must disclose: 65–72% of these wins are family completion. On non-sibling queries Kegg keeps +0.20 over KLaR, but Hetionet's advantage vanishes (FL++ 0.161 ≈ nncopy 0.167). Exclude Pralidoxime iodide (alias).
   - Source: [famcheck.py output](file:///tmp/claude-1007/-home-anhlq-Documents-2026-ltt/27c5d958-2ab9-4a55-96f0-9de1c2740f49/scratchpad/cs3_mining/famcheck.py)
3. **PrimeKG protein→pathway / protein→cellular compartment / GO-term hierarchy.**
   - Statistics (lex-clean):
     - pathway_protein protein→pathway: FL++ 0.379 vs PC 0.336, Pop 0.027, KLaR 0.051.
     - pathway→protein: 0.216 vs PC 0.114.
     - cellcomp_protein protein→compartment: 0.411 vs PC 0.283.
     - molfunc_molfunc term→parent term: 0.347 vs PC 0.107.
   - Entities:
     - AMY1A→"Digestion of dietary carbohydrate": FL++ 1, KLaR 70, Pop 1026.
     - GLYAT→"Conjugation of benzoate with glycine": 2 / 395 / 1280.
     - KCNE2→"voltage-gated potassium channel complex": 1 / 125 / 154.
   - Risk: wins are largely name paraphrase (gene full name ≈ pathway/compartment name). These are "annotation completion" stories, not discovery. Single seed.
   - Source: [out_primekg_check.txt](file:///tmp/claude-1007/-home-anhlq-Documents-2026-ltt/27c5d958-2ab9-4a55-96f0-9de1c2740f49/scratchpad/cs3_mining/out_primekg_check.txt)
4. **Hetionet gene→compound expression perturbation (CdG/CuG).**
   - Statistics: CdG 0.236 vs KLaR 0.133 (+0.102 [0.093, 0.112]); CuG 0.263 vs 0.150 (+0.112 [0.100, 0.123]); n about 2,000 each, 3 seeds.
   - Entities:
     - JADE2→Budesonide: 1/1/1 vs KLaR 9/45/45, Pop 73.
     - DDIT4→Chloroxine: 1/1/1 vs 37/7/42.
     - LIPA→Tamoxifen: 2/1/1 vs 10/45/33.
   - Risk: LINCS edges are noisy and hard to validate externally. FL++'s top predictions are promiscuous compounds (Vorinostat, Mitomycin...). Robust statistically but weak as a narrative.
5. **Control / negative case study.**
   - Hetionet GiG: nncopy 0.137 vs FL++ 0.065.
   - Kegg PATHWAY_GENE gene→pathway: nncopy 0.628 vs FL++ 0.498.
   - SuppKG TREATS supplement→condition: Pop 0.142 vs FL++ 0.110.
   - These show where name-neighbour copying or popularity suffices. They are useful as honest limits in the paper.

### Inferences
- If only one case study can be added, the strongest combination of margin, robustness and narrative is **#1 + #2 on Kegg50k**, i.e. "drug-centric completion: targets and indications". The Hetionet CbG and PrimeKG drug_protein replications go next to #2, with the family-completion caveat stated up front.
- Cheap next steps before writing (CPU, each under 10 min, existing checkpoints only):
  - (a) Add a sibling-family copy baseline and a drug-name-stem baseline to the drug→target and drug→indication slices.
  - (b) Expand the salt list (iodide, etc.) and add prefix matching for alias detection (e.g. "choline fenofibrate" → "fenofibrate").
  - (c) Run an inference-time text-permutation ablation on the Kegg checkpoints.
  - (d) Verify that each anecdote's pair is absent from valid.txt.
  - (e) Collect external evidence (DrugBank/ChEMBL) for the 6–8 chosen pairs.

### Gaps
- No ADInt results (not built).
- PrimeKG and Hetionet ablation checkpoints are missing, so seed robustness for PrimeKG slices is unknown (seed 42 only).
- All structural baselines are type-constrained using train slot fillers. An untyped variant would be weaker. FL++ was not type-constrained in any number here.
