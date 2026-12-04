# Where does FL++ beat the strongest non-learned baselines? Local evidence (existing checkpoints and rank files only)

Setup and provenance (applies to every section below)
- No training was run. The shared GPU was in use by another job (18.4 of 24 GB used, 99% utilisation), so everything ran on CPU.
  - FL++ final embeddings were either reused or dumped on CPU from existing `best.pt` files:
    - Kegg50k: `case-study/kegg50k/emb`.
    - Hetionet: earlier mining scratchpad `.../27c5d958.../cs3_mining/ranks/*_emb.pt`, copied here.
      **Source checkpoint recovered 2026-12-03** (the scratchpad path is gone; identified by matching
      the stored relation weights against every Hetionet `best.pt`, exact hit `max|Δw| = 0`):
      `fuselinker_plus/runs/hetionet_aligned/alt-gate_hybrid_pubmedbert_rich/seed{42,43,44}_iter1b600/best.pt`
      (`graphtext_version='oof'` stage 1, `stage2_graphtext_version='full'` stage 2, `use_ppr=1`).
      Cross-checked independently: `case-study/hetionet_cs4/out/s0_check.md` reproduces the MRR of
      this file exactly on the filtered convention (CdG flpp_s42 0.2306 = 0.2306).
    - SuppKG: `alt-gate_hybrid_pubmedbert_rich/seed{42,43,44}_iter1b600`.
    - PrimeKG: `case-study/primekg/cache/flpp_pubmedbert.pt`, seed 42 only.
- All scripts and outputs are in `research_notes/Case study thiết thực cho FuseLinker/data_niche/` (folder abbreviated as `data_niche/` below).
  - `slice_scorer.py`: Kegg/Hetionet/SuppKG, every test query.
  - `pk_baselines.py`, `pk_analyze.py`, `pk_extra.py`, `pk_alias.py`, `pk_examples.py`: PrimeKG c2.
  - `pk_strip_encode.py`, `dump_emb.py`, `pk_rank_strip.py`: the profile-stripping experiment.
  - `fam_baseline.py`: family-copy baseline.
  - `kegg_no2hop.py`: Kegg CLEAN & no-2-hop slices.
  - `slice_analyze.py`, `collect.py`: slice statistics. Tables are in `slices_<ds>_niche.csv`, `niche_summary_all.csv`, `pk_c2_slices.csv` and `*.txt` logs.
- The stripped name matrices `pk_name_S{1,2}.npy` (380 MB each) were deleted after use. `pk_strip_encode.py` rebuilds them in about 1 min on CPU with the vllm env. FL++ embeddings `emb_*.pt` were kept.
- Ranking: filtered (train+valid+test) with half ties, the same as `fuselinker_plus.evaluate.full_ranks`. Three candidate protocols:
  - **tc** (the headline): candidates = nodes whose *type* fills slot (r, side) in train. FL++ and baselines are both type-constrained. This is the realistic "a scientist only screens genes when asking for genes" setting and the same as case-study #1's `tc`.
  - **sl**: candidates = nodes that already fill slot (r, side) in train, plus the answer. This is `mine.py` typed 2. It is **leaky**: an answer that never filled the slot is still always added, which inflates baselines on rare answers (Kegg answer-degree ≤2: PPR 0.237 under tc vs 0.350 under sl). It is reported only as robustness.
  - **u**: untyped.
- Baselines. All are non-learned unless noted, and all use a relation-popularity tie-break.
  - **Pop**: relation-slot popularity.
  - **nncopy**: copy the r-edges of the 10 name-nearest *seen* nodes, by cosine of PubMedBERT `fp_name_rich`, weighted by cosine.
  - **PPR**: FL++'s own APPNP operator, sym-norm A+I, α 0.15, K 10. Seeded at the query, or at its 10 text-nearest seen nodes when the query is unseen ("nnPPR").
  - **PPR-rw**: random-walk PPR, α 0.15, K 20.
  - **ens / ens3**: rank-percentile fusion of nncopy+PPR-rw (ens) and nncopy+PPR-rw+PPR (ens3).
  - Kegg/Hetionet/SuppKG `sl` also include PC/AA from `data_local_mining`. `u` also includes KLaR (learned; mean over 3 seeds).
  - PrimeKG additionally has: nncopy with k = 1/10/30, nncopy on mean-centred embeddings (nncopyC10), nnPPR-rw10, nnAPPNP10, and the case-study ranks for text-only, KLaR and KLaR+NN.
- **"Best" baseline = the one with the highest MRR inside each slice.** This is chosen after looking at the test data, so it is deliberately generous to the baselines.
- Δ = FL++ (mean reciprocal rank over 3 seeds; PrimeKG seed 42 only) − best baseline.
  - CI = 95% bootstrap, clustered by query entity (2,000 resamples).
  - "Worst seed" = the worst single FL++ seed − best baseline.
  - A slice is called a **robust WIN** when the CI is above 0 under tc **and** the worst seed is above 0.
- Sanity checks:
  - Kegg FL++ s42 untyped 0.4884 and nncopy 0.3885 reproduce the earlier mining.
  - Kegg PPR tc 0.478 matches A3 typed=1 (tail 0.451 / head 0.505).
  - Hetionet FL++ s42 0.0527 reproduces.
  - PrimeKG embeddings re-dumped on CPU match the case-study cache to 2.6e-4 on untouched nodes, and c2 MRR reproduces to 0.2708.
  - Re-encoding the original PrimeKG drug profiles reproduces the stored name vectors (cosine 1.00000).

## Q1. Which rank files allow per-query paired comparison, and which strong baselines had to be computed?

### Takeaway
None of the existing rank files had PPR/nncopy for the cold-start (c2) slices of PrimeKG or SuppKG, and Hetionet had no PPR at all. All of these were computed here on CPU, in 1–25 min each. With them, every dataset can now be compared per query, paired, against the same 3-seed FL++ under the same candidate protocol.

### Cited Findings
- Existing per-query files:
  - Kegg50k test: `case-study/kegg50k/out/kegg_test__typed{0,1,2}_A3.npz` has FL++ ×3, KLaR ×3, Pop, PC, nncopy, PPR and PPR-rw. — [A3_ket_qua.md](file:///home/anhlq/Documents/2026-ltt/case-study/kegg50k/out/A3_ket_qua.md)
  - Kegg/Hetionet/SuppKG: `data_local_mining/perquery_<ds>.npz` has untyped FL++ ×3, KLaR ×3, and typed-2 Pop/PC/AA/nncopy/textcos, plus leak flags (lex/pair/alias), degrees and 2-hop flags. It has no PPR. — [local_slice_mining.md](file:///home/anhlq/Documents/2026-ltt/research_notes/Case%20study%20m%E1%BB%9Bi%20cho%20FuseLinker/local_slice_mining.md)
  - PrimeKG: `case-study/primekg/ranks/*.npz` has FL++/KLaR/KLaR+NN/text/Pop (full + tc) for c2 ∪ c3 ∪ the 50k c4 subset, plus `out/leak_flags.csv`.
  - SuppKG: `case-study/suppkg/out/ranks_*.npz` has untyped ranks only.
- Computed here:
  - `scores_<ds>.npz` for Kegg (6,000 queries, 1 min), Hetionet (112,756 queries, 36 min) and SuppKG (67,224 queries, 52 min; FL++ embeddings were re-dumped from the checkpoints in under 1 min each). Each holds FL++ ×3, Pop, nncopy, PPR, PPR-rw, ens and ens3 under u/tc/sl.
  - `pk_c2_baselines_{orig,S2}.npz` for PrimeKG c2 answer-seen (4,038 queries, ~4 min).

### Inferences
- The case-study comparisons (#1, #2) were run only against Pop, text-only, KLaR and KLaR+NN. The two cheapest non-learned baselines (nncopy and PPR seeded at text-neighbours) were never in the table. Q2 shows they change the verdict.

### Gaps
- PrimeKG has a single FL++ seed. PrimeKG KLaR+NN/text ranks are from case study #1 and were not recomputed.

## Q2. Is the PrimeKG "new node as query" win robust (a) to stripping indication/mechanism text and (b) to the strongest non-learned baselines?

### Takeaway
**(b) No, and decisively.** On PrimeKG c2 queries where the new node is the query and the answer is a seen node (n = 4,038), copying the edges of the 10 text-nearest seen nodes (nncopy10) reaches MRR 0.411. FL++ gets 0.271, so FL++ loses by −0.143 [−0.155, −0.131] under both full and tc ranking. FL++ loses or ties in every relation with n ≥ 30, including "new drug → protein target" (0.114 vs 0.320).

**(a) Yes, but it no longer matters.** Stripping DrugBank indication/mechanism/description from unseen drug profiles leaves the aggregate unchanged (0.2714 → 0.2705), because only 61 of the 4,038 queries involve a drug with such fields. On those 61, FL++ halves (0.117 → 0.060), and nncopy collapses even more (0.260 → 0.076).

### Cited Findings
- **Composition of c2 answer-seen** (n = 4,038 queries, 3,833 unique new nodes). 81% are ontology placements of a new term under an existing parent:
  - anatomy_anatomy 1,085, molfunc_molfunc 594, bioprocess_bioprocess 543, phenotype_phenotype 411, disease_disease 372, cellcomp_cellcomp 192.
  - Only drug_protein (new drug → protein, 332 queries, 318 drugs) and anatomy_protein_present (new gene → tissue, 181) are not ontology relations.
  - Only 71 queries have a "rich" drug profile with description/indication/mechanism fields; 39 unseen drugs have an indication field. — `data_niche/pk_compose.py` output; [pk_analyze.py log](file:///home/anhlq/Documents/2026-ltt/research_notes/Case%20study%20thi%E1%BA%BFt%20th%E1%BB%B1c%20cho%20FuseLinker/data_niche/pk_c2_slices.csv)
- **Main table** (tc, MRR):

  | model | MRR |
  |---|---|
  | FL++ | 0.271 |
  | Pop | 0.074 |
  | text-only | 0.070 |
  | KLaR+NN | 0.072 |
  | nncopy1 | 0.367 |
  | nncopy10 | 0.411 |
  | nncopy30 | 0.356 |
  | nncopyC10 | 0.413 |
  | nnPPR-rw10 | 0.385 |
  | nnAPPNP10 | 0.229 |
  | ens | 0.414 |

  - FL++ − best = −0.143 [−0.155, −0.131]; W/L 1,504/1,967; H@10 0.52 vs 0.63; median rank 9 vs 4.
  - Same verdict under untyped "full" ranking.
  - Source: [pk_baselines_orig.log](file:///home/anhlq/Documents/2026-ltt/research_notes/Case%20study%20thi%E1%BA%BFt%20th%E1%BB%B1c%20cho%20FuseLinker/data_niche/pk_baselines_orig.log), [pk_c2_slices.csv](file:///home/anhlq/Documents/2026-ltt/research_notes/Case%20study%20thi%E1%BA%BFt%20th%E1%BB%B1c%20cho%20FuseLinker/data_niche/pk_c2_slices.csv)
- **Per relation** (tc; FL++ vs best baseline; Δ [CI]):

  | relation | n | FL++ | best baseline | Δ [CI] |
  |---|---|---|---|---|
  | anatomy_anatomy | 1,089 | 0.243 | nncopyC10 0.422 | −0.179 [−0.201, −0.157] |
  | molfunc_molfunc | 598 | 0.385 | nncopy10 0.577 | −0.192 |
  | bioprocess | 568 | 0.252 | ens 0.354 | −0.102 |
  | phenotype | 419 | 0.296 | ens 0.467 | −0.171 |
  | disease_disease | 387 | 0.237 | ens 0.355 | −0.118 |
  | cellcomp | 193 | 0.422 | 0.516 | −0.095 |
  | **drug_protein (new drug)** | 332 | **0.114** | **nncopyC10 0.320** | **−0.206 [−0.251, −0.159]** |
  | anatomy_protein_present (new gene) | 181 | 0.289 | nnPPR 0.339 | −0.050 [−0.109, +0.008] n.s. |

  - The "clean" subset (no word overlap, answer not in profile; n = 1,800) also loses: 0.231 vs 0.384.
  - Source: [pk_c2_slices.csv](file:///home/anhlq/Documents/2026-ltt/research_notes/Case%20study%20thi%E1%BA%BFt%20th%E1%BB%B1c%20cho%20FuseLinker/data_niche/pk_c2_slices.csv)
- **Why nncopy is so strong: sibling copying, not aliasing.**
  - The text-nearest seen node has the *same normalised name* for only 0.1% of queries.
  - But in 35% of queries that 1-NN already carries the exact (r, answer) edge in train. Typical case: a new GO/HPO term whose name-sibling has the same parent (e.g. "type 1F serotonin receptor binding" ← NN "type 1E …" → parent "G protein-coupled serotonin receptor binding").
  - On those 1,422 queries: nncopy10 0.770 vs FL++ 0.420.
  - On the other 2,616: FL++ 0.191 vs ens 0.237, Δ −0.047 [−0.059, −0.034]. FL++ still wins more queries pairwise (W/L 1,390/1,046) and has better H@50 (0.68 vs 0.57).
  - Source: [pk_alias.py](file:///home/anhlq/Documents/2026-ltt/research_notes/Case%20study%20thi%E1%BA%BFt%20th%E1%BB%B1c%20cho%20FuseLinker/data_niche/pk_alias.py)
- **New drugs are mostly DrugBank experimental compounds.** nncopy wins when the name is part of a chemical series:
  - "2-Hexyloxy-6-Hydroxymethyl-Tetrahydro-Pyran-3,5-Diol → ABO": FL++ 2625, nncopy 1 (NN = 4-amino analogue).
  - "CRA_11092 → PRSS1": FL++ 2196, nncopy 1.
  - "WRR-112 → CTSF": FL++ 1214, nncopy 2.
  - FL++ wins when names carry no series signal:
    - GSK-923295 → CENPE: 47 vs 15,246.
    - AM103 → ALOX5AP: 11 vs 2,273.
    - S-(4-bromobenzyl)cysteine → GSTP1: 1 vs 150.
    - (2S)-pyrrolidin-2-ylmethylamine → DPP4: 1 vs 91.
  - Source: [pk_examples.txt](file:///home/anhlq/Documents/2026-ltt/research_notes/Case%20study%20thi%E1%BA%BFt%20th%E1%BB%B1c%20cho%20FuseLinker/data_niche/pk_examples.txt)
- **(a) Stripping experiment.** Inference only: the changed rows of the checkpoint's `name_table` were overwritten with re-encoded profiles under the original global min-max normalisation, then FL++ embeddings were recomputed from the same `best.pt`. 193 unseen drugs were changed. The unseen nodes are isolated, so the other nodes' embeddings are unchanged up to 2.6e-4.
  - S1 (drop Indication + Mechanism): c2 answer-seen 0.2714 → 0.2711; drug_protein rich-profile (n = 61) 0.117 → 0.102, Δ −0.015 [−0.040, −0.002].
  - S2 (name only, "Drug: X."): aggregate 0.2714 → 0.2705; drug_protein (n = 332) 0.114 → 0.104; rich-profile subset 0.117 → 0.060, Δ −0.057 [−0.101, −0.019], median rank 38 → 496.
  - With S2 profiles applied to the baselines too, on the same 61 queries: nncopy10 0.260 → 0.076, nnPPR 0.209 → 0.048. After stripping, FL++ (0.060) ≈ nncopy (0.076) on this tiny subset.
  - Source: [pk_extra.txt](file:///home/anhlq/Documents/2026-ltt/research_notes/Case%20study%20thi%E1%BA%BFt%20th%E1%BB%B1c%20cho%20FuseLinker/data_niche/pk_extra.txt); `dump_pk_S{1,2}.log`
- **How much of the FL++ − Pop gain comes from profiles that name the answer?**
  - 663 of 4,038 queries have the answer named in the query profile. There FL++ is 0.317 vs Pop 0.007.
  - On the other 3,375 queries, FL++ is 0.262 vs Pop 0.087, Δ +0.176 [+0.164, +0.187].
  - So the FL++ > Pop claim of case study #1 is not a leak artefact. It is simply beaten by nncopy (0.403 on those 3,375). — [pk_extra.txt](file:///home/anhlq/Documents/2026-ltt/research_notes/Case%20study%20thi%E1%BA%BFt%20th%E1%BB%B1c%20cho%20FuseLinker/data_niche/pk_extra.txt)
- **Deep recall.** At large cutoffs FL++ is equal or better: H@50 0.762 vs 0.768 (nnPPR) n.s.; H@100 0.830 vs 0.797, Δ +0.033 [+0.020, +0.046].
  - disease_disease H@100: 0.827 vs 0.744, Δ +0.083 [+0.039, +0.129].
  - drug_protein: worse even at H@50 (0.473 vs 0.593, Δ −0.120 [−0.184, −0.058]); n.s. at H@100.
  - Source: [pk_extra.txt](file:///home/anhlq/Documents/2026-ltt/research_notes/Case%20study%20thi%E1%BA%BFt%20th%E1%BB%B1c%20cho%20FuseLinker/data_niche/pk_extra.txt)

### Inferences
- The case-study #1 headline ("FL++ 0.271 vs Pop 0.074 when the new node is the query") should be withdrawn as evidence of practical value. A 10-line non-learned rule (copy the edges of the most similar-named existing nodes) does 50% better.
- The realistic task "a brand-new drug arrives with only a name/description; which proteins should be tested first?" is exactly PrimeKG drug_protein c2. There FL++ needs a median of about 56 candidates before the first true target, while nncopy needs about 21. **FL++ has no niche here.**
- FL++'s only residual advantage on cold-start is deep recall (top-100) on ontology placement where no name-sibling carries the answer. That is not a compelling user task.

### Gaps
- Single FL++ seed on PrimeKG. Only PubMedBERT was checked.
- "Answer named in profile" uses case study #1's lexical flag, so paraphrased mentions are missed.
- The stripping experiment covers drugs only. Disease definitions and gene descriptions were not stripped.

## Q3. Kegg50k, Hetionet, SuppKG: which slices give FL++ a robust win over the best of {Pop, nncopy, PPR, PPR-rw, ens, ens3} (tc), and do they survive the sl/u protocols?

### Takeaway
Under the fair protocol (tc), the robust wins over every non-learned baseline cluster in a few places:
- **Hetionet compound↔gene expression and binding.** Gene→compound for CdG/CuG: +0.14/+0.16 MRR, H@10 roughly doubled. Compound→bound gene (CbG): +0.06.
- **Kegg50k set-membership queries from the set side.** Pathway→member gene +0.067; network→member gene +0.069.
- **Kegg50k queries with no 2-hop path between query and answer**: +0.025 MRR, +0.07 H@10.

SuppKG gives one robust gain, but it is small:
- cold-start "new entity as query", +0.016 MRR;
- the AUGMENTS/PRODUCES relations, +0.04 to +0.06, where the edges look like text-mining noise.

Everything else is a tie or a loss. Kegg as a whole is only +0.018 over PPR, and is a loss under sl. Hetionet as a whole loses to nncopy. Gene→pathway, gene→drug, drug→pathway, pathway→disease, gene–gene relations and every low-degree slice are losses.

### Cited Findings
**Kegg50k (6,000 test queries; FL++ mean of 3 seeds)** — [slices_kegg50k_niche.csv](file:///home/anhlq/Documents/2026-ltt/research_notes/Case%20study%20thi%E1%BA%BFt%20th%E1%BB%B1c%20cho%20FuseLinker/data_niche/slices_kegg50k_niche.csv), [kegg_slices.txt](file:///home/anhlq/Documents/2026-ltt/research_notes/Case%20study%20thi%E1%BA%BFt%20th%E1%BB%B1c%20cho%20FuseLinker/data_niche/kegg_slices.txt), [kegg_no2hop.txt](file:///home/anhlq/Documents/2026-ltt/research_notes/Case%20study%20thi%E1%BA%BFt%20th%E1%BB%B1c%20cho%20FuseLinker/data_niche/kegg_no2hop.txt)

| slice (tc) | n | FL++ | best baseline | Δ tc [CI] | worst seed | Δ sl | H@10 FL/base | median rank FL/base |
|---|---|---|---|---|---|---|---|---|
| ALL | 6000 | 0.496 | PPR 0.478 | +0.018 [+0.007, +0.028] | +0.015 | **−0.027** [−0.046, −0.013] vs PPR | 0.67/0.65 | 3/3 |
| CLEAN & no 2-hop path | 2754 | 0.370 | ens3 0.345 | **+0.025 [+0.011, +0.039]** | +0.024 | **+0.027** [+0.010, +0.044] | 0.56/0.49 | 7/12 |
| PATHWAY_GENE pathway→?gene | 1298 | 0.207 | PPR 0.140 | **+0.067 [+0.040, +0.095]** | +0.059 | +0.014 n.s. | 0.36/0.30 | 27/35 |
| — same, CLEAN & no 2-hop | 1007 | 0.181 | ens3 0.115 | **+0.066 [+0.044, +0.092]** | +0.057 | — | 0.32/0.19 | 35/124 |
| NETWORK_GENE network→?gene | 231 | 0.710 | PPR 0.641 | **+0.069 [+0.014, +0.126]** | +0.055 | +0.007 n.s. | 0.88/0.84 | 1/1 |
| DRUG_TARGET_GENE drug→?gene | 650 | 0.856 | PPR-rw 0.825 | +0.031 [+0.010, +0.053] | +0.027 | −0.014 n.s. | 0.94/0.91 | 1/1 |
| — same, CLEAN | 383 | 0.832 | PPR-rw 0.822 | +0.010 n.s. | — | −0.031 LOSS | — | — |
| DRUG_EFFICACY_DISEASE drug→?disease, CLEAN | 69 | 0.562 | PPR-rw 0.479 | +0.083 [+0.011, +0.156] | +0.050 | +0.010 n.s. | 0.84/0.74 | 2/3 |

Kegg50k losses under tc:

| slice | n | FL++ | best baseline | Δ |
|---|---|---|---|---|
| gene→?pathway | 1298 | 0.501 | nncopy 0.631 | −0.130 |
| gene→?drug | 650 | 0.658 | PPR 0.711 | −0.053 |
| drug→?pathway | 378 | 0.802 | PPR 0.859 | −0.057 |
| pathway→?disease | 86 | 0.287 | PPR 0.405 | −0.118 |
| answer degree ≤2 | 618 | 0.124 | PPR 0.237 | −0.113 |
| query degree ≤2 | 618 | 0.569 | ens3 0.621 | −0.052 |
| query profile long (>p67) | 1978 | 0.548 | nncopy 0.572 | −0.023 |

- Disease→gene and gene→disease: n.s. (+0.033/−0.005).
- The rank-fusion ensembles do **not** beat the best single baseline: ens3 0.455 vs PPR 0.478 on Kegg. So "FL++ ≈ PPR ⊕ nncopy" cannot be shown with naive fusion.
- Drug→target family split, with a new **family-copy baseline** (score = number of the drug's train targets sharing an HGNC family or symbol stem; PPR-rw tie-break). On Kegg CLEAN drug→gene:
  - sibling queries (65%): FL++ 0.946 vs famcopy 0.932, +0.014 n.s.
  - non-sibling (n = 135): FL++ 0.622 vs PPR-rw 0.642, n.s.
  - Source: [fam_baseline.txt](file:///home/anhlq/Documents/2026-ltt/research_notes/Case%20study%20thi%E1%BA%BFt%20th%E1%BB%B1c%20cho%20FuseLinker/data_niche/fam_baseline.txt)
- Temporal check (A3, typed=1 = node-type constrained, KEGG edges added after 2020):
  - drug→?disease (clean, 1,103): FL++ 0.150 vs PPR-rw 0.147 (n.s.).
  - disease→?gene: +0.018 [0.005, 0.031] vs PPR.
  - gene→?disease since 2019: nncopy 0.138 > FL++ 0.129.
  - Source: [A3_ket_qua.md](file:///home/anhlq/Documents/2026-ltt/case-study/kegg50k/out/A3_ket_qua.md)

**Hetionet (112,756 test queries; 3 seeds)** — [slices_hetionet_aligned_niche.csv](file:///home/anhlq/Documents/2026-ltt/research_notes/Case%20study%20thi%E1%BA%BFt%20th%E1%BB%B1c%20cho%20FuseLinker/data_niche/slices_hetionet_aligned_niche.csv), [het_slices.txt](file:///home/anhlq/Documents/2026-ltt/research_notes/Case%20study%20thi%E1%BA%BFt%20th%E1%BB%B1c%20cho%20FuseLinker/data_niche/het_slices.txt)

| slice (tc) | n | FL++ | best baseline | Δ tc [CI] | worst seed | Δ sl / Δ u | H@10 FL/base | H@50 FL/base | median rank FL/base |
|---|---|---|---|---|---|---|---|---|---|
| ALL | 112756 | 0.053 | nncopy 0.059 | **−0.006** [−0.008, −0.004] | — | −0.004 / −0.006 | 0.10/0.10 | 0.25/0.21 | 290/420 |
| CuG gene→?compound (upregulates) | 1874 | 0.263 | nncopy 0.104 | **+0.159 [+0.141, +0.178]** | +0.158 | +0.159 / +0.112 vs KLaR | 0.49/0.19 | 0.80/0.67 | 11/33 |
| CdG gene→?compound (downregulates) | 2110 | 0.236 | ens 0.095 | **+0.141 [+0.125, +0.157]** | +0.135 | +0.141 / +0.102 | 0.45/0.21 | 0.76/0.65 | 13/33 |
| CbG compound→?bound gene | 1187 | 0.344 | ens3 0.286 | **+0.057 [+0.035, +0.080]** | +0.052 | +0.060 / +0.031 | 0.59/0.48 | 0.78/0.68 | 7/12 |
| CdG compound→?gene | 2110 | 0.090 | nncopy 0.057 | +0.034 [+0.013, +0.053] | +0.032 | +0.034 / +0.034 | 0.17/0.10 | 0.42/0.26 | 80/213 |
| CuG compound→?gene | 1874 | 0.091 | nncopy 0.056 | +0.034 [+0.014, +0.054] | +0.031 | same | 0.17/0.10 | 0.38/0.24 | 103/270 |
| Gr>G (regulates) head | 26495 | 0.015 | nncopy 0.009 | +0.006 (tiny) | — | — | — | — | — |

- Hetionet CbG compound→gene, split by family (CLEAN). Sibling = 72% of queries.
  - sibling: FL++ 0.418 vs famcopy 0.360, **+0.058 [+0.018, +0.093]**.
  - non-sibling (n = 324): FL++ 0.162 vs ens 0.216, **−0.054 [−0.090, −0.021]**.
  - Source: [fam_baseline.txt](file:///home/anhlq/Documents/2026-ltt/research_notes/Case%20study%20thi%E1%BA%BFt%20th%E1%BB%B1c%20cho%20FuseLinker/data_niche/fam_baseline.txt)
- Hetionet n.s.:
  - CtD (treats) compound→disease (n = 77): 0.504 vs 0.483.
  - CtD disease→compound: 0.140 vs nncopy 0.114 (H@50 0.62 vs 0.39, but CI includes 0).
  - Cold-start query unseen / answer seen (n = 185): 0.187 vs ens 0.200.
- Hetionet losses:

  | slice | FL++ | best baseline | Δ |
  |---|---|---|---|
  | GiG, ->? direction | 0.036 | nncopy 0.101 | −0.065 |
  | GiG, ?<- direction | 0.065 | nncopy 0.135 | −0.071 |
  | GcG | — | ens3 | −0.011 / −0.017 |
  | DaG | — | nncopy | −0.012 / −0.036 |
  | CrC | 0.17 | ens3 0.27 | −0.098 |
  | query degree ≤10 | — | — | −0.022 to −0.025 |

- PPR is weak on Hetionet even typed (tc MRR 0.017), probably because gene–gene hubs dominate the walk. nncopy is the strongest single floor there.

**SuppKG v1 (67,224 test queries; 3 seeds)**

The re-dumped FL++ embeddings reproduce the case-study #2 rank files exactly in MRR (0.0634 / 0.0637 / 0.0626), with 94.5–94.8% of ranks bit-identical; the rest differ by float noise. Sources: [slices_suppkg_v1_niche.csv](file:///home/anhlq/Documents/2026-ltt/research_notes/Case%20study%20thi%E1%BA%BFt%20th%E1%BB%B1c%20cho%20FuseLinker/data_niche/slices_suppkg_v1_niche.csv), [supp_slices.txt](file:///home/anhlq/Documents/2026-ltt/research_notes/Case%20study%20thi%E1%BA%BFt%20th%E1%BB%B1c%20cho%20FuseLinker/data_niche/supp_slices.txt).

- **Overall**: FL++ 0.065 vs Pop 0.061, +0.004 [+0.001, +0.006] (tc). That is a statistically clear but practically negligible gain. PPR is useless on SuppKG (tc 0.006; PPR-rw 0.022).
- **Cold-start: new node as query, answer seen** (n = 1,520; the case-study #2 slice).

  | model | MRR |
  |---|---|
  | FL++ | 0.126 (worst seed 0.123) |
  | ens | 0.110 |
  | nncopy | 0.109 |
  | Pop | 0.092 |
  | PPR-rw (from text-NN) | 0.056 |

  - Δ +0.016 [+0.005, +0.027], worst seed +0.013. This is a **robust but small WIN**.
  - H@10 0.216 vs 0.193; H@50 0.405 vs 0.324; median rank 119 vs 198.
- Per relation within that cold-start slice (n = 61–203 each, mostly n.s.):

  | relation, direction | n | FL++ | best baseline | Δ [CI] | other |
  |---|---|---|---|---|---|
  | TREATS, new substance → condition | 140 | 0.322 | nncopy 0.300 | +0.022 [−0.012, +0.059] n.s. | H@10 0.45 vs 0.37; median 19.5 vs 45.8 |
  | COEXISTS_WITH, new entity as head | 177 | 0.103 | ens 0.063 | **+0.040 [+0.011, +0.070]** | — |
  | CAUSES, new disease → ? | 107 | 0.235 | nncopy 0.191 | +0.044 n.s. | — |
  | INTERACTS_WITH, new protein ← ?substance | 86 | 0.034 | nncopy 0.077 | **−0.043 [−0.088, −0.004]** | — |

- **Warm relations** (tc):

  | slice | FL++ | best baseline | Δ [CI] |
  |---|---|---|---|
  | AUGMENTS, ->? direction | 0.112 | Pop 0.071 | **+0.042** |
  | AUGMENTS, ?<- direction | 0.098 | nncopy 0.053 | **+0.045** |
  | PRODUCES ->? | 0.136 | nncopy 0.072 | **+0.064 [+0.041, +0.090]** |
  | CAUSES ->? | 0.116 | ens 0.094 | +0.022 |
  | ASSOCIATED_WITH ?<- | — | — | +0.015 |
  | AFFECTS | — | — | +0.008 to +0.010 |
  | TREATS substance→?condition (n = 4,474) | 0.111 | **Pop 0.142** | **−0.031 [−0.039, −0.023]** |
  | INTERACTS_WITH, both directions | — | Pop | −0.006 / −0.007 |
  | INHIBITS ?<- | — | Pop | −0.013 |
  | COEXISTS_WITH, both | — | ens / nncopy | −0.006 to −0.009 |

  - The earlier mining notes found that the AUGMENTS/PRODUCES examples read as text-mining noise (plant-hormone/assay pairs).

### Inferences
- The common denominator of the robust wins is **"one-to-many set membership, queried from the side that has many partners, where the partner set is structured by text-similar families"**:
  - a gene's set of perturbing compounds (LINCS);
  - a compound's set of bound proteins, mostly gene families;
  - a pathway's or network's member genes.
  In these cases FL++ ranks many correct partners near the top, and PPR (dominated by hubs) or nncopy (the query's name says little about its partners) cannot.
- The wins do **not** extend to the *reverse* direction of the same relations (gene→pathway, gene→drug). There nncopy (paralogues share pathways) or PPR (drugs sharing targets) suffice.
- FL++'s edge is mid/high-degree and "no shortcut path" queries. It is consistently **worse** than PPR/nncopy for low-degree nodes and for nodes with long, informative profiles, which is the cold-start-like regime the paper might want to claim.

### Gaps
- Typed-protocol rank fusion was naive (percentile averaging). A tuned non-learned combination, e.g. a logistic blend fitted on valid, was not tried. It might close the Kegg gap.
- No metapath/3-hop baseline (e.g. compound–gene–compound–gene) was computed for Hetionet CdG/CuG. The gene→compound win could partly be a 3-hop "co-perturbation" pattern that a metapath counter would capture.
- Hetionet LINCS (CdG/CuG) labels are known to be noisy. External validation was out of scope.

## Q4. How large is the effect in practical terms (Hit@10/Hit@50, candidates to check before the first true hit)?

### Takeaway
Where FL++ genuinely wins, the practical effect is meaningful only for Hetionet gene→compound. There a scientist would screen about 11–13 candidate compounds instead of 33 to find a true perturbing compound, and the top-10 hit rate roughly doubles (0.45–0.49 vs 0.19–0.21). Kegg wins translate to small top-10 gains (+0.04 to +0.07). PrimeKG cold-start is a practical loss: first-hit median 55 vs 36 candidates for a new drug's targets.

### Cited Findings
- Per-query median rank (FL++ / best baseline, tc) and H@10:

  | slice | median rank | H@10 |
  |---|---|---|
  | Hetionet CuG gene→compound | 11 / 33 | 0.49 / 0.19 |
  | Hetionet CdG gene→compound | 13 / 33 | 0.45 / 0.21 |
  | Hetionet CbG compound→gene | 7 / 12 | 0.59 / 0.48 |
  | Kegg pathway→gene, clean no-2-hop | 35 / 124 | — |
  | Kegg CLEAN & no-2-hop | — | — |

  - Kegg pathway→gene, clean no-2-hop: H@50 0.57 vs 0.36.
  - Kegg CLEAN & no-2-hop, paired: H@10 +0.069 [+0.052, +0.086]; H@50 +0.046 [+0.032, +0.061] (0.755 vs 0.709).
  - Sources: [niche_summary_all.csv](file:///home/anhlq/Documents/2026-ltt/research_notes/Case%20study%20thi%E1%BA%BFt%20th%E1%BB%B1c%20cho%20FuseLinker/data_niche/niche_summary_all.csv), [kegg_no2hop.txt](file:///home/anhlq/Documents/2026-ltt/research_notes/Case%20study%20thi%E1%BA%BFt%20th%E1%BB%B1c%20cho%20FuseLinker/data_niche/kegg_no2hop.txt)
- PrimeKG c2 "first true hit" (min filtered rank over the test answers of each (new node, relation) group, tc):

  | relation | FL++ | nncopy10 | nnPPR | groups |
  |---|---|---|---|---|
  | drug_protein | 55 | 36.75 | 35.5 | 318 |
  | anatomy_anatomy | 13 | 3 | 5 | — |
  | disease_disease | 10 | 9 | 12 | — |

  - Source: [pk_analyze.py](file:///home/anhlq/Documents/2026-ltt/research_notes/Case%20study%20thi%E1%BA%BFt%20th%E1%BB%B1c%20cho%20FuseLinker/data_niche/pk_analyze.py) output.
- Kegg overall (tc): H@10 0.67 vs 0.65, H@50 0.83 vs 0.83, median rank 3 vs 3. Practically indistinguishable from PPR.

### Inferences
- Only the Hetionet gene→compound result survives as a "practically meaningful" effect size: about 3× fewer candidates to the first hit, and twice the top-10 hit rate. Its realism is limited, though. The task is "which compounds change this gene's expression in LINCS cell lines?", a screening-prioritisation question with noisy labels, not a therapeutic discovery.

### Gaps
- First-hit statistics for Kegg/Hetionet are per-query medians, not per (query, relation) group minima. Grouping would lower both FL++ and baseline numbers for multi-answer queries.

## Q5. Which relation/entity types concentrate the win, and which correspond to a realistic user task?

### Takeaway
The map is narrow:
- **Real, robust, practically sizeable:**
  - Hetionet gene→compound perturbation (CdG/CuG; realistic task: "which existing compounds could up/down-regulate my gene of interest?").
  - Hetionet compound→bound protein, mostly via same-family transfer, which FL++ does better than an explicit family-copy rule.
- **Real but small:**
  - Kegg pathway/network → member genes (annotation completion).
  - Kegg queries with no shared neighbour.
- **Not supported:**
  - The "brand-new drug/supplement arrives with only text" scenario on PrimeKG (nncopy wins by +0.2 MRR).
  - Kegg drug→target and drug→indication once PPR is included.
  - Hetionet treats.
  - SuppKG TREATS and INTERACTS_WITH (supplement–drug), where Pop wins.
  - SuppKG cold-start: a robust but small gain (+0.016 MRR over the best of nncopy/Pop/ens), so not a headline.

### Cited Findings
- Robust tc wins with worst seed > 0 and CI > 0 (all n ≥ 69):
  - Hetionet CuG/CdG gene→compound (+0.159/+0.141).
  - Hetionet CbG compound→gene (+0.057; sibling-family subset +0.058 vs family-copy).
  - Hetionet CdG/CuG compound→gene (+0.034).
  - Kegg pathway→gene (+0.067), network→gene (+0.069), drug→gene all (+0.031, CLEAN n.s.), drug→disease CLEAN (+0.083, n=69, not robust to sl/u).
  - Kegg CLEAN no-2-hop (+0.025).
  - Source: [niche_summary_all.csv](file:///home/anhlq/Documents/2026-ltt/research_notes/Case%20study%20thi%E1%BA%BFt%20th%E1%BB%B1c%20cho%20FuseLinker/data_niche/niche_summary_all.csv)
- Cold-start (new node as query) slices:
  - PrimeKG −0.143 overall and −0.206 for new drug → target.
  - Hetionet n = 185, n.s.
  - SuppKG +0.016 [+0.005, +0.027] vs ens (n = 1,520), the only positive cold-start result. It is small: H@10 0.22 vs 0.19, median rank 119 vs 198.
  - SuppKG "new substance → condition it treats" (n = 140): +0.022 n.s., median 19.5 vs 45.8.
  - Source: [pk_c2_slices.csv](file:///home/anhlq/Documents/2026-ltt/research_notes/Case%20study%20thi%E1%BA%BFt%20th%E1%BB%B1c%20cho%20FuseLinker/data_niche/pk_c2_slices.csv)

### Inferences
- The most defensible "practical" case study is Hetionet: **"given a gene, which approved/experimental compounds change its expression (LINCS)?"**, plus the binding variant, "given a compound, which proteins in a target family does it bind?".
  - Report it against nncopy, PPR, PPR-rw, ens and family-copy, with 3 seeds.
  - Effect: H@10 0.45–0.49 vs ≤0.21; median rank 11–13 vs 33.
  - This replaces the cold-start framing, which the new baselines refute.
- The paper should state plainly that for **new entities described only by text**, a non-learned name-neighbour copy is stronger than FL++ on PrimeKG.

### Gaps
- External validation (literature/ChEMBL/LINCS re-query) for Hetionet gene→compound examples was not done (local-only scope).
- Text-informativeness was proxied by query profile length. FL++ wins on short profiles in Kegg (+0.027) and Hetionet (+0.004) and loses on long ones (Kegg −0.023, Hetionet −0.009), i.e. the opposite of a "text helps" story. Embedding-based informativeness measures were not tried.
