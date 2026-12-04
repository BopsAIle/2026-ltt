# FL++ as a KG curation / error-detection assistant: viability, pilot, protocol

Date: 2026-12-02. Scripts, outputs and a README-style docstring in each script are in `data_curation/` next to this file. Local findings are cited by file. All pilots ran on CPU using existing artefacts. They read the precomputed FL++ embeddings in `case-study/kegg50k/emb/`, the SuppKG test ranks in `case-study/suppkg/out/`, and `fp_provenance.tsv`. Nothing under FuseLinker2026/, fuselinker_plus/, case-study/ or plan/ was modified. SuppKG v1 `supp_kg.json` was downloaded to a session-scratchpad folder and only inspected with `python -I`. The local `suppkg_v1/fp_provenance.tsv` already holds the same per-mention sentences and confidences, so the download was not needed for the pilot.

**Bottom line (for the report writer):** "FL++ as a curation assistant" is **not convincing in its current form**, though some pieces work.

- **(i) Held-out detection:** on the real Kegg50k truncation errors, FL++ beats every non-learned graph or text baseline (AUROC 0.705 vs ≤0.59).
- **(ii) The ID rule wins outright:** a trivial ID-artefact rule is far better than FL++ (AUROC 0.87, precision 0.998).
- **(iii) The realistic setting is at chance:** when FL++ scores the KG it was trained on, AUROC is 0.46–0.51 and it prefers the corrupt gene over the true gene 82% of the time.
- **(iv) Repair:** FL++'s repair suggestions are only modestly better than PPR (global MRR 0.24 vs 0.17, CI barely above 0).
- **(v) SuppKG:** FL++ ≈ KLaR ≈ Popularity on weak noise labels. In a 30-edge manual pilot, FL++'s top flags were wrong 40% of the time, against 37% for Popularity-ordered flags and 27% for random edges (n.s.).

A convincing case needs out-of-fold scoring and an ID-artefact-free ground truth (see the protocol under the last question).

## Q1. How have KG-embedding / text-KG models been evaluated for error detection and noisy-edge triage?

### Takeaway
The standard protocol injects synthetic noise (random, or "semantically similar") into a general-domain KG and ranks all triples by confidence. It reports precision@K / recall@K at K = 1–5% of triples, sometimes AUROC. Baselines are KGE scores (TransE, DistMult, ComplEx), confidence-aware KGE (CKRL, KGTtm), CAGED, and text models (KG-BERT, StAR, CSProm-KG). Realistic, semantically similar errors cut precision by 0.1–0.4. Biomedical text-mined KGs (SemMedDB, SuppKG) are mostly cleaned with a supervised sentence-level BERT classifier, not with graph models. Real-error, curator-in-the-loop evaluations are rare.

### Cited Findings
**Metrics and protocol**
- CCA (AAAI 2024) defines the standard protocol. It injects 5% noise into FB15K-237 (310,116 correct / 16,321 wrong) and WN18RR (93,003 / 4,894). Noise is random, semantically similar (replacement tails sampled by BERT-description similarity), or adversarial (TransE top-10). Triples are ranked by ascending confidence, and the metric is precision/recall@top-K for K = 1–5%. — [CCA, arXiv 2312.12108](https://arxiv.org/html/2312.12108)
- Baselines in CCA:
  - structural: TransE, DistMult, ComplEx, KGTtm, CAGED;
  - textual: KG-BERT, StAR, CSProm-KG. — [CCA](https://arxiv.org/html/2312.12108)

**Effect of realistic noise**
- Realistic noise is much harder. On FB15K-237, P@top-5% drops as follows when random noise is replaced by similar noise:
  - CAGED 0.758 → 0.367;
  - TransE 0.726 → 0.303;
  - CCA 0.768 → 0.453;
  - KG-BERT 0.674 → 0.336. — [CCA](https://arxiv.org/html/2312.12108)
- Text helps. In CCA, removing text reconstruction lowers FB15K-237 P@5% from 0.535 to 0.414, and WN18RR P@1% from 0.986 to 0.577. — [CCA](https://arxiv.org/html/2312.12108)

**Related methods**
- CAGED (CIKM 2022) argues that random-replacement negatives do not resemble practical errors, which "often involve related but mismatched" elements (example: Bruce_Lee place_of_birth China). — [CAGED, arXiv 2211.10030](https://arxiv.org/abs/2211.10030)
- KGTtm (Jia, Xiang, Chen, WWW 2019) scores triple trustworthiness in [0, 1] from entity-, relation- and graph-level signals, and evaluates on FB15K with injected noise. — [arXiv 1809.09414](https://arxiv.org/abs/1809.09414)
- CKRL (Xie et al., AAAI 2018) learns triple confidence from internal structure. Its evaluation tasks are noise detection, KG completion and triple classification. — [arXiv 1705.03202](https://arxiv.org/abs/1705.03202)
- Bougiatiotis et al. combine path ranking with graph embeddings for error detection in noisy KGs (two benchmarks plus one real biomedical publications dataset; details not in the abstract). — [arXiv 2002.08762](https://arxiv.org/abs/2002.08762)

**Does link-prediction skill transfer to error detection?**
- Faralli, Lenzi & Velardi (JAIR 78, 2023) benchmark 10 models on 3 KGs. They explicitly ask whether methods that predict missing links well also recognise incorrect ones (link deletion). Full results were not retrieved (fetch failed). — [JAIR 14494](https://jair.org/index.php/jair/article/view/14494) (via search snippet)
- Training strength can make error ranking worse. For ComplEx on FB15k-237, pooled error AUROC drops from 0.689 to 0.364 with stronger training; on CoDEx-S it drops from 0.729 to 0.430. This is a single-author 2025 arXiv preprint, treat with caution. — [arXiv 2512.22318](https://arxiv.org/abs/2512.22318)

**Surveys**
- Paulheim's KG-refinement survey separates completion from error detection and internal from external methods. It reports precision/recall as the common metrics and notes few methods that correct errors. — [Semantic Web 8(3) 2017](https://www.semantic-web-journal.net/content/knowledge-graph-refinement-survey-approaches-and-evaluation-methods) (via search summary)
- Chen et al. (Semantic Web 14, 2023) present an assertion *correction* framework, and note that very few methods or toolkits exist to correct errors. — [ChenJHCM23](https://www.cs.ox.ac.uk/people/ian.horrocks/Publications/download/2023/ChenJHCM23.pdf) (via search snippet)

**Biomedical text-mined KGs (SemRep / SuppKG)**
- SuppKG's own pipeline evaluates SemRepDS output on annotated abstracts:
  - precision 0.67 on 300 abstracts, comparable to SemRep's 0.69;
  - on a second sample (50 abstracts, 224 relations), 0.72 before and 0.91 after the PubMedBERT filter.
- The filter is a sentence-level classifier trained on 6,492 annotated relations (6,000 from SemMedDB plus 492 DS), 67% labelled correct. It reaches F1 0.86. — [SuppKG paper, PMC9335448](https://pmc.ncbi.nlm.nih.gov/articles/PMC9335448/)
- The paper is inconsistent about how much the filter removed: the abstract says 43.86%, while Section 4.2 implies 59.94% were kept. — [PMC9335448](https://pmc.ncbi.nlm.nih.gov/articles/PMC9335448/)
- SemRep error types named in the paper: missing negation, a relation attributed across clauses, MetaMap mis-mapping ("diet" → "Bill Henderson Protocol"), and word-sense errors. — [PMC9335448](https://pmc.ncbi.nlm.nih.gov/articles/PMC9335448/)
- In SemMedDB-based drug-repurposing pipelines, the usual pattern is rules, then a BERT accuracy classifier, then KGE:
  - triples went 113.9M → 2.81M after rules → 1.67M after the BERT filter;
  - the PubMedBERT classifier reached F1 0.854. — [arXiv 2010.09600](https://arxiv.org/pdf/2010.09600v2.pdf) (via search snippet)
- A 2024 medical-KG error-detection paper uses confidence scores with a graph attention network, but its benchmark comparison is on NELL-995. — [MDPI Bioengineering 11(3):225](https://mdpi.com/2306-5354/11/3/225) (via search snippet)

### Inferences
- A publishable error-detection case study is expected to report P@K/R@K at K = 1–5% (plus AUROC/AP with prevalence). It is expected to compare with at least the plain KGE scorer and one text model, and to include semantically similar rather than only random noise. Our pilot follows this; part d of `k2` gives a synthetic same-family variant.
- For text-mined KGs, the established "triage" tool is a **sentence-level** classifier with access to the evidence sentence. FL++ sees only the graph and node text. A reviewer will ask why a curator would use FL++ instead of, or on top of, the existing filter. The pilot's low-confidence result (Q3) suggests FL++ adds no signal aligned with that filter.

### Gaps
- No found study evaluates KGE error detection on SemMedDB or SuppKG against **real** annotated errors with curator time measured. The Bougiatiotis and Faralli details could not be retrieved.
- No source found on how KEGG curators currently detect or repair errors.

## Q2. Pilot on Kegg50k truncated-ID errors: detection and repair

Ground truth: `case-study/kegg50k/data/truncated_edges.json`, 1,398 DRUG_TARGET_GENE (DTG) triples whose gene ID lost its last digit. Split: train 1,251, valid 78, test 69. FL++ = the 3 seeds' precomputed G_train embeddings (`kegg50k__flpp_s{42,43,44}_emb.pt`), DistMult score `emb[d]·w_DTG·emb[g]`. "Rank" = filtered rank of the gene among all genes for (d, DTG, ?).

Baselines:
- Pop (gene's train DTG count);
- PPR (FL++'s APPNP operator, α = 0.15, K = 10);
- textcos (PubMedBERT name-profile cosine);
- nncopy (DTG edges of the 10 name-nearest drugs);
- rules: gene has no non-DTG edge; ID + digit exists; ID + digit lies within ±5 of another target ID of the same drug (the KEGG bracket pattern).

### Takeaway
On held-out (valid + test) errors, FL++ is the best **learned/graph** detector. Its AUROC is 0.705 vs nncopy 0.587, PPR 0.536, Pop 0.473, with bootstrap CIs excluding 0. But precision is low (P@50 = 0.20 at 11.9% prevalence), and the bracket-ID rule dominates (AUROC 0.871, AP 0.812, P@50 = 1.00).

On the KG it was trained on (the actual curation setting), FL++ is at chance (AUROC 0.46–0.51). It also scores the corrupt gene above the true gene for 82% of train errors. Almost all held-out errors are *systematic*: 139/147 sit on wrong genes carrying a median of 41 other truncation edges in train, so the model has learned the error.

As a repair suggester, FL++ ranks the true gene at median rank 13–17 among 8,881 gene nodes (MRR 0.24, H@10 0.40–0.46). This beats PPR (MRR 0.17), but only by +0.067 [+0.002, +0.127] on held-out errors. Among the ~6.5 ID completions, FL++ ≈ PPR ≈ a "same gene family as the drug's other targets" heuristic.

### Cited Findings
**Detection, test + valid** (n = 1,235 DTG triples, 147 corrupt, base rate 0.119). Source: [data_curation/k1_results.txt](data_curation/k1_results.txt)

| scorer (higher suspicion = flagged first) | AUROC | AUPRC | P@20 | P@50 | P@147 |
|---|---|---|---|---|---|
| FL++ 3-seed ensemble, −score | **0.705** | 0.225 | 0.30 | 0.20 | 0.14 |
| FL++ ensemble, log filtered rank | 0.617 | 0.237 | 0.40 | 0.26 | 0.27 |
| FL++ single seeds (−score) | 0.680 / 0.712 / 0.690 | 0.21–0.23 | | | |
| nncopy | 0.587 | 0.161 | 0.20 | 0.14 | 0.20 |
| PPR | 0.536 | 0.155 | 0.35 | 0.14 | 0.05 |
| Pop | 0.473 | 0.124 | 0.25 | 0.18 | 0.12 |
| textcos (drug vs gene profile) | 0.385 | 0.089 | 0.00 | 0.02 | 0.02 |
| rule: gene has no non-DTG edge | 0.632 | 0.330 | 0.70 | 0.62 | 0.33 |
| rule: no-non-DTG, then FL++ rank | 0.732 | 0.395 | 0.65 | 0.64 | 0.40 |
| rule: ID + digit exists in Kegg50k | 0.860 | 0.363 | 0.35 | 0.36 | 0.37 |
| rule: ID + digit adjacent to the drug's other target IDs | **0.871** | **0.812** | 1.00 | 1.00 | 0.76 |

Per-split results:
- Test alone (69 errors): FL++ ensemble AUROC 0.703, AUPRC 0.232.
- Valid alone (78 errors): 0.704 / 0.224. — [k1_results.txt](data_curation/k1_results.txt)

Bootstrap differences (2,000×, held-out triples), source [k2_results.txt](data_curation/k2_results.txt):

| FL++ ensemble AUROC minus | Δ | 95% CI |
|---|---|---|
| nncopy | +0.118 | [+0.069, +0.171] |
| PPR | +0.169 | [+0.117, +0.222] |
| Pop | +0.232 | [+0.171, +0.290] |
| no-non-DTG-edge rule | +0.074 | [+0.014, +0.137] |

**In-sample (train) detection** (10,769 DTG triples, 1,251 corrupt the model was trained on):
- FL++ AUROC 0.450–0.464 (score) / 0.504–0.506 (rank), i.e. chance.
- The rules keep their performance: bracket rule 0.870, no-non-DTG rule 0.658.
- Source: [k1_results.txt](data_curation/k1_results.txt)

**Memorisation:** does FL++ score the true gene above the truncated one, s(d, good) > s(d, bad)?
- train 18.3% (n = 1,198); valid 44.0% (n = 75); test 41.3% (n = 63).
- Even on held-out errors, FL++ prefers the artefact gene more often than not. — [k2_results.txt](data_curation/k2_results.txt)

**Why (systematic errors):**
- 139 of the 147 held-out errors point to a wrong gene that also carries truncation edges in train (median 41 such edges; e.g. HSA:113 ADCY7 instead of HSA:1133 CHRM5).
- On these, FL++ AUROC is 0.689.
- On the 8 isolated errors, FL++ reaches 0.983, but Pop also reaches 0.987.
- Source: [k4_results.txt](data_curation/k4_results.txt)

**Rule precision over all 12,004 DTG triples** (the curator's view). Source: [k1_results.txt](data_curation/k1_results.txt)

| rule | triples flagged | precision | recall |
|---|---|---|---|
| ID + digit exists | 4,329 | 0.321 | 0.994 |
| bracket-adjacent | 1,036 | 0.998 | 0.740 |
| gene has no non-DTG edge | 827 | 0.580 | 0.343 |

**Errors the bracket rule misses** (held-out, n = 1,126, 38 errors):
- FL++ 0.677, no-non-DTG rule 0.709, Pop 0.628, nncopy 0.609, PPR 0.348.
- The looser ID-exists rule still reaches 0.850.
- Source: [k2_results.txt](data_curation/k2_results.txt)

**FL++ false alarms are often textbook-correct targets.** The top-25 test flags by FL++ rank contain 10 truncation errors and 15 clean edges, for example:
- Pentostatin → ADA (rank 344);
- Sacubitril → MME;
- Zucapsaicin → TRPV1;
- Tafamidis → TTR.
- Source: [k1_results.txt](data_curation/k1_results.txt)

**Repair**:
- Of the 1,398 errors, the true gene is a Kegg50k node for 1,336. For 443, (d, true gene) is already a Kegg50k edge, so there is nothing to repair. 893 remain.
- On average there are 6.52 ID-completion candidates, so random top-1 = 0.247.
- Source: [k1_results.txt](data_curation/k1_results.txt), rows in [k1_repair_rows.tsv](data_curation/k1_repair_rows.tsv)

| repair, held-out errors (n = 103) | local top-1 (among ID completions) | local MRR | global MRR (all genes) | global H@10 | global median rank |
|---|---|---|---|---|---|
| FL++ s42 / s43 / s44 | 0.44 / 0.45 / 0.46 | 0.57–0.58 | 0.238 / 0.234 / 0.249 | 0.40–0.46 | 13–17 |
| PPR | 0.447 | 0.571 | 0.173 | 0.369 | 19 |
| same-gene-family-as-drug's-other-targets | 0.369 | 0.602 | – | – | – |
| ID numerically nearest other targets | 0.214 | 0.474 | – | – | – |
| textcos | 0.233 | 0.450 | 0.001 | 0.000 | 5,600 |
| Pop | 0.155 | 0.387 | 0.001 | 0.000 | 4,900 |
| nncopy | 0.049 | 0.321 | 0.015 | 0.019 | 4,446 |

Repair differences, FL++ (3-seed mean RR) minus PPR, global MRR:
- held-out: +0.067, 95% CI [+0.002, +0.127]; FL++ better on 63% of errors, worse on 33%;
- all 893: +0.083 [+0.063, +0.101].
- Local MRR on all 893: FL++ 0.612, PPR 0.599, family heuristic 0.627.
- Source: [k2_results.txt](data_curation/k2_results.txt)

**Synthetic corruptions of clean test DTG triples** (one corruption each, AUROC corrupt vs clean). Source: [k2_results.txt](data_curation/k2_results.txt)

| corruption type | n | FL++ | PPR | Pop |
|---|---|---|---|---|
| random gene | 587 | 0.999 | 0.999 | 0.982 |
| same NCBI gene family | 423 | 0.927 | 0.901 | 0.900 |
| numerically adjacent ID | 511 | 0.971 | 0.964 | 0.921 |

Six of the 587 "clean" triples are actually truncation errors whose true gene is not a node (negligible). The scores are on G_train embeddings, so these test triples are held out.

### Inferences
- **The ID rule kills "detection" as the headline.** The 1,398 errors were found by an ID/bracket artefact, and a two-line rule recovers 74% of them at 99.8% precision. Showing FL++ detecting them at AUROC 0.70 would rightly be seen as a weak, artificial demonstration.
- **The realistic setting is unfavourable.** A curator runs the model on the KG it was trained on. FL++ (like any KGE fitted to its training triples) absorbs systematic errors: train AUROC ≈ 0.5, and it prefers the artefact gene 82% of the time. Honest curation use needs **out-of-fold (cross-fitted) scoring**: train on K−1 folds, score the held-out fold. The FL++ pipeline already has the pieces, since `fp_folds.tsv` and the OOF graph-text files `fp_graphtext_rich_*_fold{0,1,2}.npy` exist for both Kegg50k and SuppKG. The held-out numbers above (AUROC ~0.70) are roughly what cross-fitting would give, minus the systematic-error contamination from the other folds.
- **Repair is the more defensible framing, but the margin is thin.** Without the ID hint, FL++ puts the correct gene in the top 10 of 8,881 gene nodes 40–46% of the time and beats PPR, with a CI that barely excludes 0. With the ID hint, a curator would restrict to the ~6.5 completions, and there FL++ ≈ PPR ≈ the gene-family heuristic. In practice a KEGG curator would simply re-read the KEGG entry, so the repair use-case is only compelling where no clean source exists, e.g. text-mined KGs.
- **FL++'s distinctive advantage is small but real against non-learned graph baselines on held-out errors** (+0.12 to +0.23 AUROC). It does not hold against artefact rules, and it does not hold in-sample.
- The synthetic same-family test shows FL++ only +0.03 AUROC over PPR/Pop. This matches the literature finding that similar-noise detection is where structure-only models lose (Q1).

### Gaps
- KLaR was not scored on the detection task. Only its test ranks exist; scoring valid/train needs its decoder.
- No cross-fitted FL++ run was made. Training writes to `fuselinker_plus/results/results.csv`, which was out of bounds, and the GPU had ~6 GB free.
- No Kegg50k errors other than truncation were labelled. The earlier audit found 44 other DTG edges absent from both KEGG archives, and 419 NETWORK_GENE mismatches from network revisions. Edges deleted by KEGG after 2018 are an unexplored, artefact-free ground truth.
- The 17 DISEASE_GENE truncations were not analysed (too few).

## Q3. SuppKG: is there feasible ground truth for wrong text-mined edges, and can FL++ separate them better than baselines?

### Takeaway
No gold labels exist for SuppKG edges.

- **What exists:** SuppKG v1 ships, per edge, the sentence(s), PMID(s) and BERT-filter confidence, and the local `suppkg_v1/fp_provenance.tsv` already has them. These support weak labels (single-mention support, low confidence, schema patterns) and cheap manual review against the evidence sentence.
- **What v2 lacks:** v2 (2024) dropped PMIDs and confidence scores, so "v1 minus v2" is a weak signal.
- **How FL++ does:**
  - Against "single-sentence support", FL++ ≈ KLaR > Popularity ≈ PPR: AUROC 0.72 vs 0.71, or within degree deciles 0.675 vs 0.644.
  - It is near chance on low filter confidence (0.56).
  - It actively *endorses* the "TREATS → organism" pattern (AUROC 0.42; text cosine 0.71).
  - In a 30-edge manual pilot, FL++'s top flags were wrong 12/30, against 11/30 for Pop-ordered and 8/30 for random edges. Not significant.

### Cited Findings
**What the SuppKG files contain**
- SuppKG v1: 56,635 nodes, 595,222 edges, 31 predicates. Each edge stores the sentence, PMID and confidence score of the BERT filter. — [SemRep_DS SuppKG README](https://raw.githubusercontent.com/zhang-informatics/SemRep_DS/main/SuppKG/README.md)
- SuppKG v2 was rebuilt "using additional abstracts" with the same process. It has 57,944 nodes and 1,321,374 multi-edges. "PMIDs were not included … The confidence scores from our BERT model were also omitted." — [same README](https://raw.githubusercontent.com/zhang-informatics/SemRep_DS/main/SuppKG/README.md)

**The local `suppkg_v1` split**
- Test set: 33,612 triples, all of which have provenance rows.
- Prevalence of the weak labels:
  - single sentence 81.9%;
  - single PMID 85.7%;
  - max confidence < 0.7 16.0%;
  - TREATS/PREVENTS → organism 1.8% (570 among seen-node triples). Unlike the old `suppkg/`, where TREATS → organism was 21.6% of test tails, this pattern is rare in `suppkg_v1`.
- Source: [data_curation/k3_results.txt](data_curation/k3_results.txt)

Ranking quality per weak label, on the "seen & directed" subset (n = 21,513). Source: [k3_results.txt](data_curation/k3_results.txt)

| label (n positive) | FL++ (3 seeds) | KLaR | Pop | PPR | degree product | textcos |
|---|---|---|---|---|---|---|
| single sentence, AUROC (17,544) | 0.723 | 0.724 | 0.710 | 0.694 | 0.665 | 0.524 |
| single PMID, AUROC (18,321) | 0.770 | 0.772 | 0.752 | 0.741 | 0.706 | 0.533 |
| max conf < 0.7, AUROC (3,488) | 0.557 | 0.551 | 0.559 | 0.514 | 0.510 | 0.480 |
| TREATS/PREVENTS → organism, AUROC (seen nodes, 570) | 0.421 | 0.398 | 0.328 | 0.546 | 0.498 | 0.712 |
| single sentence, mean AUROC within degree-product deciles | 0.675 | 0.665 | 0.644 | 0.619 | – | 0.518 |

**Manual pilot** (LLM-judged by me from the evidence sentence; needs human confirmation). Sources: [k3_review_judgements_LLM.tsv](data_curation/k3_review_judgements_LLM.tsv), [k3_review_sample.tsv](data_curation/k3_review_sample.tsv), [k3b_pop_review_sample.tsv](data_curation/k3b_pop_review_sample.tsv)
- **Pool:** single-mention, seen-node, directed test edges, excluding the organism pattern.

| sample | wrong | borderline |
|---|---|---|
| FL++ top-30 most implausible | 12/30 | 3 |
| Pop-ordered top-30 (excluding FL++'s) | 11/30 | 4 |
| random 30 | 8/30 | 2 |

- **Significance:** Fisher p = 0.41 (FL++ vs random) and p = 1.0 (FL++ vs Pop).
- **Overlap:** FL++ and Pop top-30 overlap by only 1 edge. Pop's top here is effectively a tie block of edges whose slots have zero train count.
- **Error types caught by FL++** are mostly concept-mapping (MetaMap) errors:
  - *Amomum villosum* → "Amomum tsao-ko";
  - schizophyllan (SPG) → "spirogermanium";
  - bis(monoacylglycero)phosphate (BMP) → "Bone Morphogenetic Proteins";
  - *Vitex rotundifolia* endophyte → "Agneau du Moine" (*Vitex agnus-castus*).
- **The random sample shows the same classes**, plus negation ("natural but not the recombinant protein … trigger") and "regimens" → "Bill Henderson Protocol", the exact error class named in the SuppKG paper.
- SemRep precision context: 0.67–0.72 before filtering, 0.91 after. — [PMC9335448](https://pmc.ncbi.nlm.nih.gov/articles/PMC9335448/)

### Inferences
- **Weak labels mostly measure popularity.** "Single sentence" correlates with node degree, so all graph scorers look decent (~0.70–0.77). FL++'s edge over Pop is +0.013 to +0.03 AUROC raw, and +0.03 within degree deciles. That is real but small, and it ties KLaR.
- **FL++ is orthogonal to the extraction model's confidence** (~0.55 AUROC). This suggests it could be complementary to the BERT filter, but on this evidence it does not help find the edges the filter was unsure about.
- **Systematic SemRep patterns** (organism objects, generic concepts such as "Instability", "Ability" or "protein activity") are learned as plausible by link predictors, just as with the Kegg50k truncation hubs. A curation claim must therefore target *idiosyncratic* errors (mis-mapped concepts, wrong subject). Those are exactly what a sentence-level classifier or an LLM reading the evidence sentence would catch more directly.
- **The feasible SuppKG ground truth is a small human annotation.** Annotate about 200–300 edges with their sentences, stratified by FL++/Pop/random/KLaR flag lists, by 2 annotators, and report precision@k. The provenance file makes this cheap, but the user is non-biomedical, so annotators are needed.

### Gaps
- No public, edge-level gold standard for SuppKG was found. The SuppKG paper's 6,492 annotated training relations are not stated to be released.
- "v1 edges absent from v2" was not computed. v2 was downloaded only as a listing, not analysed, and it lacks confidence/PMIDs.
- The manual pilot is one LLM judge with n = 30 per arm, so it is underpowered.

## Q4. Practical value narrative: users and effort saved

### Takeaway
The plausible users are:
- maintainers of text-mined KGs (SuppKG/iDISK, SemMedDB-derived KGs), who already run a BERT sentence filter and still keep roughly 9–30% wrong edges;
- downstream KG builders who ingest KEGG/SemMedDB and inherit artefacts.

The effort-saving evidence is weak.
- **Kegg50k:** FL++ flags give ~1.7× enrichment over random on held-out errors (P@50 0.20 vs base 0.119), versus 8× for the ID rule.
- **SuppKG:** 1.5× enrichment (40% vs 27%), not significant.
- **Literature:** curator-time savings are documented for text-mining assistance in *literature* curation (PubTator, 42–45%), not for KG-edge triage by link predictors.

### Cited Findings
- PubTator-assisted gene indexing (BioCreative 2012):
  - mean time per abstract fell 326 s → 190 s (−42%, NLM curator) and 213 s → 118 s (−45%, TAIR curator);
  - accuracy was non-significantly higher;
  - TAIR triage recall was 85%;
  - only 2 curators took part. — [Wei et al., Database 2012, PMC3500520](https://pmc.ncbi.nlm.nih.gov/articles/PMC3500520/)
- In the neXtA5 curation-support tool, curators agreed with the tool's triage on 63–67% of abstracts vs ~80% inter-curator agreement. About 15% of curation effort is estimated to be triage (a rough figure). — [PMC6301339](https://pmc.ncbi.nlm.nih.gov/articles/PMC6301339) (via search snippet)
- SuppKG's filter removed a large share of SemRep output (43.86% per its abstract) and raised precision 0.72 → 0.91 on a 224-relation sample. So even the released SuppKG is expected to contain about 9% wrong edges. Our random single-mention sample suggests more (8/30 wrong + 2 borderline). — [PMC9335448](https://pmc.ncbi.nlm.nih.gov/articles/PMC9335448/); [k3_review_judgements_LLM.tsv](data_curation/k3_review_judgements_LLM.tsv)
- Text-mined KGs like NELL are ~74% accurate, i.e. ~0.6M wrong triples among 2.4M. This is often cited as motivation for KG error detection. — cited inside [arXiv 2506.13178](https://arxiv.org/pdf/2506.13178) (via search snippet)

### Inferences
- **Effort saved, as a concrete metric.** Report "edges a curator must inspect to find X% of the errors" (FL++ vs random vs Pop vs rule) and convert it with a per-edge review time. We have no measured per-edge time; the PubTator figures of ~2–5 min per abstract are a different task.
- **Kegg50k framing.** On current numbers FL++ would save little versus one regular expression. The only honest selling point is a **repair-suggestion** step after a rule flags an edge: FL++ puts the true target in the top 10 for ~40–46% of held-out truncations, vs ~37% for PPR. That is modest.
- **Better positioning.** FL++ could act as a **second-stage graph-consistency check** on top of a sentence classifier for SuppKG-like KGs, aimed at concept-mapping errors that make an edge inconsistent with the rest of the graph. Proving this needs the annotation study below.

### Gaps
- No measured curator review time per KG edge, and no sources on KEGG or iDISK maintainers' QA workflow.
- The PubTator and neXtA5 numbers concern document/gene curation, not edge triage, and are not directly transferable.

## Q5. Verdict and protocol sketch for a convincing curation case study

### Takeaway
As run here, the case is **not convincing**: artefact rules beat FL++ on the real Kegg50k errors, in-sample scoring is at chance, and SuppKG gains over Popularity/KLaR are small. It becomes testable, though not guaranteed, under a cross-fitted protocol with artefact-free ground truth and a small human annotation. The literature-standard synthetic benchmark (P@K under semantically similar noise) is cheap to add but would mostly re-measure link-prediction skill. Locally, FL++ is only +0.03 AUROC over PPR/Pop on same-family corruptions.

### Cited Findings
- Held-out FL++ detection AUROC 0.705 vs best non-rule baseline 0.587 (nncopy). In-sample 0.46–0.51. Bracket rule 0.871 / precision 0.998. — [k1_results.txt](data_curation/k1_results.txt), [k2_results.txt](data_curation/k2_results.txt)
- 139 of the 147 held-out truncation errors are systematic (their wrong gene carries a median of 41 train errors). — [k4_results.txt](data_curation/k4_results.txt)
- Text-aware models are the best detectors of semantically similar noise in the literature (CCA, KG-BERT). — [CCA](https://arxiv.org/html/2312.12108)
- OOF infrastructure exists locally: `FuseLinker2026/fuselinker/{kegg50k,suppkg_v1}/fp_folds.tsv`, with 3 folds of the train triples (19,027 / 19,027 / 19,026 for Kegg50k), and `fp_graphtext_rich_*_fold{0,1,2}.npy`. FL++ training logs report `graphtext=oof(...)`. — local files (`fuselinker_plus/runs/kegg50k/best_pubmedbert_rich/seed42_full1vsall/train.log`)

### Inferences — protocol sketch, if the user wants to pursue it
1. **Scoring.** Use cross-fitted FL++. For each fold k of `fp_folds.tsv`, retrain FL++ on train \ fold k, with graph-text profiles from the matching OOF file, and score fold k. Every KG triple then gets an out-of-sample plausibility. Cost: 3 retrains per seed per dataset, written to a separate results file so `results.csv` is not touched. Train baselines the same way (KLaR, a plain DistMult/ComplEx); non-learned baselines (Pop, PPR, nncopy, textcos) must also be computed on train \ fold k.
2. **Ground truth.**
   - (a) Kegg50k truncations, reported **with and without** the ID-rule-flagged subset.
   - (b) Edges deleted from KEGG after the 2018 build: compare with the 2020 MEDICUS snapshot and current KEGG REST, already partly mined in `research_notes/Case study mới cho FuseLinker/`. This is an artefact-free "real curator decision" label; check how many deletions are retractions vs ID remaps.
   - (c) SuppKG: 2-annotator review of ~300 edges with sentences: top-100 FL++ flags, top-100 Pop/KLaR flags, 100 random. Report precision@k and Cohen's κ.
   - (d) Synthetic same-family / adjacent-ID corruptions (CCA-style P@1–5%), as a secondary table only.
3. **Metrics.** AUROC and AP with prevalence; P@K / R@K at K = 1–5%; "edges reviewed to find 50% / 80% of errors"; repair Hits@1/10 and MRR (global and within candidate sets). Use bootstrap CIs by triple or by drug, and paired tests against the best baseline.
4. **Pre-registered success criterion** (in the style of case study #3): cross-fitted FL++ must beat Pop, PPR, nncopy and KLaR on (b) or (c) with CI > 0, and must add to the rules rather than duplicate them. Test the latter with AP of rule + FL++ vs rule alone on the errors the rule misses. In this pilot the "no-non-DTG" rule (0.709) already beat FL++ (0.677) on errors the bracket rule misses.
5. **Expected outcome (honest prior).**
   - Detection of systematic errors stays weak, because cross-fitting removes only the triple itself and not its many sibling errors.
   - Repair suggestions and idiosyncratic mapping errors are where FL++ might show a modest, defensible gain.
   - Given cases #1–#3, budget for a negative result.

### Gaps
- Whether cross-fitting rescues in-sample detection is untested. The held-out AUROC (0.70) is an optimistic proxy because sibling errors stay in training.
- No human annotation has been done, and the LLM judgements in `k3_review_judgements_LLM.tsv` must be checked by a domain annotator before any claim.
