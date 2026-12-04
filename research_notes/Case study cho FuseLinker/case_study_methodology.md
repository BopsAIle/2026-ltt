# Case-study design and validation in biomedical KG link-prediction / drug-repurposing papers (for FuseLinker++)

Scope note: notes compiled 2026-11-30. Full texts were read for FuseLinker (PMC author manuscript), DrKGC, LLaDR, TxGNN (medRxiv v4 via PMC), TarKG, KG-Predict, Hsieh et al. 2021 (COVID GNN), Rephetio (eLife), Xiao et al. 2024 (ADInt, Sci Rep), Nian et al. 2022 and the 2026 Bioinformatics leakage benchmark. KLaR's case study comes from the local KLaR README (`/home/anhlq/Documents/2026-ltt/klar/README.md`, lines 282-288), not from a published paper; no public KLaR paper was found by web search. Several sources (ScienceDirect, bioRxiv, Springer, medRxiv direct) returned HTTP 403, so some details come from PMC mirrors or search snippets. Where that happened it is noted.

## Q1. Which case-study formats appear in the literature (FuseLinker, KLaR, TxGNN, DrKGC, LLaDR, KG-Predict, SumGNN, DRKG/COVID, TarKG, Rephetio, ADInt)?

### Takeaway
Most papers use one format: fix one entity and one relation (for example "? treats Parkinson's"), drop known edges, list the top 10, and check each against ClinicalTrials.gov or PubMed. The more convincing papers add at least one quantitative case study:
- recover a known answer set and report AUROC or ranks (KG-Predict, CoV-KGE, Rephetio);
- validate on a time split or on later trials (ADInt / Xiao 2024, Nian 2022, TxGNN FDA approvals);
- use a zero-shot or held-out disease (TxGNN);
- validate against EHR or real-world data (TxGNN, Hsieh 2021, ADInt);
- run an expert or user study (TxGNN).

Explanations are usually paths through the graph (DrKGC, KG-Predict, SumGNN, TxGNN, Rephetio). Only LLaDR attributes rankings to the text input itself.

### Cited Findings

**FuseLinker (Xiao et al., J Biomed Inform 2024, vol 158:104730; direct predecessor of FuseLinker++)**
- The paper has two drug-repurposing case studies, both on Hetionet (filtered to Gene/Compound/Disease: 19,930 nodes, 562,106 edges, 13 relation types) — [PMC12079804](https://pmc.ncbi.nlm.nih.gov/articles/PMC12079804/); [PubMed 39326691](https://pubmed.ncbi.nlm.nih.gov/39326691/)
- **Sorafenib case (tail prediction):** head = Compound::DB00398, relations {treats, palliates}, tail = all Disease nodes. Triples already in Hetionet were removed. Validation checked ClinicalTrials.gov first and then PubMed. Results:
  - 6/10 have completed trials: lymphatic system, breast, lung, hematologic, melanoma and kidney cancers.
  - 2/10 have "literature evidence": multiple sclerosis and malaria.
  - 2/10 are "potential associations": liver cancer and coronary artery disease.
  - Reported support is 8/10 — [PMC12079804](https://pmc.ncbi.nlm.nih.gov/articles/PMC12079804/)
- **Parkinson's disease case (head prediction):** tail = Disease::DOID:14330, relations {treats, palliates}. Results:
  - 2 clinical trials: sildenafil (NCT02162979) and omeprazole (NCT00664209).
  - 3 literature: deferoxamine, meloxicam, tamsulosin.
  - 4 "potential associations": artemether, ranitidine, cisapride, fosphenytoin.
  - 1 with no evidence: delavirdine.
  - Reported support is 5/10 — [PMC12079804](https://pmc.ncbi.nlm.nih.gov/articles/PMC12079804/)
- FuseLinker's case studies include no baseline comparison. Only the Sorafenib case explicitly says known Hetionet triples were filtered out — [PMC12079804](https://pmc.ncbi.nlm.nih.gov/articles/PMC12079804/)

**KLaR (main baseline; from local README, not peer-reviewed text)**
- KLaR presents two qualitative "module" case studies:
  - PCOS–TSFM–Parkinson's disease, a mitochondrial axis.
  - NAFLD–PPARG/ADIPOQ–T2DM, a metabolic nuclear-receptor axis.
- In each, the dashed edges are missing from the training KG but ranked highly. These links are described as "only recently characterized in the biomedical literature, providing a retrospective form of temporal validation." No counts, ranks, top-k lists or PMIDs are given in the README — `/home/anhlq/Documents/2026-ltt/klar/README.md` lines 282-288 (local file).

**TxGNN (Huang et al., Nature Medicine 2024)** — the most complete validation design
- **Zero-shot disease-area split.** Nine disease areas were held out: diabetes, adrenal gland, autoimmune, anemia, neurodegenerative, mental health, metabolic, cardiovascular and cancer. For each area, all indications and contraindications were removed from training, plus part of the drug-to-concept edges. Similar diseases and biological neighbours were also removed. TxGNN beat the next-best method by 19.0% AUPRC for indications and 23.9% for contraindications under the zero-shot split — [PMC11326339](https://pmc.ncbi.nlm.nih.gov/articles/PMC11326339/)
- **EHR validation (Mount Sinai).**
  - Cohort: 1,272,085 adults, 478 diseases, 1,290 drugs.
  - Metric: log-odds ratio of a drug being prescribed for disease X versus other diseases.
  - Mean log-OR by group: top-1 predictions 2.26 (N=470); overall average 1.09; FDA-approved indications 2.92.
  - Top-1 predictions had a log-OR 107% higher than the bottom-50% mean.
  - Wilson's disease: deferasirox was the top-1 prediction, with log-OR 5.26 — [PMC11326339](https://pmc.ncbi.nlm.nih.gov/articles/PMC11326339/)
- **Time-based check.** Ten FDA approvals after the KG cutoff were tested. Two of them were in the top 5% of predicted drugs. Ranks for the other eight were not given in the text read — [PMC11326339](https://pmc.ncbi.nlm.nih.gov/articles/PMC11326339/)
- **Expert user study.**
  - 12 experts judged 16 predictions (12 correct, 4 incorrect).
  - With the Explainer (multi-hop paths), accuracy rose 46% (p=0.044) and confidence 49% (p=0.004).
  - 11/12 found predictions plus explanations valuable.
  - The authors call it a pilot. Participant roles differ between the Results and Methods sections — [PMC11326339](https://pmc.ncbi.nlm.nih.gov/articles/PMC11326339/)
- **Named rare-disease vignettes.** Each gives the top drug, an explanation path and literature support:
  - Kleefstra syndrome → zolpidem, via GABRG2.
  - Ehlers-Danlos syndrome → tretinoin, via ALB/ALDH1A2.
  - NSIAD → amyl nitrite, in the top 5, via AVPR2–CHF–NPR1 — [PMC11326339](https://pmc.ncbi.nlm.nih.gov/articles/PMC11326339/)

**DrKGC (2025; same Rui Zhang group as FuseLinker)**
- Case study on PrimeKG: query (?, indication, Breast cancer), top 10 drugs. Evidence was ClinicalTrials.gov NCT IDs first, then PMIDs, otherwise "No evidence found." Result: 10/10 supported (6 trials, 4 literature), e.g. enzalutamide NCT02750358 and rosiglitazone NCT00933309 — [arXiv 2506.00708](https://arxiv.org/html/2506.00708v3)
- Explanations are multi-hop subgraph paths, e.g. troglitazone–PPARD–HDAC7–breast cancer. There is no baseline comparison and no statement on excluding training edges. The inductive test was run only on WN18RR, not on PrimeKG — [arXiv 2506.00708](https://arxiv.org/html/2506.00708v3)

**LLaDR (EMNLP 2025 Findings; LLM-written entity descriptions)**
- Case study on DRKG for Alzheimer's disease, listing the top 10 drugs (dasatinib, methylthioninium, digoxin, mitoxantrone, gemcitabine, suramin, quercetin, flufenamic acid, amiodarone, quinacrine). Table 13 shows citations for 8/10.
- For dasatinib and quercetin, the authors highlight the spans of the generated description that "may explain" the high rank (Fig. 4). This is the only case study found that attributes a prediction to the text input.
- There is no structure-only counterfactual, no baseline top-k, and no statement on excluding training edges — [arXiv 2510.12181](https://arxiv.org/html/2510.12181v1)

**KG-Predict (Gao, Ding, Xu, J Biomed Inform 2022)**
- Alzheimer's case: 60 drugs tested for AD on ClinicalTrials.gov as positives, all other drugs as negatives. AUROC 0.868, AUPR 0.364.
- Top 10: 1 approved (memantine), 8 with trial registrations, 1 with no evidence (fluoxetine).
- Reasoning paths are shown only for the top 2 drugs.
- Weaknesses: the paper does not state whether AD–drug edges were removed before prediction. The Figure 5 caption ("FDA-approved drugs") contradicts the text ("ClinicalTrials.gov") — [PMC9595135](https://pmc.ncbi.nlm.nih.gov/articles/PMC9595135/)

**TarKG (Bioinformatics 2024; RESCAL via DGL-KE)**
- AD target prediction: candidates were limited to human genes not already linked to AD. 9/10 of the top 10 had literature support.
- CSN5-associated diseases: candidates were limited to diseases not already linked to CSN5. 7/10 had support.
- Validation was manual literature analysis with no time-based check — [PMC11513019](https://pmc.ncbi.nlm.nih.gov/articles/PMC11513019/)

**SumGNN (Bioinformatics 2021; DDI)**
- The case study takes one novel drug pair not in the dataset (paroxetine–hydroflumethiazide, predicted "CNS activity increase") and shows the sparse summarised subgraph as the reasoning path. No later confirmation is reported — [arXiv 2010.01450](https://arxiv.org/pdf/2010.01450); [PMC10060701](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10060701/)

**COVID-19 / DRKG family**
- The DRKG repo's pretrained TransE proposed 100 COVID-19 drugs. Details are in a notebook; the README gives no hit count — [DRKG GitHub](https://github.com/gnn4dr/DRKG)
- **CoV-KGE (Zeng et al. 2020).**
  - Using ongoing COVID-19 trials as the validation set, AUROC = 0.85.
  - 41 high-confidence candidates were chosen "using subject matter expertise," combining score, clinical evidence and SARS-CoV-2 transcriptomic/proteomic enrichment.
  - 11 of the 41 were or had been in COVID-19 trials — [arXiv 2005.10831](https://arxiv.org/pdf/2005.10831)
- **Hsieh et al. 2021 (Sci Rep).**
  - 3,635 candidate drugs; 99 COVID trial drugs used as a "silver standard." Best AUROC 0.899, AUPRC 0.250.
  - The authors state "we did not exclude the clinical trial drugs that were used in the ranking model training."
  - External checks: GSEA, in-vitro screens, and an Optum EHR propensity-matched cohort (2,827 deceased vs 2,774 recovered). Of 10 effective EHR drugs, 6 were in the candidate set.
  - Final candidates were re-ranked by how many sources supported them ("harmonizing multiple evidence") — [PMC8632883](https://pmc.ncbi.nlm.nih.gov/articles/PMC8632883/)
- **Prime adjacency matrices (PAM) paper on DRKG.** With recent COVID clinical-trial drugs as ground truth, TransE had 32 hits in its top 100 and PAM-SVD had 45. This is a top-k precision comparison across methods on the same case — [arXiv 2305.10467](https://arxiv.org/pdf/2305.10467) (search snippet only; table not read)

**Rephetio / Hetionet (Himmelstein et al., eLife 2017)** — the classic external validation on the Hetionet graph the user also uses
- AUROC was 97.4% on the 755 training indications, 85.5% on novel DrugCentral indications, and 70.0% on novel indications in clinical trials — [PMC5640425](https://pmc.ncbi.nlm.nih.gov/articles/PMC5640425/)
- **Epilepsy case, top 100:** 77 anti-ictogenic, 8 unknown and 15 ictogenic (seizure-inducing; 9 are tricyclic). The predictions included 23/25 known antiepileptics. The paper openly reports drugs with the opposite effect — [PMC5640425](https://pmc.ncbi.nlm.nih.gov/articles/PMC5640425/)
- **Nicotine dependence:** bupropion, which was missing from PharmacotherapyDB, ranked 9th (99.5th percentile) — [PMC5640425](https://pmc.ncbi.nlm.nih.gov/articles/PMC5640425/)

**ADInt (Xiao et al., Sci Rep 2024; the user's ADInt dataset, built from SuppKG + SemMedDB)**
- **Time-slice split.** Triples were ordered by source-publication date, split 8:1:1, with cut points in April 2020 and April 2021. R-GCN reached MRR 0.439 and Hits@10 0.850 — [PMC11018822](https://pmc.ncbi.nlm.nih.gov/articles/PMC11018822/)
- **Trial-based validation.**
  - 671 non-placebo interventions from AD trials registered after 21 April 2020 were mapped to 1,606 UMLS concepts.
  - The test was whether each was ranked for PREVENTS→AD. R-GCN reached MRR 0.627, Hits@10 0.919, AUROC 0.79.
  - Experts reviewed the top 10 supplements and top 10 complementary and integrative health (CIH) interventions, but no confirmation count is reported.
  - A real-world-data check used 10,844 MCI patients at the University of Minnesota. Psychotherapy aHR was 0.78 (95% CI 0.57–1.06), not significant — [PMC11018822](https://pmc.ncbi.nlm.nih.gov/articles/PMC11018822/)

**Nian et al. 2022 (AD KG, same UMN group)**
- Trained on triples before 1/1/2019. Top predictions were checked against literature and trials, colour-coding "supported but not in training" separately from "only published after the 2019 cutoff."
- Evidence was found for 6/10 drug-treat, 7/10 drug-prevent and 8/10 chemical-treat predictions. The paper's description of the split is internally inconsistent — [arXiv 2202.08712](https://arxiv.org/html/2202.08712v1)

### Inferences
- The FuseLinker format (Hetionet, Compound–{treats, palliates}–Disease, top 10, ClinicalTrials.gov then PubMed) is the reviewers' anchor for this paper family. Re-running the same two queries (Sorafenib, Parkinson's) with FuseLinker++ gives a direct, non-cherry-picked comparison with the predecessor's 8/10 and 5/10.
- The KLaR README case study is purely narrative (no ranks, no counts, no PMIDs). A FuseLinker++ case study with explicit ranks, evidence IDs and a side-by-side KLaR top-k would be visibly more rigorous than the main baseline's.

### Gaps
- I could not access KLaR's published paper (if any). The case-study description relies on the local README.
- The DRKG few-shot paper's (Ioannidis et al. 2020, [arXiv 2007.10261](https://arxiv.org/abs/2007.10261)) top-k trial-hit count could not be extracted; the PDF was unreadable without a PDF tool.
- No published case study was found for PrimeKG itself (Chandak et al. 2023). BioBLP's case study was not re-checked in this session.

## Q2. How do papers validate predictions, what counts as "confirmed", and how many of the top 10/20 are typically confirmed?

### Takeaway
"Confirmed" usually means that a ClinicalTrials.gov registration (any phase or status) or a PubMed paper links the pair. This is a weak standard, and under it most papers report 5–10 of the top 10 as "supported."

Stronger designs report a ranking metric (AUROC or Hits@k) against an external, later or held-out answer set: trial drugs, later FDA approvals, later literature or EHR co-prescription. They also include negative evidence: ictogenic drugs, contraindications, or "no evidence found."

### Cited Findings

**Reported top-10 support rates**

| Paper and case | Support in top 10 |
|---|---|
| FuseLinker, Sorafenib | 8/10 |
| FuseLinker, Parkinson's | 5/10 |
| DrKGC, breast cancer | 10/10 |
| LLaDR, Alzheimer's | about 8/10 cited |
| KG-Predict, Alzheimer's | 9/10 approved or in trials |
| TarKG, AD targets | 9/10 |
| TarKG, CSN5 | 7/10 |
| Nian 2022 | 6–8/10 depending on relation |

Sources: [FuseLinker](https://pmc.ncbi.nlm.nih.gov/articles/PMC12079804/), [DrKGC](https://arxiv.org/html/2506.00708v3), [LLaDR](https://arxiv.org/html/2510.12181v1), [KG-Predict](https://pmc.ncbi.nlm.nih.gov/articles/PMC9595135/), [TarKG](https://pmc.ncbi.nlm.nih.gov/articles/PMC11513019/), [Nian](https://arxiv.org/html/2202.08712v1)

**Larger top-k:** Rephetio found 77/100 anti-ictogenic for epilepsy, 15/100 ictogenic. On DRKG COVID, TransE had 32/100 and PAM-SVD 45/100 hits among trial drugs — [Rephetio](https://pmc.ncbi.nlm.nih.gov/articles/PMC5640425/); [PAM](https://arxiv.org/pdf/2305.10467)

**Evidence tiers used**
- FuseLinker uses four tiers: "Clinical trial" > "Literature evidence" > "Potential association" > "No evidence found." A PubMed hit that is only associative is kept separate from support — [PMC12079804](https://pmc.ncbi.nlm.nih.gov/articles/PMC12079804/)
- DrKGC uses only NCT/PMID/no-evidence — [arXiv 2506.00708](https://arxiv.org/html/2506.00708v3)
- Nian et al. separate "supported but absent from training" from "first published after the training cutoff" — [arXiv 2202.08712](https://arxiv.org/html/2202.08712v1)

**Validation sources beyond PubMed and trials**
- EHR log-odds of off-label prescribing (TxGNN, Mount Sinai) — [PMC11326339](https://pmc.ncbi.nlm.nih.gov/articles/PMC11326339/)
- Propensity-matched EHR outcomes (Hsieh, Optum) — [PMC8632883](https://pmc.ncbi.nlm.nih.gov/articles/PMC8632883/)
- Hazard ratios in an MCI cohort (ADInt, UMN) — [PMC11018822](https://pmc.ncbi.nlm.nih.gov/articles/PMC11018822/)
- Transcriptomic and proteomic enrichment (CoV-KGE) — [arXiv 2005.10831](https://arxiv.org/pdf/2005.10831)
- Later FDA approvals (TxGNN: 2 of 10 in the top 5%) — [PMC11326339](https://pmc.ncbi.nlm.nih.gov/articles/PMC11326339/)
- Expert rating (TxGNN, 12 experts; MIND/consilience, 25 drugs; ADInt, top 10s) — [PMC11326339](https://pmc.ncbi.nlm.nih.gov/articles/PMC11326339/); [PMC11326126](https://pmc.ncbi.nlm.nih.gov/articles/PMC11326126/)
- Literature curation of randomly sampled drugs (consilience paper). Each of 25 randomly selected drugs' top-1 disease was rated positive, neutral or negative: the 7-method union scored 80% positive, TransE 72%, and Rephetio had the most negatives (20%) — [PMC11326126](https://pmc.ncbi.nlm.nih.gov/articles/PMC11326126/)

**Caveat: a registered trial is not efficacy**
- CoV-KGE frames its candidates as needing future RCTs — [arXiv 2005.10831](https://arxiv.org/pdf/2005.10831)
- Hsieh et al. call trial labels a "silver standard" — [PMC8632883](https://pmc.ncbi.nlm.nih.gov/articles/PMC8632883/)
- KG-Predict lists trial status (Completed/Unknown/Recruiting) but not phase — [PMC9595135](https://pmc.ncbi.nlm.nih.gov/articles/PMC9595135/)

### Inferences
- With a lenient criterion (any NCT or any PMID co-mention), 8–10 of 10 is easy to reach for well-studied diseases such as cancer or AD. A reviewer can discount this, because co-mention is common for hub drugs. A more defensible report would show:
  - evidence tiers;
  - trial phase and whether the trial actually tests the drug for that disease (as opposed to, e.g., using it as a co-medication);
  - publication year relative to the KG version;
  - the "no evidence" and "opposite effect" counts.
- Several "trial" entries in published tables look like trials where the drug is not the intervention for that disease. I could not verify individual NCT IDs here (for example FuseLinker's omeprazole NCT00664209 for PD). The FuseLinker++ write-up should open each NCT record and record its phase, condition and role of the drug.

### Gaps
- No paper reported inter-rater agreement for literature curation.
- I found no published convention for "how many of the top 10 should be confirmed." The numbers above are descriptive only.

## Q3. Best practices, pitfalls and reviewer criticisms

### Takeaway
The main threats are:
- leakage (train–test redundancy, inverse or duplicate edges, test edges visible at inference);
- hub or degree shortcuts, where hubs are ranked high regardless of the query;
- selection bias: hand-picked diseases, expert-filtered candidates, lenient "support";
- missing baselines: no comparison of the baseline's top-k or a popularity ranking.

Best practice combines four elements:
1. exclude all known (train, valid and test) edges from the candidate list;
2. use a pre-registered query chosen for a reason (e.g., the predecessor's queries);
3. report the ranks of known answers held out from training, or a time split;
4. report the top-k of the main baseline and a popularity baseline alongside the model's, plus negative and contradicting evidence.

### Cited Findings
- **Leakage benchmark (Bioinformatics 2026).** Covers ShepherdKG, BioKG and Hetionet, and identifies three leakage types:
  - DL1, train–test redundancy (near-duplicate, reverse and Cartesian-product relations). Removing it cut ComplEx's MRR on ShepherdKG from 0.46 to 0.30, and disease–disease MRR from ~0.6 to <0.1.
  - DL2, illegitimate features: degree permutation tests.
  - DL3, unrealistic random test sampling.

  The authors recommend cold-start drug and disease splits and an external test set (Orphanet drug–rare-disease indications; only 12 survive for Hetionet). They conclude current evaluations "do not adequately reflect" real-world repurposing — [Bioinformatics btag608](https://academic.oup.com/bioinformatics/article/42/8/btag608/8767164); [bioRxiv](https://www.biorxiv.org/content/10.1101/2025.01.23.634511v3.full)
- **Cross-validation overstates new-indication discovery.** The time-resolved Rephetio-style evaluation grouped gold-standard indications by the years between network version and approval, arguing this is "a better indicator" than cross-validation — [BMC Bioinformatics 2019](https://link.springer.com/article/10.1186/s12859-019-3297-0) (search snippet; page access blocked)
- **Time-slice evaluation** (train on an earlier version, test on a later one) needs multiple snapshots — [BMC Bioinformatics, DDI KGE](https://bmcbioinformatics.biomedcentral.com/articles/10.1186/s12859-019-3284-5) (snippet)
- **Temporal split as an alternative to benchmarks.** A 2025 review calls it "a promising alternative," provided historical versions are built consistently — [Comput Biol Med 2025 review](https://www.sciencedirect.com/science/article/pii/S0010482525012247) (snippet)
- **Hub bias.** KGE models rank hub entities high regardless of the query (Bonner et al. 2022) — [arXiv 2112.06567](https://arxiv.org/abs/2112.06567v2). The choice of split reorders models — [arXiv 2105.10488](https://arxiv.org/abs/2105.10488v2)
- **Not excluding trial drugs from training.** Hsieh et al. explicitly did not exclude the trial drugs used to train their ranking model — [PMC8632883](https://pmc.ncbi.nlm.nih.gov/articles/PMC8632883/). KG-Predict does not state whether AD–drug edges were removed — [PMC9595135](https://pmc.ncbi.nlm.nih.gov/articles/PMC9595135/)
- **Expert-filtered candidates.** CoV-KGE's 41 candidates were picked "using subject matter expertise" from the ranking, which mixes model output with human selection — [arXiv 2005.10831](https://arxiv.org/pdf/2005.10831)
- **Selection effects of agreement.** In the consilience paper, the intersection of 7 methods kept only 83 candidates with MRR ≈0.98, while the union scored MRR 0.16. Curation was on 25 drugs, unblinded — [PMC11326126](https://pmc.ncbi.nlm.nih.gov/articles/PMC11326126/)
- **Reporting wrong-direction predictions.**
  - Rephetio reports 15/100 ictogenic drugs in the epilepsy top 100 — [PMC5640425](https://pmc.ncbi.nlm.nih.gov/articles/PMC5640425/)
  - TxGNN uses contraindications as a negative control in the EHR analysis (no log-OR enrichment) — [PMC11326339](https://pmc.ncbi.nlm.nih.gov/articles/PMC11326339/)
  - FuseLinker reports one "no evidence" drug (delavirdine) — [PMC12079804](https://pmc.ncbi.nlm.nih.gov/articles/PMC12079804/)
- **Few case studies compare models' top-k lists.** None of FuseLinker, DrKGC, LLaDR, KG-Predict or TarKG compares baseline predictions in the case study. Exceptions are the PAM paper (TransE 32 vs PAM-SVD 45 trial hits in the top 100) and TxGNN's benchmark across eight methods per disease area — [arXiv 2305.10467](https://arxiv.org/pdf/2305.10467); [PMC11326339](https://pmc.ncbi.nlm.nih.gov/articles/PMC11326339/)

### Inferences (project-specific; based on the user's memory notes, not on external sources)
- **Kegg50k.** The user's audit found a test-graph leak (an adjacency baseline reaches MRR 0.997) and 74% wrong-type negatives. A Kegg50k case study is risky unless candidates are type-constrained and test edges are removed from the message-passing graph at inference.
- **Hetionet and SuppKG.** FuseLinker++ only marginally beats a relation-popularity baseline here (memory: pop_rel MRR 0.037 on Hetionet, 0.061 on SuppKG). Any top-10 there must be shown next to the popularity top-10 with an overlap or Jaccard figure. Otherwise a reviewer can argue the "confirmed" drugs are just frequent drugs.
- **Recommended evidence table columns:**
  1. rank under FuseLinker++
  2. rank under KLaR
  3. rank under popularity
  4. in train/valid/test?
  5. evidence tier
  6. NCT ID with phase and the drug's role, or PMID
  7. publication year versus the KG release year
- **Choosing queries.** Fixing the queries in advance (FuseLinker's Sorafenib and PD; or every disease in a TxGNN-style area) avoids the cherry-picking critique. If queries must be hand-picked, state the selection rule.

### Gaps
- I found no paper that reports top-k overlap with a popularity baseline in a case study. This appears to be an open gap that FuseLinker++ could fill.
- Exact numbers from the 2019 time-resolved Rephetio paper could not be retrieved (Springer blocked).

## Q4. Which designs showcase (a) cold-start / inductive ability and (b) the benefit of text/LLM features over pure structure?

### Takeaway
- **Cold start:** TxGNN's zero-shot disease design is the template. Remove all indications and contraindications of a held-out disease, and the edges of similar diseases. Then rank drugs for it and validate with literature, EHR, experts or later approvals.
- **Text benefit:** I found no published case study that does a controlled with-text versus without-text comparison on a single query. LLaDR only highlights description spans; BioBLP and Nadkarni show the text benefit statistically, for low-degree and unseen entities.

A FuseLinker++ case study combining both would be novel. It would show a node unseen in training, its top-k under (i) FuseLinker++, (ii) FuseLinker++ without text or graph-text, (iii) KLaR, and (iv) popularity. Its gate weights would show that the text channel dominates for low-degree nodes.

### Cited Findings
- **TxGNN zero-shot.**
  - Held-out diseases have "considerably fewer neighbours" than training diseases (Fig. S6), because their biological neighbours were also removed.
  - Gains over baselines: indications 0.5–59.3% (mean 25.7%), contraindications 11.8–35.6% across the 9 areas.
  - Case vignettes are rare diseases with few or no treatments (Kleefstra syndrome, Ehlers-Danlos syndrome, NSIAD) — [PMC11326339](https://pmc.ncbi.nlm.nih.gov/articles/PMC11326339/)
- **Leakage benchmark.** Advocates drug-based and disease-based cold-start splits plus an external Orphanet rare-disease set — [Bioinformatics btag608](https://academic.oup.com/bioinformatics/article/42/8/btag608/8767164)
- **MOTIVE.** Provides cold-source (new drug) and cold-target (new gene) splits for inductive drug–target prediction — [arXiv 2406.08649](https://arxiv.org/pdf/2406.08649) (snippet)
- **EHR-augmented KG for unseen drugs.** Addresses drugs absent from the KG ("when a new drug is released on the market") by linking them through EHR pseudo-interactions — [PMC13274378](https://pmc.ncbi.nlm.nih.gov/articles/PMC13274378/) (snippet)
- **PrimeKG++ / BioMedKG.** Adds text descriptions and sequences and reports accurate link predictions "even for unseen nodes." In the user's earlier reading, LM-only was sometimes better than graph-contrastive — [PMC12719449](https://pmc.ncbi.nlm.nih.gov/articles/PMC12719449/)
- **Text versus structure evidence.**
  - Nadkarni et al. 2021: LMs are far better on unseen entities, and a degree-aware router gives +13–36% MRR — [ar5iv 2106.09700](https://ar5iv.labs.arxiv.org/html/2106.09700)
  - BioBLP: attribute encoders beat lookup embeddings only on low-degree entities (≈ degree 1–20) — [arXiv 2306.03606](https://arxiv.org/html/2306.03606)
  - Xu et al. IJCAI 2017: a structure/text gate weights text more for rare entities — [IJCAI 2017](https://www.ijcai.org/proceedings/2017/183)
- **LLaDR's case study.** Attributes dasatinib and quercetin's AD rank to specific description spans. The evidence for the text benefit comes from the benchmark ablation (masking descriptions hurts), not the case study — [arXiv 2510.12181](https://arxiv.org/html/2510.12181v1)
- **KLaR's ablation.** On PharmKG, MRR was 0.182 with text versus 0.169 without the text branch. Its case study does not isolate text — `/home/anhlq/Documents/2026-ltt/klar/README.md` (local)
- **DrKGC's inductive test.** Done only on WN18RR (MRR −5.4%), not on the biomedical case — [arXiv 2506.00708](https://arxiv.org/html/2506.00708v3)

### Inferences (design options for FuseLinker++)
- **Option A, PrimeKG cold-start case.** This uses the strongest margin: on edges with one node unseen, MRR is 0.141 versus KLaR's 0.011.
  1. Pick one or more drugs or diseases that are unseen in training by construction, i.e. all their edges are in test. Ideally choose them by a rule, such as the unseen disease with the most test indications.
  2. Report the ranks of their held-out true partners under FuseLinker++, KLaR, popularity, and FuseLinker++ without the text inputs.
  3. Show the novel top-10 with evidence tiers.
  4. Show the gate value or text-branch contribution for that node.

  This is a TxGNN-style held-out-entity case on a public KG. The held-out ground truth gives a quantitative "confirmed" count that does not depend on literature searching.
- **Option B, Hetionet continuity case.** Re-run FuseLinker's Sorafenib and Parkinson's queries, which removes the cherry-picking concern. Use the same four-tier evidence scheme, add the KLaR and popularity top-10 and the overlap, and report the 8/10 and 5/10 baselines from FuseLinker. Optionally add a time check: did any top-10 pair appear in trials or papers after Hetionet v1.0 (2017)?
- **Option C, time-split.** Use PrimeKG (2023) versus newer sources, e.g. DrugBank or ClinicalTrials.gov indications registered after 2023, as an aggregate AUROC or Hits@k check. This follows the TxGNN FDA-approval and ADInt post-2020-trial templates. It needs ID mapping and may be heavy.
- **Text-benefit evidence.** The convincing form is a counterfactual on the same query: rank lists with and without the text and graph-text channels, plus degree-stratified hit rates. This is stronger than LLaDR's narrative span highlighting.

### Gaps
- I found no published biomedical KG case study that directly shows top-k with versus without text for an unseen node. The novelty claim is based on absence of evidence in the sources searched, not on a systematic review.
- PrimeKG-specific case studies (other than DrKGC breast cancer and TxGNN, which builds on PrimeKG) were not exhaustively searched.
