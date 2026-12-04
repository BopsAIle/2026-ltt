# Cold-start / inductive case studies for FuseLinker++ and external evidence sources (supplements, newly approved drugs)

Context: FuseLinker++ represents nodes that have no training edges using frozen LLM embeddings of their name or profile text. On PrimeKG it scores MRR 0.141, against 0.011 for KLaR, on 485 test edges with an unseen endpoint (full filtered ranking). These notes collect (a) how published papers present new-entity case studies, (b) time-split resources that can check predictions against later knowledge, and (c) external evidence for supplement and drug predictions.

## Q1. How have other papers presented an inductive / new-entity case study, and what did they show?

### Takeaway
The best-known template is TxGNN (Nature Medicine 2024). It held out whole diseases, then checked its top-ranked drugs three ways: medical literature for three rare diseases, off-label prescriptions in EHR data from 1.27 M patients, and drugs approved after its knowledge cutoff. Generic inductive KGC papers (GraIL, NodePiece, StATIK, Daza et al. 2021, KEPLER) report only benchmark metrics on entity-disjoint splits. In biomedicine, Nadkarni et al. 2021 is the closest match to FuseLinker++: language-model text embeddings for entities with no training edges, motivated by new drugs and proteins that appear in the literature before they reach curated KGs.

### Cited Findings
**TxGNN (Huang et al., Nature Medicine, published 2024-08-07)**
- Its KG covers 17,080 diseases and 7,957 drugs from 17 sources. "92% of 17,080 diseases examined in our study have no indications." — [PMC11326339](https://pmc.ncbi.nlm.nih.gov/articles/PMC11326339/); [project page](https://zitniklab.hms.harvard.edu/projects/TxGNN/)
- **Zero-shot protocol:** each held-out disease loses all of its indication and contraindication edges. Part of the drug-to-other-concept edges are also removed, so held-out diseases keep few neighbours. Splits are either by disease area (nine areas: diabetes, adrenal gland, autoimmune, anemia, neurodegenerative, mental health, metabolic disorder, cardiovascular, cancer) or random-disease. — [PMC11326339](https://pmc.ncbi.nlm.nih.gov/articles/PMC11326339/)
- **Headline gains:** against eight methods, +49.2% for indications and +35.1% for contraindications (abstract). On the random zero-shot split, +19.0% / +23.9% AUPRC over the next-best method. Across the nine disease areas, AUPRC gains were 0.5–59.3% (mean 25.72%) for indications and 11.8–35.6% (mean 18.67%) for contraindications. On the standard, non-zero-shot split, TxGNN gains only 4.3% (0.913 vs 0.873 AUPRC for HAN). In other words, the advantage is mostly a zero-shot one, which is the same pattern as FuseLinker++ vs KLaR. The abstract and results sections use different comparison bases. — [PMC11326339](https://pmc.ncbi.nlm.nih.gov/articles/PMC11326339/)
- **Case studies (literature-validated):**
  - Kleefstra syndrome: zolpidem ranked #1, explained via GABRG2.
  - Ehlers-Danlos syndrome: tretinoin ranked #1, explained via ALB and ALDH1A2.
  - NSIAD: amyl nitrite in the top 5, explained via AVPR2 and NPR1.
  - Each case is shown with the explainer's multi-hop path.
  — [PMC11326339](https://pmc.ncbi.nlm.nih.gov/articles/PMC11326339/)
- **EHR validation (Mount Sinai):** 1,272,085 adults; 478 diseases × 1,290 drugs; 619,200 log-odds ratios. The mean log-OR was 1.09 overall, 2.26 for TxGNN's top-1 drug and 2.92 for FDA-approved indications. Example: deferasirox for Wilson's disease, log-OR 5.26. — [PMC11326339](https://pmc.ncbi.nlm.nih.gov/articles/PMC11326339/)
- **Post-cutoff approvals:** of 10 FDA approvals after the KG cutoff, 2 ranked in the top 5% of TxGNN predictions. This is a direct precedent for a "new approval" case study. — [PMC11326339](https://pmc.ncbi.nlm.nih.gov/articles/PMC11326339/)
- **Clinician study:** 12 participants (5 clinicians, 5 clinical researchers, 2 pharmacists), 16 predictions. With explanations, accuracy rose 46% (p=0.0443) and confidence rose 49%. — [PMC11326339](https://pmc.ncbi.nlm.nih.gov/articles/PMC11326339/)

**Nadkarni et al. (AKBC 2021)**
- Inductive biomedical KBC setting in which each test triple has at least one entity with no training edges, framed as "newly studied drugs or proteins that appear in the literature before being added to KBs".
- Plain ComplEx fails there because unseen entities get random embeddings. NN-ComplEx borrows the embedding of the PubMedBERT-nearest neighbour.
- Combining text and graph gives +13–36% relative MRR.
— [arXiv 2106.09700](https://arxiv.org/pdf/2106.09700)

**Generic inductive KGC papers**
- **Daza, Cochez, Groth (WWW 2021), "Inductive entity representations from text via link prediction" (the BLP paper; the name is not confirmed by this search):** a Transformer entity encoder over entity descriptions. +22% MRR on average for inductive link prediction, and +16% accuracy on entity classification and IR transfer. — [arXiv 2010.03496](https://arxiv.org/abs/2010.03496)
- **StATIK (Markowitz et al., NAACL 2022 Findings):** language model for text plus a message-passing network for structure. State of the art on three inductive benchmarks. Code at github.com/elanmarkowitz/statik. — [ACL Anthology](https://aclanthology.org/2022.findings-naacl.46/)
- **BioBLP (Daza et al. 2023):** attribute encoders, i.e. text, molecule or sequence encoders. It is lower than attribute-free baselines on standard link prediction but better on low-degree entities and on drug–protein interaction. — [arXiv 2306.03606](https://arxiv.org/pdf/2306.03606)
- **PrimeKG++ / BioMedKG (2025):** language-model embeddings plus graph contrastive learning and KGE, aimed at unseen nodes. Evaluated on PrimeKG++ and the DrugBank drug-target data. The authors note that language-model embeddings lack topology and so need fine-tuning. — [arXiv 2501.01644](https://arxiv.org/pdf/2501.01644); [PMC12719449](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12719449/)
- **GraIL (Teru et al., ICML 2020; [arXiv 1911.06962](https://arxiv.org/abs/1911.06962)) and NodePiece (Galkin et al., ICLR 2022; [arXiv 2106.12144](https://arxiv.org/abs/2106.12144)):** these define the fully-inductive, entity-disjoint benchmark splits (FB15k-237 / WN18RR / NELL-995 v1–v4). They report tables only, with no domain case study. (Cited from prior knowledge of the papers; I did not fetch them in this session.)

### Inferences
- **A recommended case-study format, following TxGNN:**
  1. Pick a few unseen entities from the 485-edge cold-start test set.
  2. Show FuseLinker++'s top-k next to KLaR's rank for the true answer.
  3. For each hit, give an external source (DrugBank label, FDA label, PubMed or clinical trial).
  4. Add a small "post-cutoff" table, for example "k of N post-2021 FDA approvals ranked in the top x%", in the same style as TxGNN's "2 of 10 in top 5%".
- **What FuseLinker++ cannot show:** it has no multi-hop explainer. The nearest substitute is text nearest neighbours of the unseen entity in LLM-embedding space, e.g. "donanemab's profile embedding is closest to lecanemab and aducanumab". That makes the cold-start mechanism visible, as Nadkarni's NN-ComplEx does.
- **Report baselines that are fair on cold-start edges:** KLaR's 0.011 is close to random for unseen nodes, which is expected. A text-only nearest-neighbour baseline (NN-KGE, as in Nadkarni) is the stronger comparison reviewers will ask for.

### Gaps
- I could not fetch the second half of the TxGNN paper (characters 100k–128k). Which 10 post-cutoff drugs TxGNN tested, and their exact ranks, remain unverified.
- I did not verify whether GraIL, NodePiece or KEPLER include any qualitative case studies. My belief that they do not is from memory.
- I did not search LLM-based KGC papers (e.g. KICGPT, DrKGC) for inductive case-study framing. DrKGC is already in the user's literature list.

## Q2. Which time-split / newer-version resources exist for PrimeKG, Hetionet and SuppKG?

### Takeaway
- **PrimeKG:** the Harvard Dataverse files have not changed (cutoff ≈ June 2021). The GitHub build scripts can rebuild with July 2023 database releases. PrimeKG-Plus (bioRxiv, July 2026) rebuilt all 20 sources to December 2025 releases. It found 55 molecular entities approved after the June 2021 cutoff, 46 of which are absent from PrimeKG, so it is a ready-made new-drug list. The Zitnik lab now points to OptimusKG (2026).
- **SuppKG:** v2 exists in the same GitHub folder (57,944 nodes). The README gives 1,321,374 edges, not 632,617 triples (see the discrepancy below).
- **Hetionet:** SPOKE is the large, continuously rebuilt KG from the same UCSF group. iKraph (PubMed to May 2023) is a literature-derived alternative.

### Cited Findings
**PrimeKG**
- The README says the repo was updated "to include database releases up to July 2023", but "the files published on Harvard DataVerse remain unchanged". Updated build scripts are provided so users can build a current version.
- A December 2023 update adds OMIM: "# of new edges: 612282", "# of new node: 32866".
- The README states that PrimeKG "has been superseded by" OptimusKG.
- Original size: 17,080 diseases, 4,050,249 relationships, >100,000 nodes, 29 edge types.
— [github.com/mims-harvard/PrimeKG](https://github.com/mims-harvard/PrimeKG)

**OptimusKG (Zitnik lab, posted 2026-04-25)**
- 190,531 nodes across 10 entity types; 21,813,816 edges across 26 relation types. Distributed as Parquet on Harvard Dataverse and through a Python client.
— [lab post](https://zitniklab.hms.harvard.edu/2026/04/25/OptimusKG/); [arXiv 2604.27269](https://arxiv.org/pdf/2604.27269)
- Sources conflict on how OptimusKG relates to PrimeKG. The PrimeKG README calls it the successor, while the preprint lists PrimeKG as a peer KG.

**PrimeKG-Plus (Nguyen et al., bioRxiv, v1 2026-07-18, v3 2026-07-27)**
- All 20 original resources rebuilt to December 2025 releases, plus OpenTargets, RepurposeDrugs and nSIDES.
- Literature-derived rare-disease content: Canavan disease, Niemann–Pick type C, Tay–Sachs and Batten disease, from 637 PubMed/PMC articles.
- 447,288 new drug–protein–disease paths.
- **Temporal validation:** 55 molecular entities approved after PrimeKG's June 2021 cutoff, of which 46 are missing from the original graph.
- Code is on GitHub under the DSDD-UCPH organization (exact link truncated). DOI: 10.64898/2026.07.14.738415.
— [Sciety record](https://sciety.org/articles/activity/10.64898/2026.07.14.738415)

**Other PrimeKG-derived builds**
- Every Cure lists a derived "PrimeKG v2.1" with 134,271 nodes and 9,372,210 edges. — [Every Cure data portal](https://data.dev.everycure.org/versions/v0.15.0/evidence/Knowledge%20Graphs/primekg)

**SuppKG (zhang-informatics/SemRep_DS, `SuppKG/` folder)**
- **v1:** SemRepDS over about 600k PubMed abstracts. 56,635 nodes; 595,222 directed edges; 31 predicates. Edges carry the sentence, PMID and BERT confidence.
- **v2 (`suppkg_v2.edgelist.tar.bz2`):** built with "abstracts published since the original pull in 2021". 57,944 nodes and **1,321,374 edges** (an nx MultiDiGraph). Nodes carry CUI, concept and semtypes; edges carry id and predicate. PMIDs and confidence scores are omitted.
- The README gives no release dates.
— [GitHub SuppKG folder](https://github.com/zhang-informatics/SemRep_DS/tree/main/SuppKG)
- **Discrepancy:** the brief's figure of 632,617 triples does not appear in the README. It may be the count of unique (h, r, t) after collapsing MultiDiGraph duplicates, but this is unverified and should be recomputed locally. The user's local SuppKG is the FuseLinker authors' derived version, not raw v1, so any v1→v2 diff has to be mapped through the same CUI and predicate filtering.

**SPOKE (Morris et al., Bioinformatics, Feb 2023)**
- About 27 M nodes (21 types) and 53 M edges (55 types) from 41 databases, rebuilt weekly. An earlier 2021–22 build had more than 3 M nodes and 15 M edges from 37 sources.
— [PMC9940622](https://pmc.ncbi.nlm.nih.gov/articles/PMC9940622/)

**iKraph (Nature Machine Intelligence 2025, 7(4):602–614)**
- Information extraction over all PubMed abstracts up to May 2023. Repurposing case studies: COVID-19, cystic fibrosis, ten diseases without satisfactory treatment, and ten common drugs.
- Real-time COVID-19 repurposing from March 2020 to May 2023, which is a form of time-sliced validation.
— [NSF PAR](https://par.nsf.gov/biblio/10589820); [bioRxiv](https://www.biorxiv.org/content/10.1101/2023.10.13.562216.full.pdf)

**FDA approval volume (CDER novel drugs)**
- 2021: 50; 2022: 37; 2023: 55; 2024: 50; 2025: 46. In 2025, 23 of 46 had orphan designation, and there were 58 novel approvals when CBER is included.
— [FDA Novel Drug Approvals 2025](https://www.fda.gov/drugs/novel-drug-approvals-fda/novel-drug-approvals-2025); [RAPS](https://www.raps.org/news-and-articles/news-articles/2026/1/cder-approved-46-novel-drugs-in-2025,-half-for-rar)
- Taken together, these give about 238 CDER novel drugs approved after PrimeKG's cutoff (2021 partial through 2025), as candidate unseen drug entities.

**Specific post-2021 drugs suggested for the case study**
- **Donanemab (Kisunla):** traditional FDA approval in July 2024 for early symptomatic AD (MCI or mild dementia). It is an anti-amyloid antibody given monthly, and therapy can stop once plaques clear. The FDA declined accelerated approval in January 2023. — [NPR 2024-07-02](https://www.npr.org/2024/07/02/g-s1-7930/fda-approves-alzheimers-drug); [Fierce Pharma](https://www.fiercepharma.com/pharma/game-lillys-alzheimers-drug-kisunla-challenger-biogen-and-eisais-leqembi-gains-full-fda-nod)
- **Lecanemab (Leqembi):** traditional approval in July 2023 after an earlier accelerated approval. It is an anti-amyloid antibody given every two weeks. — [Fierce Pharma](https://www.fiercepharma.com/pharma/game-lillys-alzheimers-drug-kisunla-challenger-biogen-and-eisais-leqembi-gains-full-fda-nod); [ABC/AP](https://abcnews.go.com/Health/wireStory/fda-approves-alzheimers-drug-modestly-slow-disease-111619103)
- **Tirzepatide (Mounjaro / Zepbound):** a dual GIP and GLP-1 receptor agonist.
  - Zepbound was approved for weight management in November 2023 and for moderate-to-severe obstructive sleep apnea with obesity on 2024-12-20, the first drug for OSA.
  - Mounjaro, for type 2 diabetes, is the same molecule at lower doses.
  — [FDA press release](https://www.fda.gov/news-events/press-announcements/fda-approves-first-medication-obstructive-sleep-apnea); [NPR](https://www.npr.org/2024/12/21/nx-s1-5236098/zepbound-sleep-apnea-approved-fda)

### Inferences
- **Most practical time-split for PrimeKG:**
  1. Take the 46 missing entities from PrimeKG-Plus, or cross-check FDA lists for 2021-H2 to 2025 against PrimeKG drug names.
  2. Build a text profile for each one, e.g. from its DrugBank or FDA label summary.
  3. Rank PrimeKG diseases and genes for it, using FuseLinker++ in cold-start mode.
  4. Score against the real label indications and targets.
  This is the "new drug added after the KG" scenario, and it is fully external to the test split.
- **Tirzepatide is attractive** because its targets (GIPR, GLP1R) and several indications (T2D, obesity, OSA) are all well documented. A good result would be GLP1R and GIPR ranked high as targets and obesity / T2D ranked high as indications. Donanemab and lecanemab are AD showcases, with target APP / amyloid-β and indication AD.
  - Before using any of them, check that they are truly absent from PrimeKG; lecanemab may already have a DrugBank ID in the 2021 data.
- **SuppKG v2 minus v1** (new edges among existing nodes, plus about 1.3 k new nodes) is a natural time-split for SuppKG.
  - Caveat: v2 edges are SemRep literature mining, i.e. "a paper said so", not verified facts.
  - Caveat: the local SuppKG is the authors' derived version.
- **Hetionet v1.0 (2017):** checking against SPOKE edges is possible but heavy (27 M nodes). Matching DrugBank and Entrez IDs between them should be straightforward, because both come from the Baranzini lab ecosystem. This is my inference; the SPOKE–Hetionet lineage was not confirmed by sources in this session.

### Gaps
- The list of the 46 post-cutoff drugs missing from PrimeKG and PrimeKG-Plus's exact node and edge counts are unverified, because the full text returned 403. Get them from the bioRxiv PDF or the DSDD-UCPH GitHub.
- Release dates of SuppKG v2 are not stated in the README, and the 632,617 figure is unverified.
- I found no official "Hetionet v2". I did not search DRKG (2020) or TarKG (2024) for sizes.
- Whether lecanemab, donanemab and tirzepatide appear in PrimeKG's DrugBank snapshot needs a local grep over PrimeKG node names.
- The Mounjaro T2D approval date (May 2022) and the lecanemab accelerated approval date (January 2023) come from memory and were not confirmed by fetched sources.

## Q3. Strongest-evidence supplements for AD / cognitive decline, and well-documented supplement–drug interactions

### Takeaway
Authoritative reviews (NCCIH Clinical Digest, July 2022; Cochrane) find no supplement with convincing evidence of preventing or treating AD.
- The "positive" signals are weak: ginkgo EGb-761 at 240 mg/day in some AD meta-analyses; vitamin E possibly slowing functional decline in AD; long-term B vitamins in one 2022 meta-analysis; the Souvenaid/LipiDiDiet post-hoc 36-month result.
- Most of these would therefore appear in SuppKG as literature-mined TREATS / PREVENTS edges that clinical evidence does not support.
- Supplement–drug interactions are much better established. Ginkgo + warfarin is linked to major bleeding, and St John's wort is a potent CYP450 and P-gp inducer. These are the safer choice for a "validated prediction" case study.

### Cited Findings
**NCCIH overall verdict**
- "Direct evidence that dietary supplements can prevent Alzheimer's disease or other forms of dementia is lacking." — [NCCIH Clinical Digest, July 2022](https://www.nccih.nih.gov/health/providers/digest/dietary-supplements-and-cognitive-function-dementia-and-alzheimers-disease-science); [NCCIH consumer tips](https://www.nccih.nih.gov/health/tips/things-to-know-about-dietary-supplements-for-cognitive-function-dementia-and-alzheimers-disease)

**Per-supplement evidence (all from the NCCIH Clinical Digest, July 2022, unless another source is linked)**

| Supplement | Studies | Verdict |
|---|---|---|
| Ginkgo biloba | GEM trial (DeKosky 2008 JAMA), EGb-761 in >3,000 older adults | Did not reduce dementia or AD incidence |
| | Snitz 2009 | No slowing of cognitive decline |
| | Tan 2015 meta-analysis (2,561 participants) | 240 mg/day stabilised or slowed decline at 22–26 weeks |
| | Liao 2020 (7 RCTs, 939 AD patients) | Some cognitive benefit, no functional benefit |
| | Yang 2016 (21 RCTs, 2,608 participants) | Possibly beneficial, but low quality |
| | Safety | May increase bleeding |
| Omega-3 | Burckhardt 2016 Cochrane (3 RCTs, 632 participants, mild–moderate AD) | No convincing efficacy |
| | Brainard 2020 (38 RCTs, 49,757 participants) | Little or no effect on new cognitive impairment |
| | Sydenham 2012 Cochrane (>3,500 participants without dementia) | No benefit |
| Vitamin E | Farina 2017 Cochrane (2 RCTs, 820 participants) | No prevention of MCI → dementia; moderate-quality evidence it may slow functional decline in AD |
| | Wang 2021 (14,262 participants) | Inconclusive |
| | Safety and interactions | Anticoagulants, antiplatelets, simvastatin/niacin; SELECT trial: 400 IU/day may raise prostate cancer risk |
| Curcumin | Rainey-Smith 2016 RCT (96 participants, 12 months) | Limited effects |
| | Voulgaropoulou 2019 review | Preclinical promise, inconsistent clinical results, bioavailability problems |
| B vitamins | 2018 Cochrane (5 trials, 879 participants) | No benefit |
| | 2022 meta-analysis (95 studies, 46,175 participants) | May slow decline with early, long-term use; higher folate linked to lower dementia risk |
| Melatonin | McCleery 2014 Cochrane | No sleep benefit in AD |
| Coconut oil | Small trials only | No support |
| Multivitamins, vitamin D | Mentioned only briefly | No clear benefit in well-nourished people |

- **Huperzine A:**
  - Cochrane review (Li et al. 2008): "insufficient evidence" (6 trials, mostly low quality, probable publication bias). — [Cochrane CD005592](https://www.cochrane.org/CD005592/DEMENTIA_huperzine-a-for-alzheimers-disease)
  - Yang et al. 2013 PLoS One meta-analysis: 20 RCTs, 1,823 participants, mostly high risk of bias, no severe adverse events. — [PMC3781107](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3781107/)
  - Note: huperzine A is itself an acetylcholinesterase inhibitor, mechanistically similar to donepezil. This makes it a nice KG example of a supplement linked to the drug target ACHE.
- **Souvenaid / Fortasyn Connect (LipiDiDiet, Soininen et al. 2021):**
  - Design: 311 people with prodromal AD.
  - Result at 36 months: 60% less decline on the composite cognitive endpoint (between-group difference 0.212), with a similar effect on CDR-SB.
  - Caveat: only 81 participants were in the 36-month efficacy analysis.
  - Funded partly by Danone Nutricia.
  — [PubMed 32920957](https://pubmed.ncbi.nlm.nih.gov/32920957/); [PMC7821311](https://pmc.ncbi.nlm.nih.gov/articles/PMC7821311)
- **Supplement–drug interactions:**
  - Ginkgo + warfarin is "associated with increased risk for major bleeding events compared to warfarin alone". St John's wort has an "overall high risk of drug interaction" as a "potent inducer of both cytochrome P-450 enzymes and intestinal P-glycoprotein". NCCIH also cautions that most listed herb–drug interactions are hypothetical, i.e. from animal or in vitro data. — [NCCIH Herb-Drug Interactions digest, December 2024](https://www.nccih.nih.gov/health/providers/digest/herb-drug-interactions-science)
  - St John's wort reduces warfarin effectiveness. St John's wort and goldenseal "should be avoided by most patients receiving any pharmacologic therapy", and many in vitro interactions were not confirmed in humans. — [AAFP 2017, Asher et al.](https://www.aafp.org/pubs/afp/issues/2017/0715/p101.html)

### Inferences
- **Case study type A: supplement → AD.** Frame it as "does the model reproduce what the literature claims, and how does that compare with clinical evidence", not as "the model found a cure".
  - Ginkgo, vitamin E, huperzine A and omega-3 are good queries.
  - Expect SuppKG to contain many TREATS edges to AD, because SemRep mines claims from mechanistic and preclinical papers. A FuseLinker++ prediction ranked high but rated "insufficient evidence" by Cochrane should be labelled honestly as "literature-supported, not clinically validated".
- **Case study type B: interactions.** This is better ground truth. Rank drugs for St John's wort or ginkgo with SuppKG relation INTERACTS_WITH, then check the hits against the NCCIH and AAFP tables:
  - St John's wort: warfarin, cyclosporine, oral contraceptives, antiretrovirals, SSRIs.
  - Ginkgo: warfarin and other anticoagulants.
  The partner list beyond warfarin is from general knowledge; confirm each against the AAFP table. These interactions have a clear mechanism (CYP3A4 / P-gp induction, additive bleeding risk) that is easy to explain to a non-biomedical reader.
- **For cold-start:** pick a supplement with few or zero SuppKG training edges, e.g. a newer product such as Souvenaid / Fortasyn if absent, or citicoline / PQQ. Show that the text profile alone places it near related compounds.

### Gaps
- I did not fetch NIH ODS fact sheets (ginkgo, omega-3, vitamin E) individually, nor the COSMOS multivitamin / cocoa-flavanol cognition trials (2022–2024) or resveratrol trials. The NCCIH digest does not cover them.
- No newer Cochrane update for huperzine A was found beyond 2008/2010.
- The full partner list in NCCIH's December 2024 interaction digest was not extracted, beyond ginkgo–warfarin and St John's wort's general CYP/P-gp induction.
