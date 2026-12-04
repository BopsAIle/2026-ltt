# Time-split ("prospective rediscovery") ground truth for FL++ on Hetionet, SuppKG and PrimeKG

Scope and method. Compiled 2026-12-02. The goal is facts that appeared after each graph's snapshot, which can be used to check FL++ predictions made from the old graph. These notes build on `research_notes/Case study cho FuseLinker/cold_start_and_supplements.md` (Q2) and do not repeat it.

Besides web sources, I ran local counts against the user's datasets:
- the live DrugCentral public PostgreSQL instance (DB version 56, built 2026-09-02);
- the supp.ai snapshot (2021-10-20);
- SuppKG v2 from GitHub;
- MONDO release 2026-12-01.

The scripts and their outputs are in the session scratchpad, which routine cleanup can clear:
- `/tmp/claude-1007/-home-anhlq-Documents-2026-ltt/27c5d958-2ab9-4a55-96f0-9de1c2740f49/scratchpad/cs3_temporal/scripts/`
  - `dc_dump.py`, `dc_map.py`, `dc_years.py`
  - `supp_time.py`, `supp_clean.py`, `supp_pmid.py`
- outputs: `*.out` files one level up, in `.../cs3_temporal/`.

The downloads (DrugCentral table dumps, supp.ai, SuppKG v2, MONDO) are in `.../cs3_temporal/downloads/`. No project files were modified. Cited local numbers are marked **[local]**, with the script name.

Plain-language glossary for the user:
- **Indication:** a disease a drug is officially approved to treat.
- **Off-label use:** a common use that is not officially approved.
- **Target / binds:** the protein (gene product) a drug acts on.
- **INN stem:** the standard drug-name suffix, e.g. "-tinib" for kinase inhibitors, "-mab" for antibodies, "-gliflozin" for SGLT2 inhibitors. A stem says what kind of drug it is, but not which disease it is for.
- **DOID / MONDO:** disease ID systems.
- **DrugBank ID (DBxxxxx):** a drug ID.
- **UMLS CUI (Cxxxxxxx):** a general medical concept ID.

---

## Q1. Hetionet v1.0 (2017): best source of post-snapshot compound–disease and compound–gene facts, prior time-split work, and the ID mapping

### Takeaway
The best source is **DrugCentral** (CC BY-SA 4.0; DB version 2026-09-02; free public Postgres plus downloadable files).

- It gives FDA first-approval dates, indications keyed by UMLS CUI and SNOMED, and human targets, all linked to DrugBank IDs.
- **437 compounds first FDA-approved from 2017-01-01 onward are not in Hetionet.** Of these:
  - 132 have ≥1 indication mappable to Hetionet's 137 diseases (162 compound–disease pairs);
  - 353 have ≥1 human target among Hetionet genes (2,515 pairs) **[local]**.
- The answer diseases are hubs (median train degree 402). That matches FL++'s regime: a new, zero-edge query and a well-connected answer.
- New edges between existing Hetionet compounds cannot be dated. The 410 DrugCentral indications and 6,206 DrugCentral targets absent from Hetionet are mostly "missed", not "newly discovered".
- No published Hetionet time-split exists. The closest precedents are Mayers et al. 2019 (time-resolved, but on SemMedDB) and Rephetio's own external DrugCentral and clinical-trial validation.

### Cited Findings
**What Hetionet v1.0 contains, and therefore what is upstream of it**
- Hetionet v1.0 (the eLife article is dated 2017-09-22) has 47,031 nodes of 11 types and 2,250,197 edges of 24 types. Metaedge counts: CtD 755 (387 compounds × 77 diseases), CpD 390, CbG 11,571 (1,389 compounds × 1,689 genes). — [hetio/hetionet README](https://github.com/hetio/hetionet); [describe/edges/metaedges.tsv](https://raw.githubusercontent.com/hetio/hetionet/main/describe/edges/metaedges.tsv)
- Compounds are **DrugBank 4.2 approved small molecules with a documented chemical structure**, 1,552 nodes in total. CbG edges come from BindingDB (October 2015 release, affinity ≤1 μM), DrugBank 4.2 and DrugCentral; the Results section also mentions ChEMBL, so the paper is internally inconsistent here. CtD/CpD come from **PharmacotherapyDB**: 1,388 candidate indications from MEDI-HPS, LabeledIn, EHRLink and PREDICT, curated by physicians into 755 disease-modifying and 390 symptomatic therapies (97 diseases, 601 compounds). The diseases are a "DO Slim" of 137 terms, none a subtype of another. — [Rephetio manuscript](https://git.dhimmel.com/rephetio-manuscript/)
- Rephetio's own external validation: on 210 additional DrugCentral indications AUROC was 85.5% (prior alone 54.1%), and on 5,594 clinical-trial indications 70.0% (prior 62.5%), against 97.4% on the 755 training indications. — [Rephetio manuscript](https://git.dhimmel.com/rephetio-manuscript/); [PMC5640425](https://pmc.ncbi.nlm.nih.gov/articles/PMC5640425/)
- Licence: Hetionet's original content is CC0, but each source keeps its own licence. — [hetio/hetionet README](https://github.com/hetio/hetionet)

**Prior time-split work (none on Hetionet itself)**
- **Mayers, Li, Queralt-Rosinach & Su, BMC Bioinformatics 2019, 20:653.** They built SemMedDB networks as of historical years (SemMedDB 31R, processed to 2018-06-30) and dated each gold-standard indication by DrugCentral's *first worldwide approval year* for that drug–indication pair. The gold standard was 10,938 DrugCentral pairs, which became 5,337 indications after mapping and merging.
  - 5-fold CV gave AUROC 0.95 (AUPRC 0.74).
  - The time-resolved setting peaked at about 0.80–0.82 AUROC for the 1985 network; the abstract and results report different numbers.
  - For indications more than about 5 years past the network year, AUROC fell to about 0.70 and AUPRC to about 0.15.
  - The paper uses Rephetio's algorithm but does **not** time-split Hetionet.
  — [PMC6907279](https://pmc.ncbi.nlm.nih.gov/articles/PMC6907279/); [PubMed 31829175](https://pubmed.ncbi.nlm.nih.gov/31829175/)
- Standard Hetionet link-prediction benchmarks split the 755 CtD edges at random (483/121/151), with no temporal holdout. — [arXiv 2103.10367](https://arxiv.org/pdf/2103.10367) (search snippet)
- The closest recent temporal benchmark is on another graph: a ChEMBL 36 knowledge graph with training ≤2022 and testing 2023–2025, plus hard negatives from failed assays and trials. External validation confirmed 6 of the top 14 novel predictions. No code URL is given. — [arXiv 2603.01537](https://arxiv.org/abs/2603.01537) (2026-03-02)

**DrugCentral (recommended source)**
- The download page lists:
  - the PostgreSQL dump, dated 09/25/2026;
  - a public read-only instance at `unmtid-dbs.net:5433` (user `drugman`);
  - the Docker image `unmtransinfo/drugcen-2027-db`;
  - `drug.target.interaction.tsv.gz` at `https://unmtid-dbs.net/download/DrugCentral/2027/`;
  - FDA/EMA/PMDA approval CSVs.
  — [drugcentral.org/download](https://drugcentral.org/download)
- Licence: Creative Commons BY-SA 4.0. — [drugcentral.org/privacy](https://drugcentral.org/privacy)
- I checked the URLs on 2026-12-02:
  - `drug.target.interaction.tsv.gz`: HTTP 200, 956,583 bytes, last-modified 2026-09-27;
  - `static/FDA_Approved.csv`: HTTP 200, 42 KB. It lists only struct_id and name, with no dates; the dates are in the database `approval` table.
  - **[local]**
- Public DB contents **[local, dc_q.py]**:
  - `dbversion` 56, built 2026-09-02;
  - `omop_relationship`: 12,231 indications, 2,525 off-label uses, 27,755 contraindications;
  - `approval`: 2,675 FDA rows, latest 2026-03-26;
  - `identifier`: 4,447 DRUGBANK_ID rows, 5,372 UMLSCUI rows.
- The DrugCentral 2023 paper reports 2,437 human indications and 285 drugs newly approved up to 2022-03-31. — [PMC9825566](https://pmc.ncbi.nlm.nih.gov/articles/PMC9825566)

**Mapping onto Hetionet [local, dc_map.py]**
- **Compounds:** DrugCentral `identifier` DRUGBANK_ID → `Compound::DBxxxxx`. 1,523 of 1,552 Hetionet compounds match.
- **Diseases:** DrugCentral indication UMLS CUI or SNOMED → DOID via `doid.obo` xrefs (`fuselinker_plus/raw/disease_ontology/doid.obo`), then is_a ancestors → one of the 137 DO-Slim diseases. Ancestor propagation is needed because the slim is coarse; PharmacotherapyDB used the same idea.
- **Genes:** DrugCentral `gene` symbol → Hetionet Gene node name, which is the symbol; Hetionet IDs are `Gene::<Entrez>`.
- **New compounds, first FDA approval ≥2017-01-01:** 445 in DrugCentral. 8 already have a Hetionet DrugBank ID; **437 are new**. 132 of the 437 have indications on Hetionet diseases (162 pairs), and 353 have human targets among Hetionet genes (2,515 pairs).
- Per year (new / with a mapped indication / with a mapped target):

  | Year | New | With indication | With target |
  |---|---|---|---|
  | 2017 | 47 | 18 | 34 |
  | 2018 | 56 | 16 | 42 |
  | 2019 | 52 | 17 | 44 |
  | 2020 | 60 | 16 | 46 |
  | 2021 | 48 | 14 | 42 |
  | 2022 | 33 | 12 | 28 |
  | 2023 | 54 | 13 | 45 |
  | 2024 | 41 | 15 | 34 |
  | 2025 | 45 | 10 | 37 |

  — **[local, dc_years.py]**
- **Top answer diseases** (count, then Hetionet train degree): hematologic cancer (27; 899), lung cancer (15; 525), migraine (8; 59), type 2 diabetes (6; 243), multiple sclerosis (6; 166), atopic dermatitis (5; 77), obesity (4; 402). The median train degree of answer diseases is **402**. **[local]**
- **Existing compounds:** DrugCentral has 947 indication/off-label pairs among Hetionet nodes. 537 are already CtD/CpD and 410 are absent (142 of those off-label). DrugCentral does not date individual indications, so the 410 cannot be split into "new since 2017" and "missed by PharmacotherapyDB". **[local]**
- **Existing compound–gene pairs:** 11,098 DrugCentral human pairs map; 4,892 are already CbG and 6,206 are absent. Only 1,104 of 16,926 human DTI rows carry a reference year, so only **1** absent pair can be dated ≥2017. DrugCentral targets are not usable as a dated time-split. **[local]**
- **Leakage in node text:** in the local `hetionet_aligned/fp_names_rich.json`, compound profiles are **name only** (e.g. "Compound: Metformin."). Disease profiles hold the DOID definition. So compound text cannot leak indications; the only leak path is the text encoder's pretraining corpus. **[local]**

**repoDB status**
- The host `apps.chiragjpgroup.org/repoDB/` returned no usable response (HTTP 405 on HEAD) **[local]**. `repodb.net` is an unrelated .NET library — [repodb.net](https://repodb.net). The earlier notes already flag repoDB as a frozen 2017 snapshot.

### Inferences
- **Design H1, the cleanest Hetionet time-split ("new compound arrives"):**
  1. Take compounds first FDA-approved after the cutoff that are absent from Hetionet.
  2. Give each a profile identical in form to existing compounds ("Compound: <name>."), and embed it with the same frozen encoders. The authors' BERT/Flan-T5 rows are name embeddings, so this is exactly reproducible.
  3. Rank the 137 diseases (CtD) and about 20k genes (CbG) for each.
  4. Ground truth: 162 indication pairs and 2,515 target pairs, from DrugCentral's FDA-dated approvals.
  - This is FL++'s verified regime: query with no edges, well-connected answer.
- **Main leakage risk: the encoder, not the KG.** PubMedBERT (PubMed up to about 2020) and Flan-T5 (2022) may have seen 2017–2021 drug names next to their target diseases.
  - Restrict the headline set to approvals after the newest encoder's pretraining data, i.e. 2023–2025: about 38 compounds with indications and about 116 with targets.
  - Report 2017–2022 separately as "possibly seen by the encoder".
  - Name-only BERT-base (2018 Wikipedia/Books) is the cleanest encoder for 2019+ drugs.
- **INN stems are a legitimate but strong signal.** For example, a "-tinib" name points to cancer and kinases.
  - Compare against a "stem-only" baseline: map each stem to its most frequent disease or target among existing compounds.
  - Compare against popularity. Popularity will be strong because the answers are hubs; hematologic cancer and lung cancer alone cover 42 of 162 pairs.
- Hetionet's coarse disease slim maps only about 30% of new drugs to a disease (132/437), because many new drugs are for rare diseases outside the slim. Targets map much better (81%).
- Biologics such as antibodies are "new" in DrugCentral, but Hetionet compounds are small molecules only. Consider restricting to small molecules, or flagging biologics.

### Gaps
- Exact DrugCentral approval types (supplemental vs original NDA) were not separated. "First FDA approval" is the minimum FDA approval date per structure, so new indications for old drugs cannot be dated from DrugCentral. ChEMBL's `drug_indication` table, with max phase and references, or FDA label histories would be needed. Not tested this session.
- I did not verify which encoder corpora contain which drug names. The encoder-leak cutoffs above are inferences.
- I did not fetch the latest PharmacotherapyDB or repoDB versions. Both appear frozen (2016 and 2017).
- Rephetio's paper is internally inconsistent about whether ChEMBL fed CbG.

---

## Q2. SuppKG: newer releases, a PMID-year time split, SemMedDB, and open supplement–drug interaction resources

### Takeaway
**SuppKG v2 minus v1** is a real time split:
- v1 was committed 2021-06-14 and its newest PMID is about October 2020;
- v2 was committed 2024-03-02 from abstracts published after the 2021 pull.

It yields 13,494 new node pairs among local train nodes **[local]**. But the new facts are SemRep text-mining output, the supplement nodes are hubs (few low-degree queries), and the clean supplement subsets are small:
- 500 supplement→disease TREATS/PREVENTS pairs;
- 272 supplement–drug INTERACTS_WITH pairs;
- only 9 and 4 of these have a low-degree query and a hub answer.

Other options:
- **supp.ai** (CC BY-NC 4.0, snapshot 2021-10-20, 59,096 supplement–drug interactions keyed by UMLS CUI): an independent extractor, but 5,480 of its 5,598 pairs that are new to SuppKG come from pre-2021 papers. It works as an external "missed-fact" ground truth, not a time split.
- **SemMedDB VER43_R** (final release, PubMed to 2024-05-08): needs a UMLS licence.
- **iDISK 2.0** (2025): no download was found.
- **Internal PMID-year split:** about 34k triples first seen in 2019–2020 would form a cheap "pseudo-prospective" test, needing no external data.

### Cited Findings
**SuppKG releases**
- GitHub commit history for the `SuppKG/` folder: v1 JSON added 2021-06-14 ("adding json file of SuppKG"), README updates on 2021-06-17, and **"Adding SuppKG v2 update" on 2024-03-02**. — [GitHub API commits, SemRep_DS/SuppKG](https://api.github.com/repos/zhang-informatics/SemRep_DS/commits?path=SuppKG); [SuppKG folder](https://github.com/zhang-informatics/SemRep_DS/tree/main/SuppKG)
- v2 (`suppkg_v2.edgelist.tar.bz2`, HTTP 200, 57.2 MB compressed, 278 MB edge list) is one line per (head, tail, {predicate: sentence}). It has no PMIDs and no confidence scores. The README says it was built from abstracts published since the original 2021 pull. — [SuppKG folder](https://github.com/zhang-informatics/SemRep_DS/tree/main/SuppKG); **[local]**
- Local v1 provenance (`suppkg_v1/fp_provenance.tsv`): maximum PMID 33,108,824. In supp.ai's PMID→year metadata, the first PMIDs of 2020 and 2021 are about 31.95 M and 33.44 M, so v1's literature ends around late 2020. **[local, supp_pmid.py]**

**SuppKG v2 − v1, counted against the local `suppkg_v1` (15 predicates, one node per CUI) [local, supp_time.py, supp_clean.py]**
- **Overall counts:**
  - v1: 589,013 canonical triples (symmetric relations collapsed);
  - v2: 625,926 canonical triples and 57,944 nodes;
  - v2 triples not in v1: 36,913, of which 21,996 use the local 15 predicates;
  - both endpoints are local train nodes: 17,010;
  - **the node pair is unlinked in v1 and in the local graph: 13,494**;
  - all of their sentences are absent from v1: 13,325.
- **New pairs by relation:**

  | Relation | Pairs |
  |---|---|
  | AFFECTS | 2,980 |
  | TREATS | 2,065 |
  | INTERACTS_WITH | 1,437 |
  | COEXISTS_WITH | 1,376 |
  | STIMULATES | 959 |
  | CAUSES | 895 |
  | INHIBITS | 873 |
  | AUGMENTS | 683 |
  | ASSOCIATED_WITH | 643 |
  | DISRUPTS | 533 |
  | PREVENTS | 478 |
  | PREDISPOSES | 311 |
  | PRODUCES | 217 |
  | MANIFESTATION_OF | 32 |
  | COMPLICATES | 12 |

- **Support and the FL++ regime:**
  - only 602 new pairs have ≥2 distinct sentences;
  - 1,621 have a low-degree node (train degree ≤5) paired with a hub (≥50);
  - 5,683 touch an iDISK supplement (DC) node: 1,099 TREATS/PREVENTS and 847 INTERACTS_WITH.
- **Clean subsets** (generic nodes such as "patient" and "control group" removed; semantic types filtered):
  - **A. supplement (DC) → disease (dsyn/neop/mobd/patf/sosy), TREATS/PREVENTS:** 500 pairs; 27 with ≥2 sentences; 12 with a query of degree ≤5; **9** of those with an answer of degree ≥50. Median answer degree 140.
  - **B. supplement (DC) INTERACTS_WITH drug (phsu/orch):** 272 pairs; 18 with ≥2 sentences; 8 with a query of degree ≤5; **4** of those with an answer of degree ≥50.
- **Noise:** the top multi-sentence new pairs include SemRep artefacts, e.g. "objective AFFECTS perf", "supplementation TREATS h&p.px", and "morph" or "marsh gas" as drug names.
- **New nodes:** 1,309 v2 nodes are absent from v1. 1,120 of them have ≥1 edge to a local train node (125 have ≥5), but only 9 are DC supplements. So v2 offers few cold-start *supplements*.

**Internal PMID-year split [local, supp_pmid.py]**
- Triples grouped by the year of their earliest PMID (approximate, from supp.ai PMID→year calibration):

  | Year | Triples |
  |---|---|
  | <2010 | 171,662 |
  | 2010 | 11,600 |
  | 2011 | 9,963 |
  | 2012 | 14,252 |
  | 2013 | 13,811 |
  | 2014 | 16,365 |
  | 2015 | 14,510 |
  | 2016 | 15,031 |
  | 2017 | 16,305 |
  | 2018 | 18,236 |
  | 2019 | 21,713 |
  | 2020 | 12,032 |

- Triples first seen in 2019–2020: 27,043 in train, 3,391 in valid, 3,311 in test. These counts are provenance-key counts, which come to 375k rather than the graph's 335,883 canonical triples, because some symmetric pairs appear in both orientations.
- The ADInt paper (built from SuppKG + SemMedDB) already used this kind of split: triples ordered by publication date, split 8:1:1 with cut points in April 2020 and April 2021 (R-GCN MRR 0.439). — [PMC11018822](https://pmc.ncbi.nlm.nih.gov/articles/PMC11018822/) (via the earlier notes)

**SemMedDB**
- VER43_R is the **final** release: MEDLINE 2022 baseline plus PubMed updates through **2024-05-08**, with 130,480,195 predications. PREDICATION is about 3.1 GB as CSV or MySQL. There are no more annual releases. It needs an accepted UMLS licence and a UTS login. Tools are "no longer maintained as of December 31, 2024". — [SemMedDB download page](https://lhncbc.nlm.nih.gov/ii/tools/SemRep_SemMedDB_SKR/SemMedDB_download.html) (HTTP 200, last-modified 2025-01-21, **[local]**)
- SemMedDB rows carry PMIDs, and the CITATIONS table carries publication dates. So predications after 2020-10 involving SuppKG CUIs could extend v2 to May 2024. This is my inference from the schema; I did not test it. SuppKG uses its own SemRep variant (SemRepDS) plus iDISK DC IDs, so SemMedDB supplements would need CUI→DC mapping.

**supp.ai (Allen AI / UW)**
- The live site (HTTP 200) embeds `version 20211020_01`: 59,096 interactions, 4,910 agents, 2,044 supplements, `updated_on 2021-10-20`. The download is `https://storage.googleapis.com/uw-supp-ai-data/20211020_01.tar.gz` (HTTP 200, 40.3 MB). Licence: CC BY-NC 4.0 (linked on the page). — [supp.ai](https://supp.ai); paper [arXiv 1909.08135](https://arxiv.org/abs/1909.08135); **[local]**
- Archive contents: `cui_metadata.json` (4,910 CUIs: 2,866 drug, 2,044 supplement, with names, definitions and synonyms), `sentence_dict.json` (59,096 CUI-pair keys → evidence sentences with paper_id), `paper_metadata.json` (168,549 papers with year, PMID, and animal/human/clinical flags). **[local]**
- **Overlap with local `suppkg_v1` [local, supp_time.py]:**
  - 1,667 supp.ai CUIs are SuppKG nodes (1,616 in train);
  - 5,747 interactions have both CUIs among train nodes;
  - only 149 are already linked in SuppKG (55 as INTERACTS_WITH), leaving **5,598 unlinked**;
  - by earliest evidence year: <2010: 3,903; 2010–2020: 1,577; **2021+: 118**;
  - 2,522 have ≥2 sentences, and 882 have a low-degree node with a hub partner.
  - supp.ai uses UMLS CUIs for supplements, while SuppKG supplements are iDISK `DC` IDs. The overlap therefore runs through SuppKG's CUI-typed nodes, not its DC nodes; a DC↔CUI map from iDISK would raise coverage.
- supp.ai sentences by publication year peak in 2015–2019 (32,954 in the 2015 bin). **[local]**

**iDISK / iDISK 2.0**
- iDISK v1 is on the University of Minnesota repository (DOI 10.13020/d6bm3v): a Neo4j dump plus UMLS-style RRF files, CC BY-SA 3.0 US. One UMN record is marked "DATASET NO LONGER AVAILABLE". — [UMN Conservancy](https://conservancy.umn.edu/items/7dec9015-c428-44d3-80c7-625e0800d008); [search listing](https://conservancy.umn.edu/items/e48cf437-d9b1-4ccf-8d34-0351cd6022e3)
- iDISK 2.0 (JMIR 2025): 174,317 entities, including 8,091 supplement ingredients, 163,806 products, 786 diseases and 625 drugs, with 6 relation types. Built from LNHPD, DSLD, MSKCC and NMCD (NatMed, which is proprietary). — [JMIR 2025;e67677](https://www.jmir.org/2025/1/e67677/XML); [medRxiv 2024.09.11.24313513](https://medrxiv.org/content/10.1101/2024.09.11.24313513.full.pdf)

### Inferences
- **SuppKG is the weakest dataset for a time split that fits FL++'s strength.**
  - Supplement nodes are hubs (DC query degrees in the hundreds), so "new or low-degree query → hub answer" pairs are rare: 9 + 4 in the clean subsets.
  - The time-split labels are themselves SemRep extractions ("a later abstract said so"), with obvious noise.
  - The popularity baseline is already about equal to FL++ on SuppKG (0.061 vs 0.063).
- **If SuppKG is used anyway:**
  - (a) Test FL++ (trained on local v1) on the 13,494 v2-new pairs, reported by relation and by query degree, against Pop and KLaR. A paired comparison like case study #2's c2 analysis is the only robust readout.
  - (b) Use **supp.ai as an independent cross-check** of INTERACTS_WITH predictions (a different extractor, so not circular). Frame it as "facts missed by SuppKG", not "future facts", because 98% of the supp.ai-only pairs are from pre-2021 papers.
- **Leakage:**
  - SuppKG node text comes from v1 `terms` plus train-neighbour names, so v2-only facts are not in the text.
  - But v2 contains v1 (v2 minus v1 must be diffed at the sentence level, as done here).
  - supp.ai overlaps SuppKG's PubMed abstracts: the source papers are shared even though the extraction differs.
- The internal PMID-year split is free and reproducible, but it means retraining on the pre-2019 subgraph. It is a "temporal generalisation" experiment, not a discovery case study.

### Gaps
- I did not obtain SemMedDB VER43_R (UMLS licence pending, see the umls-uts-guide memory). The number of SuppKG-mappable predications after 2020-10 is therefore unknown.
- I found no iDISK 2.0 download, and no evidence that its NMCD-derived interactions are open.
- MSKCC About Herbs, NIH ODS and DrugBank herb/food interactions were not evaluated. MSKCC has no bulk download that I know of, and DrugBank requires an account (not verified this session).
- PMID→year is approximate. PMIDs are assigned at indexing, so a few papers fall in the neighbouring year.

---

## Q3. PrimeKG (2021 cutoff): newer releases, newly approved drugs and indications that map to MONDO, and TxGNN's post-cutoff design

### Takeaway
DrugCentral FDA approvals give the most concrete set.

**From 2021-07-01 (roughly the PrimeKG cutoff) there are 199 first FDA approvals [local]:**
- **151 are absent from PrimeKG.** 109 of them have indications or off-label uses mapped to PrimeKG MONDO diseases (123 pairs), and 124 have human targets among PrimeKG genes (487 pairs).
- **48 are already PrimeKG drug nodes**, because DrugBank listed them as investigational. Examples: lecanemab, tirzepatide, aducanumab, sotorasib.
  - Their 44 newly approved indications are absent from PrimeKG's indication and off-label edges.
  - 20 of the 48 query drugs have train degree ≤10.
  - Answer diseases have median degree 63.

The 48-drug set is the most attractive PrimeKG time split, because the drug node already exists with embeddings. But the PrimeKG drug profiles leak: DrugBank 2021 descriptions say "in clinical trials for Alzheimer's disease" (lecanemab) or "Type 2 Diabetes" trial (tirzepatide). A crude name match flags 10 of the 44 pairs, which is a lower bound.

PrimeKG-Plus (bioRxiv, 2026-07) offers a published list of 55 post-cutoff FDA entities, 46 absent from PrimeKG. TxGNN tested 10 post-cutoff approvals (2 in its top 5%).

### Cited Findings
**Releases**
- These points are already covered in the earlier notes (Q2 there) and are only cited here:
  - the PrimeKG Dataverse files are unchanged, with a cutoff around June 2021;
  - the GitHub build scripts are updated to July 2023;
  - the README points to OptimusKG (2026);
  - PrimeKG-Plus (DOI 10.64898/2026.07.14.738415) rebuilt all 20 sources to December 2025 releases, and its "temporal FDA validation captured 55 new molecular entities after the June 2021 PrimeKG data cut-off ..., 46 absent from the original PrimeKG".
  — [Sciety: PrimeKG-Plus](https://sciety.org/articles/activity/10.64898/2026.07.14.738415); [PrimeKG GitHub](https://github.com/mims-harvard/PrimeKG)
- I could not find a GitHub repository for PrimeKG-Plus by search; the preprint says data and code are public. — [Sciety](https://sciety.org/articles/activity/10.64898/2026.07.14.738415)

**TxGNN post-cutoff design (from the earlier notes)**
- Of 10 FDA approvals after the KG cutoff, 2 ranked in the top 5% of TxGNN predictions. The identities and ranks of the other 8 were not retrieved. — [PMC11326339](https://pmc.ncbi.nlm.nih.gov/articles/PMC11326339/)

**DrugCentral → PrimeKG mapping [local, dc_map.py]**
- **Drugs:** DrugCentral DRUGBANK_ID → PrimeKG drug `node_id` (DrugBank; 7,957 drug nodes).
- **Diseases:** indication UMLS CUI or SNOMED → MONDO via `mondo.obo` xrefs `UMLS:` and `SCTID:` (MONDO release 2026-12-01, 53 MB from `http://purl.obolibrary.org/obo/mondo.obo`) → PrimeKG disease nodes. Grouped node_ids such as `a_b_c` were split, giving 22,205 MONDO IDs.
- **Genes:** DrugCentral symbol → PrimeKG gene `node_name`.
- **First FDA approvals ≥2021-07-01: 199.** 48 have a DrugBank ID already in PrimeKG and 151 are absent.
  - Absent drugs: 109 with ≥1 mapped indication or off-label use (123 pairs); 124 with ≥1 mapped target (487 pairs). Median train degree of answers: diseases 53, genes 181.
  - Absent drugs per year (with indication / with target): 2021-H2 16 (9/14), 2022 21 (14/17), 2023 42 (31/33), 2024 32 (27/26), 2025 39 (27/33). **[local, dc_years.py]**
- **Drugs already in PrimeKG, approved after the cutoff: 48.**
  - Their DrugCentral indications map to 50 pairs, 42–44 of which are absent from PrimeKG indication and off-label edges. The count depends on duplicate disease rows.
  - Query drug train degree: median 135, with 20 of 44 pairs having degree ≤10.
  - Answer disease train degree: median 63.
  - **None** of the pairs is linked by any other PrimeKG relation.
  - The disease is named in the drug's local `fp_names_rich` profile for ≥10 of 44 pairs (crude word match). **[local]**
- **Examples, as drug (first FDA approval, train degree) → disease (train degree):**
  - lecanemab (2023-01-06, 260) → Alzheimer disease (185); profile leak;
  - tirzepatide (2022-05-13, 455) → type 2 diabetes (277) and obesity (299); its profile mentions a "Type 2 Diabetes" trial, which the matcher missed;
  - belzutifan (2021-08-13, 1) → von Hippel–Lindau disease (38);
  - inclisiran (2021-12-22, 0) → arteriosclerosis (166);
  - adagrasib (2022-12-12, 1) → non-small cell lung carcinoma (163);
  - elacestrant (2023-01-27, 1) → breast cancer (874);
  - arimoclomol (2024-09-20, 1) → Niemann–Pick disease (134);
  - mirdametinib (2025-02-02, 1) → neurofibromatosis (116);
  - dordaviprone (2025-08-06, 4) → malignant glioma (93);
  - palovarotene (2023-08-16, 0) → fibrodysplasia ossificans progressiva (28).
  — **[local, dc_map_pk48.out]**
- **Profiles of named drugs** (local `primekg/fp_names_rich.json`):
  - Lecanemab: "Lecanemab is an experimental drug that is currently in clinical trials for the treament of Alzheimer's disease."
  - Tirzepatide: "under investigation in clinical trial NCT03311724 (A Study of Tirzepatide (LY3298176) in Participants With Type 2 Diabetes)".
  — **[local]**
- **Not in PrimeKG** (DrugBank ID absent): resmetirom (2024-03-14; MASH/NASH → `non-alcoholic steatohepatitis`; THRB) and zuranolone (2023-08-04; postpartum depression; GABA-A subunits). **[local]**
- **Existing drugs overall:** DrugCentral has 6,886 indication/off-label pairs among PrimeKG nodes; 5,851 are already present and 1,035 are absent (undated). **[local]**
- FDA CDER novel approvals: 2021: 50; 2022: 37; 2023: 55; 2024: 50; 2025: 46. — [FDA 2025 list](https://www.fda.gov/drugs/novel-drug-approvals-fda/novel-drug-approvals-2025) (via the earlier notes)

### Inferences
- **Design P1, "investigational in 2021 → approved later" (48 drugs, 44 pairs):**
  - This is the strongest *cheap* PrimeKG time split. The query node exists, has embeddings and checkpoints, and often has very low degree (20 pairs with degree ≤10). That is FL++'s regime, and the answer diseases are moderately connected.
  - It **requires stripping the DrugBank Description / Indication / trial text** from those drug profiles. Re-embed with name + category only, or name only, which is also the "next experiment" already listed in the case-study #1 memory.
  - Without stripping, a win would just restate leaked text.
- **Design P2, "drug absent from PrimeKG" (151 drugs; 123 disease pairs, 487 target pairs):**
  - Like Hetionet H1, but each profile has to be written from scratch, from a source that does not state the indication: name only, or name + target class. DrugCentral's `mrdef` (MeSH definitions) often names the use, so it would leak.
  - The same encoder-pretraining caveat applies; restrict the headline set to 2023+ approvals (85 drugs with indications).
- PrimeKG-Plus's list of 46 can be used to cross-check the DrugCentral-derived list once the preprint's supplement is obtained.

### Gaps
- PrimeKG-Plus's 55/46 drug list, and its download, were not retrieved (bioRxiv returned 403 earlier, and no GitHub repository was found).
- TxGNN's 10 post-cutoff drugs remain unidentified.
- The leak count (≥10 of 44) uses a crude word match. A manual check of all 44 profiles is needed.
- PrimeKG's exact DrugBank version and date were not re-verified (taken as June 2021 from PrimeKG-Plus).

---

## Q4. Source-by-source summary: licence, URL, date, size, mapping difficulty, expected mapped facts, leakage

### Takeaway
DrugCentral is the single best source. It is open (CC BY-SA), current (September 2026), dated by FDA approval, and maps by DrugBank ID onto both Hetionet and PrimeKG. For SuppKG, the only true time split is v2 − v1 (open, but noisy). supp.ai and SemMedDB are secondary.

### Cited Findings

**DrugCentral** (Hetionet, PrimeKG) — [download](https://drugcentral.org/download), [licence](https://drugcentral.org/privacy), live DB `unmtid-dbs.net:5433`
- **Date and size:** DB built 2026-09-02, dump 2026-09-25; FDA approvals to 2026-03-26. The DTI TSV is 0.96 MB; the dump is large.
- **Licence:** CC BY-SA 4.0.
- **Mapping:** easy. DrugBank ID for drugs; UMLS/SNOMED → DOID or MONDO xrefs for diseases; gene symbol for targets.
- **Expected mapped new facts:**
  - Hetionet: 437 new compounds, 162 CtD pairs, 2,515 CbG pairs.
  - PrimeKG: 48 in-graph drugs with 44 new indications; 151 new drugs with 123 indication and 487 target pairs.
  - **[local]**
- **Leakage:** DrugCentral fed Hetionet CbG, so only use post-cutoff drugs. PrimeKG drug profiles leak trial indications.

**SuppKG v2** (SuppKG) — [GitHub](https://github.com/zhang-informatics/SemRep_DS/tree/main/SuppKG)
- **Date and size:** committed 2024-03-02, abstracts after 2021. 57 MB compressed, 625,926 canonical triples.
- **Licence:** none stated in what I read.
- **Mapping:** trivial; same CUI and DC IDs.
- **Expected mapped new facts:** 13,494 new pairs; 500 supplement→disease and 272 supplement–drug pairs after cleaning **[local]**.
- **Leakage:** low (v1-only text), but the labels are noisy text mining.

**supp.ai** (SuppKG) — [supp.ai](https://supp.ai), [tarball](https://storage.googleapis.com/uw-supp-ai-data/20211020_01.tar.gz)
- **Date and size:** 2021-10-20; 40 MB; 59,096 interactions.
- **Licence:** CC BY-NC 4.0.
- **Mapping:** easy for CUI nodes; DC nodes need an iDISK map.
- **Expected mapped new facts:** 5,598 unlinked pairs, but only 118 from 2021+ papers **[local]**.
- **Leakage:** shares source abstracts with SuppKG; not post-snapshot.

**SemMedDB VER43_R** (SuppKG) — [download](https://lhncbc.nlm.nih.gov/ii/tools/SemRep_SemMedDB_SKR/SemMedDB_download.html)
- **Date and size:** PubMed to 2024-05-08 (final); 130 M predications; about 3.1 GB.
- **Licence:** UMLS licence plus UTS login.
- **Mapping:** medium (CUI matches; DC supplements need mapping).
- **Expected mapped new facts:** unknown (not accessible yet).
- **Leakage:** the same SemRep family as SuppKG, so circular.

**iDISK 2.0** (SuppKG) — [JMIR 2025](https://www.jmir.org/2025/1/e67677/XML)
- **Date and size:** 2025; 174k entities.
- **Licence:** not found; includes proprietary NMCD.
- **Mapping:** DC IDs, so it could map easily.
- **Expected mapped new facts:** unknown (no download).
- **Leakage:** iDISK is upstream of SuppKG's DC nodes.

**PrimeKG-Plus** (PrimeKG) — [Sciety](https://sciety.org/articles/activity/10.64898/2026.07.14.738415)
- **Date and size:** 2026-07; sources to 2025-12.
- **Licence:** not found.
- **Mapping:** same IDs as PrimeKG.
- **Expected mapped new facts:** 55 entities after the cutoff (46 new), as published.
- **Leakage:** a superset of PrimeKG; check the text fields.

**MONDO** (PrimeKG mapping) — [mondo.obo](http://purl.obolibrary.org/obo/mondo.obo)
- **Date and size:** release 2026-12-01; 53 MB.
- **Licence:** open (CC BY 4.0, from general knowledge; not verified this session).
- **Role:** the mapping tool itself.

**ChEMBL 36 temporal KG** (Hetionet or PrimeKG, alternative) — [arXiv 2603.01537](https://arxiv.org/abs/2603.01537)
- **Date:** train ≤2022, test 2023–2025.
- **Mapping:** ChEMBL→DrugBank via UniChem (not tested).
- **Leakage:** a precedent paper only, with no released data.

### Inferences
- Use DrugCentral for both Hetionet and PrimeKG, so the two time splits share one source and one approval-date definition. That makes the cross-dataset comparison clean.
- Cite Rephetio's DrugCentral external validation and Mayers 2019 as precedents for using DrugCentral approval dates as time-split labels.

### Gaps
- Licences of SuppKG v2, PrimeKG-Plus and MONDO were not confirmed this session.
- DrugBank 5.1.x/6.0 was not used. Its newer releases need a licensed account, and DrugCentral already supplies DrugBank IDs.

---

## Q5. Which dataset gives the strongest and cheapest time-split case study for FL++ (new or low-degree query → well-connected answer)?

### Takeaway
**PrimeKG design P1 is the cheapest strong option, provided the drug profiles are stripped of DrugBank description and indication text:** 48 drugs that were investigational in 2021 and FDA-approved later, 44 newly approved indications.
- The query nodes already exist with checkpoints, are often near-zero-degree, and the answers are seen diseases. This is exactly the slice where FL++ beat Pop (0.271 vs 0.074).

**Hetionet design H1 is the cleanest and largest:** 437 post-2016 compounds, 162 indication and 2,515 target pairs.
- Compound profiles are name-only, so the KG text cannot leak.
- It needs new-node embeddings (name → BERT/Flan-T5 CLS, which are reproducible).
- The answer diseases are hubs, so the popularity baseline will be hard to beat.

**SuppKG is the weakest:** noisy SemRep labels, hub supplements, and FL++ ≈ Pop.

### Cited Findings
- FL++'s verified strength is the c2 slice where the answer is seen: PrimeKG 0.271 vs Pop 0.074, and SuppKG 0.124 vs 0.092. — project memory (case-study-1-primekg-results.md, case-study-2-suppkg-results.md)
- PrimeKG P1: 20 of 44 pairs have query degree ≤10, and the answer median degree is 63. **[local]**
- Hetionet H1: answer median degree 402; hematologic cancer and lung cancer alone cover 42 of 162 indication pairs. **[local]**
- SuppKG clean subsets: only 9 (TREATS/PREVENTS) and 4 (INTERACTS_WITH) pairs with a low-degree query and a hub answer. **[local]**

### Inferences
**Recommended order:**
1. **PrimeKG P1 (days of work).**
   - Re-embed the 48 drug profiles without the Description / Indication / trial fields. Also run a second arm with leaked profiles, to quantify the leak.
   - Rank all diseases with FL++, KLaR, Pop and text-only.
   - Report MRR, Hits@10 and the TxGNN-style "k of N in the top 5%", with paired per-query wins.
   - Stratify by query degree (≤10 vs >10).
2. **Hetionet H1 as the "clean, larger" replication.**
   - Add the new compound nodes with name-only profiles.
   - Score CtD against the 162 pairs and CbG against the 2,515 pairs.
   - Headline set: approvals 2023–2025, i.e. after the encoder's pretraining data.
   - Baselines: Pop and INN-stem-majority.
   - Hetionet's CbG task has many more pairs, so it gives statistical power; CtD gives interpretable examples (e.g. new "-gliflozin" or "-tinib" drugs).
3. **PrimeKG P2** (151 absent drugs) if P1 works, as the "true new entity" version.
4. **SuppKG v2 − v1:** an optional appendix, giving aggregate paired stats only, with supp.ai as an independent cross-check for INTERACTS_WITH.

**Known risks to state up front:**
- Answer popularity: report Pop for every result.
- Encoder pretraining leakage: use the year cutoff.
- DrugCentral was upstream of Hetionet CbG: restrict to new compounds.
- PrimeKG drug profile leakage: strip the fields.

### Gaps
- None of these designs has been run. Expected FL++ performance is unknown, and Pop may still win on the Hetionet hub diseases.
- The exact pretraining cutoffs of the encoders used (PubMedBERT, BERT-base, Flan-T5) were not verified this session.
