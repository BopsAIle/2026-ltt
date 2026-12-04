# Sources for a prospective "new entity arrives with only text" case study for FL++

Scope and method. Compiled 2026-12-02. The aim is to find NEW NODES, absent from the training KG, whose links to KNOWN nodes became public later. That is FL++'s one proven niche: PrimeKG c2 with the new node as the query, MRR 0.271 vs popularity 0.074.

This builds on, and does not repeat, `Case study mới cho FuseLinker/temporal_sources_het_supp_prime.md` and `kegg50k_temporal_validation.md`. Those notes covered new EDGES between existing nodes. Their new-drug counts are re-used here and marked **[prior]**.

**Local work**
- Scripts are in `data_new_entities/scripts/` and run with `python3 -I`. Outputs are in `data_new_entities/out/`. Downloads are in `dl_fda/`, `dl_gencc/`, `dl_hpo/` and `dl_chembl/`.
- Numbers I measured are marked **[local, script]**. Estimates are labelled **(estimate)**.
- Re-used read-only inputs from the earlier session's scratchpad, which cleanup can delete:
  - DrugCentral DB-56 table dumps;
  - MONDO 2026-12-01 `mondo.obo`;
  - SuppKG v2 edgelist;
  - supp.ai.

  Their paths are in `scripts/common.py`. Copy them into `data_new_entities/` if they need to be kept.
- No project files were modified.

**Plain-language glossary**
- **Query node / answer node.** The model is given the new node as the query and ranks all existing nodes as candidate answers.
- **Leak.** The new node's text states its answer.
- **INN/USAN stem.** The standard drug-name suffix, e.g. "-tinib", "-alkib" (ALK inhibitor) or "-glustat". Each stem has an official definition.
- **GenCC.** A public CC0 database of expert-curated gene–disease links.
- **HPO.** The Human Phenotype Ontology, which encodes clinical signs such as "seizure" or "short nose".
- **MONDO.** The disease ID system PrimeKG uses.

---

## Q1. Scenario 1 — newly approved drugs (2021-07 → 2026-11) as new query nodes: how many, do the answers map, and can a non-leaky text profile be built?

### Takeaway
There are plenty of genuinely new drugs, and their answers map well. PrimeKG has 151 drugs absent from it (DrugCentral, first FDA approval ≥2021-07), and the FDA approved 57 novel drugs in 2026, 51 of them absent from all three KGs.

**But no realistic pre-approval text is both informative and non-leaky.**
- **ChEMBL stem definitions are target-specific for 114 of 172 new drugs.** Examples: "anaplastic lymphoma kinase (ALK) inhibitors" and "inhibitors of aldosterone synthase".
- **Antibody INN definitions name the target gene.**
- **The indication is public from phase-3 trials before approval.**
- **A trivial "stem-sibling copy" baseline beats popularity 5–9×** (target MRR 0.044–0.085 vs 0.005–0.011).

So a drug case study would mainly measure nomenclature recall. This is the same trap as nncopy/PPR in the previous case study.

### Cited Findings
**Sources and counts**
- **FDA CDER novel approvals in 2026: 57 to 2026-11-24.**
  - The first is copper histidinate (2026-01-12, Menkes disease).
  - Recent ones include bezuclastinib (GIST), venglustat (type 3 Gaucher), cemdisiran and gefurulimab (myasthenia gravis), neladalkib (ALK+ NSCLC), giredestrant (ESR1-mutated breast cancer) and asundexian (stroke prevention).
  - The page gives brand, active ingredient, date and "FDA-approved use". — [FDA Novel Drug Approvals for 2026](https://www.fda.gov/drugs/novel-drug-approvals-fda/novel-drug-approvals-2026)
  - Saved locally as `dl_fda/fda_novel_2026.tsv`, with indication text paraphrased.
- **KG membership of the 57 FDA-2026 drugs [local, n0_candidates.py + n0b_kegg_check.py]:**
  - Matching used DrugBank ID (via DrugCentral), normalised name, and the current KEGG D-number mapped to the Kegg50k node set.
  - In PrimeKG: 3 (pritelivir, tiratricol, bevacizumab). In Hetionet: 0. In Kegg50k: 5 (tiratricol, centanafadine, bevacizumab, gedatolisib, atacicept).
  - **Absent from all three KGs: 51.**
  - 52 of 57 already have a current KEGG D-number.
  - Only 6 have a DrugBank ID in DrugCentral DB-56. DrugCentral lags the 2026 approvals.
- **DrugCentral first FDA approvals ≥2021-07-01: 199 [local].**
  - 48 are in PrimeKG, 2 in Hetionet and 26 in Kegg50k (exact D-number match).
  - 141 are absent from all three.
  - PrimeKG-absent: 151, of which 124 have ≥1 PrimeKG target (487 pairs) and 109 have ≥1 PrimeKG indication (123 pairs). This matches the prior notes. **[local, n1b_drug_baselines.out]**
- **[prior] other KGs:**
  - **Hetionet:** 437 FDA approvals since 2017 are absent. 353 have targets among Hetionet genes (2,515 pairs) and 132 have indications among Hetionet's 137 diseases (162 pairs). Answer-disease median train degree is 402, so the answers are hubs.
  - **Kegg50k:** 1,026 new-name drugs after 2020 (1,695 target edges); 196 have efficacy edges (248).

**Text fields available before approval (ChEMBL 36 REST API, fetched 2026-12-02) [local, n1_chembl_fetch.py]**
- **Coverage.** Of the 151 PrimeKG-absent DrugCentral drugs, ChEMBL found 143, 132 have a USAN/INN stem, and 138 have a research code (e.g. "CGT-9486"). Of the 54 PrimeKG-absent FDA-2026 drugs: 47 found, 40 with a stem, 43 with a research code.
- **`indication_class` is empty for all of them.**
- **Modality mix (151 set):** small molecule 84, antibody 26, protein 16, oligonucleotide 9, enzyme 6, ADC 2.
- **USAN year (the date the name was assigned).** Most fall in 2018–2022, i.e. 1–5 years before approval. This is the realistic "arrival" time of the name.
- **ChEMBL release.** The current release is ChEMBL 36, which "includes an update of drug and clinical candidate drug information". — [EBI: ChEMBL 36 is live](https://www.ebi.ac.uk/about/news/updates-from-data-resources/chembl-36/)
- **What stems are.** ChEMBL stores USAN/WHO stems, "which emphasize a specific chemical structure type, a pharmacological property/mechanism of action or a combination of these". — [ChEMBL blog: USAN stem searching](https://chembl.github.io/usan-stem-searching-within-chembl)
- **Stem definitions as a target leak [local, n1d_stem_leak.py].**
  - Of 172 new drugs with a stem definition, **114 are more specific than a generic class**. Examples:
    - neladalkib: "anaplastic lymphoma kinase (ALK) inhibitors";
    - baxdrostat: "inhibitors of aldosterone synthase";
    - sonrotoclax: "bcl-2 inhibitors";
    - venglustat: "glucosyltransferase inhibitors";
    - linerixibat: "ileal bile acid transporter (IBAT) inhibitors";
    - orforglipron: "glucagon-like peptide receptor agonists";
    - ensitrelvir: "inhibitor of COVID 3CL protease";
    - zilganersen: "antisense oligonucleotides: neurologic indications".
  - Only 4 contain the answer gene *symbol* verbatim. Most leak through the protein name.
- **Antibody INN entries.** WHO INN lists describe each antibody by an "anti-" phrase naming the target, with gene symbol and protein, e.g. adebrelimab anti-PD-L1 (CD274). Statements on action and use come largely from the manufacturer. — [WHO Proposed INN list 123](https://www.who.int/docs/default-source/international-nonproprietary-names-(inn)/pl123.pdf); [WHO Proposed INN list 135 (2026-07)](https://cdn.who.int/media/docs/default-source/international-nonproprietary-names-%28inn%29/pl135.pdf)
  - From a search summary: the PDFs returned 403/timeouts to my fetcher, so I did not read them directly.
- **The indication is known before approval.** ChEMBL `drug_indication` already lists the phase-3 indications of not-yet-approved drugs:
  - bezuclastinib → GIST (phase 1) and systemic mastocytosis (phase 2);
  - venglustat → Gaucher type 3 (phase 3);
  - cemdisiran → myasthenia gravis (phase 3).

  So "predict the indication of a drug at approval" is not a realistic forecasting task. A realistic task would be *additional* (repurposing) indications. **[local, chembl_candidates.json]**

**Trivial baselines on PrimeKG (filtered, all PrimeKG genes or diseases as candidates) [local, n1b_drug_baselines.py]**

| set | task | queries / pairs | Pop MRR | StemCopy MRR (H@10) | answer in stem-siblings' train edges |
|---|---|---|---|---|---|
| DrugCentral ≥2021-07, absent from PrimeKG | targets | 124 / 487 | 0.005 | **0.044** (0.086) | 235 / 487 |
| same | indications | 109 / 123 | 0.014 | **0.060** (0.098) | 27 / 123 |
| FDA 2026, absent from PrimeKG (ChEMBL ground truth) | targets | 18 / 52 | 0.011 | **0.085** (0.192) | 14 / 52 |
| same | indications (phase ≥3, MONDO) | 19 / 24 | 0.009 | 0.019 (0.042) | 2 / 24 |

- StemCopy ranks candidates by how many PrimeKG drugs sharing the ChEMBL stem link to each one. It uses crude suffix matching: compound stems such as "deu-; -tinib" are not split. Treat it as a **lower bound** of the nomenclature shortcut.
- **Ground-truth sources for 2026 drugs:**
  - ChEMBL 36 mechanisms resolve to PrimeKG genes for only 18 of 54. ChEMBL lags the 2026 approvals.
  - KEGG DRUG TARGET has 52 of 57 D-numbers, but the KEGG API is "made available only for academic use by academic users", limited to 3 calls per second. — [KEGG REST](https://www.kegg.jp/kegg/rest/)
  - FDA label section 12.1 (Mechanism of action) is the authoritative alternative.

### Inferences
- **Size (estimate) of a PrimeKG drug case study:**
  - ~150–200 new drugs, ~550 target pairs and ~150 indication pairs.
  - About 45 of the 2026 drugs should gain targets once KEGG or labels are used as ground truth (estimate).
  - Hetionet adds 437 drugs (2,515 target pairs) [prior]; Kegg50k adds 1,026 [prior].
- **Non-leaky profile options, ranked by how leak-free they are:**
  - **P0:** INN name + research code(s) + modality (small molecule / antibody / oligonucleotide / protein). No leak, but almost all of its signal is the name string.
  - **P1:** P0 + structure-derived chemical class (ClassyFire or ChEBI from SMILES, or the PubChem IUPAC name). This is not tested here.
  - **P2:** P1 + stem definition. This leaks the target class or the protein itself for 114/172 drugs (66%).
  - **Never use:** antibody "anti-X" INN descriptions, trial titles, DrugBank description/indication/mechanism, MeSH pharmacological action, ATC code. The ATC code leaks the therapeutic area.
- **The comparison that matters is FL++ vs StemCopy and vs name-only nearest-neighbour copy**, not vs popularity. On the 2026 target set, StemCopy already gets H@10 = 0.19. The case-study #3 lesson (PPR/nncopy ≈ FL++) is likely to repeat here.
- **Practical value is weak:**
  - A pharmacologist evaluating a new INN already knows its target from the sponsor.
  - The only real use is a *prior* over secondary targets or off-targets, or over repurposing indications. Neither has clean ground truth.
- **Recommendation:** keep the drug scenario as a secondary or negative-control study (P0 profile, StemCopy baseline), not as the headline.

### Gaps
- I did not test structure-derived class text (ClassyFire/PubChem). It needs SMILES for the 2026 drugs, which ChEMBL has for 28 small molecules.
- 2026 targets were not resolved via KEGG DRUG or FDA labels, so the 18/52 figure is ChEMBL-limited.
- The StemCopy implementation is crude. A proper stem parser (WHO "stem book") would probably raise its scores.
- PrimeKG-Plus's list of 46 post-cutoff drugs is still not retrieved (see the prior notes).

---

## Q2. Scenario 2 — new dietary supplements / ingredients absent from SuppKG v1

### Takeaway
**Weak; not recommended as a headline.**
- SuppKG v2 (2024) adds 664 nodes, absent from v1 and from the local graph, that have local-predicate edges to local train nodes (4,287 answer pairs). But 659 of them are generic UMLS CUIs such as diets, assays, animal models, and an empty-string ID with 1,505 edges. **Only 5 are new iDISK supplement (DC) nodes, with 6 pairs.**
- Open, current ground truth for "new supplement → effect or interaction" does not exist in downloadable form:
  - iDISK 2.0 (2025) is built on NMCD and MSK About Herbs, and I found no download.
  - supp.ai is frozen at 2021 and keys supplements by UMLS CUI, while SuppKG uses iDISK DC IDs.

### Cited Findings
- **SuppKG v2 vs v1 / local suppkg_v1 [local, n2_suppkg_v2_newnodes.py]:**
  - New nodes with ≥1 edge to a local train node: 664 (UMLS CUI 659, DC 5). Answer pairs: 4,287.
  - 234 nodes have ≥2 distinct answers; 58 nodes have ≥1 answer backed by ≥2 sentences (523 pairs).
  - Answer median train degree is 138, so answers are hubs.
  - Relation mix: COEXISTS_WITH 821, INTERACTS_WITH 682, AFFECTS 541, STIMULATES 535, INHIBITS 401, TREATS 331.
  - The top new nodes include "" (1,505 edges), C1533581, C1550678 and C1446495, which carry generic sentences (probiotic gels, plant extracts).
- **supp.ai (2021-10 snapshot) [local]:**
  - 4,910 agents, of which 2,044 are supplement-typed.
  - 3,243 agents are not local node IDs, but this is mostly an ID-space artefact: supp.ai uses CUIs while SuppKG supplements use DC IDs. A CUI→DC map from iDISK is needed before counting "new" supplements.
  - Fields include `definition`, `synonyms` and `tradenames` per agent. These are usable profile text, but definitions often state uses.
- **iDISK 2.0** (Hou et al., JMIR 2025) has 174,317 entities, including 8,091 supplement ingredients, 163,806 products, 786 diseases and 625 drugs. Its sources are NMCD, MSK About Herbs, DSLD and the Canadian LNHPD. The search did not show whether 2.0 can be downloaded, and the JMIR page did not render for my fetcher. — [JMIR 2025 e67677](https://www.jmir.org/2025/1/e67677); [PMC11966073](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11966073/)
- **NIH ODS DSLD** has a public label API (v9.2.0; the spec page carries a CC0 tag) and a whole-database download option. It gives product and ingredient names but no effect or interaction ground truth. — [DSLD Label API](https://dsldapi.od.nih.gov/); [ODS DSLD](https://ods.od.nih.gov/Research/Dietary_Supplement_Label_Database.aspx)

### Inferences
- **Building a clean set** would require mining 2022–2026 PubMed with SemRep for new iDISK ingredients, i.e. re-running the SuppKG pipeline. SemRep and UMLS need the free UMLS licence the user is applying for.
  - I estimate this yields a few dozen supplement nodes with ≥2-sentence support (estimate; based on only 5 new DC nodes in v2 over 2021→2024).
  - The SemRep triples would also be noisy (see case study #2).
- **Text profile for a supplement:**
  - Usable without leaking: iDISK/DSLD names, synonyms, source plant (Latin binomial), plant part, and product form.
  - Leaky: NMCD/MSK "uses", "mechanism" and "interactions" sections. They state the answers, and both are proprietary.
- **Practical value** (pharmacist screening a new botanical for interactions) is high in principle, but the data does not support a clean evaluation today.

### Gaps
- No CUI↔DC crosswalk was built, so supp.ai "new supplement" counts are not measured.
- The licence and availability of iDISK 2.0 are unverified.
- I found no open MSK About Herbs licence. Treat it as copyrighted (not verified).

---

## Q3. Scenario 3 — newly delineated Mendelian diseases (MONDO terms absent from PrimeKG) → predict the causal gene

### Takeaway
**This is the best fit for FL++'s niche.**
- **Size.** 1,037 current MONDO diseases are absent from PrimeKG and have GenCC Definitive/Strong/Moderate genes that are PrimeKG gene nodes (1,304 pairs).
- **Clean, dated subset.** After removing diseases whose name, synonym or definition states the gene, keeping those with ≥3 HPO phenotypes, and requiring a first HPO annotation ≥2021-07-01: **519 diseases / 519 pairs**. Of these, 267 date from ≥2023-01-01.
- **The profile is rich, clinical and non-leaky**: disease name plus a list of HPO phenotypes.
- **The task is hard for trivial baselines.** Pop MRR is 0.001. A phenotype-similarity copy baseline (PhenoCopy) reaches MRR 0.016 (H@100 0.12). Only 54 of 601 clean pairs are already linked to a PrimeKG ancestor disease.
- All data is CC0 (GenCC) or openly licensed (MONDO, HPO).

### Cited Findings
**Sources**
- **GenCC** data "are available free of restriction under a CC0 1.0 Universal Public Domain Dedication". The download excludes OMIM content. — [GenCC Terms](https://thegencc.org/terms.html); [GenCC download](https://search.thegencc.org/download)
  - **[local]** `submissions-export-tsv` downloaded 2026-12-02: 31,856 rows, all keyed by MONDO.
    - Classifications: Strong 11,314, Supportive 6,538, Definitive 5,814, Limited 4,414, Moderate 3,152.
    - Latest submission 2026-11-20; run date 2026-11-29.
    - Gene–disease pairs: 8,567 Definitive/Strong/Moderate and 2,163 Limited-only. 765 pairs were first Limited and later upgraded (a ready-made "future confirmation" signal).
- **HPO annotations** (`phenotype.hpoa`, version 2026-09-02): "8478 OMIM; 47 DECIPHER; 4357 ORPHANET" diseases. Each annotation has a biocuration date, e.g. `HPO:probinson[2021-06-21]`, which I use as a novelty date. — [HPO phenotype.hpoa](https://purl.obolibrary.org/obo/hp/hpoa/phenotype.hpoa) **[local download]**
- **MONDO** release 2026-12-01: 31,828 live terms. PrimeKG covers 22,205 MONDO IDs, so **11,426 live terms are absent from PrimeKG**. **[local, n3_new_diseases.py]**

**Counts [local, n3_new_diseases.py, n3b_hpo_dates.py]**
- GenCC (Def/Strong/Mod) diseases absent from PrimeKG: 1,048. Of these, 1,037 have ≥1 answer gene that is a PrimeKG gene, matched by symbol; 11 fail, probably renamed genes. Total 1,304 pairs.
- **Leak filters:**
  - name or synonym contains the answer gene symbol: 320 diseases (e.g. "X-related disorder");
  - definition contains it: 322;
  - either: 367.
- Only 405 of the 1,037 have a MONDO definition. Most new terms are OMIM imports with no definition.
- ≥3 HPO phenotypes: 703.
- **CLEAN (no name/definition leak and ≥3 HPO): 594 diseases / 601 pairs.**
  - By first HPO annotation date: ≥2021-07-01 → **519 / 519**; ≥2023-01-01 → **267 / 267**.
  - By year: 2021 115, 2022 175, 2023 86, 2024 134, 2025 39, 2026 8, ≤2020 37.
- **OMIM-number cross-check:** 410 of 591 clean diseases have an OMIM number ≥619600. DEE 96 = OMIM 619340 was curated 2021-06-21, so ≥619600 means roughly 2021-H2 onward.
- **MONDO ID ranges:** 0859xxx 393, 0030xxx 154, 0100xxx 10, other 37. 0859xxx is the recent block.
- **Shortcut check:** for 54 of 601 clean pairs, the answer gene is already linked (train `disease_protein`) to a PrimeKG ancestor of the new disease. Median ancestor gene-set size is 1.
- **Answer genes (clean set):** median train degree is 127, so they are known, well-connected nodes. But 213 of 519 have **no** PrimeKG train `disease_protein` edge: they are "new disease genes".
- **Example clean profiles (name | HPO | answer)** [local, n3d_profile_examples.py]:
  - MONDO:0859531 "neurodevelopmental disorder with language delay and behavioral abnormalities, with or without seizures" | epicanthus; bilateral tonic-clonic seizure; moderate intellectual disability; globus pallidus calcification; … | AGO1 (HPO 2023-06).
  - MONDO:0958013 "immunodeficiency, common variable, 15" | decreased IgM; Giardia infestations; recurrent sinusitis; … | SEC61A1 (2024-05).
  - MONDO:0970999 "spermatogenic failure 92" | coiled / absent / short sperm flagella; male infertility | LRRC23 (2024-12).
  - MONDO:0859574 "ichthyosis, annular epidermolytic, 2" | blistering; scaling; palmoplantar keratoderma | KRT1 (2023-04).

**Trivial baselines (filtered, all 27,671 PrimeKG genes as candidates) [local, n3c_baselines.py]**

| subset | pairs | Pop MRR / H@10 | PhenoCopy MRR / H@10 / H@100 | median rank (PhenoCopy) |
|---|---|---|---|---|
| CLEAN, HPO ≥2021-07 | 519 | 0.001 / 0.000 | 0.016 / 0.033 / 0.116 | 6,788 |
| CLEAN, HPO ≥2023 | 267 | 0.000 / 0.000 | 0.018 / 0.037 / 0.131 | 6,432 |

- PhenoCopy scores each gene by its best Jaccard overlap between the new disease's HPO set and the HPO sets of PrimeKG train diseases linked to that gene. It uses exact HPO IDs with no ontology propagation, so it is a weak version of a phenotype-matching tool.
- **Real-world tools.** Phenotype-driven gene prioritisers such as Exomiser, LIRICAL, AMELIE and Phen2Gene exist. In a 2022 benchmark, methods that combine HPO terms with VCF variant data outperformed phenotype-only ones. — [PubMed 35134823](https://pubmed.ncbi.nlm.nih.gov/35134823/)
  - Exomiser ranks the causal variant first in 74% of cases when given HPO + exome. Without HPO profiles, performance "dropped sharply". — [PMC7230372](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7230372/)
- **[prior] Kegg50k analogue:** 490 post-2020 KEGG diseases (H-numbers) have 785 gene edges to Kegg50k genes. I did not measure leakage for them.

### Inferences
- **Fit to FL++'s niche.** The new disease is the query; answers are known gene nodes with median degree 127. The profile (name + phenotypes) is what a clinician has *before* the gene is found, so the scenario is realistic and non-leaky by construction once name/definition gene mentions are removed.
- **Answer text.** Gene profiles in PrimeKG (NCBI symbol, aliases, gene family, protein family) do not contain disease text. Gene graph-text built from train edges cannot contain the new disease.
- **Profile recipe.** "Disease: <MONDO name>. Synonyms: <synonyms without gene symbols>. Clinical features: <HPO term names, sorted by frequency>. Inheritance: <GenCC MOI>."
  - Drop MONDO definitions that mention the gene, or drop definitions entirely; only 405 of 1,037 diseases have one anyway.
  - Optionally mask numbered-series suffixes ("…, 15") to stop sibling copying.
  - Inheritance mode comes from GenCC; it is answer-adjacent but not the answer.
  - HPO term names come from `hp.obo` (only some are PrimeKG phenotype nodes).
- **Baselines to report:**
  - Pop and PhenoCopy (done);
  - a phenotype-only prioritiser such as Phen2Gene. Its knowledge base is built from current HPO gene annotations, which already contain the answer (leak). It would have to be rebuilt from a ≤2021 HPO release;
  - text-only (encoder cosine to gene profiles);
  - KLaR+NN;
  - **sibling-copy**: genes of PrimeKG diseases sharing the name stem, e.g. "spermatogenic failure N". This is likely the strongest trivial baseline and must be measured before claiming a win.
- **Expected difficulty.** Very hard: PhenoCopy median rank is about 6,800 of 27,671.
  - FL++'s c2 0.271 was on mixed relations. Here an MRR of 0.02–0.05 could already beat the baselines (estimate).
  - Report H@100 and H@500 as well, since a clinician reviews candidate lists of about 100 genes.
- **Answer-side subsets.** Split by whether the answer gene already has a disease edge in PrimeKG (306 pairs) or not (213 pairs). FL++ should be better on the first group.
- **Truly prospective option:**
  - Freeze FL++ rankings on 2026-12-02 for (a) the 2,163 Limited-only GenCC pairs whose disease is absent from PrimeKG, or (b) diseases first HPO-annotated after today.
  - Score in mid-2027 against GenCC upgrades. Historically 765 pairs went Limited → Definitive/Strong/Moderate.
  - I did not split (a) by PrimeKG absence; it is an upper bound.
- **Practical value.** Rare-disease labs (GeneMatcher/Matchmaker style) and clinical geneticists rank candidate genes for an undiagnosed or newly delineated phenotype cluster. A KG-based phenotype→gene prior is complementary to variant-based tools such as Exomiser, which need sequencing data.

### Gaps
- PhenoCopy does not propagate HPO hierarchy. A propagated version, or Phen2Gene rebuilt on a 2021 KB, would be stronger.
- Sibling-copy (numbered disease series) was not measured.
- I did not check HPO's licence terms; it is generally described as open with attribution (not verified here).
- The KEGG H-number leak rate (gene symbol in name or description) is unmeasured.
- I did not verify whether some "absent" MONDO terms were excluded by PrimeKG's grouping rather than being genuinely new. The HPO date filter (≥2021-07) mitigates this.

---

## Q4. Field-by-field leakage guide for building new-entity text profiles

### Takeaway
A field is safe only if it describes the entity itself (name, form, phenotype, chemistry) and not its relations (target, use, mechanism, gene). For drugs, almost every informative pre-approval field is relational. For new diseases, the phenotype list is informative and non-relational.

### Cited Findings
| entity | field | source / licence | leak for task | evidence |
|---|---|---|---|---|
| drug | INN/USAN name, research codes | ChEMBL (open) | none directly; the stem is implicit in the name | 138/151 have codes [local] |
| drug | modality (molecule_type) | ChEMBL | none | [local] |
| drug | USAN/INN stem definition | ChEMBL | **targets** (114/172 specific); some indication classes ("neurologic indications", "antivirals") | [local, n1d] |
| drug | antibody INN "anti-X" description | WHO INN lists | **target gene named** | [WHO PL123](https://www.who.int/docs/default-source/international-nonproprietary-names-(inn)/pl123.pdf) |
| drug | ChEMBL drug_indication / trial titles | ChEMBL, ClinicalTrials.gov | **indication** (phase-3 indication = approval indication) | [local] |
| drug | DrugBank description / indication / mechanism / category | DrugBank (licence-restricted) | **both** | case study #1 (Sebelipase, lecanemab) [prior] |
| disease | MONDO name / synonyms | MONDO | **gene** for 320/1,037 ("X-related") | [local, n3] |
| disease | MONDO definition | MONDO | **gene** for 322/1,037 | [local, n3] |
| disease | HPO phenotype list | HPO annotations | none for gene (legitimate clinical signal) | [local, n3] |
| disease | GenCC mode of inheritance | GenCC CC0 | weak (gene-adjacent) | [GenCC](https://thegencc.org/terms.html) |
| supplement | name, Latin binomial, plant part | iDISK / DSLD | none | [DSLD API](https://dsldapi.od.nih.gov/) |
| supplement | NMCD/MSK uses, mechanism, interactions | proprietary | **answers** | [JMIR iDISK2.0](https://www.jmir.org/2025/1/e67677) |

### Inferences
- **Mechanical check.** Run a "mention test" for every profile: does any answer name, symbol or synonym appear in the query text? Do this as in `kegg50k_temporal_validation.md` Q5, and report results with and without the flagged pairs.
- **Encoder caveat.** PubMedBERT was pretrained on PubMed abstracts up to about 2020. It cannot have memorised 2023+ disease–gene facts. It may know older drug names or code names from preclinical papers; that is a residual leak for drugs only.

### Gaps
- The exact cutoff of the encoder's pretraining corpus was not re-verified.

---

## Q5. Recommendation and evaluation-set sizes

### Takeaway
- **Headline:** Scenario 3 on PrimeKG, new MONDO disease → GenCC gene. 519 dated, leak-filtered pairs (267 from 2023 on), plus an optional frozen prospective set scored in 2027.
- **Secondary:** Scenario 1, new drugs → targets, with name-only profiles. 124 + 18 queries (487 + 52 pairs), reported against StemCopy as a nomenclature control.
- **Drop:** Scenario 2, supplements, for lack of open, current ground truth.

### Cited Findings
| scenario | KG | new entities (query) | answer pairs | clean / dated subset | best trivial baseline (MRR) |
|---|---|---|---|---|---|
| 3 disease→gene | PrimeKG | 1,037 | 1,304 | 519 (≥2021-07), 267 (≥2023) | PhenoCopy 0.016–0.018 [local] |
| 3 disease→gene | Kegg50k | 490 [prior] | 785 [prior] | not measured | – |
| 1 drug→target | PrimeKG | 124 (DC) + 18 (FDA-2026) | 487 + 52 | P0 profile | StemCopy 0.044 / 0.085 [local] |
| 1 drug→indication | PrimeKG | 109 + 19 | 123 + 24 | P0 profile | StemCopy 0.060 / 0.019 [local] |
| 1 drug→target | Hetionet | 353 [prior] | 2,515 [prior] | – | not measured |
| 2 supplement→* | SuppKG v1 | 664 (5 supplements) | 4,287 (6) | 58 nodes with ≥2 sentences | not measured |

### Inferences
- **Inference mechanics for new nodes (no retraining)** are described in `kegg50k_temporal_validation.md` Q4 [prior]:
  - append rows for name-text and graph-text, with graph-text = "<type>. No known connections.";
  - `struct_emb` = 0 and `has_deg` = 0;
  - no new edges in the message-passing graph;
  - load the checkpoint with the expanded tables.

  The new-disease profile must use the same encoder and template as the PrimeKG `fp_name_rich` disease profiles ("Disease: … Definition: … Symptoms: …"), with the HPO list placed in the "Symptoms"/clinical slot.
- **Success criteria to fix in advance:**
  - FL++ beats PhenoCopy, sibling-copy and text-only on MRR and H@100, with paired bootstrap confidence intervals, on the 519 set and on the ≥2023 set;
  - the win also holds on the subset where the answer gene has no prior disease edge.

  If PhenoCopy or sibling-copy ties FL++, report it honestly, as with A3 in case study #3.

### Gaps
- FL++ itself was not run on any of these sets. All model numbers are still to be produced.
- The per-relation c2 behaviour of FL++ specifically on `disease_protein` is unknown. Check the case-study-1 ranks for that relation before investing.
