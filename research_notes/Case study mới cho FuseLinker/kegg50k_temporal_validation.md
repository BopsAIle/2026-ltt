# Kegg50k temporal / prospective rediscovery case study: feasibility and protocol

Date of analysis: 2026-12-02. All counts below were computed by scripts in
`/tmp/claude-1007/-home-anhlq-Documents-2026-ltt/27c5d958-2ab9-4a55-96f0-9de1c2740f49/scratchpad/cs3_kegg/scripts/`
(a1–a14, shared loader `kg.py`). Downloads are in `.../cs3_kegg/downloads/`, and derived edge lists are JSON files in `.../cs3_kegg/`. The scratchpad can be wiped, so copy the JSON files somewhere durable before you run inference.
Data sources: the Kegg50k split in `FuseLinker2026/fuselinker/kegg50k/{train,valid,test}.txt`; current KEGG REST `/link`, `/list` and `/get`, downloaded 2026-12-02 (KEGG release info: drug 12,901 entries and disease 3,135, both dated 2026/12/01); archived KEGG MEDICUS snapshots 2017-12-15 and 2020-08-04 from DBCLS; the project's current KEGG flat files `fuselinker_plus/raw/kegg/flat/{disease,network}.txt` (2026-11-15).

Biology in one paragraph: KEGG is a hand-curated database. A **drug target** is the gene or protein a drug binds. **Drug efficacy → disease** means the drug is used to treat that disease. A **disease gene** is a gene whose mutation causes the disease or is strongly linked to it. A **pathway** is a map of genes that work together. A **network** (N number) is a short chain of genes inside a pathway, usually a version altered by a disease. KEGG curators keep adding links as papers and drug labels appear. A link that is in KEGG today but was missing when Kegg50k was built is therefore a "later-curated fact". That is the target of this case study.

## Q1. Where Kegg50k comes from and when it was built

### Takeaway
Kegg50k (16,201 nodes / 9 relations / 63,080 triples, split 57,080 / 3,000 / 3,000) is the benchmark from Mohamed, Nováček & Nounu, "Drug target discovery using knowledge graph embeddings" (ACM SAC 2019). No construction script or KEGG version is published. Its node IDs bound the build date between **2017-12-15 and 2020-08-04**, most likely 2018. It is not a random 50k subsample: for the drug-disease and disease-gene relations it holds ~99–100% of the KEGG links that existed at the time among its nodes.

### Cited Findings
- KEGG50k was introduced in the SAC '19 paper by Mohamed, Nováček and Nounu (34th ACM/SIGAPP Symposium on Applied Computing, Limassol, 8–12 April 2019). That paper customises ComplEx (ComplEx-SE) and evaluates general and drug-target links. — [University of Galway record](https://research.universityofgalway.ie/en/publications/drug-target-discovery-using-knowledge-graph-embeddings/); [ResearchGate entry](https://www.researchgate.net/publication/332818339_Drug_target_discovery_using_knowledge_graph_embeddings) (search snippet only: the full text could not be fetched, 403 / timeout)
- Statistics given by later users: 63,080 triples (57,080 / 3,000 / 3,000), 16,201 nodes, 9 relations, "sourced from the KEGG database". No version or date is given. — [MuCoS, arXiv 2502.17784](https://arxiv.org/html/2502.17784v1)
- The same group's Bioinformatics TriModel paper built a separate "KEGG_MED" set by "extracting all the drug target interactions from the KEGG medicus database": 4,284 drugs, 945 targets, 12,112 DTIs. Kegg50k has 12,004 DRUG_TARGET_GENE triples, so its drug–target relation is essentially "all KEGG DTIs of that era". — [TriModel preprint PDF (Insight Centre)](https://www.insight-centre.org/wp-content/uploads/2020/05/main_dti.pdf)
- Local verification of the relation names (exactly 9, each with one type pair): PATHWAY_GENE 28,113; DRUG_TARGET_GENE 12,004; DRUG_TARGET_PATHWAY 7,915; DISEASE_GENE 5,586; NETWORK_GENE 4,534; DRUG_EFFICACY_DISEASE 2,160; DISEASE_PATHWAY 1,803; NETWORK_PATHWAY 524; DISEASE_NETWORK 441. Node types: gene 8,881, drug 4,670, disease 1,873, network 448, pathway 329. — local files (script a1)
- Dating by IDs. The largest Kegg50k drug is D11095 and the largest disease H02194 (plus an odd H06132). The 2017-12-15 KEGG MEDICUS archive has 10,484 drugs (max D11037) and lacks 44 Kegg50k drugs (D11038–D11095) and 205 Kegg50k diseases. The 2020-08-04 archive (11,300 drugs, max D11863; 2,427 diseases) contains every Kegg50k drug and all but 3 diseases. Kegg50k also contains N-number networks, which the 2017 MEDICUS release does not include. — [DBCLS KEGG MEDICUS archive index](https://dbarchive.biosciencedbc.jp/data/kegg-medicus/) (snapshots 20140331, 20171215, 20200804, 20210817, 20220817, 20231023, LATEST); [update history](https://dbarchive.biosciencedbc.jp/en/kegg-medicus/update.html); script a2
- Per-relation construction, reverse-engineered by matching Kegg50k against current KEGG (recall = share of Kegg50k edges still in KEGG today; script a3):
  - DRUG_TARGET_GENE = drug TARGET gene list (`/link/hsa/drug`), recall 0.872.
  - DRUG_EFFICACY_DISEASE = drug–disease links (`/link/disease/drug`), recall 0.956.
  - DISEASE_GENE = `/link/hsa/disease`, recall 0.913.
  - PATHWAY_GENE = `/link/pathway/hsa`, recall 0.975.
  - NETWORK_GENE / NETWORK_PATHWAY = `/link/hsa/network` / `/link/pathway/network`, recall 0.818 / 0.832.
  - DISEASE_NETWORK = the DISEASE field of the network entry, recall 0.946.
  - DRUG_TARGET_PATHWAY = the `PATHWAY` sub-field under TARGET in the drug flat file (e.g. `hsa04080(134+135+136+140)`), recall 0.989 (all 4,670 drug flat files fetched). It is *not* `/link/pathway/drug` (which uses map IDs and gives recall 0.001).
  - DISEASE_PATHWAY = the old disease PATHWAY field. The current DIS_PATHWAY+PATHWAY fields give recall only 0.708, because KEGG restructured this field, and `/link/pathway/disease` has only 77 links.
- "Completeness" check against the archives (script a4). Take edges present in **both** the 2017-12 and 2020-08 snapshots whose two nodes are in Kegg50k. The share of them that Kegg50k contains is: DISEASE_GENE 99.7% (4,802 edges); DRUG_EFFICACY_DISEASE 98.9% (1,172); DRUG_TARGET_GENE only 88.3% (8,847), explained by the bug below. — DBCLS archive + local files
- PATHWAY_GENE: 148 of 324 pathways miss no current edge, and the median pathway misses 1%. The 4,685 missing current edges cluster in global/overview maps that were excluded on purpose: hsa01100 "Metabolic pathways" is missing all 1,516 edges, and hsa01210/01212/01230/01521/01522, hsa00300 and hsa00680 have no PATHWAY_GENE edge at all. Another 1,141 sit in neurodegeneration/infection maps that KEGG later expanded heavily (hsa05014 ALS 302/353 missing, hsa05020 prion 239/271, hsa05131 shigellosis 177/236). — script a3/PG check

### Inferences
- The relations are close to complete. So "absent from Kegg50k but in KEGG now" mostly means "curated later", not "dropped by subsampling", at least for DISEASE_GENE, DRUG_EFFICACY_DISEASE, DRUG_TARGET_PATHWAY and (outside the excluded global maps) PATHWAY_GENE.
- **Data bug found in Kegg50k itself (important for every Kegg50k result):** 1,398 of the 12,004 DRUG_TARGET_GENE triples (11.6%) point to a gene ID whose last digit was cut off. KEGG writes groups of targets as `CHRM [HSA:1128 1129 1131 1132 1133]`, and the builder turned the last ID of each bracket into `HSA:113` (ADCY7) instead of `HSA:1133` (CHRM5). Other examples: Midodrine→HSA:14 instead of 146 (ADRA1D); Pazopanib→HSA:515 instead of 5159 (PDGFRB). Split: 1,251 train, 78 valid, **69 test** (10.6% of the 650 test DTG triples, 2.3% of the whole test set). They involve 122 distinct wrong gene IDs, of which 53 are nodes with no edges other than DRUG_TARGET_GENE (so they are probably spurious nodes) and 40 are not current human KEGG gene IDs. DISEASE_GENE has only 17 such cases and NETWORK_GENE has none (its 419 mismatches come from network revisions). The truncation hypothesis fits 1,398 of the 1,442 Kegg50k DTG edges that are in neither archive. — scripts a5/a6, list in `truncated_edges.json`

### Gaps
- The SAC 2019 full text could not be retrieved (Galway repository timed out; ResearchGate 403), so the exact KEGG download date and the builders' filtering rules (e.g. why the global maps are excluded) are inferred, not quoted.
- DBCLS archives only KEGG MEDICUS (drug, disease, dgroup, network from 2020 on). There is no public archived snapshot of KEGG PATHWAY/GENES. So PATHWAY_GENE, NETWORK_PATHWAY, DRUG_TARGET_PATHWAY and DISEASE_PATHWAY additions **cannot be dated**. Wayback Machine CDX queries for `rest.kegg.jp/link/...` returned HTTP 429, as they did in earlier sessions. BioKG (same research group, 2020) contains KEGG pathway data and might serve as a ~2019–2020 reference. Not checked.

## Q2. How many current KEGG edges among Kegg50k nodes are "new facts"

### Takeaway
There are enough new edges for a strong transductive study, both nodes already in Kegg50k. **Strictly new** edges (in KEGG on 2026-12-02, absent from the 2020-08-04 snapshot and from Kegg50k) number about 2,790: DRUG_EFFICACY_DISEASE **1,644**, DISEASE_GENE **1,016**, DRUG_TARGET_GENE 75, NETWORK_GENE 55, DISEASE_NETWORK 1. Several hundred more are "added 2018–2020 or omitted" (ambiguous), and ~5.1k PATHWAY_GENE (4,685) and DRUG_TARGET_PATHWAY (451) additions are undated.

### Cited Findings
Counts from script a7 (current KEGG REST, 2026-12-02; snapshots from [DBCLS](https://dbarchive.biosciencedbc.jp/data/kegg-medicus/)). "Not in K50k" is split into: **strict** (not in the 2020-08 snapshot, so added after Kegg50k was built); **2018–20** (in the 2020 snapshot, not in 2017, not a truncation fix; it may predate the build, so it is ambiguous); **in2017** (present in 2017 too, so a genuine omission); **trunc-fix** (the correct version of a truncated DTG edge).

| Relation | current edges among K50k nodes | not in K50k | strict post-2020 | 2018–20 ambiguous | in 2017 (omitted) | trunc-fix |
|---|---|---|---|---|---|---|
| DRUG_EFFICACY_DISEASE | 3,896 | 1,832 | **1,644** | 175 | 13 | 0 |
| DISEASE_GENE | 6,291 | 1,193 | **1,016** | 163 | 14 | 0 |
| DRUG_TARGET_GENE | 11,981 | 1,509 | 75 | 191 | 373 | 870 |
| NETWORK_GENE | 3,892 | 185 | 55 | 130 | n/a | 0 |
| DISEASE_NETWORK | 419 | 2 | 1 | 1 | n/a | 0 |
| DRUG_TARGET_PATHWAY | 8,279 | 451 | undated | | | |
| PATHWAY_GENE | 32,094 | 4,685 (2,834 outside excluded global maps; 1,141 of these in 7 expanded neuro/infection maps) | undated | | | |
| NETWORK_PATHWAY | 482 | 46 | undated | | | |
| DISEASE_PATHWAY | 2,072 (flat) / 69 (link) | 795 / 2 | undated, field redefined, do not use | | | |

- New DRUG_EFFICACY_DISEASE edges spread over 583 drugs. Top heads: betamethasone sodium phosphate 48, betamethasone 44, prednisolone sodium succinate 39, triamcinolone 34, prednisolone 34, cyclophosphamide 32. Top tails: chronic lymphocytic leukemia 33, psoriasis 32, Hodgkin lymphoma 30, high blood pressure 29, breast cancer 28, allergic rhinitis 28. 341 of these 583 drugs had **no** efficacy edge in Kegg50k (765 edges). — script a7/a9
- New DISEASE_GENE edges spread over 336 diseases. Top: early infantile epileptic encephalopathy (EIEE) 43, spermatogenic failure 22, colorectal cancer 20, Charcot-Marie-Tooth 19, retinitis pigmentosa 18, HIV infection 17. Tails are spread out: the busiest gene, PIK3CA, has 4. 479 of the 1,016 go to genes with no disease edge in train. — script a7/a9
- Publication dates: KEGG disease entries tag each gene with a reference. Among the 546 strict-new DISEASE_GENE edges that could be matched to a tagged reference, 275 (50%) have their earliest KEGG-cited paper in 2019 or later. These are genuine post-snapshot discoveries, not only curation lag (e.g. TREM2/ABCA7 for Alzheimer disease are older findings that KEGG added later). — script a14, list `dg_strict_dated.json`
- Shortcut check for drug efficacy. In 534 strict-new DED edges another drug with an **identical** Kegg50k target set already has the same disease in train, and in 128 a drug sharing the first name word (salt form, e.g. betamethasone vs betamethasone sodium phosphate) does. 541 have either. That leaves a **clean subset of 1,103**. — script a9, `ded_strict_clean.json`
- No-learning baselines on the strict-new edges. Filtered ranking, candidates of the correct type, all Kegg50k triples and other new answers of the same query filtered, ties take the mean rank. **pop** = train degree of the candidate in that relation. **cn** = number of common train neighbours of query and candidate. (script a8)

| Relation, query direction | n | pop MRR / H@10 | cn MRR / H@10 |
|---|---|---|---|
| DED, predict disease (tail) | 1,644 | 0.056 / 0.131 | 0.056 / 0.086 |
| DED, predict drug (head) | 1,644 | 0.036 / 0.114 | 0.037 / 0.105 |
| DG, predict gene (tail) | 1,016 | 0.004 / 0.008 | 0.020 / 0.050 |
| DG, predict disease (head) | 1,016 | 0.060 / 0.133 | 0.111 / 0.199 |
| DTG, predict gene | 75 | 0.023 / 0.040 | 0.081 / 0.107 |
| DTG, predict drug | 75 | 0.001 / 0.000 | 0.008 / 0.027 |
| NG, predict network (head) | 55 | 0.010 / 0.000 | 0.331 / 0.491 |

### Inferences
- The two main relations (DED, DG) give n ≈ 1,000–1,600 each, with a low trivial baseline (pop MRR 0.004–0.06). That is a similar regime to the Kegg50k test set (relation-popularity MRR 0.071 overall in project memory), so there is room for FL++'s 0.49-level performance to show.
- Strict-new DTG (75) and NG (55) are too small to stand alone. Report them only as pooled extras. NG head queries are almost solved by common neighbours (MRR 0.33), so they are not informative.
- Many new DED edges are KEGG catching up on long-known label indications of old drugs (corticosteroids, alkylating agents, platinum drugs), not new science. Frame the study as "prospective rediscovery of facts curated into KEGG after the snapshot", and use the dated DG subset for the "genuinely new science" claim.

### Gaps
- DRUG_TARGET_PATHWAY: Kegg50k recall 0.989 against current drug flat files, 451 current DTP edges among Kegg50k nodes not in Kegg50k (`dtp_new_undated.json`). They cannot be dated because the archive omits the PATHWAY sub-lines. Many probably follow from target changes (a new target gene brings its pathways).
- The "2018–20" bucket cannot be resolved without a 2018 snapshot (none is public). Treat it as a secondary set.

## Q3. Telling truly new edges apart from subsampling omissions

### Takeaway
Use the public DBCLS KEGG MEDICUS archive (2017-12-15 and 2020-08-04) as a time stamp. "Absent from the 2020-08-04 snapshot" is a clean, verifiable definition of "added after Kegg50k". Kegg50k is ≥99% complete for the 2017∩2020-stable DED and DG edges, so omission is not a real concern there. For undated relations (PATHWAY_GENE etc.), call the edges "held-out-by-omission / undated" and report them separately.

### Cited Findings
- DBCLS mirrors KEGG MEDICUS as downloadable CSV snapshots: 2014-03-31, 2017-12-15, 2020-08-04, 2021-08-17, 2022-08-17, 2023-10-23, LATEST. The 2023 archive is "same as original data at 2023/09/04". The 2017-12-15 release holds Drug, Environ, Disease and DGroup. The 2020-08-04 release adds Network, Network Map and Variant. — [DBCLS archive index](https://dbarchive.biosciencedbc.jp/data/kegg-medicus/); [update history](https://dbarchive.biosciencedbc.jp/en/kegg-medicus/update.html); [download page](https://dbarchive.biosciencedbc.jp/en/kegg-medicus/download.html)
- The archive Drug CSV keeps the TARGET gene list with `[HSA:…]` IDs (2017 and 2020), the 2020 Disease column (`[DS:H…]`) and the Disease CSV GENE/DRUG/NETWORK fields. It does **not** keep the PATHWAY sub-lines under TARGET, so DTP cannot be dated. In 2017 drug-disease links were mostly at drug-group (DG) level, so 2017 is a weak lower bound for DED. Use the 2020 snapshot instead. — downloaded files, script a4
- Intermediate snapshots (2021-08-17, 2022-08-17, 2023-10-23) exist. They could give each new edge a "first appeared" year bin (2020–21, 21–22, 22–23, 23–26) for a time-decay analysis. Not downloaded yet. — [DBCLS archive index](https://dbarchive.biosciencedbc.jp/data/kegg-medicus/)
- KEGG flat-file references carry publication years (JOURNAL line). These date individual disease–gene links (Q2 above).

### Inferences
- Definition to use in the paper: **"new fact" = triple of a Kegg50k relation, both nodes in Kegg50k, present in KEGG on 2026-12-02, absent from Kegg50k train/valid/test, and absent from the 2020-08-04 KEGG MEDICUS snapshot."** Valid for DED, DG, DTG, NG and DN.
- The truncation bug must be removed from any "new" set: its 870 "new" DTG edges are corrections, not discoveries. It also makes a small side experiment possible: does FL++ score the true gene (e.g. CHRM5) above the artifact gene (ADCY7) that it was trained on?

### Gaps
- KEGG entries have no per-link creation date in the REST API. Year bins are only as fine as the DBCLS snapshots.

## Q4. New drugs added after the snapshot whose targets are Kegg50k genes (inductive)

### Takeaway
1,074 drugs that are absent from the 2020-08 snapshot (so certainly new) have 1,808 target edges to Kegg50k genes. 1,026 of them (1,695 edges) have a name whose first word matches no Kegg50k drug, so they are new active ingredients rather than salts. 196 new drugs have 248 efficacy edges to Kegg50k diseases. 490 new diseases have 785 gene edges to Kegg50k genes. This is a good **text-only cold-start** test, but it needs code changes for inference.

### Cited Findings
- Post-2020 drugs with ≥1 target among Kegg50k genes: 1,074 (1,808 edges); with ≥1 efficacy edge to Kegg50k diseases: 196 (248 edges); both: 141. Another 644 drugs existed in 2020 but are not in Kegg50k (1,305 target edges; possibly omitted or added 2018–20). — script a10, `new_drugs.json`
- Name split: 48 new drugs (113 edges) are new salts or forms of Kegg50k drugs (e.g. dasatinib laurylsulfate, vortioxetine hemihydrobromide, acalabrutinib maleate hydrate). These are trivial via name similarity, so exclude or report them separately. The other 1,026 are new names, e.g. givinostat, zanzalintinib, catequentinib, lirafugratinib, dordaviprone, aficamten, taletrectinib. — script (inline, a10 output)
- New diseases (post-2020) with genes in Kegg50k: 490 (785 edges). Only 5 new diseases (8 edges) have drugs in Kegg50k. — script a10
- FL++ architecture (`fuselinker_plus/model.py`): node inputs are frozen name and graph-text embedding tables (`nn.Embedding.from_pretrained`) plus, in full_1vsall mode, a per-node `struct_emb` (zero-initialised) gated by `has_deg`/`deg_conf` from train degree. That is a built-in cold-start path: a degree-0 node relies on text only. — local code

### Inferences
- Inference for new nodes means extending `num_nodes` and appending rows:
  - name embedding: same encoder and pooling as `fp_name_rich_*`, profile = "Drug: <name>. Other names: …";
  - graph-text: anchor-only text, or the name;
  - `struct_emb` row of zeros, `has_deg = 0`;
  - no new edges in the R-GCN/PPR graph;
  - then load the checkpoint with the expanded tables.

  No retraining. KLaR may not support unseen entities out of the box, so the comparison would be FL++ vs pop vs a name-similarity (nearest Kegg50k drug by text) baseline.
- New-ingredient names carry pharmacology "stems" (‑tinib = kinase inhibitor, ‑mab = antibody, ‑ciclib = CDK inhibitor). An encoder could predict target families from the stem alone. That is legitimate knowledge, but it should be called "nomenclature signal", and a stem-only baseline is advisable.

### Gaps
- PubMedBERT/BERT/Flan-T5 were trained before many of these names existed, so text quality for new names is unknown until it is measured.

## Q5. Leakage risk from FL++ text profiles

### Takeaway
Low. The kegg50k `fp_names_rich.json` profiles contain no KEGG TARGET, PATHWAY, EFFICACY, DISEASE or GENE fields. A string check found that the head profile names the answer in only 2 of 2,791 strict-new edges. Graph-text is built from train edges only, so new edges cannot appear in it.

### Cited Findings
- Fields actually present, counted over all 16,201 nodes:
  - Drug (4,670, source KEGG drug.tsv): name + `other_names` (839).
  - Disease (1,869 + 4 missing; source "KEGG disease.tsv + disease flat file + br08403"): `synonyms` 503, `icd11` 1,848, `supergrp` 612, `subgroup` 395.
  - Gene (NCBI gene_info): `synonyms`, `also_known_as`, `gene_family`, `protein_family`.
  - Pathway and network: name only.

  Example drug: "Drug: Aspirin. Other names: Aspalon; Acetylsalicylic acid." Example disease: "Disease: Alzheimer disease. Synonyms: Dementia due to Alzheimer disease. ICD-11 entity: Alzheimer disease." — `FuseLinker2026/fuselinker/kegg50k/fp_names_rich.json`; spec in `plan/nguon_du_lieu_bo_sung_node.md` §1/§3
- The project's leakage audit marks the KEGG drug fields TARGET, PATHWAY (under target) and DISEASE, and the gene fields PATHWAY, DISEASE, DRUG_TARGET and NETWORK, as forbidden ("CẤM") because they *are* the edge lists. — `plan/ho_so_node_nguon_va_ro_ri.md` (rows for `TARGET` = DRUG_TARGET_GENE, `PATHWAY` = DRUG_TARGET_PATHWAY, `DISEASE` = DRUG_EFFICACY_DISEASE)
- `fp_checks_rich.json`: graph-text is reproducible from train edges, "every listed neighbour has an edge in this version", 0 listings of the 6,000 valid+test triples.
- Mention test (script a11): the head profile contains the tail's symbol or name in DG 1/1,016 (EIEE "early myoclonic encephalopathy" → CDKL5), DTG 0/75, DED 0/1,644, NG 1/55. For reference, on the Kegg50k test set NETWORK_GENE has 12/231.

### Inferences
- A remaining subtle risk is **temporal**: the profiles were built in 2026 from current KEGG and NCBI. Disease subgroup/supergroup lists (br08403) and gene "also known as" names could reflect post-2020 knowledge, e.g. a new subtype added under a disease because a new gene was found. The mention check rules out direct answer naming, but you could also run FL++ with name-only profiles (no subgroup/synonym fields) as a control on the new-edge set.
- DED must be guarded against sibling shortcuts (salt forms, identical-target drugs), not text leakage: 541 of 1,644 edges are shortcut-reachable.

### Gaps
- I did not check whether the 2026 profile text of the 53 artifact gene nodes (e.g. HSA:113 = ADCY7) matters. Their names are real genes but their DTG edges are false.

## Q6. Proposed evaluation protocol and example queries

### Takeaway
Feasible and likely strong. Use the existing FL++ checkpoints (`fuselinker_plus/runs/kegg50k/best_{pubmedbert,bert,flant5}_rich/seed{42,43,44}_full1vsall/best.pt`) and the KLaR checkpoints (`klar/output/KLaR_{enc}_E64_K4_seed{42,43,44}/best_model.pt`). Score the strict-new edges (≈2,790; main sets DED 1,644 with clean subset 1,103, and DG 1,016 with dated subset 275) with the same full filtered ranking as the c4 protocol. This needs inference only.

### Cited Findings (protocol facts)
- FL++ `evaluate.py` "full" protocol: filtered ranking against all N nodes. Every known triple of train/valid/test other than the target is filtered. Head and tail queries are ranked separately. — `fuselinker_plus/evaluate.py` lines 10, 130
- Kegg50k reference numbers (project memory / `klar/output/results_kegg50k_pubmedbert.json`): FL++ c4 MRR 0.491; KLaR pubmedbert test MRR 0.319 ± 0.012 (seeds 0.326 / 0.302 / 0.328); relation-popularity 0.071.

### Proposed protocol (my design)
1. **Model state**: the checkpoints as trained, i.e. graph = Kegg50k train, valid used for model selection, text tables as published. Do not add valid/test edges to the message-passing graph. Optionally run a second pass with train+valid+test as the graph, to show the effect of the 6k extra edges.
2. **Positives** (from `new_edge_sets.json`):
   - main: `strict_post2020` for DRUG_EFFICACY_DISEASE and DISEASE_GENE;
   - secondary: DTG+NG+DN strict pooled (131), and the 2018–20 ambiguous bucket;
   - excluded: every `truncation_fix` edge, and undated PATHWAY_GENE / DTP / NP, which go in a separate "undated" table, PATHWAY_GENE limited to pathways that have PG edges in Kegg50k.
3. **Candidates and filtering**: all 16,201 nodes, as in c4, plus a type-constrained variant. Filter all Kegg50k train/valid/test triples **and all other current-KEGG positives of the same query** (otherwise a correct new answer ranked above another new answer is counted as an error).
4. **Directions**: report tail queries (drug→? disease, disease→? gene) and head queries separately, because the popularity baseline differs strongly by direction (see the Q2 table).
5. **Metrics**: MRR, H@1/10/50, median rank, per relation and direction; macro average over relations. **Enrichment** = H@k(model) / H@k(pop), plus the paired per-edge difference in reciprocal rank vs pop, vs common-neighbour and vs KLaR (Wilcoxon signed-rank; bootstrap CIs resampled over query entities, not edges, because edges cluster on hubs such as corticosteroids).
6. **Prospective precision view**: for each query entity, take the model's top-k predictions that are not in Kegg50k and report the share that KEGG later added (precision@10/50). Compare with the base rate (#new answers / #unfiltered candidates) and with pop's top-k.
7. **Subsets** (as in the earlier case studies):
   - DED clean (1,103) vs shortcut-reachable (541);
   - drugs with no efficacy edge in Kegg50k (765 edges);
   - DG dated ≥2019 (275) vs older;
   - genes with no train disease edge (479);
   - degree buckets of the query node;
   - year bins if the 2021/2022/2023 DBCLS snapshots are added.
8. **Controls**: name-only text variant of FL++; seeds 42/43/44 × 3 encoders, mean ± sd.
9. **Inductive add-on** (optional, needs table extension): 1,026 new-name drugs → DTG (1,695 edges) and new drugs → DED (248). Baselines: pop and nearest-name.

### Illustrative queries (pop/cn ranks computed; FL++ ranks still to be run, script a13)
- **Alzheimer disease (H00056), predict genes**. Train has APOE, PSEN1, PSEN2 (APP is in Kegg50k valid/test). KEGG later added **TREM2, ABCA7, ADAM10** (risk genes AD17/AD9/AD18). Pop ranks are 2,148 / 6,080 / 6,080 of 8,877 and cn is similar. A text model that "knows" Alzheimer biology could rank them high. This fits the user's original AD focus. A strict-new DED (Donepezil base D07869) also exists, but it is a salt-sibling shortcut (Donepezil hydrochloride D00670 is in train).
- **Early infantile epileptic encephalopathy (H00606), predict genes**: 47 genes in train, 43 strictly new (e.g. CHD2, GABRA2, GABRA5, GABRB2, GABRG2, GAD1, SLC32A1, RHOBTB2, SNF8). Pop MRR 0.001, cn best rank 34.5. A good showcase for gene-family text signal: the GABA-receptor subunits share names with train genes.
- **Cisplatin (D00275), predict new indications**: train degree 2 (testicular and ovarian cancer only), 25 new clean indications (SCLC, NSCLC, mesothelioma, esophageal, gastric, prostate cancer, lymphomas…). Pop MRR 0.017, best rank 16. A low-degree node where text should matter.
- **Cyclophosphamide (D00287), predict new indications**: 12 known, 32 new clean (CML, polycythemia vera, lung, gastric, pancreatic, colorectal cancer…). Pop MRR 0.013.
- **Chronic lymphocytic leukemia (H00005), predict drugs (head query)**: 14 known (venetoclax, ibrutinib…), 33 new (31 clean): hydrocortisone, etoposide, methotrexate, cytarabine, busulfan, cisplatin, dexamethasone, melphalan… Pop is relatively strong here (MRR 0.07, 9 of 33 in top 10), so this query tests whether FL++ beats popularity on a hub.

### Inferences
- Expected strength: much better than PrimeKG/SuppKG. Positives are post-snapshot by construction, profiles carry no edge fields, the trivial baseline is weak, and n is large. The main threats are curation lag (old facts newly curated, mainly DED), shortcut siblings, and the Kegg50k truncation bug. All three can be quantified with the subsets above.
- Inference cost: one forward pass to get node embeddings per checkpoint, then DistMult scoring of ~2.8k × 2 queries against 16k nodes. Seconds on GPU, 12 checkpoints in total (FL++ 9, KLaR 3+).

### Gaps
- FL++/KLaR ranks on the new edges were not computed here (no inference was run). Reload-reproduces-MRR has not been verified for these checkpoints (project memory notes it is unchecked).
