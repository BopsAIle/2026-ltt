# Local feasibility of FuseLinker++ case studies (own datasets, code, results)

All facts below come from local files, checked on 2026-11-30 with read-only pandas scripts. No model was trained and no project file was changed. The analysis scripts are in the session scratchpad: `/tmp/claude-1007/-home-anhlq-Documents-2026-ltt/e70c611a-6ba0-4e94-ab95-39ea34cf0485/scratchpad/cs1.py`, with outputs `k.out`, `h.out`, `s.out` and `p.out` in the same folder (the scratchpad may be wiped). Paths are shortened as follows: `DATA` = `/home/anhlq/Documents/2026-ltt/FuseLinker2026/fuselinker`, `FLP` = `/home/anhlq/Documents/2026-ltt/fuselinker_plus`, `KLAR` = `/home/anhlq/Documents/2026-ltt/klar/output`. "train deg" means the number of train triples that touch a node.

**Correction to the brief: checkpoints DO exist.** `best.pt` files are on disk for the best configs of three datasets. For Hetionet they exist for an equivalent config. So a ranking case study needs **inference only, no retraining** (details under Q4).

## Q1. The Alzheimer's disease (AD) node in each dataset: degree, relations, drug neighbours per split, held-out treats edges

### Takeaway
AD is a **poor "recover held-out indications" target**. Kegg50k has 0 held-out AD drug edges. Hetionet has 1 (Rivastigmine). PrimeKG has 1 indication (Ipidacrine) plus 7 contraindications. Only SuppKG_v1 has a usable set: 15 TREATS and 4 PREVENTS test triples, each with a PubMed sentence, and one of them (colostrinin) is a cold-start node. That cold-start edge is the best AD story available.

### Cited Findings
**Kegg50k: `H00056` "Alzheimer disease"**
- Train degree 8: 4 DRUG_EFFICACY_DISEASE, 3 DISEASE_GENE and 1 DISEASE_PATHWAY. Valid has 0 AD triples and test has 1. — [DATA/kegg50k/train.txt, test.txt](DATA/kegg50k/)
- The 4 train drugs are Galantamine hydrobromide (D02173), Memantine hydrochloride (D04905), Rivastigmine (D03822) and Donepezil hydrochloride (D00670). The train genes are APOE, PSEN1 and PSEN2. — [DATA/kegg50k/train.txt](DATA/kegg50k/train.txt)
- **Held-out AD drug edges: 0.** The only test triple is `H00056 DISEASE_GENE APP (amyloid beta precursor protein)`. — [DATA/kegg50k/test.txt](DATA/kegg50k/test.txt)
- A second AD node exists: the KEGG pathway `hsa05010` "Alzheimer disease". Its train degree is 162 (154 PATHWAY_GENE, 7 DRUG_TARGET_PATHWAY, 1 DISEASE_PATHWAY). It has 6 test PATHWAY_GENE edges (COX7A1, NDUFA5, RYR3, ADAM10, FADD, COX7B2) and 11 valid ones (including PSEN2 and CASP3). — [DATA/kegg50k/](DATA/kegg50k/)

**Hetionet_aligned: `Disease::DOID:10652` "Alzheimer's disease"**
- Train degree 571: DuG 209, DdG 202, DaG 152, CpD 4, DrD 3, CtD 1. Valid has 74 AD triples (CtD 2, CpD 1) and test has 63 (DdG 23, DuG 20, DaG 19, CtD 1). — [DATA/hetionet_aligned/*.tsv](DATA/hetionet_aligned/)
- Train compounds: Donepezil (CtD), plus Ropinirole, Haloperidol, Quetiapine and Benzatropine (all CpD). Valid compounds: Memantine (CtD), Galantamine (CtD) and Selegiline (CpD). **Test: one edge, Rivastigmine (DB00989) CtD AD; Rivastigmine's train degree is 20.** — [DATA/hetionet_aligned/](DATA/hetionet_aligned/)

**SuppKG_v1: `C0002395` "Alzheimer's Disease"**
- Train degree 553: TREATS 156, ASSOCIATED_WITH 121, AFFECTS 66, COEXISTS_WITH 58, CAUSES 55, PREVENTS 47, PREDISPOSES 38, plus small counts of other relations. Valid has 57 AD triples (TREATS 19, PREVENTS 5) and test has 57 (TREATS 15, PREVENTS 4). — [DATA/suppkg_v1/](DATA/suppkg_v1/)
- Other AD-named nodes are small: C0276496 Familial AD (deg 7), C0750901 Early-onset AD (5), C0494463 Late-onset AD (3). — [DATA/suppkg_v1/fp_names_rich.json](DATA/suppkg_v1/fp_names_rich.json)
- **The 19 test TREATS/PREVENTS → AD triples**, with each head's train degree:
  - Supplementation C1515075 (1110; both TREATS and PREVENTS)
  - derivatives C0243072 (55)
  - **colostrinine C0538802 (0, an unseen node)**
  - chloroform DC0008238 (103)
  - clinical treatment C1516635 (20)
  - astaxanthin DC0052565 (162)
  - Pigment C0031916 (34)
  - Ammocallis rosea DC0331124 (66)
  - Andri DC1040526 (14; PREVENTS)
  - Catechin DC0007404 (124; TREATS and PREVENTS)
  - Dopamine C0013030 (302)
  - Bing tang cao DC1088495 (20)
  - Docosahexaenoic Acids DC0012968 (367; TREATS and PREVENTS)
  - Anapsos DC1621300 (17)
  - tetrandrine C0076316 (99)
  - Conclude C0917903 (290)

  — [DATA/suppkg_v1/test.tsv](DATA/suppkg_v1/test.tsv)
- The valid set has 24 TREATS/PREVENTS → AD triples. One of them, Galanthus nivalis DC0331658, also has train degree 0. — [DATA/suppkg_v1/valid.tsv](DATA/suppkg_v1/valid.tsv)
- Every test triple has PubMed provenance in `fp_provenance.tsv` (499,702 SemRep mentions with PMID, confidence and sentence). There are 37 provenance rows for the 19 test triples. Examples:
  - Colostrinin: PMID 19536420, conf 0.917, "oral administration of ovine Colostrinin (CLN) … can effectively treat Alzheimer's disease patients"
  - Tetrandrine: PMID 21496499
  - Catechin PREVENTS AD: PMID 20050972
  - DHA PREVENTS AD: PMID 26732602

  — [DATA/suppkg_v1/fp_provenance.tsv](DATA/suppkg_v1/fp_provenance.tsv)
- Some test triples are SemRep noise:
  - "chloroform TREATS AD" comes from a sentence about chloroform:methanol extracts (PMID 12677532, conf 0.517).
  - "Conclude" (C0917903) comes from the sentence "In conclusion, catechin…" (PMID 27176468).
  - Generic heads such as "derivatives", "Pigment" and "clinical treatment" also appear.

  — [DATA/suppkg_v1/fp_provenance.tsv](DATA/suppkg_v1/fp_provenance.tsv)

**PrimeKG: node index `28780` "Alzheimer disease"**
- Related nodes: 83960 "Alzheimer disease without neurofibrillary tangles" (deg 79), 32654 familial AD (14), 31527 (6), and pathway 129024 (19). — [DATA/primekg/fp_names_rich.json](DATA/primekg/fp_names_rich.json)
- Train degree 185: disease_protein 81, contraindication 41, disease_phenotype_positive 39, disease_disease 10, exposure_disease 8, indication 6. Valid has 27 AD triples and test has 21. — [DATA/primekg/*.tsv](DATA/primekg/)
- The 6 train indications are Tacrine, Acetylcarnitine, Epicriptine, Galantamine, Pramiracetam and Donepezil. Valid has the indication Rivastigmine and 8 contraindications (Methotrimeprazine, Promazine, Fluoxetine, Triflupromazine, Chlorpheniramine, Phenyltoloxamine, Codeine, Phenacetin). — [DATA/primekg/](DATA/primekg/)
- **Test: 1 indication**, Ipidacrine (20575; train degree 232). **7 contraindications**: Paliperidone, Trifluoperazine, Aripiprazole, Ziprasidone, Hydrocodone, Propiomazine and Perphenazine. The other test triples are genes (GSK3B, ACHE, CALM1, IL1B, ABCA7, MAPT, APOE, NOS3, MIR766, MIR3622B) and phenotypes (Depressivity, Apraxia, Cognitive impairment). — [DATA/primekg/test.tsv](DATA/primekg/test.tsv)
- PrimeKG results come from a 50k test subset (`RandomState(42).choice(405018, 50000)`). Only 5 AD triples are in it: Aripiprazole and Paliperidone (contraindication), CALM1 and MAPT (disease_protein), and Depressivity. — [FLP/train.py L1224-1229](FLP/train.py)
- A near-duplicate node (sibling) makes recovery easier. The sibling 83960 has train indications Ipidacrine, Galantamine, Tacrine, Acetylcarnitine and Epicriptine, plus Donepezil in valid and Rivastigmine in test. — [DATA/primekg/](DATA/primekg/)

### Inferences
- Counting AD drug-relation edges in test: Kegg 0, Hetionet 1, PrimeKG 1 indication + 7 contraindications, SuppKG 19. A "rank all drugs for (?, treats, AD)" figure can therefore only be scored against held-out truth on SuppKG. On the other datasets it would be anecdotal (1 hit) unless the case study pools test and valid edges and the model is the train-only one.
- PrimeKG's Ipidacrine→AD is probably easy, because Ipidacrine→"AD without neurofibrillary tangles" is already in train. It shows near-duplicate leakage more than reasoning.
- The SuppKG colostrinin→AD edge (head unseen in train, PubMed-backed) fits the cold-start claim best. Querying it as (colostrinin, TREATS, ?) asks the model to rank the seen hub AD, which is the direction where FL++ is strong (see Q3).

### Gaps
- The actual ranks FL++ gives these triples are unknown. Ranks are never saved (Q4), so they need one inference pass per checkpoint.
- Whether colostrinin, Galanthus nivalis and others are real supplements was not checked; the user is not a biomedical expert.

## Q2. Diseases with many held-out drug–disease test edges (a richer "recover held-out indications" case)

### Takeaway
PrimeKG is the best dataset for this. Allergic rhinitis has 17 held-out indications, hypertension 11, and rheumatoid arthritis and common cold 9 each. Hetionet's best has 8 (hematologic cancer). Kegg50k has at most 4 per disease (85 drug-disease test edges in total). SuppKG's top "diseases" are noise nodes such as *^patient and Rattus norvegicus.

### Cited Findings
- **PrimeKG `indication`** (910 in test, 7,574 in train; head = Drug, tail = Disease). Top 10 by test count, as test / valid / train:
  - allergic rhinitis 37888: 17 / 10 / 60
  - hypertension 36035: 11 / 7 / 85
  - common cold 83897: 9 / 9 / 49
  - arthropathy 36209: 9 / 4 / 49
  - atopic conjunctivitis 36091: 9 / 4 / 49
  - papillary conjunctivitis 83912: 9 / 3 / 50
  - rheumatoid arthritis 29078: 9 / 7 / 52
  - hypertensive disorder 33577: 8 / 9 / 86
  - urinary tract infection 36322: 8 / 3 / 38
  - vasomotor rhinitis 83791: 7 / 8 / 72

  — [DATA/primekg/test.tsv](DATA/primekg/test.tsv)
- Held-out indication drugs for the top PrimeKG diseases:
  - Allergic rhinitis: Promethazine, Potassium Iodide, Mometasone furoate, Hydrocortisone, Ephedrine, Pheniramine, Pemirolast, Tranilast, Hydrocodone, Carbinoxamine, Diphenylpyraline, Methscopolamine, Chlorpheniramine, Tramazoline, Alimemazine, Brompheniramine, Guaifenesin.
  - Hypertension: Temocapril, Amlodipine, Nebivolol, Delapril, Carteolol, Oxprenolol, Piretanide, Hydralazine, Amiloride, Triamterene, Clevidipine.
  - Rheumatoid arthritis: Aspirin, Tenidap, Meloxicam, Meclofenamic acid, Prednisone, Prednisolone, Hydroxychloroquine, Salsalate, Naproxen.

  — [DATA/primekg/test.tsv](DATA/primekg/test.tsv)
- **PrimeKG `contraindication`** (3,119 in test). Top diseases by test count: kidney disease 72, pyoureter 63, gallbladder disease 57, liver disease 55, diabetic ketoacidosis 42, epilepsy 37, hypertensive disorder 37. **`off-label use`** (276 in test) has at most 5 per disease (sclerosing cholangitis, Coronavinae infectious disease, cholangitis). — [DATA/primekg/test.tsv](DATA/primekg/test.tsv)
- In the PrimeKG 50k evaluation subset there are 124 indication, 24 off-label use and 404 contraindication triples. — computed with the same subset seed as [FLP/train.py L1226](FLP/train.py)
- **Hetionet CtD+CpD** (115 in test, 907 in train). Top diseases, as test / valid / train:
  - hematologic cancer DOID:2531: 8 / 4 / 41
  - hypertension DOID:10763: 6 / 10 / 54
  - breast cancer DOID:1612: 6 / 6 / 31
  - migraine DOID:6364: 4 / 4 / 23
  - epilepsy syndrome DOID:1826: 4 / 2 / 19
  - allergic rhinitis DOID:4481: 4 / 4 / 12
  - systemic scleroderma DOID:418: 4 / 3 / 18
  - panic disorder DOID:594: 4 / 2 / 12
  - ADHD DOID:1094: 3 / 2 / 9
  - COPD DOID:3083: 3 / 2 / 10

  The CtD-only top 3 are hematologic cancer 7, hypertension 6 and epilepsy syndrome 4. Parkinson's disease has only 1 test CpD (4 valid). — [DATA/hetionet_aligned/test.tsv](DATA/hetionet_aligned/test.tsv)
- **Kegg50k DRUG_EFFICACY_DISEASE** (85 in test, 1,993 in train). Top diseases by test count: Brucellosis H00325 4, Rheumatoid arthritis H00630 3, Prostate cancer H00024 3, Hyperlipidemia H01635 3, Psoriasis H01656 3, Type 2 diabetes H00409 2 (valid 4, train 53). — [DATA/kegg50k/test.txt](DATA/kegg50k/test.txt)
- **SuppKG TREATS+PREVENTS** (5,484 in test). The top tails are generic or organism nodes: *^patient C0030705 283, Rattus norvegicus 151, House mice 116, disease 100, Inflammation 64, Tissue damage 47, Neoplasm 43. The top real disease for TREATS is Diabetes C0011847 with 30 (valid 21, train 210). — [DATA/suppkg_v1/test.tsv](DATA/suppkg_v1/test.tsv)

### Inferences
- The strongest "recover held-out indications" figure would use PrimeKG allergic rhinitis, hypertension or rheumatoid arthritis. These drug classes (antihistamines, antihypertensives, NSAIDs/corticosteroids) are easy for a lay reader to check. The catch is that FL++'s PrimeKG numbers are seed-42-only and come from a 50k subset.
- On Hetionet, overall FL++ MRR (0.053–0.058) is only slightly above popularity (0.037). A Hetionet indication case study could look strong while largely reflecting popularity, so it needs a popularity column next to it.
- On Kegg50k, a known test-graph leak exists (adjacency baseline MRR 0.997, per project memory `kegg50k-pipeline-audit`). Avoid Kegg for case studies.

### Gaps
- No per-relation metrics exist, so whether FL++ actually ranks the held-out indication drugs highly is unknown until inference is run.

## Q3. Cold-start slice (c2: one endpoint unseen in train) on PrimeKG and SuppKG_v1

### Takeaway
PrimeKG's c2 is dominated by ontology leaves: Anatomy, GO terms and HPO phenotypes. Only 12 of 4,038 c2 test triples are drug–disease, and only 1 of the 485 in the 50k subset (Tetramethrin→Pthirus pubis infestation). SuppKG's c2 (1,520 + 34 c3) is more varied and includes 253 drug/procedure TREATS/PREVENTS triples. FL++'s c2 advantage comes almost entirely from queries **whose answer is the seen endpoint** (the unseen node is used as the query). Ranking the unseen node itself is near zero for every model.

### Cited Findings
**PrimeKG, full test.** Test has 4,077 triples with an unseen node: c2 4,038 and c3 39 (both endpoints unseen). There are 3,833 distinct unseen nodes in c2. — [DATA/primekg/README.md](DATA/primekg/README.md); computed from [DATA/primekg/test.tsv](DATA/primekg/test.tsv)
- c2 by relation: anatomy_anatomy 1089, molfunc_molfunc 598, bioprocess_bioprocess 568, phenotype_phenotype 419, disease_disease 387, drug_protein 332, cellcomp_cellcomp 193, anatomy_protein_present 181, disease_phenotype_positive 65, bioprocess_protein 50, molfunc_protein 30, cellcomp_protein 25, pathway_pathway 17, disease_protein 12, exposure_exposure 12. Indication, off-label use and contraindication together account for 12.
- Type of the unseen node: Anatomy 1089, Molecular function 627, Biological process 596, Phenotype 481, Disease 398, Drug 345, Gene 241, Cellular component 204, Exposure 32, Pathway 25.
- The 12 drug–disease c2 triples:
  - Sebelipase alfa (unseen) indication: lysosomal acid lipase deficiency; Wolman disease; lysosomal lipid storage disorder
  - Racecadotril (unseen) indication acute diarrhea
  - Nifurtoinol (unseen) indication UTI
  - Almitrine (unseen) indication "COPD, severe early onset"
  - Tetramethrin (unseen) indication Pthirus pubis infestation
  - Clobutinol (unseen) contraindication long QT syndrome
  - Acetarsol (unseen) indication amoebiasis
  - Colestilan chloride (unseen) indication hyperlipidemia
  - Chlorhexidine off-label use denture stomatitis (the disease is unseen)
  - Quinidine contraindication "obsolete left bundle branch block" (the disease is unseen)

**PrimeKG, 50k evaluation subset.** c2 485 and c3 11.
- c2 by relation: anatomy_anatomy 130, molfunc_molfunc 72, bioprocess_bioprocess 65, phenotype_phenotype 56, disease_disease 43, drug_protein 41, cellcomp_cellcomp 25, anatomy_protein_present 24, others small, indication 1.
- Type of the unseen node: Anatomy 130, MolFunc 77, BioProc 68, Phenotype 63, Disease 44, Drug 42, Gene 27, CellComp 26, Exposure 5, Pathway 3.

**Readable PrimeKG c2 examples (15, from the 50k subset):**
1. Tetramethrin [Drug, unseen] —indication→ Pthirus pubis infestation
2. mucinous adenocarcinoma —disease_disease→ endometrial mucinous adenocarcinoma [unseen]
3. Midline facial cleft —phenotype_phenotype→ Tessier number 14 facial cleft [unseen]
4. sternal head of coracoid [unseen] —anatomy_anatomy→ zone of bone organ
5. LINC01374 [Gene, unseen] —anatomy_protein_present→ testis (train deg 13,345)
6. distal groove of humerus [unseen] —anatomy_anatomy→ bone fossa
7. cellular glucan metabolic process —bioprocess_bioprocess→ starch metabolic process [unseen]
8. RNU6-1140P [Gene, unseen] —anatomy_protein_present→ multi-cellular organism
9. medial forebrain bundle telencephalon [unseen] —anatomy_anatomy→ telencephalic tracts
10. 5-{4-[(3,5-difluorobenzyl)amino]phenyl}-6-ethylpyrimidine-2,4-diamine [Drug, unseen] —drug_protein→ NOS3
11. developmental process involved in reproduction —bioprocess_bioprocess→ synergid death [unseen]
12. S-(4-bromobenzyl)cysteine [Drug, unseen] —drug_protein→ GSTP1
13. heterochromatin assembly —bioprocess_bioprocess→ silent mating-type cassette heterochromatin assembly [unseen]
14. adenocarcinoma —disease_disease→ micropapillary serous carcinoma [unseen]
15. ryanodine-sensitive calcium-release channel activity —molfunc_molfunc→ …involved in regulation of postsynaptic cytosolic calcium levels [unseen]

— computed from [DATA/primekg/test.tsv](DATA/primekg/test.tsv) and [DATA/primekg/fp_names_rich.json](DATA/primekg/fp_names_rich.json)

**SuppKG_v1.** c2 has 1,520 triples and c3 34, for 1,554 in total (this matches the README). c2 has 1,417 distinct unseen nodes. — [DATA/suppkg_v1/README.md](DATA/suppkg_v1/README.md)
- c2 by relation: COEXISTS_WITH 380, TREATS 226, AFFECTS 189, INTERACTS_WITH 181, CAUSES 168, ASSOCIATED_WITH 74, INHIBITS 72, AUGMENTS 59, STIMULATES 48, DISRUPTS 45, PRODUCES 33, PREVENTS 27, PREDISPOSES 15, COMPLICATES 3.
- Type of the unseen node: Disease or Syndrome 144, Organic Chemical;Pharmacologic Substance 136, Organic Chemical 118, Enzyme 95, Therapeutic/Preventive Procedure 70, Biologically Active Substance (protein) 53, Finding 52, Molecular Function 49, Gene 46, Pharmacologic Substance 42, Neoplastic Process 34. Among distinct nodes, 31 are "Pharmacologic Substance; Plant" (herbal supplements).
- TREATS/PREVENTS c2 triples number 253. Examples:
  - Albendazole 400 MG [unseen] → *^patient
  - Poliovirus Vaccine, Inactivated [unseen] PREVENTS Acute poliomyelitis (train deg 1)
  - Cyclopentolate hydrochloride [unseen] → Cycloplegia
  - MS 551 [unseen] → Ventricular tachyarrhythmia
  - MCI 2016 [unseen] → Amnesia
  - Fish Oils PREVENTS Vascular graft thrombosis [unseen]
  - Epoprostenol PREVENTS Platelet thrombus [unseen]
  - Dimercaptosuccinic Acid → Acute arsenic poisoning [unseen]
  - Birdlime [Plant/supplement] → Pancreatic carcinoma non-resectable [unseen]
  - Aubepine (hawthorn) → Chronic congestive heart failure [unseen]
  - **colostrinine [unseen] TREATS Alzheimer's Disease** (see Q1)

  — [DATA/suppkg_v1/test.tsv](DATA/suppkg_v1/test.tsv)
- Hetionet_aligned for comparison: c2 has 185 triples (178 with an unseen Gene, 7 with an unseen Compound). The only drug–disease one is Guanethidine [unseen] CtD hypertension. — [DATA/hetionet_aligned/test.tsv](DATA/hetionet_aligned/test.tsv)

**c2 performance split by answer degree** (the answer degree is ≤2 mostly when the answer is the unseen node):
- PrimeKG FL++ PubMedBERT c2 MRR 0.1407 overall. By answer degree: ≤2 is 0.0294, 3–10 is 0.2237, >10 is 0.3359. KLaR PubMedBERT c2 MRR 0.0105, with 0.0003 / 0.0113 / 0.0320. The query counts per bucket are 566 / 141 / 263. — [FLP/results/results.csv](FLP/results/results.csv); [KLAR/primekg/results_primekg_all.json](KLAR/primekg/results_primekg_all.json)
- SuppKG FL++ PubMedBERT c2 MRR 0.0624 (≤2 is 0.0006, >10 is 0.1453; 3 seeds) vs KLaR c2 0.0243. Hetionet FL++ c2 0.0952 (≤2 is 0.0003, >10 is 0.2223) vs KLaR c2 0.0409. — [FLP/results/results.csv](FLP/results/results.csv); [KLAR/suppkg_v1/results_suppkg_v1_slices.json](KLAR/suppkg_v1/results_suppkg_v1_slices.json), [KLAR/hetionet_aligned/results_hetionet_aligned_slices.json](KLAR/hetionet_aligned/results_hetionet_aligned_slices.json)

### Inferences
- An honest cold-start case study takes the form "a new entity known only by its name → which existing entities does it link to?". Examples: (Sebelipase alfa, indication, ?) on PrimeKG, or (colostrinin, TREATS, ?) on SuppKG. Ranking the unseen node as the answer is about 0 for FL++ too.
- From the code, an unseen node's FL++ embedding is built from its **name-text embedding only**. Its graph-text weight is forced to 0, its structural residual is 0, and it has no train edges to propagate from (Q5). So a cold-start case study is really a demonstration of the name-text channel.
- PrimeKG c2 is mostly hierarchical "is-a / part-of" leaves (anatomy, GO, HPO), whose names lexically contain the parent's name. Some of the c2 gain may be lexical matching rather than biomedical reasoning. This is worth saying in the write-up.

### Gaps
- Per-triple c2 ranks are not stored, so it is unknown which of the 12 PrimeKG drug–disease c2 triples FL++ actually gets right.

## Q4. Stored ranks / top-k, available checkpoints, minimal case-study code, run time

### Takeaway
`evaluate.py` computes a per-query rank array but saves only aggregate metrics. No script prints top-k entities. However, **`best.pt` checkpoints exist** for the main configs: Kegg50k best_full1vsall (3 encoders × 3 seeds), PrimeKG best_iter1b600 (3 encoders, seed 42), SuppKG alt-gate_hybrid_iter1b600 (3 × 3), and for Hetionet the near-equivalent alt-gate_hybrid_iter1b600 (3 × 3). A case study is therefore an inference script of about 40 lines with no training. If retraining were still wanted, one run takes about 24 s (Kegg), 156 s (Hetionet), 226 s (SuppKG) or 684 s (PrimeKG) on GPU.

### Cited Findings
- `full_ranks()` returns `out`, a numpy array of 1-indexed filtered ranks of size [2E] (head queries, then tail queries). `evaluate()` reduces it to MR/MRR/H@k per slice and degree group only. — [FLP/evaluate.py L113-190, L247-273](FLP/evaluate.py)
- `test_results.json` and `results.csv` hold aggregate rows only: protocol, slice, n_edges, MRR, H@k, MRR_deg_*, gamma_*, beta_*, elapsed_time, run_dir. There are no per-query ranks and no predictions. — [FLP/train.py L1250-1271](FLP/train.py); [FLP/results/results.csv](FLP/results/results.csv)
- No top-k prediction script exists. A grep for top-k / argsort across fuselinker_plus finds nothing relevant; it only matches the PPR utilities in `task_degree_edge/model_base4.py`. — [FLP/](FLP/)
- The checkpoint format is `{"stage","state_dict","iteration","valid_mrr","args"}`. It is saved at the best valid iteration of Stage 2 full-1vsall, and that same state is reloaded for the test evaluation. — [FLP/train.py L1092-1113](FLP/train.py)
- Checkpoint contents, verified on CPU:
  - `kegg50k/best_pubmedbert_rich/seed42_full1vsall/best.pt`: stage2, iteration 168, valid MRR 0.478, args.config "best", run_suffix "_full1vsall". The state dict includes relation_weights [9,384], graphtext_table [16201,768], name_table, projectors, gated_fusion, rgcn, branch_gate, struct_emb, has_deg and deg_conf.
  - `suppkg_v1/alt-gate_hybrid_pubmedbert_rich/seed42_iter1b600/best.pt`: stage2, iteration 792, valid MRR 0.0644.

  — [FLP/runs/](FLP/runs/)
- Checkpoint sizes: PrimeKG `best_{pubmedbert,bert,flant5}_rich/seed42_iter1b600/best.pt` is about 1.0 GB each. Kegg is 133 MB, SuppKG 308 MB and Hetionet 162 MB. `hetionet_aligned/best_*_rich/*` has **no** best.pt (only train.log and test_results.json). Hetionet `alt-gate_hybrid_iter1b600` has c4 MRR 0.0527 (PubMedBERT) / 0.0573 (BERT) / 0.0544 (FLAN-T5) vs best_iter1b600 0.0555 / 0.0578 / 0.0563. — [FLP/runs/](FLP/runs/); [FLP/results/results.csv](FLP/results/results.csv)
- KLaR checkpoints (`best_model.pt`) also exist for every dataset and encoder: Kegg (top level of `klar/output`), Hetionet, SuppKG, and PrimeKG (seed 42). So a head-to-head FL++ vs KLaR ranking is possible without retraining. — [KLAR/](KLAR/)
- The building blocks for the minimal code already exist:
  - `fdata.load_kg(data)`, `fdata.load_graphtext_embedding(...)` and `fdata.load_name_embedding(...)` load the data and embeddings.
  - `build_model(args, kg, graphtext_emb, name_emb)` calls `set_train_degrees`.
  - `EvalContext(kg, device, need_ppr, full_graphtext_emb, oof_tables, need_compact=True, rel_balance_alpha)` builds the graph context.
  - `embed_all(model, args, ctx, device, N)` returns `(h [N,384], gamma [N,384], beta [N,384])`.
  - The score is DistMult: `(emb[q] * w[r]) @ emb.T`.

  — [FLP/train.py L445-537, L1118-1240](FLP/train.py); [FLP/model.py L592-617](FLP/model.py)
- Run times are `elapsed_time` from results.csv, in seconds, measured from `main()` start to the end of the test evaluation:
  - Kegg50k best_full1vsall: 23.5–24.0 s. The train.log timestamps agree: about 26–33 s between consecutive seeds.
  - Hetionet best_iter1b600: 153–156 s.
  - SuppKG alt-gate_hybrid_iter1b600: 211–226 s.
  - PrimeKG best_iter1b600: 683–688 s.
  - KLaR PrimeKG: about 980 s.

  — [FLP/results/results.csv](FLP/results/results.csv); [KLAR/primekg/results_primekg_pubmedbert.json](KLAR/primekg/results_primekg_pubmedbert.json)

### Inferences
- Minimal inference recipe (unverified, not run):
  1. Load the checkpoint: `ckpt = torch.load(best.pt)` and `args = Namespace(**ckpt['args'])`.
  2. Load the KG and embeddings with `kg = load_kg(...)` and the full graph-text and name embeddings.
  3. Rebuild the model: `model = build_model(...)`, then `load_state_dict(ckpt['state_dict'])`.
  4. Build the graph context: `ctx = EvalContext(..., oof_tables=None, need_compact=True)`.
  5. Embed all nodes: `emb, gamma, beta = embed_all(...)`.
  6. Score every candidate drug for (?, indication, AD): `scores = (emb[AD] * w[r_ind]) @ emb.T`. AD is the tail, so this is a head query.
  7. Mask train and valid positives and restrict candidates to Drug-type nodes using `fp_names_rich.json` type.
  8. Report the top-k with names, plus the rank of each held-out test drug.

  The `oof_tables=None` choice in step 4 avoids the table switch in `embed_all`, because the checkpoint already holds a graph-text table.
- The same script can save per-query `full_ranks` output, which is what per-relation tables need (Q6).
- PrimeKG needs GPU memory similar to the original evaluation, which ran on the 24 GB card. Kegg, Hetionet and SuppKG are small.

### Gaps
- Not verified: whether the reloaded checkpoint reproduces the logged test MRR exactly. Mismatches could come from DGL/compact-graph build determinism, or from SuppKG's checkpoint args lacking `use_deg_gate` (the code defaults it to 1).
- The SuppKG `seed42_iter1b600/train.log` contains two appended runs. Only the second, full-1vsall one matches `best.pt` (iteration 792, valid MRR 0.0644), but this is inferred from matching numbers.

## Q5. Interpretable signals: input gate γ, branch gate β, PPR

### Takeaway
γ (graph-text vs name-text, per node and dimension) and β (PPR vs RGCN branch, per node and dimension) are both returned by `embed_all` and can be shown per node. However, γ for an unseen node is **forced to 0 by design**, so "γ for cold-start vs hub" is a tautology for unseen nodes; it is only informative across seen nodes. β barely changes with degree (for example, PrimeKG 0.84 / 0.83 / 0.80). PPR is a fixed APPNP propagation with no learned per-neighbour weights.

### Cited Findings
- Gated fusion: `gamma = sigmoid(W[g; t] + b)` and `z = gamma * g~ + (1 - gamma) * t~`, with W and b initialised to zero (γ = 0.5 at start). g is the graph-text projection and t is the name-text projection. — [FLP/model.py L190-202](FLP/model.py)
- In full-1vsall mode (all main configs), `gamma_eff = gamma * has_deg` ("Degree-0 nodes … force gamma_eff = 0"). The input is `z = (gamma_eff·g~ + (1 - gamma_eff)·t~)·scale + struct_emb·deg_conf`, and deg_conf is 0 for degree-0 nodes. There is also a separate `z_cold = t_unit` used for the cold-start loss. — [FLP/model.py L341-353, L455-470](FLP/model.py)
- Branch gate: `beta = sigmoid(branch_gate([h_ppr; h_rgcn]))` and `h = beta·h_ppr + (1 - beta)·h_rgcn`, followed by the residual and out_norm. — [FLP/model.py L488-498, L421-428](FLP/model.py)
- PPR is `appnp_propagate`: Z^{k+1} = (1-α)ÂZ^k + αx with α = 0.15 and k = 10, over the train-graph adjacency (`fdata.PPRAdjacency`). — [FLP/model.py L205-210](FLP/model.py); [FLP/train.py L497-499](FLP/train.py)
- Per-node γ and β are returned by `embed_all`. Their means per degree group are logged by `gamma_by_degree` / `beta_by_degree`. — [FLP/train.py L525-537](FLP/train.py); [FLP/evaluate.py L325-362](FLP/evaluate.py)
- Logged mean γ by train-degree group (≤2 / 3–10 / >10) for the main configs:

  | Dataset | Encoder (seeds) | γ ≤2 | γ 3–10 | γ >10 | β ≤2 | β 3–10 | β >10 |
  |---|---|---|---|---|---|---|---|
  | Kegg50k | PubMedBERT (3 seeds) | 0.678 | 0.628 | 0.544 | 0.832 | 0.826 | 0.804 |
  | Hetionet | PubMedBERT | 0.743 | 0.856 | 0.824 | 0.554 | 0.542 | 0.557 |
  | SuppKG | PubMedBERT | 0.800 | 0.938 | 0.861 | 0.589 | 0.559 | 0.593 |
  | PrimeKG | PubMedBERT (seed 42) | 0.624 | 0.679 | 0.606 | 0.843 | 0.830 | 0.800 |

  — [FLP/results/results.csv](FLP/results/results.csv)
- The ≤2 group includes degree-0 nodes, whose γ is 0 by construction. This pulls the ≤2 mean down. — [FLP/evaluate.py L22-32, L325-341](FLP/evaluate.py)

### Inferences
- A meaningful γ figure would cover seen nodes only, for example a histogram of per-node mean γ against log train degree. On Kegg, γ falls as degree rises (hubs lean more on name text). On Hetionet and SuppKG, γ is highest for mid-degree nodes. For unseen nodes, it is better to say in words that the model uses only name text.
- β is nearly flat across degree groups and sits around 0.8 on PrimeKG and Kegg, i.e. weighted toward PPR. A per-node β heat-strip for the case-study nodes (AD, the top predicted drugs) is possible but probably not very revealing.
- "Explanation by paths" is not supported. Neither PPR nor RGCN exposes attention or neighbour weights. A path-style explanation would need post-hoc work, such as listing shared train neighbours of AD and each predicted drug, or using the `neighbor_ids` segments in `fp_texts_rich_full.jsonl`, which show the graph-text context the encoder saw.

### Gaps
- Per-node γ and β for AD and the candidate drugs are not stored. Getting them needs one `embed_all` pass from a checkpoint.

## Q6. Per-relation / per-degree results showing where FL++ beats KLaR

### Takeaway
**No per-relation results exist anywhere**, for FL++ or for KLaR. Per-degree results exist for FL++ on all datasets but for KLaR only on PrimeKG. There, FL++ wins most in c2 (0.141 vs 0.011) and in the low-degree buckets. For c4, the margin is ×9–14 for answer degree ≤2 (0.035 vs 0.003) and ×10 for 3–10 (0.071 vs 0.007).

### Cited Findings
- `results.csv` columns: slice, MRR, H@k and MRR/H1 by answer-degree group (le2, 3_10, gt10), plus γ and β by degree. There is no relation column. KLaR outputs hold seed summaries (Kegg/Hetionet/SuppKG `Test-mrr`), slice summaries (Hetionet/SuppKG `*_slices.json`) and PrimeKG `test_rows` with degree groups. — [FLP/results/results.csv](FLP/results/results.csv); [KLAR/](KLAR/)
- PrimeKG full filtered c4, PubMedBERT, seed 42 on the 50k subset:

  | Metric | FL++ | KLaR |
  |---|---|---|
  | MRR | 0.1958 | 0.1273 |
  | H@10 | 0.2856 | 0.2244 |
  | MRR answer deg ≤2 | 0.0349 | 0.0026 |
  | MRR answer deg 3–10 | 0.0714 | 0.0071 |
  | MRR answer deg >10 | 0.2017 | 0.1325 |

  Query counts per bucket: 1,552 / 2,527 / 95,921. — [FLP/results/results.csv](FLP/results/results.csv); [KLAR/primekg/results_primekg_all.json](KLAR/primekg/results_primekg_all.json)
- PrimeKG c2 MRR is 0.1407 for FL++ vs 0.0105 for KLaR (PubMedBERT). Across encoders, FL++ is 0.108–0.141 and KLaR 0.004–0.011. — [plan/ket_qua_primekg_fuselinker_plus_vs_klar.md L104](/home/anhlq/Documents/2026-ltt/plan/ket_qua_primekg_fuselinker_plus_vs_klar.md)
- SuppKG c2: FL++ 0.0624 vs KLaR 0.0243. Hetionet c2: FL++ 0.0952 vs KLaR 0.0409. The overall c4 numbers are much closer: SuppKG 0.063 vs 0.050 and Hetionet 0.053–0.058 vs 0.049. Popularity baselines are 0.061 and 0.037 (project memory). — [FLP/results/results.csv](FLP/results/results.csv); [KLAR/*/results_*_slices.json](KLAR/)

### Inferences
- Choosing the relation for the case study needs new per-relation numbers. The cheapest route is an inference script over the existing FL++ and KLaR checkpoints that keeps the `full_ranks` arrays and groups them by `triples[:,1]`. On PrimeKG, the 50k subset gives enough support for indication (124), contraindication (404) and drug_protein, but off-label use (24) is thin.
- Based on the available evidence, PrimeKG is the dataset where FL++ clearly beats KLaR and the popularity baseline, especially on low-degree and one-unseen queries. SuppKG overall is at the popularity level (0.063 vs 0.061), so a SuppKG case study should be framed qualitatively: literature-backed recovery plus cold-start. It should not be presented as evidence of superiority.

### Gaps
- No per-relation MRR is available for either model. The PrimeKG popularity baseline was OOM-killed and is still missing (project memory).
- PrimeKG FL++ and KLaR results are single-seed on a 50k test subset.
