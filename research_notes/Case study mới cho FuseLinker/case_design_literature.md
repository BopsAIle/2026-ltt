# Case-study and analysis designs for text+graph KG link prediction that survive a modest margin over trivial baselines (for FuseLinker++)

Scope note (2026-12-02). This note extends `research_notes/Case study cho FuseLinker/case_study_methodology.md` and `cold_start_and_supplements.md`, and the memory list of papers already read (DrKGC, LLaDR, BioBLP, Nadkarni, Bonner, TxGNN, Xu IJCAI 2017, BioMedKG). Findings that appear in those notes are not repeated: the TxGNN 2/10 post-cutoff result, ADInt's post-2020 trials, Rephetio, KG-Predict, the 2026 leakage benchmark, and PrimeKG-Plus. They are referred to only by name.

New sources read this session:
- Full text or HTML: Mayers et al. 2019 (time-resolved SemMedDB), Sakai et al. 2023 (shuffled-name "virtual world"), TextDDI (EMNLP 2023), DDI-Ben (2024/25), Shomer et al. (KDD 2025, PPR shortcut).
- Abstract only: ColdDDI (2026). The PDF could not be parsed locally (no PDF tool installed).
- Search snippets only: Sosa et al. 2020, SKG-KGC, FactNet, KG-CF, PROBE, Mohamed et al. UAI 2020, Rossi 2021, Ott 2024, Meilicke KR 2026, Kelpie, Crichton 2018.

Glossary for a non-biomedical reader:
- **Indication:** a disease a drug is approved to treat.
- **DDI:** drug–drug interaction, i.e. two drugs that interfere when taken together.
- **Mediator:** a shared enzyme, transporter or protein target that explains why two drugs interact. A common example is CYP3A4, a liver enzyme.
- **SemMedDB / SemRep:** facts extracted automatically from PubMed abstracts.

---

## Q1. Time-split / prospective validation: who trained on an old snapshot and validated on later facts, and what did they find?

### Takeaway
Time-split validation consistently gives much lower numbers than random splits. Mayers et al. report AUROC 0.95 under cross-validation but about 0.80 at best under a time split, and around 0.70 more than 5 years ahead. Reviewers therefore accept modest time-split numbers as honest. However, almost no time-split paper compares against a popularity or degree baseline. That omission is a gap FL++ can fill cheaply.

### Cited Findings
- **Mayers, Li, Queralt-Rosinach, Su (BMC Bioinformatics 2019), "Time-resolved evaluation of compound repositioning predictions on a text-mined knowledge network."**
  - Snapshots were built from SemMedDB every 5 years from 1950. An edge was included only if its earliest supporting PMID was on or before the snapshot year.
  - The gold standard was DrugCentral indications dated by first approval year.
  - Training used indications approved up to the snapshot year; testing used those approved later. Negatives were sampled 10:1, and test pairs whose drug or disease was disconnected in that snapshot were dropped.
  — [PMC6907279](https://pmc.ncbi.nlm.nih.gov/articles/PMC6907279/)
- **Mayers et al., results.**
  - Cross-validation gave AUROC 0.95 and AUPRC 0.74. The time-resolved peak was AUROC 0.797 according to the abstract, but 0.822 in the Results section (an inconsistency in the source); peak AUPRC was 0.492 for the 1987 network.
  - Prediction stays useful for indications approved up to about 5 years after the snapshot. Beyond that it falls to roughly AUROC 0.70 and AUPRC 0.15.
  - Results are grouped by "years between network and approval" (−20 to +20). This grouping is the paper's key presentation device.
  — [PMC6907279](https://pmc.ncbi.nlm.nih.gov/articles/PMC6907279/)
- **Mayers et al., degree and baselines.**
  - High-degree nodes failed. Cysteine's degree was 2–3 orders of magnitude above average, which zeroed out its degree-weighted path features. The 100 highest-degree nodes were removed in preprocessing.
  - The paper reports no random, degree or popularity baseline; comparisons are only against cross-validation.
  — [PMC6907279](https://pmc.ncbi.nlm.nih.gov/articles/PMC6907279/)
- **Sosa et al. 2020 (PSB).** A literature-derived KG (GNBR; 63,252 nodes, 583,685 edges; Orphanet rare diseases) with uncertainty-aware embeddings. It reports AUROC 0.89 on known indications and checks novel hypotheses against external literature and protein networks. The search found no time-slice design in this paper, so the brief's "Sosa time-sliced" attribution appears to be wrong — [PubMed 31797619](https://pubmed.ncbi.nlm.nih.gov/31797619/); [PMC6937428](https://pmc.ncbi.nlm.nih.gov/articles/PMC6937428/)
- **Crichton et al. 2018 (BMC Bioinformatics, "Neural networks for link prediction in realistic biomedical graphs").** Evaluated on random and time-sliced biomedical graphs. Simple baselines such as Common Neighbours were "a justifiable choice" in the smallest graph and in graphs with about 14% disconnected nodes. This precedent supports reporting trivial heuristics next to the model under a time split — [PMC5963080](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5963080/) (search snippet)
- **OpenBioLink.** Supports a time-based split (`openbiolink split time`). Its original random-split baseline was weak: best Hits@10 = 7.5% overall, from TransE. No published time-split numbers were found — [GitHub](https://github.com/openbiolink/openbiolink); [arXiv 1912.04616](https://arxiv.org/abs/1912.04616v1) (snippet)
- **TextDDI.** Splits drugs into train, validation and test in chronological order of development, so test drugs are "newer" drugs. This is a lightweight time-split at the entity level (see Q5) — [arXiv 2403.08377](https://arxiv.org/html/2403.08377v1)
- **DDI-Ben.** Notes that DrugBank and TWOSIDES lack approval dates. It therefore simulates time with a chemical-similarity cluster split, which it reports as the most consistent with an approval-time split among eight strategies — [arXiv 2410.18583](https://arxiv.org/html/2410.18583v5)

### Inferences
- **Presentation to copy from Mayers.** Group the time-split hits by "years after the KG snapshot", not as a single number. A reader then sees that the decline is expected and that the model still beats chance in the near term.
- **Cheapest FL++ time split:** SuppKG v2 minus v1 (described in the earlier notes). Score new v2 edges among existing nodes and new v2 nodes with FL++, KLaR, popularity and a PPR heuristic. No retraining is needed: v2-only nodes enter as cold-start nodes through their name or profile embedding. The comparison against popularity would be novel, since Mayers and OpenBioLink both omit trivial baselines.
- **PrimeKG prospective check:** the post-2021 approved drugs absent from PrimeKG (PrimeKG-Plus list, earlier note) as new query nodes. Here FL++'s strength, a new node as the query and a well-connected answer, matches the realistic deployment scenario exactly.

### Gaps
- I found no "time-sliced Hetionet" study with hit rates. The Hetionet lineage (SPOKE) is not timestamped per edge in any source I found.
- Numerical time-split results for OpenBioLink and the Crichton 2018 tables were not retrieved.
- No time-split KG paper was found that reports a popularity baseline. This rests on absence in the sources searched, not on a systematic review.

---

## Q2. Inductive / emerging-entity designs in text-based KGC, and text or field ablations that test leakage

### Takeaway
Generic inductive text-KGC papers (BLP, StATIK, SimKGC, InGram, ULTRA) present new entities almost only through aggregate tables. The designs that actually isolate what the text contributes are:
- **input-granularity ablations:** ID only, then name only, then truncated description, then full description (TextDDI, SKG-KGC);
- **masked-description leakage controls** (FactNet);
- **excluding fields that would leak the answer** (TextDDI drops the DrugBank "Drug Interaction" section).

These map directly onto FL++'s profile-leak problem: DrugBank indication text in drug profiles.

### Cited Findings
- **TextDDI ablation ladder on DrugBank zero-shot DDI (F1 / Acc / Kappa).**

  | Input | F1 | Acc | Kappa |
  |---|---|---|---|
  | Drug ID | 21.1 | 46.9 | 35.3 |
  | Drug name only | 42.1 | 62.1 | 54.5 |
  | Truncated description | 48.0 | 65.8 | 58.6 |
  | Full model | 52.5 | 67.3 | 60.5 |
  | Best KG baseline (Decagon) | 32.9 | 53.4 | 43.4 |

  Most of the gain over KG baselines comes from the name alone. That makes the ladder a clean way to separate "the LLM knows this drug by name" from "the description adds information." The "Drug Interaction" section was excluded "to prevent information leakage." No field-level ablation was reported — [arXiv 2403.08377](https://arxiv.org/html/2403.08377v1)
- **SKG-KGC (text-based KGC).** Removing entity names lowered MRR from 72.2 to 65.3; removing entity descriptions lowered it to 41.5 — [arXiv 2405.06696](https://arxiv.org/pdf/2405.06696) (search snippet; dataset not confirmed)
- **FactNet (2026).** In its leakage-controlled setting, text-aware models get masked descriptions at evaluation, "to prevent trivial completion by directly reading a value associated with the queried predicate." An ablation with unmasked descriptions measures how much the masking matters — [arXiv 2602.03417](https://arxiv.org/pdf/2602.03417) (snippet)
- **Sakai et al. 2023: how often the answer is written in the query's own description.**

  | Dataset | Target entity appears in the query entity's description |
  |---|---|
  | WN18RR | 15.06% |
  | FB15k-237 | 5.92% |
  | Wikidata5m | 4.58% |

  This is a simple, reportable leakage statistic: the fraction of test triples whose answer string appears in the query's text — [arXiv 2311.09109](https://arxiv.org/html/2311.09109v2)
- **Nadkarni et al. (already read).** NN-ComplEx borrows the embedding of the text-nearest neighbour. It is a baseline reviewers will expect for a new entity (see the earlier note).
- **BLP (Daza et al. 2021), StATIK, GraIL, NodePiece.** These report entity-disjoint benchmark tables only (earlier note). No qualitative single-entity case study was found in this session.

### Inferences
- **FL++ "profile-field ablation".** This is cheap inference: re-embed the profile without a field, with no retraining.
  1. For each drug in PrimeKG or Hetionet, rebuild the intrinsic profile with the indication, pharmacodynamics and "used to treat" sentences removed.
  2. Re-embed with the same frozen LLM encoder and swap the new embedding in at inference.
  3. Report MRR on the drug→disease relations before and after.

  A large drop localised to treats/indication edges would confirm leakage. A small drop shows the gain is not a lookup. Also report the Sakai-style statistic: the share of test triples whose answer name appears verbatim in the query's profile text.
- **TextDDI-style ladder for FL++ cold-start queries.** Compare four inputs for the new node:
  - zero or mean embedding (equivalent to "ID only");
  - name-only embedding;
  - profile without leaky fields;
  - full profile plus verbalised neighbourhood.

  This ladder is the most direct answer to "what does the text buy?" on the one-unseen-endpoint subset.

### Gaps
- I did not verify whether InGram, ULTRA, KEPLER, LMKE or iHT include any single-entity qualitative case study. None surfaced in searches.
- SKG-KGC's and FactNet's exact datasets and tables were not read, only snippets.

---

## Q3. Mechanism / interpretability case studies for embedding models without path explanations

### Takeaway
Three families exist:
- **training-fact attribution:** Kelpie finds the minimal training facts that are necessary or sufficient for a prediction;
- **intervention or masking on the supposed mechanism:** ColdDDI masks the shared enzyme or target and checks whether the prediction changes;
- **text-span highlighting:** LLaDR (earlier note) and TextDDI's selected-sentence case table.

Intervention designs are the most convincing, because they test causally whether the model uses the evidence a human would cite. Span highlighting is the weakest.

### Cited Findings
- **Kelpie (Rossi, Firmani, Merialdo, Teofili; SIGMOD 2022).**
  - Explains an embedding-based link prediction by finding the subset of training facts that enabled it. A "necessary" explanation is the minimal set whose removal breaks the prediction; a "sufficient" explanation is the minimal set that transfers the prediction when added to other entities.
  - Model-agnostic. It was tested on ComplEx, ConvE and TransE (WN18, FB15k-237, YAGO3-10), and a SIGMOD reproducibility report reproduced most claims.
  — [VLDB demo](https://www.vldb.org/pvldb/vol15/p3566-rossi.pdf); [Rossi 2022 PDF](https://iris.uniroma1.it/bitstream/11573/1640602/4/Rossi_Explaining-link-prediction_2022.pdf); [repro report](https://www.reproducibility.sigmodconf.hosting.acm.org/rep_rep/2022/Kondylakis-SIGMODReproReport20.pdf)
  - A related post-hoc method, ExamplE, finds influential training triples without retraining (same search; details not read).
- **ColdDDI (2026; DrugBank 5.1.13; 1,900 drugs; 565,731 positive pairs).**
  - Each interaction is annotated with whether the KG has a shared enzyme, transporter or target that could mediate it. Models are probed with masking, drug replacement and "channel-sensitivity" metrics.
  - In the both-unseen split, a fine-tuned 1B LLM recovers 89–93% of mediator-available interactions but only 40–62% of those without a mediator.
  - Several KG-augmented baselines "barely change" when the shared mediator is masked or disrupted, i.e. they do not use that evidence, whereas fine-tuned LLMs respond strongly.
  — [arXiv 2610.05590](https://arxiv.org/abs/2610.05590) (abstract only)
- **TextDDI.** Its case table (Table 3, Appendix G) contrasts random prompts with selector-chosen sentences. The selected sentences mention mechanisms (anticholinergic and muscarinic activity) that match the predicted interaction. This is qualitative, with no counterfactual — [arXiv 2403.08377](https://arxiv.org/html/2403.08377v1)

### Inferences
- **FL++ has no path explainer. Two cheap substitutes:**
  - **(a) Graph-channel intervention, ColdDDI-style.** For a hit, delete the bridging edges at inference (e.g., the shared CYP gene between a supplement and a drug), recompute the verbalised-neighbourhood text and the PPR/R-GCN input, and report the rank change. A large rank drop shows the model uses the mechanism. No drop means the hit came from the text profile or from popularity.
  - **(b) Text-channel intervention.** Swap in a counterfactual profile and report the rank change, as in Q2.

  Together, (a) and (b) give a "which channel carried this prediction" decomposition per case. This is stronger than LLaDR's span highlighting.
- **Kelpie** needs post-training a mimic embedding for the explained entity. It is cheap per entity but non-trivial to adapt to FL++'s R-GCN+text encoder. Treat it as optional.

### Gaps
- I found no paper applying integrated gradients or other token attribution to the text input of a KGC model. Searches did not surface one. LLaDR's highlighting is not gradient-based.
- ColdDDI's full tables (one-unseen split, per-model masking deltas) were not readable: the PDF could not be parsed locally.

---

## Q4. Negative-control and robustness designs: shuffled or masked names, popularity-matched or degree-stratified evaluation, shortcut heuristics

### Takeaway
The literature offers four reusable controls. Each maps onto an FL++ weakness.
1. **Derangement of names or descriptions across entities** (Sakai 2023), or anonymised names (KG-CF). This separates pre-trained knowledge from inference.
2. **Popularity-weighted or popularity-stratified metrics** (Mohamed et al. UAI 2020; PROBE 2025; Rossi 2021 degree analysis).
3. **Non-learnable shortcut baselines:**
   - personalized PageRank (Shomer et al., KDD 2025);
   - a rule that ranks type-valid entities first (Ott et al. 2024);
   - length-2 rules (Meilicke et al., KR 2026);
   - Common Neighbours (Crichton 2018).
4. **Mediator masking** (ColdDDI, Q3).

### Cited Findings
- **Sakai et al. (arXiv 2311.09109), "virtual world" setting.**
  - Entity names and descriptions are permuted with a derangement, so no entity keeps its own name. Relation names are permuted via a Hopcroft-Karp bipartite derangement. Mentions inside descriptions are rewritten with Trie search so the graph structure is unchanged.
  - Variants: anonymised entities (random strings), inconsistent descriptions (descriptions shuffled separately from names), and fully anonymised.
  - Datasets: WN18RR, FB15k-237, Wikidata5m. Models: SimKGC, kNN-KGE, KGT5, GenKGC.
  - Conclusion: PLMs bring some inference ability from pre-training but lean heavily on entity and relation text. Without pre-trained weights, PLM-KGC is at or below TransE.
  - Numbers are mostly in figures. One example: kNN-KGE on fully anonymised WN18RR has Hits@10 0.426 ± 0.001.
  — [arXiv 2311.09109](https://arxiv.org/html/2311.09109v2)
- **KG-CF.** Replaces entity names in path trajectories with anonymous labels while keeping relations, "to detect data leakage", i.e. whether the LM's internal knowledge gives an unfair advantage — [arXiv 2501.02711](https://arxiv.org/pdf/2501.02711) (snippet)
- **Shomer, Revolinsky, Tang (KDD 2025), "Towards Better Benchmark Datasets for Inductive KGC."**
  - The PPR baseline is non-learnable: undirected graph, inverse edges, every weight 1 (so relation types are ignored), and candidates ranked by PPR score from the query entity.
  - On older inductive splits, PPR is only about 25–29% below supervised SOTA (Hits@10 on WN v1: PPR 77.1 vs NBFNet 82.6). On transductive FB15k-237 it scores only 2.7 vs 66.6.
  - The authors attribute the shortcut to split construction, which widens the shortest-path gap between positives and negatives.
  - On new partition-based splits, neural methods lose 40.6% on average on WN18RR (E). Hetionet is one of the new datasets.
  — [ar5iv 2406.11898](https://ar5iv.labs.arxiv.org/html/2406.11898)
- **Ott, Meilicke, Stuckenschmidt (arXiv 2409.20130).** The inductive ranking protocol is flawed: a simple rule-based baseline that ranks entities by whether their type is valid reaches SOTA — [arXiv 2409.20130](https://arxiv.org/pdf/2409.20130) (snippet). **Meilicke et al. (KR 2026).** AnyBURL restricted to length-2 rules, with no multi-step paths, is a strong inductive baseline that exposes benchmark construction biases — [KR 2026](https://proceedings.kr.org/2026/97/) (snippet)
- **Popularity-aware evaluation.**
  - Mohamed et al. (UAI 2020): "many facts are about few popular entities", and standard metrics do not correct for this; the paper proposes a popularity-agnostic metric — [UAI 2020](https://auai.org/uai2020/proceedings/440_main_paper.pdf) (snippet)
  - PROBE (2025) and a 2026 generalised rank-based evaluation down-weight predictions whose answer is popular in training. Both tested models show much higher accuracy on popular entities — [arXiv 2512.06296](https://arxiv.org/pdf/2512.06296); [arXiv 2606.08921](https://arxiv.org/html/2606.08921) (snippets)
- **Rossi et al. (TKDD 2021).** Compared 18 embedding methods plus a rule-based baseline, and argued that aggregate metrics are dominated by over-represented entities. Higher-degree entities are learned substantially better, for TransE and DistMult on all datasets. That last claim comes via a 2024 survey and may originate in Rossi 2020 — [arXiv 2002.00819](https://arxiv.org/abs/2002.00819); [survey 2412.10092](https://arxiv.org/html/2412.10092v1)

### Inferences
- **FL++ uses PPR internally, so a reviewer aware of Shomer et al. will ask whether a relation-agnostic PPR heuristic matches it.** Running that heuristic (pure PPR from the query, restricted to type-valid candidates) and the type-valid popularity baseline costs no training. Report them next to FL++ in every case-study table. On the new-query subset, PPR from a sparse new node should do poorly, which would strengthen FL++'s claim.
- **Derangement control for FL++, inference-time only.**
  1. Permute intrinsic-profile embeddings among nodes of the same type, so drug profiles go to other drugs.
  2. Re-score the one-unseen-endpoint subset.

  If MRR collapses toward popularity, the text is being used in an entity-specific way. If it barely moves, the "text benefit" is really a type prior. Run it separately for the profile and verbalised-neighbourhood channels.
- **Popularity-stratified paired reporting.** Bin test triples by the answer's training degree. Within each bin, report FL++ minus popularity and FL++ minus KLaR, with a paired Wilcoxon test or bootstrap CI. This turns "ties popularity in aggregate" into "wins on low-popularity answers or new queries, ties on hub answers."

### Gaps
- I found no biomedical-KG paper that runs a derangement control on node text. Sakai's work is on general KGs. This is a novelty opportunity, but the claim rests on absence in the searches.
- Exact Hits@10 under shuffling for SimKGC (Sakai, figures only) and PROBE's numbers were not extracted.

---

## Q5. DDI / herb–drug interaction prediction for new drugs using text

### Takeaway
New-drug DDI is the most mature "text helps cold-start" testbed. TextDDI, DDI-Ben and ColdDDI each use a held-out set of new drugs described only by text, and each finds text/LLM methods most robust. The honest designs:
- exclude interaction text from descriptions;
- separate one-new-drug (S1) from two-new-drugs (S2);
- stratify by whether a mechanistic mediator exists.

This maps to SuppKG INTERACTS_WITH (supplement–drug) and to Hetionet/PrimeKG drug–gene–drug paths.

### Cited Findings
- **TextDDI (Zhu et al., EMNLP 2023).**
  - Data: DrugBank (1,710 drugs, 86 types; 129,522 / 29,402 / 26,240 train/valid/test pairs) and TWOSIDES (604 drugs, 200 types).
  - Drugs are split chronologically. Training pairs contain only training drugs; test pairs involve at least one test drug.
  - Text comes from DrugBank Background, Indications and Mechanism, with the Drug Interaction section excluded.
  - On DrugBank zero-shot, TextDDI reaches F1 52.5 vs Decagon 32.9, KGNN 28.9 and SumGNN 29.1. On TWOSIDES, accuracy is 80.3 vs 75.9 (Decagon). Few-shot (1/3/5 known interactions per new drug) is shown only in a figure.
  — [arXiv 2403.08377](https://arxiv.org/html/2403.08377v1); [ACL Anthology](https://aclanthology.org/2023.emnlp-main.918)
- **DDI-Ben (2024/25; listed as Bioinformatics).**
  - Settings: S1 = known drug with a new drug; S2 = two new drugs. The cluster split (Tanimoto threshold γ₀) controls the size of the distribution shift.
  - Ten methods were tested. DrugBank F1, from no shift to shift:

    | Method | No shift | Shift |
    |---|---|---|
    | EmerGNN | 39.7 | 18.6 |
    | SSI-DDI | 34.8 | 12.8 |
    | TextDDI | 37.5 | 23.8 |
    | DDI-GPT | 38.0 | 24.0 |

  - LLM-based methods were most robust under shift (first on DrugBank and TWOSIDES). The authors credit pharmacological knowledge in drug text, especially for long-tail interaction types.
  — [arXiv 2410.18583](https://arxiv.org/html/2410.18583v5)
- **ColdDDI (2026).** Zero, one and two unseen drugs; mediator-availability stratification (89–93% vs 40–62% recovery); mediator masking — see Q3 — [arXiv 2610.05590](https://arxiv.org/abs/2610.05590)
- **Briefings in Bioinformatics 2021 (bbab441).** Reports a DDI method evaluated under both a transductive and an inductive (cold-start) setting on DrugBank. The title was not confirmed from the snippet — [BiB bbab441](https://academic.oup.com/bib/article/23/1/bbab441/6409692)
- **PLOS Comput Biol 2026 Perspective.** Argues that cold-start evaluation should be treated as an "auditable deployment claim" — [EconPapers record](https://econpapers.repec.org/RePEc:plo:pcbi00:1014927) (snippet only; content not read)

### Inferences
- **SuppKG INTERACTS_WITH can mirror ColdDDI cheaply.**
  1. Label each test supplement–drug pair by whether the training graph contains a shared gene or enzyme neighbour (a "mediator").
  2. Report FL++, KLaR and popularity hit rates separately for mediator-present and mediator-absent pairs.
  3. Mask the mediator edge at inference for FL++.

  If FL++'s hits concentrate on mediator-present pairs and drop when the mediator is masked, that is a mechanistic story without a path explainer. Validate the case-level hits (e.g., St John's wort, ginkgo) against the NCCIH/AAFP tables from the earlier note.
- **Leakage hygiene in TextDDI style.** State explicitly which profile fields were excluded, e.g. interactions and indications, matching the relation being predicted.

### Gaps
- The SumGNN/KGNN cold-start numbers outside TextDDI's table, and herb–drug-specific cold-start benchmarks, were not found.
- The DDI-Ben venue (Bioinformatics) comes from a search snippet and was not verified.

---

## Q6. Which designs persuade 2024–2026 bioinformatics reviewers, and which fit FL++?

### Takeaway
Direct evidence about what reviewers want is thin. The trend in 2024–2026 venues points one way, though:
- leakage audits (Bioinformatics 2026 leakage benchmark, earlier note);
- realistic new-entity splits (DDI-Ben, ColdDDI, Shomer KDD 2025);
- "knowledge-use" diagnostics: masking, replacement, derangement.

Top-10 literature lists are no longer enough on their own. For FL++ the best fit is designs where the honest result is a conditional win: wins on new queries, ties on hub answers.

### Cited Findings
- **Venue signals that new-entity splits and use-diagnostics are now expected:**
  - Bioinformatics 2026 leakage benchmark (cold-start splits, external test sets; earlier note);
  - DDI-Ben (realistic distribution shift) — [arXiv 2410.18583](https://arxiv.org/html/2410.18583v5);
  - ColdDDI ("whether models use knowledge, not just whether they can access it") — [arXiv 2610.05590](https://arxiv.org/abs/2610.05590);
  - Shomer et al. (PPR shortcut audit) — [ar5iv 2406.11898](https://ar5iv.labs.arxiv.org/html/2406.11898);
  - PLOS CB 2026 Perspective (cold-start as an auditable claim) — [EconPapers](https://econpapers.repec.org/RePEc:plo:pcbi00:1014927) (snippet).
- **Mayers et al.** showed openly that time-resolved AUROC (~0.80) is far below cross-validation (0.95), and the paper was accepted in BMC Bioinformatics. Honest decline is publishable when framed as realism — [PMC6907279](https://pmc.ncbi.nlm.nih.gov/articles/PMC6907279/)

### Inferences — catalogue of designs (D1–D9) and fit to FL++

**D1. Time-resolved prospective check.**
- Papers: Mayers 2019; TxGNN post-cutoff approvals; ADInt post-2020 trials (earlier notes).
- Measured: AUROC or AUPRC by years-after-snapshot, or k of N later facts in the top x%.
- Leakage and popularity control: later facts are unseen by construction. Popularity was never controlled in these papers.
- Results: 0.95 dropping to ~0.80 (Mayers); 2 of 10 in the top 5% (TxGNN).
- FL++ feasibility: SuppKG v2−v1 or PrimeKG-Plus new drugs; inference only, with ID mapping effort.

**D2. Held-out new entity with text only (zero-shot entity).**
- Papers: TxGNN zero-shot disease; TextDDI chronological drug split; Nadkarni.
- Measured: metrics on the new-entity subset versus structure-only baselines.
- Control: answer-bearing text fields removed (TextDDI drops the interaction section).
- Results: TextDDI F1 52.5 vs 32.9; TxGNN +19% AUPRC.
- FL++ fit: high. This is the verified strength (PrimeKG new-query 0.271 vs pop 0.074 vs KLaR 0.020).

**D3. Input-granularity / profile-field ablation ladder.**
- Papers: TextDDI (ID 21.1, name 42.1, truncated 48.0, full 52.5 F1); SKG-KGC (names 72.2→65.3, descriptions →41.5); FactNet masked descriptions.
- Measured: metric change when a text component is removed.
- Control: directly tests leakage.
- FL++ feasibility: re-embed profiles without leaky fields; inference only.

**D4. Derangement / anonymisation negative control.**
- Papers: Sakai 2023; KG-CF; ColdDDI drug replacement.
- Measured: performance when each entity gets another entity's text.
- Control: separates entity-specific text knowledge from type priors and memorisation.
- FL++ feasibility: permute same-type profile embeddings at inference.

**D5. Popularity- or degree-stratified paired evaluation.**
- Papers: Mohamed UAI 2020; PROBE 2025; Rossi 2021; BioBLP; Bonner.
- Measured: per-bin metric, popularity-weighted MRR, paired tests.
- Control: popularity is controlled directly.
- FL++ feasibility: already partly done (c2 answer-seen split); add a degree-binned paired bootstrap.

**D6. Shortcut-heuristic baselines.**
- Papers: Shomer KDD 2025 (PPR); Ott 2024 (type-validity rule); Meilicke KR 2026 (length-2 rules); Crichton 2018 (Common Neighbours).
- Measured: heuristic versus model on the same split.
- Control: exposes split-construction shortcuts.
- FL++ feasibility: trivial to compute. Essential, because FL++ itself uses PPR.

**D7. Mechanism / mediator stratification and masking.**
- Paper: ColdDDI.
- Measured: recall when a mediator is present versus absent, and the change when the mediator is masked.
- Results: 89–93% vs 40–62%; KG baselines insensitive to masking.
- FL++ feasibility: SuppKG INTERACTS_WITH, or Hetionet compound–gene–compound; inference-time edge deletion.

**D8. Training-fact attribution and nearest-neighbour explanation.**
- Papers: Kelpie; Nadkarni's NN-ComplEx; LLaDR spans (earlier note).
- Measured: minimal necessary or sufficient facts; text-nearest neighbours of the new node.
- FL++ feasibility: nearest neighbours in profile space are trivial. Kelpie needs adaptation.

**D9. External real-world validation (EHR, expert panel).**
- Papers: TxGNN, ADInt, Hsieh (earlier notes).
- FL++ feasibility: not available to this user (no EHR access). Listed for completeness only.

**Best 2–3 designs for FL++:**
1. **D2 + D3 + D4 combined as one "new-query" case study.** This is the strongest and is almost free.
   - Take the PrimeKG one-unseen-endpoint, answer-seen subset, plus 3–5 rule-selected new drugs or diseases (e.g., the new nodes with the most held-out partners).
   - Report MRR and Hits@10 for FL++, KLaR, popularity, a PPR heuristic and Nadkarni-style text-NN.
   - Add the FL++ input ladder: no text, name only, profile minus leaky fields, full profile. Add the deranged-profile control.
   - For each showcased node, give its top-10 with ranks of held-out true partners and evidence tiers.

   This directly answers the leak criticism and the popularity criticism together, and no surveyed biomedical paper combines them.
2. **D5 + D6 as the aggregate frame for SuppKG and Hetionet.** Here FL++ ties popularity overall, so the honest claim is conditional. Show degree or popularity bins of the answer and the query, with paired bootstrap CIs, and a PPR heuristic row. The expected message: FL++ adds value where the query is sparse, and does not where hubs dominate.
3. **D7 (or D1) as the "realism" add-on.**
   - D7 on SuppKG INTERACTS_WITH (mediator-present vs absent, mediator masking) gives a mechanism narrative without a path explainer, and pairs with literature-checked herb–drug hits.
   - If ID mapping to SuppKG v2 or PrimeKG-Plus proves cheap, D1 (years-after-snapshot hits vs popularity) is the most reviewer-proof but costs more effort.

### Gaps
- I found no systematic survey of reviewer expectations in Bioinformatics, BiB, JBI, JAMIA, NAR or Nature Comms. The "persuasive" ranking above is inferred from 2024–2026 benchmark papers, not from reviewer guidelines.
- Several sources were seen only as snippets: PROBE, FactNet, SKG-KGC, KG-CF, Ott, Meilicke, the PLOS CB Perspective and the ColdDDI tables. Read the full texts before quoting their exact numbers in a manuscript.
- Integrated-gradients-style token attribution for KGC text inputs was not found. Absence is noted, not proven.
