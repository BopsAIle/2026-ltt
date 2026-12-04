# Alzheimer's disease (AD) drug repurposing evidence base (as of Nov 2026): ground truth for validating KG link predictions

How to read the tags: **[V]** means I checked the fact in a web source during this session (Nov 2026). **[TK]** means it comes from my training knowledge (cutoff mid-2026) and the cited URL is the standard primary source, but I did not re-open it this session. Check [TK] items before you publish them. "Outdated" flags mark items whose status has changed.

Plain-language glossary:
- **Symptomatic drug:** improves memory or behaviour for a while but does not change the disease course. Examples: donepezil, memantine.
- **Disease-modifying therapy (DMT):** slows the underlying biology, for example by removing amyloid. Example: lecanemab.
- **Repurposed drug:** a drug already approved for another disease (diabetes, HIV, cancer, and so on) that is being tested for AD.
- **Phase 1/2/3:** clinical trial stages. Phase 1 checks safety in a few people, Phase 2 is a small efficacy and dose test, and Phase 3 is the large trial needed for approval. A **failed Phase 3** is strong *negative* evidence.

---

## Q1. Approved AD drugs (with approval years)

### Takeaway
Approved AD drugs fall into three groups. The first is four classic symptomatic drugs from 1996–2003: three cholinesterase inhibitors plus memantine. The second is the anti-amyloid antibodies lecanemab (2023) and donanemab (2024); aducanumab was withdrawn in 2024. The third is two drugs approved for agitation in AD dementia: brexpiprazole (2023) and dextromethorphan-bupropion/Auvelity (April 2026, newly verified). All of these should be treated as positive answers ("tier 0"). For a "novel prediction" case study, filter them out, or report them separately as "rediscoveries".

### Cited Findings
| Drug (generic) | Class / mechanism | US FDA status | Tag / source |
|---|---|---|---|
| Tacrine | Cholinesterase inhibitor (AChEI) | Approved 1993; withdrawn ~2013 (liver toxicity). Historical only | [TK] [Drugs.com tacrine](https://www.drugs.com/mtm/tacrine.html) |
| Donepezil (Aricept) | AChEI | Approved 1996 (mild–moderate); severe AD 2006 | [TK] [FDA label via DailyMed](https://dailymed.nlm.nih.gov/dailymed/search.cfm?query=donepezil) |
| Rivastigmine (Exelon; patch 2007) | AChEI + butyrylcholinesterase inhibitor | Approved 2000 | [TK] [DailyMed](https://dailymed.nlm.nih.gov/dailymed/search.cfm?query=rivastigmine) |
| Galantamine (Razadyne) | AChEI + nicotinic modulator | Approved 2001 | [TK] [DailyMed](https://dailymed.nlm.nih.gov/dailymed/search.cfm?query=galantamine) |
| Memantine (Namenda) | NMDA-receptor antagonist | Approved 2003 (moderate–severe) | [TK] [DailyMed](https://dailymed.nlm.nih.gov/dailymed/search.cfm?query=memantine) |
| Memantine + donepezil (Namzaric) | Fixed combination | Approved 2014 | [TK] [DailyMed](https://dailymed.nlm.nih.gov/dailymed/search.cfm?query=namzaric) |
| Aducanumab (Aduhelm) | Anti-amyloid antibody | Accelerated approval June 2021; **discontinued by Biogen in 2024 (OUTDATED as a current drug)** | [TK] [FDA 2021 press release](https://www.fda.gov/news-events/press-announcements/fda-grants-accelerated-approval-alzheimers-drug) |
| Lecanemab (Leqembi) | Anti-amyloid (protofibril) antibody | Accelerated approval Jan 6 2023; traditional approval Jul 6 2023. SC autoinjector "Leqembi Iqlik" for maintenance approved Aug 2025; SC starting dose approved Jul 2026 | [V] [Drugs.com Leqembi history](https://www.drugs.com/history/leqembi.html); [V] [Los Altos Neurology 2026 update](https://losaltosneurology.com/2026/08/09/2026-alzheimers-disease-updates/); [V] [Alz Assoc lecanemab page](https://www.alz.org/alzheimers-dementia/treatments/lecanemab-leqembi). The 2023 dates are [TK] |
| Donanemab (Kisunla) | Anti-amyloid (pyroglutamate Aβ) antibody | Full approval July 2024 | [V] [Los Altos Neurology summer 2026](https://losaltosneurology.com/2026/07/06/summer-2026-alzheimers-disease-updates/) |
| Brexpiprazole (Rexulti) | Atypical antipsychotic | Approved May 2023 for **agitation associated with AD dementia** (first drug for this indication) | [TK] [FDA press release](https://www.fda.gov/news-events/press-announcements/fda-approves-first-drug-treat-agitation-symptoms-associated-dementia-due-alzheimers-disease) |
| Dextromethorphan + bupropion (Auvelity) | NMDA antagonist/sigma-1 agonist + CYP2D6 inhibitor | First approved 2022 for depression; **approved Apr 30 2026 for agitation in AD dementia**. This is a textbook repurposing success and the first non-antipsychotic for this use | [V] [FDA press announcement](https://fda.gov/news-events/press-announcements/fda-approves-first-non-antipsychotic-drug-treat-agitation-associated-dementia); [V] [Healio](https://www.healio.com/news/neurology/20260430/fda-approves-auvelity-for-agitation-in-alzheimers-disease); [V] [AJMC](https://www.ajmc.com/view/fda-approves-dextromethorphan-bupropion-for-agitation-due-to-alzheimer-disease) |
| Suvorexant (Belsomra) | Orexin antagonist | Label extended in 2020 to insomnia **in people with AD** (a comorbidity indication, not AD itself) | [TK] [DailyMed suvorexant](https://dailymed.nlm.nih.gov/dailymed/search.cfm?query=suvorexant) |

- No other new AD drug was expected to be approved in late 2026 apart from the Leqembi subcutaneous decisions. Valiltramiprosate (ALZ-801) missed its primary endpoint in the broad population and was reportedly not filed in 2026 — [V, low-quality forecast source] [mental-momentum forecast](https://research.mental-momentum.ai/r/will-fda-approve-new-alzheimer-s-drugs-qup7wb)
- The 2025 pipeline paper says anti-amyloid antibodies targeting protofibrillar and pyroglutamate Aβ "have been approved by the US FDA and regulatory agencies" — [V] [Cummings 2025, PMC12131090](https://pmc.ncbi.nlm.nih.gov/articles/PMC12131090/)

### Inferences
- **For dataset alignment:** donepezil, galantamine, rivastigmine and memantine are the drugs most likely to already be in any KG as "treats AD". The notes say PrimeKG lacks memantine. If FuseLinker++ ranks memantine top-20 on PrimeKG, report it as a *true rediscovery of a held-out-by-omission fact*. That is a strong talking point.
- Brexpiprazole and Auvelity treat *agitation in AD*. If a KG lists antipsychotics as AD **contraindications** (PrimeKG does), a "treats" prediction for brexpiprazole is ambiguous. Grade it "approved for an AD symptom" and do not count it as a disease-modifying hit.
- Lecanemab, donanemab and aducanumab are biologics. They are often missing from older KGs (Hetionet 2017, KEGG drug lists), so they are unlikely to appear as candidates at all.

### Gaps
- I did not verify the EU status this session. From [TK]: the EC approved lecanemab ~Apr 2025 and donanemab ~Sep 2025, and the EMA gave blarcamesine a negative opinion in 2025.
- I did not verify the exact Iqlik approval dates against FDA primary documents. The secondary sources differ slightly.

---

## Q2. Repurposed drugs in AD clinical trials 2020–2026 (Cummings pipeline reports + named agents)

### Takeaway
About one-third of the AD pipeline is repurposed drugs, and the share is growing: 33% in 2025 and 35% in 2026, including 42% of Phase 3 agents in 2026. Despite this, **no repurposed drug has yet shown disease-modifying efficacy in a definitive Phase 3 AD trial.** The big 2025 readouts were negative: semaglutide in EVOKE/EVOKE+ and valacyclovir in VALAD, where cognition was worse on drug. The only repurposing success is symptomatic (Auvelity, for agitation). For the case study, this means most "true" repurposing hits will be *in-trial / plausible* rather than *proven*. Failed-trial drugs should be graded separately (see Q5).

### Cited Findings — pipeline counts
| Report (index date ~Jan 1) | Drugs | Trials | Repurposed | Source |
|---|---|---|---|---|
| 2025 | 138 drugs (Ph3 31 / Ph2 75 / Ph1 45) | 182 (Ph3 48 / Ph2 86 / Ph1 48) | 46/138 drugs (33%); 68/182 trials (37%). By phase: Ph3 12 (39%), Ph2 31 (41%), Ph1 7 (15%). Note: the phase counts sum to 50, not 46; the paper does not explain the difference | [V] [Cummings et al. 2025, A&D:TRCI, PMC12131090](https://pmc.ncbi.nlm.nih.gov/articles/PMC12131090/) |
| 2026 (published May 5 2026) | 158 | 192 | 56/158 drugs (35%); 15/36 Phase 3 agents (42%); 38 Phase 2 agents (45%). 7 Phase 3 repurposed agents are industry-sponsored. Amyloid targets = 18% of the pipeline. 29 Phase 2 trials read out in 2026; 8 Phase 3 trials reach primary completion in 2026 | [V] [Cummings et al. 2026, A&D:TRCI, doi:10.1002/trc2.70251](https://alz-journals.onlinelibrary.wiley.com/doi/10.1002/trc2.70251); [V] [Alz Assoc news](https://www.alz.org/news/2026/alzheimers-disease-drug-development-pipeline-is-growing); [V] [GeneOnline](https://www.geneonline.com/eight-phase-3-trials-29-phase-2-readouts-and-a-diversifying-pipeline-eyes-on-alzheimers-in-2026/) |
| 2024 | 127 drugs | 164 trials | (exact repurposed % not verified) | [TK] [Cummings et al. 2024, doi:10.1002/trc2.12465](https://alz-journals.onlinelibrary.wiley.com/doi/10.1002/trc2.12465) |
| 2023 | 141 drugs | 187 trials | (not verified) | [TK] [Cummings et al. 2023, doi:10.1002/trc2.12385](https://alz-journals.onlinelibrary.wiley.com/doi/10.1002/trc2.12385) |
- A dedicated analysis of repurposed agents in the pipeline exists: Bauzon, Cummings et al. 2023, *Alz Res Ther*, "Repurposed agents in the Alzheimer's disease drug development pipeline" — [V, correction notice found] [PMC10440904](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10440904/)
- Phase 3 agents expected to complete in 2025 (Cummings 2025 §3.11): dextromethorphan+quinidine, nabilone, semaglutide, simufilam, nilotinib, piromelatine, masupirdine, AR1001, xanomeline+trospium, valiltramiprosate, rotigotine+rivastigmine, dextromethorphan+bupropion — [V] [PMC12131090](https://pmc.ncbi.nlm.nih.gov/articles/PMC12131090/)
- Cummings 2025 also names dasatinib+quercetin (2 trials, a senolytic aimed at inflammation), xanomeline+trospium (4 trials, psychosis in AD) and dextromethorphan + CYP2D6 inhibitor (6 trials, agitation) — [V] [PMC12131090](https://pmc.ncbi.nlm.nih.gov/articles/PMC12131090/)
- A later 2026 review states that no computationally nominated repurposed candidate had shown efficacy in a definitive AD trial (through Jul 2026) — [V, secondary] [Frontiers in Pharmacology 2026](https://www.frontiersin.org/journals/pharmacology/articles/10.3389/fphar.2026.1999276/full)
- AD-SMART (a UK multi-arm platform trial) published a repurposed-drug prioritisation in 2026. It ranked metformin 2nd and levetiracetam joint 3rd, with lithium lower. It noted none of these had completed Phase 3 in AD — [V] [Iqbal et al. 2026, Alz & Dement, doi:10.1002/alz.71495](https://alz-journals.onlinelibrary.wiley.com/doi/10.1002/alz.71495); [PMC13239537](https://pmc.ncbi.nlm.nih.gov/articles/PMC13239537/)

### Cited Findings — named repurposed agents (lookup table)
Status legend: POS = positive result; NEG = failed / no benefit; HARM = worse than placebo; ONGOING; MIXED.

| Agent | Original use | AD hypothesis | Key trial(s) | Phase | Status (Nov 2026) | Source |
|---|---|---|---|---|---|---|
| **Semaglutide** (oral) | Type 2 diabetes / obesity (GLP-1 agonist) | Metabolic / neuroinflammation | EVOKE NCT04777396, EVOKE+ NCT04777409; n=3,808 early AD | 3 | **NEG.** CDR-SB difference at wk 104: −0.08 (p=0.57) and 0.10 (p=0.46). Biomarkers fell up to ~10%, which is not clinically meaningful. Topline Nov 24 2025, CTAD Dec 2025, full paper 2026; extension stopped | [V] [PubMed 41865758](https://pubmed.ncbi.nlm.nih.gov/41865758/); [V] [Alzheimer Europe](https://www.alzheimer-europe.org/news/results-evoke-and-evoke-trials-show-no-effect-oral-semaglutide-ad-progression); [V] [NeurologyLive](https://www.neurologylive.com/view/glp-1-semaglutide-fails-outperform-placebo-phase-3-evoke-trial-ad). NCT IDs [TK] |
| **Valacyclovir** | Herpes antiviral | HSV infection theory | VALAD NCT03282916; n=120 HSV-seropositive early AD, 4 g/d, 78 wk | 2 | **HARM/NEG.** ADAS-Cog worsened more on drug (+10.86 vs +6.92; diff 3.93, p=.01). No PET effect. JAMA 2026;335(6):511-522 (online Dec 17 2025) | [V] [PubMed 41405855](https://pubmed.ncbi.nlm.nih.gov/41405855/); [V] [EurekAlert](https://www.eurekalert.org/news-releases/1092588). NCT ID [TK] |
| **Dextromethorphan + bupropion** (AXS-05) | Depression | Agitation (NMDA/sigma-1) | ADVANCE-1, ACCORD-2 (Axsome) | 3 | **POS → FDA-approved Apr 2026 (agitation)** | [V] [FDA](https://fda.gov/news-events/press-announcements/fda-approves-first-non-antipsychotic-drug-treat-agitation-associated-dementia) |
| **Metformin** (ER) | Type 2 diabetes | Insulin resistance / metabolic | MAP NCT04098666 (Columbia); n≈326 amnestic MCI, no diabetes | 2/3 | **ONGOING.** Primary completion ~Apr–Sep 2026; no result found. Sources conflict on the acronym (MAP vs "MIDAS") | [V] [NIA repurposing milestone page](https://www.nia.nih.gov/10-years-alzheimers-disease-and-related-dementias-research/advanced-drug-repurposing); [V] [GeneOnline](https://www.geneonline.com/eight-phase-3-trials-29-phase-2-readouts-and-a-diversifying-pipeline-eyes-on-alzheimers-in-2026/) |
| **Nilotinib** (BE / low dose) | CML (tyrosine kinase / Abl inhibitor) | Autophagy, amyloid/tau clearance | NCT05143528 (KeifeRx), n≈1,275 early AD | 3 | **ONGOING / unclear.** Primary completion was Dec 2025; results pending. An earlier Phase 2 (Turner et al. 2020) was small, safety-focused | [V] [Cummings 2024](https://alz-journals.onlinelibrary.wiley.com/doi/10.1002/trc2.12465); [V] [Frontiers 2026](https://www.frontiersin.org/journals/pharmacology/articles/10.3389/fphar.2026.1999276/full) |
| **Levetiracetam** (incl. AGB101 low-dose ER) | Epilepsy | Neuronal hyperexcitability | HOPE4MCI (AGB101, NCT03486938) Ph2b/3; AgeneBio Ph3 NCT05986721 (est. 2028); ILiAD pilot crossover | 2–3 | **MIXED.** HOPE4MCI missed overall endpoint (signal in APOE ε4 non-carriers); confirmatory Ph3 ongoing. ILiAD: well tolerated, no cognitive benefit shown | [V] [Cummings 2024](https://alz-journals.onlinelibrary.wiley.com/doi/10.1002/trc2.12465); [V] [ILiAD, PMC11633694](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11633694/); [V] [NIA](https://www.nia.nih.gov/10-years-alzheimers-disease-and-related-dementias-research/advanced-drug-repurposing). HOPE4MCI NCT [TK] |
| **Dasatinib + quercetin** | Leukaemia drug + plant flavonoid (senolytic) | Clears senescent cells / inflammation | SToMP-AD; Ph2 NCT04685590 (completion ~mid-2026) | 1–2 | **ONGOING.** Phase 1 (n=5) showed no efficacy signal; a pilot in at-risk older adults was published | [V] [lifespan.io summary](https://lifespan.io/results-of-a-phase-1-trial-of-senolytics-for-alzheimers/); [V] [PMC11907475](https://pmc.ncbi.nlm.nih.gov/articles/PMC11907475/); [V] [Frontiers 2026](https://www.frontiersin.org/journals/pharmacology/articles/10.3389/fphar.2026.1999276/full) |
| **Baricitinib** | Rheumatoid arthritis (JAK1/2 inhibitor) | Neuroinflammation | NADALS Ph1/2 (also in ALS) | 1/2 | **Completed; results posted Jun 2026.** CSF exposure confirmed, but little change in the primary marker CCL2, so the efficacy case is unclear | [V] [PMC13729761 review](https://pmc.ncbi.nlm.nih.gov/articles/PMC13729761/) |
| **AR1001 (mirodenafil)** | PDE5 inhibitor (same class as sildenafil) | cGMP / neuroplasticity | POLARIS-AD (AriBio) | 3 | Listed as completing in 2025; I found no verified result | [V – listed] [PMC12131090](https://pmc.ncbi.nlm.nih.gov/articles/PMC12131090/) |
| **Xanomeline + trospium** (Cobenfy) | Schizophrenia (2024) | Muscarinic M1/M4 agonism, for psychosis in AD | ADEPT program (4 trials) | 3 | ONGOING | [V] [PMC12131090](https://pmc.ncbi.nlm.nih.gov/articles/PMC12131090/) |
| **Nabilone** | Cannabinoid (antiemetic) | Agitation | Ph3 | 3 | Listed as completing 2025; result not verified | [V – listed] [PMC12131090](https://pmc.ncbi.nlm.nih.gov/articles/PMC12131090/) |
| **Rotigotine (+ rivastigmine)** | Parkinson's (dopamine agonist) | Dopaminergic augmentation | Ph3 | 3 | Listed as completing 2025; result not verified | [V – listed] [PMC12131090](https://pmc.ncbi.nlm.nih.gov/articles/PMC12131090/) |
| **Piromelatine** | Melatonin/serotonin agonist (insomnia) | Sleep / cognition | Ph3 | 3 | Listed as completing 2025; result not verified | [V – listed] [PMC12131090](https://pmc.ncbi.nlm.nih.gov/articles/PMC12131090/) |
| **Simufilam** (not repurposed; novel) | — | Filamin A | Ph3 RETHINK/REFOCUS | 3 | **NEG** (failed 2024; program ended). Include as a known-failure negative | [TK] [Cassava news, Alzforum](https://www.alzforum.org/therapeutics/simufilam) |
| **Lithium** (low dose / lithium orotate) | Bipolar disorder | GSK-3β inhibition | Small RCTs in MCI; Aron et al. *Nature* 2025 (lithium deficiency drives AD pathology in mice; lithium orotate reversed it) | 2 / preclinical | **Preclinical + small trials.** Ranked lower in AD-SMART | [TK] [Aron et al., Nature 2025](https://www.nature.com/articles/s41586-025-09335-x); [V] [Iqbal 2026](https://alz-journals.onlinelibrary.wiley.com/doi/10.1002/alz.71495) |
| **Intranasal insulin** | Diabetes | Brain insulin resistance | SNIFF NCT01767909 | 2/3 | **NEG** (Craft et al., JAMA Neurol 2020) | [TK] [JAMA Neurol 2020](https://jamanetwork.com/journals/jamaneurology/fullarticle/2767211) |
| **Losartan** | Hypertension (ARB) | Vascular / RAS | RADAR (ISRCTN93682878) | 2 | **NEG** (Kehoe et al., Lancet Neurol 2021) | [TK] [Lancet Neurol 2021](https://doi.org/10.1016/S1474-4422(21)00263-5) |
| **Sildenafil** | Erectile dysfunction / PAH (PDE5i) | Network-medicine + claims signal | No large AD RCT found | Obs. only | **Epidemiological signal only** (see Q3) | [V] [Fang et al., Nature Aging 2021](https://www.nature.com/articles/s43587-021-00138-z) |
| **Aducanumab, gantenerumab, solanezumab, crenezumab** (not repurposed) | — | Anti-amyloid | various | 3 | Withdrawn / NEG. Useful as negative controls only if present in the KG | [TK] [Alzforum therapeutics DB](https://www.alzforum.org/therapeutics) |

### Inferences
- **Positives for scoring "hits":** approved drugs (Q1), plus Phase 2/3 repurposed agents currently or recently in trials (metformin, nilotinib, levetiracetam, D+Q, baricitinib, lithium, xanomeline-trospium, AR1001/PDE5 inhibitors, nabilone, rotigotine, piromelatine).
- **Separate category:** drugs that reached Phase 3 and failed (semaglutide, valacyclovir, intranasal insulin, losartan, simufilam). They count as evidence the hypothesis was *plausible enough to test*, not evidence they *work*. Most KG papers count "in clinical trial" as support whatever the outcome. Be explicit about this; reviewers will notice semaglutide.
- **Class-level hits:** a prediction of "liraglutide" or "exenatide" (GLP-1 class) or "tadalafil" (PDE5 class) should be graded via its class-mate's evidence (tier "same-class"), not as a direct hit.
- About 1 in 3 pipeline agents is repurposed. A random drug from a KG is therefore *much* less likely to have AD-trial evidence than a model-ranked one. To show enrichment, compare the hit rate of top-20 predictions against the base rate (fraction of all KG drugs with any AD trial).

### Gaps
- I could not open the full text or supplementary tables S1–S3 of Cummings 2026 or 2025 (Wiley 403; PDF slides not text-extractable). So I do not have the **complete named list of the 56 repurposed agents in 2026**. To get it, download the supplement from [doi:10.1002/trc2.70251](https://alz-journals.onlinelibrary.wiley.com/doi/10.1002/trc2.70251) manually, or query ClinicalTrials.gov directly (Q4).
- The repurposed counts for the 2023 and 2024 reports were not verified.
- I found no verified 2026 results for MAP/metformin, nilotinib Ph3, AR1001 POLARIS-AD, nabilone, rotigotine or piromelatine. Check ClinicalTrials.gov "Results" tabs.
- I did not re-verify the NCT IDs tagged [TK] (EVOKE, VALAD, HOPE4MCI, SNIFF).

---

## Q3. EHR/claims/epidemiology signals used in KG papers + risk-increasing drugs (negative controls)

### Takeaway
The classic validation example in KG repurposing papers is **sildenafil**. Fang et al. (2021) combined a network-medicine prediction with *insurance-claims* data (not EHR) covering ~7 million people, and found sildenafil users had ~69% lower AD incidence. This is an association only, with no RCT. Common "protective" signals in observational data include sildenafil/PDE5 inhibitors, GLP-1 agonists, metformin, some antihypertensives and vaccines. For **negative controls**, use strong anticholinergics and benzodiazepines, which are repeatedly associated with *higher* dementia risk. Antipsychotics carry an FDA boxed warning for mortality in elderly dementia patients and are AD contraindications in PrimeKG.

### Cited Findings
- Fang J, ... Cheng F. "Endophenotype-based in silico network medicine discovery combined with insurance record data mining identifies sildenafil as a candidate drug for Alzheimer's disease." *Nature Aging* 1, 1175–1188 (Dec 2021). Sildenafil was associated with a 69% reduced AD incidence in claims data — [V] [Nature Aging](https://www.nature.com/articles/s43587-021-00138-z); [V] [NIA news](https://www.nia.nih.gov/news/viagra-associated-reduced-risk-alzheimers-disease)
- The companion commentary "A needle for Alzheimer's in a haystack of claims data" stresses that this is a claims association — [V] [Nature Aging News & Views](https://www.nature.com/articles/s43587-021-00139-y)
- Experts warned of confounding: healthier, more active users take sildenafil. They called for an RCT — [V] [Science Media Centre](https://www.sciencemediacentre.org/expert-reaction-to-study-identifying-sildenafil-viagra-as-a-candidate-drug-for-alzheimers-disease/); a critical urology review asks "Does Viagra really prevent Alzheimer's disease?" — [V] [BJU Int](https://bjui-journals.onlinelibrary.wiley.com/doi/epdf/10.1111/bju.16323)
- **TxGNN** (Huang et al., *Nature Medicine* 2024) is a zero-shot KG foundation model trained on a PrimeKG-derived graph. Its predictions were checked against off-label prescriptions in a large EHR system (Mount Sinai). This is the closest precedent for a PrimeKG-based case study — [TK] [Nature Medicine 2024](https://www.nature.com/articles/s41591-024-03233-x)
- Other Cheng-lab AD repurposing papers using the same network + real-world-data design: pioglitazone/others (Xu J et al.), and "Alzheimer's disease drug repurposing" with RWD for e.g. zileuton/others — [TK] (I did not verify specific titles; search PubMed "Cheng F Alzheimer repurposing real-world").
- **Anticholinergic burden ↑ dementia risk:** Gray et al., JAMA Intern Med 2015 (ACT cohort, dose-response) — [TK] [JAMA IM 2015](https://jamanetwork.com/journals/jamainternalmedicine/fullarticle/2091745); Coupland et al., JAMA Intern Med 2019 (UK nested case–control; strongest for antidepressants, antiparkinson drugs, antipsychotics, bladder antimuscarinics such as oxybutynin, and antiepileptics) — [TK] [JAMA IM 2019](https://jamanetwork.com/journals/jamainternalmedicine/fullarticle/2736353)
- **Benzodiazepines ↑ AD risk (association; reverse causation debated):** Billioti de Gage et al., BMJ 2014 — [TK] [BMJ 2014;349:g5205](https://www.bmj.com/content/349/bmj.g5205)
- **Antipsychotics:** FDA boxed warning (2005/2008) for increased mortality in elderly patients with dementia-related psychosis. This explains why PrimeKG lists several antipsychotics/antidepressants as AD *contraindications* — [TK] [FDA safety info](https://www.fda.gov/drugs/postmarket-drug-safety-information-patients-and-providers/information-healthcare-professionals-conventional-antipsychotics)

### Inferences
- **Negative-control set** (a drug ranked high here suggests the model confuses "related to AD" with "treats AD"): oxybutynin, tolterodine, diphenhydramine, amitriptyline, paroxetine, scopolamine, diazepam/lorazepam/alprazolam, haloperidol/olanzapine (contraindicated in PrimeKG). Caveat: KG link predictors often score these high *because* they share neighbours with AD. That is a known limitation worth discussing rather than hiding. It is also why PrimeKG keeps "contraindication" as a separate relation.
- A sildenafil/PDE5-inhibitor prediction can be called "consistent with published real-world evidence", but not a validated therapy. AR1001 (mirodenafil) being in Phase 3 adds class-level support.

### Gaps
- I did not verify the TxGNN AD-specific predictions or the full list of Cheng-lab RWD-validated AD drugs this session.
- There is no single curated public table of "drugs increasing AD risk". The anticholinergic burden scales (ACB, ADS) are the usual operational proxy.

---

## Q4. Machine-readable public databases for ground truth (URLs + how to query)

### Takeaway
Combine three sources. **ClinicalTrials.gov API v2** gives trial evidence with phase and status. **CTD** gives curated chemical–disease links ("therapeutic" vs "marker/mechanism"). **repoDB** or the **Drug Repurposing Hub** give approved/failed indications. Then add ADDF CognitiveVitality and AlzPED for manual look-ups of preclinical evidence. Use MeSH D000544 (Alzheimer Disease) or UMLS C0002395 as the disease key.

### Cited Findings (all [TK] unless noted; endpoints are stable public services)
| Resource | What it gives | Access / query recipe |
|---|---|---|
| **ClinicalTrials.gov API v2** | Every registered AD trial: interventions, phase, status, results flag | `https://clinicaltrials.gov/api/v2/studies?query.cond=Alzheimer%20Disease&query.intr=<drug>&fields=NCTId,BriefTitle,Phase,OverallStatus,InterventionName,HasResults&pageSize=1000` (JSON; paginate with `pageToken`). Docs: [clinicaltrials.gov/data-api/api](https://clinicaltrials.gov/data-api/api). Filter out non-drug interventions (behavioral, device). The Cummings reports use this source [V: [PMC12131090](https://pmc.ncbi.nlm.nih.gov/articles/PMC12131090/)] |
| **CTD (Comparative Toxicogenomics Database)** | Curated chemical–disease associations, flagged `therapeutic` or `marker/mechanism`, with PubMed IDs; also inferred links | Disease page MESH:D000544 → "Chemicals" tab → download TSV; bulk file `CTD_chemicals_diseases.tsv.gz` at [ctdbase.org/downloads](https://ctdbase.org/downloads/). Use **DirectEvidence = therapeutic** as positives. "marker/mechanism" includes toxicants that *cause* the phenotype, so do not count it as treats |
| **repoDB** (Brown & Patel, Sci Data 2017) | Approved and failed (terminated/withdrawn/suspended) drug–indication pairs from DrugCentral + ClinicalTrials.gov, using UMLS CUIs | [apps.chiragjpgroup.org/repoDB](https://apps.chiragjpgroup.org/repoDB/); download CSV, filter `ind_id = C0002395`. A static 2017 snapshot, so it is **outdated** for 2020–2026 trials |
| **Broad Drug Repurposing Hub** | ~6–7k compounds with clinical phase, MOA, targets, disease area | [clue.io/repurposing](https://clue.io/repurposing) (TSV download, free registration) |
| **DrugBank** | Indications, targets, AD-related trials list | [go.drugbank.com](https://go.drugbank.com/) (indication search "Alzheimer"); bulk XML needs an academic licence |
| **ADDF CognitiveVitality** | Expert-graded reports on ~200+ drugs/supplements for AD prevention/treatment (evidence summaries, safety) | [alzdiscovery.org/cognitive-vitality](https://www.alzdiscovery.org/cognitive-vitality); human-readable pages, no API, so scrape or check by hand. ADDF also commented on EVOKE [V: [ADDF](https://www.alzdiscovery.org/news-room/announcements/new-data-from-semaglutide-trials-provides-critical-insights-to-guide-next-generation-of-therapies-targeting-alzheimers-pathobiology)] |
| **AlzPED** (NIA) | Preclinical efficacy studies in AD animal models, by agent | [alzped.nia.nih.gov](https://alzped.nia.nih.gov/) (search by agent; CSV export) |
| **Alzforum Therapeutics** | Curated status of ~700+ AD agents (phase, outcome, failed/discontinued) | [alzforum.org/therapeutics](https://www.alzforum.org/therapeutics), the best single source for "failed vs ongoing" |
| **PharmacotherapyDB** (Himmelstein, Hetionet/Project Rephetio) | Expert-curated indications labelled DM (disease-modifying) / SYM (symptomatic) / NOT | [figshare doi:10.6084/m9.figshare.3103054](https://doi.org/10.6084/m9.figshare.3103054). Directly compatible with Hetionet IDs (DOID:10652 = AD) |
| **Open Targets Platform** | Disease–drug "known drugs" (ChEMBL clinical phase) for AD, EFO MONDO_0004975 | [platform.opentargets.org](https://platform.opentargets.org/) GraphQL API, `knownDrugs` on disease |
| **NIA repurposing milestones** | NIA-funded Phase 2/3 repurposing trials | [V] [NIA milestone 7E](https://www.nia.nih.gov/research/milestones/translational-clinical-research/pharmacological/milestone-7-e) |

### Inferences
- A practical pipeline for the user:
  1. Map predicted drugs to DrugBank IDs, then to names/ChEMBL.
  2. Query the ClinicalTrials.gov API for each (cond=Alzheimer) and keep the max phase and status.
  3. Look up CTD therapeutic links (MESH:D000544).
  4. Check Alzforum for failed/ongoing status.
  5. Do a PubMed co-mention count (`"<drug>"[tiab] AND "Alzheimer"[tiab]`) via NCBI E-utilities `esearch.fcgi?db=pubmed&term=...&rettype=count` as the weakest tier.
- Open Targets and the ClinicalTrials.gov API are the most up to date. repoDB and PharmacotherapyDB are frozen snapshots, which is fine for "approved" but outdated for trials.
- Watch for leakage: CTD and DrugBank are upstream sources of PrimeKG/Hetionet. A "hit" found only in CTD may already be in the training graph's source data. Report the source of each hit.

### Gaps
- I did not verify current URLs or schemas this session (tool budget). The repoDB host has moved before. If the link is dead, use the figshare copy.
- I did not confirm whether ADDF offers any bulk/API export (I believe it does not).

---

## Q5. Evidence-tier scheme for grading top-20 predictions

### Takeaway
There is no single standard. Published KG case studies (Hetionet/Rephetio, TxGNN, DrKGC, Cheng-lab network-medicine papers, and many "case study: top-10 drugs for AD" sections) generally grade by *strongest available evidence*: approved > clinical trial (by phase) > observational/RWD > preclinical > literature co-mention > none. Recommendation: use an explicit ordinal tier, keep **outcome** (positive/negative/ongoing) as a separate column, and report the base rate.

### Cited Findings
- Cummings pipeline reports classify agents by phase, by mechanism (CADRO categories: amyloid, tau, inflammation, synaptic plasticity, metabolism, etc.), and by repurposed vs novel. This is a standard vocabulary for a "mechanism" column — [V] [PMC12131090](https://pmc.ncbi.nlm.nih.gov/articles/PMC12131090/)
- PharmacotherapyDB grades indications as disease-modifying (DM) vs symptomatic (SYM) vs non-indication. Hetionet's own case-study precedent — [TK] [Himmelstein et al., eLife 2017](https://elifesciences.org/articles/26726)
- In AD trials, symptomatic drugs, agitation/psychosis drugs (NPS) and DMTs are counted separately. In 2026, 33% of Phase 3 repurposed agents were cognitive enhancers and 27% treated NPS — [V] [Cummings 2026 via search summary](https://alz-journals.onlinelibrary.wiley.com/doi/10.1002/trc2.70251)

### Recommended scheme (inference, synthesised for this project)
| Tier | Label | Criterion | Example drugs |
|---|---|---|---|
| T0 | Approved (AD) | FDA/EMA-approved for AD or an AD symptom | donepezil, rivastigmine, galantamine, memantine, lecanemab, donanemab, brexpiprazole (agitation), dextromethorphan-bupropion (agitation, 2026) |
| T1 | Phase 3 tested | Completed or ongoing Phase 3 in AD/MCI | semaglutide (NEG), nilotinib, metformin (Ph2/3), levetiracetam/AGB101, AR1001, xanomeline-trospium, nabilone, rotigotine, piromelatine, intranasal insulin (NEG) |
| T2 | Phase 1–2 tested | Registered Phase 1/2 trial in AD | valacyclovir (HARM), dasatinib+quercetin, baricitinib, losartan (NEG), lithium |
| T3 | Human observational | Cohort/claims/EHR association with lower AD risk | sildenafil (Fang 2021); GLP-1 and metformin users in observational cohorts |
| T4 | Preclinical | Efficacy in an AD animal/cell model (AlzPED, CTD therapeutic) | many; look up in AlzPED |
| T5 | Literature co-mention / mechanistic | PubMed co-mention or shared target/pathway only | — |
| T6 | No evidence | none of the above | — |
| NEG-CTRL | Risk / contraindicated | Associated with ↑ AD/dementia risk or contraindicated | anticholinergics (oxybutynin, diphenhydramine, amitriptyline, paroxetine), benzodiazepines, antipsychotics (PrimeKG contraindication) |

- Add an **outcome flag** (POS / NEG / HARM / ONGOING) for T1–T2, a **class-level** flag (supported via a same-class drug), and a **leak flag** (the drug–AD link exists in the training graph or its upstream source).
- **Metrics to report:** % of top-20 at T0–T2 ("clinically tested"). Compare with the same % for (a) 20 random KG drugs and (b) the popularity baseline's top-20. The project notes show pop_rel already matches FL++ on SuppKG, so this comparison is essential. Use a hypergeometric/Fisher test for enrichment.

### Gaps
- I found no published consensus scheme. The tiers above are a synthesis, not a cited standard. Cite specific precedent papers (Rephetio eLife 2017; TxGNN Nat Med 2024; Fang Nat Aging 2021) when describing the approach.
- Dataset-specific caveat: SuppKG's AD "TREATS" edges come from SemMedDB-style literature extraction (supplements). Its ground truth is closer to T5 (literature), so judge SuppKG predictions against CTD/PubMed and ADDF CognitiveVitality (which covers supplements: curcumin, omega-3/DHA, ginkgo, vitamin E, etc.) rather than against trials.
