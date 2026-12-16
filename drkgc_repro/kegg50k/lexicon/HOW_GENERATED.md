# Question-template lexicon for Kegg50k

Paper (sec. 3.3): for each relation, an LLM (GPT-o1 in the paper) gets the relation name, a textual description and a few sample triples, and induces a question template with a `{}` placeholder for the query entity. It writes one lexicon for tail prediction and one for head prediction.

Here the LLM was Claude (Opus 5.5). The user approved this deviation on 2026-12-13. The inputs were the same kind the paper uses:

| relation | direction (head → tail) | description given | sample train triples (head \| tail) |
|---|---|---|---|
| PATHWAY_GENE | pathway → gene | the KEGG pathway map contains the gene | JAK-STAT signaling pathway \| CSF2RA; Axon guidance \| PLXNA4 |
| DRUG_TARGET_GENE | drug → gene | the drug's molecular target is the product of the gene | Theophylline \| PDE4A; Medazepam hydrochloride \| GABRA1 |
| NETWORK_GENE | network → gene | the KEGG network element (e.g. a disease-perturbed signalling sub-path) contains the gene | TGF-beta signaling pathway \| SMAD2; EWSR1-FLI1 fusion to transcriptional activation \| MYC |
| DISEASE_GENE | disease → gene | the gene is associated with or causative for the disease | Inflammatory bowel disease (IBD) \| ATG16L1; Dyskeratosis congenita \| WRAP53 |
| DRUG_EFFICACY_DISEASE | drug → disease | the drug is indicated for (treats) the disease | Rituximab \| Follicular lymphoma; Olanzapine pamoate \| Schizophrenia |
| DISEASE_PATHWAY | disease → pathway | the pathway is involved in the disease | Aortic valve disease \| Notch signaling pathway |
| DRUG_TARGET_PATHWAY | drug → pathway | the pathway contains a target of the drug | Ixekizumab \| IL-17 signaling pathway; Pantoprazole sodium \| Gastric acid secretion |
| NETWORK_PATHWAY | network → pathway | the KEGG network element belongs to the pathway map | Loss of RB1 to cell cycle G1/S \| Hepatocellular carcinoma |
| DISEASE_NETWORK | disease → network | the KEGG network element is perturbed in the disease | Colorectal cancer \| Mutation-inactivated BAX to apoptotic pathway |

The resulting templates are in `lexicon_tail_prediction.json` (given the head, ask for the tail) and `lexicon_head_prediction.json` (given the tail, ask for the head). They follow the paper's WN18RR examples: one short "Which/What ... {}?" question per relation and direction.
