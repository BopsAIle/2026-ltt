# S1 audit — new-disease query set

| step | count |
|---|---|
| 1_gencc_disease_absent_from_primekg | 1048 |
| 2_with_primekg_answer_gene | 1044 |
| x_hpo_first_before_2021-07 | 23 |
| x_leak_name_or_def | 577 |
| x_lt3_hpo | 60 |
| x_no_answer_gene_in_primekg | 4 |
| **kept** | 384 diseases / 384 pairs |

- vs n3 (symbol-only leak test): n3 kept 519; now 384; dropped by extended alias/name test: 138; new here: 3
  - MONDO:23657 'intellectual developmental disorder, autosomal dominant 65' -> ans KDM4B ; hit name='MRD65' def=''
  - MONDO:23670 'Bardet-Biedl syndrome 20' -> ans IFT172 ; hit name='BBS20' def=''
  - MONDO:24771 'myopathy, distal, 7, adult-onset, X-linked' -> ans SMPX ; hit name='MPD7' def=''
  - MONDO:24772 'intellectual developmental disorder, X-linked, syndromic, Pilorge type' -> ans GLRA2 ; hit name='MRXSP' def=''
  - MONDO:24773 'spermatogenic failure, X-linked, 4' -> ans GCNA ; hit name='SPGFX4' def=''
  - MONDO:29465 'intellectual developmental disorder, autosomal dominant 69' -> ans LMAN2L ; hit name='MRD69' def=''
  - MONDO:30260 'pontocerebellar hypoplasia, type 1E' -> ans SLC25A46 ; hit name='PCH1E' def=''
  - MONDO:30263 'leukodystrophy, hypomyelinating, 21' -> ans POLR3K ; hit name='HLD21' def=''
  - MONDO:30294 'megacystis-microcolon-intestinal hypoperistalsis syndrome 3' -> ans LMOD1 ; hit name='MMIHS3' def=''
  - MONDO:30296 'megacystis-microcolon-intestinal hypoperistalsis syndrome 4' -> ans MYL9 ; hit name='MMIHS4' def=''
  - MONDO:30302 'immunodeficiency 81' -> ans LCP2 ; hit name='IMD81|SLP76' def='SLP76'
  - MONDO:30308 'immunodeficiency 82 with systemic inflammation' -> ans SYK ; hit name='IMD82' def=''
  - MONDO:30311 'combined oxidative phosphorylation deficiency 52' -> ans NFS1 ; hit name='COXPD52' def=''
  - MONDO:30312 'spinocerebellar ataxia, autosomal recessive 29' -> ans VPS41 ; hit name='SCAR29' def=''
  - MONDO:30317 'cardiomyopathy, familial hypertrophic, 28' -> ans FHOD3 ; hit name='CMH28' def=''
  - MONDO:30318 'spinocerebellar ataxia, autosomal recessive 30' -> ans PITRM1 ; hit name='SCAR30' def=''
  - MONDO:30323 'spinocerebellar ataxia, autosomal recessive 31' -> ans ATG7 ; hit name='SCAR31' def=''
  - MONDO:30326 'mitochondrial dna depletion syndrome 16B (neuroophthalmic type)' -> ans POLG2 ; hit name='MTDPS16B' def=''
  - MONDO:30332 'ciliary dyskinesia, primary, 46' -> ans STK36 ; hit name='CILD46' def=''
  - MONDO:30335 'diarrhea 12, with microvillus atrophy' -> ans STX3 ; hit name='DIAR12' def=''
  - MONDO:30337 'cutis laxa, autosomal recessive, type 2E' -> ans LTBP1 ; hit name='ARCL2E' def=''
  - MONDO:30338 'anencephaly 2' -> ans NUAK2 ; hit name='ANPH2' def=''
  - MONDO:30339 'microcephaly 28, primary, autosomal recessive' -> ans RRP7A ; hit name='MCPH28' def=''
  - MONDO:30341 'myasthenic syndrome, congenital, 7B, presynaptic, autosomal recessive' -> ans SYT2 ; hit name='CMS7B' def=''
  - MONDO:30346 'ciliary dyskinesia, primary, 47, and lissencephaly' -> ans TP73 ; hit name='CILD47' def=''

## dev: 123 diseases, 123 pairs
- median HPO 23, median HPO that are PrimeKG phenotype nodes 21
- has MONDO definition: 1; numbered series: 18
- answer pairs whose gene has NO train disease_protein edge: 63
- HPO-name text mentions an answer gene alias (affects T2 only): 0
- hidden-duplicate flags: {}; any flag: 0
- by year: [('2021', 35), ('2022', 88)]

## test: 261 diseases, 261 pairs
- median HPO 22, median HPO that are PrimeKG phenotype nodes 19
- has MONDO definition: 2; numbered series: 130
- answer pairs whose gene has NO train disease_protein edge: 101
- HPO-name text mentions an answer gene alias (affects T2 only): 3
- hidden-duplicate flags: {'obsolete_pk_replaced_by': 1, 'name_equal_pk': 1}; any flag: 1
- by year: [('2023', 84), ('2024', 133), ('2025', 38), ('2026', 6)]

## Examples of flagged duplicates
- MONDO:800448 'leukoencephalopathy with vanishing white matter' [obsolete_pk_replaced_by|name_equal_pk] -> EIF2B2
