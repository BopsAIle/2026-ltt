# S3 check — FL++ injection

- AT1: DEV MRR 0.0022  H@100 0.065  (n=123, 6s)
  - max |emb[:N] - cs1 cached emb| = 5.25e-06
  - c4/c2 MRR on 50k test subset: 0.195833 / 0.140734  (step0 0.195833 / 0.140734)
- AT2: DEV MRR 0.0021  H@100 0.057  (n=123, 6s)
- BT1: DEV MRR 0.0026  H@100 0.041  (n=123, 7s)
  - max |emb[:N] - cs1 cached emb| = 3.80e+00
  - c4/c2 MRR on 50k test subset: 0.195818 / 0.140238  (step0 0.195833 / 0.140734)
- BT2: DEV MRR 0.0023  H@100 0.041  (n=123, 7s)
- BT1 solo vs all-at-once on 30 DEV diseases: MRR all 0.0070 vs solo 0.0070; median |log2 rank ratio| 0.003; Spearman-free max abs rank diff 96
- BT2 solo vs all-at-once on 30 DEV diseases: MRR all 0.0062 vs solo 0.0063; median |log2 rank ratio| 0.004; Spearman-free max abs rank diff 82
