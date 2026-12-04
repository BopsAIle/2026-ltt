import sys, os, re, json, numpy as np
sys.path.insert(0, "/home/anhlq/Documents/2026-ltt"); os.environ.setdefault("DGLBACKEND", "pytorch")
from fuselinker_plus import data as fdata
EX = {"kegg50k": ("DRUG_TARGET_GENE", [("D03547","HSA:3757"),("D10715","HSA:488"),("D03797","HSA:4322"),("D09780","HSA:1803"),("D01572","HSA:43")]),
      "hetionet_aligned": ("CbG", [("Compound::DB04845","Gene::7280"),("Compound::DB01144","Gene::763"),("Compound::DB00541","Gene::10383"),("Compound::DB00454","Gene::2904"),
        ("Compound::DB00674","Gene::1141"),("Compound::DB00936","Gene::6566"),("Compound::DB00915","Gene::116444"),("Compound::DB01159","Gene::3776"),("Compound::DB06716","Gene::2565"),("Compound::DB01148","Gene::5143")])}
for ds, (rn, pairs) in EX.items():
    kg = fdata.load_kg(ds); tr = np.asarray(kg.train_data); rel = [kg.kg.index2relation[i][1] for i in range(kg.num_rels)]; r = rel.index(rn)
    e2i = {str(kg.kg.index2entity[i]): i for i in range(kg.num_nodes)}; i2e = {v: k for k, v in e2i.items()}
    NJ = json.load(open(f"{kg.data_dir}/fp_names_rich.json")); nm = lambda e: (NJ.get(e, {}).get("name") or e).split(" (")[0]
    for dr, g in pairs:
        t = [i2e[x] for x in tr[(tr[:, 0] == e2i[dr]) & (tr[:, 1] == r), 2]]
        print(ds, nm(dr), "->", nm(g), "| train targets:", ", ".join(nm(x) for x in t[:12]))
