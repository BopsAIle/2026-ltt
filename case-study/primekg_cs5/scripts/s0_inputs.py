"""S0: record md5 + version of every frozen input."""
import hashlib
import json
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common5 import *

files = {
    "mondo.obo": MONDO, "phenotype.hpoa": HPOA, "gencc-submissions.tsv": GENCC, "hp.obo": HPOBO,
    "primekg_nodes.tab": f"{RAW}/primekg/nodes.tab", "primekg_train.tsv": f"{FLD}/train.tsv",
    "hgnc_complete_set.txt": f"{RAW}/hgnc/hgnc_complete_set.txt", "Homo_sapiens.gene_info.gz": f"{RAW}/ncbi/Homo_sapiens.gene_info.gz",
    "flpp_best.pt": f"{ROOT}/fuselinker_plus/runs/primekg/best_pubmedbert_rich/seed42_iter1b600/best.pt",
}
out = {}
for k, p in files.items():
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    ver = None
    if p.endswith(".obo"):
        ver = next((l.strip() for l in open(p) if l.startswith("data-version")), None)
    if p.endswith(".hpoa"):
        ver = next((l.strip() for l in open(p) if l.startswith("#version") or l.startswith("#date")), None)
    out[k] = {"path": p, "md5": h.hexdigest(), "version": ver}
    print(k, out[k]["md5"], ver or "")
json.dump(out, open(f"{OUT}/s0_inputs.json", "w"), indent=1)
