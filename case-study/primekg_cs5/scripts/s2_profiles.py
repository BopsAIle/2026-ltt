"""S2: name-text profiles T1/T2 for new diseases, PubMedBERT (same encoder / pooling / max_len 256 as the PrimeKG build),
graph-text for variant B (verbalize_rich on train + new disease->phenotype edges).
Sanity: re-encode 200 existing PrimeKG profiles and compare with fp_name_rich_pubmedbert_768.npy.
Out: emb/new_name_T1.npy, emb/new_name_T2.npy, emb/new_graphtext_B.npy, emb/new_graphtext_A.npy, out/profiles.jsonl, out/s2_check.md"""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
sys.path.insert(0, "/home/anhlq/Documents/2026-ltt")
from common5 import *
from fuselinker_plus.embeddings.encode import Encoder, pool
from fuselinker_plus.embeddings.names_rich import _short_text, join_profile
from fuselinker_plus.embeddings.relation_phrases import load_phrases
from fuselinker_plus.embeddings.verbalize_rich import K, as_pool_segments, verbalize_rich

Q = load_queries()
HP = parse_obo(HPOBO, "HP")
phen, first, freq = hpoa_tables()
M = parse_obo(MONDO, "MONDO")

FREQ_HP = {"HP:0040280": 1.0, "HP:0040281": 0.9, "HP:0040282": 0.55, "HP:0040283": 0.17, "HP:0040284": 0.02}


def fnum(s):
    if not s:
        return 0.4  # unannotated: between frequent and occasional
    if s in FREQ_HP:
        return FREQ_HP[s]
    m = re.match(r"(\d+)/(\d+)", s)
    if m and int(m.group(2)):
        return int(m.group(1)) / int(m.group(2))
    m = re.match(r"([\d.]+)%", s)
    return float(m.group(1)) / 100 if m else 0.4


def hpo_freq(mondo, h):
    xs = [x.replace("Orphanet:", "ORPHA:") for x in M[mondo]["xref"] if x.startswith(("OMIM:", "Orphanet:"))]
    return max([fnum(freq[x].get(h, "")) for x in xs if h in freq.get(x, {})] or [0.4])


profiles = []
for r in Q:
    m = int(r["mondo"])
    base = [f"Disease: {r['name']}"]
    if r["definition"]:
        base.append(f"Definition: {_short_text(r['definition'], 280)}")
    hs = sorted(r["hpo_all_l"], key=lambda h: (-hpo_freq(m, h), HP[h]["name"].lower() if h in HP else ""))
    names = [HP[h]["name"] for h in hs if h in HP]
    t1 = join_profile(base)
    t2 = join_profile(base + ["Symptoms: " + ", ".join(names)])
    profiles.append({"mondo": m, "T1": t1, "T2": t2})

enc = Encoder("pubmedbert", max_len=256, batch=64)
E1 = enc([p["T1"] for p in profiles])
tr1 = enc.n_truncated
E2 = enc([p["T2"] for p in profiles])
tr2 = enc.n_truncated - tr1

# sanity: re-encode existing PrimeKG profiles
names_rich = json.load(open(f"{FLD}/fp_names_rich.json"))
i2e = __import__("pickle").load(open(f"{FLD}/index2entity.pkl", "rb"))
ents = [str(i2e[i]) for i in range(len(i2e))]
rng = np.random.RandomState(0)
dis_idx = [i for i, e in enumerate(ents) if names_rich[e]["type"] == "Disease"]
samp = rng.choice(dis_idx, 200, replace=False)
old = np.load(f"{FLD}/fp_name_rich_pubmedbert_768.npy", mmap_mode="r")
newv = enc([names_rich[ents[i]]["profile"] for i in samp])
cos = (np.asarray(old[samp], np.float32) * newv).sum(1) / np.linalg.norm(np.asarray(old[samp], np.float32), axis=1)

# graph-text: verbalize on train + new edges (variant B) and with no edges (variant A)
phrases = load_phrases()["primekg"]
train = [tuple(l.rstrip("\n").split("\t")) for l in open(f"{FLD}/train.tsv")]
new_ids = [f"NEW{r['mondo']}" for r in Q]
nr = {e: {"name": names_rich[e]["name"], "type": names_rich[e]["type"]} for e in ents}
for r, nid in zip(Q, new_ids):
    nr[nid] = {"name": r["name"], "type": "Disease"}
new_edges = [(nid, "disease_phenotype_positive", p) for r, nid in zip(Q, new_ids) for p in r["hpo_pk"].split("|") if p]
gtB = verbalize_rich(train + new_edges, ents + new_ids, nr, phrases, K)
gtA = verbalize_rich([], new_ids, nr, phrases, K)
cache = {}


def vec(s):
    if s not in cache:
        cache[s] = enc([s])[0]
    return cache[s]


# batch-encode all segment strings first
segs = sorted({s["text"] for n in new_ids for s in gtB[n] + gtA[n]})
for s, v in zip(segs, enc(segs)):
    cache[s] = v
GB = np.stack([pool(as_pool_segments(gtB[n]), vec) for n in new_ids])
GA = np.stack([pool(as_pool_segments(gtA[n]), vec) for n in new_ids])

np.save(f"{EMB}/new_name_T1.npy", E1)
np.save(f"{EMB}/new_name_T2.npy", E2)
np.save(f"{EMB}/new_graphtext_B.npy", GB)
np.save(f"{EMB}/new_graphtext_A.npy", GA)
json.dump(new_edges, open(f"{EMB}/new_edges_B.json", "w"))
with open(f"{OUT}/profiles.jsonl", "w") as f:
    for p, n in zip(profiles, new_ids):
        p["graphtext_B"] = [s["text"] for s in gtB[n]]
        f.write(json.dumps(p) + "\n")
L = ["# S2 check", "",
     f"- queries: {len(Q)}; new disease->phenotype edges (variant B): {len(new_edges)}",
     f"- truncated at 256 tokens: T1 {tr1}, T2 {tr2}",
     f"- re-encode 200 PrimeKG disease profiles vs stored fp_name_rich: cosine min {cos.min():.5f}, mean {cos.mean():.5f}",
     f"- mean cosine T1 vs T2: {(E1 * E2).sum(1).mean():.3f}", "",
     "## Example", "", "```", profiles[0]["T1"], profiles[0]["T2"][:900], *[s["text"] for s in gtB[new_ids[0]]], "```"]
open(f"{OUT}/s2_check.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
