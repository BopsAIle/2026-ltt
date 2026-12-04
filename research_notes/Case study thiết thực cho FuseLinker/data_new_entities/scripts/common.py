"""Shared loaders for the new-entity feasibility analysis (read-only on project data)."""
import csv, json, re, collections as C
F = "/home/anhlq/Documents/2026-ltt/FuseLinker2026/fuselinker"
R = "/home/anhlq/Documents/2026-ltt/fuselinker_plus/raw"
DC = "/tmp/claude-1007/-home-anhlq-Documents-2026-ltt/27c5d958-2ab9-4a55-96f0-9de1c2740f49/scratchpad/cs3_temporal/downloads/dcdb"
MONDO = "/tmp/claude-1007/-home-anhlq-Documents-2026-ltt/27c5d958-2ab9-4a55-96f0-9de1c2740f49/scratchpad/cs3_temporal/downloads/mondo/mondo.obo"
SUPPV2 = "/tmp/claude-1007/-home-anhlq-Documents-2026-ltt/27c5d958-2ab9-4a55-96f0-9de1c2740f49/scratchpad/cs3_temporal/downloads/suppkg_v2/x/suppkg_v2.edgelist"

def tsv(p): return list(csv.DictReader(open(p), delimiter="\t"))

def norm(s):
    s = s.lower()
    s = re.sub(r"-[a-z]{4}$", "", s.strip())          # biologic 4-letter suffix (-gaks)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s

def primekg_nodes():
    rows = tsv(f"{R}/primekg/nodes.tab")
    return rows

def primekg_train():
    """dict node_index(str)->train degree, and relation edges (h,r,t) of train."""
    deg = C.Counter(); E = []
    for l in open(f"{F}/primekg/train.tsv"):
        h, r, t = l.rstrip("\n").split("\t"); deg[h] += 1; deg[t] += 1; E.append((h, r, t))
    return deg, E

def kegg_names():
    d = json.load(open(f"{F}/kegg50k/fp_names_rich.json"))
    return {k: v["name"] for k, v in d.items() if v["type"] == "Drug"}

def het_nodes():
    return tsv(f"{R}/hetionet/hetionet-v1.0-nodes.tsv")
