"""Shared paths and parsers for case study #5 (new rare disease -> gene, PrimeKG)."""
import csv
import gzip
import json
import os
import re
import collections as C

ROOT = "/home/anhlq/Documents/2026-ltt"
CS = f"{ROOT}/case-study/primekg_cs5"
EXT, OUT, EMB, RANKS = f"{CS}/external", f"{CS}/out", f"{CS}/emb", f"{CS}/ranks"
for _d in (OUT, EMB, RANKS):
    os.makedirs(_d, exist_ok=True)
RAW = f"{ROOT}/fuselinker_plus/raw"
FLD = f"{ROOT}/FuseLinker2026/fuselinker/primekg"
MONDO = f"{EXT}/mondo.obo"
HPOA = f"{EXT}/phenotype.hpoa"
GENCC = f"{EXT}/gencc-submissions.tsv"
HPOBO = f"{EXT}/dl_hpo_obo/hp.obo"
GOOD = {"Definitive", "Strong", "Moderate"}
DEV_FROM, TEST_FROM = "2021-07-01", "2023-01-01"


def unq(s):
    return s.strip().strip('"')


def primekg_nodes():
    rows = []
    with open(f"{RAW}/primekg/nodes.tab") as f:
        r = csv.reader(f, delimiter="\t")
        next(r)
        for x in r:
            rows.append(dict(node_index=unq(x[0]), node_id=unq(x[1]), node_type=unq(x[2]), node_name=unq(x[3]), node_source=unq(x[4])))
    return rows


def parse_obo(path, prefix):
    """{int id: {name, def, syn[], isa[], obs, xref[], replaced_by[], consider[]}} for terms with the given prefix."""
    T = {}
    cur = None
    plen = len(prefix) + 1
    for l in open(path):
        l = l.rstrip("\n")
        if l == "[Term]":
            cur = {"name": "", "def": "", "syn": [], "isa": [], "obs": False, "xref": [], "replaced_by": [], "consider": [], "alt": []}
            continue
        if l.startswith("[") and l.endswith("]"):
            cur = None
            continue
        if cur is None:
            continue
        if l.startswith(f"id: {prefix}:"):
            try:
                T[int(l[4 + plen:])] = cur
            except ValueError:
                cur = None
        elif l.startswith("name: "):
            cur["name"] = l[6:]
        elif l.startswith("def: "):
            cur["def"] = l[5:].split('" [')[0].strip('"')
        elif l.startswith("synonym: "):
            cur["syn"].append(l.split('"')[1])
        elif l.startswith(f"is_a: {prefix}:"):
            cur["isa"].append(int(l.split()[1][plen:]))
        elif l.startswith("is_obsolete: true"):
            cur["obs"] = True
        elif l.startswith("xref: "):
            cur["xref"].append(l.split()[1])
        elif l.startswith(f"replaced_by: {prefix}:"):
            cur["replaced_by"].append(int(l.split()[1][plen:]))
        elif l.startswith(f"consider: {prefix}:"):
            cur["consider"].append(int(l.split()[1][plen:]))
        elif l.startswith(f"alt_id: {prefix}:"):
            cur["alt"].append(int(l.split()[1][plen:]))
    return T


def hpoa_tables():
    """phen[db_id] = set(HPO int) (positive, aspect P), first[db_id] = earliest biocuration date, freq[db_id][hpo]=str."""
    phen = C.defaultdict(set)
    first = {}
    freq = C.defaultdict(dict)
    for l in open(HPOA):
        if l.startswith("#") or l.startswith("database_id"):
            continue
        f = l.rstrip("\n").split("\t")
        for d in re.findall(r"\[(\d{4}-\d{2}-\d{2})\]", f[11]):
            if f[0] not in first or d < first[f[0]]:
                first[f[0]] = d
        if f[2] != "NOT" and f[10] == "P":
            h = int(f[3].split(":")[1])
            phen[f[0]].add(h)
            freq[f[0]][h] = f[7]
    return phen, first, freq


def tsv(p):
    return list(csv.DictReader(open(p), delimiter="\t"))


def load_queries(split=None):
    rows = tsv(f"{OUT}/queries.tsv")
    for r in rows:
        r["ans"] = r["ans_idx"].split("|")
        r["hpo"] = [int(x) for x in r["hpo_pk"].split("|") if x]
        r["hpo_all_l"] = [int(x) for x in r["hpo_all"].split("|") if x]
    if split:
        rows = [r for r in rows if r["split"] == split]
    return rows
