"""Step 1: node name + node-type tables.

Output per node: {"name": str, "type": str, "source": str, "no_name": bool}.
Usage:  python -m fuselinker_plus.embeddings.names --data hetionet_aligned|kegg50k|suppkg_v1
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import json
import random
import re

from .common import RAW, dataset_dir, node_order, write_json

# --------------------------------------------------------------------------- cleaning (pure)
_TAG = re.compile(r"\s*\(([A-Z0-9/\- ]{1,24})\)$")   # trailing (JAN), (USP), (JP19/USP), (TN), (JAN/USAN/INN)
_HUMAN = re.compile(r"\s+-\s+Homo sapiens \(human\)$")


def clean_kegg_gene(raw: str) -> str:
    """'PLCE1, NPHS3, PLCE; 1-phosphatidylinositol ... epsilon-1' -> 'PLCE1 (1-phosphatidylinositol ... epsilon-1)'."""
    raw = raw.strip()
    if ";" in raw:
        syms, full = raw.split(";", 1)
        sym, full = syms.split(",")[0].strip(), full.strip()
        return f"{sym} ({full})" if full and full.lower() != sym.lower() else sym
    return raw.split(",")[0].strip()


def clean_kegg_drug(raw: str) -> str:
    """'Olprinone hydrochloride hydrate (JAN); Coretec (TN)' -> 'Olprinone hydrochloride hydrate'."""
    first = raw.split(";")[0].strip()
    while True:
        m = _TAG.search(first)
        if not m:
            return first
        first = first[: m.start()].strip()


def clean_first(raw: str) -> str:
    """Disease / generic synonym list 'A; B' or 'A|B' -> 'A'."""
    return re.split(r"[;|]", raw)[0].strip()


def clean_pathway(raw: str) -> str:
    return _HUMAN.sub("", raw.strip())


def gene_with_full_name(symbol: str, full: str) -> str:
    full = (full or "").strip()
    return f"{symbol} ({full})" if full and full != "-" and full.lower() != symbol.lower() else symbol


# --------------------------------------------------------------------------- shared sources
def load_ncbi():
    info, hist = {}, {}
    with gzip.open(RAW / "ncbi" / "Homo_sapiens.gene_info.gz", "rt") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if p[0] == "9606":
                info[p[1]] = (p[2], p[8])                 # symbol, description
    with gzip.open(RAW / "ncbi" / "gene_history.gz", "rt") as f:
        for line in f:
            if line.startswith("9606\t"):
                p = line.rstrip("\n").split("\t")
                hist[p[2]] = (p[1], p[3])                 # discontinued -> (current id or '-', old symbol)
    return info, hist


def unnamed(type_name: str) -> str:
    t = type_name if type_name[1:2].isupper() else type_name[0].lower() + type_name[1:]   # keep acronyms (KEGG)
    return f"an unnamed {t}"


# --------------------------------------------------------------------------- per dataset
KEGG_TYPES = {"gene": "Gene", "drug": "Drug", "disease": "Disease", "network": "KEGG network", "pathway": "KEGG pathway"}


def kegg_kind(n: str) -> str:
    if n.startswith("HSA:"):
        return "gene"
    if n.startswith("hsa"):
        return "pathway"
    return {"D": "drug", "H": "disease", "N": "network"}[n[0]]


def build_kegg50k(nodes: list[str]) -> dict:
    lists = {}
    for fname, key in [("hsa", lambda i: "HSA:" + i.split(":")[1]), ("drug", str), ("disease", str),
                       ("network", str), ("pathway_hsa", str)]:
        with open(RAW / "kegg" / f"{fname}.tsv") as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                lists[key(p[0])] = p[-1]
    ref_maps = {}
    with open(RAW / "kegg" / "pathway_map.tsv") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            ref_maps["hsa" + p[0][3:]] = p[1]
    info, hist = load_ncbi()
    clean = {"gene": clean_kegg_gene, "drug": clean_kegg_drug, "disease": clean_first,
             "network": str.strip, "pathway": clean_pathway}
    out = {}
    for n in nodes:
        kind = kegg_kind(n); typ = KEGG_TYPES[kind]
        name, src = None, None
        g = n[4:] if kind == "gene" else None
        if kind == "gene" and g in info:             # same 'SYMBOL (NCBI description)' form as Hetionet;
            name, src = gene_with_full_name(*info[g]), "NCBI gene_info"   # KEGG gives protein-product names
        elif lists.get(n, "").strip():
            name, src = clean[kind](lists[n]), "KEGG REST list"
        elif kind == "pathway" and n in ref_maps:
            name, src = clean_pathway(ref_maps[n]), "KEGG REST list/pathway (reference map)"
        elif kind == "gene":
            if g in hist and hist[g][0] in info:
                name, src = gene_with_full_name(*info[hist[g][0]]), "NCBI gene_history -> current id"
            elif g in hist:
                name, src = hist[g][1], "NCBI gene_history (old symbol)"
        out[n] = {"name": name or unnamed(typ), "type": typ, "source": src or "MISSING", "no_name": name is None}
    return out


def build_hetionet(nodes: list[str]) -> dict:
    names = {}
    with open(RAW / "hetionet" / "hetionet-v1.0-nodes.tsv") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            names[r["id"]] = r["name"]
    info, _ = load_ncbi()
    out = {}
    for n in nodes:
        typ = n.split("::")[0]
        name, src = names.get(n, "").strip() or None, "Hetionet v1.0 nodes.tsv"
        if name and typ == "Gene":
            g = n.split("::")[1]
            if g in info:
                name, src = gene_with_full_name(name, info[g][1]), "Hetionet v1.0 nodes.tsv + NCBI gene_info description"
        out[n] = {"name": name or unnamed(typ), "type": typ, "source": src if name else "MISSING", "no_name": name is None}
    return out


IDISK_SEMTYPES = {"dsp": "Dietary Supplement Product", "sdsi": "Dietary Supplement Ingredient"}   # not in UMLS SRDEF


def load_semtype_names() -> dict:
    ab = {}
    with open(RAW / "umls_semtypes" / "2023AA" / "SRDEF") as f:
        for line in f:
            p = line.split("|")
            if p[0] == "STY":
                ab[p[8]] = p[2]
    ab.update(IDISK_SEMTYPES)
    return ab


def build_suppkg_v1(nodes: list[str]) -> dict:
    v1 = {n["id"]: n for n in json.load(open(RAW / "suppkg_v1" / "supp_kg.json"))["nodes"]}
    c2n = json.load(open(RAW / "adint" / "cui2name.json"))
    st = load_semtype_names()
    out = {}
    for n in nodes:
        rec = v1[n]
        typ = "; ".join(st[s] for s in rec["semtypes"])
        if str(c2n.get(n, "")).strip():          # UMLS/iDISK preferred name (better than SemRep surface form)
            name, src = clean_first(c2n[n]), "ADInt cui2name.json (preferred name)"
        elif rec.get("terms"):
            name, src = rec["terms"][0].strip(), "SuppKG v1 terms[0]"
        else:
            name, src = None, "MISSING"
        out[n] = {"name": name or unnamed(typ.split(';')[0]), "type": typ, "source": src, "no_name": name is None}
    return out


BUILDERS = {"kegg50k": build_kegg50k, "hetionet_aligned": build_hetionet, "suppkg_v1": build_suppkg_v1}


def build(dataset: str, nodes: list[str] | None = None) -> dict:
    nodes = node_order(dataset) if nodes is None else nodes
    return BUILDERS[dataset](nodes)


def report(dataset: str, table: dict, k: int = 30, seed: int = 0) -> str:
    lines = [f"## {dataset}: {len(table)} nodes"]
    src = collections.Counter(v["source"] for v in table.values())
    for s, c in src.most_common():
        lines.append(f"  {s:55s} {c:7d}  {c / len(table):7.2%}")
    by_type = collections.defaultdict(list)
    for n, v in table.items():
        by_type[v["type"]].append(n)
    lines.append(f"  types: {len(by_type)}  (largest: {sorted(((len(v), t) for t, v in by_type.items()), reverse=True)[:5]})")
    rng = random.Random(seed)
    lines.append(f"  {k} random samples:")
    for n in rng.sample(list(table), min(k, len(table))):
        v = table[n]
        lines.append(f"    {n:22s} | {v['type'][:40]:40s} | {v['name'][:90]}")
    missing = [n for n, v in table.items() if v["no_name"]]
    if missing:
        lines.append(f"  no name ({len(missing)}): {' '.join(missing)}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=sorted(BUILDERS))
    ap.add_argument("--no_write", action="store_true")
    a = ap.parse_args()
    table = build(a.data)
    print(report(a.data, table))
    if not a.no_write:
        write_json(dataset_dir(a.data) / "fp_names.json", table)
        print("wrote", dataset_dir(a.data) / "fp_names.json")


if __name__ == "__main__":
    main()
