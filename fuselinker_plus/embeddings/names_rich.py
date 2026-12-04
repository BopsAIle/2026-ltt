"""Bên 1 — intrinsic node profiles (plan/quy_trinh_tao_embedding_text_va_graph_chuan_nhat.md, mục III).

Output per node (fp_names_rich.json):
    {"name": str,      # clean name; used in the Bên 2 anchor and when the node is listed as a neighbour
     "profile": str,   # Bên 1 text (only intrinsic fields of group DÙNG, no edges, no constant type sentences)
     "type": str, "source": str, "no_name": bool,
     "fields": [str]}  # which optional fields made it into the profile

Usage:  python -m fuselinker_plus.embeddings.names_rich --data kegg50k|hetionet_aligned|suppkg_v1
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import html
import json
import random
import re
import zipfile

from .common import RAW, ROOT, dataset_dir, md5_file, node_order, write_json

# --------------------------------------------------------------------------- generic text helpers
_HUMAN = re.compile(r"\s+-\s+Homo sapiens \(human\)$")
_DS = re.compile(r"\s*\[DS:[^\]]*\]")
_PHARM_KW = r"(?:JAN|USAN|INN|prop\.INN|BAN|DCF|USP(?: [IVXLC]+)?|JP\d+|Non-JPS|NF|BP|EP)"
_PHARM_TAG = re.compile(r"\s*\(" + _PHARM_KW + r"(?:/" + _PHARM_KW + r")*\)\s*$")


def join_profile(parts: list[str]) -> str:
    """'A', 'B.' -> 'A. B.' (never '..')."""
    return ". ".join(p.strip().rstrip(".") for p in parts if p and p.strip()) + "."


def read_text_mixed(path) -> str:
    """UTF-8 per line, Latin-1 for the few KEGG flat-file lines that are not UTF-8."""
    out = []
    with open(path, "rb") as f:
        data = f.read()
    for raw in data.split(b"\n"):
        try:
            out.append(raw.decode("utf-8"))
        except UnicodeDecodeError:
            out.append(raw.decode("latin-1"))
    return "\n".join(out)


def _load_json(path):
    with open(path) as f:
        return json.load(f)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _dedup(items, exclude=()) -> list[str]:
    seen = {_norm(x) for x in exclude}
    out = []
    for x in items:
        x = x.strip()
        k = _norm(x)
        if x and k and k not in seen:
            seen.add(k); out.append(x)
    return out


def unnamed_record(node_id: str, type_name: str) -> tuple[str, str]:
    """(name for Bên 2, profile for Bên 1). The ID stays in the profile so unnamed nodes do not collapse."""
    t = type_name if type_name[1:2].isupper() else type_name[0].lower() + type_name[1:]   # keep 'KEGG'
    name = f"an unnamed {t}"
    return name, f"{type_name}: {name} (ID: {node_id})."


# --------------------------------------------------------------------------- drugs
def strip_pharm_tags(name: str) -> str:
    name = name.strip()
    while True:
        new = _PHARM_TAG.sub("", name).strip()
        if new == name:
            return name
        name = new


def kegg_drug_names(raw: str, max_other: int = 3) -> tuple[str, list[str]]:
    items = [x.strip() for x in raw.split(";") if x.strip() and "(TN)" not in x]
    items = [strip_pharm_tags(x) for x in items]
    if not items:
        return "", []
    return items[0], _dedup(items[1:], exclude=[items[0]])[:max_other]


def drug_profile(name: str, others: list[str]) -> str:
    return join_profile([f"Drug: {name}", f"Other names: {'; '.join(others)}" if others else ""])


# --------------------------------------------------------------------------- genes
def gene_profile(rec: dict, gene_groups: list[str], protein_family: str) -> tuple[str, str]:
    sym, desc = rec["symbol"], rec.get("description", "")
    name = f"{sym} ({desc})" if desc and desc.lower() != sym.lower() else sym
    syn = rec.get("synonyms", [])[:6]
    aka = _dedup(rec.get("other_designations", []), exclude=[sym, desc])[:2]
    return name, join_profile([
        f"Gene: {name}",
        f"Synonyms: {', '.join(syn)}" if syn else "",
        f"Also known as: {'; '.join(aka)}" if aka else "",
        f"Gene family: {'; '.join(gene_groups[:3])}" if gene_groups else "",
        f"Protein family: {protein_family}" if protein_family else "",
    ])


def load_ncbi() -> tuple[dict, dict]:
    """GeneID -> record (columns 3 Symbol, 5 Synonyms, 9 description, 14 Other_designations; 1-based);
    discontinued GeneID -> (current GeneID or '-', old symbol)."""
    info = {}
    with gzip.open(RAW / "ncbi" / "Homo_sapiens.gene_info.gz", "rt") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if p[0] != "9606":
                continue
            lst = lambda s: [x.strip() for x in s.split("|") if x.strip() and x.strip() != "-"]
            info[p[1]] = {"symbol": p[2].strip(), "synonyms": lst(p[4]),
                          "description": p[8].strip() if p[8].strip() != "-" else "",
                          "other_designations": lst(p[13])}
    hist = {}
    with gzip.open(RAW / "ncbi" / "gene_history.gz", "rt") as f:
        for line in f:
            if line.startswith("9606\t"):
                p = line.rstrip("\n").split("\t")
                hist[p[2]] = (p[1], p[3])
    return info, hist


def load_hgnc_groups() -> dict:
    out = {}
    with open(RAW / "hgnc" / "hgnc_complete_set.txt") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            g = r.get("gene_group", "").strip().strip('"')
            if r.get("entrez_id") and g:
                out[r["entrez_id"].strip()] = [x.strip() for x in g.split("|") if x.strip()]
    return out


def load_uniprot_family() -> dict:
    """GeneID -> first family of the first reviewed entry that lists that GeneID."""
    out = {}
    with open(RAW / "uniprot" / "uniprot_human_reviewed.tsv") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            fam = (r.get("Protein families") or "").split(";")[0].strip()
            for g in (r.get("GeneID") or "").split(";"):
                g = g.strip()
                if g and fam and g not in out:
                    out[g] = fam
    return out


class GeneSource:
    def __init__(self):
        self.info, self.hist = load_ncbi()
        self.groups, self.family = load_hgnc_groups(), load_uniprot_family()

    def profile(self, gene_id: str):
        """(name, profile, source, fields) or None."""
        src = "NCBI gene_info"
        if gene_id not in self.info and gene_id in self.hist and self.hist[gene_id][0] in self.info:
            gene_id, src = self.hist[gene_id][0], "NCBI gene_history -> current id"
        if gene_id in self.info:
            rec = self.info[gene_id]
            grp, fam = self.groups.get(gene_id, []), self.family.get(gene_id, "")
            name, prof = gene_profile(rec, grp, fam)
            fields = [k for k, v in (("synonyms", rec["synonyms"]), ("also_known_as", rec["other_designations"]),
                                     ("gene_family", grp), ("protein_family", fam)) if v]
            return name, prof, src, fields
        if gene_id in self.hist:
            old = self.hist[gene_id][1]
            return old, join_profile([f"Gene: {old}"]), "NCBI gene_history (old symbol)", []
        return None


# --------------------------------------------------------------------------- KEGG diseases
def parse_kegg_disease_flat(text: str) -> dict:
    """ENTRY id -> {"SUPERGRP": [...], "SUBGROUP": [...]} (the 2-space indented sub-fields of NAME), [DS:..] removed."""
    out, cur, field = {}, None, None
    for line in text.splitlines():
        if line.startswith("ENTRY"):
            cur = line.split()[1]
            out[cur] = {"SUPERGRP": [], "SUBGROUP": []}
            field = None
        elif line.startswith("///"):
            cur, field = None, None
        elif cur is None:
            continue
        elif line[:12].strip() in ("SUPERGRP", "SUBGROUP") and line.startswith("  "):
            field = line[:12].strip()
            out[cur][field].append(_DS.sub("", line[12:]).strip())
        elif line[:12].strip():
            field = None                                   # any other field header ends the sub-field
        elif field:
            out[cur][field].append(_DS.sub("", line[12:]).strip())
    return out


_ICD_CODE = re.compile(r"^(?=[0-9A-Z.]*\d)[0-9A-Z]{2,4}(?:\.[0-9A-Z]{1,4})?\s+")


def parse_icd11_parents(text: str) -> dict:
    """br08403.keg: H-id -> label of the nearest ancestor that is a classification entry (not a disease),
    leading ICD-11 code removed. First occurrence wins."""
    stack: dict[int, str] = {}
    out = {}
    for line in text.splitlines():
        if not line or not ("A" <= line[0] <= "Z"):
            continue
        level, label = ord(line[0]) - ord("A"), line[1:].strip()
        for lv in [k for k in stack if k >= level]:
            del stack[lv]
        m = re.match(r"^(H\d{5})\s", label)
        if m:
            if m.group(1) not in out:
                parents = [stack[k] for k in sorted(stack, reverse=True) if not re.match(r"^H\d{5}\s", stack[k])]
                if parents:
                    out[m.group(1)] = _ICD_CODE.sub("", parents[0]).strip()
        stack[level] = label
    return out


def kegg_disease_profile(raw_names: str, flat: dict | None, icd11: str) -> tuple[str, str]:
    items = [x.strip() for x in raw_names.split(";") if x.strip()]
    name = items[0]
    flat = flat or {"SUPERGRP": [], "SUBGROUP": []}
    syn = _dedup(items[1:], exclude=[name])[:4]
    sup, sub = flat["SUPERGRP"][:3], flat["SUBGROUP"][:4]
    return name, join_profile([
        f"Disease: {name}",
        f"Synonyms: {'; '.join(syn)}" if syn else "",
        f"Broader disease: {'; '.join(sup)}" if sup else "",
        f"Subtypes: {'; '.join(sub)}" if sub else "",
        f"ICD-11 entity: {icd11}" if icd11 else "",
    ])


# --------------------------------------------------------------------------- Hetionet diseases (Disease Ontology)
def _obo_quoted(s: str) -> str:
    m = re.match(r'^"((?:[^"\\]|\\.)*)"', s)
    return m.group(1).replace('\\"', '"').replace("\\\\", "\\") if m else ""


def parse_obo(text: str) -> dict:
    """DOID (and every alt_id) -> {"name", "synonyms" (EXACT, file order), "def" (cleaned)}."""
    out = {}
    for block in text.split("\n\n"):
        lines = block.strip().splitlines()
        if not lines or lines[0].strip() != "[Term]":
            continue
        rec, ids = {"name": "", "synonyms": [], "def": ""}, []
        for line in lines[1:]:
            key, _, val = line.partition(": ")
            if key == "id":
                ids.insert(0, val.strip())
            elif key == "alt_id":
                ids.append(val.strip())
            elif key == "name":
                rec["name"] = val.strip()
            elif key == "synonym" and re.search(r'"\s+EXACT\b', val):
                rec["synonyms"].append(_obo_quoted(val))
            elif key == "def":
                rec["def"] = re.sub(r"\s+", " ", _obo_quoted(val).replace("_", " ")).strip()
        for i in ids:
            out.setdefault(i, rec)
    return out


def hetionet_disease_profile(name: str, rec: dict | None) -> str:
    if not rec:
        return join_profile([f"Disease: {name}"])
    syn = _dedup(rec["synonyms"], exclude=[name])[:5]
    return join_profile([f"Disease: {name}",
                         f"Synonyms: {'; '.join(syn)}" if syn else "",
                         f"Definition: {rec['def']}" if rec["def"] else ""])


# --------------------------------------------------------------------------- SuppKG (NCI Thesaurus synonyms)
def parse_ncit_lines(lines) -> dict:
    """UMLS CUI (P207) -> P90 synonyms in file order (several classes with the same CUI are concatenated)."""
    out = collections.defaultdict(list)
    cuis, syns = [], []
    for line in lines:
        s = line.strip()
        if s.startswith("<owl:Class "):
            cuis, syns = [], []
        elif s.startswith("<P207>"):
            cuis.append(html.unescape(s[6:s.index("</P207>")]).strip())
        elif s.startswith("<P90>"):
            syns.append(html.unescape(s[5:s.index("</P90>")]).strip())
        elif s.startswith("</owl:Class>"):
            for c in cuis:
                out[c].extend(syns)
            cuis, syns = [], []
    return dict(out)


def load_ncit_by_cui() -> dict:
    """Parsing the 750 MB OWL takes ~1 min; the result is cached next to the vector caches (keyed by zip md5)."""
    zp = RAW / "ncit" / "Thesaurus.OWL.zip"
    cache = ROOT / "fuselinker_plus" / "cache" / f"ncit_p90_by_cui_{md5_file(zp)[:12]}.json"
    if cache.exists():
        return _load_json(cache)
    with zipfile.ZipFile(zp) as z:
        with z.open(z.namelist()[0]) as f:
            out = parse_ncit_lines(line.decode("utf-8") for line in f)
    write_json(cache, out)
    return out


def ncit_cui(node_id: str) -> str:
    """iDISK 'DC0010467' -> UMLS 'C0010467'; UMLS CUIs unchanged."""
    return node_id[1:] if node_id.startswith("DC") else node_id


def filter_ncit_synonyms(cands: list[str], name: str, terms: list[str], k: int = 5) -> list[str]:
    kept = [c for c in cands if len(c) <= 40 and not re.search(r"\d{3,}", c)]
    return _dedup(kept, exclude=[name, *terms])[:k]


def suppkg_profile(name: str, synonyms: list[str]) -> str:
    return join_profile([f"Entity: {name}", f"Also called: {'; '.join(synonyms)}" if synonyms else ""])


# --------------------------------------------------------------------------- dataset builders
KEGG_TYPES = {"gene": "Gene", "drug": "Drug", "disease": "Disease", "network": "KEGG network", "pathway": "KEGG pathway"}


def kegg_kind(n: str) -> str:
    if n.startswith("HSA:"):
        return "gene"
    if n.startswith("hsa"):
        return "pathway"
    return {"D": "drug", "H": "disease", "N": "network"}[n[0]]


def _read_list(path, key=str) -> dict:
    out = {}
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2 and p[-1].strip():
                out[key(p[0])] = p[-1].strip()
    return out


def _rec(name, profile, typ, src, fields=(), no_name=False) -> dict:
    return {"name": name, "profile": profile, "type": typ, "source": src, "no_name": no_name, "fields": list(fields)}


def build_kegg50k(nodes: list[str]) -> dict:
    K = RAW / "kegg"
    drugs, diseases = _read_list(K / "drug.tsv"), _read_list(K / "disease.tsv")
    networks, pathways = _read_list(K / "network.tsv"), _read_list(K / "pathway_hsa.tsv")
    ref_maps = _read_list(K / "pathway_map.tsv", key=lambda i: "hsa" + i[3:])
    flat = parse_kegg_disease_flat(read_text_mixed(K / "flat" / "disease.txt"))
    icd = parse_icd11_parents(read_text_mixed(K / "brite" / "br08403.keg"))
    genes = GeneSource() if any(kegg_kind(n) == "gene" for n in nodes) else None
    out = {}
    for n in nodes:
        kind = kegg_kind(n); typ = KEGG_TYPES[kind]
        r = None
        if kind == "gene":
            g = genes.profile(n[4:])
            if g:
                r = _rec(g[0], g[1], typ, g[2], g[3])
        elif kind == "drug" and n in drugs:
            name, others = kegg_drug_names(drugs[n])
            if name:
                r = _rec(name, drug_profile(name, others), typ, "KEGG drug.tsv", ["other_names"] if others else [])
        elif kind == "disease" and n in diseases:
            name, prof = kegg_disease_profile(diseases[n], flat.get(n), icd.get(n, ""))
            fields = [f for f, ok in (("synonyms", ";" in diseases[n]), ("supergrp", flat.get(n, {}).get("SUPERGRP")),
                                      ("subgroup", flat.get(n, {}).get("SUBGROUP")), ("icd11", icd.get(n))) if ok]
            r = _rec(name, prof, typ, "KEGG disease.tsv + disease flat file + br08403", fields)
        elif kind == "pathway" and (n in pathways or n in ref_maps):
            name = _HUMAN.sub("", pathways.get(n) or ref_maps[n]).strip()
            r = _rec(name, join_profile([f"KEGG pathway: {name}"]), typ,
                     "KEGG pathway_hsa.tsv" if n in pathways else "KEGG pathway_map.tsv (reference map)")
        elif kind == "network" and n in networks:
            r = _rec(networks[n], join_profile([f"KEGG network: {networks[n]}"]), typ, "KEGG network.tsv")
        if r is None:
            name, prof = unnamed_record(n, typ)
            r = _rec(name, prof, typ, "MISSING", no_name=True)
        out[n] = r
    return out


def build_hetionet(nodes: list[str]) -> dict:
    base = {}
    with open(RAW / "hetionet" / "hetionet-v1.0-nodes.tsv") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            base[r["id"]] = r["name"].strip()
    do = parse_obo(read_text_mixed(RAW / "disease_ontology" / "doid.obo")) if any(
        n.startswith("Disease::") for n in nodes) else {}
    genes = GeneSource() if any(n.startswith("Gene::") for n in nodes) else None
    out = {}
    for n in nodes:
        typ, local = n.split("::", 1)
        r = None
        if typ == "Gene":
            g = genes.profile(local)
            if g:
                r = _rec(g[0], g[1], typ, g[2], g[3])
            elif base.get(n):
                r = _rec(base[n], join_profile([f"Gene: {base[n]}"]), typ, "Hetionet v1.0 nodes.tsv")
        elif typ == "Compound" and base.get(n):
            r = _rec(base[n], join_profile([f"Compound: {base[n]}"]), typ, "Hetionet v1.0 nodes.tsv")
        elif typ == "Disease" and base.get(n):
            rec = do.get(local)
            prof = hetionet_disease_profile(base[n], rec)
            fields = [f for f, ok in (("synonyms", "Synonyms:" in prof), ("definition", "Definition:" in prof)) if ok]
            r = _rec(base[n], prof, typ, "Hetionet nodes.tsv + Disease Ontology" if rec else "Hetionet nodes.tsv", fields)
        if r is None:
            name, prof = unnamed_record(n, typ)
            r = _rec(name, prof, typ, "MISSING", no_name=True)
        out[n] = r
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
    v1 = {x["id"]: x for x in _load_json(RAW / "suppkg_v1" / "supp_kg.json")["nodes"]}
    c2n = _load_json(RAW / "adint" / "cui2name.json")
    st = load_semtype_names()
    ncit = load_ncit_by_cui()
    out = {}
    for n in nodes:
        rec = v1[n]
        typ = "; ".join(st[s] for s in rec["semtypes"])
        terms = [t.strip() for t in rec.get("terms", []) if t.strip()]
        if str(c2n.get(n, "")).strip():
            name, src = re.split(r"[;|]", c2n[n])[0].strip(), "ADInt cui2name.json (preferred name)"
        elif terms:
            name, src = terms[0], "SuppKG v1 terms[0]"
        else:
            name = None
        if not name:
            nm, prof = unnamed_record(n, typ.split(";")[0])
            out[n] = _rec(nm, prof, typ, "MISSING", no_name=True)
            continue
        syn = filter_ncit_synonyms(ncit.get(ncit_cui(n), []), name, terms)
        out[n] = _rec(name, suppkg_profile(name, syn), typ, src + (" + NCIt P90" if syn else ""),
                      ["ncit_synonyms"] if syn else [])
    return out


PRIMEKG_TYPE_LABELS = {
    "gene/protein": "Gene",
    "drug": "Drug",
    "disease": "Disease",
    "effect/phenotype": "Phenotype",
    "biological_process": "Biological process",
    "molecular_function": "Molecular function",
    "cellular_component": "Cellular component",
    "anatomy": "Anatomy",
    "pathway": "Pathway",
    "exposure": "Exposure",
}


def _short_text(s: str, max_chars: int = 320) -> str:
    s = re.sub(r"\s+", " ", str(s or "").strip())
    if not s or s.lower() == "nan":
        return ""
    if len(s) <= max_chars:
        return s
    cut = s.rfind(". ", 0, max_chars)
    if cut >= 80:
        return s[: cut + 1]
    return s[:max_chars].rstrip(" ,;.") + "."


def build_primekg(nodes: list[str]) -> dict:
    import pandas as pd

    P = RAW / "primekg"
    ndf = pd.read_csv(P / "nodes.tab", sep="\t", dtype=str, low_memory=False).fillna("")
    node_meta = {
        r["node_index"].strip(): (
            r["node_id"].strip(),
            r["node_type"].strip(),
            r["node_name"].strip(),
            r["node_source"].strip(),
        )
        for _, r in ndf.iterrows()
    }

    # Drug features (keyed by node_index)
    drug_df = pd.read_csv(P / "drug_features.tab", sep="\t", dtype=str, low_memory=False).fillna("")
    drug_feat = {}
    for _, r in drug_df.iterrows():
        idx = r["node_index"].strip()
        if idx and idx not in drug_feat:
            drug_feat[idx] = {
                "description": _short_text(r.get("description", ""), 260),
                "indication": _short_text(r.get("indication", ""), 200),
                "mechanism": _short_text(r.get("mechanism_of_action", ""), 200),
                "category": _short_text(r.get("category", ""), 160),
            }

    # Disease features (keyed by node_index; multiple rows per grouped MONDO -> take first non-empty field)
    dis_df = pd.read_csv(P / "disease_features.tab", sep="\t", dtype=str, low_memory=False).fillna("")
    dis_feat = {}
    for _, r in dis_df.iterrows():
        idx = r["node_index"].strip()
        if not idx:
            continue
        cur = dis_feat.setdefault(idx, {"definition": "", "clinical": "", "symptoms": ""})
        if not cur["definition"]:
            d = r.get("mondo_definition", "").strip() or r.get("umls_description", "").strip() or r.get("orphanet_definition", "").strip()
            cur["definition"] = _short_text(d, 280)
        if not cur["clinical"]:
            c = r.get("orphanet_clinical_description", "").strip() or r.get("mayo_causes", "").strip()
            cur["clinical"] = _short_text(c, 200)
        if not cur["symptoms"]:
            s = r.get("mayo_symptoms", "").strip()
            cur["symptoms"] = _short_text(s, 180)

    genes = GeneSource() if any(node_meta.get(n, ("", "", "", ""))[1] == "gene/protein" for n in nodes) else None
    out = {}
    for n in nodes:
        if n not in node_meta:
            nm, prof = unnamed_record(n, "Entity")
            out[n] = _rec(nm, prof, "Entity", "MISSING", no_name=True)
            continue
        nid, raw_type, raw_name, raw_src = node_meta[n]
        typ = PRIMEKG_TYPE_LABELS.get(raw_type, raw_type.capitalize())
        if not raw_name:
            nm, prof = unnamed_record(n, typ)
            out[n] = _rec(nm, prof, typ, "MISSING", no_name=True)
            continue

        if raw_type == "gene/protein" and genes is not None:
            g = genes.profile(nid)
            if g:
                out[n] = _rec(g[0], g[1], typ, f"PrimeKG nodes.tab + {g[2]}", g[3])
                continue
            out[n] = _rec(raw_name, join_profile([f"Gene: {raw_name}"]), typ, f"PrimeKG nodes.tab ({raw_src})")
        elif raw_type == "drug":
            df_rec = drug_feat.get(n, {})
            parts = [f"Drug: {raw_name}"]
            fields = []
            for fk, label in (("description", "Description"), ("indication", "Indication"),
                              ("mechanism", "Mechanism of action"), ("category", "Category")):
                val = df_rec.get(fk, "")
                if val:
                    parts.append(f"{label}: {val}")
                    fields.append(fk)
            src = "PrimeKG nodes.tab + drug_features.tab" if fields else f"PrimeKG nodes.tab ({raw_src})"
            out[n] = _rec(raw_name, join_profile(parts), typ, src, fields)
        elif raw_type == "disease":
            ds_rec = dis_feat.get(n, {})
            parts = [f"Disease: {raw_name}"]
            fields = []
            for fk, label in (("definition", "Definition"), ("clinical", "Clinical description"), ("symptoms", "Symptoms")):
                val = ds_rec.get(fk, "")
                if val:
                    parts.append(f"{label}: {val}")
                    fields.append(fk)
            src = "PrimeKG nodes.tab + disease_features.tab" if fields else f"PrimeKG nodes.tab ({raw_src})"
            out[n] = _rec(raw_name, join_profile(parts), typ, src, fields)
        else:
            out[n] = _rec(raw_name, join_profile([f"{typ}: {raw_name}"]), typ, f"PrimeKG nodes.tab ({raw_src})")
    return out


BUILDERS = {
    "kegg50k": build_kegg50k,
    "hetionet_aligned": build_hetionet,
    "suppkg_v1": build_suppkg_v1,
    "primekg": build_primekg,
}


def build_rich(dataset: str, nodes: list[str] | None = None) -> dict:
    nodes = node_order(dataset) if nodes is None else nodes
    return BUILDERS[dataset](nodes)


def report(dataset: str, table: dict, k: int = 12, seed: int = 0) -> str:
    L = [f"## {dataset}: {len(table)} nodes"]
    for s, c in collections.Counter(v["source"] for v in table.values()).most_common():
        L.append(f"  {s:60s} {c:7d}  {c / len(table):7.2%}")
    by_type = collections.defaultdict(list)
    for n, v in table.items():
        by_type[v["type"]].append(v)
    for t, vs in sorted(by_type.items(), key=lambda x: -len(x[1]))[:8]:
        cnt = collections.Counter(f for v in vs for f in v["fields"])
        L.append(f"  [{t[:40]}] n={len(vs)} " + ", ".join(f"{f} {c / len(vs):.1%}" for f, c in cnt.most_common()))
    rng = random.Random(seed)
    L.append(f"  {k} random profiles:")
    for n in rng.sample(list(table), min(k, len(table))):
        L.append(f"    {n:22s} {table[n]['profile'][:220]}")
    missing = [n for n, v in table.items() if v["no_name"]]
    L.append(f"  no name: {len(missing)}")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=sorted(BUILDERS))
    ap.add_argument("--no_write", action="store_true")
    a = ap.parse_args()
    table = build_rich(a.data)
    print(report(a.data, table))
    if not a.no_write:
        write_json(dataset_dir(a.data) / "fp_names_rich.json", table)
        print("wrote", dataset_dir(a.data) / "fp_names_rich.json")


if __name__ == "__main__":
    main()
