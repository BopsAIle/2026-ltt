"""S1: build the new-disease query set, extended leak filter, hidden-duplicate flags, DEV/TEST split.
Out: out/queries.tsv, out/s1_audit.md"""
import gzip
import statistics as S
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common5 import *

pk = primekg_nodes()
pk_mondo = {}
for r in pk:
    if r["node_type"] == "disease":
        for x in r["node_id"].split("_"):
            if x.isdigit():
                pk_mondo[int(x)] = r["node_index"]
pk_dis_names = {r["node_name"].lower().strip() for r in pk if r["node_type"] == "disease"}
pk_gene_by_entrez = {r["node_id"]: r["node_index"] for r in pk if r["node_type"] == "gene/protein"}
pk_gene_by_sym = {r["node_name"]: r["node_index"] for r in pk if r["node_type"] == "gene/protein"}
pk_gene_name = {r["node_index"]: r["node_name"] for r in pk if r["node_type"] == "gene/protein"}
pk_hpo = {int(r["node_id"]): r["node_index"] for r in pk if r["node_type"] == "effect/phenotype" and r["node_id"].isdigit()}

# train disease_protein degree per gene (PrimeKG node_index strings)
dtype = {r["node_index"]: r["node_type"] for r in pk}
gdeg = C.Counter()
tdeg = C.Counter()
for l in open(f"{FLD}/train.tsv"):
    h, rel, t = l.rstrip("\n").split("\t")
    tdeg[h] += 1
    tdeg[t] += 1
    if rel == "disease_protein":
        gdeg[h if dtype[h] == "gene/protein" else t] += 1

M = parse_obo(MONDO, "MONDO")
HP = parse_obo(HPOBO, "HP")
# HPO ids renamed since PrimeKG: map current term -> PrimeKG node via alt_id
for hid, t in HP.items():
    if hid not in pk_hpo:
        for a in t["alt"]:
            if a in pk_hpo:
                pk_hpo[hid] = pk_hpo[a]
                break

# hidden-duplicate indices
renamed_into = C.defaultdict(set)  # live id -> obsolete PrimeKG ids pointing to it
for mid, t in M.items():
    if t["obs"] and mid in pk_mondo:
        for x in t["replaced_by"] + t["consider"]:
            renamed_into[x].add(mid)
alt_of = {a: mid for mid, t in M.items() for a in t["alt"]}
xref_pk = C.defaultdict(set)
for mid in pk_mondo:
    if mid in M:
        for x in M[mid]["xref"]:
            if x.startswith(("OMIM:", "Orphanet:")):
                xref_pk[x].add(mid)
pk_mondo_names = {M[m]["name"].lower().strip() for m in pk_mondo if m in M}

# gene lexicon: HGNC + NCBI
hg_rows = tsv(f"{RAW}/hgnc/hgnc_complete_set.txt")
hg = {r["hgnc_id"]: r for r in hg_rows}
ncbi = {}
with gzip.open(f"{RAW}/ncbi/Homo_sapiens.gene_info.gz", "rt") as f:
    for l in f:
        if l.startswith("#"):
            continue
        x = l.rstrip("\n").split("\t")
        ncbi[x[1]] = (x[2], [s for s in x[4].split("|") if s != "-"], x[8], x[11])


def split_hg(s):
    return [y.strip().strip('"') for y in s.split("|") if y.strip().strip('"')]


def gene_terms(hgnc_id, entrez):
    syms, names = set(), set()
    r = hg.get(hgnc_id)
    if r:
        syms.add(r["symbol"])
        syms.update(split_hg(r["alias_symbol"]) + split_hg(r["prev_symbol"]))
        names.update([r["name"]] + split_hg(r["alias_name"]) + split_hg(r["prev_name"]))
    if entrez in ncbi:
        s, syn, desc, full = ncbi[entrez]
        syms.add(s)
        syms.update(syn)
        names.update([desc, full])
    syms = {s for s in syms if s and s != "-"}
    names = {n for n in names if n and n != "-" and len(n) >= 8}
    return syms, names


def mentions(text, syms, names):
    hit = []
    for s in syms:
        if len(s) < 3 and s not in syms_primary:
            continue
        if re.search(r"(?<![A-Za-z0-9])" + re.escape(s) + r"(?![A-Za-z0-9])", text):
            hit.append(s)
    tl = text.lower()
    for n in names:
        if n.lower() in tl:
            hit.append(n)
    return hit


# GenCC
G = C.defaultdict(lambda: C.defaultdict(list))
for r in tsv(GENCC):
    if r["classification_title"] not in GOOD:
        continue
    G[int(r["disease_curie"].split(":")[1])][r["gene_curie"]].append(r)

phen, first, freq = hpoa_tables()
stats = C.Counter()
rows = []
for m, genes in sorted(G.items()):
    if m in pk_mondo or m not in M or M[m]["obs"]:
        continue
    stats["1_gencc_disease_absent_from_primekg"] += 1
    ans = {}
    for hid, recs in genes.items():
        ent = hg.get(hid, {}).get("entrez_id", "")
        node = pk_gene_by_entrez.get(ent) or pk_gene_by_sym.get(recs[0]["gene_symbol"])
        if node:
            ans[node] = (hid, ent, recs)
    if not ans:
        stats["x_no_answer_gene_in_primekg"] += 1
        continue
    stats["2_with_primekg_answer_gene"] += 1
    t = M[m]
    xr = [x.replace("Orphanet:", "ORPHA:") for x in t["xref"] if x.startswith(("OMIM:", "Orphanet:"))]
    hset = set().union(*[phen.get(x, set()) for x in xr]) if xr else set()
    dates = [first[x] for x in xr if x in first]
    hfirst = min(dates) if dates else ""
    hnames = [HP[h]["name"] for h in hset if h in HP]
    # leak test over every text field a profile may use (name, synonyms, definition, HPO term names)
    syms_all, names_all, leak_name, leak_def, leak_hpo = set(), set(), [], [], []
    for node, (hid, ent, _) in ans.items():
        syms, names = gene_terms(hid, ent)
        syms_primary = {hg.get(hid, {}).get("symbol", ""), pk_gene_name[node]}
        leak_name += mentions(t["name"] + " ; " + " ; ".join(t["syn"]), syms, names)
        leak_def += mentions(t["def"], syms, names)
        leak_hpo += mentions(" ; ".join(hnames), syms, names)
    hpo_pk = sorted({pk_hpo[h] for h in hset if h in pk_hpo}, key=int)
    # hidden duplicates
    dup = []
    if renamed_into.get(m):
        dup.append("obsolete_pk_replaced_by")
    if any(a in pk_mondo for a in t["alt"]):
        dup.append("alt_id_in_pk")
    if t["name"].lower().strip() in pk_dis_names or t["name"].lower().strip() in pk_mondo_names:
        dup.append("name_equal_pk")
    if any(x in xref_pk for x in t["xref"] if x.startswith(("OMIM:", "Orphanet:"))):
        dup.append("xref_shared_pk")
    sm = re.match(r"^(.*?)[ ,]+(?:type )?\d+[A-Za-z]?$", t["name"])
    first_gencc = min(x["submitted_as_date"][:10] for v in ans.values() for x in v[2])
    moi = sorted({x["moi_title"] for v in ans.values() for x in v[2]})
    rows.append(dict(
        mondo=m, name=t["name"], syn="|".join(t["syn"]), definition=t["def"],
        ans_idx="|".join(sorted(ans, key=int)), ans_sym="|".join(pk_gene_name[a] for a in sorted(ans, key=int)),
        n_ans=len(ans), hpo_first=hfirst, first_gencc=first_gencc, moi="|".join(moi),
        n_hpo=len(hset), n_hpo_pk=len(hpo_pk), hpo_all="|".join(map(str, sorted(hset))), hpo_pk="|".join(hpo_pk),
        leak_name="|".join(sorted(set(leak_name))), leak_def="|".join(sorted(set(leak_def))), leak_hpo="|".join(sorted(set(leak_hpo))),
        dup="|".join(dup), series_stem=sm.group(1).strip() if sm else "",
        ans_gdeg="|".join(str(gdeg[a]) for a in sorted(ans, key=int)), ans_tdeg="|".join(str(tdeg[a]) for a in sorted(ans, key=int)),
    ))

# filters, in order
keep = []
for r in rows:
    if r["leak_name"] or r["leak_def"]:
        stats["x_leak_name_or_def"] += 1
        if not r["leak_name"] and not r["leak_def"]:
            pass
        continue
    if r["n_hpo"] < 3:
        stats["x_lt3_hpo"] += 1
        continue
    if not r["hpo_first"] or r["hpo_first"] < DEV_FROM:
        stats["x_hpo_first_before_2021-07"] += 1
        continue
    r["split"] = "test" if r["hpo_first"] >= TEST_FROM else "dev"
    keep.append(r)
# how many the old symbol-only filter would have kept (comparison with n3)
old_n3 = json.load(open(f"{ROOT}/research_notes/Case study thiết thực cho FuseLinker/data_new_entities/out/n3_new_diseases.json"))
old_clean = {r["mondo"] for r in old_n3 if not (r["name_leak"] or r["def_leak"]) and r["n_hpo"] >= 3 and r["hpo_first"] and r["hpo_first"] >= DEV_FROM}
new_ids = {r["mondo"] for r in keep}

cols = list(keep[0].keys())
with open(f"{OUT}/queries.tsv", "w") as f:
    f.write("\t".join(cols) + "\n")
    for r in keep:
        f.write("\t".join(str(r[c]).replace("\t", " ").replace("\n", " ") for c in cols) + "\n")

L = ["# S1 audit — new-disease query set", ""]
L.append("| step | count |")
L.append("|---|---|")
for k, v in sorted(stats.items()):
    L.append(f"| {k} | {v} |")
L.append(f"| **kept** | {len(keep)} diseases / {sum(r['n_ans'] for r in keep)} pairs |")
L.append("")
L.append(f"- vs n3 (symbol-only leak test): n3 kept {len(old_clean)}; now {len(new_ids)}; dropped by extended alias/name test: {len(old_clean - new_ids)}; new here: {len(new_ids - old_clean)}")
dropped = [r for r in rows if r["mondo"] in (old_clean - new_ids)]
for r in dropped[:25]:
    L.append(f"  - MONDO:{r['mondo']} {r['name']!r} -> ans {r['ans_sym']} ; hit name={r['leak_name']!r} def={r['leak_def']!r}")
for sp in ("dev", "test"):
    s = [r for r in keep if r["split"] == sp]
    L.append("")
    L.append(f"## {sp}: {len(s)} diseases, {sum(r['n_ans'] for r in s)} pairs")
    L.append(f"- median HPO {S.median([r['n_hpo'] for r in s])}, median HPO that are PrimeKG phenotype nodes {S.median([r['n_hpo_pk'] for r in s])}")
    L.append(f"- has MONDO definition: {sum(bool(r['definition']) for r in s)}; numbered series: {sum(bool(r['series_stem']) for r in s)}")
    L.append(f"- answer pairs whose gene has NO train disease_protein edge: {sum(g == '0' for r in s for g in r['ans_gdeg'].split('|'))}")
    L.append(f"- HPO-name text mentions an answer gene alias (affects T2 only): {sum(bool(r['leak_hpo']) for r in s)}")
    dc = C.Counter(d for r in s for d in r["dup"].split("|") if d)
    L.append(f"- hidden-duplicate flags: {dict(dc)}; any flag: {sum(bool(r['dup']) for r in s)}")
    L.append(f"- by year: {sorted(C.Counter(r['hpo_first'][:4] for r in s).items())}")
L.append("")
L.append("## Examples of flagged duplicates")
for r in [r for r in keep if r["dup"]][:15]:
    L.append(f"- MONDO:{r['mondo']} {r['name']!r} [{r['dup']}] -> {r['ans_sym']}")
open(f"{OUT}/s1_audit.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
