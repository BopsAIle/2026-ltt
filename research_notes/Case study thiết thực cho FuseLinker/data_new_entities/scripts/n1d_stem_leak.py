"""How specific are USAN/INN stem definitions? Count stems whose definition is target-specific (names a gene/protein family
narrower than 'kinase'/'monoclonal antibody') vs generic, over new drugs absent from PrimeKG; plus exact answer-symbol mentions.
Usage: python -I n1d_stem_leak.py n0_candidates.json chembl_candidates.json"""
import sys, json, re, collections as C
cand = json.load(open(sys.argv[1])); ch = json.load(open(sys.argv[2]))
GENERIC = re.compile(r"^(monoclonal antibodies|tyrosine kinase inhibitors|peptides|antisense oligonucleotides|enzymes|small interfering RNA|"
                     r"Fc fusion protein|steroids|antivirals|serine/threonine kinase inhibitors|enzyme inhibitors)\b", re.I)
seen = set(); rows = []
for c in cand:
    if c["in_primekg"] or c["name"] in seen: continue
    seen.add(c["name"]); r = ch.get(c["name"], {})
    d = r.get("usan_stem_definition")
    if not d: continue
    parts = [p.strip() for p in re.split(r"[;:]", d) if p.strip()]
    specific = any(not GENERIC.match(p) for p in parts)
    mention = any(re.search(r"\b" + re.escape(g) + r"\b", d) for g in r.get("target_genes", []))
    rows.append((c["name"], c["src"], d, specific, mention))
print("new drugs (absent from PrimeKG) with a stem definition:", len(rows))
print("  stem definition more specific than a generic class:", sum(r[3] for r in rows))
print("  stem definition contains an answer gene symbol verbatim:", sum(r[4] for r in rows))
for r in [x for x in rows if x[3]][:25]: print("   ", r[0], "|", r[2])
