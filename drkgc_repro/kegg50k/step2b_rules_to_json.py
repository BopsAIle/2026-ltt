"""NCRL rule files -> DrKGC rules JSON {head_relation: [[body_rel, ...], ...]} (paper App. A.4).

User decision 2026-12-13: follow the paper, not the code's set():
  1. read NCRL's top-k rules of body length 2 and 3 (max rule length 3, as in the paper);
     keep only non-inverse heads;
  2. conflict resolution: group rules by identical body; if a group has more than one distinct
     head, keep only the highest-confidence rule of that group;
  3. redundancy elimination: for two rules with the same head, if body(A) is a strict subset of
     body(B) (as atom sets) and conf(A) > conf(B), drop B;
  4. sort each head's rules by confidence (descending);
  5. map inverse atoms inv_X -> X: DrKGC's retrieval graph is an undirected nx.MultiGraph, so
     walking an X edge backwards is exactly inv_X; drop bodies that become duplicates
     (keep the higher-confidence one).
Also writes a TSV with every kept rule and its confidence for inspection.
"""
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NCRL = ROOT / "drkgc_repro/ncrl/code"
OUT = ROOT / "drkgc_repro/data/kegg50k"
LINE = re.compile(r"^([\d.]+) \(([\d.]+)\)\t(\S+) <-- (.+)$")

rules = []
for L in (2, 3):
    for line in open(NCRL / f"kegg50k_200_{L}.txt"):
        m = LINE.match(line.rstrip("\n"))
        assert m, line
        conf, head, body = float(m.group(1)), m.group(3), tuple(x.strip() for x in m.group(4).split(","))
        if head.startswith("inv_"):
            continue
        rules.append((conf, head, body))
n0 = len(rules)

# 2. conflict resolution
by_body = defaultdict(list)
for r in rules:
    by_body[r[2]].append(r)
kept = []
n_conflict_groups = 0
for body, grp in by_body.items():
    if len({h for _, h, _ in grp}) > 1:
        n_conflict_groups += 1
        kept.append(max(grp, key=lambda x: x[0]))
    else:
        kept.extend(grp)
n1 = len(kept)

# 3. redundancy elimination
by_head = defaultdict(list)
for r in kept:
    by_head[r[1]].append(r)
final = {}
n_redundant = 0
for head, rs in by_head.items():
    drop = set()
    for i, (ca, _, ba) in enumerate(rs):
        for j, (cb, _, bb) in enumerate(rs):
            if i != j and set(ba) < set(bb) and ca > cb:
                drop.add(j)
    n_redundant += len(drop)
    rs = [r for k, r in enumerate(rs) if k not in drop]
    rs.sort(key=lambda x: -x[0])                      # 4. by confidence
    seen, out = set(), []
    for conf, _, body in rs:                          # 5. inv_X -> X
        mapped = tuple(b[4:] if b.startswith("inv_") else b for b in body)
        if mapped in seen:
            continue
        seen.add(mapped)
        out.append((conf, mapped, body))
    final[head] = out

OUT.mkdir(parents=True, exist_ok=True)
json.dump({h: [list(b) for _, b, _ in rs] for h, rs in final.items()},
          open(OUT / "rules_ncrl.json", "w"), indent=1)
with open(OUT / "rules_ncrl_with_conf.tsv", "w") as f:
    f.write("head\tconfidence\tbody_mapped\tbody_ncrl\n")
    for h, rs in final.items():
        for conf, b, orig in rs:
            f.write(f"{h}\t{conf:.3f}\t{','.join(b)}\t{','.join(orig)}\n")
print(f"NCRL rules (non-inverse heads): {n0}; after conflict resolution: {n1} "
      f"({n_conflict_groups} conflicting bodies); redundant removed: {n_redundant}")
for h, rs in final.items():
    print(f"  {h}: {len(rs)} rules; top: {rs[0][0]:.3f} {rs[0][1]}")
