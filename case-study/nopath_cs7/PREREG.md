# Case study #7 — "No short path" (PREREG, written 2026-12-06 BEFORE any confirmation run)

## Origin (honest)
Hypothesis came from case B (Kegg50k TEST, already seen): slice "CLEAN & no 2-hop path" FL++slot 0.371
vs best baseline nncopy 0.344, +0.027 CI [+0.012, +0.043]. That number is EXPLORATORY and is not evidence.
Prior attempts #1-#6 mostly failed; this is attempt #7. The write-up must state that.

## Hypothesis H
When the answer has NO path of length <= 2 (any relation, undirected, Kegg50k TRAIN graph) to the query,
graph heuristics are blind; FL++ (text + learned graph) ranks the answer better than every baseline.

## Confirmation sets (never used to choose H)
- V  = Kegg50k VALID split (3,000 triples, 2 directions). Caveat: FL++/KLaR checkpoints were selected on
       valid MRR (whole-set, not this slice).
- N  = KEGG-2026 new edges from case study 3A: ded_clean (drug<->disease) and dg_strict minus synonym-leak
       flags (disease<->gene). Never sliced by path before.

## Protocol
- Slot protocol (`--typed 2`, = mine.py): candidates = train fillers of slot (r, side) + answer; filtered
  ranks, half ties; baselines Pop-tie-broken. FL++ = mean RR over seeds 42/43/44 (original train-only ckpts).
- Baselines: pop, pc, aa, nncopy, ppr, pprrw, klar(3 seeds). On N also every DWPC of A4 (typed=1 file),
  taking the BEST DWPC per cell on the evaluated data itself (favours the baseline).
- Slice: no direct edge and no 2-hop path between query and answer in train. V additionally lex-clean
  (answer core name not in query profile and vice versa).
- CI: 95% bootstrap over query entities (2,000 draws).

## Pass criteria (fixed now)
P1  V, all directions pooled, no-path slice: FL++ - best baseline > 0, CI lower > 0, worst seed > best baseline.
P2  N, pooled over ded_clean + dg_clean, both directions, no-path slice: same three conditions.
P3  (control, must hold for the story) on the WITH-path slice FL++ is NOT required to win; report as is.
Case study PASSES only if P1 AND P2. Per-cell (relation x direction) results are descriptive only.
No new slices/thresholds may be added after seeing V or N; if it fails it is reported as failed (attempt #7).
