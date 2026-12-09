#!/bin/bash
# Re-run case studies #3 (A4) and #7 with FL++ v2 + latest KLaR (CS_VARIANT=v2). 2026-12-09.
cd /home/anhlq/Documents/2026-ltt
export CS_VARIANT=v2 DGLBACKEND=pytorch
PY=FuseLinker2026/.venv/bin/python
S=case-study/kegg50k/scripts
set -x
$PY $S/score_new_edges.py --set kegg_test --typed 2 --models flpp --boot 10
for st in kegg_valid ded_clean dg_strict; do
  $PY $S/score_new_edges.py --set $st --typed 2 --models flpp,klar,pop,pc,aa,nncopy,ppr,pprrw
done
$PY $S/a4_stack.py --mode dev
$PY $S/a4_stack.py --mode final
echo CHAIN_DONE
