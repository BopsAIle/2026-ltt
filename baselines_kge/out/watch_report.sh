#!/bin/bash
# Detached watcher: when an E1 chain exits, write its per-slice report to a file (survives Claude session end).
cd /home/anhlq/Documents/2026-ltt
PID=$1; DATASETS=$2; OUTF=$3
while kill -0 $PID 2>/dev/null; do sleep 300; done
{ date; echo "chain $PID exited"; FuseLinker2026/.venv/bin/python baselines_kge/slices_report.py $DATASETS 2>&1 | grep -v Warn; } > $OUTF
