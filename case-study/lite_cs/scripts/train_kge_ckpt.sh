#!/usr/bin/env bash
# D4: retrain the three strongest classic-KGE rivals on Kegg50k with their tuned config,
# saving a checkpoint so their SCORES (not just ranks) are available for novel-prediction analysis.
set -uo pipefail
ROOT="/home/anhlq/Documents/2026-ltt"
PY="${ROOT}/FuseLinker2026/.venv/bin/python"
LOG="${ROOT}/case-study/lite_cs/out/train"
CK="${ROOT}/case-study/lite_cs/kge_ckpt"
mkdir -p "${LOG}" "${CK}"
export PYTHONPATH="${ROOT}"
run() { local n="$1"; shift
  [[ -f "${LOG}/${n}.done" ]] && { echo "[SKIP] $n"; return 0; }
  echo "[RUN ] $n $(date +%T)"
  if "${PY}" -m baselines_kge.run_kge "$@" > "${LOG}/${n}.log" 2>&1; then
    touch "${LOG}/${n}.done"; echo "[DONE] $n $(date +%T)"
  else echo "[FAIL] $n"; tail -3 "${LOG}/${n}.log"; fi
}
run kge_ComplEx_s42  --data kegg50k --model ComplEx  --dim 400 --lr 0.003 --reg 0.01 --seed 42 --tag _cs --save_ckpt "${CK}/ComplEx_s42.pt"
run kge_DistMult_s42 --data kegg50k --model DistMult --dim 400 --lr 0.003 --reg 0.0  --seed 42 --tag _cs --save_ckpt "${CK}/DistMult_s42.pt"
run kge_RGCN_s42     --data kegg50k --model RGCN     --dim 400 --lr 0.001 --reg 0.0  --seed 42 --tag _cs --save_ckpt "${CK}/RGCN_s42.pt"
echo "KGE CKPT FINISHED $(date +%T)"
