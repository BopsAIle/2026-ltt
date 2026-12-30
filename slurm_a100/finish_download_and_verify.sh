#!/usr/bin/env bash
# Persistent login-node downloader + verifier.
# Runs fast_download_data.py with retries, verifies all 4 datasets + embeddings,
# and writes slurm_a100/done/DATA_READY.done so the SLURM data gate releases all GPU waves.
set -euo pipefail

ROOT="/data2/cmdir/home/anhnv01/ltt/2026-ltt"
PYTHON="/data2/cmdir/home/anhnv01/nmt/envs/dgl/bin/python"
DONE_DIR="${ROOT}/slurm_a100/done"
READY="${DONE_DIR}/DATA_READY.done"
FAILED="${DONE_DIR}/DATA_FAILED.flag"
mkdir -p "${DONE_DIR}"
rm -f "${FAILED}"

cd "${ROOT}"
echo "=== [finish_download_and_verify] Started at $(date '+%Y-%m-%d %H:%M:%S %Z') on $(hostname) ==="

MAX_PASSES=5
PASS=1
SUCCESS=0
while [[ ${PASS} -le ${MAX_PASSES} ]]; do
  echo "--- Download pass ${PASS}/${MAX_PASSES} ($(date '+%H:%M:%S')) ---"
  if DL_WORKERS=8 python3 "${ROOT}/slurm_a100/fast_download_data.py"; then
    SUCCESS=1
    break
  fi
  echo "[WARN] Pass ${PASS} had failures; sleeping 15s before retry..."
  sleep 15
  PASS=$((PASS + 1))
done

if [[ ${SUCCESS} -ne 1 ]]; then
  echo "Download failed after ${MAX_PASSES} passes at $(date)" > "${FAILED}"
  echo "[FATAL] Download failed after ${MAX_PASSES} passes" >&2
  exit 1
fi

echo "=== Verifying all 4 datasets + embeddings with ${PYTHON} ==="
export PYTHONPATH="${ROOT}"
if "${PYTHON}" - <<'PY'
import sys
from pathlib import Path
import numpy as np
from fuselinker_plus import data as fdata

def is_complete_npy(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 128:
        return False
    with open(path, "rb") as f:
        ver = np.lib.format.read_magic(f)
        if ver == (1, 0):
            shape, _, dtype = np.lib.format.read_array_header_1_0(f)
        elif ver == (2, 0):
            shape, _, dtype = np.lib.format.read_array_header_2_0(f)
        else:
            shape, _, dtype = np.lib.format.read_array_header_1_0(f)
        data_offset = f.tell()
    expected = data_offset + int(np.prod(shape)) * dtype.itemsize
    return path.stat().st_size == expected

root = Path("/data2/cmdir/home/anhnv01/ltt/2026-ltt")
data_root = root / "FuseLinker2026" / "fuselinker"

missing = []
for ds in ("kegg50k", "hetionet_aligned", "suppkg_v1", "primekg"):
    d = data_root / ds
    kg = fdata.load_kg(ds)
    print(f"[OK] load_kg({ds}): N={kg.num_nodes}, R={kg.num_rels}, train={len(kg.train_data)}, valid={len(kg.valid_data)}, test={len(kg.test_data)}", flush=True)
    if not (d / "fp_folds.tsv").is_file():
        missing.append(f"{ds}/fp_folds.tsv")
    for enc in ("pubmedbert", "bert", "flant5"):
        for fn in (
            f"fp_name_rich_{enc}_768.npy",
            f"fp_graphtext_rich_{enc}_768_full.npy",
            f"fp_graphtext_rich_{enc}_768_fold0.npy",
            f"fp_graphtext_rich_{enc}_768_fold1.npy",
            f"fp_graphtext_rich_{enc}_768_fold2.npy",
        ):
            p = d / fn
            if not is_complete_npy(p):
                missing.append(f"{ds}/{fn}")

if missing:
    print("[FATAL] Incomplete or missing files:", missing, file=sys.stderr)
    sys.exit(1)
print("[OK] ALL 4 DATASETS AND ALL 60 RICH EMBEDDING FILES VERIFIED COMPLETE!", flush=True)
PY
then
  date '+%Y-%m-%d %H:%M:%S %Z' > "${READY}"
  echo "=== [finish_download_and_verify] COMPLETED & DATA_READY.done written at $(date '+%Y-%m-%d %H:%M:%S %Z') ==="
else
  echo "Verification failed at $(date)" > "${FAILED}"
  exit 1
fi
